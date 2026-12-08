"""Borrowing another Console's GPU: local apps (OneVoice) first, fast offline answers."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from core import node_borrow
from core.chat_proxy import aggregate_sse_to_completion


# --------------------------------------------------------------------------- pure logic


def _server(sid, *, gpu=0, loaded=True, generating=False, clients=(), size=10.0, vision=False, gpu_device=''):
    return {
        'server_id': sid, 'label': sid, 'model_id': sid, 'aliases': [sid], 'status': 'loaded' if loaded else 'stopped',
        'loaded': loaded, 'gpu_index': gpu, 'gpu_device': gpu_device, 'vision': vision, 'size_gb': size,
        'generating': generating, 'active_clients': list(clients), 'active_components': [], 'context_size': 8192,
    }


GPUS = [
    {'index': 0, 'name': 'NVIDIA GeForce RTX 4090 D', 'display_name': 'RTX4090', 'vram_total_gb': 48.0,
     'vram_used_gb': 22.0, 'vram_free_gb': 26.0, 'load_percent': 5.0},
    {'index': 1, 'name': 'NVIDIA TITAN RTX', 'display_name': 'TITAN', 'vram_total_gb': 24.0,
     'vram_used_gb': 1.0, 'vram_free_gb': 23.0, 'load_percent': 0.0},
]


def test_onevoice_generating_marks_engine_and_gpu_busy():
    servers = [_server('gemma', generating=True, clients=['OneVoice AI']), _server('qwen', gpu=0)]
    local = node_borrow.analyze_local_use(servers, GPUS, own_label='Remote node: oman')
    assert local['busy'] and local['onevoice_busy']
    assert local['busy_servers'] == ['gemma']
    assert local['busy_gpus'] == [0]


def test_own_job_alone_is_not_local_use():
    servers = [_server('gemma', generating=True, clients=['Remote node: oman'])]
    local = node_borrow.analyze_local_use(
        servers, GPUS, own_label='Remote node: oman', own_server_id='gemma',
    )
    assert not local['busy']
    servers = [_server('gemma', generating=True, clients=['Remote node: oman', 'OneVoice AI'])]
    local = node_borrow.analyze_local_use(
        servers, GPUS, own_label='Remote node: oman', own_server_id='gemma',
    )
    assert local['busy'] and local['onevoice_busy']


def test_high_gpu_load_outside_console_counts_as_busy():
    gpus = [dict(GPUS[0]), {**GPUS[1], 'load_percent': 95.0}]
    local = node_borrow.analyze_local_use([], gpus, own_label='x', gpu_busy_percent=80)
    assert local['busy_gpus'] == [1]
    local = node_borrow.analyze_local_use([], gpus, own_label='x', check_gpu_load=False)
    assert not local['busy']


def test_choose_server_prefers_free_then_larger_and_honours_vision():
    state = {'servers': [
        _server('small', size=8, gpu=1),
        _server('big', size=20, gpu=0),
        _server('eyes', size=5, gpu=1, vision=True),
        _server('cold', size=30, loaded=False),
    ]}
    row, why = node_borrow.choose_server(state, {}, needs_vision=False)
    assert row['server_id'] == 'big' and not why
    row, _ = node_borrow.choose_server(state, {}, needs_vision=False, local={'busy_servers': [], 'busy_gpus': [0]})
    assert row['server_id'] == 'small'
    row, _ = node_borrow.choose_server(state, {}, needs_vision=True)
    assert row['server_id'] == 'eyes'
    row, why = node_borrow.choose_server(state, {'model': 'nope'}, needs_vision=False)
    assert row is None and why == 'unknown_model'
    row, _ = node_borrow.choose_server(state, {'model': 'cold'}, needs_vision=False)
    assert row['server_id'] == 'cold' and row['loaded'] is False


def test_remote_load_only_on_titan_with_room_for_onevoice():
    settings = node_borrow.borrow_settings({'node_borrow': {'titan_reserve_gb': 6}})
    state = {'gpus': GPUS}
    ok, _ = node_borrow.remote_load_plan(state, _server('t', loaded=False, size=12, gpu_device='1'), settings)
    assert ok
    ok, why = node_borrow.remote_load_plan(state, _server('t', loaded=False, size=12, gpu_device='0'), settings)
    assert not ok and 'TITAN' in why
    ok, why = node_borrow.remote_load_plan(state, _server('t', loaded=False, size=12, gpu_device='auto'), settings)
    assert not ok
    ok, why = node_borrow.remote_load_plan(state, _server('t', loaded=False, size=17, gpu_device='1'), settings)
    assert not ok and 'reserved for OneVoice' in why
    off = node_borrow.borrow_settings({'node_borrow': {'allow_remote_load': False}})
    ok, _ = node_borrow.remote_load_plan(state, _server('t', loaded=False, size=1, gpu_device='1'), off)
    assert not ok


def test_aggregate_sse_folds_tool_call_deltas():
    frames = [
        {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'c1', 'type': 'function',
                                                 'function': {'name': 'read_file', 'arguments': '{"pa'}}]}}]},
        {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': 'th": "a.txt"}'}}]}}]},
        {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}],
         'usage': {'prompt_tokens': 9, 'completion_tokens': 4}},
    ]
    raw = ''.join(f'data: {json.dumps(f)}\n\n' for f in frames) + 'data: [DONE]\n\n'
    out = aggregate_sse_to_completion(raw.encode())
    msg = out['choices'][0]['message']
    assert msg['content'] is None
    assert msg['tool_calls'] == [{'id': 'c1', 'type': 'function',
                                  'function': {'name': 'read_file', 'arguments': '{"path": "a.txt"}'}}]
    assert out['choices'][0]['finish_reason'] == 'tool_calls'


# --------------------------------------------------------------------------- fake node Console


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class FakeNode:
    """A minimal node Console: health, servers, system-stats, chat (SSE)."""

    def __init__(self) -> None:
        self.state = {
            'generating': False,
            'clients': [],
            'chunks': 3,
            'delay': 0.0,
            'seen_client': '',
            'loaded': True,
        }
        app = FastAPI()
        node = self

        @app.get('/api/health')
        def health():
            return {'success': True, 'app': 'DFlash Console', 'version': '9.9.9'}

        @app.get('/api/servers')
        def servers():
            return {'servers': [{
                'id': 'gemma', 'model_id': 'gemma-31b', 'label': 'Gemma', 'enabled': True,
                'status': 'loaded' if node.state['loaded'] else 'stopped',
                'ready_for_chat': node.state['loaded'], 'active_gpu_index': 0, 'gpu_device': '0',
                'supports_vision': True, 'capabilities': ['vision'],
                'model_stack': [{'role': 'target', 'size_gb': 18.0}],
                'inference_stats': {'generating': node.state['generating']},
                'loaded_models': ['gemma-31b'] if node.state['loaded'] else [],
                'vram_total_gb': 15.2 if node.state['loaded'] else None, 'vram_source': 'windows',
                'active_clients': list(node.state['clients']),
                'active_components': [],
            }, {'id': 'nomic-embed', 'status': 'loaded', 'capabilities': ['embedding']}]}

        @app.get('/api/system-stats')
        def system_stats():
            return {'success': True, 'gpus': [
                {'index': 0, 'name': 'NVIDIA GeForce RTX 4090 D', 'display_name': 'RTX4090',
                 'load_percent': 3, 'vram_used_gb': 22.0, 'vram_total_gb': 48.0},
                {'index': 1, 'name': 'NVIDIA TITAN RTX', 'display_name': 'TITAN',
                 'load_percent': 0, 'vram_used_gb': 1.0, 'vram_total_gb': 24.0},
            ]}

        @app.post('/api/servers/{server_id}/v1/chat/completions')
        async def chat(server_id: str, request: Request):
            body = await request.json()
            node.state['seen_client'] = request.headers.get('x-dflash-client', '')
            node.state['seen_stream'] = body.get('stream')
            node.state['seen_model'] = body.get('model')

            async def gen():
                for i in range(int(node.state['chunks'])):
                    frame = {'choices': [{'delta': {'content': f'w{i} '}}], 'model': 'gemma-31b'}
                    yield f'data: {json.dumps(frame)}\n\n'.encode()
                    if node.state['delay']:
                        await asyncio.sleep(node.state['delay'])
                tail = {'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 11, 'completion_tokens': int(node.state['chunks'])}}
                yield f'data: {json.dumps(tail)}\n\n'.encode() + b'data: [DONE]\n\n'

            return StreamingResponse(gen(), media_type='text/event-stream')

        import uvicorn

        self.port = _free_port()
        self.server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=self.port, log_level='error'))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 10
        while not getattr(self.server, 'started', False) and time.time() < deadline:
            time.sleep(0.05)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


@pytest.fixture
def fake_node():
    node = FakeNode()
    yield node
    node.stop()


@pytest.fixture
def borrow_env(tmp_path, monkeypatch):
    node_borrow.reset_for_tests()
    monkeypatch.setattr(node_borrow, 'STATS_PATH', tmp_path / 'node-borrow-stats.json')
    cfg: dict = {'remote_nodes': [], 'node_borrow': {
        'max_wait_seconds': 1.5, 'watch_seconds': 0.5, 'preempt_after_seconds': 0.2,
        'client_label': 'Remote node: test',
    }}
    monkeypatch.setattr(node_borrow, 'load_config', lambda: cfg)
    monkeypatch.setattr('core.remote_nodes.load_config', lambda: cfg)
    yield cfg
    node_borrow.reset_for_tests()


def _add_node(cfg, url, node_id='dev'):
    cfg['remote_nodes'] = [{'id': node_id, 'label': 'DEVELOPER', 'base_url': url}]


async def _collect(response) -> bytes:
    out = bytearray()
    async for chunk in response.body_iterator:
        out.extend(chunk if isinstance(chunk, bytes) else chunk.encode())
    return bytes(out)


def test_offline_node_fails_fast(borrow_env):
    _add_node(borrow_env, f'http://127.0.0.1:{_free_port()}')
    started = time.time()
    resp = asyncio.run(node_borrow.borrow_chat('dev', b'{"messages": []}'))
    assert resp.status_code == 503
    body = json.loads(resp.body)
    assert body['error']['code'] == 'node_offline'
    assert time.time() - started < 5
    # Second call answers from the cached state, without a new network check.
    started = time.time()
    resp = asyncio.run(node_borrow.borrow_chat('dev', b'{"messages": []}'))
    assert json.loads(resp.body)['error']['code'] == 'node_offline'
    assert time.time() - started < 0.5
    assert node_borrow.day_stats('dev')['rejected_offline'] == 2


def test_non_stream_chat_borrows_loaded_model(borrow_env, fake_node):
    _add_node(borrow_env, f'http://127.0.0.1:{fake_node.port}')
    resp = asyncio.run(node_borrow.borrow_chat('dev', b'{"messages": [{"role": "user", "content": "hi"}]}'))
    assert resp.status_code == 200, resp.body
    payload = json.loads(resp.body)
    assert payload['choices'][0]['message']['content'] == 'w0 w1 w2 '
    assert resp.headers['x-dflash-node-server'] == 'gemma'
    assert fake_node.state['seen_client'] == 'Remote node: test'
    assert fake_node.state['seen_stream'] is True
    assert fake_node.state['seen_model'] == 'gemma-31b'
    today = node_borrow.day_stats('dev')
    assert today['done'] == 1 and today['prompt_tokens'] == 11 and today['completion_tokens'] == 3


def test_stream_chat_passes_chunks(borrow_env, fake_node):
    _add_node(borrow_env, f'http://127.0.0.1:{fake_node.port}')

    async def run():
        resp = await node_borrow.borrow_chat('dev', b'{"stream": true, "messages": []}')
        return resp, await _collect(resp)

    resp, raw = asyncio.run(run())
    assert resp.status_code == 200
    assert b'w2' in raw and raw.rstrip().endswith(b'[DONE]')
    assert node_borrow.day_stats('dev')['done'] == 1
    assert node_borrow.queue_snapshot('dev')['length'] == 0


def test_waits_then_refuses_while_onevoice_busy(borrow_env, fake_node):
    _add_node(borrow_env, f'http://127.0.0.1:{fake_node.port}')
    fake_node.state.update(generating=True, clients=['OneVoice AI'])
    resp = asyncio.run(node_borrow.borrow_chat('dev', b'{"messages": []}'))
    assert resp.status_code == 503
    err = json.loads(resp.body)['error']
    assert err['code'] == 'node_busy_local' and err['onevoice_busy'] is True
    assert node_borrow.day_stats('dev')['rejected_busy'] == 1


def test_long_job_is_cancelled_when_onevoice_starts(borrow_env, fake_node):
    _add_node(borrow_env, f'http://127.0.0.1:{fake_node.port}')
    fake_node.state.update(chunks=40, delay=0.1)

    async def run():
        resp = await node_borrow.borrow_chat('dev', b'{"stream": true, "messages": []}')
        await asyncio.sleep(0.3)
        fake_node.state.update(generating=True, clients=['Remote node: test', 'OneVoice AI'])
        return await _collect(resp)

    raw = asyncio.run(run())
    assert b'preempted_by_local' in raw
    assert b'w39' not in raw
    assert node_borrow.day_stats('dev')['preempted'] == 1


def test_model_not_loaded_off_titan_is_refused(borrow_env, fake_node):
    _add_node(borrow_env, f'http://127.0.0.1:{fake_node.port}')
    fake_node.state['loaded'] = False
    resp = asyncio.run(node_borrow.borrow_chat('dev', b'{"model": "gemma-31b", "messages": []}'))
    assert resp.status_code == 409
    assert json.loads(resp.body)['error']['code'] == 'model_not_loaded'


def test_report_shape(borrow_env, fake_node):
    _add_node(borrow_env, f'http://127.0.0.1:{fake_node.port}')
    node_borrow.refresh_node(borrow_env['remote_nodes'][0])
    report = node_borrow.nodes_report(borrow_env)
    assert report['schema'] == node_borrow.REPORT_SCHEMA
    row = report['nodes'][0]
    assert row['online'] is True and row['status'] == 'online'
    assert [g['display_name'] for g in row['gpus']] == ['RTX4090', 'TITAN']
    assert row['gpus'][0]['vram_free_gb'] == 26.0
    assert [m['server_id'] for m in row['loaded_models']] == ['gemma']
    assert row['onevoice'] == {'busy': False, 'local_busy': False, 'state': 'idle', 'reasons': []}
    assert row['queue'] == {'length': 0, 'waiting': 0, 'running': None}
    assert set(row['today']) >= {'date', 'done', 'failed', 'preempted', 'prompt_tokens', 'completion_tokens', 'seconds'}
    models = node_borrow.node_models('dev')
    assert [m['id'] for m in models['data']] == ['gemma-31b']
    assert models['data'][0]['dflash']['vision'] is True


def test_per_node_settings_override():
    cfg = {'node_borrow': {'max_wait_seconds': 30, 'nodes': {'production': {'allow_remote_load': False}}}}
    assert node_borrow.borrow_settings(cfg, 'production')['allow_remote_load'] is False
    assert node_borrow.borrow_settings(cfg, 'production')['max_wait_seconds'] == 30.0
    assert node_borrow.borrow_settings(cfg, 'developer')['allow_remote_load'] is True


def test_sleeping_router_engine_is_not_loaded():
    row = {'id': 'qwen', 'status': 'loaded', 'ready_for_chat': True, 'loaded_models': ['qwen'],
           'vram_total_gb': None, 'vram_source': 'unavailable'}
    assert node_borrow.summarize_servers([row])[0]['loaded'] is False
    row.update(vram_total_gb=28.2, vram_source='windows')
    assert node_borrow.summarize_servers([row])[0]['loaded'] is True
    row.update(loaded_models=[])
    assert node_borrow.summarize_servers([row])[0]['loaded'] is False
