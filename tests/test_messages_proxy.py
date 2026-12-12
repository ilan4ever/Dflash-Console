"""Claude-style /v1/messages passthrough for engines and external launchers."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from starlette.testclient import TestClient

import api.app as console
import core.external_launchers as launchers

SSE = (
    b'event: message_start\ndata: {"type":"message_start"}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"hi"}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


class _Upstream(BaseHTTPRequestHandler):
    seen: list[tuple[str, bytes, dict[str, str]]] = []

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers.get('content-length') or 0))
        type(self).seen.append((self.path, body, {k.lower(): v for k, v in self.headers.items()}))
        if self.path.startswith('/v1/messages/count_tokens'):
            payload, kind, code = b'{"input_tokens":17}', 'application/json', 200
        elif b'"stream": true' in body:
            payload, kind, code = SSE, 'text/event-stream', 200
        elif b'too-long' in body:
            payload, kind, code = b'{"error":{"message":"too long"}}', 'application/json', 400
        else:
            payload, kind, code = b'{"type":"message","content":[]}', 'application/json', 200
        self.send_response(code)
        self.send_header('content-type', kind)
        self.send_header('content-length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture()
def upstream():
    _Upstream.seen = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), _Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


@pytest.fixture()
def engine(upstream, monkeypatch):
    """One configured engine whose listener is the fake upstream."""
    row = {
        'id': 'eng', 'label': 'Eng', 'port': upstream, 'host': '127.0.0.1',
        'api_url': f'http://127.0.0.1:{upstream}/v1', 'model_id': 'eng-model',
    }
    monkeypatch.setattr(console, 'load_config', lambda: {'servers': [row]})
    state = {'loaded': ['eng-model'], 'sleeping': False}
    monkeypatch.setattr('core.anthropic_proxy.loaded_model_ids', lambda api_url: list(state['loaded']))
    monkeypatch.setattr('core.anthropic_proxy.is_sleeping', lambda api_url, model: state['sleeping'])

    def never_load(*args, **kwargs):
        raise AssertionError('the messages route must never load a model')

    monkeypatch.setattr('core.server_boot.load_server_checkpoint', never_load)
    monkeypatch.setattr(console, 'load_server_checkpoint', never_load, raising=False)
    return state


def test_stream_and_body_pass_unchanged(engine):
    body = b'{"model":"eng-model","stream": true,  "messages":[{"role":"user","content":"x"}]}'
    reply = TestClient(console.app).post(
        '/api/servers/eng/v1/messages?beta=true',
        content=body,
        headers={'content-type': 'application/json', 'anthropic-version': '2023-06-01',
                 'authorization': 'Bearer console-secret'},
    )
    assert reply.status_code == 200
    assert reply.headers['content-type'].startswith('text/event-stream')
    assert reply.content == SSE
    path, sent, headers = _Upstream.seen[0]
    assert path == '/v1/messages?beta=true'
    assert sent == body
    assert headers['anthropic-version'] == '2023-06-01'
    assert 'authorization' not in headers


def test_count_tokens_and_engine_errors_pass_through(engine):
    client = TestClient(console.app)
    reply = client.post('/api/servers/eng/v1/messages/count_tokens', json={'model': 'eng-model', 'messages': []})
    assert (reply.status_code, reply.content) == (200, b'{"input_tokens":17}')
    reply = client.post('/api/servers/eng/v1/messages', json={'model': 'eng-model', 'note': 'too-long'})
    assert (reply.status_code, reply.content) == (400, b'{"error":{"message":"too long"}}')


@pytest.mark.parametrize('loaded, sleeping, model', [
    ([], False, 'eng-model'),
    (['eng-model'], True, 'eng-model'),
    (['eng-model'], False, 'another-model'),  # a router would load it
])
def test_a_model_that_is_not_loaded_is_409_and_never_loaded(engine, loaded, sleeping, model):
    engine['loaded'], engine['sleeping'] = loaded, sleeping
    reply = TestClient(console.app).post('/api/servers/eng/v1/messages', json={'model': model, 'messages': []})
    assert reply.status_code == 409
    assert reply.json()['detail']['error'] == 'model_not_loaded'
    assert reply.json()['detail']['message']
    assert _Upstream.seen == []


def test_messages_are_only_for_this_pc(engine):
    remote = TestClient(console.app, client=('192.168.1.50', 50000))
    reply = remote.post('/api/servers/eng/v1/messages', json={'model': 'eng-model'})
    assert reply.status_code in (401, 403)
    assert _Upstream.seen == []


def test_launcher_messages_pass_through_and_refuse_when_not_loaded(upstream, monkeypatch):
    entry = {'id': 'strata-x', 'kind': 'strata', 'port': upstream,
             'health_url': f'http://127.0.0.1:{upstream}/health'}
    monkeypatch.setattr(launchers, 'get_launcher', lambda lid: dict(entry) if lid == 'strata-x' else None)
    health = {'loaded': True}
    monkeypatch.setattr(launchers, '_http_json', lambda *a, **k: dict(health))
    client = TestClient(console.app)

    body = json.dumps({'model': 'anything', 'stream': True}).encode()
    reply = client.post('/api/external/launchers/strata-x/v1/messages', content=body)
    assert (reply.status_code, reply.content) == (200, SSE)
    assert _Upstream.seen[-1][1] == body
    reply = client.post('/api/external/launchers/strata-x/v1/messages/count_tokens', json={'messages': []})
    assert reply.json() == {'input_tokens': 17}

    health['loaded'] = False
    reply = client.post('/api/external/launchers/strata-x/v1/messages', json={})
    assert reply.status_code == 409
    assert reply.json()['detail']['error'] == 'model_not_loaded'
    assert client.post('/api/external/launchers/nope/v1/messages', json={}).status_code == 404
