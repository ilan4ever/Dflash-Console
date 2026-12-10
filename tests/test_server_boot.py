from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

import core.server_boot as server_boot


def test_reload_spares_a_load_that_already_owns_the_port(monkeypatch):
    server = {
        'id': 'gemma-31b-it-quant-dflash',
        'label': 'Gemma 31B',
        'profile': 'gemma-chat',
        'host': '127.0.0.1',
        'port': 18093,
        'api_url': 'http://127.0.0.1:18093/v1',
    }
    stopped: list[dict] = []
    monkeypatch.setattr(
        'core.runtime.stop_server',
        lambda **kwargs: stopped.append(dict(kwargs)) or {'success': True},
    )
    lock = server_boot._port_lock(18093)
    started = threading.Event()
    release = threading.Event()

    def _hold_lock():
        lock.acquire()
        started.set()
        release.wait(timeout=5)
        lock.release()

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert started.wait(timeout=2)
    try:
        result = server_boot.reload_server(server, cfg={})
    finally:
        release.set()
        holder.join(timeout=2)

    assert result['success'] is True
    assert result['starting'] is True
    assert result['already_starting'] is True
    assert stopped == []


def test_reload_spares_an_active_checkpoint_load(monkeypatch):
    server = {
        'id': 'gemma-31b-it-quant-dflash',
        'label': 'Gemma 31B',
        'profile': 'gemma-chat',
        'host': '127.0.0.1',
        'port': 18094,
        'api_url': 'http://127.0.0.1:18094/v1',
    }
    stopped: list[dict] = []
    monkeypatch.setattr('core.load_activity.active_model_loads', lambda: [{'server_id': server['id']}])
    monkeypatch.setattr(
        'core.runtime.stop_server',
        lambda **kwargs: stopped.append(dict(kwargs)) or {'success': True},
    )

    result = server_boot.reload_server(server, cfg={})

    assert result['success'] is True
    assert result['starting'] is True
    assert stopped == []


def test_resolve_load_target_path_ignores_missing_config_path(tmp_path):
    good = tmp_path / 'Qwen3.8-27B-Q6_K_L.gguf'
    good.write_bytes(b't')
    bad = tmp_path / 'missing-target.gguf'
    server = {
        'id': 'qwen-dflash',
        'profile': 'qwen-dflash',
        'target_path': str(bad),
        'draft_path': '',
    }
    with patch('core.model_stack.resolve_model_stack', return_value=[
        {'role': 'target', 'path': str(good)},
    ]):
        resolved = server_boot.resolve_load_target_path(server, cfg={'models_root': tmp_path})
    assert resolved == server_boot._normalize_model_path(good)


def test_managed_process_identity_rejects_unrelated_process(monkeypatch):
    monkeypatch.setattr(server_boot.sys, 'platform', 'win32')
    monkeypatch.setattr(
        server_boot.subprocess,
        'run',
        lambda *args, **kwargs: type(
            'Result',
            (),
            {'returncode': 0, 'stdout': json.dumps({'Name': 'python.exe', 'CommandLine': 'python unrelated.py'})},
        )(),
    )

    assert server_boot.managed_process_identity(1234) is False


def test_managed_process_identity_accepts_llama_process(monkeypatch):
    monkeypatch.setattr(server_boot.sys, 'platform', 'win32')
    monkeypatch.setattr(
        server_boot.subprocess,
        'run',
        lambda *args, **kwargs: type(
            'Result',
            (),
            {'returncode': 0, 'stdout': json.dumps({
                'Name': 'llama-server.exe',
                'CommandLine': r'C:\dev\Dflash\llama-server.exe --port 8090',
            })},
        )(),
    )

    assert server_boot.managed_process_identity(1234) is True


def test_ssh_forward_is_not_treated_as_managed_engine(monkeypatch):
    monkeypatch.setattr(server_boot.sys, 'platform', 'win32')
    monkeypatch.setattr(
        server_boot,
        '_windows_process_details',
        lambda pid: ('ssh.exe', 'ssh -N -L 8092:127.0.0.1:8092 production'),
    )
    monkeypatch.setattr(server_boot, 'listener_pid', lambda host, port: 1234)
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(
        'core.runtime._fetch_models_payload',
        lambda api_url: [{'id': 'remote-model', 'status': {'value': 'unloaded'}}],
    )

    assert server_boot.listener_is_ssh_tunnel('127.0.0.1', 8092) is True
    assert server_boot.listener_is_managed_engine('127.0.0.1', 8092) is False


def test_ensure_managed_listen_port_blocks_ssh_forward(monkeypatch):
    server = {
        'id': 'gemma',
        'host': '127.0.0.1',
        'port': 8092,
        'api_url': 'http://127.0.0.1:8092/v1',
    }
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(server_boot, 'listener_is_ssh_tunnel', lambda host, port: True)

    result = server_boot.ensure_managed_listen_port(server, cfg={'servers': [dict(server)]})

    assert result['success'] is False
    assert result['reason'] == 'ssh_tunnel'
    assert server['port'] == 8092


def test_wait_for_port_closed_retries_until_listener_is_gone(monkeypatch):
    states = iter([True, True, False])
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda host, port: next(states))
    monkeypatch.setattr(server_boot.time, 'sleep', lambda seconds: None)

    assert server_boot.wait_for_port_closed('127.0.0.1', 8090, timeout=1) is True


def test_ensure_managed_listen_port_rebinds_foreign_occupant(monkeypatch):
    server = {
        'id': 'qwen3-8-27b-q6-k-l',
        'host': '127.0.0.1',
        'port': 8090,
        'api_url': 'http://127.0.0.1:8090/v1',
    }
    saved: list[dict] = []

    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda host, port: port == 8090)
    monkeypatch.setattr(server_boot, 'listener_is_managed_engine', lambda host, port: False)
    monkeypatch.setattr(
        'core.config.suggest_server_port',
        lambda cfg=None: 8097,
    )
    monkeypatch.setattr(
        'core.config.apply_server_listen_port',
        lambda server_id, port, cfg=None, persist=True: saved.append({'id': server_id, 'port': port, 'persist': persist}) or {
            'success': True,
            'port': port,
            'api_url': f'http://127.0.0.1:{port}/v1',
        },
    )

    result = server_boot.ensure_managed_listen_port(server, cfg={'servers': [dict(server)]})
    assert result['success'] is True
    assert result['reason'] == 'rebound'
    assert result['previous_port'] == 8090
    assert result['port'] == 8097
    assert server['port'] == 8097
    assert server['api_url'] == 'http://127.0.0.1:8097/v1'
    assert saved == [{'id': 'qwen3-8-27b-q6-k-l', 'port': 8097, 'persist': True}]


def test_load_server_checkpoint_routes_embedding_through_router(monkeypatch, tmp_path):
    target = tmp_path / 'nomic-embed-text-v1.5.Q8_0.gguf'
    target.write_bytes(b'fake')
    entry = {
        'id': 'nomic-embed-text-v1-5-q8-0',
        'profile': 'nomic-embed',
        'engine_mode': 'embedding',
        'model_id': 'nomic-embed-text-v1.5.q8-0',
        'target_path': str(target),
        'host': '127.0.0.1',
        'port': 8101,
        'api_url': 'http://127.0.0.1:8101/v1',
    }
    loads: list[dict] = []

    monkeypatch.setattr(
        server_boot,
        'validate_dflash_stack',
        lambda *args, **kwargs: {'success': True, 'valid': True, 'required': False},
    )
    monkeypatch.setattr('core.memory_guardrails.assess_load', lambda *args, **kwargs: {'level': 'ok'})
    monkeypatch.setattr(server_boot, 'find_target_loaded_elsewhere', lambda *args, **kwargs: None)
    monkeypatch.setattr(server_boot, 'write_server_preset', lambda *args, **kwargs: None)
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda *args, **kwargs: True)
    monkeypatch.setattr(
        server_boot,
        'adopt_running_engine',
        lambda *args, **kwargs: {'success': True, 'adopted': True},
    )
    monkeypatch.setattr(server_boot, '_is_llama_compatible_models_payload', lambda *args, **kwargs: True)
    monkeypatch.setattr(
        'core.runtime._fetch_models_payload',
        lambda *args, **kwargs: [{'id': entry['model_id']}],
    )
    monkeypatch.setattr('core.chat_vision.router_registration_stale', lambda *args, **kwargs: False)
    monkeypatch.setattr(
        'core.runtime.load_model',
        lambda **kwargs: loads.append(dict(kwargs)) or {'success': True},
    )
    monkeypatch.setattr(
        server_boot,
        '_wait_for_checkpoint_load',
        lambda **kwargs: {'status': 'loaded'},
    )
    monkeypatch.setattr(server_boot, 'note_boot_cycle_end', lambda *args, **kwargs: None)

    result = server_boot.load_server_checkpoint(entry)

    assert result['success'] is True
    assert result['loaded'] is True
    assert loads and loads[0]['model_id'] == entry['model_id']


def test_checkpoint_load_failure_error_prefers_log_message(monkeypatch, tmp_path):
    server_id = 'qwen3-8-27b-q6-k-l-dflash'
    log_path = tmp_path / f'{server_id}.log'
    log_path.write_text(
        '\n'.join([
            '=== boot 2026-01-01 12:00:00 profile=x router=1 ===',
            'load: spawning server instance with name=qwen3.8-27b-q6-k-l',
            'load_model: loading model qwen3.8-27b-q6-k-l',
            'llama_model_load: error loading model: done_getting_tensors: wrong number of tensors; expected 81, got 58',
            "srv    load_model: failed to load draft model, 'C:\\\\models\\\\Qwen3.8-27B-DFlash2-Q4_K_M.gguf'",
            'llama-server: exiting due to model loading error',
        ]),
        encoding='utf-8',
    )
    monkeypatch.setattr('core.load_progress.LOG_DIR', tmp_path)

    message = server_boot._checkpoint_load_failure_error(
        server_id,
        {'failed': True, 'args': ['9', '--ubatch-size', '512']},
    )

    assert 'draft' in message.lower()


def test_repair_dflash_servers_disables_legacy_alias_only_stub():
    cfg = {
        'servers': [
            {
                'id': 'qwen-dflash',
                'profile': 'qwen-dflash',
                'model_id': 'qwen3.5-27b-dflash',
                'enabled': True,
                'engine_on': True,
                'port': 8302,
                'host': '127.0.0.1',
            },
            {
                'id': 'qwen3-8-27b-q6-k-l',
                'profile': 'qwen-dflash',
                'model_id': 'qwen3.8-27b-q6-k-l',
                'enabled': True,
                'engine_on': True,
                'target_path': r'C:\models\Qwen3.8-27B-Q6_K_L.gguf',
                'draft_path': r'C:\models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf',
                'port': 8095,
                'host': '127.0.0.1',
            },
        ],
    }
    with patch('core.server_boot.validate_dflash_stack') as validate:
        validate.side_effect = lambda server, **kwargs: (
            {'valid': True, 'target_path': server.get('target_path'), 'draft_path': server.get('draft_path')}
            if server.get('target_path') and server.get('draft_path')
            else {'valid': False, 'reason_code': 'target-required'}
        )
        with patch('core.model_stack.resolve_model_stack', return_value=[
            {'role': 'alias', 'path': ''},
        ]):
            result = server_boot.repair_dflash_servers(cfg)

    assert result['changed'] is True
    assert 'qwen-dflash' in result['disabled']
    assert cfg['servers'][0]['enabled'] is False
    assert cfg['servers'][0]['engine_on'] is False
    assert cfg['servers'][1]['enabled'] is True


def test_repair_dflash_servers_prefers_explicit_paths_over_alias_stub(tmp_path):
    target = tmp_path / 'Qwen3.8-27B-Q6_K_L.gguf'
    draft = tmp_path / 'Qwen3.8-27B-DFlash2-Q4_K_M.gguf'
    target.write_bytes(b't')
    draft.write_bytes(b'd')
    cfg = {
        'servers': [
            {
                'id': 'qwen-dflash',
                'profile': 'qwen-dflash',
                'model_id': 'qwen3.5-27b-dflash',
                'enabled': True,
                'engine_on': True,
                'port': 8302,
                'target_path': str(target),
                'draft_path': str(draft),
            },
            {
                'id': 'qwen3-8-27b-q6-k-l',
                'profile': 'qwen-dflash',
                'model_id': 'qwen3.8-27b-q6-k-l',
                'enabled': True,
                'engine_on': True,
                'target_path': str(target),
                'draft_path': str(draft),
                'port': 8095,
            },
        ],
    }
    with patch('core.server_boot.validate_dflash_stack') as validate:
        validate.side_effect = lambda server, **kwargs: {
            'valid': True,
            'target_path': server.get('target_path'),
            'draft_path': server.get('draft_path'),
        }
        result = server_boot.repair_dflash_servers(cfg)

    assert 'qwen-dflash' in result['duplicates']
    assert cfg['servers'][0]['enabled'] is False
    assert cfg['servers'][1]['enabled'] is True

def test_dflash2_engine_capability_rejects_old_build(monkeypatch, tmp_path):
    binary = tmp_path / 'llama-server.exe'
    binary.write_bytes(b'engine')
    monkeypatch.setattr(
        server_boot.subprocess,
        'run',
        lambda *args, **kwargs: type(
            'Result',
            (),
            {'stdout': 'version: 0.1.0-dev (build 10405)', 'stderr': ''},
        )(),
    )

    result = server_boot.llama_server_capabilities(binary=binary)

    assert result['available'] is True
    assert result['build'] == 10405
    assert result['dflash2'] is False


def test_dflash2_engine_capability_accepts_supported_build(monkeypatch, tmp_path):
    binary = tmp_path / 'llama-server.exe'
    binary.write_bytes(b'engine')
    monkeypatch.setattr(
        server_boot.subprocess,
        'run',
        lambda *args, **kwargs: type(
            'Result',
            (),
            {'stdout': 'version: 0.3.0-dev (build 10702)', 'stderr': ''},
        )(),
    )

    result = server_boot.llama_server_capabilities(binary=binary)

    assert result['available'] is True
    assert result['build'] == 10702
    assert result['dflash2'] is True


def test_llama_server_binary_uses_models_root_engine(monkeypatch, tmp_path):
    data_root = tmp_path / 'installed-data'
    models_root = tmp_path / 'developer-checkout' / 'models'
    binary = models_root.parent / 'llama.cpp' / 'build' / 'bin' / 'Release' / 'llama-server.exe'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'engine')
    monkeypatch.delenv('ONEVOICE_ROOT', raising=False)

    result = server_boot._llama_server_binary({
        'dflash_root': str(data_root),
        'models_root': str(models_root),
    })

    assert result == binary


def test_dflash_load_failure_falls_back_to_target_without_draft(monkeypatch, tmp_path):
    target = tmp_path / 'Qwen3.8-27B-Q6_K_L.gguf'
    draft = tmp_path / 'Qwen3.8-27B-DFlash2-Q4_K_M.gguf'
    target.write_bytes(b'target')
    draft.write_bytes(b'draft')
    entry = {
        'id': 'qwen3-dflash',
        'profile': 'qwen-dflash',
        'model_id': 'qwen3',
        'target_path': str(target),
        'draft_path': str(draft),
        'host': '127.0.0.1',
        'port': 8091,
        'api_url': 'http://127.0.0.1:8091/v1',
    }
    monkeypatch.setattr(
        server_boot,
        'validate_dflash_stack',
        lambda *args, **kwargs: {
            'success': True,
            'valid': True,
            'required': True,
            'target_path': str(target),
            'draft_path': str(draft),
            'dflash_generation': 'dflash2',
        },
    )
    monkeypatch.setattr(server_boot, 'find_target_loaded_elsewhere', lambda *args, **kwargs: None)
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda *args, **kwargs: False)
    # The VRAM check reads this machine's GPUs (a small or busy GPU blocks the load).
    monkeypatch.setattr('core.memory_guardrails.assess_load', lambda *args, **kwargs: {'level': 'ok'})
    monkeypatch.setattr(
        server_boot,
        'write_server_preset',
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        server_boot,
        'start_router_listener',
        lambda *args, **kwargs: {'success': True},
    )
    monkeypatch.setattr(
        'core.runtime._fetch_models_payload',
        lambda *args, **kwargs: [],
    )
    load_results = iter([
        {
            'success': False,
            'error': 'failed to load draft model: wrong number of tensors',
        },
        {'success': True},
    ])
    monkeypatch.setattr(
        'core.runtime.load_model',
        lambda *args, **kwargs: next(load_results),
    )
    monkeypatch.setattr(
        server_boot,
        'wait_for_port_closed',
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        'core.runtime.stop_server',
        lambda *args, **kwargs: {'success': True},
    )
    monkeypatch.setattr(
        server_boot,
        '_wait_for_checkpoint_load',
        lambda *args, **kwargs: {'status': 'loaded'},
    )

    result = server_boot.load_server_checkpoint(entry, cfg={'servers': []})

    assert result['success'] is True
    assert result['ar_fallback'] is True
    assert result['draft_disabled'] is True
    assert 'without' in result['message'].lower()


def test_validate_dflash_stack_falls_back_to_ar_when_draft_missing(tmp_path):
    target = tmp_path / 'Qwen3.8-27B-Q6_K_L.gguf'
    target.write_bytes(b'target')
    server = {
        'id': 'qwen3-8-27b-q6-k-l-dflash',
        'profile': 'qwen-dflash',
        'model_id': 'qwen3.8-27b-q6-k-l',
        'target_path': str(target),
        'draft_path': str(tmp_path / 'missing-dflash2.gguf'),
    }
    with patch('core.model_stack.resolve_model_stack', return_value=[
        {'role': 'target', 'path': str(target)},
    ]):
        result = server_boot.validate_dflash_stack(server)
    assert result['valid'] is True
    assert result.get('ar_fallback') is True
    assert result.get('error') != 'dflash_stack_repair_required'
    assert result['target_path']


def test_repair_dflash_servers_keeps_target_only_engine_enabled(tmp_path):
    target = tmp_path / 'Qwen3.8-27B-Q6_K_L.gguf'
    target.write_bytes(b'target')
    cfg = {
        'servers': [
            {
                'id': 'qwen3-8-27b-q6-k-l-dflash',
                'profile': 'qwen-dflash',
                'model_id': 'qwen3.8-27b-q6-k-l',
                'enabled': True,
                'engine_on': True,
                'target_path': str(target),
                'draft_path': str(tmp_path / 'missing.gguf'),
                'port': 8095,
                'host': '127.0.0.1',
            },
        ],
    }
    with patch('core.model_stack.resolve_model_stack', return_value=[
        {'role': 'target', 'path': str(target)},
    ]):
        result = server_boot.repair_dflash_servers(cfg)
    assert 'qwen3-8-27b-q6-k-l-dflash' not in result['disabled']
    assert cfg['servers'][0]['enabled'] is True


def test_repair_dflash_servers_reenables_target_only_engine(tmp_path):
    target = tmp_path / 'Qwen3.8-27B-Q6_K_L.gguf'
    target.write_bytes(b'target')
    cfg = {
        'servers': [
            {
                'id': 'qwen3-8-27b-q6-k-l-dflash',
                'profile': 'qwen-dflash',
                'model_id': 'qwen3.8-27b-q6-k-l',
                'enabled': False,
                'engine_on': False,
                'target_path': str(target),
                'draft_path': str(tmp_path / 'missing.gguf'),
                'port': 8095,
                'host': '127.0.0.1',
            },
        ],
    }
    with patch('core.model_stack.resolve_model_stack', return_value=[
        {'role': 'target', 'path': str(target)},
    ]):
        result = server_boot.repair_dflash_servers(cfg)
    assert cfg['servers'][0]['enabled'] is True
    assert result['repaired']


def test_validate_dflash_stack_skips_non_stack_adhoc_target(tmp_path):
    translategemma = tmp_path / 'translategemma-12b-it.Q4_K_S.gguf'
    translategemma.write_bytes(b't')
    server = {
        'id': 'gemma-4-12b-it-q4-k-m-dflash',
        'profile': 'gemma-12-dflash',
        'target_path': str(tmp_path / 'gemma.gguf'),
        'draft_path': str(tmp_path / 'draft.gguf'),
    }
    result = server_boot.validate_dflash_stack(server, model_path=str(translategemma))
    assert result['valid'] is True
    assert result.get('adhoc') is True
    assert result.get('required') is False

def test_adopt_running_engine_accepts_llama_api_when_pid_identity_flakes(monkeypatch):
    server = {
        'id': 'lightonocr-1b-1025-q8-0',
        'host': '127.0.0.1',
        'port': 8095,
        'api_url': 'http://127.0.0.1:8095/v1',
        'model_id': 'lightonocr-1b-1025-q8-0',
        'profile': 'plain',
    }
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(server_boot, 'listener_pid', lambda host, port: None)
    monkeypatch.setattr(server_boot, 'managed_process_identity', lambda pid: False)
    monkeypatch.setattr(
        'core.runtime._fetch_models_payload',
        lambda api_url: [{
            'id': 'lightonocr-1b-1025-q8-0',
            'owned_by': 'llamacpp',
            'status': {'value': 'unloaded'},
        }],
    )
    monkeypatch.setattr(server_boot, 'plan_engine_gpu_launch', lambda entry, cfg: {})
    monkeypatch.setattr(server_boot, '_launch_signature', lambda entry, launch, cfg=None: {'context': 8192})
    monkeypatch.setattr(server_boot, 'is_embedding_server', lambda entry: False)
    monkeypatch.setattr(server_boot, 'note_boot_cycle_end', lambda port: None)
    server_boot._started_launch.clear()

    result = server_boot.adopt_running_engine(server, cfg={})
    assert result.get('success') is True
    assert result.get('adopted') is True
    assert result.get('identity') == 'llama-api'
    assert 8095 in server_boot._started_launch


def test_adopt_running_engine_refuses_foreign_api_when_pid_unknown(monkeypatch):
    server = {
        'id': 'plain',
        'host': '127.0.0.1',
        'port': 8095,
        'api_url': 'http://127.0.0.1:8095/v1',
        'model_id': 'plain',
    }
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(server_boot, 'listener_pid', lambda host, port: None)
    monkeypatch.setattr(server_boot, 'managed_process_identity', lambda pid: False)
    monkeypatch.setattr(
        'core.runtime._fetch_models_payload',
        lambda api_url: [{'id': 'gpt-4', 'owned_by': 'openai'}],
    )
    result = server_boot.adopt_running_engine(server, cfg={})
    assert result.get('success') is False
    assert 'not owned' in str(result.get('error') or '').lower()


def test_start_router_listener_joins_an_in_progress_boot(monkeypatch):
    import threading
    import time

    port = 59991
    lock = server_boot._port_lock(port)
    assert lock.acquire(blocking=False)
    monkeypatch.setattr(
        server_boot,
        'ensure_managed_listen_port',
        lambda *args, **kwargs: {'success': True},
    )
    monkeypatch.setattr(server_boot, '_tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(
        server_boot,
        '_start_router_listener_locked',
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('must not start a second boot')),
    )

    result: dict = {}

    def run() -> None:
        result['value'] = server_boot.start_router_listener({
            'id': 'qwen-join',
            'host': '127.0.0.1',
            'port': port,
        })

    thread = threading.Thread(target=run)
    thread.start()
    try:
        time.sleep(0.2)
        lock.release()
        thread.join(timeout=5)
    finally:
        if lock.acquire(blocking=False):
            lock.release()
    assert thread.is_alive() is False
    assert result['value']['success'] is True
    assert result['value']['joined_boot'] is True



def test_launch_turns_flash_attention_on_for_a_quantized_cache():
    # The router's --flash-attn wins over the preset's fa, so the launch must follow the
    # same rule: a q4_0/q8_0 V cache cannot boot with flash attention off.
    entry = {
        'id': 'nomic-embed', 'profile': 'nomic-embed', 'port': 8891, 'context_size': 2048,
        'load_settings': {'flash_attention': False},
    }
    assert server_boot._launch_signature(entry, {})['flash_attention'] is True


def test_launch_keeps_flash_attention_off_for_an_f16_cache():
    entry = {
        'id': 'e4b', 'profile': 'gemma-ar', 'port': 8100, 'draft_path': 'C:/m/gemma-e4b-MTP.gguf',
        'load_settings': {'flash_attention': False},
    }
    assert server_boot._launch_signature(entry, {})['flash_attention'] is False
