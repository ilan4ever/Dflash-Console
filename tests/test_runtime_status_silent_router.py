from __future__ import annotations

import pytest

from core import runtime


def _server() -> dict:
    return {
        'id': 'gemma-31b-test',
        'model_id': 'gemma-31b-it-quant',
        'host': '127.0.0.1',
        'port': 8123,
        'api_url': 'http://127.0.0.1:8123/v1',
        'enabled': True,
        'engine_on': True,
    }


def _patch(monkeypatch: pytest.MonkeyPatch, probe) -> None:
    monkeypatch.setattr(runtime, 'listener_is_managed_engine', lambda host, port: True)
    monkeypatch.setattr(runtime, 'listener_is_ssh_tunnel', lambda host, port: False)
    monkeypatch.setattr(runtime, 'get_started_launch', lambda port: {'main_gpu': 0})
    monkeypatch.setattr(runtime, 'read_log_tail', lambda sid: [])
    monkeypatch.setattr(runtime, 'probe_runtime_state', probe)
    monkeypatch.setattr('core.inference_stats.is_proxy_generating', lambda sid: False)


def _status(server: dict) -> dict:
    return runtime.build_server_status(server, cfg={'servers': [server]}, gpus=[], vram_map={}, open_ports={8123})


def test_silent_router_is_not_reported_loaded(monkeypatch: pytest.MonkeyPatch):
    runtime._SERVER_STATUS_CACHE.pop('gemma-31b-test', None)
    _patch(monkeypatch, lambda url: ([], [], False, None, False))
    status = _status(_server())
    assert status['loaded_models'] == []
    assert status['status'] != 'loaded'


def test_silent_router_keeps_last_known_answer(monkeypatch: pytest.MonkeyPatch):
    runtime._SERVER_STATUS_CACHE.pop('gemma-31b-test', None)
    _patch(monkeypatch, lambda url: (['gemma-31b-it-quant'], [], True, None, True))
    assert _status(_server())['status'] == 'loaded'
    _patch(monkeypatch, lambda url: ([], [], False, None, False))
    status = _status(_server())
    assert status['loaded_models'] == ['gemma-31b-it-quant']
    assert status['status'] == 'loaded'
    _patch(monkeypatch, lambda url: ([], [], True, None, True))
    assert _status(_server())['loaded_models'] == []
    runtime._SERVER_STATUS_CACHE.pop('gemma-31b-test', None)
