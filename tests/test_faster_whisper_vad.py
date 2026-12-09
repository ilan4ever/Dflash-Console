"""faster-whisper: VAD on by default and per-request STT settings."""

from __future__ import annotations

from urllib.parse import unquote

from core.config import normalize_runtime
from core.runtimes import faster_whisper as fw_mod


def test_vad_filter_defaults_on() -> None:
    assert fw_mod._DEFAULT_SETTINGS['vad_filter'] is True
    entry = normalize_runtime({'id': 'runtime-faster-whisper', 'runtime_id': 'faster-whisper'})
    assert entry['vad_filter'] is True


def test_vad_filter_can_be_turned_off() -> None:
    entry = normalize_runtime({'id': 'runtime-faster-whisper', 'runtime_id': 'faster-whisper', 'vad_filter': False})
    assert entry['vad_filter'] is False


def test_option_headers_skip_unset_values() -> None:
    assert fw_mod._option_headers(None) == {}
    assert fw_mod._option_headers({'prompt': '  '}) == {}


def test_option_headers_map_every_setting() -> None:
    headers = fw_mod._option_headers({'vad_filter': False, 'beam_size': 2, 'temperature': 0.2, 'prompt': 'שלום Nexus'})
    assert headers['X-Vad-Filter'] == 'false'
    assert headers['X-Beam-Size'] == '2'
    assert headers['X-Temperature'] == '0.2'
    headers['X-Prompt'].encode('latin-1')  # header-safe
    assert unquote(headers['X-Prompt']) == 'שלום Nexus'


def test_transcribe_sends_option_headers(monkeypatch) -> None:
    sent: dict = {}

    class _Proc:
        pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(fw_mod, '_PROCESS', _Proc())
    monkeypatch.setattr(fw_mod, '_PORT', 1234)
    monkeypatch.setattr(fw_mod, '_ACTIVE_MODEL', '/models/base.en')
    adapter = fw_mod.FasterWhisperRuntimeAdapter()

    def fake_request(method, path, payload=None, *, headers=None, timeout=240.0):
        sent.update(headers or {})
        return {'success': True, 'text': 'hello'}

    monkeypatch.setattr(adapter, '_request', fake_request)
    result = adapter.transcribe(b'RIFF', language='en', options={'vad_filter': True, 'beam_size': 1})
    assert result == {'success': True, 'text': 'hello'}
    assert sent['X-Vad-Filter'] == 'true'
    assert sent['X-Beam-Size'] == '1'
    assert sent['X-Language'] == 'en'


def test_start_server_moves_on_when_port_answers_as_someone_else(monkeypatch, tmp_path) -> None:
    """At Console start another runtime can grab the suggested port first."""
    ports = iter([8910, 8911])
    started: list[list[str]] = []

    class _Proc:
        pid = 4242

        def __init__(self, cmd, **_kwargs):
            started.append(cmd)

        def poll(self):
            return None

        def kill(self):
            pass

    # Record the globals first so teardown puts them back (the adapter sets them).
    monkeypatch.setattr(fw_mod, '_PROCESS', None)
    monkeypatch.setattr(fw_mod, '_PORT', 0)
    monkeypatch.setattr(fw_mod, 'LOG_DIR', tmp_path)
    monkeypatch.setattr(fw_mod, 'FW_LOG', tmp_path / 'fw.log')
    monkeypatch.setattr(fw_mod, '_PROFILE', {})
    monkeypatch.setattr(fw_mod, 'suggest_runtime_port', lambda: next(ports))
    monkeypatch.setattr(fw_mod.subprocess, 'Popen', _Proc)
    monkeypatch.setattr(fw_mod, '_is_our_worker', lambda host, port, **_k: port == 8911)
    monkeypatch.setattr(fw_mod.time, 'sleep', lambda _s: None)
    clock = iter(float(i) for i in range(0, 10_000, 10))
    monkeypatch.setattr(fw_mod.time, 'monotonic', lambda: next(clock))
    adapter = fw_mod.FasterWhisperRuntimeAdapter()
    monkeypatch.setattr(adapter, 'is_installed', lambda: True)
    monkeypatch.setattr(adapter, '_terminate', lambda: None)

    result = adapter._start_server()
    assert result == {'success': True, 'port': 8911}
    assert [cmd[cmd.index('--port') + 1] for cmd in started] == ['8910', '8911']
