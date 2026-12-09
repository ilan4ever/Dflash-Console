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
