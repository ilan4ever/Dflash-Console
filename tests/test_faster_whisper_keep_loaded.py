"""faster-whisper keep-loaded runtime: default model, unload guard, on-demand load."""

from __future__ import annotations

from core.runtimes import faster_whisper as fw


def _model_dir(tmp_path, name='Systran_faster-whisper-base.en'):
    path = tmp_path / name
    path.mkdir()
    (path / 'model.bin').write_bytes(b'x')
    return path


def test_default_model_prefers_configured_dir(tmp_path):
    configured = _model_dir(tmp_path, 'my-model')
    assert fw.default_model_path({'default_model': str(configured)}) == str(configured.resolve())


def test_default_model_skips_dir_without_model_bin(tmp_path, monkeypatch):
    empty = tmp_path / 'empty'
    empty.mkdir()
    monkeypatch.setattr(fw, 'ROOT', tmp_path / 'no-root')
    assert fw.default_model_path({'default_model': str(empty)}) == ''


def test_unload_refused_when_keep_loaded_unless_forced(monkeypatch):
    calls = []
    monkeypatch.setattr(fw, '_runtime_profile', lambda: {'keep_loaded': True})
    monkeypatch.setattr(fw.FasterWhisperRuntimeAdapter, '_request', lambda self, *a, **k: calls.append(a) or {'success': True})
    monkeypatch.setattr(fw.FasterWhisperRuntimeAdapter, '_terminate', lambda self: calls.append('terminate'))
    adapter = fw.FasterWhisperRuntimeAdapter()

    refused = adapter.unload()
    assert refused['success'] is False and refused['kept_loaded'] is True
    assert calls == []

    forced = adapter.unload(force=True)
    assert forced['success'] is True
    assert 'terminate' in calls


def test_unload_allowed_without_keep_loaded(monkeypatch):
    monkeypatch.setattr(fw, '_runtime_profile', lambda: {})
    monkeypatch.setattr(fw.FasterWhisperRuntimeAdapter, '_request', lambda self, *a, **k: {'success': True})
    monkeypatch.setattr(fw.FasterWhisperRuntimeAdapter, '_terminate', lambda self: None)
    assert fw.FasterWhisperRuntimeAdapter().unload()['success'] is True


def test_transcribe_loads_default_model_on_demand(tmp_path, monkeypatch):
    model = _model_dir(tmp_path)
    monkeypatch.setattr(fw, '_runtime_profile', lambda: {'default_model': str(model)})
    monkeypatch.setattr(fw, '_PROCESS', None)
    monkeypatch.setattr(fw, '_PORT', 0)
    monkeypatch.setattr(fw, '_ACTIVE_MODEL', '')
    loads = []

    class _Proc:
        pid = 4242

        @staticmethod
        def poll():
            return None

    def fake_load(self, payload):
        loads.append(payload['path'])
        fw._PROCESS = _Proc()
        fw._PORT = 9999
        fw._ACTIVE_MODEL = payload['path']
        return {'success': True}

    monkeypatch.setattr(fw.FasterWhisperRuntimeAdapter, 'load', fake_load)
    monkeypatch.setattr(
        fw.FasterWhisperRuntimeAdapter,
        '_request',
        lambda self, method, path, *a, **k: {'success': True, 'text': 'hello'},
    )
    result = fw.FasterWhisperRuntimeAdapter().transcribe(b'RIFF....')
    assert result == {'success': True, 'text': 'hello'}
    assert loads == [str(model.resolve())]


def test_transcribe_reports_why_on_demand_load_failed(monkeypatch, tmp_path):
    monkeypatch.setattr(fw, '_runtime_profile', lambda: {})
    monkeypatch.setattr(fw, 'ROOT', tmp_path)
    monkeypatch.setattr(fw, '_PROCESS', None)
    monkeypatch.setattr(fw, '_PORT', 0)
    result = fw.FasterWhisperRuntimeAdapter().transcribe(b'RIFF')
    assert result['success'] is False
    assert 'default model did not load' in result['error']


def test_config_save_keeps_keep_loaded():
    """PUT /api/config runs every runtimes[] row through normalize_runtime (OMAN, 19 Dec: True -> None)."""
    from core.config import normalize_runtime

    assert normalize_runtime({'runtime_id': 'faster-whisper', 'keep_loaded': True})['keep_loaded'] is True
    assert 'keep_loaded' not in normalize_runtime({'runtime_id': 'faster-whisper'})
