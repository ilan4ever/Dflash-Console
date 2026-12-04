from pathlib import Path

from core import speech_models


def test_status_reports_missing_models(tmp_path, monkeypatch):
    monkeypatch.setattr(speech_models, 'STT_MODELS_DIR', tmp_path / 'stt')
    monkeypatch.setattr(speech_models, 'PIPER_VOICES_DIR', tmp_path / 'voices')
    st = speech_models.status(stt_health={'running': False}, voices=[{'id': 'en_US-lessac-medium'}])
    assert st['stt']['models'] == []
    assert st['stt']['loaded'] is False
    assert st['stt']['recommended']['ready'] is False
    assert st['tts']['recommended']['id'] == 'en_US-amy-medium'
    assert st['tts']['recommended']['ready'] is False
    assert st['tts']['voices'] == ['en_US-lessac-medium']


def test_recommended_whisper_listed_first(tmp_path, monkeypatch):
    folder = tmp_path / 'stt'
    folder.mkdir()
    (folder / 'aaa-small.bin').write_bytes(b'x')
    (folder / 'ggml-large-v3-turbo.bin').write_bytes(b'xx')
    monkeypatch.setattr(speech_models, 'STT_MODELS_DIR', folder)
    models = speech_models.stt_models()
    assert [m['name'] for m in models] == ['ggml-large-v3-turbo.bin', 'aaa-small.bin']


def test_configured_model_included_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(speech_models, 'STT_MODELS_DIR', tmp_path / 'none')
    other = tmp_path / 'whisper.gguf'
    other.write_bytes(b'x')
    assert [m['name'] for m in speech_models.stt_models(str(other))] == ['whisper.gguf']
    assert speech_models.stt_models(str(tmp_path / 'missing.gguf')) == []


def test_download_skips_when_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(speech_models, 'PIPER_VOICES_DIR', tmp_path)
    for _url, name in speech_models.RECOMMENDED['tts']['files']:
        (tmp_path / name).write_bytes(b'x')
    assert speech_models.start_download('tts')['already_installed'] is True
    assert speech_models.start_download('nope')['success'] is False
