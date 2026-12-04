from pathlib import Path

from core import speech_models


def test_status_reports_missing_models(tmp_path, monkeypatch):
    monkeypatch.setattr(speech_models, 'STT_MODELS_DIR', tmp_path / 'stt')
    monkeypatch.setattr(speech_models, 'PIPER_VOICES_DIR', tmp_path / 'voices')
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path / 'none'))
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.setattr(speech_models.Path, 'home', staticmethod(lambda: tmp_path / 'nohome'))
    st = speech_models.status(stt_health={'running': False}, voices=[{'id': 'en_US-lessac-medium'}])
    assert st['stt']['models'] == []
    assert st['stt']['loaded'] is False
    assert st['stt']['recommended']['ready'] is False
    assert st['tts']['recommended']['id'] == 'en_US-amy-medium'
    assert st['tts']['recommended']['ready'] is False
    assert st['tts']['voices'] == ['en_US-lessac-medium']


def _fw_dir(path):
    path.mkdir(parents=True)
    (path / 'model.bin').write_bytes(b'x')
    return path


def test_base_en_listed_first_from_console_and_hf_cache(tmp_path, monkeypatch):
    own = tmp_path / 'own'
    _fw_dir(own / 'faster-whisper-small.en')
    hub = tmp_path / 'hub'
    _fw_dir(hub / 'models--Systran--faster-whisper-base.en' / 'snapshots' / 'abc')
    monkeypatch.setattr(speech_models, 'STT_MODELS_DIR', own)
    monkeypatch.setenv('HF_HUB_CACHE', str(hub))
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.setattr(speech_models.Path, 'home', staticmethod(lambda: tmp_path / 'nohome'))
    names = [m['name'] for m in speech_models.stt_models()]
    assert names == ['faster-whisper-base.en', 'faster-whisper-small.en']


def test_folder_without_model_bin_is_ignored(tmp_path, monkeypatch):
    own = tmp_path / 'own'
    (own / 'broken').mkdir(parents=True)
    monkeypatch.setattr(speech_models, 'STT_MODELS_DIR', own)
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path / 'none'))
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.setattr(speech_models.Path, 'home', staticmethod(lambda: tmp_path / 'nohome'))
    assert speech_models.stt_models() == []


def test_download_skips_when_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(speech_models, 'PIPER_VOICES_DIR', tmp_path)
    for _url, name in speech_models.RECOMMENDED['tts']['files']:
        (tmp_path / name).write_bytes(b'x')
    assert speech_models.start_download('tts')['already_installed'] is True
    assert speech_models.start_download('nope')['success'] is False
