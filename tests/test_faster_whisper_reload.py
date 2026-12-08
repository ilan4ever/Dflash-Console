from core.runtimes import faster_whisper as fw


class _Alive:
    def poll(self):
        return None


def test_same_model_is_not_reloaded(tmp_path, monkeypatch):
    model = tmp_path / 'faster-whisper-base.en'
    model.mkdir()
    (model / 'model.bin').write_bytes(b'x')
    monkeypatch.setattr(fw, '_PROCESS', _Alive())
    monkeypatch.setattr(fw, '_ACTIVE_MODEL', str(model.resolve()))
    monkeypatch.setattr(fw, '_PORT', 8912)
    adapter = fw.FasterWhisperRuntimeAdapter()
    monkeypatch.setattr(adapter, '_ensure_worker', lambda: (_ for _ in ()).throw(AssertionError('reloaded')))
    result = adapter.load({'path': str(model)})
    assert result['success'] and result['already_loaded'] and result['port'] == 8912
