"""Settings poll cost: real access-log lines from an install left open on Settings.

[2026-12-24 10:35:33] GET /api/hardware -> 200 (15249.48 ms) client=DFlash Console
[2026-12-24 10:35:49] GET /api/hardware -> 200 (15110.9 ms) client=DFlash Console

Every call walked every model library again (one of them held 48,000 files).
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi import HTTPException

from api import app
from core import hardware_info, library_import, local_models, model_discovery, model_paths


@pytest.fixture
def libraries(monkeypatch, tmp_path):
    calls: list[str] = []
    delay = {'seconds': 0.0}

    def scan(path, preset='custom'):
        calls.append(str(path))
        time.sleep(delay['seconds'])
        return {'exists': True, 'model_count': len(calls), 'size_gb': 1.0}

    monkeypatch.setattr(model_discovery, 'summarize_library_path', scan)
    getattr(model_discovery, '_SUMMARY_CACHE', {}).clear()
    monkeypatch.setattr(hardware_info, 'query_gpu_devices', lambda: [])
    monkeypatch.setattr(hardware_info, 'get_cpu_info_payload', lambda: {})
    monkeypatch.setattr(hardware_info, 'get_system_stats_payload', lambda: {
        'gpus': [], 'ram_used_gb': 12.5, 'ram_total_gb': 64.0, 'ram_percent': 20,
    })
    row = {'id': 'big', 'path': str(tmp_path), 'preset': 'custom'}
    monkeypatch.setattr(model_paths, 'get_model_libraries', lambda cfg=None: [dict(row)])
    monkeypatch.setattr(model_paths, 'get_download_library', lambda cfg=None: dict(row))
    yield calls, delay
    getattr(model_discovery, '_SUMMARY_CACHE', {}).clear()


def payload():
    return hardware_info.get_hardware_payload(cfg={'servers': []})


def test_repeated_polls_scan_the_library_once(libraries):
    calls, _ = libraries
    rows = [payload()['model_libraries'][0] for _ in range(5)]
    assert len(calls) == 1
    assert all(row['model_count'] == 1 for row in rows)


def test_simultaneous_callers_share_one_scan(libraries):
    calls, delay = libraries
    delay['seconds'] = 0.3
    threads = [threading.Thread(target=payload) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1


def test_an_old_answer_is_served_at_once_and_renewed_in_the_background(libraries):
    calls, delay = libraries
    payload()
    for entry in model_discovery._SUMMARY_CACHE.values():
        entry['expires'] = 0.0
    delay['seconds'] = 0.4
    started = time.monotonic()
    rows = [payload()['model_libraries'][0]['model_count'] for _ in range(3)]
    assert time.monotonic() - started < 0.3
    assert rows == [1, 1, 1]
    deadline = time.monotonic() + 5
    while payload()['model_libraries'][0]['model_count'] != 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert payload()['model_libraries'][0]['model_count'] == 2
    assert len(calls) == 2


def test_a_slow_library_is_rescanned_less_often():
    assert model_discovery.summary_ttl(0.01) == 30
    assert model_discovery.summary_ttl(15) == 600


def test_a_failed_first_scan_is_not_cached(libraries, monkeypatch):
    def broken(path, preset='custom'):
        raise PermissionError('denied')

    good = model_discovery.summarize_library_path
    monkeypatch.setattr(model_discovery, 'summarize_library_path', broken)
    with pytest.raises(PermissionError):
        payload()
    monkeypatch.setattr(model_discovery, 'summarize_library_path', good)
    assert payload()['model_libraries'][0]['model_count'] == 1


def test_ram_is_not_overwritten_by_library_rows(libraries):
    assert payload()['ram'] == {'used_gb': 12.5, 'total_gb': 64.0, 'percent': 20}


# Stale counts after a change.  The page was given 3 models while 4 were on disk:
# 1798089468.19 GET /api/hardware 2ms concurrent=1 counts=[3]


def count():
    return payload()['model_libraries'][0]['model_count']


def test_a_fourth_model_is_counted_after_the_catalog_is_told(monkeypatch, tmp_path):
    for index in range(3):
        (tmp_path / f'model-{index}.gguf').write_bytes(b'GGUF')
    model_discovery._SUMMARY_CACHE.clear()
    monkeypatch.setattr(hardware_info, 'query_gpu_devices', lambda: [])
    monkeypatch.setattr(hardware_info, 'get_cpu_info_payload', lambda: {})
    monkeypatch.setattr(hardware_info, 'get_system_stats_payload', lambda: {'gpus': []})
    row = {'id': 'lib', 'path': str(tmp_path), 'preset': 'custom'}
    monkeypatch.setattr(model_paths, 'get_model_libraries', lambda cfg=None: [dict(row)])
    monkeypatch.setattr(model_paths, 'get_download_library', lambda cfg=None: dict(row))
    assert count() == 3
    added = tmp_path / 'model-3.gguf'
    added.write_bytes(b'GGUF')
    # What every download, delete, cleanup and ?refresh=true already calls.
    local_models.invalidate_model_catalog_cache()
    assert count() == 4
    added.unlink()
    local_models.invalidate_model_catalog_cache()
    assert count() == 3
    model_discovery._SUMMARY_CACHE.clear()


def test_a_scan_running_while_files_change_is_not_kept(libraries):
    calls, delay = libraries
    delay['seconds'] = 0.4
    early = threading.Thread(target=payload)
    early.start()
    deadline = time.monotonic() + 5
    while not calls and time.monotonic() < deadline:
        time.sleep(0.01)
    local_models.invalidate_model_catalog_cache()
    early.join()
    assert count() == 2


@pytest.mark.parametrize('fails', [False, True])
def test_a_folder_import_renews_the_count(libraries, monkeypatch, fails):
    def fake_import(path, **kwargs):
        if fails:
            raise OSError('disk full after some files were moved')
        return {'success': True}

    monkeypatch.setattr(library_import, 'import_library_folder', fake_import)
    assert count() == 1
    try:
        app.model_library_import(app.LibraryImportRequest(path='anywhere'))
    except HTTPException:
        assert fails
    assert count() == 2


def test_a_manual_library_rescan_renews_the_count(libraries, monkeypatch):
    monkeypatch.setattr(model_discovery, 'scan_for_preset', lambda *a, **k: {'success': True})
    assert count() == 1
    app.scan_model_libraries(preset='custom', q='')
    assert count() == 2
