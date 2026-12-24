"""Settings poll cost: real access-log lines from an install left open on Settings.

[2026-12-24 10:35:33] GET /api/hardware -> 200 (15249.48 ms) client=DFlash Console
[2026-12-24 10:35:49] GET /api/hardware -> 200 (15110.9 ms) client=DFlash Console

Every call walked every model library again (one of them held 48,000 files).
"""

from __future__ import annotations

import threading
import time

import pytest

from core import hardware_info, model_discovery, model_paths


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
