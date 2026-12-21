"""Low data mode (phone hotspot): the background Hugging Face catalog work stays off; a search by hand still works."""

from __future__ import annotations

import json

import pytest

from core import hf_catalog_cache as cache
from core import hf_catalog_index as index


@pytest.fixture
def flag(tmp_path, monkeypatch):
    path = tmp_path / 'low-data.json'
    monkeypatch.setenv('DFLASH_LOW_DATA_FILE', str(path))
    return path


def test_flag_reads_on_off_missing_and_broken(flag):
    from core.low_data import low_data_on

    assert low_data_on() is False
    flag.write_text(json.dumps({'on': True}), encoding='utf-8')
    assert low_data_on() is True
    flag.write_text(json.dumps({'on': False}), encoding='utf-8')
    assert low_data_on() is False
    flag.write_text('{broken', encoding='utf-8')
    assert low_data_on() is False


def test_periodic_warm_makes_no_request_while_low_data_is_on(flag, monkeypatch):
    calls = []
    monkeypatch.setattr(cache, 'search_with_cache', lambda **kw: calls.append(kw['category']) or {})
    monkeypatch.setattr(cache, '_cache_supported_from_subcaches', lambda **kw: True)
    flag.write_text(json.dumps({'on': True}), encoding='utf-8')
    cache.warm_hf_catalog_cache()
    assert calls == []
    flag.write_text(json.dumps({'on': False}), encoding='utf-8')
    cache.warm_hf_catalog_cache()
    assert sorted(calls) == sorted(cache._WARM_CATEGORIES)


def test_stale_background_refresh_is_skipped(flag, monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, **kw):
            started.append(kw['name'])

        def start(self):
            pass

    monkeypatch.setattr(cache.threading, 'Thread', FakeThread)
    monkeypatch.setattr(cache, '_refreshing', set())
    flag.write_text(json.dumps({'on': True}), encoding='utf-8')
    cache._schedule_refresh('k', dict)
    cache._schedule_detail_refresh('a/b', 'dflash', dict)
    assert started == []
    assert cache._refreshing == set()
    flag.write_text(json.dumps({'on': False}), encoding='utf-8')
    cache._schedule_refresh('k', dict)
    assert len(started) == 1


def test_index_build_is_skipped_and_keeps_its_place(flag, monkeypatch):
    touched = []
    monkeypatch.setattr(index, '_connect', lambda: touched.append('db'))
    monkeypatch.setattr(index, '_fetch_source_pages', lambda source: touched.append(source['id']))
    flag.write_text(json.dumps({'on': True}), encoding='utf-8')
    index.build_hf_catalog_index(force=True)
    assert touched == []
