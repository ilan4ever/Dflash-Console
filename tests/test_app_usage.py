"""Tests for per-app usage reports."""

from __future__ import annotations

from core import app_usage


def _row(route, provider, model, total, day='2026-12-04'):
    return {'route': route, 'provider': provider, 'model': model, 'day': day, 'ts': 1.0,
            'prompt_tokens': total - 1, 'cached_tokens': 0, 'completion_tokens': 1, 'total_tokens': total}


def test_report_kinds_and_breakdowns():
    mixed = app_usage.build_report('H', 'x', [_row('local', 'dflash', 'strata', 100), _row('cloud', 'deepseek', 'flash', 50)])
    assert mixed['kind'] == 'mixed'
    assert mixed['totals']['total_tokens'] == 150
    assert [p['provider'] for p in mixed['by_provider']] == ['dflash', 'deepseek']
    assert app_usage.build_report('C', 'x', [_row('cloud', 'a', 'm', 5)])['kind'] == 'cloud'
    assert app_usage.build_report('L', 'x', [_row('external', 'strata', 'm', 5)])['kind'] == 'local'
    assert app_usage.build_report('E', 'x', [])['kind'] == 'none'


def test_claude_rows_count_cache_in_prompt():
    rows = list(app_usage.claude_rows([{'ts': 1, 'day': 'd', 'model': 'opus', 'input_tokens': 10, 'output_tokens': 5,
                                         'cache_creation_input_tokens': 20, 'cache_read_input_tokens': 100}]))
    assert rows[0]['prompt_tokens'] == 130 and rows[0]['cached_tokens'] == 100 and rows[0]['total_tokens'] == 135


def test_log_source_apps_are_not_double_counted():
    assert app_usage._is_log_app('DeepSeek Harness')
    assert app_usage._is_log_app('deepseek harness')
    assert not app_usage._is_log_app('Autobot')


def test_build_all_survives_missing_sources(monkeypatch, tmp_path):
    from core import claude_code_usage, harness_usage, usage_log
    monkeypatch.setattr(usage_log, 'LOG_PATH', tmp_path / 'usage.jsonl')
    usage_log.record_usage(app='Autobot', model='gemma', route='local', usage={'prompt_tokens': 3, 'completion_tokens': 2})
    usage_log.record_usage(app='DeepSeek Harness', model='strata', route='external', usage={'prompt_tokens': 9})
    monkeypatch.setattr(harness_usage, 'default_roots', lambda: [])
    monkeypatch.setattr(claude_code_usage, 'default_roots', lambda: [])
    out = app_usage.build_all(days=0)
    assert [r['app'] for r in out['apps']] == ['Autobot']
    assert out['totals']['total_tokens'] == 5 and out['local_tokens'] == 5 and out['errors'] == {}
