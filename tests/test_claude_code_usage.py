"""Tests for reading Claude Code's local session logs."""

from __future__ import annotations

import json

from core import claude_code_usage as ccu


def _line(mid, model='claude-opus-5-5', ts='2026-12-04T05:00:00Z', **usage):
    return json.dumps({'timestamp': ts, 'requestId': 'r-' + mid, 'cwd': 'C:\\dev\\proj',
                       'message': {'id': mid, 'model': model, 'usage': usage}}) + '\n'


def test_reads_dedupes_and_sums(tmp_path):
    proj = tmp_path / 'projects' / 'C--dev-proj'
    proj.mkdir(parents=True)
    (proj / 's1.jsonl').write_text(
        _line('m1', input_tokens=10, output_tokens=5, cache_read_input_tokens=100)
        + _line('m1', input_tokens=10, output_tokens=5, cache_read_input_tokens=100)  # repeated block
        + _line('m2', model='claude-sonnet-5-5', input_tokens=1, output_tokens=2, cache_creation_input_tokens=50)
        + _line('m3', model='<synthetic>', input_tokens=9)
        + '{"type":"user","message":{"content":"hi"}}\n' + 'not json\n',
        encoding='utf-8',
    )
    rows = list(ccu.iter_usage_rows([tmp_path / 'projects']))
    assert len(rows) == 2
    by_model = ccu.summarize(rows, by=['model'])
    opus = next(g for g in by_model['groups'] if g['model'] == 'claude-opus-5-5')
    assert opus['total_tokens'] == 115
    assert by_model['totals']['total_tokens'] == 168
    assert by_model['totals']['messages'] == 2
    assert rows[0]['project'] == 'C:\\dev\\proj'


def test_since_filter_and_missing_roots(tmp_path):
    proj = tmp_path / 'p' / 'x'
    proj.mkdir(parents=True)
    (proj / 's.jsonl').write_text(_line('a', ts='2020-01-01T00:00:00Z', input_tokens=1), encoding='utf-8')
    assert list(ccu.iter_usage_rows([tmp_path / 'p'], since=1_700_000_000)) == []
    assert list(ccu.iter_usage_rows([tmp_path / 'nope'])) == []
    assert ccu.summarize([], by=['bogus'])['by'] == ['day']


def test_rereads_only_appended_lines(tmp_path):
    proj = tmp_path / 'projects' / 'C--dev-proj'
    proj.mkdir(parents=True)
    log = proj / 's-append.jsonl'
    first = _line('a1', input_tokens=1, output_tokens=1)
    half = _line('a2', input_tokens=2, output_tokens=2)
    log.write_bytes(first.encode() + half.encode()[:20])  # last line still being written
    assert [r['input_tokens'] for r in ccu.iter_usage_rows([tmp_path / 'projects'])] == [1]
    with log.open('ab') as fh:
        fh.write(half.encode()[20:])
    assert [r['input_tokens'] for r in ccu.iter_usage_rows([tmp_path / 'projects'])] == [1, 2]
    log.write_bytes(_line('b1', input_tokens=7).encode())  # replaced with a shorter file
    assert [r['input_tokens'] for r in ccu.iter_usage_rows([tmp_path / 'projects'])] == [7]


def test_counts_subagent_logs(tmp_path):
    proj = tmp_path / 'projects' / 'C--dev-proj'
    sub = proj / 'sess-1' / 'subagents'
    sub.mkdir(parents=True)
    (proj / 'sess-1.jsonl').write_text(_line('p1', input_tokens=1), encoding='utf-8')
    (sub / 'agent-x.jsonl').write_text(_line('s1', input_tokens=5), encoding='utf-8')
    rows = list(ccu.iter_usage_rows([tmp_path / 'projects']))
    assert sorted(r['input_tokens'] for r in rows) == [1, 5]
