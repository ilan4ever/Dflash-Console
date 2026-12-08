"""Tests for reading DeepSeek Harness session logs."""

from __future__ import annotations

import json

from core import harness_usage as hu


def _msg(provider, model, inp, out, cached=0, t=1_796_000_000_000):
    usage = {'inputTokens': inp, 'outputTokens': out, 'totalTokens': inp + out + cached}
    if cached:
        usage['cacheReadTokens'] = cached
    return json.dumps({'type': 'assistant/message', 'time': t,
                       'data': {'usage': usage, 'message': {'role': 'assistant', 'source': {'kind': 'model', 'provider': provider, 'model': model}}}})


def test_parse_session_counts_cache_and_routes():
    text = '\n'.join([
        _msg('dflash', 'strata-qwen', 100, 10, cached=900),
        _msg('deepseek-official', 'deepseek-flash', 50, 5),
        json.dumps({'type': 'user/message', 'data': {'usage': 1}}),
        'not json',
    ])
    rows = hu.parse_session(text, workspace='Autobot-js-dev')
    assert len(rows) == 2
    local, cloud = rows
    assert local['route'] == 'local' and local['prompt_tokens'] == 1000 and local['cached_tokens'] == 900
    assert local['total_tokens'] == 1010
    assert cloud['route'] == 'cloud' and cloud['total_tokens'] == 55
    assert local['workspace'] == 'Autobot-js-dev'


def test_workspace_folder_names():
    assert hu._workspace_name('--C-dev-Autobot-js-dev--') == 'Autobot-js-dev'
    assert hu._workspace_name('--D-backup-dev-stable-AI-Tools-bu--') == 'D-backup-dev-stable-AI-Tools-bu'


def test_reads_compressed_logs(tmp_path):
    try:
        from compression import zstd
        compress = zstd.compress
    except ImportError:
        import zstandard
        compress = zstandard.ZstdCompressor().compress

    folder = tmp_path / '--C-dev-proj--' / 'session-1'
    folder.mkdir(parents=True)
    (folder / 'session.v4.jsonl.zstd').write_bytes(compress(_msg('omniroute', 'glm', 7, 3).encode()))
    rows = list(hu.iter_usage_rows([tmp_path]))
    assert rows and rows[0]['provider'] == 'omniroute' and rows[0]['route'] == 'cloud' and rows[0]['workspace'] == 'proj'
