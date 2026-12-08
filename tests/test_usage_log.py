"""Tests for the persistent gateway token usage log."""

from __future__ import annotations

import json

from core import usage_log


def test_normalize_usage_reads_openai_llama_and_deepseek_fields():
    assert usage_log.normalize_usage(
        {'prompt_tokens': 10, 'completion_tokens': 5, 'prompt_tokens_details': {'cached_tokens': 4}}
    ) == {'prompt_tokens': 10, 'cached_tokens': 4, 'completion_tokens': 5, 'total_tokens': 15}
    deepseek = usage_log.normalize_usage(
        {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120, 'prompt_cache_hit_tokens': 64}
    )
    assert deepseek['cached_tokens'] == 64
    assert deepseek['total_tokens'] == 120
    assert usage_log.normalize_usage(None)['total_tokens'] is None


def test_usage_from_stream_tail_takes_the_usage_chunk():
    raw = (
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\n'
        b'data: [DONE]\n\n'
    )
    assert usage_log.usage_from_response_bytes(raw, stream=True) == {'prompt_tokens': 7, 'completion_tokens': 2}
    assert usage_log.usage_from_response_bytes(b'data: [DONE]\n\n', stream=True) is None


def test_usage_from_json_body():
    body = json.dumps({'choices': [], 'usage': {'prompt_tokens': 3}}).encode()
    assert usage_log.usage_from_response_bytes(body, stream=False) == {'prompt_tokens': 3}
    assert usage_log.usage_from_response_bytes(b'not json', stream=False) is None


def test_request_usage_body_only_touches_streaming_requests():
    streaming = json.loads(usage_log.request_usage_body(b'{"stream": true, "model": "m"}'))
    assert streaming['stream_options'] == {'include_usage': True}
    kept = b'{"stream": true, "stream_options": {"include_usage": false}}'
    assert usage_log.request_usage_body(kept) == kept
    plain = b'{"model": "m"}'
    assert usage_log.request_usage_body(plain) == plain
    assert usage_log.request_usage_body(b'garbage') == b'garbage'


def test_record_and_summarize_by_app_and_route(tmp_path):
    path = tmp_path / 'usage.jsonl'
    usage_log.record_usage(app='DeepSeek Harness', model='strata', route='external',
                           usage={'prompt_tokens': 100, 'completion_tokens': 10}, now=1_000, path=path)
    usage_log.record_usage(app='DeepSeek Harness', model='deepseek-flash', route='cloud',
                           usage={'prompt_tokens': 50, 'completion_tokens': 5, 'prompt_cache_hit_tokens': 40},
                           now=2_000, path=path)
    usage_log.record_usage(app='Cursor', model='strata', route='external', usage=None, now=3_000, path=path)

    rows = list(usage_log.iter_usage_rows(path))
    assert len(rows) == 3
    by_app = usage_log.summarize_usage(rows, by=['app'])
    harness = next(g for g in by_app['groups'] if g['app'] == 'DeepSeek Harness')
    assert harness['requests'] == 2
    assert harness['total_tokens'] == 165
    assert harness['cached_tokens'] == 40
    cursor = next(g for g in by_app['groups'] if g['app'] == 'Cursor')
    assert cursor['unreported'] == 1
    assert by_app['totals']['requests'] == 3

    by_route = usage_log.summarize_usage(rows, by=['route', 'nonsense'])
    assert by_route['by'] == ['route']
    assert {g['route'] for g in by_route['groups']} == {'external', 'cloud'}

    recent = list(usage_log.iter_usage_rows(path, since=1_500))
    assert [r['model'] for r in recent] == ['deepseek-flash', 'strata']


def test_record_usage_never_raises(tmp_path):
    blocked = tmp_path / 'file'
    blocked.write_text('x')
    assert usage_log.record_usage(app='a', model='m', route='local', path=blocked / 'usage.jsonl') is None


def test_gateway_metered_stream_passes_chunks_through_and_logs(tmp_path, monkeypatch):
    import asyncio

    from api import gateway

    monkeypatch.setattr(usage_log, 'LOG_PATH', tmp_path / 'usage.jsonl')
    chunks = [
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}\n\n',
        b'data: [DONE]\n\n',
    ]

    async def source():
        for chunk in chunks:
            yield chunk

    async def collect():
        meta = {'app': 'Test App', 'model': 'm', 'route': 'local', 'target': 's'}
        return [c async for c in gateway._metered_stream(source(), meta, 0.0)]

    assert asyncio.run(collect()) == chunks
    rows = list(usage_log.iter_usage_rows(tmp_path / 'usage.jsonl'))
    assert len(rows) == 1
    assert rows[0]['app'] == 'Test App'
    assert rows[0]['total_tokens'] == 15
    assert rows[0]['stream'] is True


def test_usage_chunk_filter_hides_only_the_usage_only_chunk():
    from core.usage_log import UsageChunkFilter

    text = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
    final = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    usage = b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
    done = b'data: [DONE]\n\n'
    stream = text + final + usage + done
    f = UsageChunkFilter()
    # Split mid-event to check buffering across chunk boundaries.
    out = b''.join(f.feed(stream[i:i + 7]) for i in range(0, len(stream), 7)) + f.flush()
    assert out == text + final + done


def test_usage_chunk_filter_keeps_usage_on_a_chunk_with_choices():
    from core.usage_log import UsageChunkFilter

    event = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":5}}\n\n'
    f = UsageChunkFilter()
    assert f.feed(event) + f.flush() == event


def test_metered_stream_hides_added_usage_chunk_but_still_records_it(monkeypatch):
    import asyncio
    import time

    from api import gateway

    recorded = []
    monkeypatch.setattr(
        gateway, '_record_gateway_usage',
        lambda meta, raw, **kw: recorded.append(raw),
    )
    usage = b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
    parts = [b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n', usage, b'data: [DONE]\n\n']

    async def source():
        for part in parts:
            yield part

    async def collect(hide):
        stream = gateway._metered_stream(source(), {'app': 'x'}, time.monotonic(), hide_usage_chunk=hide)
        return b''.join([chunk async for chunk in stream])

    assert asyncio.run(collect(True)) == parts[0] + parts[2]
    assert usage in recorded[-1]
    assert asyncio.run(collect(False)) == b''.join(parts)


def test_usage_from_completion_prefers_usage_then_timings():
    from core.usage_log import usage_from_completion

    assert usage_from_completion({'usage': {'prompt_tokens': 3}}) == {'prompt_tokens': 3}
    got = usage_from_completion({'timings': {'prompt_n': 10, 'predicted_n': 4, 'cache_n': 90}})
    assert got == {'prompt_tokens': 100, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 90}}
    assert usage_from_completion({'timings': {}}) is None
    assert usage_from_completion(None) is None
