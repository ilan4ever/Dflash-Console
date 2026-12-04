"""Persistent per-request token usage log for the OpenAI gateway.

Every chat completion that passes through the gateway (local engine, external
launcher such as Strata, or cloud provider) appends one JSON line to
``logs/usage.jsonl`` once the response has finished.  Each line records who
asked (client label), which model answered, the route (``local``, ``external``
or ``cloud``) and the token counts the upstream reported.  The log survives
restarts, so totals can be summed per app, model or day with
:func:`summarize_usage`.

Writing never raises: a broken log must not break a chat response.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from core.log_utils import rotate_log

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / 'logs' / 'usage.jsonl'
LOG_MAX_BYTES = 20 * 1024 * 1024
LOG_BACKUPS = 5
# Usage arrives in the last SSE chunks; keep only this much of a stream.
STREAM_TAIL_BYTES = 64 * 1024

_lock = threading.Lock()

GROUP_KEYS = ('app', 'model', 'route', 'day', 'target')


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_usage(usage: dict[str, Any] | None) -> dict[str, int | None]:
    """Map OpenAI, llama-server and DeepSeek usage fields to one shape."""
    usage = usage if isinstance(usage, dict) else {}
    prompt = _as_int(usage.get('prompt_tokens'))
    completion = _as_int(usage.get('completion_tokens'))
    total = _as_int(usage.get('total_tokens'))
    cached = None
    details = usage.get('prompt_tokens_details')
    if isinstance(details, dict):
        cached = _as_int(details.get('cached_tokens'))
    if cached is None:
        # DeepSeek API
        cached = _as_int(usage.get('prompt_cache_hit_tokens'))
    if total is None and (prompt is not None or completion is not None):
        total = (prompt or 0) + (completion or 0)
    return {
        'prompt_tokens': prompt,
        'cached_tokens': cached,
        'completion_tokens': completion,
        'total_tokens': total,
    }


def usage_from_response_bytes(raw: bytes, *, stream: bool) -> dict[str, Any] | None:
    """Return the ``usage`` object from a JSON body or the tail of an SSE stream."""
    if not raw:
        return None
    if not stream:
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        usage = parsed.get('usage') if isinstance(parsed, dict) else None
        return usage if isinstance(usage, dict) else None
    found: dict[str, Any] | None = None
    for line in raw.decode('utf-8', errors='replace').splitlines():
        if not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if not payload or payload == '[DONE]':
            continue
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get('usage'), dict):
            found = parsed['usage']
    return found


def request_usage_body(body: bytes) -> bytes:
    """Ask a streaming upstream to send a final usage chunk.

    Sets ``stream_options.include_usage`` only when the request streams and the
    client did not set it.  Returns *body* unchanged when it is not a JSON
    object.
    """
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return body
    if not isinstance(payload, dict) or payload.get('stream') is not True:
        return body
    options = payload.get('stream_options')
    if not isinstance(options, dict):
        options = {}
    if 'include_usage' in options:
        return body
    options['include_usage'] = True
    payload['stream_options'] = options
    return json.dumps(payload).encode('utf-8')


# Header the gateway sets on chats it forwards to an engine route after
# logging them itself, so the engine route does not log them a second time.
LOGGED_HEADER = 'X-DFlash-Usage-Logged'


def usage_from_completion(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Usage of one finished chat: its ``usage`` block, else llama-server ``timings``."""
    if not isinstance(payload, dict):
        return None
    usage = payload.get('usage')
    if isinstance(usage, dict) and usage:
        return usage
    timings = payload.get('timings')
    if not isinstance(timings, dict):
        return None
    prompt = _as_int(timings.get('prompt_n'))
    output = _as_int(timings.get('predicted_n'))
    cached = _as_int(timings.get('cache_n')) or 0
    if prompt is None and output is None:
        return None
    return {
        'prompt_tokens': (prompt or 0) + cached,
        'completion_tokens': output or 0,
        'prompt_tokens_details': {'cached_tokens': cached},
    }


def _is_usage_only_event(event: bytes) -> bool:
    """True for the extra SSE chunk ``include_usage`` adds: usage, no choices."""
    for line in event.decode('utf-8', errors='replace').splitlines():
        if not line.startswith('data:'):
            continue
        try:
            parsed = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            return False
        return (
            isinstance(parsed, dict)
            and isinstance(parsed.get('usage'), dict)
            and not parsed.get('choices')
        )
    return False


class UsageChunkFilter:
    """Drop the usage-only SSE chunk from a stream whose client did not ask for it.

    The gateway sets ``include_usage`` on streams to count tokens.  That makes
    the upstream send one more chunk with ``"choices": []``, which clients that
    read ``choices[0]`` from every chunk would trip over.  Everything else passes
    through unchanged, split only at event boundaries.
    """

    _SEPARATORS = (b'\r\n\r\n', b'\n\n')

    def __init__(self) -> None:
        self._buffer = bytearray()

    def _next_boundary(self) -> int:
        ends = []
        for sep in self._SEPARATORS:
            index = self._buffer.find(sep)
            if index >= 0:
                ends.append(index + len(sep))
        return min(ends) if ends else -1

    def feed(self, chunk: bytes) -> bytes:
        self._buffer.extend(chunk)
        out = bytearray()
        while True:
            end = self._next_boundary()
            if end < 0:
                break
            event = bytes(self._buffer[:end])
            del self._buffer[:end]
            if not _is_usage_only_event(event):
                out.extend(event)
        return bytes(out)

    def flush(self) -> bytes:
        rest = bytes(self._buffer)
        self._buffer.clear()
        return b'' if rest and _is_usage_only_event(rest) else rest


def record_usage(
    *,
    app: str,
    model: str,
    route: str,
    target: str = '',
    source: str = '',
    process: str = '',
    usage: dict[str, Any] | None = None,
    status: int = 200,
    duration_ms: float = 0.0,
    stream: bool = False,
    now: float | None = None,
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Append one finished request to the usage log and return the row."""
    try:
        stamp = time.time() if now is None else float(now)
        tokens = normalize_usage(usage)
        row: dict[str, Any] = {
            'ts': round(stamp, 3),
            'day': time.strftime('%Y-%m-%d', time.localtime(stamp)),
            'app': str(app or 'unknown'),
            'model': str(model or ''),
            'route': str(route or 'local'),
            'target': str(target or ''),
            # The calling program: its C:\dev project folder and exe name.
            'source': str(source or ''),
            'process': str(process or ''),
            'status': int(status or 0),
            'stream': bool(stream),
            'duration_ms': round(float(duration_ms or 0.0), 1),
            'usage_reported': usage is not None,
            **tokens,
        }
        log_path = path or LOG_PATH
        with _lock:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            rotate_log(log_path, max_bytes=LOG_MAX_BYTES, backups=LOG_BACKUPS)
            with log_path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        return row
    except Exception:
        return None


def iter_usage_rows(path: Path | None = None, *, since: float | None = None) -> Iterator[dict[str, Any]]:
    """Yield logged rows, oldest file first, including rotated backups."""
    log_path = path or LOG_PATH
    files = [log_path.with_name(f'{log_path.name}.{i}') for i in range(LOG_BACKUPS, 0, -1)]
    files.append(log_path)
    for file in files:
        if not file.is_file():
            continue
        with file.open('r', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                if since is not None and float(row.get('ts') or 0) < since:
                    continue
                yield row


def summarize_usage(rows: Iterable[dict[str, Any]], *, by: Iterable[str] = ('app',)) -> dict[str, Any]:
    """Sum token counts grouped by the given row fields (see :data:`GROUP_KEYS`)."""
    keys = [k for k in by if k in GROUP_KEYS] or ['app']
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    totals = {'requests': 0, 'prompt_tokens': 0, 'cached_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    for row in rows:
        key = tuple(str(row.get(k) or '') for k in keys)
        bucket = groups.get(key)
        if bucket is None:
            bucket = {**{k: v for k, v in zip(keys, key)}, 'requests': 0, 'unreported': 0,
                      'prompt_tokens': 0, 'cached_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
            groups[key] = bucket
        bucket['requests'] += 1
        totals['requests'] += 1
        if not row.get('usage_reported'):
            bucket['unreported'] += 1
        for field in ('prompt_tokens', 'cached_tokens', 'completion_tokens', 'total_tokens'):
            value = _as_int(row.get(field)) or 0
            bucket[field] += value
            totals[field] += value
    ordered = sorted(groups.values(), key=lambda b: b['total_tokens'], reverse=True)
    return {'by': keys, 'groups': ordered, 'totals': totals}
