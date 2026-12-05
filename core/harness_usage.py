"""Token usage of DeepSeek Harness, read from its session logs on this PC.

The harness keeps one zstd-compressed JSONL log per session under
``<repo>/.dsh/sessions/<workspace>/<session>/session.v4.jsonl.zstd``.  Each
``assistant/message`` event carries the request ``usage`` and the
``source.provider`` / ``source.model`` that answered.  This module sums them per
provider, model, workspace and day, so calls the harness sends straight to a
cloud API (DeepSeek, OmniRoute) are counted too, not only gateway traffic.

Read-only.  Decoded files are cached by modification time.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

# Providers that run on this PC; everything else is a cloud API.
LOCAL_PROVIDERS = {'dflash', 'local', 'llama', 'ollama', 'lmstudio', 'strata'}
GROUP_KEYS = ('provider', 'model', 'workspace', 'day', 'route')
_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def default_roots() -> list[Path]:
    """Harness session folders that exist on this PC."""
    candidates = []
    env = os.environ.get('DSH_HOME', '')
    if env:
        candidates.append(Path(env) / 'sessions')
    candidates += [Path('C:/dev/deepseek-harness/.dsh/sessions'), Path.home() / '.dsh' / 'sessions']
    return [p for p in candidates if p.is_dir()]


def _decompress(raw: bytes) -> bytes | None:
    try:
        from compression import zstd  # Python 3.14+
        return zstd.decompress(raw)
    except ImportError:
        pass
    except Exception:
        return None
    try:
        import io

        import zstandard  # type: ignore[import-not-found]
        # The harness appends one zstd frame per write; read across all of them.
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as reader:
            return reader.read()
    except Exception:
        return None


def route_of(provider: str) -> str:
    return 'local' if provider.lower() in LOCAL_PROVIDERS else 'cloud'


def parse_session(text: str, *, workspace: str = '') -> list[dict[str, Any]]:
    """Rows for every assistant message with usage in one decoded session log."""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if '"assistant/message"' not in line or '"usage"' not in line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        data = event.get('data') if isinstance(event, dict) else None
        if not isinstance(data, dict) or not isinstance(data.get('usage'), dict):
            continue
        usage = data['usage']
        source = ((data.get('message') or {}).get('source') or {}) if isinstance(data.get('message'), dict) else {}
        provider = str(source.get('provider') or 'unknown')
        ts = (event.get('time') or 0) / 1000.0
        cached = int(usage.get('cacheReadTokens') or 0)
        prompt = int(usage.get('inputTokens') or 0) + cached
        output = int(usage.get('outputTokens') or 0)
        rows.append({
            'ts': ts,
            'day': time.strftime('%Y-%m-%d', time.localtime(ts)) if ts else '',
            'provider': provider,
            'model': str(source.get('model') or ''),
            'route': route_of(provider),
            'workspace': workspace,
            'prompt_tokens': prompt,
            'cached_tokens': cached,
            'completion_tokens': output,
            'total_tokens': prompt + output,
        })
    return rows


def _workspace_name(folder: str) -> str:
    # '--C-dev-Autobot-js-dev--' -> 'Autobot-js-dev'
    name = folder.strip('-')
    for prefix in ('C-dev-', 'D-dev-', 'E-dev-'):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def iter_usage_rows(roots: Iterable[Path] | None = None, *, since: float | None = None) -> Iterator[dict[str, Any]]:
    for root in roots if roots is not None else default_roots():
        for file in Path(root).glob('*/*/session.v4.jsonl.zstd'):
            try:
                mtime = file.stat().st_mtime
            except OSError:
                continue
            if since is not None and mtime < since:
                continue
            key = str(file)
            cached = _CACHE.get(key)
            if cached is None or cached[0] != mtime:
                raw = _decompress(file.read_bytes())
                rows = parse_session(raw.decode('utf-8', 'replace'), workspace=_workspace_name(file.parent.parent.name)) if raw else []
                _CACHE[key] = (mtime, rows)
            for row in _CACHE[key][1]:
                if since is None or row['ts'] >= since:
                    yield row
