"""Token usage that passed through OmniRoute, read from its own database.

OmniRoute (an LLM router) logs every call in ``~/.omniroute/storage.sqlite``
(table ``call_logs``) with provider, model, token counts and the name of the
OmniRoute API key the calling app used.  This module reads that table
read-only and returns rows in the common token shape, one app per key name.

Connection tests (0 tokens) are skipped.  Never writes to OmniRoute's files.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

APP = 'OmniRoute'


def default_db() -> Path | None:
    env = os.environ.get('OMNIROUTE_DATA_DIR', '')
    for folder in ([Path(env)] if env else []) + [Path.home() / '.omniroute']:
        db = folder / 'storage.sqlite'
        if db.is_file():
            return db
    return None


def _ts(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value) / (1000.0 if value > 1e12 else 1.0)
    try:
        return datetime.fromisoformat(str(value).replace('Z', '+00:00')).timestamp()
    except ValueError:
        return 0.0


def iter_usage_rows(db: Path | None = None, *, since: float | None = None) -> Iterator[dict[str, Any]]:
    """One row per OmniRoute call that used tokens."""
    db = db or default_db()
    if db is None:
        return
    uri = f'{db.resolve().as_uri()}?mode=ro'
    con = sqlite3.connect(uri, uri=True, timeout=2)
    try:
        cur = con.execute(
            'SELECT timestamp, provider, model, tokens_in, tokens_out, tokens_cache_read, '
            'api_key_name, status FROM call_logs '
            'WHERE COALESCE(tokens_in, 0) + COALESCE(tokens_out, 0) > 0'
        )
        for stamp, provider, model, tok_in, tok_out, cache_read, key_name, status in cur:
            ts = _ts(stamp)
            if since is not None and ts < since:
                continue
            prompt = int(tok_in or 0)
            output = int(tok_out or 0)
            yield {
                'ts': ts,
                'day': time.strftime('%Y-%m-%d', time.localtime(ts)) if ts else '',
                'app': str(key_name or ''),
                'provider': str(provider or ''),
                'model': str(model or ''),
                'route': 'cloud',
                'status': int(status or 0),
                'prompt_tokens': prompt,
                'cached_tokens': int(cache_read or 0),
                'completion_tokens': output,
                'total_tokens': prompt + output,
            }
    finally:
        con.close()
