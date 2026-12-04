"""Token usage of Claude Code, read from the session logs it keeps on this PC.

Claude Code writes one JSONL file per session under
``~/.claude/projects/<project-folder>/<session-id>.jsonl`` (or under
``$CLAUDE_CONFIG_DIR/projects``).  Every assistant line carries the API
``usage`` block: input, output, cache-write and cache-read tokens.  This module
reads those lines, de-duplicates repeated message ids (streamed messages are
logged once per content block), and sums them per day, model and project.

Read-only: it never writes to Claude Code's folders.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

FIELDS = ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens')
GROUP_KEYS = ('day', 'model', 'project')


def default_roots() -> list[Path]:
    """Folders Claude Code may keep its project logs in, existing ones only."""
    roots: list[Path] = []
    env = os.environ.get('CLAUDE_CONFIG_DIR', '')
    for part in [p for p in env.split(os.pathsep) if p.strip()]:
        roots.append(Path(part).expanduser() / 'projects')
    home = Path.home()
    roots += [home / '.claude' / 'projects', home / '.config' / 'claude' / 'projects']
    seen: list[Path] = []
    for root in roots:
        if root.is_dir() and root not in seen:
            seen.append(root)
    return seen


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _parse_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    text = value.replace('Z', '+00:00')
    try:
        from datetime import datetime
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def iter_usage_rows(roots: Iterable[Path] | None = None, *, since: float | None = None) -> Iterator[dict[str, Any]]:
    """Yield one row per assistant message with token usage, newest files last."""
    seen_ids: set[str] = set()
    for root in roots if roots is not None else default_roots():
        files = sorted(Path(root).glob('*/*.jsonl'), key=lambda p: p.stat().st_mtime)
        for file in files:
            if since is not None and file.stat().st_mtime < since:
                continue
            project = file.parent.name
            try:
                fh = file.open('r', encoding='utf-8', errors='replace')
            except OSError:
                continue
            with fh:
                for line in fh:
                    if '"usage"' not in line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    message = entry.get('message') if isinstance(entry, dict) else None
                    if not isinstance(message, dict) or not isinstance(message.get('usage'), dict):
                        continue
                    key = f"{message.get('id') or ''}:{entry.get('requestId') or ''}"
                    if key != ':' and key in seen_ids:
                        continue
                    seen_ids.add(key)
                    ts = _parse_ts(entry.get('timestamp'))
                    if since is not None and ts is not None and ts < since:
                        continue
                    usage = message['usage']
                    row: dict[str, Any] = {
                        'ts': ts,
                        'day': time.strftime('%Y-%m-%d', time.localtime(ts)) if ts else '',
                        'model': str(message.get('model') or ''),
                        'project': str(entry.get('cwd') or project),
                        'session': file.stem,
                    }
                    for field in FIELDS:
                        row[field] = _as_int(usage.get(field))
                    if row['model'] == '<synthetic>':
                        continue
                    yield row


def summarize(rows: Iterable[dict[str, Any]], *, by: Iterable[str] = ('day',)) -> dict[str, Any]:
    """Sum token fields grouped by ``day``, ``model`` and/or ``project``."""
    keys = [k for k in by if k in GROUP_KEYS] or ['day']
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    totals: dict[str, int] = {'messages': 0, **{f: 0 for f in FIELDS}}
    for row in rows:
        key = tuple(str(row.get(k) or '') for k in keys)
        bucket = groups.setdefault(key, {**dict(zip(keys, key)), 'messages': 0, **{f: 0 for f in FIELDS}})
        bucket['messages'] += 1
        totals['messages'] += 1
        for field in FIELDS:
            bucket[field] += row[field]
            totals[field] += row[field]
    for bucket in [*groups.values(), totals]:
        bucket['total_tokens'] = sum(bucket[f] for f in FIELDS)
    ordered = sorted(groups.values(), key=lambda b: tuple(b[k] for k in keys), reverse=True)
    return {'source': 'claude-code', 'by': keys, 'groups': ordered, 'totals': totals}
