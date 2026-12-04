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

import functools
import json
import os
import threading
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


# path -> (bytes parsed so far, rows from those bytes).  Session logs only grow,
# so a later call reads just the lines appended since the last one.
_CACHE: dict[str, tuple[int, list[dict[str, Any]]]] = {}
_CACHE_LOCK = threading.Lock()


def _parse_lines(data: bytes, project: str, session: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in data.splitlines():
        if b'"usage"' not in raw:
            continue
        try:
            entry = json.loads(raw.decode('utf-8', errors='replace'))
        except json.JSONDecodeError:
            continue
        message = entry.get('message') if isinstance(entry, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get('usage'), dict):
            continue
        if str(message.get('model') or '') == '<synthetic>':
            continue
        ts = _parse_ts(entry.get('timestamp'))
        usage = message['usage']
        row: dict[str, Any] = {
            'key': f"{message.get('id') or ''}:{entry.get('requestId') or ''}",
            'ts': ts,
            'day': time.strftime('%Y-%m-%d', time.localtime(ts)) if ts else '',
            'model': str(message.get('model') or ''),
            'project': str(entry.get('cwd') or project),
            'session': session,
            # Which Claude Code surface wrote it: claude-vscode, cli, sdk-cli, ...
            'entrypoint': str(entry.get('entrypoint') or ''),
        }
        for field in FIELDS:
            row[field] = _as_int(usage.get(field))
        rows.append(row)
    return rows


def _file_rows(file: Path, size: int, project: str = '') -> list[dict[str, Any]]:
    """Rows of one session log, reading only bytes not parsed before."""
    key = str(file)
    with _CACHE_LOCK:
        done, rows = _CACHE.get(key, (0, []))
        if size < done:  # file was replaced or truncated: start over
            done, rows = 0, []
        if size > done:
            try:
                with file.open('rb') as fh:
                    fh.seek(done)
                    data = fh.read(size - done)
            except OSError:
                return rows
            # Leave a half-written last line for the next call.
            end = data.rfind(b'\n') + 1
            if end:
                rows = rows + _parse_lines(data[:end], project or file.parent.name, file.stem)
                done += end
            _CACHE[key] = (done, rows)
        return rows


def iter_usage_rows(roots: Iterable[Path] | None = None, *, since: float | None = None) -> Iterator[dict[str, Any]]:
    """Yield one row per assistant message with token usage, newest files last."""
    seen_ids: set[str] = set()
    for root in roots if roots is not None else default_roots():
        stats = []
        # Sessions sit at <project>/<session>.jsonl; subagents one level deeper,
        # at <project>/<session>/subagents/agent-*.jsonl.
        for file in Path(root).glob('*/**/*.jsonl'):
            try:
                st = file.stat()
            except OSError:
                continue
            stats.append((st.st_mtime, st.st_size, file))
        for mtime, size, file in sorted(stats, key=lambda t: t[0]):
            if since is not None and mtime < since:
                continue
            for cached in _file_rows(file, size, file.relative_to(root).parts[0]):
                key = cached['key']
                if key != ':' and key in seen_ids:
                    continue
                seen_ids.add(key)
                ts = cached['ts']
                if since is not None and ts is not None and ts < since:
                    continue
                row = dict(cached)
                del row['key']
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


def _has_extension(folder: Path) -> bool:
    try:
        return any(p.name.lower().startswith('anthropic.claude-code') for p in folder.iterdir())
    except OSError:
        return False


@functools.lru_cache(maxsize=64)
def surface_name(entrypoint: str) -> str:
    """Human name of the Claude Code surface behind a log ``entrypoint``."""
    ep = str(entrypoint or '').strip().lower()
    if ep == 'claude-vscode':
        # Cursor and VS Code both report claude-vscode; name the editor when
        # only one of them has the Claude Code extension installed.
        home = Path.home()
        cursor = _has_extension(home / '.cursor' / 'extensions')
        vscode = _has_extension(home / '.vscode' / 'extensions')
        if cursor and not vscode:
            return 'Cursor'
        if vscode and not cursor:
            return 'VS Code'
        return 'Cursor / VS Code'
    if ep in {'cli', ''}:
        return 'Terminal'
    if ep in {'sdk-cli', 'sdk-ts', 'sdk-py', 'claude-desktop', 'desktop'}:
        return 'Desktop app / SDK'
    return ep
