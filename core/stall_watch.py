"""Record what the Console is doing when it stalls.

Quick requests (the model list, status, profiles) sometimes all hang for a
minute right after a start, then finish together. When that happens this
module writes every thread's stack to ``logs/stall-dumps.log``, so the cause
can be read afterwards instead of guessed.

Two triggers, checked every few seconds by a daemon thread:

- a quick request has been running longer than ``SLOW_REQUEST_SECONDS``;
- the event loop missed its heartbeat for ``LOOP_STALL_SECONDS`` (something
  blocking ran on the loop thread).

At most one dump every ``MIN_DUMP_GAP_SECONDS``. Never raises.
"""

from __future__ import annotations

import asyncio
import itertools
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from core.config import ROOT

DUMP_PATH = ROOT / 'logs' / 'stall-dumps.log'
SLOW_REQUEST_SECONDS = 25.0
LOOP_STALL_SECONDS = 8.0
MIN_DUMP_GAP_SECONDS = 300.0
MAX_DUMP_BYTES = 5 * 1024 * 1024

# Routes that are allowed to take long: chats, loads, installs, downloads.
_LONG_ROUTE_MARKERS = ('/v1/', '/load', '/install', '/download', '/update', '/import', '/diagnostics', '/shutdown')

_LOCK = threading.Lock()
_INFLIGHT: dict[int, tuple[str, str, float]] = {}
_IDS = itertools.count(1)
_LOOP_BEAT = 0.0
_LAST_DUMP = 0.0
_STARTED = False


def is_quick(method: str, path: str) -> bool:
    return method == 'GET' and path.startswith('/api/') and not any(m in path for m in _LONG_ROUTE_MARKERS)


def begin(method: str, path: str) -> int:
    token = next(_IDS)
    if is_quick(method, path):
        with _LOCK:
            _INFLIGHT[token] = (method, path, time.monotonic())
    return token


def end(token: int) -> None:
    with _LOCK:
        _INFLIGHT.pop(token, None)


def _thread_stacks() -> str:
    names = {t.ident: t.name for t in threading.enumerate()}
    parts = []
    for ident, frame in sys._current_frames().items():
        stack = ''.join(traceback.format_stack(frame, limit=25))
        parts.append(f'--- thread {names.get(ident, "?")} ({ident}) ---\n{stack}')
    return '\n'.join(parts)


def dump(reason: str) -> bool:
    """Write a stack dump now (rate-limited). True when one was written."""
    global _LAST_DUMP
    now = time.monotonic()
    with _LOCK:
        if _LAST_DUMP and now - _LAST_DUMP < MIN_DUMP_GAP_SECONDS:
            return False
        _LAST_DUMP = now
        inflight = sorted(_INFLIGHT.values(), key=lambda row: row[2])
    try:
        lines = [f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} stall: {reason}"]
        lines += [f'  in flight {now - started:5.1f}s  {method} {path}' for method, path, started in inflight]
        lines.append(_thread_stacks())
        DUMP_PATH.parent.mkdir(parents=True, exist_ok=True)
        if DUMP_PATH.is_file() and DUMP_PATH.stat().st_size > MAX_DUMP_BYTES:
            DUMP_PATH.replace(DUMP_PATH.with_suffix('.old.log'))
        with DUMP_PATH.open('a', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n\n')
        return True
    except Exception:
        return False


def check(now: float | None = None) -> str:
    """Reason to dump right now, or '' (used by the watcher and tests)."""
    now = time.monotonic() if now is None else now
    with _LOCK:
        oldest = min((row for row in _INFLIGHT.values()), key=lambda row: row[2], default=None)
        beat = _LOOP_BEAT
    if beat and now - beat > LOOP_STALL_SECONDS:
        return f'event loop missed its heartbeat for {now - beat:.0f}s'
    if oldest and now - oldest[2] > SLOW_REQUEST_SECONDS:
        return f'{oldest[0]} {oldest[1]} running for {now - oldest[2]:.0f}s'
    return ''


async def _heartbeat() -> None:
    global _LOOP_BEAT
    while True:
        _LOOP_BEAT = time.monotonic()
        await asyncio.sleep(1.0)


def _watch() -> None:
    while True:
        time.sleep(3.0)
        try:
            reason = check()
            if reason:
                dump(reason)
        except Exception:
            pass


def start(loop: Any | None = None) -> None:
    """Start the watcher thread and, given the running loop, its heartbeat."""
    global _STARTED
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True
    threading.Thread(target=_watch, daemon=True, name='stall-watch').start()
    try:
        (loop or asyncio.get_running_loop()).create_task(_heartbeat())
    except RuntimeError:
        pass


def dump_path() -> Path:
    return DUMP_PATH
