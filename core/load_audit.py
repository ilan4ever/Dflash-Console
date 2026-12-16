"""Append-only audit of every model load / unload and who asked (logs/load-audit.log)."""
from __future__ import annotations

import contextvars
import csv
import io
import os
import subprocess
import threading
from datetime import datetime
from pathlib import Path

AUDIT_PATH = Path(__file__).resolve().parent.parent / 'logs' / 'load-audit.log'
_LOCK = threading.Lock()
# (host, port, user agent) of the HTTP request being served, if any.
_REQUESTER: contextvars.ContextVar[tuple[str, int, str] | None] = contextvars.ContextVar(
    'load_requester', default=None,
)


def set_requester(host: str, port: int, user_agent: str) -> contextvars.Token:
    return _REQUESTER.set((str(host or ''), int(port or 0), str(user_agent or '')))


def reset_requester(token: contextvars.Token) -> None:
    _REQUESTER.reset(token)


def _process_on_port(port: int) -> str:
    """'pid=N name.exe' of the local process that owns this client port, or ''."""
    if os.name != 'nt' or not port:
        return ''
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

    def run(args: list[str]) -> str:
        return subprocess.run(args, capture_output=True, text=True, timeout=5, creationflags=flags).stdout

    try:
        for line in run(['netstat', '-ano', '-p', 'TCP']).splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[1].rsplit(':', 1)[-1] == str(port) and parts[4] != '0':
                rows = list(csv.reader(io.StringIO(run(['tasklist', '/FI', f'PID eq {parts[4]}', '/FO', 'CSV', '/NH']))))
                name = rows[0][0] if rows and len(rows[0]) > 1 else ''
                return f'pid={parts[4]} {name}'.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ''


def _origin() -> str:
    found = _REQUESTER.get()
    if not found:
        return ''
    host, port, agent = found
    local = host in ('127.0.0.1', '::1')
    process = _process_on_port(port) if local else ''
    bits = [f'from={host}:{port}', process, f'ua={agent[:80]}' if agent else '']
    return ' '.join(bit for bit in bits if bit)


def record(action: str, server_id: str, who: str, *, outcome: str = 'ok', detail: str = '') -> None:
    """One line: time, action, engine, who asked, outcome. Never raises."""
    line = (
        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {action} {server_id} "
        f"who={str(who or 'unknown').strip() or 'unknown'} {outcome}"
    )
    origin = _origin()
    if origin:
        line += f' {origin}'
    detail = ' '.join(str(detail or '').split())
    if detail:
        line += f' | {detail[:300]}'
    try:
        with _LOCK:
            AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
            with AUDIT_PATH.open('a', encoding='utf-8') as handle:
                handle.write(line + '\n')
    except OSError:
        pass
