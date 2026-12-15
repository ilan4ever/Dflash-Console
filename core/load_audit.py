"""Append-only audit of every model load / unload and who asked (logs/load-audit.log)."""
from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

AUDIT_PATH = Path(__file__).resolve().parent.parent / 'logs' / 'load-audit.log'
_LOCK = threading.Lock()


def record(action: str, server_id: str, who: str, *, outcome: str = 'ok', detail: str = '') -> None:
    """One line: time, action, engine, who asked, outcome. Never raises."""
    line = (
        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {action} {server_id} "
        f"who={str(who or 'unknown').strip() or 'unknown'} {outcome}"
    )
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
