"""One clear answer when a load is refused, and the model priority table.

A refused load never frees the card by itself: the caller gets HTTP 409 and
``{refused, reason, message, card, cardName, freeGB, needGB, running:[...]}``.
"""
from __future__ import annotations

from typing import Any

DEFAULT_PRIORITY = 5
REASONS = ('card_over_90', 'same_model_running', 'lower_priority')


def priority_rows(cfg: dict[str, Any] | None) -> list[dict[str, Any]]:
    hardware = (cfg or {}).get('hardware_settings') or {}
    rows = hardware.get('model_priorities')
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def priority_of(cfg: dict[str, Any] | None, server_id: str) -> int:
    """1 = most important, 9 = least, 0 = untouchable. Unlisted engines get 5."""
    for row in priority_rows(cfg):
        if str(row.get('server_id') or '') == str(server_id or ''):
            try:
                return int(row.get('priority'))
            except (TypeError, ValueError):
                break
    return DEFAULT_PRIORITY


def role_of(cfg: dict[str, Any] | None, server_id: str) -> str:
    for row in priority_rows(cfg):
        if str(row.get('server_id') or '') == str(server_id or ''):
            return str(row.get('role') or '')
    return ''


def running_rows(cfg: dict[str, Any] | None, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'id': str(row.get('id') or ''),
            'label': str(row.get('label') or row.get('id') or ''),
            'port': row.get('port'),
            'gb': round(float(row.get('estimated_gb') or 0.0), 1),
            'priority': priority_of(cfg, str(row.get('id') or '')),
            'role': role_of(cfg, str(row.get('id') or '')),
        }
        for row in rows
    ]


def build_refusal(
    reason: str,
    message: str,
    *,
    card: int | None,
    card_name: str = '',
    free_gb: float | None = None,
    need_gb: float | None = None,
    running: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        'refused': True,
        'reason': reason,
        'message': message,
        'card': card,
        'cardName': card_name,
        'freeGB': None if free_gb is None else round(float(free_gb), 1),
        'needGB': None if need_gb is None else round(float(need_gb), 1),
        'running': list(running or []),
        'retryable': False,
    }
