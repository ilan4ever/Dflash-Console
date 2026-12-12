"""Models that live beside others on one graphics card.

An engine or external launcher marked ``share_gpu`` is not governed by GPU
ownership (which would refuse it, or unload its neighbours). It loads only
when the card stays at or under 90 % of its memory, counting what is in use
right now, and it never stops or shrinks anything else.

The Console also does the idle unload for these entries (``idle_unload_minutes``)
so that every later load passes the same budget check: a llama-server that
sleeps, or a Strata server that unloads itself, would reload on the next
request without it.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

CARD_FRACTION = 0.9
TICK_INTERVAL_SECONDS = 30.0

_LOCK = threading.RLock()
_CLAIMS: dict[str, tuple[int, int]] = {}  # id -> (gpu index, MiB) while a load runs
_CALLS: dict[str, int] = {}  # id -> requests in flight through the Console
_LAST_USED: dict[str, float] = {}
_WATCHDOG_STARTED = False


def reset_for_tests() -> None:
    with _LOCK:
        _CLAIMS.clear()
        _CALLS.clear()
        _LAST_USED.clear()


def is_shared(entry: dict[str, Any] | None) -> bool:
    return isinstance(entry, dict) and entry.get('share_gpu') is True


def card_memory(index: int = 0) -> dict[str, Any] | None:
    """Memory in use, total and UUID of one card, read from nvidia-smi now."""
    hidden: dict[str, Any] = {}
    if sys.platform == 'win32':
        hidden['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        result = subprocess.run(
            ['nvidia-smi', f'--id={int(index)}', '--query-gpu=uuid,memory.used,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10, check=True, **hidden,
        )
        uuid, used, total = [part.strip() for part in result.stdout.strip().splitlines()[0].split(',')]
        return {'uuid': uuid, 'used_mib': int(used), 'total_mib': int(total)}
    except Exception:
        return None


def _refusal(message: str) -> dict[str, str]:
    return {'error': 'vram_budget', 'message': message}


def _starting_launcher_need(entry_id: str, gpu_index: int) -> int:
    """Room promised to shared launchers that were started and are not up yet."""
    from core import external_launchers as launchers

    total = 0
    for other_id, since in list(launchers._STARTING.items()):
        if other_id == entry_id or other_id in _CLAIMS:
            continue
        entry = launchers.get_launcher(other_id)
        if not is_shared(entry) or int(entry.get('gpu_index') or 0) != gpu_index:
            continue
        if time.time() - since > float(entry.get('start_timeout_s') or launchers.DEFAULT_WAIT_S):
            continue
        health = launchers._http_json(str(entry.get('health_url') or ''), timeout=1.0)
        if not launchers.health_loaded(entry, health):
            total += int(entry.get('vram_need_mib') or 0)
    return total


def budget_refusal(entry_id: str, gpu_index: int, need_mib: int) -> dict[str, str] | None:
    """Why ``need_mib`` more does not fit on the card, or None when it does."""
    card = card_memory(gpu_index)
    if not card:
        return _refusal(f'Not loaded: the memory of GPU {gpu_index} could not be read.')
    with _LOCK:
        pending = sum(
            need for other_id, (gpu, need) in _CLAIMS.items()
            if gpu == gpu_index and other_id != entry_id
        ) + _starting_launcher_need(entry_id, gpu_index)
    limit = int(card['total_mib'] * CARD_FRACTION)
    if card['used_mib'] + pending + need_mib <= limit:
        return None
    loading = f', {pending} MiB promised to a load in progress' if pending else ''
    return _refusal(
        f"Not loaded: GPU {gpu_index} has {card['used_mib']} MiB in use{loading} and this model needs "
        f"{need_mib} MiB, which passes 90% of the card ({limit} of {card['total_mib']} MiB). "
        'Nothing else was stopped.'
    )


def claim(entry_id: str, gpu_index: int, need_mib: int) -> dict[str, str] | None:
    """Check the budget and hold the room until :func:`release`."""
    with _LOCK:
        refusal = budget_refusal(entry_id, gpu_index, need_mib)
        if refusal is None:
            _CLAIMS[entry_id] = (gpu_index, need_mib)
        return refusal


def release(entry_id: str) -> None:
    with _LOCK:
        _CLAIMS.pop(entry_id, None)


def loaded_model_ids(api_url: str) -> list[str]:
    from core.runtime import probe_models

    return probe_models(api_url) if api_url else []


def server_gpu_index(server: dict[str, Any]) -> int | None:
    device = str(server.get('gpu_device') or '').strip()
    return int(device) if device.isdigit() else None


def server_need_mib(server: dict[str, Any], cfg: dict[str, Any] | None = None) -> int:
    saved = int(server.get('vram_need_mib') or 0)
    if saved > 0:
        return saved
    from core.memory_guardrails import _estimate_load_gb

    return int(_estimate_load_gb(server, cfg or {}) * 1024) + 1500


def server_refusal(server: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, str] | None:
    """Budget check for a shared engine; a model already in memory passes."""
    if loaded_model_ids(str(server.get('api_url') or '')):
        return None
    index = server_gpu_index(server)
    if index is None:
        return _refusal('Not loaded: a model that shares a card needs one fixed GPU, not "auto".')
    return budget_refusal(str(server.get('id') or ''), index, server_need_mib(server, cfg))


# ------------------------------------------------------------------ activity

def touch(entry_id: str, now: float | None = None) -> None:
    with _LOCK:
        _LAST_USED[entry_id] = max(_LAST_USED.get(entry_id, 0.0), time.time() if now is None else now)


def begin_call(entry_id: str) -> None:
    with _LOCK:
        _CALLS[entry_id] = _CALLS.get(entry_id, 0) + 1
    touch(entry_id)


def end_call(entry_id: str) -> None:
    with _LOCK:
        _CALLS[entry_id] = max(0, _CALLS.get(entry_id, 0) - 1)
    touch(entry_id)


def _get_json(url: str) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=2.5) as response:
            return json.loads(response.read().decode('utf-8', 'replace'))
    except Exception:
        return None


def engine_busy(server: dict[str, Any]) -> bool:
    """A request is running on the engine, also one that did not use the Console."""
    from core.inference_stats import is_proxy_generating
    from core.runtime import api_base_url

    if is_proxy_generating(str(server.get('id') or '')):
        return True
    ids = loaded_model_ids(str(server.get('api_url') or ''))
    if not ids:
        return False
    query = urllib.parse.urlencode({'model': ids[0], 'autoload': 'false'})
    slots = _get_json(f"{api_base_url(str(server.get('api_url') or ''))}/slots?{query}")
    return isinstance(slots, list) and any(row.get('is_processing') for row in slots if isinstance(row, dict))


def launcher_busy(entry: dict[str, Any]) -> bool:
    state = _get_json(f"http://127.0.0.1:{int(entry.get('port') or 0)}/status")
    return isinstance(state, dict) and bool(state.get('busy') or state.get('queued'))


def _unload_server(server: dict[str, Any]) -> None:
    from core.engine_state import note_engine_idle
    from core.load_progress import append_log
    from core.runtime import unload_model

    server_id = str(server.get('id') or '')
    api_url = str(server.get('api_url') or '')
    for model_id in loaded_model_ids(api_url):
        result = unload_model(api_url=api_url, model_id=model_id)
        append_log(server_id, f'=== idle unload {time.strftime("%Y-%m-%d %H:%M:%S")} model={model_id} '
                              f'ok={bool(result.get("success"))} ===')
    note_engine_idle(server_id)


def _idle_for(entry_id: str, busy: bool, clock: float) -> float:
    from core.context_maintenance import _LAST_ACTIVE

    with _LOCK:
        in_flight = _CALLS.get(entry_id, 0) > 0
        last = max(_LAST_USED.get(entry_id, 0.0), float(_LAST_ACTIVE.get(entry_id) or 0.0))
    if busy or in_flight or not last:
        # Working, or first seen loaded: the quiet time starts now.
        touch(entry_id, clock)
        return 0.0
    return clock - last


def _forget(entry_id: str) -> None:
    with _LOCK:
        _LAST_USED.pop(entry_id, None)


def tick_idle(cfg: dict[str, Any] | None = None, now: float | None = None) -> None:
    """Unload shared models that have been quiet for their idle time."""
    from core import external_launchers as launchers
    from core.config import list_servers, load_config, normalize_server

    clock = time.time() if now is None else now
    for raw in list_servers(cfg or load_config()):
        if not is_shared(raw):
            continue
        server = normalize_server(raw)
        entry_id, minutes = server['id'], server['idle_unload_minutes']
        if minutes <= 0:
            continue
        if not loaded_model_ids(server['api_url']):
            _forget(entry_id)
        elif _idle_for(entry_id, engine_busy(server), clock) >= minutes * 60:
            _unload_server(server)
            _forget(entry_id)

    for entry in launchers.launchers():
        minutes = int(entry.get('idle_unload_minutes') or 0)
        if not is_shared(entry) or minutes <= 0:
            continue
        entry_id = str(entry.get('id') or '')
        health = launchers._http_json(str(entry.get('health_url') or ''), timeout=2.0)
        if not launchers.health_loaded(entry, health):
            _forget(entry_id)
        elif _idle_for(entry_id, launcher_busy(entry), clock) >= minutes * 60:
            launchers.stop(entry_id)
            _forget(entry_id)


def start_idle_watchdog() -> None:
    global _WATCHDOG_STARTED
    with _LOCK:
        if _WATCHDOG_STARTED:
            return
        _WATCHDOG_STARTED = True

    def run() -> None:
        while True:
            time.sleep(TICK_INTERVAL_SECONDS)
            try:
                tick_idle()
            except Exception as exc:  # noqa: BLE001 - the watchdog must keep running
                logger.exception('shared-card idle watchdog failed: %s', exc)

    threading.Thread(target=run, daemon=True, name='shared-card-idle').start()
