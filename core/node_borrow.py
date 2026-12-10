"""Borrow the GPUs of other DFlash Consoles ("nodes"), local apps first.

This Console (for example OMAN, small GPU) sends chat work to a bigger machine
(for example DEVELOPER) through that machine's own Console API. The rules:

* **Local apps first.** The node's own apps (OneVoice Speak/Echo, OneVoice AI,
  ...) always win. A remote job starts only while nothing local is generating
  on the engine it would use, or on any engine on the same GPU, and while that
  GPU is not busy with work outside the Console (speech, ...).
* **One remote job per node at a time.** Others wait in a queue (bounded by
  ``max_wait_seconds``) and then get a clear ``node_busy`` answer.
* **Long jobs give way.** If a local app starts while a remote job has run
  longer than ``preempt_after_seconds``, the remote job is cancelled (closing
  the stream makes the node's Console stop its llama-server request) and the
  caller gets ``preempted_by_local``.
* **Borrow what is loaded.** Only engines that are already loaded are used.
  A model that is not loaded is loaded only when its engine is pinned to the
  node's TITAN GPU and the free VRAM there covers it plus a reserve for
  OneVoice; otherwise the caller gets ``model_not_loaded``.
* **Fail fast when the node is off** (DEVELOPER sleeps at night): a background
  poller keeps a cached online/offline state, and requests to an offline node
  get ``node_offline`` at once. When the node comes back the poller sees it.

Everything works against an unmodified node Console (it only uses
``/api/health``, ``/api/servers``, ``/api/system-stats``, ``/api/servers/{id}/load``
and ``/api/servers/{id}/v1/chat/completions``).
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import date
from typing import Any
from urllib.parse import quote

from core.gpu_lock import RESERVED_MAX_MODEL_GB
from core.config import ROOT, load_config
from core.remote_nodes import (
    _node_headers,
    check_remote_node_health,
    get_remote_node,
    list_remote_nodes,
    node_chat_url,
)

REPORT_SCHEMA = 1

DEFAULTS: dict[str, Any] = {
    'poll_seconds': 15.0,
    'offline_poll_seconds': 30.0,
    'health_timeout_seconds': 6.0,
    'offline_after_failures': 2.0,
    'snapshot_timeout_seconds': 6.0,
    'stale_seconds': 45.0,
    'max_wait_seconds': 120.0,
    'preempt_after_seconds': 15.0,
    'watch_seconds': 2.0,
    'gpu_busy_percent': 80.0,
    'allow_remote_load': True,
    'remote_load_gpu': 'titan',
    'titan_reserve_gb': 6.0,
    'remote_load_timeout_seconds': 300.0,
    'read_timeout_seconds': 600.0,
    'client_label': '',
}

ADAPTER_SERVER_IDS = {'vllm', 'transformers', 'freetoken'}
LOCAL_APP_HINTS = ('onevoice', '1v ', 'echo', 'speak')

_STATE_LOCK = threading.Lock()
_STATE: dict[str, dict[str, Any]] = {}
_QUEUE_LOCK = threading.Lock()
_QUEUES: dict[str, dict[str, Any]] = {}
_ASYNC_LOCKS: dict[str, asyncio.Lock] = {}
_STATS_LOCK = threading.Lock()
_STATS: dict[str, Any] = {}
_POLLER: dict[str, Any] = {'thread': None, 'stop': None}

STATS_PATH = ROOT / 'logs' / 'node-borrow-stats.json'


# --------------------------------------------------------------------------- settings


def borrow_settings(cfg: dict[str, Any] | None = None, node_id: str = '') -> dict[str, Any]:
    """``config.json`` ``node_borrow`` settings; ``node_borrow.nodes.<id>`` overrides per node."""
    config = cfg if isinstance(cfg, dict) else load_config()
    raw = dict(config.get('node_borrow') if isinstance(config.get('node_borrow'), dict) else {})
    per_node = raw.pop('nodes', None)
    if node_id and isinstance(per_node, dict) and isinstance(per_node.get(node_id), dict):
        raw.update(per_node[node_id])
    out = dict(DEFAULTS)
    for key, default in DEFAULTS.items():
        if key not in raw:
            continue
        value = raw.get(key)
        if isinstance(default, bool):
            out[key] = value is True or str(value).strip().lower() in {'1', 'true', 'yes', 'on'}
        elif isinstance(default, float):
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                pass
        else:
            out[key] = str(value or '').strip()
    if not out['client_label']:
        out['client_label'] = f'Remote node: {socket.gethostname()}'
    return out


# --------------------------------------------------------------------------- errors


def error_body(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """OpenAI-style error body that agent loops can read."""
    return {'error': {'message': message, 'type': code, 'code': code, **extra}}


class BorrowError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.extra = extra

    def body(self) -> dict[str, Any]:
        return error_body(self.code, self.message, **self.extra)


# --------------------------------------------------------------------------- remote reads


def _get_json(node: dict[str, Any], path: str, *, timeout: float) -> Any:
    base = str(node.get('base_url') or '').rstrip('/')
    req = urllib.request.Request(f'{base}{path}', headers=_node_headers(node), method='GET')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8', errors='replace') or '{}')


def _post_json(node: dict[str, Any], path: str, body: dict[str, Any], *, timeout: float) -> Any:
    base = str(node.get('base_url') or '').rstrip('/')
    headers = {**_node_headers(node), 'Content-Type': 'application/json'}
    req = urllib.request.Request(
        f'{base}{path}', data=json.dumps(body).encode('utf-8'), headers=headers, method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8', errors='replace') or '{}')


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _server_gpu_index(row: dict[str, Any]) -> int | None:
    for value in (
        row.get('active_gpu_index'),
        (row.get('launch') or {}).get('main_gpu') if isinstance(row.get('launch'), dict) else None,
        row.get('gpu_device'),
    ):
        try:
            if value is None or str(value).strip() == '':
                continue
            return int(str(value).strip())
        except (TypeError, ValueError):
            continue
    return None


def _server_size_gb(row: dict[str, Any]) -> float:
    total = 0.0
    for item in row.get('model_stack') or []:
        if isinstance(item, dict):
            total += _num(item.get('size_gb')) or 0.0
    return round(total, 2)


def _is_chat_server(row: dict[str, Any]) -> bool:
    sid = str(row.get('id') or '').strip().lower()
    if not sid or sid in ADAPTER_SERVER_IDS:
        return False
    if row.get('enabled') is False:
        return False
    caps = [str(c).lower() for c in row.get('capabilities') or []]
    if 'embedding' in caps or 'embeddings' in caps or 'embed' in sid:
        return False
    return True


def _is_loaded(row: dict[str, Any]) -> bool:
    """Weights are in VRAM now, so a request will not make the node load anything.

    A router-mode engine can report ``loaded`` while its model sleeps (weights
    freed by ``--sleep-idle-seconds``); a request would then load ~20-30 GB.
    So when the node measures VRAM, require a measured footprint too.
    """
    if not (row.get('ready_for_chat') is True or str(row.get('status') or '') == 'loaded'):
        return False
    if 'loaded_models' in row and not row.get('loaded_models'):
        return False
    if 'vram_source' in row or 'vram_total_gb' in row:
        vram = _num(row.get('vram_total_gb'))
        if not vram or vram <= 0:
            return False
    return True


def summarize_servers(servers: list[Any]) -> list[dict[str, Any]]:
    """Reduce the node's ``/api/servers`` rows to what borrowing needs."""
    out: list[dict[str, Any]] = []
    for row in servers or []:
        if not isinstance(row, dict) or not _is_chat_server(row):
            continue
        stats = row.get('inference_stats') if isinstance(row.get('inference_stats'), dict) else {}
        catalog = row.get('model_catalog') if isinstance(row.get('model_catalog'), dict) else {}
        out.append({
            'server_id': str(row.get('id') or ''),
            'label': str(row.get('display_name') or row.get('label') or row.get('id') or ''),
            'model_id': str(row.get('model_id') or ''),
            'aliases': sorted({
                str(v).strip().lower()
                for v in (
                    row.get('id'), row.get('model_id'), row.get('label'), row.get('display_name'),
                    catalog.get('api_model_id'), catalog.get('target_model_id'),
                    catalog.get('target_filename'),
                )
                if str(v or '').strip()
            }),
            'status': str(row.get('status') or ''),
            'loaded': _is_loaded(row),
            'gpu_index': _server_gpu_index(row),
            'gpu_device': str(row.get('gpu_device') or ''),
            'vision': row.get('supports_vision') is True,
            'size_gb': _server_size_gb(row),
            'generating': stats.get('generating') is True,
            'active_clients': [str(c) for c in row.get('active_clients') or [] if str(c).strip()],
            'active_components': [
                str(c.get('component_key') or '') for c in row.get('active_components') or []
                if isinstance(c, dict)
            ],
            'context_size': row.get('context_size'),
        })
    return out


def summarize_gpus(system_stats: Any, gpu_devices: Any = None) -> list[dict[str, Any]]:
    rows = system_stats.get('gpus') if isinstance(system_stats, dict) else None
    out: list[dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        try:
            index = int(row.get('index'))
        except (TypeError, ValueError):
            continue
        total = _num(row.get('vram_total_gb'))
        used = _num(row.get('vram_used_gb'))
        out.append({
            'index': index,
            'name': str(row.get('name') or ''),
            'display_name': str(row.get('display_name') or row.get('name') or f'GPU {index}'),
            'vram_total_gb': total,
            'vram_used_gb': used,
            'vram_free_gb': round(total - used, 2) if total is not None and used is not None else None,
            'load_percent': _num(row.get('load_percent')),
            **({'reserved_for': str(row['reserved_for'])} if row.get('reserved_for') else {}),
        })
    if not out and isinstance(gpu_devices, dict):
        for row in gpu_devices.get('gpus') or []:
            if isinstance(row, dict):
                out.append({
                    'index': row.get('index'),
                    'name': str(row.get('name') or ''),
                    'display_name': str(row.get('display_name') or ''),
                    'vram_total_gb': _num(row.get('vram_gb')),
                    'vram_used_gb': _num(row.get('vram_used_gb')),
                    'vram_free_gb': _num(row.get('vram_free_gb')),
                    'load_percent': None,
                })
    out.sort(key=lambda r: int(r.get('index') or 0))
    return out


def _is_local_app_label(text: str) -> bool:
    low = str(text or '').lower()
    return any(hint in low for hint in LOCAL_APP_HINTS)


def analyze_local_use(
    servers: list[dict[str, Any]],
    gpus: list[dict[str, Any]],
    *,
    own_label: str,
    own_server_id: str = '',
    gpu_busy_percent: float = 80.0,
    check_gpu_load: bool = True,
) -> dict[str, Any]:
    """Who on the node is using what, apart from our own remote job.

    ``busy_servers``: engines a local app is generating on.
    ``busy_gpus``: GPUs with local work (an engine on it generating, or a high
    load while no Console engine there is generating = work outside the
    Console, like speech).
    """
    own = str(own_label or '').strip().lower()
    busy_servers: set[str] = set()
    busy_gpus: set[int] = set()
    reasons: list[str] = []
    onevoice = False
    generating_gpus: set[int] = set()
    for row in servers:
        if not row.get('generating'):
            continue
        sid = str(row.get('server_id') or '')
        gpu = row.get('gpu_index')
        if gpu is not None:
            generating_gpus.add(int(gpu))
        others = [c for c in row.get('active_clients') or [] if c.strip().lower() != own]
        if sid == own_server_id and not others:
            continue  # only our own job is running there
        who = ', '.join(others) or 'a local app'
        if any(_is_local_app_label(c) for c in others) or any(
            str(k).startswith('onevoice') for k in row.get('active_components') or []
        ):
            onevoice = True
        busy_servers.add(sid)
        if gpu is not None:
            busy_gpus.add(int(gpu))
        reasons.append(f'{who} is using {row.get("label") or sid}')
    if check_gpu_load:
        for gpu in gpus:
            load = _num(gpu.get('load_percent'))
            index = gpu.get('index')
            if load is None or index is None or int(index) in generating_gpus:
                continue
            if load >= gpu_busy_percent:
                busy_gpus.add(int(index))
                reasons.append(
                    f'{gpu.get("display_name") or "GPU " + str(index)} is {int(load)}% busy '
                    '(work outside the Console, e.g. speech)'
                )
    return {
        'busy': bool(busy_servers or busy_gpus),
        'onevoice_busy': onevoice,
        'busy_servers': sorted(busy_servers),
        'busy_gpus': sorted(busy_gpus),
        'reasons': reasons,
    }


# --------------------------------------------------------------------------- node state


def _blank_state(node: dict[str, Any]) -> dict[str, Any]:
    return {
        'node_id': str(node.get('id') or ''),
        'status': 'unknown',
        'online': False,
        'checked_at': None,
        'last_online_at': None,
        'latency_ms': None,
        'error': '',
        'remote_version': '',
        'servers': [],
        'gpus': [],
        'snapshot_at': None,
        'failures': 0,
    }


def get_state(node_id: str) -> dict[str, Any] | None:
    with _STATE_LOCK:
        row = _STATE.get(str(node_id or ''))
        return json.loads(json.dumps(row)) if row else None


def refresh_node(node: dict[str, Any], *, cfg: dict[str, Any] | None = None, snapshot: bool = True) -> dict[str, Any]:
    """Check one node now (blocking; call from a thread)."""
    settings = borrow_settings(cfg)
    node_id = str(node.get('id') or '')
    with _STATE_LOCK:
        state = dict(_STATE.get(node_id) or _blank_state(node))
    was_online = state.get('online') is True
    health = check_remote_node_health(node, timeout=float(settings['health_timeout_seconds']))
    now = time.time()
    if (
        health.get('online') is not True
        and health.get('status') == 'offline'
        and was_online
        and int(state.get('failures') or 0) + 1 < int(settings['offline_after_failures'])
    ):
        # One slow answer (the node loading a model) is not "switched off".
        state['failures'] = int(state.get('failures') or 0) + 1
        state['checked_at'] = now
        state['error'] = f'No answer once: {health.get("error") or "timeout"}'
        with _STATE_LOCK:
            _STATE[node_id] = state
        return dict(state)
    state.update({
        'status': str(health.get('status') or 'offline'),
        'online': health.get('online') is True,
        'checked_at': now,
        'latency_ms': health.get('latency_ms'),
        'error': str(health.get('error') or ''),
        'remote_version': str(health.get('remote_version') or state.get('remote_version') or ''),
    })
    if state['online']:
        state['failures'] = 0
        state['last_online_at'] = now
        if snapshot:
            timeout = float(settings['snapshot_timeout_seconds'])
            try:
                servers = _get_json(node, '/api/servers', timeout=timeout)
                rows = servers.get('servers') if isinstance(servers, dict) else servers
                state['servers'] = summarize_servers(rows if isinstance(rows, list) else [])
                try:
                    stats = _get_json(node, '/api/system-stats', timeout=timeout)
                except Exception:
                    stats = {}
                state['gpus'] = summarize_gpus(stats)
                state['snapshot_at'] = time.time()
            except Exception as exc:
                state['status'] = 'error'
                state['online'] = False
                state['error'] = f'Could not read the node engines: {exc}'
    else:
        state['failures'] = int(state.get('failures') or 0) + 1
    with _STATE_LOCK:
        _STATE[node_id] = state
    return dict(state)


def _poll_once(settings: dict[str, Any], next_due: dict[str, float]) -> None:
    now = time.time()
    for node in list_remote_nodes():
        node_id = str(node.get('id') or '')
        if node.get('enabled') is False:
            with _STATE_LOCK:
                _STATE[node_id] = {**_blank_state(node), 'status': 'disabled', 'checked_at': now}
            continue
        if now < next_due.get(node_id, 0.0):
            continue
        try:
            state = refresh_node(node)
        except Exception:
            state = {'online': False}
        interval = settings['poll_seconds'] if state.get('online') else settings['offline_poll_seconds']
        next_due[node_id] = time.time() + max(2.0, float(interval))


def start_poller() -> None:
    """Keep node states fresh in the background (idempotent)."""
    if _POLLER.get('thread') is not None and _POLLER['thread'].is_alive():
        return
    stop = threading.Event()

    def run() -> None:
        next_due: dict[str, float] = {}
        while not stop.is_set():
            try:
                _poll_once(borrow_settings(), next_due)
            except Exception:
                pass
            stop.wait(1.0)

    thread = threading.Thread(target=run, name='node-borrow-poller', daemon=True)
    _POLLER.update({'thread': thread, 'stop': stop})
    thread.start()


def stop_poller() -> None:
    stop = _POLLER.get('stop')
    if stop is not None:
        stop.set()


def cached_health(node: dict[str, Any]) -> dict[str, Any]:
    """Health fields for ``/api/nodes`` from the poller, without a network call."""
    if node.get('enabled') is False:
        return {'status': 'disabled', 'online': False}
    state = get_state(str(node.get('id') or ''))
    if not state or not state.get('checked_at'):
        return {'status': 'unknown', 'online': False}
    out = {
        'status': state.get('status') or 'unknown',
        'online': state.get('online') is True,
        'checked_at': state.get('checked_at'),
        'latency_ms': state.get('latency_ms'),
        'remote_version': state.get('remote_version') or '',
    }
    if state.get('error'):
        out['error'] = state['error']
    return out


# --------------------------------------------------------------------------- stats


def _today() -> str:
    return date.today().isoformat()


def _empty_day() -> dict[str, Any]:
    return {
        'done': 0, 'failed': 0, 'preempted': 0, 'rejected_busy': 0, 'rejected_offline': 0,
        'prompt_tokens': 0, 'completion_tokens': 0, 'seconds': 0.0,
    }


def _load_stats() -> None:
    if _STATS.get('_loaded'):
        return
    _STATS['_loaded'] = True
    try:
        data = json.loads(STATS_PATH.read_text(encoding='utf-8'))
        if isinstance(data, dict) and data.get('date') == _today() and isinstance(data.get('nodes'), dict):
            _STATS['date'] = data['date']
            _STATS['nodes'] = data['nodes']
    except (OSError, ValueError):
        pass


def _day_stats_locked(node_id: str) -> dict[str, Any]:
    _load_stats()
    if _STATS.get('date') != _today():
        _STATS['date'] = _today()
        _STATS['nodes'] = {}
    nodes = _STATS.setdefault('nodes', {})
    row = nodes.get(node_id)
    if not isinstance(row, dict):
        row = _empty_day()
        nodes[node_id] = row
    return row


def record_job(node_id: str, outcome: str, *, usage: dict[str, Any] | None = None, seconds: float = 0.0) -> None:
    with _STATS_LOCK:
        row = _day_stats_locked(node_id)
        row[outcome] = int(row.get(outcome) or 0) + 1
        if usage:
            row['prompt_tokens'] = int(row.get('prompt_tokens') or 0) + int(usage.get('prompt_tokens') or 0)
            row['completion_tokens'] = int(row.get('completion_tokens') or 0) + int(usage.get('completion_tokens') or 0)
        row['seconds'] = round(float(row.get('seconds') or 0.0) + max(0.0, float(seconds)), 1)
        try:
            STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
            STATS_PATH.write_text(
                json.dumps({'date': _STATS['date'], 'nodes': _STATS['nodes']}, indent=1),
                encoding='utf-8',
            )
        except OSError:
            pass


def day_stats(node_id: str) -> dict[str, Any]:
    with _STATS_LOCK:
        return {'date': _today(), **dict(_day_stats_locked(node_id))}


def reset_for_tests() -> None:
    with _STATE_LOCK:
        _STATE.clear()
    with _QUEUE_LOCK:
        _QUEUES.clear()
        _ASYNC_LOCKS.clear()
    with _STATS_LOCK:
        _STATS.clear()
        _STATS['_loaded'] = True


# --------------------------------------------------------------------------- queue


def _queue(node_id: str) -> dict[str, Any]:
    with _QUEUE_LOCK:
        row = _QUEUES.get(node_id)
        if row is None:
            row = {'waiting': 0, 'running': None}
            _QUEUES[node_id] = row
        return row


def _async_lock(node_id: str) -> asyncio.Lock:
    with _QUEUE_LOCK:
        lock = _ASYNC_LOCKS.get(node_id)
        if lock is None:
            lock = asyncio.Lock()
            _ASYNC_LOCKS[node_id] = lock
        return lock


def queue_snapshot(node_id: str) -> dict[str, Any]:
    q = _queue(node_id)
    with _QUEUE_LOCK:
        running = dict(q['running']) if isinstance(q.get('running'), dict) else None
        waiting = int(q.get('waiting') or 0)
    if running:
        running['elapsed_seconds'] = round(time.time() - float(running.get('started_at') or time.time()), 1)
    return {'length': waiting + (1 if running else 0), 'waiting': waiting, 'running': running}


# --------------------------------------------------------------------------- choosing an engine


def _wanted_model(body: dict[str, Any]) -> str:
    text = str(body.get('model') or '').strip()
    return '' if text.lower() in {'', 'auto', 'default', 'any'} else text


def _match_server(servers: list[dict[str, Any]], wanted: str) -> dict[str, Any] | None:
    key = wanted.strip().lower()
    for row in servers:
        if key in row.get('aliases', []):
            return row
    try:
        from core.gateway_routing import model_ids_compatible
    except Exception:  # pragma: no cover - optional helper
        model_ids_compatible = None
    if model_ids_compatible is not None:
        for row in servers:
            if row.get('model_id') and model_ids_compatible(wanted, row['model_id']):
                return row
    return None


def choose_server(
    state: dict[str, Any],
    body: dict[str, Any],
    *,
    needs_vision: bool,
    local: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Pick the engine for a job. Returns (row, why_not)."""
    servers = [row for row in state.get('servers') or [] if isinstance(row, dict)]
    wanted = _wanted_model(body)
    if wanted:
        row = _match_server(servers, wanted)
        if row is None:
            return None, 'unknown_model'
        if needs_vision and not row.get('vision'):
            return None, 'vision_unsupported'
        return row, ''
    loaded = [row for row in servers if row.get('loaded')]
    if needs_vision:
        loaded = [row for row in loaded if row.get('vision')]
    if not loaded:
        return None, 'no_loaded_model'
    busy = set((local or {}).get('busy_servers') or [])
    busy_gpus = set((local or {}).get('busy_gpus') or [])

    def rank(row: dict[str, Any]) -> tuple[int, float]:
        free = row['server_id'] not in busy and row.get('gpu_index') not in busy_gpus
        return (1 if free else 0, float(row.get('size_gb') or 0.0))

    loaded.sort(key=rank, reverse=True)
    return loaded[0], ''


def _titan_index(state: dict[str, Any], settings: dict[str, Any]) -> int | None:
    want = str(settings.get('remote_load_gpu') or 'titan').strip().lower()
    for gpu in state.get('gpus') or []:
        name = f'{gpu.get("name") or ""} {gpu.get("display_name") or ""}'.lower()
        if want and (want in name or want == str(gpu.get('index'))):
            return int(gpu['index'])
    return None


def remote_load_plan(state: dict[str, Any], row: dict[str, Any], settings: dict[str, Any]) -> tuple[bool, str]:
    """May we load this (not loaded) engine for a remote job? (ok, reason)."""
    if not settings.get('allow_remote_load'):
        return False, 'Loading models for remote jobs is turned off on this Console.'
    titan = _titan_index(state, settings)
    if titan is None:
        return False, 'The node has no TITAN GPU, and remote jobs may load models only there.'
    pinned = str(row.get('gpu_device') or '').strip()
    if pinned != str(titan):
        return False, (
            f'{row.get("label") or row.get("server_id")} is not pinned to the TITAN '
            f'(GPU {titan}); remote jobs never load models on other GPUs.'
        )
    gpu = next((g for g in state.get('gpus') or [] if g.get('index') == titan), {})
    if gpu.get('reserved_for') and float(row.get('size_gb') or 0.0) > RESERVED_MAX_MODEL_GB:
        return False, (
            f'The node\'s TITAN (GPU {titan}) is reserved for {gpu["reserved_for"]}; '
            'remote jobs do not load models there.'
        )
    free = _num(gpu.get('vram_free_gb'))
    need = float(row.get('size_gb') or 0.0) + 2.0
    reserve = float(settings.get('titan_reserve_gb') or 0.0)
    if free is None or not row.get('size_gb'):
        return False, 'Could not size the model or read the TITAN free memory.'
    if free - reserve < need:
        return False, (
            f'Not enough room on the TITAN: {free:.1f} GB free, the model needs about {need:.1f} GB '
            f'and {reserve:.0f} GB stay reserved for OneVoice.'
        )
    return True, ''


def _load_remote(node: dict[str, Any], server_id: str, settings: dict[str, Any]) -> None:
    """Load an engine on the node and wait until it is ready (blocking)."""
    _post_json(node, f'/api/servers/{quote(server_id, safe="")}/load', {}, timeout=30.0)
    deadline = time.time() + float(settings['remote_load_timeout_seconds'])
    while time.time() < deadline:
        state = refresh_node(node)
        row = next((r for r in state.get('servers') or [] if r.get('server_id') == server_id), None)
        if row and row.get('loaded'):
            return
        time.sleep(3.0)
    raise BorrowError(504, 'model_load_timeout', f'The node did not finish loading {server_id} in time.')


# --------------------------------------------------------------------------- chat


def _sse_usage(raw: bytes) -> dict[str, Any]:
    try:
        from core.chat_proxy import extract_stream_completion_stats

        meta = extract_stream_completion_stats(raw) or {}
    except Exception:
        meta = {}
    usage = meta.get('usage') if isinstance(meta.get('usage'), dict) else {}
    timings = meta.get('timings') if isinstance(meta.get('timings'), dict) else {}
    if not usage and timings:
        usage = {
            'prompt_tokens': int(timings.get('prompt_n') or 0),
            'completion_tokens': int(timings.get('predicted_n') or 0),
        }
    return usage


async def _ensure_online(node: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    node_id = str(node.get('id') or '')
    state = get_state(node_id)
    stale = (
        not state
        or not state.get('checked_at')
        or (time.time() - float(state['checked_at'])) > float(settings['stale_seconds'])
    )
    if state and state.get('online') and not stale:
        return state
    if state and not state.get('online') and not stale:
        raise _offline_error(node, state)
    state = await asyncio.to_thread(refresh_node, node)
    if not state.get('online'):
        raise _offline_error(node, state)
    return state


def _offline_error(node: dict[str, Any], state: dict[str, Any]) -> BorrowError:
    label = str(node.get('label') or node.get('id') or 'The node')
    last = state.get('last_online_at')
    seen = ''
    if last:
        seen = time.strftime(' Last seen %H:%M.', time.localtime(float(last)))
    return BorrowError(
        503, 'node_offline',
        f'{label} is offline (it may be switched off).{seen} Try again later.',
        node_id=str(node.get('id') or ''), retry_after_seconds=60,
    )


async def _wait_until_free(
    node: dict[str, Any],
    settings: dict[str, Any],
    body: dict[str, Any],
    needs_vision: bool,
    deadline: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Wait (bounded) until local apps leave the chosen engine and GPU free."""
    while True:
        state = await asyncio.to_thread(refresh_node, node)
        if not state.get('online'):
            raise _offline_error(node, state)
        local = analyze_local_use(
            state.get('servers') or [], state.get('gpus') or [],
            own_label=settings['client_label'],
            gpu_busy_percent=float(settings['gpu_busy_percent']),
        )
        row, why = choose_server(state, body, needs_vision=needs_vision, local=local)
        if row is None:
            loaded = [r['model_id'] or r['server_id'] for r in state.get('servers') or [] if r.get('loaded')]
            if why == 'unknown_model':
                raise BorrowError(
                    404, 'model_not_found',
                    f'The node has no engine for model {_wanted_model(body)!r}.', loaded_models=loaded,
                )
            if why == 'vision_unsupported':
                raise BorrowError(400, 'vision_unsupported', 'That model on the node does not take images.')
            raise BorrowError(
                409, 'no_loaded_model',
                'No model is loaded on the node' + (' that takes images.' if needs_vision else '.'),
                loaded_models=loaded,
            )
        if not row.get('loaded'):
            ok, reason = remote_load_plan(state, row, settings)
            if not ok:
                loaded = [r['model_id'] or r['server_id'] for r in state.get('servers') or [] if r.get('loaded')]
                raise BorrowError(409, 'model_not_loaded', reason, loaded_models=loaded)
            if not local['busy_gpus'] or row.get('gpu_index') not in local['busy_gpus']:
                await asyncio.to_thread(_load_remote, node, row['server_id'], settings)
                continue
        elif row['server_id'] not in local['busy_servers'] and row.get('gpu_index') not in local['busy_gpus']:
            return state, row
        if time.time() >= deadline:
            raise BorrowError(
                503, 'node_busy_local',
                'The node is busy with its own apps (OneVoice first): ' + '; '.join(local['reasons'][:3]),
                onevoice_busy=local['onevoice_busy'], retry_after_seconds=30,
            )
        await asyncio.sleep(max(0.5, float(settings['watch_seconds'])))


def _upstream_body(body: dict[str, Any], model_id: str = '') -> bytes:
    out = dict(body)
    # The node's proxy maps any model name to the loaded checkpoint, but a
    # router-mode llama-server refuses a request with no model at all.
    if model_id and not _wanted_model(out):
        out['model'] = model_id
    out['stream'] = True
    opts = out.get('stream_options') if isinstance(out.get('stream_options'), dict) else {}
    out['stream_options'] = {**opts, 'include_usage': True}
    return json.dumps(out).encode('utf-8')


async def borrow_chat(node_id: str, raw: bytes, *, request: Any = None):
    """Run one chat completion on a node, local apps first. Returns a Starlette response."""
    import httpx
    from fastapi.responses import JSONResponse, StreamingResponse

    from core.chat_proxy import aggregate_sse_to_completion, sse_stream_error_chunk

    cfg = load_config()
    settings = borrow_settings(cfg, node_id)
    node = get_remote_node(node_id, cfg)
    if not node:
        return JSONResponse(status_code=404, content=error_body('node_not_found', f'No node {node_id!r}.'))
    if node.get('enabled') is False:
        return JSONResponse(status_code=400, content=error_body('node_disabled', 'This node is turned off in Nodes.'))
    try:
        body = json.loads(raw.decode('utf-8', errors='replace') or '{}')
    except json.JSONDecodeError:
        body = None
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content=error_body('invalid_request_error', 'Body must be a JSON object.'))
    caller_stream = body.get('stream') is True
    try:
        from core.chat_vision import chat_messages_contain_images

        needs_vision = chat_messages_contain_images(body)
    except Exception:
        needs_vision = False

    started = time.time()
    deadline = started + float(settings['max_wait_seconds'])
    lock = _async_lock(node_id)
    q = _queue(node_id)
    try:
        await _ensure_online(node, settings)
    except BorrowError as exc:
        record_job(node_id, 'rejected_offline')
        return JSONResponse(status_code=exc.status, content=exc.body())

    with _QUEUE_LOCK:
        q['waiting'] = int(q.get('waiting') or 0) + 1
    acquired = False
    try:
        try:
            await asyncio.wait_for(lock.acquire(), timeout=max(0.1, deadline - time.time()))
            acquired = True
        except asyncio.TimeoutError:
            record_job(node_id, 'rejected_busy')
            return JSONResponse(status_code=503, content=error_body(
                'node_busy_queue', 'Another remote job is still running on the node; try again soon.',
                retry_after_seconds=30,
            ))
    finally:
        with _QUEUE_LOCK:
            q['waiting'] = max(0, int(q.get('waiting') or 0) - 1)

    released = False

    def release() -> None:
        nonlocal released
        if released:
            return
        released = True
        with _QUEUE_LOCK:
            q['running'] = None
        if acquired:
            lock.release()

    try:
        state, row = await _wait_until_free(node, settings, body, needs_vision, deadline)
    except BorrowError as exc:
        release()
        record_job(node_id, 'rejected_offline' if exc.code == 'node_offline' else (
            'rejected_busy' if exc.code.startswith('node_busy') else 'failed'
        ))
        return JSONResponse(status_code=exc.status, content=exc.body())
    except Exception as exc:
        release()
        record_job(node_id, 'failed')
        return JSONResponse(status_code=502, content=error_body('node_error', f'Node check failed: {exc}'))

    server_id = row['server_id']
    with _QUEUE_LOCK:
        q['running'] = {
            'server_id': server_id,
            'model_id': row.get('model_id') or server_id,
            'started_at': time.time(),
            'stream': caller_stream,
        }
    job_started = time.time()
    url = node_chat_url(node, server_id)
    headers = {
        **_node_headers(node),
        'Accept': 'text/event-stream',
        'Content-Type': 'application/json',
        'X-DFlash-Client': settings['client_label'],
    }
    client = httpx.AsyncClient(timeout=httpx.Timeout(
        connect=5.0, read=float(settings['read_timeout_seconds']), write=30.0, pool=5.0,
    ))
    preempt = {'flag': False, 'reason': ''}

    async def watch(response: httpx.Response) -> None:
        while True:
            await asyncio.sleep(max(0.5, float(settings['watch_seconds'])))
            try:
                snap = await asyncio.to_thread(refresh_node, node)
            except Exception:
                continue
            if not snap.get('online'):
                continue
            local = analyze_local_use(
                snap.get('servers') or [], snap.get('gpus') or [],
                own_label=settings['client_label'], own_server_id=server_id,
                check_gpu_load=False,
            )
            hit = server_id in local['busy_servers'] or row.get('gpu_index') in local['busy_gpus']
            if hit and (time.time() - job_started) >= float(settings['preempt_after_seconds']):
                preempt['flag'] = True
                preempt['reason'] = '; '.join(local['reasons'][:2])
                await response.aclose()
                return

    try:
        req = client.build_request('POST', url, content=_upstream_body(body, str(row.get('model_id') or server_id)), headers=headers)
        response = await client.send(req, stream=True)
    except Exception as exc:
        await client.aclose()
        release()
        record_job(node_id, 'failed')
        return JSONResponse(status_code=502, content=error_body('node_error', f'Could not reach the node: {exc}'))

    if response.status_code >= 400:
        detail = (await response.aread()).decode('utf-8', errors='replace')
        await response.aclose()
        await client.aclose()
        release()
        record_job(node_id, 'failed')
        try:
            content: Any = json.loads(detail)
        except json.JSONDecodeError:
            content = error_body('node_error', detail or f'HTTP {response.status_code}')
        return JSONResponse(status_code=response.status_code, content=content)

    watcher = asyncio.create_task(watch(response))
    route = {'X-DFlash-Node': node_id, 'X-DFlash-Node-Server': server_id}

    async def finish(raw_all: bytes, failed: bool) -> None:
        watcher.cancel()
        try:
            await response.aclose()
        except Exception:
            pass
        await client.aclose()
        release()
        seconds = time.time() - job_started
        if preempt['flag']:
            record_job(node_id, 'preempted', usage=_sse_usage(raw_all), seconds=seconds)
        elif failed:
            record_job(node_id, 'failed', seconds=seconds)
        else:
            record_job(node_id, 'done', usage=_sse_usage(raw_all), seconds=seconds)

    preempt_message = (
        'Cancelled: the node needs this GPU for its own apps (OneVoice first). '
    )

    if caller_stream:
        async def stream_body():
            collected = bytearray()
            failed = False
            try:
                try:
                    async for chunk in response.aiter_raw():
                        collected.extend(chunk)
                        yield chunk
                except Exception:
                    if not preempt['flag']:
                        failed = True
                        yield sse_stream_error_chunk('The node connection broke during the answer.')
                if preempt['flag']:
                    frame = json.dumps(error_body(
                        'preempted_by_local', preempt_message + preempt['reason'], retry_after_seconds=60,
                    ))
                    yield f'data: {frame}\n\n'.encode('utf-8') + b'data: [DONE]\n\n'
            finally:
                await finish(bytes(collected), failed)

        return StreamingResponse(
            stream_body(),
            media_type='text/event-stream',
            headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no', **route},
        )

    collected = bytearray()
    failed = False
    try:
        async for chunk in response.aiter_raw():
            collected.extend(chunk)
    except Exception:
        failed = not preempt['flag']
    await finish(bytes(collected), failed)
    if preempt['flag']:
        return JSONResponse(status_code=503, content=error_body(
            'preempted_by_local', preempt_message + preempt['reason'], retry_after_seconds=60,
        ), headers=route)
    if failed:
        return JSONResponse(status_code=502, content=error_body(
            'node_error', 'The node connection broke during the answer.',
        ), headers=route)
    payload = aggregate_sse_to_completion(bytes(collected))
    payload.setdefault('object', 'chat.completion')
    payload.setdefault('created', int(job_started))
    payload.setdefault('model', row.get('model_id') or server_id)
    return JSONResponse(content=payload, headers=route)


# --------------------------------------------------------------------------- models / report


def node_models(node_id: str) -> dict[str, Any]:
    """OpenAI ``/v1/models`` list of what a remote job can use on the node."""
    state = get_state(node_id) or {}
    settings = borrow_settings(node_id=node_id)
    data = []
    for row in state.get('servers') or []:
        loadable = False
        if not row.get('loaded'):
            loadable, _ = remote_load_plan(state, row, settings)
            if not loadable:
                continue
        data.append({
            'id': row.get('model_id') or row.get('server_id'),
            'object': 'model',
            'owned_by': f'node:{node_id}',
            'dflash': {
                'server_id': row.get('server_id'),
                'label': row.get('label'),
                'loaded': row.get('loaded') is True,
                'loads_on_demand': loadable,
                'gpu_index': row.get('gpu_index'),
                'vision': row.get('vision') is True,
                'context_size': row.get('context_size'),
            },
        })
    return {'object': 'list', 'data': data}


def node_report(node: dict[str, Any], *, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    node_id = str(node.get('id') or '')
    settings = settings or borrow_settings(node_id=node_id)
    state = get_state(node_id) or _blank_state(node)
    if node.get('enabled') is False:
        state['status'] = 'disabled'
        state['online'] = False
    q = queue_snapshot(node_id)
    running = q.get('running') or {}
    local = analyze_local_use(
        state.get('servers') or [], state.get('gpus') or [],
        own_label=settings['client_label'], own_server_id=str(running.get('server_id') or ''),
        gpu_busy_percent=float(settings['gpu_busy_percent']), check_gpu_load=not running,
    )
    gpus = []
    for gpu in state.get('gpus') or []:
        gpus.append({
            'index': gpu.get('index'),
            'name': gpu.get('name') or '',
            'display_name': gpu.get('display_name') or '',
            'vram_total_gb': gpu.get('vram_total_gb'),
            'vram_used_gb': gpu.get('vram_used_gb'),
            'vram_free_gb': gpu.get('vram_free_gb'),
            'load_percent': gpu.get('load_percent'),
            'local_busy': gpu.get('index') in local['busy_gpus'],
        })
    models = [
        {
            'server_id': row.get('server_id'),
            'model_id': row.get('model_id'),
            'label': row.get('label'),
            'gpu_index': row.get('gpu_index'),
            'vision': row.get('vision') is True,
            'generating': row.get('generating') is True,
            'local_busy': row.get('server_id') in local['busy_servers'],
        }
        for row in state.get('servers') or [] if row.get('loaded')
    ]
    return {
        'id': node_id,
        'label': str(node.get('label') or node_id),
        'online': state.get('online') is True,
        'status': state.get('status') or 'unknown',
        'checked_at': state.get('checked_at'),
        'last_online_at': state.get('last_online_at'),
        'latency_ms': state.get('latency_ms'),
        'error': state.get('error') or '',
        'remote_version': state.get('remote_version') or '',
        'gpus': gpus,
        'loaded_models': models,
        'onevoice': {
            'busy': local['onevoice_busy'],
            'local_busy': local['busy'],
            'state': 'busy' if local['busy'] else 'idle',
            'reasons': local['reasons'],
        },
        'queue': q,
        'today': day_stats(node_id),
    }


def nodes_report(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    config = cfg or load_config()
    settings = borrow_settings(config)
    nodes = [
        node_report(node, settings=borrow_settings(config, str(node.get('id') or '')))
        for node in list_remote_nodes(config)
    ]
    return {
        'success': True,
        'schema': REPORT_SCHEMA,
        'generated_at': time.time(),
        'client_label': settings['client_label'],
        'count': len(nodes),
        'nodes': nodes,
    }
