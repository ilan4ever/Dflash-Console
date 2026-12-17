"""Automatic VRAM checks before engine loads — performance mode caps concurrent models."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core.config import (
    is_embedding_server,
    list_servers,
    normalize_hardware_settings,
    normalize_load_settings,
    normalize_server,
)
from core.gpu_devices import VRAM_HEADROOM_GB, get_gpu_devices_payload, resolve_role_gpu_launch_params
from core.gpu_policy import gpu_performance_mode, gpu_policy_for_config, vram_headroom_gb
from core.model_stack import resolve_model_stack
from core.system_stats import _query_gpus_live

_MODEL_SHARD_RE = re.compile(
    r'^(?P<prefix>.+?)(?:[-_])\d{5}-of-\d{5}(?P<suffix>\.[^.]+)$',
    re.IGNORECASE,
)

_GUARDRAIL_CONTEXT_CAP = 32768
# Drafter context + compute buffers, not in the file sizes. Measured 15 Dec 2026:
# Gemma 31B quant + drafter + vision took +19.1 GB against an estimate of 16.56.
_DRAFT_RUNTIME_GB = 1.5


def _desktop_vram_reserve_gb(cfg: dict[str, Any]) -> float:
    policy = gpu_policy_for_config(cfg)
    reserve = policy.get('desktop_vram_reserve_gb')
    if reserve is None:
        return 2.0
    return float(reserve)


def _guardrail_context_size(server: dict[str, Any]) -> int:
    context = max(2048, int(server.get('context_size') or 8192))
    return min(context, _GUARDRAIL_CONTEXT_CAP)


def _model_param_b_hint(server: dict[str, Any]) -> float:
    blob = ' '.join([
        str(server.get('model_id') or ''),
        str(server.get('id') or ''),
        str(server.get('label') or ''),
        str(server.get('profile') or ''),
    ]).lower()
    match = re.search(r'(\d+)\s*b', blob)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return 12.0


def _estimate_kv_cache_gb(server: dict[str, Any], context: int) -> float:
    weights_b = _model_param_b_hint(server)
    ctx = max(2048, int(context))
    if ctx >= 65536:
        return 6.0 if weights_b >= 27 else 3.5
    if ctx >= 32768:
        return 3.5 if weights_b >= 27 else 2.0
    if ctx >= 8192:
        return 1.5
    return round((ctx / 8192) * 0.4, 2)


def _vram_headroom_gb(cfg: dict[str, Any]) -> float:
    return vram_headroom_gb(cfg)


def _loaded_engine_gpu_index(
    server: dict[str, Any],
    cfg: dict[str, Any],
    estimated_gb: float,
) -> int:
    raw = str(server.get('gpu_device') or 'auto').strip().lower()
    if raw not in ('', 'auto', 'automatic'):
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    devices = _gpu_snapshot(cfg)
    if not devices:
        return 0
    hardware = normalize_hardware_settings(cfg.get('hardware_settings'))
    launch = resolve_role_gpu_launch_params(
        server.get('gpu_device'),
        model_id=str(server.get('model_id') or server.get('label') or ''),
        gpus=devices,
        hardware=hardware,
        context_size=_guardrail_context_size(server),
        required_gb=estimated_gb,
        headroom_gb=_vram_headroom_gb(cfg),
        tensor_split=str(server.get('tensor_split') or ''),
    )
    return int(launch.get('main_gpu') or 0)


def _probe_loaded_models(api_url: str) -> list[str]:
    from core.runtime import probe_runtime_state

    try:
        loaded_ids, _loading, _router, _progress, _fetch_ok = probe_runtime_state(api_url)
        return [str(item).strip() for item in loaded_ids if str(item).strip()]
    except Exception:
        return []


def count_loaded_console_engines(
    cfg: dict[str, Any],
    *,
    exclude_server_id: str | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Return (count, rows) for Console engines that currently hold GPU weights."""
    from core.net_listeners import configured_listening_ports

    exclude = str(exclude_server_id or '').strip()
    enabled = [
        server for server in list_servers(cfg)
        if server.get('enabled', True)
        and str(server.get('id') or '')
        and (not exclude or str(server.get('id') or '') != exclude)
    ]
    open_ports = configured_listening_ports(enabled)
    rows: list[dict[str, Any]] = []
    for server in enabled:
        server_id = str(server.get('id') or '')
        port = int(server.get('port') or 0)
        api_url = str(server.get('api_url') or '')
        if port <= 0 or port not in open_ports or not api_url:
            continue
        loaded = _probe_loaded_models(api_url)
        if not loaded:
            continue
        estimate = _estimate_load_gb(normalize_server(server), cfg)
        rows.append({
            'id': server_id,
            'label': str(server.get('label') or server_id),
            'port': port,
            'loaded_models': loaded,
            'estimated_gb': estimate,
            'is_embedding': is_embedding_server(server),
            'gpu_index': _loaded_engine_gpu_index(normalize_server(server), cfg, estimate),
        })
    return len(rows), rows


def gpu_budget_snapshot(cfg: dict[str, Any]) -> dict[str, Any]:
    """Observability: VRAM usage, loaded engines, and policy limits."""
    policy = gpu_policy_for_config(cfg)
    devices = _gpu_snapshot(cfg)
    total_gb = round(sum(float(item.get('vram_gb') or 0.0) for item in devices), 2)
    free_gb = round(sum(float(item.get('vram_free_gb') or 0.0) for item in devices), 2)
    used_gb = round(max(0.0, total_gb - free_gb), 2)
    loaded_count, loaded_rows = count_loaded_console_engines(cfg)
    return {
        'success': True,
        'performance_mode': policy.get('mode'),
        'desktop_vram_reserve_gb': policy.get('desktop_vram_reserve_gb'),
        'loaded_engine_count': loaded_count,
        'loaded_engines': loaded_rows,
        'vram_total_gb': total_gb,
        'vram_used_gb': used_gb,
        'vram_free_gb': free_gb,
        'gpus': devices,
    }


def _enabled_gpu_indices(cfg: dict[str, Any]) -> list[int]:
    hw = normalize_hardware_settings(cfg.get('hardware_settings'))
    enabled = hw.get('enabled_gpu_indices') or []
    if enabled:
        return [int(i) for i in enabled]
    gpus = get_gpu_devices_payload().get('gpus') or []
    return [int(g['index']) for g in gpus if g.get('index') is not None]


def _path_size_gb(path: str | Path) -> float:
    """Return a model's on-disk size, including all GGUF shard files."""
    candidate = Path(path)
    try:
        if candidate.is_dir():
            return round(
                sum(item.stat().st_size for item in candidate.rglob('*') if item.is_file())
                / (1024 ** 3),
                2,
            )
        if not candidate.is_file():
            return 0.0
        match = _MODEL_SHARD_RE.match(candidate.name)
        if match:
            pattern = re.compile(
                rf'^{re.escape(match.group("prefix"))}(?:[-_])\d{{5}}-of-\d{{5}}'
                rf'{re.escape(match.group("suffix"))}$',
                re.IGNORECASE,
            )
            shard_total = sum(
                item.stat().st_size
                for item in candidate.parent.iterdir()
                if item.is_file() and pattern.match(item.name)
            )
            if shard_total:
                return round(shard_total / (1024 ** 3), 2)
        return round(candidate.stat().st_size / (1024 ** 3), 2)
    except OSError:
        return 0.0


def _component_size_gb(row: dict[str, Any]) -> float:
    metadata_size = 0.0
    try:
        metadata_size = max(0.0, float(row.get('size_gb') or 0.0))
    except (TypeError, ValueError):
        pass
    return max(metadata_size, _path_size_gb(str(row.get('path') or '')))


def _load_components(server: dict[str, Any], cfg: dict[str, Any]) -> dict[str, float]:
    """Find target/draft sizes without losing zero-byte GGUF shard headers."""
    adhoc_path = str(server.get('adhoc_model_path') or '').strip()
    target_path = str(server.get('target_path') or '').strip()
    # A load naming the engine's own model still brings its drafter and vision file.
    if adhoc_path and not (target_path and Path(adhoc_path) == Path(target_path)):
        return {
            'target_gb': _path_size_gb(adhoc_path),
            'draft_gb': 0.0,
        }

    target_gb = 0.0
    draft_gb = 0.0
    try:
        stack = resolve_model_stack(server, cfg=cfg)
    except (OSError, TypeError, ValueError):
        stack = []
    for row in stack:
        if not isinstance(row, dict) or not row.get('path'):
            continue
        size_gb = _component_size_gb(row)
        role = str(row.get('role') or '').lower()
        if role.startswith('draft'):
            draft_gb += size_gb
        else:
            target_gb += size_gb
    return {
        'target_gb': round(target_gb, 2),
        'draft_gb': round(draft_gb, 2),
    }


def _gpu_snapshot(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Return enabled GPUs with current free VRAM in the launcher's field names.

    Only GPU memory is needed here, so query the GPUs directly.  The full
    system-stats payload also shells out to PowerShell for CPU/RAM, which made
    VRAM-budget callers (runtime recommendations, load plans) take 2-6s.
    """
    indices = set(_enabled_gpu_indices(cfg))
    stats = {'gpus': _query_gpus_live()}
    detected = {
        int(gpu.get('index')): gpu
        for gpu in get_gpu_devices_payload().get('gpus') or []
        if gpu.get('index') is not None
    }
    result: list[dict[str, Any]] = []
    for raw in stats.get('gpus') or []:
        try:
            index = int(raw.get('index'))
        except (TypeError, ValueError):
            continue
        if index not in indices:
            continue
        total = float(raw.get('vram_total_gb') or 0.0)
        used = float(raw.get('vram_used_gb') or 0.0)
        if total <= 0:
            continue
        result.append({
            'index': index,
            'name': raw.get('name') or detected.get(index, {}).get('name') or f'GPU {index}',
            'display_name': detected.get(index, {}).get('display_name') or raw.get('display_name') or f'GPU {index}',
            'vram_gb': total,
            'vram_free_gb': round(max(0.0, total - used), 2),
        })
    if result:
        return result
    for raw in detected.values():
        try:
            index = int(raw.get('index'))
            total = float(raw.get('vram_gb') or 0.0)
        except (TypeError, ValueError):
            continue
        if index in indices and total > 0:
            result.append({
                **raw,
                'vram_free_gb': round(total * 0.85, 2),
            })
    return sorted(result, key=lambda item: int(item['index']))


def _vram_budget(cfg: dict[str, Any]) -> tuple[float, float, int]:
    """Return (free_gb, total_gb, gpu_count) for enabled GPUs."""
    devices = _gpu_snapshot(cfg)
    return (
        round(sum(float(item.get('vram_free_gb') or 0.0) for item in devices), 2),
        round(sum(float(item.get('vram_gb') or 0.0) for item in devices), 2),
        len(devices),
    )


def _extra_runtime_gb(server: dict[str, Any], draft_gb: float) -> float:
    """Vision projector and drafter buffers on top of weights and KV cache."""
    adhoc = str(server.get('adhoc_model_path') or '').strip()
    target = str(server.get('target_path') or '').strip()
    if adhoc and not (target and Path(adhoc) == Path(target)):
        return 0.0
    mmproj = str(server.get('mmproj_path') or '').strip()
    vision_gb = _path_size_gb(mmproj) if mmproj else 0.0
    return round(vision_gb + (_DRAFT_RUNTIME_GB if draft_gb > 0 else 0.0), 2)


def _estimate_load_gb(server: dict[str, Any], cfg: dict[str, Any]) -> float:
    components = _load_components(server, cfg)
    weights_gb = components['target_gb'] + components['draft_gb']
    context = _guardrail_context_size(server)
    load = normalize_load_settings(server.get('load_settings'))
    gpu_layers = int(load.get('gpu_layers') or 99)
    on_gpu = min(1.0, max(0.0, gpu_layers / 99.0))
    kv_gb = _estimate_kv_cache_gb(server, context)
    gpu_weights = components['target_gb'] * on_gpu + components['draft_gb']
    cpu_weights = weights_gb * (1.0 - on_gpu) * 0.25
    extra_gb = _extra_runtime_gb(server, components['draft_gb'])
    return round(gpu_weights + kv_gb + cpu_weights + extra_gb, 2)


def _load_plan(server: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    components = _load_components(server, cfg)
    target_gb = components['target_gb']
    draft_gb = components['draft_gb']
    weights_gb = round(target_gb + draft_gb, 2)
    context = _guardrail_context_size(server)
    load = normalize_load_settings(server.get('load_settings'))
    gpu_layers = int(load.get('gpu_layers') or 99)
    gpu_fraction = min(1.0, max(0.0, gpu_layers / 99.0))
    gpu_weights_gb = round((target_gb * gpu_fraction) + draft_gb, 2)
    kv_cache_gb = _estimate_kv_cache_gb(server, context)
    hardware = normalize_hardware_settings(cfg.get('hardware_settings'))
    from core.model_presets import _kv_offload_enabled

    kv_on_gpu = _kv_offload_enabled(server, hardware)
    gpu_kv_gb = kv_cache_gb if kv_on_gpu else 0.0
    cpu_kv_gb = 0.0 if kv_on_gpu else kv_cache_gb
    extra_gb = _extra_runtime_gb(server, draft_gb)
    need_gb = gpu_weights_gb + gpu_kv_gb + extra_gb
    devices = _gpu_snapshot(cfg)
    free_gb = round(sum(float(item.get('vram_free_gb') or 0.0) for item in devices), 2)
    total_gb = round(sum(float(item.get('vram_gb') or 0.0) for item in devices), 2)
    model_hint = str(server.get('model_id') or server.get('label') or 'model')
    headroom = _vram_headroom_gb(cfg)
    launch = resolve_role_gpu_launch_params(
        server.get('gpu_device'),
        model_id=model_hint,
        gpus=devices,
        hardware=hardware,
        context_size=context,
        required_gb=need_gb,
        headroom_gb=headroom,
        tensor_split=str(server.get('tensor_split') or ''),
    )
    selected = {
        int(item['index']): item
        for item in devices
        if item.get('index') is not None
    }
    split_mode = str(launch.get('split_mode') or 'none').lower()
    main_gpu = int(launch.get('main_gpu') or 0)
    allocations: list[dict[str, Any]] = []

    if split_mode == 'none' or len(selected) <= 1:
        device = selected.get(main_gpu)
        if device is not None:
            allocations.append({
                **device,
                'required_gb': round(need_gb, 2),
            })
    else:
        raw_shares = [
            float(part.strip())
            for part in str(launch.get('tensor_split') or '').split(',')
            if part.strip()
        ]
        ordered = [selected[index] for index in sorted(selected)]
        if len(raw_shares) != len(ordered) or sum(raw_shares) <= 0:
            raw_shares = [float(item.get('vram_gb') or 0.0) for item in ordered]
        share_total = sum(raw_shares) or 1.0
        for device, raw_share in zip(ordered, raw_shares):
            share = max(0.0, raw_share / share_total)
            allocations.append({
                **device,
                'required_gb': round(need_gb * share, 2),
            })

    for allocation in allocations:
        allocation['headroom_gb'] = round(
            float(allocation.get('vram_free_gb') or 0.0)
            - float(allocation.get('required_gb') or 0.0),
            2,
        )
    headroom = _vram_headroom_gb(cfg)
    fits = bool(allocations) and all(
        float(item.get('required_gb') or 0.0) + headroom
        <= float(item.get('vram_free_gb') or 0.0)
        for item in allocations
    )
    required_gpu_gb = round(
        max((float(item.get('required_gb') or 0.0) for item in allocations), default=0.0),
        2,
    )
    usage_ratio = max(
        (
            float(item.get('required_gb') or 0.0)
            / max(float(item.get('vram_free_gb') or 0.0), 0.01)
            for item in allocations
        ),
        default=0.0,
    )
    return {
        'target_gb': target_gb,
        'draft_gb': draft_gb,
        'weights_gb': weights_gb,
        'gpu_weights_gb': gpu_weights_gb,
        'kv_cache_gb': kv_cache_gb,
        'extra_gb': extra_gb,
        'gpu_kv_gb': gpu_kv_gb,
        'cpu_kv_gb': cpu_kv_gb,
        'gpu_layers': gpu_layers,
        'gpu_fraction': round(gpu_fraction, 3),
        'context_size': context,
        'free_gb': free_gb,
        'total_gb': total_gb,
        'gpu_count': len(devices),
        'main_gpu': main_gpu,
        'split_mode': split_mode,
        'tensor_split': str(launch.get('tensor_split') or ''),
        'gpu_required_gb': required_gpu_gb,
        'usage_ratio': round(usage_ratio, 3),
        'fits': fits,
        'kv_on_gpu': kv_on_gpu,
        'allocations': allocations,
    }


def _memory_message(plan: dict[str, Any], *, level: str) -> str:
    allocations = plan.get('allocations') or []
    model_name = Path(str(plan.get('model_name') or 'model')).name
    weights = float(plan.get('weights_gb') or 0.0)
    gpu_weights = float(plan.get('gpu_weights_gb') or 0.0)
    gpu_kv = float(plan.get('gpu_kv_gb') or 0.0)
    kv_location = 'GPU VRAM' if plan.get('kv_on_gpu') else 'system RAM'
    requirement = float(plan.get('gpu_required_gb') or 0.0)
    total_required = round(sum(float(item.get('required_gb') or 0.0) for item in allocations), 2)
    if len(allocations) == 1:
        device = allocations[0]
        gpu_label = device.get('display_name') or f"GPU {device.get('index')}"
        detail = (
            f'GPU {device.get("index")} ({gpu_label}) has '
            f'{float(device.get("vram_free_gb") or 0.0):.1f} GB free'
        )
        requirement_text = f'{requirement:.1f} GB of GPU memory is required'
    else:
        detail = '; '.join(
            f'GPU {item.get("index")} needs {float(item.get("required_gb") or 0.0):.1f} GB '
            f'and has {float(item.get("vram_free_gb") or 0.0):.1f} GB free'
            for item in allocations
        )
        requirement_text = (
            f'{total_required:.1f} GB of GPU memory is required across {len(allocations)} GPUs'
        )

    prefix = 'Cannot load' if level == 'block' else 'VRAM warning for'
    weight_detail = f'{gpu_weights:.1f} GB model weights on GPU'
    if gpu_weights + 0.05 < weights:
        weight_detail += f' ({weights:.1f} GB total; remaining layers use system RAM)'
    message = (
        f'{prefix} {model_name}: about {requirement_text} '
        f'({weight_detail} + {gpu_kv:.1f} GB KV cache on {kv_location}), {detail}.'
    )
    if level == 'block':
        if str(plan.get('split_mode') or 'none') == 'none':
            message += ' The current launch uses one GPU only.'
            headroom = float(plan.get('desktop_vram_reserve_gb') or VRAM_HEADROOM_GB)
            if float(plan.get('free_gb') or 0.0) + headroom < requirement:
                message += (
                    f' All enabled GPUs currently have only {float(plan.get("free_gb") or 0.0):.1f} GB '
                    'free in total, so splitting also requires unloading other GPU models.'
                )
            message += (
                ' Unload another GPU model, lower GPU layers or context, '
                'disable GPU KV offload to use system RAM, or enable multi-GPU splitting.'
            )
        else:
            message += (
                ' Unload another GPU model, lower GPU layers or context, '
                'or disable GPU KV offload to use system RAM.'
            )
    else:
        message += ' Close other GPU apps before loading if possible.'
    return message


def _exceeds_max_vram(plan: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """True when projected GPU usage exceeds the global max_vram_usage_gb cap."""
    hardware = normalize_hardware_settings(cfg.get('hardware_settings'))
    max_gb = float(hardware.get('max_vram_usage_gb') or 0.0)
    if max_gb <= 0:
        return False
    required = float(plan.get('gpu_required_gb') or 0.0)
    return required > max_gb


def _attach_unload_first(plan: dict[str, Any]) -> None:
    """Add structured unload hints when VRAM is blocked by other loaded engines."""
    loaded_rows = [
        row for row in (plan.get('loaded_engines') or [])
        if isinstance(row, dict) and not row.get('is_embedding')
    ]
    if not loaded_rows:
        return
    target_gpu = int(plan.get('main_gpu') or 0)
    blocking_rows = [
        row for row in loaded_rows
        if int(row.get('gpu_index') or target_gpu) == target_gpu
    ] or loaded_rows
    allocations = plan.get('allocations') or []
    free_gb = round(
        sum(float(item.get('vram_free_gb') or 0.0) for item in allocations),
        2,
    )
    unload_first = [
        {
            'server_id': str(row.get('id') or ''),
            'label': str(row.get('label') or row.get('id') or ''),
            'estimated_gb': float(row.get('estimated_gb') or 0.0),
            'loaded_models': row.get('loaded_models') or [],
        }
        for row in blocking_rows
        if str(row.get('id') or '').strip()
    ]
    plan['unload_first'] = unload_first
    plan['vram_free_gb'] = free_gb
    if unload_first and plan.get('level') == 'block':
        engine_ids = ', '.join(item['server_id'] for item in unload_first)
        plan['message'] = (
            f'{str(plan.get("message") or "").rstrip(".")}. '
            f'Unload {engine_ids} first ({free_gb:.1f} GB VRAM free).'
        )


def plan_engine_gpu_launch(server: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve main_gpu / split for a server using live VRAM and policy headroom."""
    plan = _load_plan(normalize_server(server), cfg)
    return {
        'main_gpu': int(plan.get('main_gpu') or 0),
        'split_mode': str(plan.get('split_mode') or 'none'),
        'tensor_split': str(plan.get('tensor_split') or ''),
    }


CARD_BUDGET_RATIO = 0.90
# Ilan 17 Dec 2026 11:02: the RTX 4090 may fill to 95% (Qwen 4 + the Flow model; the shared context pool is
# reserved at load, so it does not grow). Other cards stay at 90%. config 'card_budget' {"<index>": ratio} overrides.
CARD_BUDGET_BY_NAME = {'4090': 0.95}


def card_budget_ratio(cfg: dict[str, Any] | None, index: int | None, name: str) -> float:
    over = (cfg or {}).get('card_budget') or {}
    if index is not None and str(index) in over:
        try:
            return min(0.98, max(0.5, float(over[str(index)])))
        except (TypeError, ValueError):
            pass
    for key, ratio in CARD_BUDGET_BY_NAME.items():
        if key in str(name or ''):
            return ratio
    return CARD_BUDGET_RATIO


def _card_over_budget(
    plan: dict[str, Any],
    loaded_rows: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
    server_id: str = '',
) -> dict[str, Any] | None:
    """Refusal payload when this load would take a card past its budget (90%, the 4090 95%) of total VRAM, else None."""
    from core.load_refusal import build_refusal, priority_of, role_of, running_rows

    for item in plan.get('allocations') or []:
        total = float(item.get('vram_gb') or 0.0)
        if total <= 0:
            continue
        free = float(item.get('vram_free_gb') or 0.0)
        used = total - free
        need = float(item.get('required_gb') or 0.0)
        try:
            index = int(item.get('index'))
        except (TypeError, ValueError):
            index = None
        ratio = card_budget_ratio(cfg, index, str(item.get('name') or ''))
        limit = f'{ratio * 100:.0f}%'
        if (used + need) / total <= ratio:
            continue
        here = [
            row for row in loaded_rows
            if index is None or row.get('gpu_index') in (None, index)
        ]
        running = running_rows(cfg, here)
        names = '; '.join(f"{r['label']} (port {r['port']}, ~{r['gb']:.1f} GB)" for r in running) or 'other programs'
        card = f'GPU {index}' if index is not None else 'the GPU'
        message = (
            f'Refused: this load would take {card} to about {(used + need) / total * 100:.0f}% '
            f'({used + need:.1f} of {total:.1f} GB), over the {limit} limit. '
            f'Already running there: {names}. Unload one first.'
        )
        reason = 'card_over_90'
        mine = priority_of(cfg, server_id)
        higher = [r for r in running if r['priority'] < mine]
        if higher:
            top = higher[0]
            who = top['role'] or top['label']
            reason = 'lower_priority'
            message = (
                f"Refused: {who} ({top['label']}) has higher priority on {card} and this load "
                f'would take it to about {(used + need) / total * 100:.0f}% (over {limit}). '
                f'The Console never unloads it automatically; unload a model yourself or load on another card.'
            )
        elif running and mine < min(r['priority'] for r in running):
            message += ' (This model has the higher priority, but the Console never unloads the other one by itself.)'
        return build_refusal(
            reason, message, card=index, card_name=str(item.get('name') or ''),
            free_gb=free, need_gb=need, running=running,
        )
    return None


def assess_load(
    server: dict[str, Any],
    cfg: dict[str, Any],
    *,
    exclude_server_id: str | None = None,
) -> dict[str, Any]:
    """Estimate the selected launch, including strategy and current free VRAM."""
    plan = _load_plan(server, cfg)
    plan['model_name'] = Path(
        str(server.get('adhoc_model_path') or server.get('model_id') or server.get('label') or 'model')
    ).name
    plan['desktop_vram_reserve_gb'] = _desktop_vram_reserve_gb(cfg)
    plan['performance_mode'] = gpu_performance_mode(cfg)
    server_id = str(exclude_server_id or server.get('id') or '').strip()
    loaded_count, loaded_rows = count_loaded_console_engines(cfg, exclude_server_id=server_id or None)
    plan['loaded_engine_count'] = loaded_count
    plan['loaded_engines'] = loaded_rows
    if int(plan.get('gpu_count') or 0) <= 0:
        plan.update({
            'level': 'warn',
            'message': 'No enabled NVIDIA GPU detected. The engine may run on CPU only and load slowly.',
        })
    elif not plan.get('allocations'):
        plan.update({
            'level': 'block',
            'message': 'The selected GPU is not available. Enable a detected GPU or choose another engine device.',
        })
    elif not plan.get('fits'):
        plan.update({
            'level': 'block',
            'message': _memory_message(plan, level='block'),
        })
    elif _exceeds_max_vram(plan, cfg):
        plan.update({
            'level': 'block',
            'message': (
                f"Loading this model would use about {plan.get('gpu_required_gb', 0.0):.1f} GB VRAM, "
                f"which exceeds the configured max_vram_usage_gb limit of "
                f"{normalize_hardware_settings(cfg.get('hardware_settings')).get('max_vram_usage_gb', 0.0):.1f} GB."
            ),
        })
    elif (refusal := _card_over_budget(plan, loaded_rows, cfg, server_id)) is not None:
        plan.update({
            'level': 'block',
            'message': refusal['message'],
            'refusal': refusal,
        })
    elif float(plan.get('usage_ratio') or 0.0) >= 0.85:
        plan.update({
            'level': 'warn',
            'message': _memory_message(plan, level='warn'),
        })
    else:
        plan.update({
            'level': 'ok',
            'message': '',
        })
    if plan.get('level') == 'block' and not plan.get('refusal'):
        from core.load_refusal import build_refusal, running_rows

        alloc = (plan.get('allocations') or [{}])[0]
        try:
            card = int(alloc.get('index'))
        except (TypeError, ValueError):
            card = None
        plan['refusal'] = build_refusal(
            'insufficient_vram', str(plan.get('message') or 'insufficient VRAM'),
            card=card, card_name=str(alloc.get('name') or ''),
            free_gb=alloc.get('vram_free_gb'), need_gb=alloc.get('required_gb'),
            running=running_rows(cfg, loaded_rows),
        )
    if plan.get('level') == 'block':
        _attach_unload_first(plan)
        if plan.get('refusal'):
            plan['refusal']['message'] = str(plan.get('message') or plan['refusal']['message'])
    plan['estimated_gb'] = plan.get('gpu_required_gb', 0.0)
    return plan
