"""Shared catalog load dispatch used by API routes and HF install."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import HTTPException

from core.config import (
    get_model_parallel_slots,
    get_server,
    is_embedding_server,
    list_servers,
    load_config,
    model_slots_key,
    normalize_inference_settings,
    normalize_load_settings,
    normalize_server,
)
from core.engine_state import note_engine_loaded, note_engine_on
from core.gpu_devices import validate_gpu_device
from core.gpu_lock import (
    GpuPlacementRefused,
    lock_refusal,
    path_size_gb,
    reserved_refusal,
    runtime_gpu_choice,
)
from core.local_models import list_local_models
from core.memory_guardrails import assess_load
from core.server_boot import checkpoint_already_loaded, find_target_loaded_elsewhere, load_server_checkpoint


def _release_peer_llm_engines(keep: str) -> None:
    from core.runtimes import get_runtime_adapter

    for runtime_id in ('vllm', 'transformers', 'freetoken'):
        if runtime_id == keep:
            continue
        adapter = get_runtime_adapter(runtime_id)
        if adapter is None or not callable(getattr(adapter, 'health', None)):
            continue
        try:
            if adapter.health().get('running') and callable(getattr(adapter, 'unload', None)):
                adapter.unload()
        except Exception:
            pass


def _unload_console_engine_for_ownership(server_id: str, *, cfg: dict[str, Any]) -> bool:
    """Unload one Console-owned llama engine for the opt-in auto-switch mode."""
    from core.config import get_server
    from core.runtime import build_server_status, unload_model

    server = get_server(cfg, server_id)
    if not server:
        return False
    normalized = normalize_server(dict(server))
    try:
        status = build_server_status(normalized, cfg=cfg, live_probe=True)
    except Exception:
        status = {}
    model_id = str(
        status.get('active_model_id')
        or normalized.get('model_id')
        or (status.get('loaded_models') or [''])[0]
        or ''
    ).strip()
    if not model_id:
        return False
    result = unload_model(
        api_url=str(normalized.get('api_url') or ''),
        model_id=model_id,
    )
    return bool(result.get('success'))


def execute_catalog_load(
    *,
    path: str | None = None,
    model_id: str | None = None,
    server_id: str | None = None,
    context_size: int | None = None,
    gpu_device: str | None = None,
    load_settings: dict[str, Any] | None = None,
    inference_settings: dict[str, Any] | None = None,
    requested_runtime_id: str | None = None,
    loaded_by: str = 'api',
    component_key: str = '',
    component_label: str = '',
    component_role: str = '',
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a model from the local catalog by path or model_id."""
    config = cfg or load_config()
    try:
        requested_gpu = validate_gpu_device(gpu_device) if gpu_device is not None else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if requested_gpu not in (None, 'auto'):
        from core.gpu_devices import get_gpu_devices_payload

        selected = next(
            (item for item in get_gpu_devices_payload().get('gpus') or []
             if str(item.get('index')) == requested_gpu),
            None,
        )
        if selected is None:
            raise HTTPException(
                status_code=409,
                detail={
                    'error': 'gpu_unavailable',
                    'gpu_device': requested_gpu,
                    'message': f'GPU {requested_gpu} is not detected on this machine.',
                },
            )
    catalog = list_local_models(cfg=config)
    models = catalog.get('models') or []
    resolved_path = str(path or '').strip()
    target = None
    if resolved_path:
        target = next(
            (m for m in models if isinstance(m, dict) and str(m.get('path') or '') == resolved_path),
            None,
        )
    if target is None and resolved_path and Path(resolved_path).is_file():
        # A file that exists but is missing from a stale or still-warming scan: rescan once.
        from core.local_models import invalidate_model_catalog_cache

        invalidate_model_catalog_cache()
        models = list_local_models(cfg=config).get('models') or []
        target = next(
            (m for m in models if isinstance(m, dict) and str(m.get('path') or '') == resolved_path),
            None,
        )
    if target is None and model_id:
        mid = str(model_id).strip().lower()
        target = next(
            (
                m for m in models
                if isinstance(m, dict) and (
                    str(m.get('server_id') or '').lower() == mid
                    or str(m.get('catalog_id') or '').lower() == mid
                    or str(m.get('model_id') or '').lower() == mid
                    or str(m.get('api_model_id') or '').lower() == mid
                    or str(m.get('ollama_model') or '').lower() == mid
                    or str(m.get('id') or '').lower() == mid
                    or str(m.get('label') or '').lower() == mid
                )
            ),
            None,
        )
    if target is None:
        raise HTTPException(
            status_code=404,
            detail='model not found in the local catalog (use path or model_id from GET /api/models)',
        )

    catalog_server_id = str(server_id or target.get('server_id') or '').strip()
    if catalog_server_id:
        note_engine_on(catalog_server_id)

    modality = str(target.get('modality') or 'llm')
    runtime_id = str(target.get('runtime_id') or 'llama-server')
    resolved_path = str(target.get('path') or resolved_path)
    requested_runtime = str(requested_runtime_id or '').strip()
    if not requested_runtime:
        requested_runtime = str((load_settings or {}).get('runtime_id') or '').strip()
    if not requested_runtime and str(server_id or '') in {'vllm', 'transformers', 'freetoken'}:
        requested_runtime = str(server_id)
    from core.model_runtime_policy import requires_freetoken, runtime_load_block

    if not requested_runtime and requires_freetoken(target):
        requested_runtime = 'freetoken'
    warning = runtime_load_block(target, requested_runtime)
    if warning:
        raise HTTPException(status_code=400, detail=warning)
    if requested_runtime in {'vllm', 'transformers', 'freetoken'}:
        runtime_id = requested_runtime

    from core.ocr_setup import resolve_glmocr_load

    glmocr = resolve_glmocr_load(resolved_path, target, cfg=config)
    if isinstance(glmocr, dict) and glmocr.get('success'):
        resolved_path = str(glmocr.get('path') or resolved_path)
        runtime_id = str(glmocr.get('runtime_id') or runtime_id)
        modality = str(glmocr.get('modality') or modality)
    elif isinstance(glmocr, dict) and glmocr.get('error'):
        raise HTTPException(status_code=400, detail=str(glmocr.get('error')))

    if runtime_id in {'stt', 'faster-whisper', 'piper', 'vibevoice', 'transformers', 'vllm', 'freetoken'}:
        profile_gpu = next(
            (
                str(row.get('gpu_device') or '')
                for row in (config.get('runtimes') or [])
                if isinstance(row, dict) and str(row.get('runtime_id') or row.get('id') or '') == runtime_id
            ),
            '',
        )
        try:
            requested_gpu = runtime_gpu_choice(
                config, requested=requested_gpu, configured=profile_gpu, model_path=resolved_path,
            )
        except GpuPlacementRefused as exc:
            raise HTTPException(status_code=409, detail=exc.detail) from exc

    from core.runtimes import get_runtime_adapter

    from core.load_activity import track_model_load

    def _tracked_adapter_load(runtime_key: str, payload: dict[str, Any]) -> dict[str, Any]:
        adapter = get_runtime_adapter(runtime_key)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f'runtime adapter not found: {runtime_key}')
        label = Path(resolved_path).name or str(target.get('label') or runtime_key)
        with track_model_load(
            runtime_key,
            label=label,
            model_id=str(target.get('model_id') or target.get('id') or ''),
            model_path=resolved_path,
            runtime_id=runtime_key,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        ):
            return adapter.load(payload)

    if runtime_id == 'stt':
        result = _tracked_adapter_load('stt', {'path': resolved_path, 'gpu_device': requested_gpu})
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error') or 'STT load failed')
        return {
            'success': True,
            'modality': modality,
            'runtime_id': 'stt',
            'loaded': True,
            'path': resolved_path,
            'how_to_use': 'POST /api/runtimes/stt/v1/audio/transcriptions (multipart: file=<audio>)',
            **result,
        }
    if runtime_id == 'faster-whisper':
        model_payload: dict[str, Any] = {'path': resolved_path}
        if requested_gpu is not None:
            model_payload['gpu_device'] = requested_gpu
        if load_settings:
            model_payload['load_settings'] = dict(load_settings)
        result = _tracked_adapter_load('faster-whisper', model_payload)
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error') or 'faster-whisper load failed')
        return {
            'success': True,
            'modality': modality,
            'runtime_id': 'faster-whisper',
            'loaded': True,
            'path': resolved_path,
            'how_to_use': 'POST /api/runtimes/faster-whisper/v1/audio/transcriptions (multipart: file=<audio>)',
            **result,
        }
    if runtime_id == 'piper':
        result = _tracked_adapter_load('piper', {'path': resolved_path, 'gpu_device': requested_gpu})
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error') or 'TTS load failed')
        return {
            'success': True,
            'modality': modality,
            'runtime_id': 'piper',
            'loaded': True,
            'path': resolved_path,
            'how_to_use': 'POST /api/runtimes/piper/v1/audio/speech {"input": "...", "voice": "en_US-lessac-medium"}',
            **result,
        }
    if runtime_id == 'vibevoice':
        model_payload = {'path': resolved_path}
        if requested_gpu is not None:
            model_payload['gpu_device'] = requested_gpu
        if load_settings:
            model_payload['load_settings'] = dict(load_settings)
        result = _tracked_adapter_load('vibevoice', model_payload)
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error') or 'VibeVoice load failed')
        return {
            'success': True,
            'modality': modality,
            'runtime_id': 'vibevoice',
            'loaded': True,
            'path': resolved_path,
            'how_to_use': 'POST /api/runtimes/vibevoice/v1/audio/speech {"input": "...", "voice": "en-Carter_man"}',
            **result,
        }
    if runtime_id in {'transformers', 'vllm', 'freetoken'}:
        from core.gpu_ownership import GpuOwnershipConflict, enforce_gpu_ownership

        runtime_cfg = next(
            (
                normalize_server(dict(row))
                for row in (config.get('runtimes') or [])
                if isinstance(row, dict) and str(row.get('id') or row.get('runtime_id') or '') == runtime_id
            ),
            {},
        )
        try:
            enforce_gpu_ownership(
                {
                    **runtime_cfg,
                    'runtime_id': runtime_id,
                    'gpu_device': requested_gpu or runtime_cfg.get('gpu_device') or 'auto',
                    'model_id': str(target.get('model_id') or target.get('id') or resolved_path),
                    'adhoc_model_path': resolved_path,
                },
                cfg=config,
                target_server_id=runtime_id,
                model_id=str(target.get('model_id') or target.get('id') or resolved_path),
                unload_console_engine=lambda other_id: _unload_console_engine_for_ownership(
                    other_id,
                    cfg=config,
                ),
            )
        except GpuOwnershipConflict as exc:
            raise HTTPException(status_code=409, detail=exc.detail) from exc
        _release_peer_llm_engines(runtime_id)
        adapter = get_runtime_adapter(runtime_id)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f'runtime adapter not found: {runtime_id}')
        model_payload = {'path': resolved_path}
        if requested_gpu is not None:
            model_payload['gpu_device'] = requested_gpu
        if load_settings:
            model_payload['load_settings'] = dict(load_settings)
            if load_settings.get('preset'):
                model_payload['preset'] = load_settings.get('preset')
        result = _tracked_adapter_load(runtime_id, model_payload)
        if not result.get('success'):
            from core.model_runtime_policy import explain_freetoken_load_error

            error = explain_freetoken_load_error(result) if runtime_id == 'freetoken' else None
            raise HTTPException(
                status_code=400,
                detail=error or result.get('error') or f'{runtime_id} load failed',
            )
        loaded = bool(result.get('loaded'))
        warming = bool(result.get('warming'))
        return {
            'success': True,
            'modality': modality,
            'runtime_id': runtime_id,
            'loaded': loaded,
            'warming': warming,
            'load_progress': result.get('load_progress') or {},
            'path': resolved_path,
            'how_to_use': f'POST /api/servers/{runtime_id}/v1/chat/completions',
            **result,
        }

    server = None
    if server_id:
        server = get_server(config, server_id)
        if server is None:
            raise HTTPException(status_code=404, detail=f'unknown server_id: {server_id}')
    else:
        catalog_server_id = str(target.get('server_id') or '').strip()
        if catalog_server_id:
            server = get_server(config, catalog_server_id)
        if server is None:
            candidates = [s for s in list_servers(config) if s.get('enabled', True)]
            if modality == 'embedding':
                server = next((s for s in candidates if is_embedding_server(s)), None)
            else:
                server = next((s for s in candidates if not is_embedding_server(s)), None)
    if server is None:
        raise HTTPException(status_code=409, detail=f'no enabled server can run a {modality} model — pass server_id')

    server = normalize_server(dict(server))
    refusal = lock_refusal(server, requested_gpu) or reserved_refusal(
        config.get('hardware_settings'),
        requested_gpu,
        path_size_gb(resolved_path),
        server,
        model_path=resolved_path,
    )
    if refusal:
        raise HTTPException(status_code=409, detail=refusal)
    if requested_gpu is not None:
        server['gpu_device'] = requested_gpu
    note_engine_on(str(server.get('id') or ''))
    candidate = {**server, 'adhoc_model_path': resolved_path}
    if context_size is not None:
        candidate['context_size'] = int(context_size)
    if load_settings:
        candidate['load_settings'] = normalize_load_settings(load_settings)
    else:
        # Per-model default saved from the Model library "Slots" picker. Only
        # overrides when this load is an ad-hoc model on another engine; a
        # profile's own load_settings are already kept in sync by the API.
        mapped_slots = get_model_parallel_slots(config, resolved_path)
        profile_target = model_slots_key(str(server.get('target_path') or ''))
        if mapped_slots and profile_target != model_slots_key(resolved_path):
            candidate['load_settings'] = {
                **normalize_load_settings(candidate.get('load_settings')),
                'parallel_slots': int(mapped_slots),
            }
    if inference_settings:
        candidate['inference_settings'] = normalize_inference_settings(inference_settings)

    from core.gpu_ownership import GpuOwnershipConflict, enforce_gpu_ownership

    try:
        ownership = enforce_gpu_ownership(
            candidate,
            cfg=config,
            target_server_id=str(server.get('id') or ''),
            model_id=str(model_id or resolved_path or target.get('model_id') or ''),
            unload_console_engine=lambda other_id: _unload_console_engine_for_ownership(
                other_id,
                cfg=config,
            ),
        )
    except GpuOwnershipConflict as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc

    server_id_text = str(server.get('id') or '')
    already = checkpoint_already_loaded(
        candidate,
        cfg=config,
        model_path=resolved_path,
        model_id=model_id,
    )
    if already:
        note_engine_loaded(
            server_id_text,
            loaded_by=loaded_by,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        )
        model_name = str(already.get('model') or target.get('label') or 'Model')
        return {
            'success': True,
            'modality': modality,
            'runtime_id': 'llama-server',
            'server_id': server_id_text,
            'loaded': True,
            'already_loaded': True,
            'path': resolved_path,
            'message': f'{model_name} is already loaded on this engine.',
            'how_to_use': f'POST /api/servers/{server_id_text}/v1/chat/completions',
            **already,
        }
    elsewhere = find_target_loaded_elsewhere(
        candidate,
        cfg=config,
        model_path=resolved_path,
        exclude_server_id=server_id_text,
    )
    if elsewhere:
        use_id = str(elsewhere.get('server_id') or '')
        label = str(elsewhere.get('label') or use_id or 'another engine')
        return {
            'success': True,
            'modality': modality,
            'runtime_id': 'llama-server',
            'server_id': use_id or server_id_text,
            'loaded': True,
            'already_loaded': True,
            'already_loaded_elsewhere': True,
            'path': resolved_path,
            'message': f'This model is already loaded on {label}.',
            'how_to_use': (
                f'POST /api/servers/{use_id}/v1/chat/completions'
                if use_id
                else f'POST /api/servers/{server_id_text}/v1/chat/completions'
            ),
            **elsewhere,
        }

    check = assess_load(candidate, cfg=config)
    if check.get('level') == 'block':
        from core.load_audit import record as _audit_record
        from core.load_refusal import build_refusal

        refusal = check.get('refusal') or build_refusal(
            'insufficient_vram', str(check.get('message') or 'insufficient VRAM'), card=None,
        )
        _audit_record('load', str(candidate.get('id') or ''), loaded_by or 'unknown',
                      outcome='refused', detail=str(refusal.get('message') or ''))
        raise HTTPException(status_code=409, detail={**refusal, 'error': 'insufficient_vram'})
    result = load_server_checkpoint(candidate, cfg=config, model_path=resolved_path, model_id=model_id)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'load failed')
    note_engine_loaded(
        str(server.get('id') or ''),
        loaded_by=loaded_by,
        component_key=component_key,
        component_label=component_label,
        component_role=component_role,
    )
    if modality == 'embedding':
        how_to_use = f'POST /api/servers/{server["id"]}/v1/embeddings {{"input": ["text", ...]}}'
    else:
        how_to_use = f'POST /api/servers/{server["id"]}/v1/chat/completions'
    return {
        'success': True,
        'modality': modality,
        'runtime_id': 'llama-server',
        'server_id': str(server.get('id') or ''),
        'loaded': True,
        'path': resolved_path,
        'how_to_use': how_to_use,
        'gpu_ownership': ownership,
        **result,
    }
