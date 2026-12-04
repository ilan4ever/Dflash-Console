"""Console OpenAI gateway — one friendly OpenAI-compatible port.

Listens on ``gateway_port`` (default **8001**) and proxies to the Console's own
proxies on the UI port (default 8900). This gives any OpenAI-compatible app a
single stable base URL regardless of which engine is currently loaded::

    base_url = http://127.0.0.1:8001/v1

Routes:
    GET  /v1/models               aggregated model list
    POST /v1/chat/completions     chat on the default engine (streaming)
    POST /v1/embeddings           embeddings on the default embedding engine
    POST /v1/audio/speech         Piper TTS (WAV)
    POST /v1/audio/transcriptions Whisper STT (multipart)
    GET  /health                  gateway + console health
    GET  /                        info

Concurrent OpenAI clients on the same loaded engine (for example DeepSeek Harness
main turn + session title) are accepted: the Console queues the ready/start
section per ``server_id``, then llama-server multiplexes within ``parallel_slots``.
Steady-state overlaps must not return HTTP 409. Intentional 409s remain for
``X-DFlash-Strict-Model`` mismatches, duplicate checkpoint on another engine,
DFlash stack / vision repair, and load/unload conflicts.

The default chat engine is ``config.json -> gateway_server_id`` (falls back to
the first enabled non-embedding engine); embeddings route to the first enabled
embedding engine. The gateway is started on the UI process lifespan, so it is
stopped and started together with the console.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from core.access_control import AccessControlMiddleware, AccessPolicy, gateway_route_table
from core.chat_proxy import wants_stream
from core.config import is_embedding_server, list_runtimes, list_servers, load_config, normalize_inference_settings
from core.gateway_routing import (
    CURSOR_COMPAT_MODEL_IDS,
    catalog_model_id,
    default_gateway_chat_server,
    enabled_chat_servers,
    gateway_model_aliases,
    gateway_public_model_ids,
    is_cursor_compat_model_id,
    resolve_chat_server,
    _advertised_engine_server,
)
from core.local_models import model_has_reasoning
from core.model_presets import server_target_path_on_disk

logger = logging.getLogger(__name__)

gateway_app = FastAPI(title='DFlash Console OpenAI Gateway', version='0.1.0')

# Same rules as the Console (core/access_control.py): requests made on this PC
# pass unchanged; another computer needs ``Authorization: Bearer <machine key>``
# (like OpenAI) or the owner's browser session. Errors stay OpenAI-shaped.
gateway_app.add_middleware(
    AccessControlMiddleware,
    policy=AccessPolicy(name='gateway', routes=gateway_route_table(), error_style='openai'),
    routes=gateway_app.router.routes,
)


def _gateway_error(error: Any, status_code: int) -> dict[str, Any]:
    if isinstance(error, dict) and isinstance(error.get('error'), dict):
        payload = dict(error['error'])
    elif isinstance(error, dict):
        payload = dict(error)
    else:
        payload = {'message': str(error or f'gateway HTTP {status_code}')}
    payload.setdefault('message', f'gateway HTTP {status_code}')
    payload.setdefault('type', 'invalid_request_error' if status_code < 500 else 'gateway_error')
    payload.setdefault('code', status_code)
    payload.setdefault('retryable', status_code in {408, 409, 425, 429, 500, 502, 503, 504})
    return {'error': payload}


@gateway_app.exception_handler(HTTPException)
async def gateway_http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Keep gateway failures OpenAI-shaped, including local routing errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content=_gateway_error(exc.detail, exc.status_code),
    )


@gateway_app.exception_handler(RequestValidationError)
async def gateway_validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            'error': {
                'message': 'Request validation failed',
                'type': 'invalid_request_error',
                'code': 422,
                'param': 'request',
                'details': exc.errors(),
                'retryable': False,
            },
        },
    )


def gateway_cloud_chat_enabled(cfg: dict[str, Any]) -> bool:
    """Allow active Settings cloud models unless explicitly disabled."""
    return cfg.get('gateway_cloud_chat_enabled') is not False

_FORWARD_HEADERS = {
    'content-type',
    'accept',
    'authorization',
    'x-disable-reasoning',
    'x-dflash-client',
    'x-dflash-component',
    'x-dflash-role',
    'x-dflash-load-context',
    'user-agent',
    'referer',
}
_STREAM_HEADERS = {
    'Cache-Control': 'no-cache',
    'X-Accel-Buffering': 'no',
    'Connection': 'keep-alive',
}


def _upstream_error_payload(raw: bytes, status_code: int) -> dict[str, Any]:
    """Normalize Console/FastAPI error bodies for gateway clients (Harness, OpenAI SDK)."""
    def normalized(error: dict[str, Any]) -> dict[str, Any]:
        payload = dict(error)
        payload.setdefault('code', status_code)
        payload.setdefault('retryable', status_code in {408, 409, 425, 429, 500, 502, 503, 504})
        return {'error': payload}

    text = raw.decode('utf-8', errors='replace').strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return normalized({
            'message': text or f'upstream HTTP {status_code}',
            'type': 'upstream_error',
        })
    if not isinstance(parsed, dict):
        return normalized({'message': text, 'type': 'upstream_error'})
    detail = parsed.get('detail')
    if isinstance(detail, dict):
        nested = detail.get('error')
        if isinstance(nested, dict):
            return normalized(nested)
        if isinstance(nested, str):
            return normalized({
                'message': str(detail.get('message') or nested),
                'type': 'invalid_request_error',
                'reason': nested,
                **{k: v for k, v in detail.items() if k not in {'error', 'message'}},
            })
        return normalized(detail)
    if isinstance(parsed.get('error'), dict):
        return normalized(parsed['error'])
    return normalized({'message': text, 'type': 'upstream_error'})


def _console_base(cfg: dict[str, Any]) -> str:
    return f"http://127.0.0.1:{int(cfg.get('ui_port') or 8900)}"


def _enabled_chat_servers(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return enabled_chat_servers(cfg)


def _chat_server(cfg: dict[str, Any]) -> dict[str, Any]:
    servers = _enabled_chat_servers(cfg)
    if not servers:
        raise HTTPException(status_code=503, detail='no enabled chat engine available')
    wanted = str(cfg.get('gateway_server_id') or '')
    if wanted:
        for server in servers:
            if str(server.get('id') or '') == wanted:
                return server
    return servers[0]


def _embed_server(cfg: dict[str, Any]) -> dict[str, Any]:
    servers = [s for s in list_servers(cfg) if s.get('enabled', True) and is_embedding_server(s)]
    if not servers:
        raise HTTPException(status_code=503, detail='no enabled embedding engine available')
    return servers[0]


def _pick_headers(request: Request) -> dict[str, str]:
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() in _FORWARD_HEADERS
    }
    # Starlette preserves the incoming header spelling.  ``dict.setdefault``
    # is case-sensitive, so an incoming lower-case ``x-dflash-client`` used to
    # be silently shadowed by the default ``X-DFlash-Client`` value.  External
    # clients rely on this identity for attribution in the Engines panel.
    lower = {key.lower() for key in headers}
    if 'x-dflash-client' not in lower:
        headers['X-DFlash-Client'] = 'OpenAI Gateway'
    if 'x-dflash-component' not in lower:
        headers['X-DFlash-Component'] = 'external.openai_gateway'
    return headers


@gateway_app.get('/')
async def index() -> dict[str, Any]:
    cfg = load_config()
    port = int(cfg.get('gateway_port') or 8001)
    return {
        'app': 'DFlash Console OpenAI Gateway',
        'v1': f'http://127.0.0.1:{port}/v1',
        'note': 'Point any OpenAI-compatible client at /v1 (chat, embeddings, audio).',
        'models': f'http://127.0.0.1:{port}/v1/models',
        'health': f'http://127.0.0.1:{port}/health',
    }


@gateway_app.get('/health')
async def health() -> dict[str, Any]:
    cfg = load_config()
    console_ok = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{_console_base(cfg)}/api/health")
            console_ok = resp.status_code == 200
    except Exception:
        console_ok = False
    return {
        'ok': console_ok,
        'gateway_port': int(cfg.get('gateway_port') or 8001),
        'console': _console_base(cfg),
        'stream_reasoning_filter': 'opt_in',
    }


async def _console_servers(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Fresh server list from the console (includes active/loaded model ids)."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{_console_base(cfg)}/api/servers")
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return data.get('servers') or []
                if isinstance(data, list):
                    return data
    except Exception:
        pass
    return []


def _gateway_lists_server(server: dict[str, Any], *, cfg: dict[str, Any]) -> bool:
    """Advertise engine profiles whose target checkpoint exists on disk."""
    return _advertised_engine_server(server, cfg=cfg)


async def _resolve_chat_target(cfg: dict[str, Any], model: str) -> tuple[dict[str, Any], str]:
    """Pick the chat engine for an arbitrary client ``model`` name."""
    target = resolve_chat_server(cfg, model)
    live: dict[str, Any] = {}
    sid = str(target.get('id') or '')
    for entry in await _console_servers(cfg):
        if str(entry.get('id') or '') == sid:
            live = entry
            break
    loaded = live.get('loaded_models') or []
    upstream = (
        str(live.get('active_model_id') or '')
        or (str(loaded[0]) if loaded else '')
        or str(target.get('model_id') or '')
    )
    return target, upstream


def _runtime_for_model_name(model: str) -> str:
    """Return vllm/transformers/freetoken when the client asked for its loaded model."""
    requested = str(model or '').strip().lower().replace('\\', '/').rstrip('/')
    if not requested:
        return ''
    from core.runtimes import get_runtime_adapter

    for runtime_id in ('vllm', 'transformers', 'freetoken'):
        adapter = get_runtime_adapter(runtime_id)
        if adapter is None or not callable(getattr(adapter, 'health', None)):
            continue
        health = adapter.health() or {}
        if health.get('running') is not True:
            continue
        active = str(health.get('active_model') or '').replace('\\', '/').rstrip('/')
        folder = active.rsplit('/', 1)[-1].lower()
        names = {runtime_id, folder, active.lower()}
        if requested in names:
            return runtime_id
    return ''


def _require_pipeline_active() -> None:
    cfg = load_config()
    from core.engine_state import console_pipeline_active, engine_standby_http_error

    if not console_pipeline_active(cfg):
        raise HTTPException(status_code=503, detail=engine_standby_http_error())


# Clients with a plain model dropdown (Cline, Continue, ...) cannot tell that
# ``*-dflash``, dotted or Cursor-compat ids all route to the same engine.  They
# can opt into a duplicate-free list with this request header.
COMPACT_MODELS_HEADER = 'x-dflash-compact-models'


def _compact_models_requested(request: Request) -> bool:
    raw = str(request.headers.get(COMPACT_MODELS_HEADER) or '').strip().lower()
    return raw in {'1', 'true', 'yes', 'on'}


def _drop_alias_model_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one public id per engine: drop ids that merely alias another row."""
    kept: list[dict[str, Any]] = []
    for row in rows:
        meta = row.get('meta') if isinstance(row.get('meta'), dict) else {}
        if meta.get('alias_of'):
            continue
        kept.append(row)
    return kept


def _model_list_payload(request: Request, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if _compact_models_requested(request):
        rows = _drop_alias_model_rows(rows)
    return {'object': 'list', 'data': rows}


_USAGE_LOOPBACK = {'127.0.0.1', '::1', 'localhost', '::ffff:127.0.0.1'}


def _require_local_caller(request: Request) -> None:
    host = str(getattr(request.client, 'host', '') or '')
    if host not in _USAGE_LOOPBACK:
        raise HTTPException(status_code=403, detail='Token usage is only available to programs on this PC.')


@gateway_app.get('/v1/usage/apps')
async def usage_apps(request: Request, days: float = 7) -> dict[str, Any]:
    """Token report per app on this PC (same data as the Console's Token usage page).

    ``days`` limits the window; 0 means everything kept.  Loopback callers only.
    """
    _require_local_caller(request)
    from core.app_usage import build_all

    return await asyncio.to_thread(build_all, days)


@gateway_app.get('/v1/usage')
async def usage_summary(request: Request, by: str = 'app', days: float = 0) -> dict[str, Any]:
    """Gateway chats summed by ``app``, ``model``, ``route``, ``day`` or ``target``."""
    _require_local_caller(request)
    import time as _time

    from core.usage_log import GROUP_KEYS, iter_usage_rows, summarize_usage

    keys = [part.strip() for part in str(by or '').split(',') if part.strip() in GROUP_KEYS]
    since = _time.time() - float(days) * 86400.0 if days and days > 0 else None
    result = summarize_usage(iter_usage_rows(since=since), by=keys or ['app'])
    result['days'] = days
    return result


@gateway_app.get('/v1/models')
async def list_models(request: Request) -> dict[str, Any]:
    cfg = load_config()
    from core.display_names import build_engine_client_metadata, disambiguate_engine_display_names
    from core.model_stack import resolve_model_stack
    from core.vision_setup import resolve_mmproj_path, server_supports_vision_chat

    pending: list[dict[str, Any]] = []
    seen_model_ids: set[str] = set()
    for server in list_servers(cfg):
        if not _gateway_lists_server(server, cfg=cfg):
            continue
        client_id = catalog_model_id(server)
        if client_id in seen_model_ids:
            continue
        seen_model_ids.add(client_id)
        infer = normalize_inference_settings(server.get('inference_settings'))
        try:
            stack = resolve_model_stack(server, cfg=cfg)
        except ValueError:
            stack = []
        client_meta = build_engine_client_metadata(server, stack)
        pending.append({
            **client_meta,
            'id': str(server.get('id') or ''),
            'model_id': str(server.get('model_id') or ''),
            'load_settings': server.get('load_settings'),
            '_server': server,
            '_infer': infer,
            '_client_id': client_id,
            '_stack': stack,
        })
    disambiguate_engine_display_names(pending)

    data: list[dict[str, Any]] = []
    for item in pending:
        server = item['_server']
        infer = item['_infer']
        client_id = item['_client_id']
        display_name = str(
            item.get('display_name_full')
            or item.get('display_name')
            or server.get('label')
            or server.get('id')
            or '',
        ).strip()
        api_model_id = str(server.get('model_id') or '')
        mmproj_path = str(resolve_mmproj_path(server, cfg=cfg) or '').strip()
        supports_vision = server_supports_vision_chat(server, cfg=cfg)
        context_size = max(2048, int(server.get('context_size') or 8192))
        catalog = item.get('model_catalog') if isinstance(item.get('model_catalog'), dict) else {}
        from core.model_presets import (
            effective_server_profile,
            profile_requires_draft,
            server_dflash_stack_ready,
        )

        configured_profile = str(server.get('profile') or '').strip()
        draft_ready = server_dflash_stack_ready(server, cfg=cfg)
        effective = effective_server_profile(server, cfg=cfg)
        requires_draft_for_load = profile_requires_draft(effective)
        base_meta = {
            'engine': display_name,
            'display_name': display_name,
            'server_id': str(server.get('id') or ''),
            'api_model_id': api_model_id,
            'aliases': sorted(gateway_model_aliases(server, cfg=cfg)),
            'embedding': is_embedding_server(server),
            'model_id': api_model_id,
            'engine_mode': catalog.get('engine_mode') or '',
            'api_url': str(server.get('api_url') or ''),
            'reasoning': model_has_reasoning(server),
            'reasoning_effort': str(infer.get('reasoning_effort') or 'auto'),
            'supports_vision': supports_vision,
            'imageInput': supports_vision,
            'mmproj_path': mmproj_path if supports_vision else '',
            'context_size': context_size,
            'configured_profile': configured_profile,
            'draft_required': profile_requires_draft(configured_profile),
            'dflash_ready': draft_ready,
            'loadable': bool(server_target_path_on_disk(server, cfg=cfg))
            and (not requires_draft_for_load or draft_ready),
            'enabled': server.get('enabled', True) is not False,
            'canonical_id': client_id,
        }
        for public_id in gateway_public_model_ids(server, cfg=cfg):
            row_meta = dict(base_meta)
            if public_id != client_id:
                row_meta['alias_of'] = client_id
            data.append({
                'id': public_id,
                'object': 'model',
                'created': 0,
                'owned_by': 'dflash-console',
                'name': display_name,
                'context_size': context_size,
                'meta': row_meta,
            })
    from core.runtimes import get_runtime_adapter

    for runtime in list_runtimes(cfg):
        runtime_id = str(runtime.get('runtime_id') or '').strip()
        if runtime.get('enabled', True) is False or runtime_id not in {'vllm', 'transformers', 'freetoken'}:
            continue
        adapter = get_runtime_adapter(runtime_id)
        health = adapter.health() if adapter is not None else {}
        active = str(health.get('active_model') or runtime.get('default_model') or '').strip()
        if not active:
            continue
        folder_name = active.rsplit('/', 1)[-1].rsplit('\\', 1)[-1]
        served = str(health.get('served_model_id') or active)
        public_ids = [runtime_id]
        for alias in (folder_name, folder_name.lower()):
            if alias and alias not in public_ids:
                public_ids.append(alias)
        for public_id in public_ids:
            data.append({
                'id': public_id,
                'object': 'model',
                'created': 0,
                'owned_by': 'dflash-console',
                'name': folder_name or runtime_id,
                'meta': {
                    'engine': str(runtime.get('label') or runtime_id),
                    'display_name': folder_name or str(runtime.get('label') or runtime_id),
                    'api_model_id': served,
                    'runtime_id': runtime_id,
                    'api_url': str(health.get('api_url') or ''),
                    'running': health.get('running') is True,
                    'alias_of': runtime_id if public_id != runtime_id else '',
                },
            })
    listed_ids = {str(row.get('id') or '').lower() for row in data}
    # Models another app runs (Strata and apps like it) are advertised too, so a
    # client can pick one from the list instead of guessing its name.
    from core.external_models import external_model_entries

    for entry in external_model_entries():
        public_id = str(entry.get('id') or '').strip()
        if not public_id or public_id.lower() in listed_ids:
            continue
        label = str(entry.get('label') or public_id).strip() or public_id
        data.append({
            'id': public_id,
            'object': 'model',
            'created': 0,
            'owned_by': 'dflash-console',
            'name': label,
            'context_size': max(2048, int(entry.get('context_size') or 8192)),
            'meta': {
                'engine': label,
                'display_name': label,
                'external': not bool(entry.get('launcher_id')),
                'launcher_id': str(entry.get('launcher_id') or ''),
                'app_source': str(entry.get('app_source') or ''),
                'api_url': str(entry.get('api_url') or ''),
                'api_model_id': str(entry.get('api_model_id') or ''),
                'canonical_id': public_id,
                'running': bool(entry.get('loaded', True)),
                'note': (
                    'Starts through the Console launcher on the first request.'
                    if entry.get('launcher_id')
                    else 'Runs in another app; the Console forwards requests to it.'
                ),
            },
        })
        listed_ids.add(public_id.lower())
    try:
        default_server = default_gateway_chat_server(cfg)
        # Cursor compatibility aliases are useful only when the default local
        # engine has a real target.  Advertising them for an incomplete test or
        # repair profile makes the public model list look like it has working
        # models that cannot actually serve requests.
        if not server_target_path_on_disk(default_server, cfg=cfg):
            return _model_list_payload(request, data)
        canonical = catalog_model_id(default_server)
        # Same public name as the model list (repo + D1/D2 bracket), not the raw profile label.
        default_label = str(
            catalog_model_id(default_server, cfg=cfg)
            or default_server.get('label')
            or default_server.get('id')
            or canonical
        )
        for alias in sorted(CURSOR_COMPAT_MODEL_IDS):
            if alias in listed_ids:
                continue
            data.append({
                'id': alias,
                'object': 'model',
                'created': 0,
                'owned_by': 'dflash-console',
                'name': default_label,
                'context_size': max(2048, int(default_server.get('context_size') or 8192)),
                'meta': {
                    'engine': default_label,
                    'display_name': default_label,
                    'server_id': str(default_server.get('id') or ''),
                    'canonical_id': canonical,
                    'alias_of': canonical,
                    'cursor_compat': True,
                    'note': 'Cursor IDE accepts this id; routes to the default gateway chat engine.',
                },
            })
            listed_ids.add(alias)
    except HTTPException:
        pass
    from core.api_providers import cloud_model_entries, with_api_label

    if not gateway_cloud_chat_enabled(cfg):
        return _model_list_payload(request, data)

    for entry in cloud_model_entries(cfg):
        mid = str(entry.get('id') or '').strip()
        if not mid or mid.lower() in listed_ids:
            continue
        provider_label = str(entry.get('provider_label') or entry.get('provider_id') or 'cloud')
        model_label = str(entry.get('label') or mid).strip() or mid
        public_name = with_api_label(model_label)
        owned_by = with_api_label(provider_label)
        data.append({
            'id': mid,
            'object': 'model',
            'created': 0,
            'owned_by': owned_by,
            'name': public_name,
            'meta': {
                'engine': owned_by,
                'display_name': public_name,
                'provider_id': str(entry.get('provider_id') or ''),
                'provider_label': provider_label,
                'cloud': True,
                'source': 'api',
                'api': True,
                'canonical_id': mid,
                'model_label': model_label,
            },
        })
        listed_ids.add(mid.lower())
    return _model_list_payload(request, data)


def _record_gateway_usage(
    usage_meta: dict[str, Any] | None,
    raw: bytes,
    *,
    stream: bool,
    status: int,
    started: float,
) -> None:
    """Append one finished gateway chat request to ``logs/usage.jsonl``."""
    if not usage_meta:
        return
    import time as _time

    from core.usage_log import record_usage, usage_from_response_bytes

    usage = usage_from_response_bytes(raw, stream=stream) if status < 400 else None
    if stream and usage is None and b'"error"' in raw[-4096:]:
        status = status if status >= 400 else 502
    record_usage(
        app=str(usage_meta.get('app') or ''),
        model=str(usage_meta.get('model') or ''),
        route=str(usage_meta.get('route') or 'local'),
        target=str(usage_meta.get('target') or ''),
        source=str(usage_meta.get('source') or ''),
        process=str(usage_meta.get('process') or ''),
        usage=usage,
        status=status,
        duration_ms=(_time.monotonic() - started) * 1000.0,
        stream=stream,
    )


def _metered_stream(
    source: AsyncIterator[bytes],
    usage_meta: dict[str, Any] | None,
    started: float,
    *,
    hide_usage_chunk: bool = False,
) -> AsyncIterator[bytes]:
    """Pass a chat stream through and log its usage when it ends.

    With *hide_usage_chunk* (the gateway, not the client, asked for usage) the
    extra usage-only chunk is counted but not sent on, so clients see the same
    stream as before usage logging.
    """
    if not usage_meta:
        return source

    from core.usage_log import STREAM_TAIL_BYTES, UsageChunkFilter

    async def wrapped() -> AsyncIterator[bytes]:
        tail = bytearray()
        chunk_filter = UsageChunkFilter() if hide_usage_chunk else None
        try:
            async for chunk in source:
                tail.extend(chunk)
                if len(tail) > 2 * STREAM_TAIL_BYTES:
                    del tail[:-STREAM_TAIL_BYTES]
                if chunk_filter is None:
                    yield chunk
                    continue
                passed = chunk_filter.feed(chunk)
                if passed:
                    yield passed
            if chunk_filter is not None:
                rest = chunk_filter.flush()
                if rest:
                    yield rest
        finally:
            _record_gateway_usage(usage_meta, bytes(tail), stream=True, status=200, started=started)

    return wrapped()


def _note_caller(request: Request, usage_meta: dict[str, Any] | None) -> None:
    """Add the calling program (project folder, exe) to a usage record."""
    if not usage_meta or 'source' in usage_meta:
        return
    from core.caller_process import caller_identity

    who = caller_identity(request)
    usage_meta['source'] = who.get('project', '')
    usage_meta['process'] = who.get('process', '')


async def _forward_chat(
    request: Request,
    url: str,
    body: bytes | None = None,
    *,
    filter_reasoning: bool = False,
    usage_meta: dict[str, Any] | None = None,
) -> Response:
    import time as _time

    started = _time.monotonic()
    body = body if body is not None else await request.body()
    _note_caller(request, usage_meta)
    usage_added = False
    if usage_meta:
        from core.usage_log import request_usage_body

        requested = body
        body = request_usage_body(body)
        usage_added = body is not requested
    headers = _pick_headers(request)
    if usage_meta:
        from core.usage_log import LOGGED_HEADER

        headers[LOGGED_HEADER] = '1'
    if filter_reasoning:
        headers['x-disable-reasoning'] = '1'
    # The request body may already have been consumed by the route handler.
    # Always derive stream intent from the forwarded bytes, not request.json().
    stream_requested = wants_stream(body)

    async def stream() -> AsyncIterator[bytes]:
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream('POST', url, content=body, headers=headers) as upstream:
                    status_code = int(getattr(upstream, 'status_code', 200) or 200)
                    if status_code >= 400:
                        raw_err = await upstream.aread()
                        # Re-raise as HTTPStatusError with body already buffered.
                        response = httpx.Response(
                            status_code,
                            content=raw_err,
                            request=upstream.request,
                            headers=upstream.headers,
                        )
                        raise httpx.HTTPStatusError(
                            f'Client error {status_code}',
                            request=upstream.request,
                            response=response,
                        )
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
        except httpx.HTTPStatusError as exc:
            status = int(exc.response.status_code or 500)
            logger.warning('gateway chat upstream HTTP %s for %s', status, url)
            try:
                raw = exc.response.content or b''
                if not raw:
                    raw = await exc.response.aread()
            except Exception:
                raw = b''
            try:  # DFLASH_LOG_400_BODIES (stream path)
                from pathlib import Path as _P
                _log = _P(__file__).resolve().parents[1] / 'logs' / 'gateway-400-bodies.log'
                _log.parent.mkdir(parents=True, exist_ok=True)
                with _log.open('a', encoding='utf-8') as _fh:
                    _fh.write(
                        f"stream status={status} url={url} "
                        f"req={body[:2000]!r} resp={raw[:4000]!r}\n"
                    )
            except Exception:
                pass
            error_payload = _upstream_error_payload(raw, status)
            encoded = json.dumps(error_payload).encode('utf-8')
            if stream_requested:
                yield f'data: {encoded.decode("utf-8")}\n\n'.encode('utf-8')
                yield b'data: [DONE]\n\n'
            else:
                yield encoded
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, httpx.WriteError) as exc:
            logger.warning('gateway chat stream drop for %s: %s', url, exc)
            if stream_requested:
                payload = json.dumps({'error': {'message': str(exc), 'type': 'stream_error'}})
                yield f'data: {payload}\n\n'.encode('utf-8')
                yield b'data: [DONE]\n\n'
            else:
                yield json.dumps({'error': {'message': str(exc), 'type': 'stream_error'}}).encode('utf-8')

    if stream_requested:
        return StreamingResponse(
            _metered_stream(stream(), usage_meta, started, hide_usage_chunk=usage_added),
            media_type='text/event-stream',
            headers=_STREAM_HEADERS,
        )
    async with httpx.AsyncClient(timeout=None) as client:
        upstream = await client.post(url, content=body, headers=headers)
        content = upstream.content
        media_type = upstream.headers.get('content-type', 'application/json')
        status = upstream.status_code
    _record_gateway_usage(usage_meta, content, stream=False, status=status, started=started)
    if status >= 400:
        try:  # DFLASH_LOG_400_BODIES
            from pathlib import Path as _P
            _log = _P(__file__).resolve().parents[1] / 'logs' / 'gateway-400-bodies.log'
            _log.parent.mkdir(parents=True, exist_ok=True)
            with _log.open('a', encoding='utf-8') as _fh:
                _fh.write(f"status={status} url={url} body={content[:4000]!r}\n")
        except Exception:
            pass
        return Response(content=content, status_code=status, media_type=media_type)
    return Response(content=content, status_code=status, media_type=media_type)


async def _forward_cloud_chat(
    request: Request,
    *,
    provider: dict[str, Any],
    body: bytes,
    usage_meta: dict[str, Any] | None = None,
) -> Response:
    """Proxy chat completions to an external OpenAI-compatible provider."""
    import time as _time

    started = _time.monotonic()
    _note_caller(request, usage_meta)
    usage_added = False
    if usage_meta:
        from core.usage_log import request_usage_body

        requested = body
        body = request_usage_body(body)
        usage_added = body is not requested
    from core.api_providers import chat_completions_url, resolve_provider_api_key

    api_key = resolve_provider_api_key(provider)
    if not api_key:
        raise HTTPException(status_code=401, detail='cloud provider API key is not configured')
    url = chat_completions_url(provider)
    provider_id = str(provider.get('id') or 'cloud')
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}',
        'Accept': request.headers.get('accept') or 'application/json',
    }
    stream_requested = wants_stream(body)
    # Never log api_key or Authorization.
    logger.info('gateway cloud chat -> provider=%s stream=%s', provider_id, stream_requested)

    async def stream() -> AsyncIterator[bytes]:
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream('POST', url, content=body, headers=headers) as upstream:
                    if upstream.status_code >= 400:
                        raw = await upstream.aread()
                        error_payload = _upstream_error_payload(raw, int(upstream.status_code))
                        encoded = json.dumps(error_payload).encode('utf-8')
                        if stream_requested:
                            yield f'data: {encoded.decode("utf-8")}\n\n'.encode('utf-8')
                            yield b'data: [DONE]\n\n'
                        else:
                            yield encoded
                        return
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, httpx.WriteError) as exc:
            logger.warning('gateway cloud stream drop provider=%s: %s', provider_id, exc)
            if stream_requested:
                payload = json.dumps({'error': {'message': str(exc), 'type': 'stream_error'}})
                yield f'data: {payload}\n\n'.encode('utf-8')
                yield b'data: [DONE]\n\n'
            else:
                yield json.dumps({'error': {'message': str(exc), 'type': 'stream_error'}}).encode('utf-8')

    if stream_requested:
        response = StreamingResponse(
            _metered_stream(stream(), usage_meta, started, hide_usage_chunk=usage_added),
            media_type='text/event-stream',
            headers=_STREAM_HEADERS,
        )
        response.headers['X-DFlash-Provider-Id'] = provider_id
        return response
    async with httpx.AsyncClient(timeout=None) as client:
        upstream = await client.post(url, content=body, headers=headers)
        content = upstream.content
        media_type = upstream.headers.get('content-type', 'application/json')
        status = upstream.status_code
    _record_gateway_usage(usage_meta, content, stream=False, status=status, started=started)
    if status >= 400:
        error_payload = _upstream_error_payload(content, status)
        content = json.dumps(error_payload).encode('utf-8')
        media_type = 'application/json'
    response = Response(content=content, status_code=status, media_type=media_type)
    response.headers['X-DFlash-Provider-Id'] = provider_id
    return response


@gateway_app.post('/v1/chat/completions')
async def chat_completions(request: Request) -> Response:
    cfg = load_config()
    model = ''
    payload: Any = None
    try:
        payload = await request.json()
    except Exception:
        pass
    if isinstance(payload, dict):
        model = payload.get('model')
        if not isinstance(model, str):
            model = ''
    from core.api_providers import resolve_cloud_provider_for_model
    from core.client_identity import resolve_client_label
    from core.gateway_access_log import record_gateway_route

    # A cloud model selected as the gateway default must also handle clients
    # that omit ``model`` or send a Cursor-compatible placeholder.
    configured_model = str(cfg.get('gateway_server_id') or '').strip()
    if (
        gateway_cloud_chat_enabled(cfg)
        and configured_model
        and (not model or is_cursor_compat_model_id(model))
        and resolve_cloud_provider_for_model(cfg, configured_model) is not None
    ):
        model = configured_model

    client_label = resolve_client_label(request)
    cloud_provider = (
        resolve_cloud_provider_for_model(cfg, model)
        if gateway_cloud_chat_enabled(cfg)
        else None
    )
    if cloud_provider is not None:
        provider_id = str(cloud_provider.get('id') or 'cloud')
        record_gateway_route(
            model=model,
            route='cloud',
            target=provider_id,
            client=client_label,
            note=str(cloud_provider.get('base_url') or ''),
        )
        body: bytes | None = None
        if isinstance(payload, dict):
            payload['model'] = model
            try:
                body = json.dumps(payload).encode('utf-8')
            except Exception:
                body = None
        if body is None:
            body = await request.body()
        response = await _forward_cloud_chat(
            request,
            provider=cloud_provider,
            body=body,
            usage_meta={'app': client_label, 'model': model, 'route': 'cloud', 'target': provider_id},
        )
        if isinstance(response, Response):
            response.headers['X-DFlash-Route'] = 'cloud'
            response.headers['X-DFlash-Provider-Id'] = provider_id
        return response
    runtime_match = _runtime_for_model_name(model)
    if runtime_match:
        sid = runtime_match
        record_gateway_route(
            model=model,
            route='local',
            target=sid,
            client=client_label,
            note='runtime',
        )
        body = await request.body() if not isinstance(payload, dict) else json.dumps(payload).encode('utf-8')
        url = f"{_console_base(cfg)}/api/servers/{sid}/v1/chat/completions"
        response = await _forward_chat(
            request,
            url,
            body,
            usage_meta={'app': client_label, 'model': model, 'route': 'local', 'target': sid},
        )
        if isinstance(response, Response):
            response.headers['X-DFlash-Route'] = 'local'
            response.headers['X-DFlash-Server-Id'] = sid
        return response
    from core.external_models import resolve_external_model_entry

    external = resolve_external_model_entry(model)
    if external is not None:
        external_id = str(external.get('id') or '')
        launcher_id = str(external.get('launcher_id') or '').strip()
        if launcher_id and not external.get('loaded'):
            # A registered launcher (Strata) is a Console-managed engine.  An
            # external app asking for its model starts it here, just like a
            # normal JIT load, instead of getting an empty model list.  Run the
            # blocking launcher wait off the gateway event loop.
            import asyncio
            from core.external_launchers import start as start_launcher

            started = await asyncio.to_thread(
                start_launcher,
                launcher_id,
                wait=True,
                client_label=client_label,
            )
            if not started.get('success'):
                raise HTTPException(
                    status_code=503,
                    detail={
                        'error': 'launcher_start_failed',
                        'message': str(
                            started.get('error')
                            or f'{launcher_id} did not start'
                        ),
                        'launcher_id': launcher_id,
                    },
                )
            from core.external_models import forget_external_models

            forget_external_models()
            external = resolve_external_model_entry(model) or external
            external_id = str(external.get('id') or external_id)
        record_gateway_route(
            model=model,
            route='local',
            target=external_id,
            client=client_label,
            note=str(external.get('api_url') or ''),
        )
        body: bytes | None = None
        if isinstance(payload, dict):
            payload['model'] = str(external.get('api_model_id') or model)
            try:
                body = json.dumps(payload).encode('utf-8')
            except Exception:
                body = None
        if body is None:
            body = await request.body()
        url = f"{str(external.get('api_url') or '').rstrip('/')}/chat/completions"
        response = await _forward_chat(
            request,
            url,
            body,
            usage_meta={'app': client_label, 'model': model, 'route': 'external', 'target': external_id},
        )
        if isinstance(response, Response):
            response.headers['X-DFlash-Route'] = 'external'
            response.headers['X-DFlash-External'] = external_id
        return response
    server, upstream = await _resolve_chat_target(cfg, model)
    sid = str(server.get('id') or '')
    record_gateway_route(
        model=model,
        route='local',
        target=sid or str(server.get('label') or ''),
        client=client_label,
        note=str(upstream or ''),
    )
    if sid:
        from core.engine_state import note_engine_on

        note_engine_on(sid)
    body: bytes | None = None
    if isinstance(payload, dict):
        try:
            if upstream:
                payload['model'] = upstream
            body = json.dumps(payload).encode('utf-8')
        except Exception:
            body = None
    disable_reasoning = request.headers.get('X-Disable-Reasoning') == '1'
    if body is not None:
        from core.chat_proxy import apply_reasoning_policy, resolve_disable_reasoning_for_chat
        from core.client_identity import resolve_client_label, LABEL_UNKNOWN_API

        reasoning_model = model_has_reasoning(server)
        client_label = resolve_client_label(request)
        attributed = bool(client_label) and client_label != LABEL_UNKNOWN_API
        # External OpenAI clients (Cursor, SDKs) use the gateway without X-DFlash-Client.
        # Treat them like attributed clients so low max_tokens disables reasoning instead of 400.
        if not attributed:
            attributed = True
        disable_reasoning, reasoning_error = resolve_disable_reasoning_for_chat(
            body,
            reasoning=reasoning_model,
            disable_header=disable_reasoning,
            attributed_client=attributed,
        )
        if reasoning_error:
            try:  # DFLASH_LOG_400_BODIES (gateway reject)
                from pathlib import Path as _P
                _log = _P(__file__).resolve().parents[1] / 'logs' / 'gateway-400-bodies.log'
                _log.parent.mkdir(parents=True, exist_ok=True)
                with _log.open('a', encoding='utf-8') as _fh:
                    _fh.write(
                        f"gateway_reject reason=reasoning_budget_too_low "
                        f"client={client_label!r} body={body[:2000]!r}\n"
                    )
            except Exception:
                pass
            raise HTTPException(
                status_code=400,
                detail={
                    'error': {
                        'message': reasoning_error,
                        'type': 'invalid_request_error',
                        'code': 400,
                        'reason': 'reasoning_budget_too_low',
                    }
                },
            )
        body = apply_reasoning_policy(
            body,
            reasoning=reasoning_model,
            disable_reasoning=disable_reasoning,
        )
    url = f"{_console_base(cfg)}/api/servers/{sid}/v1/chat/completions"
    filter_reasoning = disable_reasoning
    response = await _forward_chat(
        request,
        url,
        body,
        filter_reasoning=filter_reasoning,
        usage_meta={
            'app': client_label,
            'model': model,
            'route': 'local',
            'target': sid or str(server.get('label') or ''),
        },
    )
    if isinstance(response, Response):
        response.headers['X-DFlash-Route'] = 'local'
        response.headers['X-DFlash-Server-Id'] = sid
    return response


@gateway_app.post('/v1/embeddings')
async def embeddings(request: Request) -> Response:
    _require_pipeline_active()
    cfg = load_config()
    server = _embed_server(cfg)
    sid = str(server.get('id') or '')
    url = f"{_console_base(cfg)}/api/servers/{sid}/v1/embeddings"
    return await _forward_chat(request, url)


@gateway_app.post('/v1/audio/speech')
async def audio_speech(request: Request) -> Response:
    _require_pipeline_active()
    cfg = load_config()
    url = f"{_console_base(cfg)}/api/runtimes/piper/v1/audio/speech"
    return await _forward_chat(request, url)


@gateway_app.post('/v1/audio/transcriptions')
async def audio_transcriptions(request: Request) -> Response:
    _require_pipeline_active()
    cfg = load_config()
    url = f"{_console_base(cfg)}/api/runtimes/stt/v1/audio/transcriptions"
    return await _forward_chat(request, url)
