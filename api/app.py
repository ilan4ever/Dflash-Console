"""DFlash Console — FastAPI backend."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.access_control import (
    CONSOLE_MOUNTS,
    LOCAL_ONLY_CONFIG_FIELDS,
    LOCAL_ONLY_NODE_FIELDS,
    AccessControlMiddleware,
    AccessPolicy,
    auth_context,
    console_route_table,
    redact_config_for_remote,
    require_local_for_fields,
)
from core.config import PACKAGE_ROOT, ROOT, get_dflash_root, get_server, is_embedding_server, list_runtimes, list_servers, load_config, normalize_download_settings, normalize_hardware_settings, normalize_inference_settings, normalize_load_settings, normalize_model_libraries, normalize_remote_nodes, normalize_runtime, normalize_server, normalize_ui_layout, save_config, suggest_server_port, update_server_runtime
from core.version import APP_VERSION
from core.model_paths import allowed_model_roots, disk_scan_roots, get_models_root, validate_model_path
from core.gpu_devices import get_gpu_devices_payload, validate_gpu_device
from core.local_models import (
    friendly_model_dir_label,
    invalidate_model_catalog_cache,
    list_local_models,
    resolve_model_delete_dir,
    warm_model_catalog,
)
from core.runtime import get_status_payload, stop_server, tcp_port_open, unload_model
from core.server_boot import load_server_checkpoint, note_boot_cycle_end, reload_server, start_router_listener, start_server

STATIC_DIR = PACKAGE_ROOT / 'static' if (PACKAGE_ROOT / 'static').is_dir() else ROOT / 'static'
ASSETS_DIR = PACKAGE_ROOT / 'assets' if (PACKAGE_ROOT / 'assets').is_dir() else ROOT / 'assets'

_BOOT_ID = uuid.uuid4().hex[:12]
_BOOT_AT = time.time()


def _load_dflash_env_admin() -> None:
    """Load DFLASH_* secrets from gitignored .env.admin for local dev."""
    path = ROOT / '.env.admin'
    if not path.is_file():
        return
    try:
        for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
            text = line.strip()
            if not text or text.startswith('#') or '=' not in text:
                continue
            key, value = text.split('=', 1)
            key = key.strip()
            if not key.startswith('DFLASH_') or key in os.environ:
                continue
            os.environ[key] = value.strip().strip('"').strip("'")
    except OSError:
        return


_load_dflash_env_admin()
_SERVERS_STATUS_LOCK = asyncio.Lock()
_status_build_task: asyncio.Task | None = None
_status_build_wants_external = False
_ADAPTER_ENGINE_ROWS_CACHE: tuple[float, list[dict[str, Any]]] = (0.0, [])
# [polling-fix 2026-11-04] status checks are cached 20 s (was 2 s). After a user action on an
# engine (load/unload/start/stop/...) the old 2 s freshness applies for 30 s.
_ADAPTER_ENGINE_ROWS_CACHE_TTL = 20.0
_STATUS_CACHE_TTL = 20.0
_STATUS_FAST_TTL = 2.0
_STATUS_FAST_WINDOW = 30.0
_LAST_ENGINE_MUTATION_AT = 0.0


def _status_ttl() -> float:
    if time.time() - _LAST_ENGINE_MUTATION_AT < _STATUS_FAST_WINDOW:
        return _STATUS_FAST_TTL
    return _STATUS_CACHE_TTL
_SYSTEM_STATS_LOCK = asyncio.Lock()
_SYSTEM_STATS_CACHE: dict[str, Any] | None = None
_SYSTEM_STATS_CACHE_AT = 0.0
# [polling-fix 2026-11-04] the sysbar GPU widget polls every 1 s; GPU (NVML) and CPU/RAM are now
# in-process and cheap, so this cache only coalesces concurrent callers.
_SYSTEM_STATS_CACHE_TTL = 0.5

# OpenAI gateway server (thread inside this process; see api/gateway.py).
_GATEWAY_SERVER: Any = None
_GATEWAY_THREAD: threading.Thread | None = None
_GATEWAY_ERROR = ''


def _parent_process_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    if os.name == 'nt':
        # os.kill(pid, 0) is not signal-free on every Windows Python build (it
        # can deliver a deferred CTRL_C_EVENT to this console), so probe the
        # process handle directly instead.
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _start_parent_watchdog() -> None:
    """Stop this API when the owning shell process dies (orphan guard).

    The Electron shell passes DFLASH_CONSOLE_PARENT_PID when it spawns the
    server. If the shell is force-killed (update helper, taskkill, crash), the
    graceful quit path never runs — without this guard the old server keeps
    listening and the next app start would reuse a stale backend.
    """
    try:
        parent_pid = int(str(os.environ.get('DFLASH_CONSOLE_PARENT_PID') or '0').strip())
    except (TypeError, ValueError):
        parent_pid = 0
    if parent_pid <= 0:
        return

    def watch() -> None:
        import logging

        logger = logging.getLogger('uvicorn.error')
        time.sleep(10.0)  # grace period while the shell finishes starting
        while True:
            time.sleep(2.0)
            if _parent_process_alive(parent_pid):
                continue
            logger.warning(
                'Console API parent process %s is gone — shutting down orphaned server',
                parent_pid,
            )
            try:
                # The API can outlive the Electron shell after a forced quit.
                # Stop adapter-owned workers before exiting so WSL/FreeToken
                # cannot retain model RAM after the Console is gone.
                _stop_hf_engine_workers()
                _stop_gateway_server()
                _release_gpu_on_shutdown()
            except Exception:
                pass
            os._exit(0)

    threading.Thread(target=watch, daemon=True, name='console-parent-watchdog').start()

def _api_listen_port() -> int:
    raw = str(os.environ.get('DFLASH_CONSOLE_PORT') or '').strip()
    if raw.isdigit():
        return int(raw)
    import sys

    argv = sys.argv
    for i, a in enumerate(argv):
        if a == '--port' and i + 1 < len(argv) and argv[i + 1].isdigit():
            return int(argv[i + 1])
        if a.startswith('--port=') and a[7:].isdigit():
            return int(a[7:])
    return 0


def _start_listener_watchdog() -> None:
    """Exit if our own HTTP listener dies (Windows Proactor accept failure, WinError 64).

    Otherwise the process lingers as a zombie (gateway still up, :8900 dead) and the UI only
    shows "Failed to fetch". Engines are separate processes and are preserved.
    """
    if os.environ.get('DFLASH_LISTENER_WATCHDOG', '0').strip().lower() not in ('1', 'true', 'yes'):
        return
    port = _api_listen_port()
    if port <= 0:
        return

    def watch() -> None:
        failures = 0
        time.sleep(45)
        while True:
            time.sleep(10)
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=3):
                    failures = 0
                    continue
            except OSError:
                failures += 1
            if failures >= 3:
                try:
                    from core.support_journal import journal_event

                    journal_event('error', 'Console API listener unreachable (warning only; process kept alive)', port=port)
                except Exception:
                    pass
                failures = 0

    threading.Thread(target=watch, daemon=True, name='console-listener-watchdog').start()


@asynccontextmanager
async def app_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        from core.support_journal import ensure_support_meta, journal_event

        shell_version = str(os.environ.get('DFLASH_CONSOLE_SHELL_VERSION') or '').strip()
        ensure_support_meta(shell_version=shell_version)
        journal_event(
            'boot',
            'Console API started',
            boot_id=_BOOT_ID,
            version=APP_VERSION,
            shell_version=shell_version or 'browser/cli',
        )
    except Exception:
        pass

    def write_manifests() -> None:
        try:
            _write_runtime_process_manifest()
        except Exception:
            pass

    threading.Thread(
        target=write_manifests,
        daemon=True,
        name='runtime-manifest',
    ).start()
    # Optional catalog, update, repair, and runtime initialization must never
    # hold the primary Console API in "Waiting for application startup".
    # Some of these helpers inspect installed runtimes or external resources;
    # keep them off the lifespan thread so /api/health becomes available even
    # when one optional initializer is slow or stuck.
    threading.Thread(
        target=_start_background_tasks,
        daemon=True,
        name='console-background-init',
    ).start()
    threading.Thread(
        target=_start_gateway_server,
        daemon=True,
        name='console-gateway-init',
    ).start()
    _start_parent_watchdog()
    _start_listener_watchdog()
    try:
        from core.node_borrow import start_poller

        start_poller()
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            from core.huggingface import save_pending_downloads

            save_pending_downloads()
        except Exception:
            pass
        _stop_hf_engine_workers()
        _stop_gateway_server()
        _release_gpu_on_shutdown()


def _stop_hf_engine_workers() -> None:
    """Stop HF engine workers spawned by this API process (e.g. transformers)."""
    try:
        from core.runtimes import get_runtime_adapter

        for runtime_id in ('transformers', 'vllm', 'freetoken'):
            adapter = get_runtime_adapter(runtime_id)
            stop_fn = getattr(adapter, 'stop', None) if adapter is not None else None
            if callable(stop_fn):
                stop_fn()
    except Exception:
        pass


def _start_gateway_server() -> None:
    """Spawn the OpenAI gateway on gateway_port (default 8001) in a daemon thread."""
    global _GATEWAY_SERVER, _GATEWAY_THREAD, _GATEWAY_ERROR
    _GATEWAY_ERROR = ''
    try:
        import uvicorn

        from api.gateway import gateway_app

        cfg = load_config()
        port = int(cfg.get('gateway_port') or 8001)
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(('127.0.0.1', port))
        except OSError as exc:
            _GATEWAY_ERROR = f'gateway port {port} is unavailable: {exc}'
            _GATEWAY_SERVER = None
            _GATEWAY_THREAD = None
            return
        finally:
            probe.close()
        server = uvicorn.Server(uvicorn.Config(gateway_app, host='127.0.0.1', port=port, log_level='warning'))
        _GATEWAY_SERVER = server
        def run_gateway() -> None:
            global _GATEWAY_ERROR
            try:
                server.run()
                if not getattr(server, 'started', False) and not server.should_exit:
                    _GATEWAY_ERROR = f'gateway stopped before becoming ready on port {port}'
            except Exception as exc:
                _GATEWAY_ERROR = str(exc)

        thread = threading.Thread(target=run_gateway, name='console-gateway', daemon=True)
        thread.start()
        _GATEWAY_THREAD = thread
    except Exception as exc:
        _GATEWAY_ERROR = str(exc)
        # The gateway is a convenience; never block console boot on it.
        _GATEWAY_SERVER = None
        _GATEWAY_THREAD = None


def _stop_gateway_server() -> None:
    server = _GATEWAY_SERVER
    if server is not None:
        try:
            server.should_exit = True
        except Exception:
            pass


def _write_runtime_process_manifest() -> None:
    """Write process-identity + per-runtime bundle manifests at boot."""
    try:
        from core.config import ensure_runtime_entry, load_config
        from core.runtimes import write_bundle_manifests, write_process_tokens_manifest

        # Fresh installs / first run need a persistent runtime entry for the
        # faster-whisper and vibevoice adapters so the Speech & runtimes panel
        # lists them and their settings survive restarts. Idempotent.
        ensure_runtime_entry(
            'faster-whisper',
            label='Faster-Whisper STT',
            cfg=load_config(),
        )
        ensure_runtime_entry(
            'vibevoice',
            label='VibeVoice TTS',
            cfg=load_config(),
        )
        ensure_runtime_entry(
            'transformers',
            label='Transformers (PyTorch)',
            cfg=load_config(),
        )
        ensure_runtime_entry(
            'vllm',
            label='vLLM',
            cfg=load_config(),
        )
        write_process_tokens_manifest()
        write_bundle_manifests()
    except Exception:
        # Manifests are an optimisation for cleanup/diagnostics; never block boot.
        pass


app = FastAPI(title='DFlash Console', version=APP_VERSION, lifespan=app_lifespan)

from api.auth_routes import register_auth_routes, sign_in_page_html  # noqa: E402

# Sign-in page, sign-in API, and Settings -> Security (api/auth_routes.py).
register_auth_routes(app)


def _request_client_label(request: Request | None) -> str:
    from core.client_identity import resolve_client_label

    return resolve_client_label(request)


def _request_gpu_device(raw: str | None) -> str | None:
    """Validate an optional per-load GPU override."""
    raw = getattr(raw, 'default', raw)
    if raw is None:
        return None
    try:
        return validate_gpu_device(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _raise_if_pipeline_standby(cfg: dict[str, Any]) -> None:
    from core.engine_state import console_pipeline_active, engine_standby_http_error

    if not console_pipeline_active(cfg):
        raise HTTPException(status_code=503, detail=engine_standby_http_error())


def _arm_server_engine_for_api(server_id: str, cfg: dict[str, Any]) -> None:
    """Persist engine on when an API client loads or chats — no manual toggle."""
    from core.engine_state import note_engine_on

    sid = str(server_id or '').strip()
    if sid:
        note_engine_on(sid)


def _ensure_api_pipeline_armed(cfg: dict[str, Any], *, server_id: str | None = None) -> None:
    """Arm at least one engine for catalog/runtime API calls (replaces global standby gate)."""
    from core.engine_state import console_pipeline_active, engine_standby_http_error, note_engine_on
    from core.gateway_routing import enabled_chat_servers

    sid = str(server_id or '').strip()
    if sid:
        note_engine_on(sid)
        return
    if console_pipeline_active(cfg):
        return
    servers = enabled_chat_servers(cfg)
    if servers:
        note_engine_on(str(servers[0].get('id') or ''))
        return
    raise HTTPException(status_code=503, detail=engine_standby_http_error())


@app.middleware('http')
async def no_cache_static_assets(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.startswith('/static/') and path.rsplit('.', 1)[-1] in ('js', 'css'):
        response.headers['Cache-Control'] = 'no-store, must-revalidate'
    return response


# Sign-in and machine keys for requests from other computers. Requests made on
# this PC pass unchanged. Added between the two HTTP middlewares so the access
# log (outermost) still records 401/403 answers. See core/access_control.py.
app.add_middleware(
    AccessControlMiddleware,
    policy=AccessPolicy(
        name='console',
        routes=console_route_table(),
        mounts=CONSOLE_MOUNTS,
        error_style='console',
        sign_in_page=sign_in_page_html,
    ),
    routes=app.router.routes,
)


@app.middleware('http')
async def remember_load_requester(request: Request, call_next):
    """So logs/load-audit.log can say which program asked for a load or unload."""
    from core import load_audit

    if request.method != 'POST':
        return await call_next(request)
    client = request.client
    token = load_audit.set_requester(
        client.host if client else '', client.port if client else 0,
        request.headers.get('user-agent', ''),
    )
    try:
        return await call_next(request)
    finally:
        load_audit.reset_requester(token)


@app.middleware('http')
async def log_console_api_requests(request: Request, call_next):
    from core.api_access_log import record_api_call
    from core.client_identity import resolve_client_label

    path = request.url.path
    if not path.startswith('/api/'):
        return await call_next(request)

    if request.method != 'GET' and (path.startswith('/api/servers/') or path.startswith('/api/runtimes/')) \
            and '/v1/' not in path and not path.endswith(('/embed/batch', '/cancel-inference')):
        global _LAST_ENGINE_MUTATION_AT
        _LAST_ENGINE_MUTATION_AT = time.time()
    start = time.perf_counter()
    remote = request.client.host if request.client else ''
    client_label = resolve_client_label(request)
    query = request.url.query
    error = ''
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        record_api_call(
            method=request.method,
            path=path,
            query=query,
            status=status,
            duration_ms=(time.perf_counter() - start) * 1000,
            client=client_label,
            remote=remote,
            error=error,
        )
        if status >= 500 or error:
            try:
                from core.support_journal import journal_error

                journal_error(
                    f'{request.method} {path} -> {status}',
                    client=client_label,
                    error=error or '',
                )
            except Exception:
                pass


def _start_background_tasks() -> None:
    import logging
    import threading

    logger = logging.getLogger('uvicorn.error')
    # Set when the orphan sweep + engine restore below is done; the keep-loaded
    # speech model waits for it (loading during the restore got its worker
    # killed mid-load on OMAN, 10 Dec 2026).
    engine_restore_done = threading.Event()

    def run() -> None:
        time.sleep(1.0)
        try:
            from core.config import load_config, save_config
            from core.server_boot import repair_dflash_servers, sweep_orphan_managed_listeners

            cfg = load_config()
            orphans = sweep_orphan_managed_listeners(cfg=cfg)
            for row in orphans:
                logger.info('orphan listener cleanup %s', row)
            repair = repair_dflash_servers(cfg)
            if repair.get('changed'):
                save_config(cfg)
                logger.info(
                    'repaired DFlash engines: repaired=%s disabled=%s duplicates=%s',
                    repair.get('repaired'),
                    repair.get('disabled'),
                    repair.get('duplicates'),
                )
        except Exception as exc:
            logger.exception('DFlash engine repair failed: %s', exc)
        try:
            from core.engine_state import restore_engines

            results = restore_engines(cfg=load_config())
            for row in results:
                if row.get('action') not in ('skipped_engine_off',):
                    logger.info('engine restore %s', row)
        except Exception as exc:
            logger.exception('engine restore failed: %s', exc)
        finally:
            engine_restore_done.set()

    threading.Thread(target=run, daemon=True, name='engine-restore').start()

    def load_keep_loaded_stt() -> None:
        """Load faster-whisper's default model at start when it is set to stay loaded."""
        try:
            from core.runtimes.faster_whisper import faster_whisper_adapter, keep_loaded_enabled

            if not keep_loaded_enabled() or not faster_whisper_adapter.is_installed():
                return
            engine_restore_done.wait(timeout=180.0)
            for attempt in range(1, 4):
                result = faster_whisper_adapter.ensure_default_loaded(f'keep_loaded: Console start, try {attempt}')
                logger.info('faster-whisper keep-loaded start: %s', {k: result.get(k) for k in ('success', 'model', 'error')})
                if result.get('success'):
                    break
                time.sleep(5.0)
        except Exception as exc:
            logger.exception('faster-whisper keep-loaded start failed: %s', exc)

    threading.Thread(target=load_keep_loaded_stt, daemon=True, name='stt-keep-loaded').start()

    def autostart_hf_engines() -> None:
        """Bring up installed HF engine workers that have an idle server mode.

        After a fresh install the Engines tab must show Transformers on and
        ready — models still load into GPU memory only on explicit demand.
        """
        time.sleep(3.0)  # let restore_engines adopt/stop ports first
        try:
            from core.runtimes import get_runtime_adapter

            cfg = load_config()
            profiles = {str(r.get('runtime_id') or ''): r for r in list_runtimes(cfg)}
            for runtime_id in ('transformers',):
                profile = profiles.get(runtime_id) or {}
                if profile and profile.get('enabled', True) is False:
                    continue
                adapter = get_runtime_adapter(runtime_id)
                if adapter is None:
                    continue
                is_installed = getattr(adapter, 'is_installed', None)
                if not callable(is_installed) or not is_installed():
                    continue
                health = adapter.health() if callable(getattr(adapter, 'health', None)) else {}
                if isinstance(health, dict) and health.get('running') is True:
                    continue
                start_fn = getattr(adapter, 'start', None)
                if not callable(start_fn):
                    continue
                result = start_fn(profile)
                logger.info('hf engine autostart %s: success=%s', runtime_id, result.get('success'))
        except Exception as exc:
            logger.exception('hf engine autostart failed: %s', exc)

    threading.Thread(target=autostart_hf_engines, daemon=True, name='hf-engine-autostart').start()

    def warm_catalog() -> None:
        try:
            from core.local_models import start_model_catalog_refresh_loop

            cfg = load_config()
            start_model_catalog_refresh_loop()
            from core.model_updates import start_model_update_refresh_loop

            start_model_update_refresh_loop()
            warm_model_catalog(cfg=cfg)
        except Exception as exc:
            logger.exception('model catalog warm failed: %s', exc)

    threading.Thread(target=warm_catalog, daemon=True, name='model-catalog-warm').start()

    def auto_register() -> None:
        try:
            from core.auto_register import auto_setup_models

            result = auto_setup_models()
            if result.get('changed'):
                logger.info(
                    'auto-setup models: upgraded=%s registered=%s stacks=%s vision=%s',
                    len(result.get('upgraded') or []),
                    len(result.get('registered') or []),
                    len(result.get('stacks') or []),
                    len(result.get('vision') or []),
                )
                invalidate_model_catalog_cache()
        except Exception as exc:
            logger.exception('auto-setup models failed: %s', exc)

    threading.Thread(target=auto_register, daemon=True, name='auto-setup-models').start()

    def warm_hf_catalog() -> None:
        try:
            from core.hf_catalog_cache import preload_hf_catalog_cache, start_hf_catalog_refresh_loop, warm_hf_catalog_cache

            from core.hf_catalog_index import start_hf_catalog_index_loop

            preload_hf_catalog_cache()
            start_hf_catalog_index_loop()
            start_hf_catalog_refresh_loop()
            warm_hf_catalog_cache()
        except Exception as exc:
            logger.exception('hf catalog warm failed: %s', exc)

    threading.Thread(target=warm_hf_catalog, daemon=True, name='hf-catalog-warm').start()

    def resume_downloads() -> None:
        time.sleep(1.5)
        try:
            from core.huggingface import resume_interrupted_downloads

            result = resume_interrupted_downloads(cfg=load_config())
            if result.get('count'):
                logger.info('resumed %s interrupted download(s): %s', result['count'], result.get('resumed'))
        except Exception as exc:
            logger.exception('download resume failed: %s', exc)

    threading.Thread(target=resume_downloads, daemon=True, name='hf-download-resume').start()

    def gpu_relief_watchdog() -> None:
        try:
            from core.gpu_relief import start_gpu_relief_watchdog

            start_gpu_relief_watchdog()
        except Exception as exc:
            logger.exception('gpu relief watchdog start failed: %s', exc)

    gpu_relief_watchdog()

    from core.shared_card import start_idle_watchdog

    start_idle_watchdog()

    def context_maintenance_loop() -> None:
        """Give KV memory back when a multi-slot engine sits idle."""
        import time as _time

        try:
            from core.config import load_config as _load_config

            if _load_config().get('context_auto_shrink') is False:
                return
        except Exception:
            pass
        while True:
            try:
                from core.context_maintenance import maintenance_pass

                for row in maintenance_pass():
                    logger.info('context maintenance %s', row)
            except Exception as exc:
                logger.exception('context maintenance failed: %s', exc)
            _time.sleep(60.0)

    threading.Thread(target=context_maintenance_loop, daemon=True, name='context-maintenance').start()

    def component_update_loop() -> None:
        try:
            from core.components_hub import start_auto_update_loop

            start_auto_update_loop()
        except Exception as exc:
            logger.exception('component auto-update loop failed: %s', exc)

    component_update_loop()


def _release_gpu_on_shutdown() -> None:
    """Unload managed engines on intentional Console shutdown."""
    import logging
    import os

    from core.config import load_config

    shutdown_logger = logging.getLogger('uvicorn.error')
    cfg = load_config()
    if cfg.get('keep_models_loaded_on_exit') is True:
        shutdown_logger.info(
            'Console API exiting — preserving llama-server engines (keep_models_loaded_on_exit=true)'
        )
        return
    if os.environ.get('DFLASH_CONSOLE_PRESERVE_ENGINES', '').strip().lower() in {'1', 'true', 'yes', 'on'}:
        shutdown_logger.info(
            'Console API exiting — preserving llama-server engines (API restart)'
        )
        return
    if os.environ.get('DFLASH_CONSOLE_RELEASE_ON_SHUTDOWN', '').strip().lower() not in {'1', 'true', 'yes', 'on'}:
        shutdown_logger.info('Console API exiting — stopping managed llama-server engines')

    from core.engine_state import release_and_stop_all_managed_engines

    try:
        release_and_stop_all_managed_engines(cfg=cfg)
    except Exception as exc:
        shutdown_logger.exception('managed engine release on shutdown failed: %s', exc)


def _ui_version() -> str:
    latest = 0.0
    for base in (STATIC_DIR, ASSETS_DIR):
        if not base.is_dir():
            continue
        for path in base.rglob('*'):
            if not path.is_file():
                continue
            try:
                latest = max(latest, path.stat().st_mtime)
            except OSError:
                continue
    return str(int(latest)) if latest else '0'


class ServerPatch(BaseModel):
    label: str | None = None
    profile: str | None = None
    port: int | None = None
    host: str | None = None
    api_url: str | None = None
    model_id: str | None = None
    gpu_device: str | None = None
    gpu_locked: bool | None = None
    context_size: int | None = None
    context_max: int | None = None
    idle_unload_minutes: int | None = None
    enabled: bool | None = None
    parallel_slots: int | None = Field(default=None, ge=1, le=16)
    load_settings: dict[str, Any] | None = None
    inference_settings: dict[str, Any] | None = None
    mmproj_path: str | None = None
    tensor_split: str | None = Field(default=None, max_length=120)


class ConfigPatch(BaseModel):
    ui_port: int | None = None
    gateway_port: int | None = Field(default=None, ge=1, le=65535)
    gateway_server_id: str | None = None
    dflash_root: str | None = None
    servers: list[dict[str, Any]] | None = None
    runtimes: list[dict[str, Any]] | None = None
    runtime_stop_others_on_load: bool | None = None
    keep_models_loaded_on_exit: bool | None = None
    cpu_slow_warn: bool | None = None
    hardware_settings: dict[str, Any] | None = None
    model_libraries: list[dict[str, Any]] | None = None
    ui_layout: dict[str, Any] | None = None
    context_auto_grow: bool | None = None
    context_max: int | None = Field(default=None, ge=2048, le=1048576)
    download_settings: dict[str, Any] | None = None
    model_slots: dict[str, int] | None = None
    remote_nodes: list[dict[str, Any]] | None = None
    api_providers: list[dict[str, Any]] | None = None
    auto_update_components: bool | None = None


class DownloadSettingsPatch(BaseModel):
    parallel_connections: int | None = Field(default=None, ge=1, le=8)


class ModelSlotsPatch(BaseModel):
    path: str = Field(..., min_length=3, max_length=2048)
    slots: int = Field(..., ge=1, le=16)


class ExternalLauncherLoad(BaseModel):
    # Requests the external server answers at the same time (Strata: --parallel).
    parallel: int | None = Field(default=None, ge=1, le=8)
    # Stable card choice from the client. ``auto`` keeps the launcher config.
    gpu_device: str | None = Field(default=None, max_length=16)


class ExternalLauncherPatch(BaseModel):
    parallel: int | None = Field(default=None, ge=1, le=8)
    label: str | None = Field(default=None, max_length=120)


class DownloadBenchmarkRequest(BaseModel):
    connections: list[int] | None = None
    test_mib: int = Field(default=32, ge=8, le=128)


class RemoteNodeCreate(BaseModel):
    label: str = Field(..., min_length=1, max_length=120)
    base_url: str = Field(..., min_length=8, max_length=512)
    api_token: str | None = Field(default=None, max_length=512)
    enabled: bool | None = True
    share_gpu: bool | None = None
    ssh_host: str | None = Field(default=None, max_length=255)
    ssh_local_port: int | None = Field(default=None, ge=0, le=65535)
    ssh_remote_port: int | None = Field(default=None, ge=0, le=65535)


class RemoteNodePatch(BaseModel):
    label: str | None = Field(default=None, min_length=1, max_length=120)
    base_url: str | None = Field(default=None, min_length=8, max_length=512)
    api_token: str | None = Field(default=None, max_length=512)
    enabled: bool | None = None
    share_gpu: bool | None = None
    ssh_host: str | None = Field(default=None, max_length=255)
    ssh_local_port: int | None = Field(default=None, ge=0, le=65535)
    ssh_remote_port: int | None = Field(default=None, ge=0, le=65535)


class ApiProviderModelEntry(BaseModel):
    id: str = Field(..., min_length=1, max_length=256)
    active: bool = False


class ApiProviderPatch(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    enabled: bool | None = None
    api_key: str | None = Field(default=None, max_length=2048)
    base_url: str | None = Field(default=None, max_length=512)
    # Accept legacy string ids or {id, active} objects.
    models: list[Any] | None = None
    available_models: list[str] | None = None
    label: str | None = Field(default=None, max_length=120)


class ApiProvidersPut(BaseModel):
    providers: list[ApiProviderPatch] = Field(default_factory=list)


class ApiProviderFetchModels(BaseModel):
    api_key: str = Field(..., min_length=1, max_length=2048)
    base_url: str = Field(..., min_length=8, max_length=512)
    provider_id: str | None = Field(default=None, max_length=64)


class ApiProviderTestBody(BaseModel):
    api_key: str | None = Field(default=None, max_length=2048)
    base_url: str | None = Field(default=None, max_length=512)


class NodeConnectTest(BaseModel):
    base_url: str = Field(..., min_length=8, max_length=512)
    api_token: str | None = Field(default=None, max_length=512)


class NodeConnectSshCommand(BaseModel):
    scenario: str = Field(..., min_length=4, max_length=32)
    ssh_user: str = Field(default='user', min_length=1, max_length=120)
    ssh_host: str = Field(..., min_length=1, max_length=255)
    local_bind_port: int | None = Field(default=None, ge=1024, le=65535)
    remote_console_port: int | None = Field(default=None, ge=1, le=65535)


class HardwarePatch(BaseModel):
    gpu_strategy: str | None = None
    enabled_gpu_indices: list[int] | None = None
    limit_offload_dedicated_vram: bool | None = None
    offload_kv_cache_to_gpu: bool | None = None
    gpu_performance_mode: str | None = None
    desktop_vram_reserve_gb: float | None = Field(default=None, ge=0.0)
    gpu_ownership_policy: str | None = None
    reserved_gpu_indices: list[int] | None = None
    reserved_gpu_label: str | None = Field(default=None, max_length=40)
    reserved_allow_server_ids: list[str] | None = None
    reserved_allow_models: dict[str, Any] | None = None
    model_priorities: list[dict[str, Any]] | None = None


class GpuOwnershipCheckRequest(BaseModel):
    gpu_device: str | None = None
    model_id: str = ''
    model_path: str = ''
    runtime_id: str = 'external'


class HfResumeDownloadRequest(BaseModel):
    job_id: str = Field(..., min_length=1)


class ModelUpdateRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=4096)
    server_id: str | None = Field(default=None, max_length=120)


class HfDownloadRequest(BaseModel):
    repo_id: str = Field(..., min_length=3)
    filename: str = Field(..., min_length=4)
    library_id: str | None = None
    # Multi-file catalog groups (sharded GGUF) start one job per shard.
    files: list[str] | None = None
    # Diffusers / sharded SafeTensors models need the whole repository.
    whole_repo: bool = False


class HfInstallRequest(BaseModel):
    """Search Hugging Face, download model files, and optionally load into an engine."""
    query: str | None = Field(default=None, max_length=200)
    repo_id: str | None = Field(default=None, max_length=200)
    filename: str | None = Field(default=None, max_length=260)
    category: str = Field(default='supported', max_length=80)
    sort: str = Field(default='downloads', max_length=40)
    search_limit: int = Field(default=25, ge=1, le=50)
    result_index: int = Field(default=0, ge=0, le=49)
    library_id: str | None = None
    download_all_shards: bool = True
    wait: bool = True
    wait_timeout_seconds: int = Field(default=3600, ge=10, le=7200)
    load: bool = True
    server_id: str | None = None
    context_size: int | None = Field(default=None, ge=2048, le=1048576)
    load_settings: dict[str, Any] | None = None
    inference_settings: dict[str, Any] | None = None


class VisionSetupRequest(BaseModel):
    model_path: str = Field(..., min_length=1)
    server_id: str | None = None


class ModelLoadRequest(BaseModel):
    path: str = Field(..., min_length=1)
    server_id: str | None = None
    model_id: str | None = None
    runtime_id: str | None = None
    context_size: int | None = Field(default=None, ge=2048, le=1048576)
    gpu_device: str | None = None
    load_settings: dict[str, Any] | None = None
    inference_settings: dict[str, Any] | None = None


class LibraryImportRequest(BaseModel):
    path: str = Field(..., min_length=1)
    preset: str = Field(default='custom')
    mode: str = Field(default='link', pattern='^(link|copy|move)$')
    overwrite: bool = Field(default=False)


class ModelNoteRequest(BaseModel):
    """Personal note (text/Markdown) for one catalog model."""

    key: str = Field(..., min_length=1, max_length=400)
    text: str = Field(default='')
    label: str = Field(default='', max_length=200)


class UiPinsRequest(BaseModel):
    """Shared pin list for one scope (models library / engines page)."""

    scope: str = Field(..., min_length=1, max_length=20)
    keys: list[str] = Field(default_factory=list)
    client: str = Field(default='', max_length=80)


class UiPinToggleRequest(BaseModel):
    scope: str = Field(..., min_length=1, max_length=20)
    key: str = Field(..., min_length=1, max_length=400)
    client: str = Field(default='', max_length=80)


class UiPrefRequest(BaseModel):
    """One shared setting (JSON value); ``value: null`` removes it."""

    name: str = Field(..., min_length=1, max_length=60)
    value: Any = Field(default=None)
    client: str = Field(default='', max_length=80)


class PresetsImportBody(BaseModel):
    files: dict[str, str] = Field(default_factory=dict)


class SetupCompleteRequest(BaseModel):
    libraries: list[dict[str, Any]] = Field(default_factory=list)


class ServerLoadRequest(BaseModel):
    context_size: int | None = None
    load_settings: dict[str, Any] | None = None
    inference_settings: dict[str, Any] | None = None
    model_path: str | None = None
    model_id: str | None = None
    gpu_device: str | None = None


class GpuProcessUnload(BaseModel):
    api_url: str | None = None
    model_id: str | None = None


class StackReplaceDraftRequest(BaseModel):
    draft_path: str = Field(..., min_length=1)


class ServerCreateRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=120)
    target_path: str = Field(..., min_length=1)
    draft_path: str = Field(..., min_length=1)
    profile: str | None = Field(default=None, max_length=80)
    port: int | None = Field(default=None, ge=1, le=65535)
    model_id: str | None = Field(default=None, max_length=120)
    id: str | None = Field(default=None, max_length=80)
    context_size: int | None = Field(default=None, ge=2048, le=262144)
    copy_to_console: bool = False
    copy_mode: str | None = Field(default=None, pattern='^(copy|move|none)$')
    overwrite: bool = Field(default=False)


class StackEnsureRequest(BaseModel):
    target_path: str = Field(..., min_length=1)
    draft_path: str = Field(..., min_length=1)


class StackDraftSearchRequest(BaseModel):
    target_path: str = Field(..., min_length=1)
    server_id: str | None = Field(default=None, max_length=80)
    current_draft: str | None = None
    dflash_generation: str = Field(default='auto', max_length=20)
    attach: bool = False


class AudioSpeechRequest(BaseModel):
    """OpenAI-shaped POST /v1/audio/speech body (Piper TTS)."""
    model: str = Field(default='tts-1', max_length=120)
    input: str = Field(..., min_length=1)
    voice: str = Field(default='', max_length=120)
    response_format: str = Field(default='wav', pattern='^(wav|mp3)$')
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


class RuntimeLoadRequest(BaseModel):
    voice: str = Field(default='', max_length=120)
    path: str = Field(default='', max_length=1024)
    preset: str = Field(default='', max_length=40)
    gpu_device: str | None = None
    load_settings: dict[str, Any] | None = None


class RuntimeInstallRequest(BaseModel):
    torch_variant: str = Field(default='auto', max_length=20)
    backend: str = Field(default='auto', max_length=20)
    force: bool = False


class RuntimeUnloadRequest(BaseModel):
    model_id: str | None = Field(default=None, max_length=200)
    ollama_model: str | None = Field(default=None, max_length=200)
    # Unload a runtime set to stay loaded (faster-whisper keep_loaded) anyway.
    force: bool = False


class EmbedBatchRequest(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    model: str = Field(default='', max_length=120)
    export_jsonl: bool = Field(default=False)


def _check_engine_gpu_patch(cfg: dict[str, Any], entry: dict[str, Any], patch: dict[str, Any]) -> None:
    from core.gpu_lock import GpuPlacementRefused, check_engine_patch

    try:
        check_engine_patch(entry, patch, cfg=cfg)
    except GpuPlacementRefused as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc


def _persist_server_merge(cfg: dict[str, Any], server_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    servers = cfg.get('servers') or []
    for idx, entry in enumerate(servers):
        if not isinstance(entry, dict) or str(entry.get('id') or '') != server_id:
            continue
        _check_engine_gpu_patch(cfg, entry, patch)
        merged = normalize_server({**entry, **patch, 'id': server_id})
        servers[idx] = merged
        cfg['servers'] = servers
        _save_config_checked(cfg)
        return merged
    raise HTTPException(status_code=404, detail=f'unknown server: {server_id}')

def _require_server(cfg: dict[str, Any], server_id: str) -> dict[str, Any]:
    server = get_server(cfg, server_id)
    if not server:
        raise HTTPException(status_code=404, detail=f'unknown server: {server_id}')
    return normalize_server(server)


def _hf_engine_adapter(server_id: str) -> Any:
    """Runtime adapter behind a synthetic Engines row (vllm / transformers)."""
    sid = str(server_id or '').strip().lower()
    if sid not in ('vllm', 'transformers', 'freetoken'):
        return None
    from core.runtimes import get_runtime_adapter

    return get_runtime_adapter(sid)


def _synthetic_engine_stub(cfg: dict[str, Any], server_id: str) -> dict[str, Any] | None:
    """Row for vllm / transformers / freetoken when no configured server has that id.

    The Engines page lists these runtimes as rows; its status polls must not 404.
    """
    if get_server(cfg, server_id) or _hf_engine_adapter(server_id) is None:
        return None
    sid = str(server_id).strip().lower()
    for row in _adapter_engine_rows_cached():
        if str(row.get('id') or '').lower() == sid:
            return dict(row)
    return {'id': sid, 'status': 'stopped', 'loaded_models': []}


def _hf_engine_profile(cfg: dict[str, Any], runtime_id: str) -> dict[str, Any]:
    for entry in list_runtimes(cfg):
        if str(entry.get('runtime_id') or '') == runtime_id:
            return entry
    return {}


def _invalidate_status_cache() -> None:
    global _ADAPTER_ENGINE_ROWS_CACHE
    from core.runtime import _SERVER_STATUS_CACHE, invalidate_status_payload_cache

    _ADAPTER_ENGINE_ROWS_CACHE = (0.0, [])
    # Per-server entries include loaded_models and are used by the inference
    # stats route to decide whether /slots is safe to query.  Leaving an old
    # loaded snapshot behind after unload can turn the next refresh into a
    # model-load request on router builds with eager slot probing.
    _SERVER_STATUS_CACHE.clear()
    invalidate_status_payload_cache()


def _save_config_checked(cfg: dict[str, Any]) -> None:
    try:
        save_config(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get('/api/health')
async def health() -> dict[str, Any]:
    from core.setup import is_setup_complete

    cfg = load_config()
    console_root = str((ROOT).resolve())
    try:
        configured_root = str(Path(str(cfg.get('dflash_root') or console_root)).resolve())
    except (OSError, RuntimeError, TypeError, ValueError):
        configured_root = console_root
    return {
        'success': True,
        'app': 'DFlash Console',
        'version': APP_VERSION,
        'process_root': console_root,
        'console_root': configured_root,
        'config_path': str((ROOT / 'config.json').resolve()),
        'ui_url': f'http://127.0.0.1:{int(cfg.get("ui_port") or 8900)}/',
        'shell_version': os.environ.get('DFLASH_CONSOLE_SHELL_VERSION', ''),
        # Developer server = served from a git checkout AND started from a
        # terminal (the installed app's Electron shell always sets
        # DFLASH_CONSOLE_SHELL_VERSION, even when it runs the dev checkout root).
        'dev_server': bool(
            (ROOT / '.git').is_dir()
            and not os.environ.get('DFLASH_CONSOLE_SHELL_VERSION', '').strip()
        ),
        'boot_id': _BOOT_ID,
        'boot_at': _BOOT_AT,
        'ui_version': _ui_version(),
        'setup_complete': is_setup_complete(cfg),
    }


@app.get('/api/release-notice')
async def release_notice() -> dict[str, Any]:
    """Tell a cloned or pip-run server when GitHub has a newer release."""
    from core.release_notice import release_notice as build_release_notice
    from core.self_update import can_self_update

    notice = await asyncio.to_thread(build_release_notice)
    notice['can_self_update'] = can_self_update(ROOT)
    if notice['can_self_update'] and notice.get('update_available'):
        notice['message'] = f"DFlash Console {notice.get('latest_version')} is available."
    return notice


@app.get('/api/self-update')
async def self_update_status() -> dict[str, Any]:
    """Progress of "Update now" on a Linux Git checkout."""
    from core.self_update import can_self_update, read_status

    return {'success': True, 'can_self_update': can_self_update(ROOT),
            'current_version': APP_VERSION, **read_status(ROOT)}


@app.post('/api/self-update')
async def self_update_start(request: Request) -> dict[str, Any]:
    """Update a Linux Git checkout to a GitHub release, then restart."""
    from core.self_update import start_self_update

    body = await request.json() if (await request.body()) else {}
    version = str((body or {}).get('version') or '').strip()
    if not version:
        from core.release_notice import release_notice as build_release_notice

        notice = await asyncio.to_thread(build_release_notice, force=True)
        if not notice.get('update_available'):
            raise HTTPException(status_code=409, detail='DFlash Console is already up to date.')
        version = str(notice.get('latest_version') or '')
    try:
        return await asyncio.to_thread(start_self_update, ROOT, version)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post('/api/shutdown')
async def api_shutdown() -> dict[str, Any]:
    """Gracefully stop the Console API (used by the Electron shell on quit).

    Stops the OpenAI gateway, releases managed engines, then exits the process.
    The response is returned first; shutdown runs a moment later in a thread so
    the caller sees success before the port is released.
    """
    def _shutdown_worker() -> None:
        try:
            time.sleep(0.3)  # let the HTTP response flush first
            _stop_gateway_server()
            _release_gpu_on_shutdown()
        finally:
            os._exit(0)

    threading.Thread(target=_shutdown_worker, name='console-shutdown', daemon=True).start()
    return {'success': True, 'app': 'DFlash Console', 'message': 'shutting down'}


@app.get('/api/gpu-devices')
def gpu_devices(request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    from core.remote_gpu import with_shared_gpus

    payload = get_gpu_devices_payload()
    if auth_context(request).kind == 'key':
        # Another Console sees only this PC's own GPUs: no sharing onward,
        # and no SSH tunnels opened on its behalf.
        gpus = list(payload.get('gpus') or [])
    else:
        gpus = with_shared_gpus(payload.get('gpus') or [])
    return {**payload, 'gpus': gpus, 'count': len(gpus)}


class RemoteGpuLoadRequest(BaseModel):
    gpu_device: str = Field(..., min_length=3, max_length=80)
    path: str = ''
    filename: str = ''
    repo_id: str = ''
    model_id: str = ''
    label: str = ''
    runtime_id: str = ''
    download_job_id: str = ''


@app.get('/api/remote-gpus')
def remote_gpus() -> dict[str, Any]:
    from core.remote_gpu import remote_gpu_devices

    gpus = remote_gpu_devices()
    return {'success': True, 'gpus': gpus, 'count': len(gpus)}


@app.post('/api/remote-gpus/load')
def remote_gpu_load(body: RemoteGpuLoadRequest) -> dict[str, Any]:
    from core.remote_gpu import load_model_on_remote_gpu

    try:
        return load_model_on_remote_gpu(body.model_dump())
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get('/api/system-stats')
async def system_stats(request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    payload = await _system_stats_payload()
    if auth_context(request).kind == 'key':
        # Another Console sees only this PC's own GPUs, not ones it borrows.
        payload = {**payload, 'gpus': [row for row in payload.get('gpus') or [] if not (isinstance(row, dict) and row.get('remote'))]}
    return payload


async def _system_stats_payload() -> dict[str, Any]:
    global _SYSTEM_STATS_CACHE, _SYSTEM_STATS_CACHE_AT
    from core.system_stats import get_system_stats_payload

    now = time.monotonic()
    if _SYSTEM_STATS_CACHE is not None and now - _SYSTEM_STATS_CACHE_AT < _SYSTEM_STATS_CACHE_TTL:
        return dict(_SYSTEM_STATS_CACHE)

    # System stats invoke nvidia-smi and PowerShell on Windows. Keep those
    # blocking probes off the event loop and serialize them so a slow probe
    # cannot consume the entire request worker pool.
    async with _SYSTEM_STATS_LOCK:
        now = time.monotonic()
        if _SYSTEM_STATS_CACHE is not None and now - _SYSTEM_STATS_CACHE_AT < _SYSTEM_STATS_CACHE_TTL:
            return dict(_SYSTEM_STATS_CACHE)
        payload = await asyncio.to_thread(get_system_stats_payload)
        from core.remote_gpu import with_shared_gpus

        payload['gpus'] = with_shared_gpus(payload.get('gpus') or [])
        _SYSTEM_STATS_CACHE = dict(payload)
        _SYSTEM_STATS_CACHE_AT = time.monotonic()
        return payload


@app.get('/api/config')
def get_config(request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    from core.api_providers import redact_api_providers_in_config

    cfg = redact_api_providers_in_config(load_config())
    if not auth_context(request).local:
        # A signed-in owner on another computer sees the settings, but not the
        # keys this Console uses to reach other Consoles.
        cfg = redact_config_for_remote(cfg)
    return {'success': True, 'config': cfg}


@app.get('/api/config/export')
def export_config() -> dict[str, Any]:
    """Settings → Paths & backup → Export config. Only on this PC (see access_control)."""
    from core.api_providers import redact_api_providers_in_config

    return {'success': True, 'config': redact_api_providers_in_config(load_config())}


@app.get('/api/gateway')
def gateway_status() -> dict[str, Any]:
    """OpenAI gateway info: port, base URL, default engine, and live routes."""
    cfg = load_config()
    port = int(cfg.get('gateway_port') or 8001)
    from api.gateway import gateway_app

    routes = sorted({
        str(getattr(route, 'path', ''))
        for route in gateway_app.routes
        if str(getattr(route, 'path', '')).startswith('/')
    })
    return {
        'success': True,
        'port': port,
        'url': f'http://127.0.0.1:{port}/v1',
        'running': bool(_GATEWAY_THREAD is not None and _GATEWAY_THREAD.is_alive()),
        'default_server_id': str(cfg.get('gateway_server_id') or ''),
        'error': _GATEWAY_ERROR,
        'routes': routes,
    }


@app.get('/api/api-providers')
def get_api_providers() -> dict[str, Any]:
    from core.api_providers import list_provider_catalog, list_public_api_providers

    cfg = load_config()
    providers = list_public_api_providers(cfg)
    configured_ids = {str(row.get('id') or '') for row in providers}
    catalog = list_provider_catalog(configured_ids=configured_ids)
    return {
        'success': True,
        'providers': providers,
        'count': len(providers),
        'catalog': catalog,
    }


@app.put('/api/api-providers')
def put_api_providers(body: ApiProvidersPut) -> dict[str, Any]:
    from core.api_providers import list_provider_catalog, list_public_api_providers, upsert_api_providers

    cfg = load_config()
    patches = [row.model_dump(exclude_none=False) for row in (body.providers or [])]
    upsert_api_providers(cfg, patches)
    _save_config_checked(cfg)
    providers = list_public_api_providers(cfg)
    configured_ids = {str(row.get('id') or '') for row in providers}
    return {
        'success': True,
        'providers': providers,
        'count': len(providers),
        'catalog': list_provider_catalog(configured_ids=configured_ids),
    }


@app.delete('/api/api-providers/{provider_id}')
def delete_api_provider_route(provider_id: str) -> dict[str, Any]:
    from core.api_providers import delete_api_provider, list_provider_catalog, list_public_api_providers

    cfg = load_config()
    wanted = str(provider_id or '').strip().lower()
    if not delete_api_provider(cfg, wanted):
        raise HTTPException(status_code=404, detail='provider not found')
    _save_config_checked(cfg)
    providers = list_public_api_providers(cfg)
    configured_ids = {str(row.get('id') or '') for row in providers}
    return {
        'success': True,
        'deleted': wanted,
        'providers': providers,
        'count': len(providers),
        'catalog': list_provider_catalog(configured_ids=configured_ids),
    }


async def _fetch_openai_compatible_models(base_url: str, api_key: str) -> dict[str, Any]:
    """GET {base}/models (and /v1/models fallback).

    Returns exact model ``id`` strings plus an ``upstream`` list of each
    ``data[]`` row (id + any extra fields the provider returned).
    """
    import httpx

    from core.api_providers import models_endpoint_candidates

    candidates = models_endpoint_candidates(base_url)
    if not candidates:
        raise HTTPException(status_code=400, detail='base_url is required')
    last_error = ''
    async with httpx.AsyncClient(timeout=20.0) as client:
        for url in candidates:
            try:
                resp = await client.get(url, headers={'Authorization': f'Bearer {api_key}'})
                if resp.status_code < 400:
                    content_type = resp.headers.get('content-type', '')
                    payload = resp.json() if 'application/json' in content_type else {}
                    model_ids: list[str] = []
                    upstream: list[dict[str, Any]] = []
                    if isinstance(payload, dict):
                        for row in payload.get('data') or []:
                            if not isinstance(row, dict) or not row.get('id'):
                                continue
                            model_id = str(row['id'])
                            model_ids.append(model_id)
                            # Preserve provider fields; always expose id as string.
                            entry = {k: v for k, v in row.items()}
                            entry['id'] = model_id
                            upstream.append(entry)
                    return {
                        'ok': True,
                        'models_url': url,
                        'models': model_ids,
                        'upstream_models': model_ids,
                        'upstream': upstream,
                    }
                last_error = f'HTTP {resp.status_code}'
            except Exception as exc:
                last_error = str(exc)
    raise HTTPException(status_code=502, detail=f'provider test failed: {last_error or "unknown"}')


@app.post('/api/api-providers/fetch-models')
async def fetch_api_provider_models(body: ApiProviderFetchModels) -> dict[str, Any]:
    """Test draft credentials and pull live model ids (wizard, before save)."""
    from core.api_providers import apply_fetched_models, normalize_api_provider

    api_key = str(body.api_key or '').strip()
    base_url = str(body.base_url or '').strip().rstrip('/')
    if not api_key:
        raise HTTPException(status_code=400, detail='API key is required')
    if not base_url:
        raise HTTPException(status_code=400, detail='base_url is required')
    result = await _fetch_openai_compatible_models(base_url, api_key)
    provider_id = str(body.provider_id or 'custom').strip().lower() or 'custom'
    draft = normalize_api_provider({
        'id': provider_id,
        'base_url': base_url,
        'api_key': '',
        'enabled': False,
        'models': [],
    })
    upstream = list(result.get('upstream') or [])
    merged = apply_fetched_models(
        draft,
        list(result.get('models') or []),
        upstream=upstream,
    )
    return {
        'success': True,
        'ok': True,
        'models_url': result.get('models_url'),
        'models': list(result.get('models') or []),
        'upstream_models': list(result.get('models') or []),
        'upstream': upstream,
        'available_models_meta': merged.get('available_models_meta') or {},
        'suggested_models': merged.get('models') or [],
        'provider_id': provider_id,
    }


@app.post('/api/api-providers/{provider_id}/test')
async def test_api_provider(provider_id: str, body: ApiProviderTestBody | None = None) -> dict[str, Any]:
    """Connectivity check + live model list (saved provider or draft overrides)."""
    from core.api_providers import (
        active_model_ids,
        apply_fetched_models,
        ensure_api_providers,
        normalize_api_provider,
        resolve_provider_api_key,
    )

    cfg = load_config()
    wanted = str(provider_id or '').strip().lower()
    provider = next((row for row in ensure_api_providers(cfg) if row.get('id') == wanted), None)
    if not provider and not (body and (body.api_key or body.base_url)):
        raise HTTPException(status_code=404, detail='provider not found')

    draft_key = str((body.api_key if body else None) or '').strip()
    draft_base = str((body.base_url if body else None) or '').strip().rstrip('/')
    api_key = draft_key or (resolve_provider_api_key(provider) if provider else '')
    base = draft_base or (str(provider.get('base_url') or '').rstrip('/') if provider else '')
    if not api_key:
        raise HTTPException(status_code=400, detail='API key not configured (set key or env override)')
    if not base:
        raise HTTPException(status_code=400, detail='base_url is required')

    result = await _fetch_openai_compatible_models(base, api_key)
    model_ids = list(result.get('models') or [])
    upstream = list(result.get('upstream') or [])
    # Persist available_models cache when provider exists (do not clobber active flags).
    if provider is not None:
        merged = apply_fetched_models(provider, model_ids, upstream=upstream)
        for row in cfg.get('api_providers') or []:
            if isinstance(row, dict) and str(row.get('id') or '') == wanted:
                row['available_models'] = list(merged.get('available_models') or model_ids)
                row['available_models_meta'] = dict(merged.get('available_models_meta') or {})
                row['models_fetched'] = True
                # Keep user's active selection; only refresh available cache + meta here.
                break
        _save_config_checked(cfg)
        configured = active_model_ids(provider)
        suggested = merged.get('models') or []
        meta = merged.get('available_models_meta') or {}
    else:
        configured = []
        draft = normalize_api_provider({'id': wanted, 'base_url': base, 'models': []})
        merged = apply_fetched_models(draft, model_ids, upstream=upstream)
        suggested = merged.get('models') or []
        meta = merged.get('available_models_meta') or {}

    return {
        'success': True,
        'provider_id': wanted,
        'ok': True,
        'models_url': result.get('models_url'),
        'models': model_ids,
        'upstream_models': model_ids,
        'upstream': upstream,
        'available_models_meta': meta,
        'suggested_models': suggested,
        'configured_models': configured,
    }


@app.post('/api/providers/{provider_id}/v1/chat/completions')
async def proxy_provider_chat(provider_id: str, request: Request):
    """Playground / console proxy for cloud providers (avoids browser CORS to gateway)."""
    from api.gateway import _forward_cloud_chat
    from core.api_providers import ensure_api_providers, resolve_cloud_provider_for_model

    cfg = load_config()
    wanted = str(provider_id or '').strip().lower()
    provider = next((row for row in ensure_api_providers(cfg) if row.get('id') == wanted), None)
    if not provider:
        raise HTTPException(status_code=404, detail='provider not found')
    if provider.get('enabled') is not True:
        raise HTTPException(status_code=400, detail='provider is disabled')
    raw = await request.body()
    # Ensure requested model belongs to this provider when specified.
    try:
        import json as _json

        payload = _json.loads(raw.decode('utf-8') or '{}')
    except Exception:
        payload = {}
    model = str(payload.get('model') or '') if isinstance(payload, dict) else ''
    if model:
        matched = resolve_cloud_provider_for_model(cfg, model)
        if matched is None or str(matched.get('id') or '') != wanted:
            raise HTTPException(status_code=404, detail=f"model '{model}' is not enabled for this provider")
    return await _forward_cloud_chat(request, provider=provider, body=raw)


@app.put('/api/config')
def put_config(body: ConfigPatch, request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    data = body.model_dump(exclude_none=True)
    # Engine binaries, engine/runtime definitions, the model-library sandbox,
    # SSH nodes, API keys, ports, and "Import config" stay on this PC.
    require_local_for_fields(request, data, LOCAL_ONLY_CONFIG_FIELDS, 'These settings')
    cfg = load_config()
    if 'servers' in data and isinstance(data['servers'], list):
        stored = {
            str(row.get('id') or ''): row for row in cfg.get('servers') or [] if isinstance(row, dict)
        }
        incoming = []
        for entry in data['servers']:
            if not isinstance(entry, dict):
                continue
            old = stored.get(str(entry.get('id') or ''))
            if old and old.get('gpu_locked') is True:
                _check_engine_gpu_patch(cfg, old, entry)
                # A save that does not mention the lock keeps it.
                entry = {'gpu_locked': True, 'gpu_device': old.get('gpu_device'), **entry}
            saved = normalize_server(entry)
            # The saved entry replaces the stored one, so check it as a whole
            # against the stored hardware settings (not ones sent along).
            _check_engine_gpu_patch(cfg, normalize_server(old) if old else {}, saved)
            incoming.append(saved)
        cfg['servers'] = incoming
        data.pop('servers')
    if 'hardware_settings' in data and isinstance(data['hardware_settings'], dict):
        cfg['hardware_settings'] = normalize_hardware_settings({
            **cfg.get('hardware_settings', {}),
            **data['hardware_settings'],
        })
        data.pop('hardware_settings')
    if 'download_settings' in data and isinstance(data['download_settings'], dict):
        cfg['download_settings'] = normalize_download_settings({
            **cfg.get('download_settings', {}),
            **data['download_settings'],
        })
        data.pop('download_settings')
    if 'model_slots' in data and isinstance(data['model_slots'], dict):
        from core.config import normalize_model_slots

        cfg['model_slots'] = normalize_model_slots({**(cfg.get('model_slots') or {}), **data['model_slots']})
        data.pop('model_slots')
    if 'remote_nodes' in data and isinstance(data['remote_nodes'], list):
        cfg['remote_nodes'] = normalize_remote_nodes(data['remote_nodes'])
        data.pop('remote_nodes')
    if 'api_providers' in data and isinstance(data['api_providers'], list):
        from core.api_providers import upsert_api_providers

        upsert_api_providers(cfg, data['api_providers'])
        data.pop('api_providers')
    if 'model_libraries' in data and isinstance(data['model_libraries'], list):
        cfg['model_libraries'] = normalize_model_libraries(data['model_libraries'], cfg=cfg)
        data.pop('model_libraries')
        invalidate_model_catalog_cache()
    if 'runtimes' in data and isinstance(data['runtimes'], list):
        cfg['runtimes'] = [
            normalize_runtime(entry)
            for entry in data['runtimes']
            if isinstance(entry, dict)
        ]
        data.pop('runtimes')
    if 'ui_layout' in data and isinstance(data['ui_layout'], dict):
        current = normalize_ui_layout(cfg.get('ui_layout'))
        incoming = normalize_ui_layout(data['ui_layout'])
        merged = { **current, **incoming }
        merged['table_columns'] = {
            **current.get('table_columns', {}),
            **incoming.get('table_columns', {}),
        }
        cfg['ui_layout'] = normalize_ui_layout(merged)
        data.pop('ui_layout')
    cfg.update(data)
    _save_config_checked(cfg)
    from core.api_providers import redact_api_providers_in_config

    return {'success': True, 'config': redact_api_providers_in_config(cfg)}


@app.get('/api/presets/export')
def export_presets() -> dict[str, Any]:
    presets_dir = ROOT / 'logs' / 'presets'
    presets_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for path in sorted(presets_dir.glob('*.ini')):
        files[path.name] = path.read_text(encoding='utf-8', errors='replace')
    return {'success': True, 'files': files, 'count': len(files), 'presets_dir': str(presets_dir)}


@app.post('/api/presets/import')
def import_presets(body: PresetsImportBody) -> dict[str, Any]:
    presets_dir = ROOT / 'logs' / 'presets'
    presets_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, content in (body.files or {}).items():
        safe_name = Path(str(name)).name
        if not safe_name.endswith('.ini'):
            continue
        (presets_dir / safe_name).write_text(str(content), encoding='utf-8')
        written += 1
    return {'success': True, 'written': written, 'presets_dir': str(presets_dir)}


@app.get('/api/setup/scan')
def setup_scan() -> dict[str, Any]:
    from core.setup import build_setup_scan_payload

    return build_setup_scan_payload(cfg=load_config())


@app.post('/api/setup/complete')
def setup_complete(body: SetupCompleteRequest) -> dict[str, Any]:
    from core.setup import complete_setup

    cfg = complete_setup(body.libraries, cfg=load_config())
    _save_config_checked(cfg)
    invalidate_model_catalog_cache()
    _invalidate_status_cache()
    return {
        'success': True,
        'setup_complete': True,
        'model_libraries': cfg.get('model_libraries') or [],
    }


@app.get('/api/model-libraries/scan')
def scan_model_libraries(
    preset: str = Query('custom'),
    q: str = Query('', max_length=200),
) -> dict[str, Any]:
    from core.model_discovery import forget_library_summaries, scan_for_preset

    # "Scan again" is a manual rescan: the Settings counts are renewed too.
    forget_library_summaries()
    return scan_for_preset(preset, query=q, cfg=load_config())


@app.get('/api/model-libraries/preview')
def preview_model_library(
    preset: str = Query('custom'),
    path: str = Query(''),
) -> dict[str, Any]:
    from core.model_discovery import summarize_library_path
    from core.model_paths import normalize_model_library

    cfg = load_config()
    entry = normalize_model_library({'preset': preset, 'path': path}, cfg=cfg, index=0)
    if not entry:
        raise HTTPException(status_code=400, detail='invalid library')
    stats = summarize_library_path(entry['path'], preset)
    return {'success': True, 'library': {**entry, **stats}}


@app.get('/api/fs/browse')
def fs_browse(
    path: str = Query(''),
    preset: str = Query('custom'),
) -> dict[str, Any]:
    from core.fs_browse import browse_directory

    result = browse_directory(path, preset=preset, cfg=load_config())
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'browse failed')
    return result


@app.get('/api/model-libraries/import-plan')
def model_library_import_plan(
    path: str = Query(''),
    preset: str = Query('custom'),
    mode: str = Query('link'),
) -> dict[str, Any]:
    from core.library_import import import_plan

    if not str(path or '').strip():
        raise HTTPException(status_code=400, detail='path is required')
    try:
        return import_plan(path, preset=preset, mode=mode, cfg=load_config())
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post('/api/model-libraries/import')
def model_library_import(body: LibraryImportRequest) -> dict[str, Any]:
    from core.library_import import import_library_folder
    from core.model_paths import get_model_libraries

    try:
        cfg = load_config()
        result = import_library_folder(
            body.path,
            preset=body.preset,
            mode=body.mode,
            overwrite=body.overwrite,
            cfg=cfg,
        )
        # Save the imported folder as a model library, so API-only callers see its models
        # (the web UI saves it too; a duplicate path is merged by normalize_model_libraries).
        lib = result.get('library') if isinstance(result, dict) else None
        if result.get('success') and isinstance(lib, dict) and lib.get('path'):
            rows = list(get_model_libraries(cfg))
            known = {str(r.get('path') or '').lower() for r in rows}
            if str(Path(str(lib['path'])).resolve()).lower() not in known:
                rows.append({
                    'label': str(lib.get('label') or Path(str(lib['path'])).name),
                    'path': str(lib['path']),
                    'preset': str(lib.get('preset') or 'dflash'),
                    'enabled': True,
                })
                cfg['model_libraries'] = normalize_model_libraries(rows, cfg=cfg)
                _save_config_checked(cfg)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        # Even a failed move can have changed some files.
        invalidate_model_catalog_cache()


@app.get('/api/hardware')
def hardware_info() -> dict[str, Any]:
    from core.hardware_info import get_hardware_payload

    return get_hardware_payload()


@app.patch('/api/hardware')
def patch_hardware(body: HardwarePatch) -> dict[str, Any]:
    from core.hardware_apply import hardware_reload_plan

    cfg = load_config()
    previous = normalize_hardware_settings(cfg.get('hardware_settings'))
    merged = normalize_hardware_settings({
        **previous,
        **body.model_dump(exclude_none=True),
    })
    # The allow-list only decides about future loads: nothing running is reloaded for it.
    allow_list = {'reserved_allow_server_ids': [], 'reserved_allow_models': {}, 'model_priorities': []}
    settings_changed = {**merged, **allow_list} != {**previous, **allow_list}
    cfg['hardware_settings'] = merged
    _save_config_checked(cfg)
    # A running engine may have been adopted after a Console restart, or a
    # concurrent status poll may have recorded the new desired signature before
    # this plan runs. When hardware settings actually change, reload every
    # loaded engine instead of trusting that in-memory signature.
    plan = hardware_reload_plan(cfg, force_reload=settings_changed)
    return {'success': True, 'hardware_settings': merged, **plan}


@app.get('/api/download-settings')
def get_download_settings() -> dict[str, Any]:
    cfg = load_config()
    settings = normalize_download_settings(cfg.get('download_settings'))
    return {'success': True, 'download_settings': settings}


@app.patch('/api/download-settings')
def patch_download_settings(body: DownloadSettingsPatch) -> dict[str, Any]:
    cfg = load_config()
    merged = normalize_download_settings({
        **cfg.get('download_settings', {}),
        **body.model_dump(exclude_none=True),
    })
    cfg['download_settings'] = merged
    _save_config_checked(cfg)
    return {'success': True, 'download_settings': merged}


@app.post('/api/download-settings/benchmark')
def benchmark_download_settings(body: DownloadBenchmarkRequest) -> dict[str, Any]:
    from core.huggingface import benchmark_download_connections

    result = benchmark_download_connections(body.connections, test_mib=body.test_mib)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'benchmark failed')
    return result


@app.get('/api/nodes')
def list_remote_nodes(fresh: bool = Query(default=False)) -> dict[str, Any]:
    from core.remote_nodes import list_nodes_with_health

    nodes = list_nodes_with_health(fresh=fresh)
    return {'success': True, 'nodes': nodes, 'count': len(nodes)}


@app.get('/api/nodes/connect/wizard')
def node_connect_wizard() -> dict[str, Any]:
    from core.node_connect import build_connect_wizard

    return build_connect_wizard(cfg=load_config())


@app.post('/api/nodes/connect/test')
def node_connect_test(body: NodeConnectTest) -> dict[str, Any]:
    from core.node_connect import probe_console_url

    return probe_console_url(body.base_url, api_token=body.api_token or '')


@app.post('/api/nodes/connect/ssh-command')
def node_connect_ssh_command(body: NodeConnectSshCommand) -> dict[str, Any]:
    from core.node_connect import build_ssh_tunnel_commands

    scenario = str(body.scenario or '').strip().lower()
    if scenario not in {'reach_remote', 'share_local'}:
        raise HTTPException(status_code=400, detail='scenario must be reach_remote or share_local')
    cfg = load_config()
    ui_port = int(cfg.get('ui_port') or 8900)
    return {
        'success': True,
        **build_ssh_tunnel_commands(
            scenario=scenario,
            ui_port=ui_port,
            ssh_user=body.ssh_user,
            ssh_host=body.ssh_host,
            local_bind_port=body.local_bind_port,
            remote_console_port=body.remote_console_port,
        ),
    }


@app.post('/api/nodes')
def create_remote_node(body: RemoteNodeCreate, request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    from core.remote_nodes import add_remote_node, check_remote_node_health

    payload = body.model_dump(exclude_none=True)
    # An SSH node makes this Console run ``ssh`` to that host.
    require_local_for_fields(request, payload, LOCAL_ONLY_NODE_FIELDS, 'SSH tunnel settings')
    try:
        node = add_remote_node(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    health = check_remote_node_health(node)
    return {
        'success': True,
        'node': {
            'id': node.get('id'),
            'label': node.get('label'),
            'base_url': node.get('base_url'),
            'enabled': node.get('enabled') is not False,
            'has_token': bool(str(node.get('api_token') or '').strip()),
            'share_gpu': node.get('share_gpu') is True,
            'ssh_host': str(node.get('ssh_host') or ''),
            **health,
        },
    }


@app.patch('/api/nodes/{node_id}')
def patch_remote_node(node_id: str, body: RemoteNodePatch, request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    from core.remote_nodes import check_remote_node_health, get_remote_node, update_remote_node

    payload = body.model_dump(exclude_none=True)
    require_local_for_fields(request, payload, LOCAL_ONLY_NODE_FIELDS, 'SSH tunnel settings')
    updated = update_remote_node(node_id, payload)
    if not updated:
        raise HTTPException(status_code=404, detail='node not found')
    health = check_remote_node_health(updated)
    return {
        'success': True,
        'node': {
            'id': updated.get('id'),
            'label': updated.get('label'),
            'base_url': updated.get('base_url'),
            'enabled': updated.get('enabled') is not False,
            'has_token': bool(str(updated.get('api_token') or '').strip()),
            **health,
        },
    }


@app.delete('/api/nodes/{node_id}')
def delete_remote_node(node_id: str) -> dict[str, Any]:
    from core.remote_nodes import remove_remote_node

    if not remove_remote_node(node_id):
        raise HTTPException(status_code=404, detail='node not found')
    return {'success': True, 'id': node_id}


@app.post('/api/nodes/{node_id}/health')
def remote_node_health(node_id: str) -> dict[str, Any]:
    from core.remote_nodes import check_remote_node_health, get_remote_node

    node = get_remote_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail='node not found')
    health = check_remote_node_health(node)
    return {'success': True, 'node_id': node_id, **health}


@app.get('/api/nodes/report')
def remote_nodes_report() -> dict[str, Any]:
    """Per node: online, GPUs, loaded models, OneVoice busy/idle, queue, today's jobs (docs/API.md)."""
    from core.node_borrow import nodes_report

    return nodes_report()


@app.get('/api/nodes/{node_id}/health')
def remote_node_cached_health(node_id: str, fresh: bool = Query(default=False)) -> dict[str, Any]:
    """Fast node health for agent loops: the poller's cached state (``fresh=1`` checks now)."""
    from core.node_borrow import node_report, refresh_node
    from core.remote_nodes import get_remote_node

    node = get_remote_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail='node not found')
    if fresh and node.get('enabled') is not False:
        refresh_node(node)
    return {'success': True, **node_report(node)}


@app.get('/api/nodes/{node_id}/v1/models')
def remote_node_models(node_id: str) -> dict[str, Any]:
    from core.node_borrow import node_models
    from core.remote_nodes import get_remote_node

    if not get_remote_node(node_id):
        raise HTTPException(status_code=404, detail='node not found')
    return node_models(node_id)


@app.post('/api/nodes/{node_id}/v1/chat/completions')
async def proxy_remote_node_chat(node_id: str, request: Request):
    """Chat on a node's GPU, the node's own apps first (core/node_borrow.py)."""
    from core.node_borrow import borrow_chat

    raw = await request.body()
    return await borrow_chat(node_id, raw, request=request)


@app.get('/api/hardware/fit-budget')
def hardware_fit_budget() -> dict[str, Any]:
    """VRAM budget used by the Model catalog “fits this PC” badge and filter."""
    from core.hf_model_fit import machine_fit_budget_gb

    return {'success': True, **machine_fit_budget_gb(cfg=load_config())}


@app.get('/api/runtime-recommendations')
def runtime_recommendations(
    server_id: str | None = Query(None, max_length=80),
    profile: str | None = Query(None, max_length=80),
    size_gb: float | None = Query(None, ge=0, le=512),
    context_max: int | None = Query(None, ge=2048, le=524288),
    gpu_layers_max: int | None = Query(None, ge=0, le=256),
) -> dict[str, Any]:
    from core.runtime_recommendations import get_runtime_recommendations_payload

    result = get_runtime_recommendations_payload(
        server_id=server_id,
        profile=profile,
        size_gb=size_gb,
        context_max=context_max,
        gpu_layers_max=gpu_layers_max,
    )
    if not result.get('success'):
        raise HTTPException(status_code=404, detail=str(result.get('error') or 'not found'))
    return result


@app.get('/api/hf/search')
def hf_search(
    q: str = Query('', max_length=200),
    limit: int = Query(25, ge=1, le=50),
    sort: str = Query('downloads'),
    category: str = Query('all-gguf'),
    refresh: bool = Query(False),
) -> dict[str, Any]:
    from core.hf_catalog_cache import search_with_cache
    from core.huggingface import search_models

    return search_with_cache(
        query=q,
        sort=sort,
        category=category,
        limit=limit,
        force_refresh=refresh,
        enrich_sizes=False,
        fetcher=lambda: search_models(q, limit=limit, sort=sort, category=category),
    )


@app.get('/api/hf/repo-sizes')
def hf_repo_sizes(ids: str = Query('', max_length=4000)) -> dict[str, Any]:
    from core.hf_catalog_index import resolve_repo_sizes

    repo_ids = [part.strip() for part in str(ids or '').split(',') if part.strip()]
    return {'success': True, 'sizes': resolve_repo_sizes(repo_ids)}


@app.get('/api/hf/readme')
def hf_model_readme(repo_id: str = Query(..., min_length=3)) -> dict[str, Any]:
    from core.huggingface import get_model_readme

    result = get_model_readme(repo_id)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'invalid repo id')
    return result


@app.get('/api/hf/files')
def hf_model_files(
    repo_id: str = Query(..., min_length=3),
    category: str = Query('all'),
) -> dict[str, Any]:
    from core.huggingface import get_model_files

    result = get_model_files(repo_id, category=category)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'invalid repo id')
    return result


@app.get('/api/hf/resolve-local')
def hf_resolve_local(
    path: str = Query(..., min_length=1, max_length=2000),
) -> dict[str, Any]:
    from core.huggingface import resolve_local_hf_repo

    return resolve_local_hf_repo(path)


@app.get('/api/hf/models/{repo_id:path}')
def hf_model_detail(
    repo_id: str,
    category: str = Query('all-gguf'),
) -> dict[str, Any]:
    from core.huggingface import _cached_model_detail

    result = _cached_model_detail(repo_id, category=category)
    if not result.get('success'):
        raise HTTPException(status_code=404, detail=result.get('error') or 'not found')
    return result


@app.get('/api/hf/local-match')
def hf_local_match(
    repo_id: str = Query(..., min_length=3),
    filename: str = Query(..., min_length=1),
) -> dict[str, Any]:
    from core.hf_local_match import find_local_matches, is_auxiliary_gguf_filename

    matches = find_local_matches(repo_id, filename, cfg=load_config())
    weight_file = not is_auxiliary_gguf_filename(filename)
    return {
        'success': True,
        'matches': matches,
        'installed': bool(matches) and weight_file,
        'auxiliary_only': bool(matches) and not weight_file,
    }


@app.get('/api/hf/local-installs')
def hf_local_installs(repo_id: str = Query(..., min_length=3)) -> dict[str, Any]:
    from core.hf_local_match import find_repo_local_installs, is_auxiliary_gguf_filename

    matches = find_repo_local_installs(repo_id, cfg=load_config())
    weight_matches = [
        row for row in matches
        if not is_auxiliary_gguf_filename(str(row.get('filename') or ''))
    ]
    return {
        'success': True,
        'matches': weight_matches,
        'installed': bool(weight_matches),
        'auxiliary_only': bool(matches) and not weight_matches,
    }


@app.post('/api/hf/download')
def hf_download(body: HfDownloadRequest, request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    from core.key_downloads import plan_key_download, settle_key_download

    repo = str(body.repo_id or '').strip()
    filename = str(body.filename or '').strip()
    requested = [str(name or '').strip() for name in (body.files or []) if str(name or '').strip()]
    if filename and filename not in requested:
        requested.insert(0, filename)
    config = load_config()

    # Diffusers / sharded SafeTensors checkpoints only work together with the
    # rest of the repository (index, config, VAE, text encoder). The catalog
    # row points at one shard, so fetch the whole repo instead of that file.
    sharded_weights = bool(
        re.search(r'-\d{5}-of-\d{5}\.(?:safetensors|bin)$', filename, re.IGNORECASE)
    )
    whole_repo = bool(body.whole_repo or sharded_weights)
    # Sharded GGUF groups: the catalog shows them as one "N files" download.
    gguf_group = not whole_repo and len(requested) > 1 and all(name.lower().endswith('.gguf') for name in requested)

    # Another Console (machine key): Hugging Face files only, within its disk
    # limit. The bytes are reserved now and settled once the jobs started.
    caller = auth_context(request)
    key_plan = None
    if caller.kind == 'key':
        key_plan = plan_key_download(
            caller.key_id,
            repo_id=repo,
            filenames=requested if gguf_group else [filename],
            whole_repo=whole_repo,
        )
    try:
        result, started = _start_hf_download(
            repo,
            filename,
            requested,
            library_id=body.library_id,
            config=config,
            whole_repo=whole_repo,
            gguf_group=gguf_group,
        )
    except BaseException:
        if key_plan:
            settle_key_download(caller.key_id, key_plan, files=())
        raise
    if key_plan:
        settle_key_download(caller.key_id, key_plan, files=started)
    return result


def _start_hf_download(
    repo: str,
    filename: str,
    requested: list[str],
    *,
    library_id: str | None,
    config: dict[str, Any],
    whole_repo: bool,
    gguf_group: bool,
) -> tuple[dict[str, Any], list[str] | None]:
    """Start the download jobs. Returns (response, files that started; None = all)."""
    from core.huggingface import start_download, start_repo_download

    if whole_repo:
        result = start_repo_download(repo, library_id=library_id, cfg=config)
        if not result.get('success'):
            if result.get('already_installed'):
                raise HTTPException(status_code=409, detail=result)
            raise HTTPException(status_code=400, detail=result.get('error') or 'download failed')
        return result, ([] if result.get('already_running') else None)

    # Start one job per shard so the model is complete on disk.
    if gguf_group:
        jobs: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for name in requested:
            row = start_download(repo, name, library_id=library_id, cfg=config)
            if row.get('success'):
                jobs.append({'filename': name, 'job_id': row.get('job_id'), 'path': row.get('path')})
            elif row.get('already_installed'):
                jobs.append({'filename': name, 'already_installed': True, 'path': row.get('path')})
            else:
                errors.append({'filename': name, 'error': row.get('error') or 'download failed'})
        if not jobs:
            detail = errors[0]['error'] if errors else 'download failed'
            raise HTTPException(status_code=400, detail=detail)
        primary = next((row for row in jobs if row.get('job_id')), jobs[0])
        return {
            'success': True,
            'job_id': primary.get('job_id', ''),
            'path': primary.get('path', ''),
            'jobs': jobs,
            'errors': errors,
            'library_id': library_id or '',
        }, [row['filename'] for row in jobs if row.get('job_id')]

    result = start_download(repo, filename, library_id=library_id, cfg=config)
    if not result.get('success'):
        if result.get('already_installed'):
            raise HTTPException(status_code=409, detail=result)
        raise HTTPException(status_code=400, detail=result.get('error') or 'download failed')
    return result, [filename]


@app.get('/api/hf/download/{job_id}')
def hf_download_status(job_id: str) -> dict[str, Any]:
    from core.huggingface import get_download_job

    result = get_download_job(job_id)
    if not result.get('success'):
        raise HTTPException(status_code=404, detail=result.get('error') or 'unknown job')
    return result


@app.get('/api/hf/downloads')
def hf_downloads(
    active: bool = Query(default=False),
    discover: bool = Query(default=False),
    console_only: bool = Query(default=True),
) -> dict[str, Any]:
    from core.huggingface import list_download_jobs

    return list_download_jobs(active_only=active, discover=discover, console_only=console_only)


@app.post('/api/hf/downloads/resume')
def hf_download_resume_body(body: HfResumeDownloadRequest) -> dict[str, Any]:
    """Resume by JSON body — job ids can contain '/' (e.g. incomplete::org/name)."""
    from core.huggingface import resume_download_job

    result = resume_download_job(body.job_id, cfg=load_config())
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'resume failed')
    return result


@app.post('/api/hf/downloads/{job_id:path}/resume')
def hf_download_resume(job_id: str) -> dict[str, Any]:
    from core.huggingface import resume_download_job

    result = resume_download_job(job_id, cfg=load_config())
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'resume failed')
    return result


@app.delete('/api/hf/downloads/{job_id:path}')
def hf_download_clear_one(job_id: str) -> dict[str, Any]:
    from core.huggingface import clear_download_job

    result = clear_download_job(job_id)
    if not result.get('success'):
        error = str(result.get('error') or 'unknown job')
        status = 409 if 'active' in error else 404
        raise HTTPException(status_code=status, detail=error)
    return result


@app.delete('/api/hf/downloads')
def hf_download_clear_history() -> dict[str, Any]:
    from core.huggingface import clear_download_history

    result = clear_download_history()
    if not result.get('success'):
        raise HTTPException(status_code=500, detail=result.get('error') or 'clear failed')
    return result


@app.post('/api/hf/install')
def hf_install(body: HfInstallRequest) -> dict[str, Any]:
    """Search Hugging Face, download the selected GGUF, and optionally load it."""
    from core.hf_install import execute_hf_install

    result = execute_hf_install(
        query=body.query,
        repo_id=body.repo_id,
        filename=body.filename,
        category=body.category,
        sort=body.sort,
        search_limit=body.search_limit,
        result_index=body.result_index,
        library_id=body.library_id,
        download_all_shards=body.download_all_shards,
        wait=body.wait,
        wait_timeout_seconds=body.wait_timeout_seconds,
        load=body.load,
        server_id=body.server_id,
        context_size=body.context_size,
        load_settings=body.load_settings,
        inference_settings=body.inference_settings,
        cfg=load_config(),
    )
    if body.load and result.get('load'):
        _invalidate_status_cache()
    return result


@app.get('/api/status/loaded')
def status_loaded() -> dict[str, Any]:
    """Currently loaded models across engines and non-llama runtimes."""
    from core.status_report import get_loaded_models_payload

    return get_loaded_models_payload(cfg=load_config())


@app.get('/api/status/report')
async def status_report(include_external: bool = Query(default=True)) -> dict[str, Any]:
    """Full machine report: CPU/RAM/VRAM, engines, runtimes, and loaded models."""
    from core.status_report import get_status_report_payload

    return await asyncio.to_thread(
        get_status_report_payload,
        cfg=load_config(),
        include_external=include_external,
    )


def _model_load_route(row: dict[str, Any]) -> dict[str, Any]:
    """How to load a catalog row through the API (used by the docs + UI)."""
    path = str(row.get('path') or '')
    modality = str(row.get('modality') or 'llm')
    runtime_id = str(row.get('runtime_id') or 'llama-server')
    body: dict[str, Any] = {'path': path}
    server_id = str(row.get('server_id') or '')
    if runtime_id == 'llama-server' and server_id:
        return {
            'method': 'POST',
            'path': f'/api/servers/{server_id}/load',
            'body': {'model_path': path},
            'hint': f'loads on server {server_id}; then use /api/servers/{server_id}/v1/chat/completions',
        }
    stt_route = 'faster-whisper' if runtime_id == 'faster-whisper' else 'stt'
    tts_route = 'vibevoice' if runtime_id == 'vibevoice' else 'piper'
    return {
        'method': 'POST',
        'path': '/api/models/load',
        'body': body,
        'hint': {
            'speech-to-text': f'then POST /api/runtimes/{stt_route}/v1/audio/transcriptions (multipart file=audio)',
            'text-to-speech': f'then POST /api/runtimes/{tts_route}/v1/audio/speech {{"input": "...", "voice": "..."}}',
            'embedding': 'then POST /api/servers/{server_id}/v1/embeddings {"input": [...]}',
            'llm': (
                f'then POST /api/servers/{runtime_id}/v1/chat/completions'
                if runtime_id in {'vllm', 'transformers', 'freetoken'}
                else 'then POST /api/servers/{server_id}/v1/chat/completions'
            ),
        }.get(modality, ''),
    }


@app.get('/api/models')
def models_catalog(
    quick: bool = Query(default=False, description='Engine profiles only; skip the full disk library.'),
    refresh: bool = Query(default=False, description='Rescan model folders before listing.'),
    source: str = Query(
        default='',
        max_length=40,
        description='Filter by source: ollama, lmstudio, dflash, or library. Empty = full PC library.',
    ),
) -> dict[str, Any]:
    from core.local_models import invalidate_model_catalog_cache, model_matches_source

    cfg = load_config()
    if refresh:
        invalidate_model_catalog_cache()
        payload = list_local_models(cfg=cfg, scan_disk=not quick, force_refresh=True)
    else:
        payload = list_local_models(cfg=cfg, scan_disk=not quick)
    models = [row for row in (payload.get('models') or []) if isinstance(row, dict)]
    source_key = source.strip() if isinstance(source, str) else ''
    if source_key:
        models = [row for row in models if model_matches_source(row, source_key)]
        payload['source'] = source_key.lower()
    for row in models:
        row['load_route'] = _model_load_route(row)
    if not source_key or source_key.lower() in {'cloud', 'api', 'provider'}:
        from core.api_providers import catalog_rows_for_providers

        cloud_rows = catalog_rows_for_providers(cfg)
        if source_key and source_key.lower() in {'cloud', 'api', 'provider'}:
            models = cloud_rows
        else:
            existing = {str(row.get('id') or '').lower() for row in models}
            for row in cloud_rows:
                if str(row.get('id') or '').lower() in existing:
                    continue
                models.append(row)
    payload['models'] = models
    payload['total_count'] = len(models)
    from core.model_notes import attach_notes

    attach_notes(models)
    return payload


def _model_update_catalog_row(body: ModelUpdateRequest) -> dict[str, Any]:
    cfg = load_config()
    wanted_path = str(body.path or '').strip().lower().replace('/', '\\')
    wanted_server = str(body.server_id or '').strip()
    payload = list_local_models(cfg=cfg, scan_disk=True)
    rows = [row for row in (payload.get('models') or []) if isinstance(row, dict)]
    for row in rows:
        row_path = str(row.get('path') or '').strip().lower().replace('/', '\\')
        if wanted_server and str(row.get('server_id') or '').strip() == wanted_server:
            return row
        if wanted_path and row_path == wanted_path:
            return row
        split_paths = [
            str(item).strip().lower().replace('/', '\\')
            for item in (row.get('split_files') or [])
            if str(item).strip()
        ]
        if wanted_path and wanted_path in split_paths:
            return row
    raise HTTPException(status_code=404, detail='model was not found in the local catalog')


@app.get('/api/models/update/details')
def model_update_details(
    path: str = Query(..., min_length=1, max_length=4096),
    server_id: str | None = Query(default=None, max_length=120),
) -> dict[str, Any]:
    from core.model_updates import get_model_update_details

    row = _model_update_catalog_row(ModelUpdateRequest(path=path, server_id=server_id))
    result = get_model_update_details(row)
    if not result.get('success'):
        status = 409 if result.get('details') else 400
        raise HTTPException(status_code=status, detail=result.get('error') or 'model update unavailable')
    return result


@app.post('/api/models/updates/refresh')
def refresh_model_updates_route() -> dict[str, Any]:
    from core.model_updates import refresh_model_updates

    cfg = load_config()
    payload = list_local_models(cfg=cfg, scan_disk=True, force_refresh=True)
    result = refresh_model_updates(
        [row for row in (payload.get('models') or []) if isinstance(row, dict)],
        cfg=cfg,
        force=True,
    )
    invalidate_model_catalog_cache()
    result['models'] = list_local_models(cfg=cfg, scan_disk=True, force_refresh=True).get('models') or []
    return result


@app.post('/api/models/update')
def start_model_update_route(body: ModelUpdateRequest) -> dict[str, Any]:
    from core.model_updates import start_model_update

    row = _model_update_catalog_row(body)
    result = start_model_update(row, cfg=load_config())
    if not result.get('success'):
        status = 409 if result.get('details') else 400
        raise HTTPException(status_code=status, detail=result.get('error') or 'model update could not start')
    return result


@app.get('/api/models/update/{job_id}')
def model_update_status(job_id: str) -> dict[str, Any]:
    from core.model_updates import get_update_job

    result = get_update_job(job_id)
    if not result.get('success'):
        raise HTTPException(status_code=404, detail=result.get('error') or 'update job not found')
    return result


@app.get('/api/model-notes')
def model_notes_list() -> dict[str, Any]:
    """Every personal model note, keyed by stable model identity."""
    from core.model_notes import load_notes

    notes = load_notes()
    return {'success': True, 'notes': notes, 'count': len(notes)}


@app.put('/api/model-notes')
def model_note_save(body: ModelNoteRequest) -> dict[str, Any]:
    from core.model_notes import set_note

    result = set_note(body.key, body.text, label=body.label)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'could not save note')
    return result


@app.delete('/api/model-notes')
def model_note_delete(key: str = Query(..., min_length=1, max_length=400)) -> dict[str, Any]:
    from core.model_notes import delete_note

    return delete_note(key)


@app.get('/api/ui-state')
def ui_state_get() -> dict[str, Any]:
    """Shared UI state (pins) so the Electron window and a browser agree."""
    from core.ui_state import get_state

    return {'success': True, **get_state()}


@app.put('/api/ui-state/pins')
def ui_state_set_pins(body: UiPinsRequest) -> dict[str, Any]:
    from core.ui_state import set_pins

    result = set_pins(body.scope, body.keys, client=body.client)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'could not save pins')
    return result


@app.post('/api/ui-state/pins/toggle')
def ui_state_toggle_pin(body: UiPinToggleRequest) -> dict[str, Any]:
    from core.ui_state import toggle_pin

    result = toggle_pin(body.scope, body.key, client=body.client)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'could not toggle pin')
    return result


@app.put('/api/ui-state/prefs')
def ui_state_set_pref(body: UiPrefRequest) -> dict[str, Any]:
    from core.ui_state import set_pref

    result = set_pref(body.name, body.value, client=body.client)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'could not save setting')
    return result


@app.post('/api/models/load')
def model_load(body: ModelLoadRequest, request: Request) -> dict[str, Any]:
    """Unified loader — load ANY catalog model by path.

    Dispatches by the catalog row's modality/runtime_id:
      - speech-to-text -> whisper runtime (runtimes/stt)
      - text-to-speech -> piper runtime (voice ready; synthesis via proxy)
      - llm / embedding / vision / ocr / translation -> a llama-server engine
    For llama-server loads you may pass ``server_id`` to pick the engine;
    otherwise the first enabled engine that matches the modality is used.
    """
    from core.catalog_load import execute_catalog_load
    from core.client_identity import request_component_identity

    cfg = load_config()
    _ensure_api_pipeline_armed(cfg, server_id=body.server_id)
    gpu_device = _request_gpu_device(body.gpu_device)
    component = request_component_identity(request)
    result = execute_catalog_load(
        path=body.path,
        model_id=body.model_id,
        server_id=body.server_id,
        context_size=body.context_size,
        gpu_device=gpu_device,
        load_settings=body.load_settings,
        inference_settings=body.inference_settings,
        requested_runtime_id=body.runtime_id,
        loaded_by=_request_client_label(request),
        component_key=str(component.get('component_key') or ''),
        component_label=str(component.get('component_label') or ''),
        component_role=str(component.get('component_role') or ''),
        cfg=cfg,
    )
    result.setdefault('gpu_device', gpu_device or 'auto')
    _invalidate_status_cache()
    return result


@app.get('/api/models/vision/plan')
def models_vision_plan(
    path: str = Query(..., min_length=1),
    server_id: str | None = Query(default=None),
) -> dict[str, Any]:
    from core.vision_setup import vision_plan

    return vision_plan(model_path=path, server_id=server_id)


@app.post('/api/models/vision/setup')
def models_vision_setup(body: VisionSetupRequest) -> dict[str, Any]:
    from core.huggingface import start_download
    from core.vision_setup import vision_plan, wire_vision

    plan = vision_plan(model_path=body.model_path, server_id=body.server_id)
    if not plan.get('success'):
        raise HTTPException(status_code=400, detail=plan.get('error') or 'vision plan failed')
    if plan.get('ready'):
        mmproj = str(plan.get('mmproj_path') or '').strip()
        if body.server_id and mmproj:
            wired = wire_vision(
                model_path=body.model_path,
                mmproj_path=mmproj,
                server_id=body.server_id,
            )
            if wired.get('success'):
                return {**plan, **wired, 'wired': True}
        return plan
    if not plan.get('needs_download'):
        wired = wire_vision(
            model_path=body.model_path,
            mmproj_path=str(plan.get('mmproj_path') or ''),
            server_id=body.server_id,
        )
        if not wired.get('success'):
            raise HTTPException(status_code=400, detail=wired.get('error') or 'vision wiring failed')
        return {**plan, **wired, 'wired': True}

    post_action = {
        'type': 'wire_vision',
        'model_path': body.model_path,
        'server_id': body.server_id or '',
        'dest_path': plan.get('dest_path') or '',
    }
    downloaded = start_download(
        str(plan.get('repo_id') or ''),
        str(plan.get('filename') or ''),
        dest_path=str(plan.get('dest_path') or ''),
        post_action=post_action,
        cfg=load_config(),
    )
    if not downloaded.get('success') and not downloaded.get('wired'):
        raise HTTPException(status_code=400, detail=downloaded.get('error') or 'vision download failed')
    return {**plan, **downloaded}


def _adapter_engine_rows() -> list[dict[str, Any]]:
    """Synthetic Engines/Playground rows for vLLM and Transformers."""
    from pathlib import Path as _Path

    from core.runtimes import get_runtime_adapter

    rows: list[dict[str, Any]] = []
    for runtime_id, label in (
        ('vllm', 'vLLM'),
        ('transformers', 'Transformers'),
        ('freetoken', 'FreeToken (WSL)'),
    ):
        adapter = get_runtime_adapter(runtime_id)
        if adapter is None or not callable(getattr(adapter, 'health', None)):
            continue
        health = adapter.health()
        model = str(health.get('active_model') or '')
        name = _Path(model).name if model else ''
        running = health.get('running') is True
        warming = health.get('warming') is True
        inference_ready = health.get('inference_ready') is True
        if warming:
            status = 'booting'
        elif running and inference_ready and name:
            status = 'loaded'
        elif running:
            status = 'running'
        else:
            status = 'stopped'
        attribution: dict[str, Any] = {
            'pids': [],
            'vram_by_gpu': {},
            'vram_total_gb': None,
            'vram_source': 'unavailable',
        }
        if running and int(health.get('port') or 0) > 0:
            try:
                from core.gpu_processes import process_attribution_for_port

                attribution = process_attribution_for_port(
                    int(health.get('port') or 0),
                    str(health.get('host') or '127.0.0.1'),
                )
            except Exception:
                pass
        component_key = f'onevoice.{runtime_id}'
        component_label = f'OneVoice {label}'
        rows.append({
            'id': runtime_id,
            'label': label,
            'status': status,
            'runtime_id': runtime_id,
            'enabled': True,
            'engine_on': True,
            'running': running,
            'booting': warming,
            'warming': warming,
            'inference_ready': inference_ready,
            'load_progress': health.get('load_progress') or None,
            'port': int(health.get('port') or 0),
            'host': str(health.get('host') or '127.0.0.1'),
            'api_url': str(health.get('api_url') or ''),
            'loaded_models': [name] if name and inference_ready else [],
            'active_model_id': name if inference_ready else '',
            'model_id': name,
            'loaded': bool(inference_ready and name),
            'ready_for_chat': inference_ready,
            'model_path': model,
            'component_key': component_key,
            'component_label': component_label,
            'component_role': runtime_id,
            'active_components': [{
                'component_key': component_key,
                'component_label': component_label,
                'component_role': runtime_id,
            }] if running else [],
            **attribution,
        })
    return rows


def _adapter_engine_rows_cached() -> list[dict[str, Any]]:
    global _ADAPTER_ENGINE_ROWS_CACHE
    now = time.time()
    cached_at, cached_rows = _ADAPTER_ENGINE_ROWS_CACHE
    if cached_rows and (now - cached_at) <= min(_ADAPTER_ENGINE_ROWS_CACHE_TTL, _status_ttl()):
        return [dict(row) for row in cached_rows]
    rows = _adapter_engine_rows()
    _ADAPTER_ENGINE_ROWS_CACHE = (now, [dict(row) for row in rows])
    return [dict(row) for row in rows]


def _loading_card(job: dict[str, Any]) -> dict[str, Any]:
    label = str(job.get('label') or 'Model')
    model_id = str(job.get('model_id') or label)
    return {
        'role': 'loaded-model',
        'card_state': 'loading',
        'id': model_id,
        'model_id': model_id,
        'label': label,
        'title': label,
        'path': str(job.get('model_path') or ''),
        'progress': None,
        'progress_detail': 'Loading into GPU…',
        'ejectable': True,
        'component_key': str(job.get('component_key') or ''),
        'component_label': str(job.get('component_label') or ''),
        'component_role': str(job.get('component_role') or ''),
        'active_components': [{
            'component_key': str(job.get('component_key') or ''),
            'component_label': str(job.get('component_label') or ''),
            'component_role': str(job.get('component_role') or ''),
        }] if job.get('component_key') or job.get('component_label') else [],
    }


def _load_job_progress(job: dict[str, Any]) -> dict[str, Any]:
    """Real startup progress when the runtime publishes it, otherwise a plain label."""
    fallback = {'detail': 'Loading into GPU…'}
    runtime_id = str(job.get('runtime_id') or job.get('server_id') or '').strip()
    if runtime_id not in {'vllm', 'transformers', 'freetoken'}:
        return fallback
    from core.runtimes import get_runtime_adapter

    adapter = get_runtime_adapter(runtime_id)
    if adapter is None or not callable(getattr(adapter, 'health', None)):
        return fallback
    health = adapter.health() or {}
    reported = health.get('load_progress')
    if isinstance(reported, dict) and (reported.get('detail') or reported.get('pct') is not None):
        return reported
    return fallback


def _apply_active_loads(payload: dict[str, Any]) -> dict[str, Any]:
    """Show a loading card as soon as a load request is accepted."""
    from core.load_activity import active_model_loads

    jobs = active_model_loads()
    if not jobs:
        return payload
    servers = [dict(row) if isinstance(row, dict) else row for row in (payload.get('servers') or [])]
    by_id = {
        str(row.get('id') or ''): row
        for row in servers
        if isinstance(row, dict)
    }
    for job in jobs:
        sid = str(job.get('server_id') or '')
        if not sid:
            continue
        card = _loading_card(job)
        progress = _load_job_progress(job)
        if progress.get('pct') is not None:
            card['progress'] = progress.get('pct')
        if progress.get('detail'):
            card['progress_detail'] = progress.get('detail')
        row = by_id.get(sid)
        if row is None:
            row = {
                'id': sid,
                'label': str(job.get('label') or sid),
                'status': 'booting',
                'booting': True,
                'running': True,
                'runtime_id': str(job.get('runtime_id') or sid),
                'loaded_models': [],
                'visible_cards': [card],
                'model_id': str(job.get('model_id') or ''),
                'model_path': str(job.get('model_path') or ''),
                'load_progress': progress,
            }
            servers.append(row)
            by_id[sid] = row
            continue
        row['status'] = 'booting'
        row['booting'] = True
        row['running'] = True
        row['loaded_models'] = []
        row['model_id'] = str(job.get('model_id') or row.get('model_id') or '')
        row['model_path'] = str(job.get('model_path') or row.get('model_path') or '')
        row['load_progress'] = progress
        row['visible_cards'] = [card]
    payload['servers'] = servers
    return payload


def _merge_adapter_engine_rows(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach live vLLM / Transformers / FreeToken rows to a status snapshot."""
    merged = dict(payload)
    adapter_rows = _adapter_engine_rows_cached()
    if not adapter_rows:
        return merged
    existing = {
        str(row.get('id') or '')
        for row in (merged.get('servers') or [])
        if isinstance(row, dict)
    }
    extra = [row for row in adapter_rows if str(row.get('id') or '') not in existing]
    merged['servers'] = list(merged.get('servers') or []) + extra
    merged['all_servers'] = list(merged.get('all_servers') or []) + extra
    return _apply_active_loads(merged)


@app.get('/api/servers/profiles')
def server_profiles() -> dict[str, Any]:
    cfg = load_config()
    all_servers = [normalize_server(s) for s in list_servers(cfg)]
    enabled = [s for s in all_servers if s.get('enabled', True)]
    primary_id = enabled[0]['id'] if enabled else (all_servers[0]['id'] if all_servers else '')
    return {
        'success': True,
        'all_servers': all_servers,
        'servers': enabled,
        'primary_server_id': primary_id,
    }


def _status_cache_age_seconds(cached: dict[str, Any] | None) -> float:
    if not isinstance(cached, dict):
        return 1e9
    snapshot_at = float(cached.get('updated_at') or 0.0)
    if not snapshot_at:
        return 1e9
    return max(0.0, time.time() - snapshot_at)


def _mark_status_stale(cached: dict[str, Any]) -> dict[str, Any]:
    payload = _merge_adapter_engine_rows(dict(cached))
    payload['boot_id'] = _BOOT_ID
    payload['stale'] = True
    snapshot_at = float(payload.get('updated_at') or 0.0)
    if snapshot_at:
        payload['stale_age_ms'] = max(0, int((time.time() - snapshot_at) * 1000))
    return payload


def _quick_engine_snapshot() -> dict[str, Any]:
    """Listening engines and their configured models, without GPU or HTTP probes."""
    from core.runtime import get_status_payload

    cfg = load_config()
    enabled = [s for s in list_servers(cfg) if s.get('enabled', True)]
    trace: list[dict[str, Any]] = []
    started = time.time()
    payload = get_status_payload(
        enabled,
        cfg=cfg,
        gpus=[],
        include_external=False,
        allow_stale=False,
        live_probe=False,
        status_trace=trace,
    )
    payload['gpus'] = []
    payload['all_servers'] = [normalize_server(s) for s in list_servers(cfg)]
    payload['external_scan_skipped'] = True
    payload['external_gpu_loads'] = []
    payload['status_trace'] = trace
    payload['status_build_ms'] = max(0, int((time.time() - started) * 1000))
    payload['quick'] = True
    payload['stale'] = True
    payload['boot_id'] = _BOOT_ID
    payload.pop('snapshot_revision', None)
    return _merge_adapter_engine_rows(payload)


def _build_servers_payload(*, include_external: bool, fresh: bool) -> dict[str, Any]:
    from core.runtime import _store_status_payload, _write_engine_status_log

    cfg = load_config()
    enabled = [s for s in list_servers(cfg) if s.get('enabled', True)]
    gpus = get_gpu_devices_payload().get('gpus') or []
    trace: list[dict[str, Any]] = []
    build_started = time.time()
    payload = get_status_payload(
        enabled,
        cfg=cfg,
        gpus=gpus,
        include_external=include_external,
        allow_stale=not fresh,
        fast_external=not fresh,
        status_trace=trace,
    )
    build_ms = max(0, int((time.time() - build_started) * 1000))
    from core.remote_gpu import with_shared_gpus

    payload['gpus'] = with_shared_gpus(gpus)
    payload['all_servers'] = [normalize_server(s) for s in list_servers(cfg)]
    payload['external_scan_skipped'] = not include_external
    payload['status_trace'] = trace
    payload['status_build_ms'] = build_ms
    _write_engine_status_log(trace, build_ms)
    payload = _merge_adapter_engine_rows(payload)
    payload['boot_id'] = _BOOT_ID
    _store_status_payload(payload, include_external=include_external)
    return payload


def _ensure_status_build(*, include_external: bool) -> None:
    """Refresh engine status off the request path so the Engines page can paint."""
    global _status_build_task, _status_build_wants_external
    if include_external:
        _status_build_wants_external = True
    if _status_build_task is not None and not _status_build_task.done():
        return
    want_external = _status_build_wants_external
    _status_build_wants_external = False
    _status_build_task = asyncio.create_task(_run_status_build(want_external))


def _attach_external_scan() -> None:
    """Add external GPU cards onto the latest engine snapshot without blocking it."""
    from core.gpu_processes import get_external_gpu_loads
    from core.runtime import _attach_gpu_other_usage, _cached_status_payload, _store_status_payload

    cached = _cached_status_payload(False)
    if not isinstance(cached, dict):
        return
    cfg = load_config()
    enabled = [s for s in list_servers(cfg) if s.get('enabled', True)]
    payload = dict(cached)
    gpus = payload.get('gpus') if isinstance(payload.get('gpus'), list) else None
    from core.engine_state import console_pipeline_active

    started = time.time()
    if not console_pipeline_active(cfg):
        # Standby still shows GPU truth: external model cards plus app
        # processes, both throttled inside their scanners.
        try:
            payload['external_gpu_loads'] = get_external_gpu_loads(
                servers=enabled,
                gpus=gpus,
                cfg=cfg,
                fast=True,
            )
        except Exception as exc:
            payload['external_scan_error'] = str(exc)[:240]
            payload['external_gpu_loads'] = payload.get('external_gpu_loads') or []
        payload['gpu_models_scan'] = 'done'
        payload['gpu_other_scan'] = 'done'
        payload['external_scan_skipped'] = False
        payload['quick'] = False
        payload['updated_at'] = time.time()
        try:
            _attach_gpu_other_usage(payload, servers=enabled, gpus=gpus)
        except Exception:
            payload['gpu_other_usage'] = payload.get('gpu_other_usage') or {
                'processes': [],
                'total_other_vram_gb': 0.0,
            }
        payload['status_build_ms'] = max(
            int(payload.get('status_build_ms') or 0),
            int((time.time() - started) * 1000),
        )
        payload = _merge_adapter_engine_rows(payload)
        payload['boot_id'] = _BOOT_ID
        _store_status_payload(payload, include_external=True)
        return
    try:
        payload['external_gpu_loads'] = get_external_gpu_loads(
            servers=enabled,
            gpus=gpus,
            cfg=cfg,
            fast=True,
        )
        payload.pop('external_scan_error', None)
    except Exception as exc:
        payload['external_scan_error'] = str(exc)[:240]
        payload['external_gpu_loads'] = payload.get('external_gpu_loads') or []
    # Hand the model result to the page before scanning other GPU processes.
    # Those two searches used to finish together, so the page showed "no
    # models" and then other processes appeared with no loading message.
    payload['gpu_models_scan'] = 'done'
    payload['gpu_other_scan'] = 'pending'
    payload['gpu_other_usage'] = {
        'processes': [],
        'total_other_vram_gb': 0.0,
    }
    payload['external_scan_skipped'] = False
    payload['quick'] = False
    payload['updated_at'] = time.time()
    payload = _merge_adapter_engine_rows(payload)
    payload['boot_id'] = _BOOT_ID
    _store_status_payload(payload, include_external=True)
    try:
        _attach_gpu_other_usage(payload, servers=enabled, gpus=gpus)
    except Exception:
        payload['gpu_other_usage'] = payload.get('gpu_other_usage') or {
            'processes': [],
            'total_other_vram_gb': 0.0,
        }
    payload['gpu_other_scan'] = 'done'
    payload['external_scan_skipped'] = False
    payload['quick'] = False
    payload['updated_at'] = time.time()
    payload['status_build_ms'] = max(
        int(payload.get('status_build_ms') or 0),
        int((time.time() - started) * 1000),
    )
    payload = _merge_adapter_engine_rows(payload)
    payload['boot_id'] = _BOOT_ID
    _store_status_payload(payload, include_external=True)


async def _run_status_build(include_external: bool) -> None:
    global _status_build_wants_external
    try:
        async with _SERVERS_STATUS_LOCK:
            await asyncio.to_thread(_build_servers_payload, include_external=False, fresh=False)
        if include_external or _status_build_wants_external:
            _status_build_wants_external = False
            await asyncio.to_thread(_attach_external_scan)
    except Exception:
        return
    if _status_build_wants_external:
        asyncio.get_running_loop().call_soon(
            lambda: _ensure_status_build(include_external=True),
        )


@app.get('/api/servers')
async def servers_status(
    include_external: bool = Query(default=True),
    fresh: bool = Query(default=False),
) -> dict[str, Any]:
    from core.runtime import _cached_status_payload

    # The Engines page must not wait on nvidia-smi or a full external GPU scan.
    # Return the last snapshot, or a listening-port snapshot, and refresh behind it.
    if not fresh:
        building = _SERVERS_STATUS_LOCK.locked() or (
            _status_build_task is not None and not _status_build_task.done()
        )
        cached = _cached_status_payload(include_external)
        if isinstance(cached, dict) and cached.get('quick'):
            cached = None
        if isinstance(cached, dict) and (building or _status_cache_age_seconds(cached) <= _status_ttl()):
            if building or cached.get('quick'):
                _ensure_status_build(include_external=include_external)
            return _mark_status_stale(cached) if building else _merge_adapter_engine_rows(dict(cached))
        _ensure_status_build(include_external=include_external)
        if isinstance(cached, dict):
            return _mark_status_stale(cached)
        return await asyncio.to_thread(_quick_engine_snapshot)

    async with _SERVERS_STATUS_LOCK:
        return await asyncio.to_thread(_build_servers_payload, include_external=include_external, fresh=True)


@app.get('/api/runtimes')
def runtimes_status() -> dict[str, Any]:
    """Dual-read unified runtime list.

    ``servers[]`` entries are synthesised with ``runtime_id: llama-server``;
    non-llama adapters live in ``runtimes[]``. Read-only — this endpoint never
    rewrites the Engines/stack APIs and never migrates servers[] onto runtimes[].
    """
    from core.runtimes import (
        get_runtime_adapter,
        list_runtime_adapters,
        runtime_process_identity_tokens,
    )

    cfg = load_config()
    merged: list[dict[str, Any]] = []
    for server in list_servers(cfg):
        merged.append({
            'id': str(server.get('id') or ''),
            'kind': 'server',
            'runtime_id': 'llama-server',
            'label': str(server.get('label') or server.get('id') or ''),
            'port': int(server.get('port') or 0),
            'host': str(server.get('host') or '127.0.0.1'),
            'api_url': str(server.get('api_url') or ''),
            'device_policy': str(server.get('gpu_device') or 'auto'),
            'enabled': server.get('enabled', True) is not False,
            # llama-server is a built-in adapter (not in the registry), so it is
            # always "installed".
            'adapter_installed': True,
        })
    for runtime in list_runtimes(cfg):
        runtime_id = str(runtime.get('runtime_id') or '')
        adapter = get_runtime_adapter(runtime_id)
        health = adapter.health() if adapter is not None and callable(getattr(adapter, 'health', None)) else {}
        attribution: dict[str, Any] = {
            'pids': [],
            'vram_by_gpu': {},
            'vram_total_gb': None,
            'vram_source': 'unavailable',
        }
        if health.get('running') is True and int(health.get('port') or runtime.get('port') or 0) > 0:
            try:
                from core.gpu_processes import process_attribution_for_port

                attribution = process_attribution_for_port(
                    int(health.get('port') or runtime.get('port') or 0),
                    str(health.get('host') or runtime.get('host') or '127.0.0.1'),
                )
            except Exception:
                pass
        component_key = f'onevoice.{runtime_id}' if runtime_id else 'onevoice.runtime'
        component_label = str(runtime.get('label') or runtime.get('id') or runtime_id or 'Runtime')
        merged.append({
            'id': str(runtime.get('id') or ''),
            'kind': 'runtime',
            'runtime_id': runtime_id,
            'label': str(runtime.get('label') or runtime.get('id') or ''),
            'port': int(health.get('port') or runtime.get('port') or 0),
            'host': str(health.get('host') or runtime.get('host') or '127.0.0.1'),
            'api_url': str(health.get('api_url') or runtime.get('api_url') or ''),
            'gpu_device': str(runtime.get('gpu_device') or 'auto'),
            'device_policy': str(runtime.get('device_policy') or 'auto'),
            'default_voice': str(runtime.get('default_voice') or ''),
            'default_model': str(runtime.get('default_model') or ''),
            'vram_budget_mb': runtime.get('vram_budget_mb'),
            'allow_cpu_fallback': runtime.get('allow_cpu_fallback'),
            'enabled': runtime.get('enabled', True) is not False,
            'adapter_installed': health.get('installed') is True,
            # STT-specific settings (faster-whisper + whisper.cpp)
            'compute_type': runtime.get('compute_type') or 'auto',
            'language': runtime.get('language') or '',
            'task': runtime.get('task') or 'transcribe',
            'beam_size': runtime.get('beam_size') or 5,
            'vad_filter': runtime.get('vad_filter') is not False,
            'temperature': runtime.get('temperature'),
            'cpu_threads': runtime.get('cpu_threads') or 0,
            'num_workers': runtime.get('num_workers') or 0,
            # Live adapter health (running state, active model, device)
            'running': health.get('running') is True,
            'active_model': health.get('active_model') or '',
            'active_device': health.get('device') or '',
            'active_compute_type': health.get('compute_type') or '',
            'freetoken_settings': runtime.get('freetoken_settings') or {},
            'wsl_distro': health.get('wsl_distro') or '',
            'wsl_python': health.get('wsl_python') or '',
            'component_key': component_key,
            'component_label': component_label,
            'component_role': runtime_id,
            **attribution,
        })
    adapters = [{
        'runtime_id': adapter.runtime_id,
        'modalities': list(adapter.modalities),
        'execution_mode': adapter.execution_mode,
        'process_identity_tokens': list(adapter.process_identity_tokens),
        'openai_routes': list(adapter.openai_routes()),
    } for adapter in list_runtime_adapters()]
    return {
        'success': True,
        'runtimes': merged,
        'adapters': adapters,
        'process_identity_tokens': list(runtime_process_identity_tokens()),
    }


@app.get('/api/gpu/contention')
def gpu_contention() -> dict[str, Any]:
    """Phase 0 scaffold: which Console runtimes / external apps hold GPU memory."""
    from core.runtimes.contention import gpu_contention_report

    return gpu_contention_report(cfg=load_config())


@app.post('/api/gpu/ownership/check')
def gpu_ownership_check(body: GpuOwnershipCheckRequest) -> dict[str, Any]:
    """Cooperative preflight for runtimes that are not launched by the Console."""
    from core.gpu_ownership import inspect_gpu_ownership

    cfg = load_config()
    candidate = {
        'id': str(body.runtime_id or 'external'),
        'runtime_id': str(body.runtime_id or 'external'),
        'gpu_device': body.gpu_device or 'auto',
        'model_id': str(body.model_id or body.model_path or ''),
        'adhoc_model_path': str(body.model_path or ''),
    }
    state = inspect_gpu_ownership(
        candidate,
        cfg=cfg,
        target_server_id=str(body.runtime_id or 'external'),
        model_id=str(body.model_id or body.model_path or ''),
    )
    conflicts = state.get('conflicts') or []
    if conflicts:
        raise HTTPException(
            status_code=409,
            detail={
                'error': 'gpu_ownership_conflict',
                'message': 'The requested GPU is already owned by another runtime.',
                'policy': str((cfg.get('hardware_settings') or {}).get('gpu_ownership_policy') or 'reject'),
                'requested_gpu_indices': state.get('requested_gpu_indices') or [],
                'conflicts': conflicts,
                'retryable': True,
            },
        )
    return {
        'success': True,
        'policy': str((cfg.get('hardware_settings') or {}).get('gpu_ownership_policy') or 'reject'),
        'requested_gpu_indices': state.get('requested_gpu_indices') or [],
        'conflicts': [],
    }


@app.get('/api/gpu/budget')
def gpu_budget() -> dict[str, Any]:
    """GPU VRAM budget, loaded engine count, and performance mode limits."""
    from core.memory_guardrails import gpu_budget_snapshot

    return gpu_budget_snapshot(load_config())


def _require_runtime_adapter(runtime_id: str):
    from core.runtimes import get_runtime_adapter

    adapter = get_runtime_adapter(str(runtime_id or ''))
    if adapter is None:
        raise HTTPException(status_code=404, detail=f'runtime adapter not found: {runtime_id}')
    return adapter


@app.get('/api/components')
def components_hub() -> dict[str, Any]:
    """Engines and runtimes users can install or update (vLLM, Transformers, speech bundles)."""
    from core.components_hub import list_components_payload

    return list_components_payload(refresh_versions=True)


@app.post('/api/components/check-updates')
def components_check_updates() -> dict[str, Any]:
    """Check PyPI and installed engine versions now, then run auto-updates if enabled."""
    from core.components_hub import check_components_now

    return check_components_now()


@app.get('/api/runtimes/{runtime_id}/install')
def runtime_install_status(runtime_id: str) -> dict[str, Any]:
    rid = str(runtime_id or '').strip().lower()
    if rid == 'transformers':
        from core.transformers_runtime_install import install_status

        return {'success': True, 'runtime_id': rid, **install_status()}
    if rid == 'vllm':
        from core.vllm_runtime_install import install_status

        return {'success': True, 'runtime_id': rid, **install_status()}
    if rid == 'freetoken':
        from core.freetoken_runtime_install import install_status

        return {'success': True, 'runtime_id': rid, **install_status()}
    raise HTTPException(status_code=404, detail=f'no on-demand installer for runtime: {runtime_id}')


@app.post('/api/runtimes/{runtime_id}/install')
def runtime_install_start(runtime_id: str, body: RuntimeInstallRequest | None = None) -> dict[str, Any]:
    rid = str(runtime_id or '').strip().lower()
    payload = body or RuntimeInstallRequest()
    if rid == 'transformers':
        from core.transformers_runtime_install import start_install

        result = start_install(torch_variant=payload.torch_variant or 'auto', force=payload.force)
        return {'success': bool(result.get('success')), 'runtime_id': rid, **result}
    if rid == 'vllm':
        from core.vllm_runtime_install import start_install

        result = start_install(backend=payload.backend or 'auto', force=payload.force)
        return {'success': bool(result.get('success')), 'runtime_id': rid, **result}
    if rid == 'freetoken':
        from core.freetoken_runtime_install import start_install

        result = start_install(backend=payload.backend or 'wsl', force=payload.force)
        return {'success': bool(result.get('success')), 'runtime_id': rid, **result}
    raise HTTPException(status_code=404, detail=f'no on-demand installer for runtime: {runtime_id}')


@app.post('/api/runtimes/{runtime_id}/uninstall')
def runtime_uninstall(runtime_id: str) -> dict[str, Any]:
    rid = str(runtime_id or '').strip().lower()
    if rid == 'transformers':
        from core.transformers_runtime_install import uninstall

        result = uninstall()
        return {'success': bool(result.get('success')), 'runtime_id': rid, **result}
    if rid == 'vllm':
        from core.vllm_runtime_install import uninstall

        result = uninstall()
        return {'success': bool(result.get('success')), 'runtime_id': rid, **result}
    if rid == 'freetoken':
        from core.freetoken_runtime_install import uninstall

        result = uninstall()
        return {'success': bool(result.get('success')), 'runtime_id': rid, **result}
    raise HTTPException(status_code=404, detail=f'runtime cannot be removed on demand: {runtime_id}')


@app.get('/api/runtimes/manifests')
def runtime_manifests() -> dict[str, Any]:
    """Aggregate installed runtime plugin manifests + the process-token manifest.

    Registered before the ``/api/runtimes/{runtime_id}`` route so the literal
    path ``manifests`` is not captured by the runtime_id path parameter.
    """
    import json as _json

    from core.runtimes import list_runtime_adapters

    manifests: list[dict[str, Any]] = []
    bundle_root = ROOT / 'runtimes'
    for adapter in list_runtime_adapters():
        runtime_id = str(adapter.runtime_id or '')
        manifest_path = bundle_root / runtime_id / 'manifest.json'
        if manifest_path.is_file():
            try:
                manifests.append({
                    'runtime_id': runtime_id,
                    'manifest': _json.loads(manifest_path.read_text(encoding='utf-8')),
                })
            except (OSError, ValueError):
                pass
    tokens: dict[str, Any] = {}
    tokens_path = bundle_root / 'process-tokens.json'
    if tokens_path.is_file():
        try:
            tokens = _json.loads(tokens_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            tokens = {}
    return {'success': True, 'manifests': manifests, 'process_tokens': tokens}


@app.get('/api/runtimes/{runtime_id}')
def runtime_status(runtime_id: str) -> dict[str, Any]:
    adapter = _require_runtime_adapter(runtime_id)
    health = adapter.health() if callable(getattr(adapter, 'health', None)) else {}
    return {'success': True, 'runtime_id': runtime_id, **health}


@app.get('/api/runtimes/{runtime_id}/voices')
def runtime_voices(runtime_id: str) -> dict[str, Any]:
    adapter = _require_runtime_adapter(runtime_id)
    list_fn = getattr(adapter, 'list_voices', None)
    voices = list_fn() if callable(list_fn) else []
    return {'success': True, 'runtime_id': runtime_id, 'voices': voices}


@app.post('/api/runtimes/{runtime_id}/load')
def runtime_load(runtime_id: str, body: RuntimeLoadRequest) -> dict[str, Any]:
    cfg = load_config()
    _ensure_api_pipeline_armed(cfg)
    adapter = _require_runtime_adapter(runtime_id)
    load_fn = getattr(adapter, 'load', None)
    if not callable(load_fn):
        raise HTTPException(status_code=400, detail='adapter does not support load')
    payload: dict[str, Any] = {'id': body.voice, 'path': body.path}
    gpu_device = _request_gpu_device(body.gpu_device)
    from core.gpu_lock import GpuPlacementRefused, runtime_gpu_choice

    profile_gpu = next(
        (str(row.get('gpu_device') or '') for row in list_runtimes(cfg) if row.get('runtime_id') == runtime_id),
        '',
    )
    try:
        gpu_device = runtime_gpu_choice(
            cfg, requested=gpu_device, configured=profile_gpu, model_path=str(body.path or ''),
        )
    except GpuPlacementRefused as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc
    if gpu_device is not None:
        payload['gpu_device'] = gpu_device
    if body.preset:
        payload['preset'] = body.preset
    if body.load_settings:
        payload['load_settings'] = dict(body.load_settings)
    from core.gpu_ownership import GpuOwnershipConflict, enforce_gpu_ownership

    try:
        enforce_gpu_ownership(
            {
                'id': runtime_id,
                'runtime_id': runtime_id,
                'gpu_device': gpu_device or 'auto',
                'model_id': str(body.voice or body.path or runtime_id),
                'adhoc_model_path': str(body.path or ''),
            },
            cfg=cfg,
            target_server_id=runtime_id,
            model_id=str(body.voice or body.path or runtime_id),
            unload_console_engine=lambda other_id: bool(
                server_unload(other_id).get('success')
            ),
        )
    except GpuOwnershipConflict as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc
    from core.load_activity import track_model_load

    label = Path(str(body.path or body.voice or runtime_id)).name or runtime_id
    with track_model_load(
        runtime_id,
        label=label,
        model_id=str(body.voice or ''),
        model_path=str(body.path or ''),
        runtime_id=runtime_id,
    ):
        result = load_fn(payload)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'load failed')
    result.setdefault('gpu_device', gpu_device or 'auto')
    return {'success': True, 'runtime_id': runtime_id, **result}


@app.post('/api/runtimes/{runtime_id}/unload')
def runtime_unload(runtime_id: str, body: RuntimeUnloadRequest | None = None) -> dict[str, Any]:
    adapter = _require_runtime_adapter(runtime_id)
    unload_fn = getattr(adapter, 'unload', None)
    if not callable(unload_fn):
        raise HTTPException(status_code=400, detail='adapter does not support unload')
    payload: dict[str, Any] = {}
    if body is not None:
        if body.ollama_model:
            payload['ollama_model'] = body.ollama_model
        if body.model_id:
            payload['model_id'] = body.model_id
    if runtime_id == 'ollama':
        return {'success': True, 'runtime_id': runtime_id, **unload_fn(payload or None)}
    if runtime_id == 'faster-whisper':
        result = unload_fn(force=bool(body.force) if body is not None else False)
        if not result.get('success'):
            raise HTTPException(status_code=409, detail=result.get('error') or 'unload refused')
        return {'success': True, 'runtime_id': runtime_id, **result}
    return {'success': True, 'runtime_id': runtime_id, **unload_fn()}


@app.post('/api/runtimes/{runtime_id}/start')
def runtime_start(runtime_id: str) -> dict[str, Any]:
    """Bring up a server-mode runtime process (whisper). CLI runtimes (piper)
    are always ready and report ``started: false`` with no error."""
    adapter = _require_runtime_adapter(runtime_id)
    start_fn = getattr(adapter, 'start', None)
    if not callable(start_fn):
        return {'success': True, 'runtime_id': runtime_id, 'started': False, 'message': 'adapter has no persistent process (CLI mode is always ready)'}
    profile: dict[str, Any] = {}
    for entry in list_runtimes(load_config()):
        if str(entry.get('runtime_id') or '') == runtime_id:
            profile = entry
            break
    result = start_fn(profile)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'start failed')
    return {'success': True, 'runtime_id': runtime_id, 'started': True, **result}


@app.post('/api/runtimes/{runtime_id}/stop')
def runtime_stop(runtime_id: str) -> dict[str, Any]:
    """Stop a server-mode runtime process (whisper). CLI runtimes (piper) have
    no persistent process and report ``stopped: true`` with no error."""
    adapter = _require_runtime_adapter(runtime_id)
    stop_fn = getattr(adapter, 'stop', None)
    if not callable(stop_fn):
        return {'success': True, 'runtime_id': runtime_id, 'stopped': True, 'message': 'adapter has no persistent process'}
    result = stop_fn()
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'stop failed')
    return {'success': True, 'runtime_id': runtime_id, 'stopped': True, **result}


@app.post('/api/runtimes/{runtime_id}/v1/audio/speech')
def runtime_audio_speech(runtime_id: str, body: AudioSpeechRequest) -> Response:
    """Console-proxied OpenAI audio/speech route backed by Piper (CLI)."""
    adapter = _require_runtime_adapter(runtime_id)
    synthesize = getattr(adapter, 'synthesize', None)
    if not callable(synthesize):
        raise HTTPException(status_code=400, detail='adapter does not support speech synthesis')
    text = str(body.input or '').strip()
    if not text:
        raise HTTPException(status_code=400, detail='input text is required')
    result = synthesize(text, voice=body.voice, speed=body.speed)
    if not result.get('success'):
        raise HTTPException(status_code=500, detail=result.get('error') or 'synthesis failed')
    audio = result.get('audio') or b''
    media_type = str(result.get('media_type') or 'audio/wav')
    return Response(
        content=audio,
        media_type=media_type,
        headers={
            'Content-Disposition': 'inline; filename="speech.wav"',
            'X-DFlash-Runtime': runtime_id,
            'X-DFlash-Voice': str(result.get('voice') or ''),
        },
    )


@app.post('/api/runtimes/{runtime_id}/v1/audio/transcriptions')
async def runtime_audio_transcriptions(
    runtime_id: str,
    file: UploadFile = File(...),
    model: str = Form(default='whisper-1'),
    language: str = Form(default=''),
    response_format: str = Form(default='json'),
    prompt: str = Form(default=''),
    temperature: float | None = Form(default=None),
    vad_filter: str = Form(default=''),
    beam_size: int | None = Form(default=None),
) -> Any:
    """Console-proxied OpenAI audio/transcriptions route (whisper-server).

    faster-whisper also takes per-request ``vad_filter``, ``beam_size``,
    ``temperature`` and ``prompt`` (OpenAI's fields where they exist); unset
    fields keep the runtime's settings.
    """
    adapter = _require_runtime_adapter(runtime_id)
    transcribe = getattr(adapter, 'transcribe', None)
    if not callable(transcribe):
        raise HTTPException(status_code=400, detail='adapter does not support transcription')
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail='empty audio file')
    # May load the default model on demand (seconds): keep the event loop free.
    from starlette.concurrency import run_in_threadpool

    extra: dict[str, Any] = {}
    options: dict[str, Any] = {}
    vad_text = vad_filter.strip().lower()
    if vad_text:
        options['vad_filter'] = vad_text not in ('0', 'false', 'no', 'off')
    if beam_size is not None:
        options['beam_size'] = max(1, min(16, int(beam_size)))
    if temperature is not None:
        options['temperature'] = max(0.0, min(2.0, float(temperature)))
    if prompt.strip():
        options['prompt'] = prompt.strip()
    if options:
        import inspect

        if 'options' in inspect.signature(transcribe).parameters:
            extra['options'] = options
    result = await run_in_threadpool(
        transcribe,
        audio,
        filename=file.filename or 'audio.wav',
        language=language,
        response_format=response_format,
        **extra,
    )
    if not result.get('success'):
        raise HTTPException(status_code=500, detail=result.get('error') or 'transcription failed')
    text = str(result.get('text') or '')
    if response_format == 'text':
        return Response(content=text, media_type='text/plain')
    return {'success': True, 'text': text}


@app.get('/api/runtimes/{runtime_id}/logs')
def runtime_logs(
    runtime_id: str,
    lines: int = Query(default=120, ge=1, le=2000),
) -> dict[str, Any]:
    """Tail the per-runtime log file (logs/runtimes/<runtime_id>.log)."""
    cfg = load_config()
    runtime_key = _resolve_runtime_log_id(cfg, runtime_id)
    log_path = _runtime_log_path(runtime_key)
    rows: list[str] = []
    if log_path.is_file():
        try:
            content = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
            rows = content[-int(lines):]
        except OSError:
            rows = []
    return {'success': True, 'runtime_id': runtime_key, 'lines': rows, 'log_file': str(log_path)}


def _runtime_log_path(runtime_id: str) -> Path:
    """Return a runtime log path after the caller has validated its id."""
    return ROOT / 'logs' / 'runtimes' / f'{runtime_id}.log'


def _resolve_runtime_log_id(cfg: dict[str, Any], requested_id: str) -> str:
    """Resolve a runtime id safely without allowing path traversal."""
    requested = str(requested_id or '').strip()
    for entry in list_runtimes(cfg):
        if not isinstance(entry, dict):
            continue
        runtime_id = str(entry.get('runtime_id') or '').strip()
        entry_id = str(entry.get('id') or '').strip()
        if requested and requested in {runtime_id, entry_id}:
            return runtime_id
    raise HTTPException(status_code=404, detail=f'unknown runtime: {requested}')


def _resolve_runtime_log_id_if_known(cfg: dict[str, Any], requested_id: str) -> str:
    """Return a runtime id for compatibility routing, or an empty string."""
    try:
        return _resolve_runtime_log_id(cfg, requested_id)
    except HTTPException as exc:
        if exc.status_code == 404:
            return ''
        raise


@app.delete('/api/runtimes/{runtime_id}/logs')
def clear_runtime_logs(runtime_id: str) -> dict[str, Any]:
    """Clear one validated runtime log file."""
    runtime_key = _resolve_runtime_log_id(load_config(), runtime_id)
    log_path = _runtime_log_path(runtime_key)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text('', encoding='utf-8')
    return {'success': True, 'runtime_id': runtime_key, 'lines': [], 'log_file': str(log_path)}


@app.get('/api/servers/{server_id}/status')
async def server_status(server_id: str) -> dict[str, Any]:
    import asyncio

    from core.runtime import build_server_status

    cfg = load_config()
    stub = _synthetic_engine_stub(cfg, server_id)
    if stub is not None:
        return {'success': True, 'server': stub}
    server = _require_server(cfg, server_id)

    def _build_one() -> dict[str, Any]:
        return {'success': True, 'server': build_server_status(server, cfg=cfg)}

    return await asyncio.to_thread(_build_one)


@app.get('/api/servers/{server_id}/chat-ready')
def server_chat_ready(server_id: str) -> dict[str, Any]:
    from core.chat_ready import assess_server_chat_ready

    cfg = load_config()
    stub = _synthetic_engine_stub(cfg, server_id)
    if stub is not None:
        return {'success': True, 'server_id': server_id, 'ready': False, 'reason': 'not a llama engine row'}
    server = _require_server(cfg, server_id)
    result = assess_server_chat_ready(server, cfg=cfg)
    return {'success': True, 'server_id': server_id, **result}


@app.patch('/api/servers/{server_id}')
def patch_server(server_id: str, body: ServerPatch) -> dict[str, Any]:
    cfg = load_config()
    servers = cfg.get('servers') or []
    found = False
    for idx, entry in enumerate(servers):
        if not isinstance(entry, dict) or str(entry.get('id') or '') != server_id:
            continue
        patch = body.model_dump(exclude_none=True)
        if 'gpu_device' in patch:
            patch['gpu_device'] = _request_gpu_device(patch['gpu_device'])
        if patch.get('parallel_slots') is not None:
            from core.config import normalize_load_settings

            load = normalize_load_settings(entry.get('load_settings'))
            load['parallel_slots'] = int(patch.pop('parallel_slots'))
            patch['load_settings'] = load
        _check_engine_gpu_patch(cfg, entry, patch)
        merged = normalize_server({**entry, **patch, 'id': server_id})
        servers[idx] = merged
        found = True
        break
    if not found:
        raise HTTPException(status_code=404, detail=f'unknown server: {server_id}')
    cfg['servers'] = servers
    _save_config_checked(cfg)
    return {'success': True, 'server': merged}


@app.patch('/api/models/slots')
def patch_model_slots(body: ModelSlotsPatch) -> dict[str, Any]:
    """Save the default parallel slots for one model file.

    The value is the default used whenever that model is loaded; engine profiles
    that point at the same checkpoint are updated too so a reload picks it up.
    """
    from core.config import model_slots_key, normalize_load_settings, normalize_model_slots
    from core.model_stack import resolve_model_stack

    cfg = load_config()
    key = model_slots_key(body.path)
    if not key:
        raise HTTPException(status_code=422, detail='path is required')
    slots = int(body.slots)
    slots_map = normalize_model_slots(cfg.get('model_slots'))
    slots_map[key] = slots
    cfg['model_slots'] = slots_map
    updated: list[str] = []
    for entry in cfg.get('servers') or []:
        if not isinstance(entry, dict):
            continue
        target_path = str(entry.get('target_path') or '').strip()
        if not target_path:
            try:
                stack = resolve_model_stack(entry, cfg=cfg)
            except Exception:
                stack = []
            target = next(
                (row for row in stack if str(row.get('role') or '') == 'target'),
                None,
            )
            target_path = str((target or {}).get('path') or '')
        if not target_path or model_slots_key(target_path) != key:
            continue
        load = normalize_load_settings(entry.get('load_settings'))
        load['parallel_slots'] = slots
        entry['load_settings'] = load
        updated.append(str(entry.get('id') or ''))
    _save_config_checked(cfg)
    invalidate_model_catalog_cache()
    return {
        'success': True,
        'path': body.path,
        'slots': slots,
        'servers': updated,
    }


@app.get('/api/docs/catalog')
def api_docs_catalog() -> dict[str, Any]:
    from core.api_catalog import get_api_catalog

    cfg = load_config()
    port = int(cfg.get('ui_port') or 8900)
    return get_api_catalog(console_base=f'http://127.0.0.1:{port}')


@app.get('/api/endpoints')
def api_endpoints() -> dict[str, Any]:
    from core.api_introspection import list_app_endpoints

    cfg = load_config()
    port = int(cfg.get('ui_port') or 8900)
    return list_app_endpoints(app, console_base=f'http://127.0.0.1:{port}')


@app.get('/api/installed')
def api_installed() -> dict[str, Any]:
    from core.api_introspection import get_installed_payload

    return get_installed_payload(cfg=load_config())


@app.get('/api/console/logs')
def console_logs(
    tail: int = Query(default=200, ge=1, le=5000),
    errors_only: bool = Query(default=False),
    include_engines: bool = Query(default=True),
    include_api_calls: bool = Query(default=True),
) -> dict[str, Any]:
    from core.api_introspection import get_console_logs_payload

    return get_console_logs_payload(
        cfg=load_config(),
        tail=tail,
        errors_only=errors_only,
        include_engines=include_engines,
        include_api_calls=include_api_calls,
    )


class DiagnosticsReportRequest(BaseModel):
    user_note: str = ''
    reproduction: str = ''
    upload_private: bool = False


@app.get('/api/diagnostics/bundle')
def diagnostics_bundle(
    tail: int = Query(default=400, ge=50, le=2000),
    output: str = Query(default='json'),
    user_note: str = Query(default=''),
    reproduction: str = Query(default=''),
) -> Any:
    from core.diagnostics_bundle import build_diagnostics_bundle, bundle_to_text

    bundle = build_diagnostics_bundle(
        cfg=load_config(),
        boot_id=_BOOT_ID,
        boot_at=_BOOT_AT,
        shell_version=str(os.environ.get('DFLASH_CONSOLE_SHELL_VERSION') or '').strip(),
        tail=tail,
        user_note=user_note,
        reproduction=reproduction,
    )
    if str(output or '').lower() in {'text', 'plain'}:
        return Response(content=bundle_to_text(bundle), media_type='text/plain; charset=utf-8')
    return bundle


@app.post('/api/diagnostics/report')
async def diagnostics_report(body: DiagnosticsReportRequest) -> dict[str, Any]:
    import base64
    import urllib.error
    import urllib.request

    from core.diagnostics_bundle import (
        build_diagnostics_bundle,
        bundle_to_text,
        github_issue_prefill,
    )

    cfg = load_config()
    bundle = build_diagnostics_bundle(
        cfg=cfg,
        boot_id=_BOOT_ID,
        boot_at=_BOOT_AT,
        shell_version=str(os.environ.get('DFLASH_CONSOLE_SHELL_VERSION') or '').strip(),
        tail=500,
        user_note=body.user_note,
        reproduction=body.reproduction,
    )
    clipboard_text = bundle_to_text(bundle)
    prefill = github_issue_prefill(bundle)
    github_url = 'https://github.com/ilan4ever/Dflash-Console/issues/new?template=bug_report.yml'

    uploaded = False
    upload_error = ''
    upload_url = str(
        cfg.get('support_upload_url')
        or os.environ.get('DFLASH_SUPPORT_UPLOAD_URL')
        or 'https://onevoiceai.in/wp-json/dflash/v1/report'
    ).strip()
    report_token = str(
        cfg.get('support_report_token')
        or os.environ.get('DFLASH_REPORT_TOKEN')
        or os.environ.get('DFLASH_UPDATE_TOKEN')
        or ''
    ).strip()
    if body.upload_private and upload_url:
        payload = json.dumps({
            'report_id': bundle.get('report_id'),
            'version': APP_VERSION,
            'boot_id': _BOOT_ID,
            'user_note': body.user_note,
            'reproduction': body.reproduction,
            'bundle_text': clipboard_text,
            'bundle_b64': base64.b64encode(clipboard_text.encode('utf-8')).decode('ascii'),
            'ingest_token': report_token,
        }).encode('utf-8')
        headers = {
            'Content-Type': 'application/json',
            'User-Agent': f'DFlash-Console/{APP_VERSION}',
        }
        if report_token:
            headers['X-DFlash-Report-Token'] = report_token
        req = urllib.request.Request(
            upload_url,
            data=payload,
            headers=headers,
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                uploaded = 200 <= int(getattr(resp, 'status', 200) or 200) < 300
        except urllib.error.HTTPError as exc:
            upload_error = f'upload HTTP {exc.code}'
        except Exception as exc:
            upload_error = str(exc)
    elif body.upload_private and not upload_url:
        upload_error = 'Private upload is not configured on this Console install.'

    try:
        from core.support_journal import journal_event

        journal_event(
            'report',
            'bug report prepared',
            report_id=bundle.get('report_id'),
            uploaded=uploaded,
            upload_error=upload_error or '',
        )
    except Exception:
        pass

    return {
        'success': True,
        'report_id': bundle.get('report_id'),
        'clipboard_text': clipboard_text,
        'github_url': github_url,
        'github_prefill': prefill,
        'uploaded': uploaded,
        'upload_error': upload_error,
        'private_upload_configured': bool(upload_url and report_token),
    }


@app.post('/api/servers/{server_id}/listen')
@app.post('/api/servers/{server_id}/engine/start')
def server_listen(server_id: str, request: Request) -> dict[str, Any]:
    from core.config import is_embedding_server
    from core.engine_state import note_engine_started
    from core.server_boot import start_router_listener

    cfg = load_config()
    server = get_server(cfg, server_id)
    if not server:
        # Synthetic Engines rows (vllm / transformers) are not config servers —
        # start the runtime adapter worker instead of 404ing.
        adapter = _hf_engine_adapter(server_id)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f'unknown server: {server_id}')
        start_fn = getattr(adapter, 'start', None)
        if not callable(start_fn):
            raise HTTPException(status_code=400, detail='engine cannot be started')
        result = start_fn(_hf_engine_profile(cfg, str(server_id).strip().lower()))
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error') or 'listen failed')
        _invalidate_status_cache()
        return result
    server = normalize_server(server)
    if is_embedding_server(server):
        started = start_router_listener(server, cfg=cfg)
        if not started.get('success'):
            raise HTTPException(status_code=400, detail=started.get('error') or 'embedding router failed to start')
        note_engine_started(server_id, loaded_by=_request_client_label(request))
        _invalidate_status_cache()
        return {
            **started,
            'deferred': True,
            'loaded': False,
            'message': 'Embedding router ready; loads on the first embed request.',
        }
    from core.runtime import tcp_port_open
    from core.server_boot import adopt_running_engine

    host = str(server.get('host') or '127.0.0.1')
    port = int(server.get('port') or 0)
    if port > 0 and tcp_port_open(host, port):
        adopted = adopt_running_engine(server, cfg=cfg)
        if adopted.get('success'):
            note_engine_started(server_id, loaded_by=_request_client_label(request))
            _invalidate_status_cache()
            return {
                'success': True,
                'already_running': True,
                'adopted': bool(adopted.get('adopted')),
                'port': port,
                'message': 'Engine already listening.',
            }
    result = start_router_listener(server, cfg=cfg)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'listen failed')
    note_engine_started(server_id, loaded_by=_request_client_label(request))
    _invalidate_status_cache()
    return result


def _loaded_per_slot_context(server: dict[str, Any]) -> int:
    """Return the live per-slot context (``n_ctx``) of a loaded engine, or 0."""
    from core.runtime import loaded_per_slot_context

    return loaded_per_slot_context(server)


def _context_capability(server: dict[str, Any], cfg: dict[str, Any]) -> int:
    """Hardest context the model can hold, regardless of slots."""
    from core.model_presets import context_max_for_server

    model_cap = context_max_for_server(server, cfg=cfg)
    declared = max(2048, int(server.get('context_max') or cfg.get('context_max') or model_cap))
    return int(min(declared, model_cap))


def _reject_unservable_context(
    server: dict[str, Any],
    cfg: dict[str, Any],
    required: int | None,
) -> None:
    """Fail fast when the model can never hold the request.

    Without this the request reaches llama-server, which answers with a generic
    ``context length exceeded`` after the prompt was already tokenized.  A 409
    with both numbers lets the calling app decide immediately.
    """
    if not required:
        return
    capability = _context_capability(server, cfg)
    if int(required) <= capability:
        return
    raise HTTPException(
        status_code=409,
        detail={
            'error': 'context_below_minimum',
            'message': (
                f'This model can hold {capability} tokens but the request needs '
                f'{int(required)}.'
            ),
            'required_context': int(required),
            'capability': capability,
            'type': 'invalid_request_error',
        },
    )


def _grow_context_for_chat(
    server_id: str,
    server: dict[str, Any],
    cfg: dict[str, Any],
    required: int,
    *,
    client_label: str = 'DFlash Console',
    component_key: str = '',
    component_label: str = '',
    component_role: str = '',
    optimal_context: int = 0,
) -> dict[str, Any]:
    """Reload a model with the smallest (context, slots) shape that fits.

    The planner prefers fewer parallel slots over a larger total context: a
    32K request served by one 32K slot costs a quarter of the KV memory of the
    same request served by four 32K slots.  Slots are added only when more than
    one client needs the engine at the same time.
    """
    import time

    from core.client_identity import list_active_clients
    from core.config import normalize_load_settings
    from core.context_policy import plan_context
    from core.engine_state import note_engine_loaded
    from core.runtime import build_server_status
    from core.server_boot import reload_server

    load = normalize_load_settings(server.get('load_settings'))
    configured_slots = max(1, int(load.get('parallel_slots') or 1))
    capability = _context_capability(server, cfg)
    current_per_slot = _loaded_per_slot_context(server) or 0
    clients = max(1, len(list_active_clients(server_id)))
    plan = plan_context(
        min_context=required,
        optimal_context=optimal_context,
        clients=clients,
        max_slots=max(1, configured_slots),
        capability=capability,
        current_per_slot=current_per_slot,
        current_slots=configured_slots,
    )
    if plan.rejected:
        _reject_unservable_context(server, cfg, required)
        return build_server_status(server, cfg=cfg)
    if plan.action == 'serve':
        return build_server_status(server, cfg=cfg)

    _persist_server_merge(
        cfg,
        server_id,
        {
            'context_size': int(plan.total),
            # `parallel_slots` is the cap; the policy asks for a shape through
            # `requested_parallel_slots` so the cap is never overwritten.
            'load_settings': {**load, 'requested_parallel_slots': int(plan.slots)},
        },
    )
    updated = _require_server(cfg, server_id)
    result = reload_server(updated, cfg=cfg)
    if not result.get('success'):
        raise HTTPException(
            status_code=503,
            detail={
                'error': 'context_grow_failed',
                'message': str(result.get('error') or 'failed to reload model with larger context'),
                'plan': plan.as_dict(),
            },
        )
    note_engine_loaded(
        server_id,
        loaded_by=client_label,
        component_key=component_key,
        component_label=component_label,
        component_role=component_role,
    )
    _invalidate_status_cache()
    deadline = time.time() + 180.0
    while time.time() < deadline:
        live = build_server_status(updated, cfg=cfg)
        if live.get('status') == 'loaded' and live.get('loaded_models'):
            return live
        if live.get('status') in {'booting', 'running'}:
            time.sleep(2.0)
            continue
        return live
    raise HTTPException(
        status_code=503,
        detail={'error': 'model_not_loaded', 'message': 'reload with larger context did not complete'},
    )


def _configured_per_slot(server: dict[str, Any]) -> int:
    """Per-slot context the server profile is configured for (ctx // parallel)."""
    from core.config import normalize_load_settings

    load = normalize_load_settings(server.get('load_settings'))
    parallel = max(1, int(load.get('parallel_slots') or 1))
    return max(2048, int(server.get('context_size') or 8192)) // parallel


def _audit_load_refusal(server_id: str, request: Request | None, reason: Any) -> None:
    from core.load_audit import record

    who = _request_client_label(request) if request is not None else 'unknown'
    record('load', server_id, who, outcome='refused', detail=str(reason or ''))


def _vram_load_block_detail(check: dict[str, Any]) -> dict[str, Any]:
    from core.load_refusal import build_refusal

    refusal = check.get('refusal') or build_refusal(
        'insufficient_vram', str(check.get('message') or 'insufficient VRAM'), card=None,
    )
    return {
        **refusal,
        'error': 'insufficient_vram',
        'message': str(check.get('message') or 'insufficient VRAM'),
        'unload_first': check.get('unload_first') or [],
        'vram_free_gb': check.get('vram_free_gb'),
        'gpu_required_gb': check.get('gpu_required_gb') or check.get('estimated_gb'),
        'level': check.get('level'),
    }


def _merge_server_entry(server: dict[str, Any], entry: dict[str, Any]) -> None:
    """Refresh a mutable server dict without rebinding the caller's reference."""
    server.clear()
    server.update(entry)


def _ensure_server_ready_for_chat(
    server_id: str,
    server: dict[str, Any],
    cfg: dict[str, Any],
    *,
    client_label: str = 'DFlash Console',
    component_key: str = '',
    component_label: str = '',
    component_role: str = '',
    required_context: int | None = None,
    optimal_context: int = 0,
) -> dict[str, Any]:
    """JIT-load configured checkpoint when chat arrives.

    Requires the user to turn the engine on in the Console UI first. Implements
    context auto-grow when a request needs more per-slot context than the loaded
    model provides.
    """
    import time

    from core.context_maintenance import note_engine_active

    note_engine_active(server_id, component_key or client_label)

    from core.chat_ready import (
        assess_server_chat_ready,
        chat_ready_http_error_detail,
        ensure_engine_listener_for_chat,
    )
    from core.config import get_server, load_config, normalize_server
    from core.engine_state import note_engine_active_client, note_engine_loaded
    from core.memory_guardrails import assess_load
    from core.runtime import build_server_status

    started = ensure_engine_listener_for_chat(server, cfg=cfg)
    if not started.get('success') and str(started.get('reason') or '') == 'engine_off':
        raise HTTPException(status_code=503, detail=chat_ready_http_error_detail(started))
    if not started.get('success') and str(started.get('error') or '') == 'dflash_stack_repair_required':
        raise HTTPException(status_code=409, detail=started)
    cfg = load_config()
    _merge_server_entry(server, normalize_server(get_server(cfg, server_id) or server))
    rebound_port = int(started.get('port') or 0)
    if started.get('reason') == 'rebound' or started.get('previous_port'):
        if rebound_port > 0:
            host = str(server.get('host') or '127.0.0.1').strip() or '127.0.0.1'
            server['port'] = rebound_port
            server['api_url'] = str(
                started.get('api_url') or f'http://{host}:{rebound_port}/v1'
            )
    gate = assess_server_chat_ready(server, cfg=cfg, require_checkpoint=False)
    if not gate.get('ready'):
        if not started.get('success') and str(gate.get('reason') or '') == 'engine_stopped':
            raise HTTPException(
                status_code=503,
                detail={
                    'error': {
                        'message': str(
                            started.get('error')
                            or gate.get('message')
                            or 'Engine listener could not be started.',
                        ),
                        'type': 'unavailable_error',
                        'code': 503,
                        'reason': 'engine_start_failed',
                    }
                },
            )
        raise HTTPException(status_code=503, detail=chat_ready_http_error_detail(gate))

    def _wait_until_loaded(*, timeout_seconds: float = 180.0) -> dict[str, Any]:
        """Wait for the runtime to expose the checkpoint as actually loaded.

        A listening router is not sufficient for chat.  In particular, do not
        return a running/stopped status with an empty model list: the caller
        would then forward the request and llama-server would answer with the
        misleading 400 ``model is not loaded`` response.
        """
        from core.runtime import probe_runtime_state

        def _not_ready(status: dict[str, Any], *, reason: str, message: str) -> HTTPException:
            return HTTPException(
                status_code=503,
                detail={
                    'error': 'model_not_loaded',
                    'message': message,
                    'type': 'unavailable_error',
                    'code': 503,
                    'reason': reason,
                    'retryable': True,
                    'status': status.get('status'),
                    'model_id': status.get('model_id') or server.get('model_id'),
                    'loaded_models': status.get('loaded_models') or [],
                },
            )

        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            live_status = build_server_status(server, cfg=cfg)
            loaded_now, loading_now, _router_now, _progress_now, _fetch_ok = probe_runtime_state(
                str(server.get('api_url') or '')
            )
            if loaded_now:
                return {
                    **live_status,
                    'status': 'loaded',
                    'loaded_models': loaded_now,
                    'active_model_id': loaded_now[0],
                    'ready_for_chat': True,
                }
            if live_status.get('status') in {'stopped', 'offline', 'failed', 'error'}:
                raise _not_ready(
                    live_status,
                    reason='model_load_failed',
                    message='Model loading stopped before the checkpoint became ready; retry chat shortly.',
                )
            if loading_now or live_status.get('status') in {'booting', 'running'}:
                time.sleep(2.0)
                continue
            raise _not_ready(
                live_status,
                reason='model_not_loaded',
                message='Model is not ready for chat; retry shortly while the engine recovers.',
            )
        live_status = build_server_status(server, cfg=cfg)
        loaded_now, _loading_now, _router_now, _progress_now, _fetch_ok = probe_runtime_state(
            str(server.get('api_url') or '')
        )
        if loaded_now:
            return {
                **live_status,
                'status': 'loaded',
                'loaded_models': loaded_now,
                'active_model_id': loaded_now[0],
                'ready_for_chat': True,
            }
        raise _not_ready(
            live_status,
            reason='model_load_timeout',
            message='Checkpoint load did not complete before the readiness timeout; retry chat shortly.',
        )

    from core.inference_stats import is_proxy_generating

    def _status_as_loaded(status: dict[str, Any]) -> dict[str, Any]:
        if status.get('status') != 'loaded':
            status = {**status, 'status': 'loaded'}
        return status

    # Already-loaded engines answer /v1/models in a fraction of a second.
    # The full status build checks GPU, logs, and the Windows process list,
    # which was adding many seconds in front of every chat.
    host = str(server.get('host') or '127.0.0.1').strip() or '127.0.0.1'
    port = int(server.get('port') or 0)
    api_url = str(server.get('api_url') or '').strip()
    if port > 0 and tcp_port_open(host, port):
        if not api_url:
            api_url = f'http://{host}:{port}/v1'
        from core.runtime import probe_runtime_state

        loaded_now, _loading_now, _router_now, _progress_now, _fetch_ok = probe_runtime_state(api_url)
        if loaded_now:
            needs_grow = False
            if required_context and cfg.get('context_auto_grow') is not False:
                loaded_ctx = _loaded_per_slot_context(server) or _configured_per_slot(server)
                if loaded_ctx and int(required_context) > int(loaded_ctx):
                    needs_grow = True
            if not needs_grow:
                note_engine_active_client(
                    server_id,
                    client_label=client_label,
                    component_key=component_key,
                    component_label=component_label,
                    component_role=component_role,
                )
                return {
                    **server,
                    'running': True,
                    'status': 'loaded',
                    'booting': False,
                    'load_progress': None,
                    'loaded_models': loaded_now,
                    'active_model_id': loaded_now[0],
                    'ready_for_chat': True,
                }

    live = build_server_status(server, cfg=cfg)

    # Another chat is already mid-flight on this engine: never JIT-load (that
    # path raises model_already_loaded_elsewhere / stack-repair 409s and can
    # stop_server under DFlash draft profiles). Share it only after the
    # runtime confirms that a checkpoint is actually loaded. The old fallback
    # synthesized a loaded model from config when the probe was empty, which
    # let llama-server return HTTP 400 ``model is not loaded`` during stale
    # inference/load transitions.
    if is_proxy_generating(server_id):
        from core.runtime import probe_runtime_state

        loaded_now, loading_now, _router_now, _progress_now, _fetch_ok = probe_runtime_state(
            str(server.get('api_url') or '')
        )
        if loaded_now:
            live = {
                **live,
                'status': 'loaded',
                'loaded_models': loaded_now,
                'active_model_id': loaded_now[0],
                'ready_for_chat': True,
            }
        elif loading_now or live.get('status') == 'booting':
            return _wait_until_loaded()
        else:
            raise HTTPException(
                status_code=503,
                detail={
                    'error': 'model_not_loaded',
                    'message': 'A chat is marked active, but the checkpoint is not ready; retry shortly.',
                    'type': 'unavailable_error',
                    'code': 503,
                    'reason': 'model_not_loaded',
                    'retryable': True,
                    'status': live.get('status'),
                    'model_id': live.get('model_id') or server.get('model_id'),
                    'loaded_models': [],
                },
            )
        live = _status_as_loaded(live)
        if required_context and cfg.get('context_auto_grow') is not False:
            loaded_ctx = _loaded_per_slot_context(server)
            if loaded_ctx and required_context > loaded_ctx:
                # Growing reloads the engine — wait until the active turn ends.
                deadline = time.time() + 180.0
                while time.time() < deadline and is_proxy_generating(server_id):
                    time.sleep(0.05)
                if not is_proxy_generating(server_id):
                    return _ensure_server_ready_for_chat(
                        server_id,
                        server,
                        cfg,
                        client_label=client_label,
                        component_key=component_key,
                        component_label=component_label,
                        component_role=component_role,
                        required_context=required_context,
                        optimal_context=optimal_context,
                    )
                # Still busy after wait: serve with current context rather than 409.
        note_engine_active_client(
            server_id,
            client_label=client_label,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        )
        return live

    if live.get('loaded_models'):
        from core.runtime import probe_runtime_state

        loaded_now, _loading_now, _router_now, _progress_now, _fetch_ok = probe_runtime_state(
            str(server.get('api_url') or '')
        )
        if loaded_now:
            live = {
                **live,
                'status': 'loaded',
                'loaded_models': loaded_now,
                'active_model_id': loaded_now[0],
                'ready_for_chat': True,
            }
        else:
            live = {**live, 'loaded_models': [], 'active_model_id': '', 'ready_for_chat': False}
    if live.get('loaded_models'):
        live = _status_as_loaded(live)
        # Already loaded.  Auto-grow if this request needs more context than
        # the loaded model provides; otherwise share the model as-is.
        if required_context and cfg.get('context_auto_grow') is not False:
            loaded_ctx = _loaded_per_slot_context(server)
            if loaded_ctx and required_context > loaded_ctx:
                return _grow_context_for_chat(
                    server_id,
                    server,
                    cfg,
                    required_context,
                    client_label=client_label,
                    component_key=component_key,
                    component_label=component_label,
                    component_role=component_role,
                    optimal_context=optimal_context,
                )
        note_engine_active_client(
            server_id,
            client_label=client_label,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        )
        return live

    # Probe can return empty loaded_models while llama is busy serving another
    # client. Retry briefly before treating the engine as idle for JIT load.
    host = str(server.get('host') or '127.0.0.1').strip() or '127.0.0.1'
    port = int(server.get('port') or 0)
    if port > 0 and tcp_port_open(host, port):
        for _ in range(6):
            time.sleep(0.05)
            live = build_server_status(server, cfg=cfg)
            if live.get('loaded_models') or is_proxy_generating(server_id):
                break
        if is_proxy_generating(server_id) and not live.get('loaded_models'):
            from core.runtime import probe_runtime_state

            loaded_now, loading_now, _router_now, _progress_now, _fetch_ok = probe_runtime_state(
                str(server.get('api_url') or '')
            )
            if loaded_now:
                live = {
                    **live,
                    'status': 'loaded',
                    'loaded_models': loaded_now,
                    'active_model_id': loaded_now[0],
                    'ready_for_chat': True,
                }
            elif loading_now or live.get('status') == 'booting':
                return _wait_until_loaded()
            else:
                raise HTTPException(
                    status_code=503,
                    detail={
                        'error': 'model_not_loaded',
                        'message': 'A chat is marked active, but the checkpoint is not ready; retry shortly.',
                        'type': 'unavailable_error',
                        'code': 503,
                        'reason': 'model_not_loaded',
                        'retryable': True,
                        'status': live.get('status'),
                        'model_id': live.get('model_id') or server.get('model_id'),
                        'loaded_models': [],
                    },
                )
        if live.get('loaded_models'):
            from core.runtime import probe_runtime_state

            loaded_now, _loading_now, _router_now, _progress_now, _fetch_ok = probe_runtime_state(
                str(server.get('api_url') or '')
            )
            if loaded_now:
                live = {
                    **live,
                    'status': 'loaded',
                    'loaded_models': loaded_now,
                    'active_model_id': loaded_now[0],
                    'ready_for_chat': True,
                }
                live = _status_as_loaded(live)
                note_engine_active_client(
                    server_id,
                    client_label=client_label,
                    component_key=component_key,
                    component_label=component_label,
                    component_role=component_role,
                )
                return live
            live = {**live, 'loaded_models': [], 'active_model_id': '', 'ready_for_chat': False}

    if live.get('status') == 'booting':
        return _wait_until_loaded()

    # Not loaded (or the router is up without a loaded checkpoint).  If this
    # request needs more context than the configured per-slot context, grow it
    # now so the JIT load (or router restart) uses the larger size.
    if required_context and cfg.get('context_auto_grow') is not False:
        configured_per_slot = _configured_per_slot(server)
        if live.get('loaded_models') and configured_per_slot and required_context > configured_per_slot:
            return _grow_context_for_chat(
                server_id,
                server,
                cfg,
                required_context,
                client_label=client_label,
                component_key=component_key,
                component_label=component_label,
                component_role=component_role,
                optimal_context=optimal_context,
            )

    _auto_stop_other_servers(cfg, server_id)
    cfg = load_config()
    _merge_server_entry(server, normalize_server(get_server(cfg, server_id) or server))

    from core.server_boot import duplicate_load_detail, find_target_loaded_elsewhere

    elsewhere = find_target_loaded_elsewhere(server, cfg=cfg, exclude_server_id=server_id)
    if elsewhere:
        other_id = str(elsewhere.get('server_id') or '').strip()
        other_entry = normalize_server(get_server(cfg, other_id) or {}) if other_id else {}
        if other_id and other_entry:
            other_live = build_server_status(other_entry, cfg=cfg)
            if other_live.get('loaded_models'):
                server.update({
                    'port': other_entry.get('port'),
                    'host': other_entry.get('host'),
                    'api_url': other_entry.get('api_url'),
                })
                note_engine_active_client(
                    other_id,
                    client_label=client_label,
                    component_key=component_key,
                    component_label=component_label,
                    component_role=component_role,
                )
                return other_live
        raise HTTPException(status_code=409, detail=duplicate_load_detail(elsewhere))

    check = assess_load(server, cfg=cfg)
    if check.get('level') == 'block':
        raise HTTPException(status_code=409, detail=_vram_load_block_detail(check))

    result = load_server_checkpoint(server, cfg=cfg)
    if not result.get('success'):
        if str(result.get('error') or '') == 'dflash_stack_repair_required' or result.get('repair'):
            raise HTTPException(status_code=409, detail=result)
        if result.get('already_loaded_elsewhere'):
            raise HTTPException(status_code=409, detail=duplicate_load_detail(result))
        raise HTTPException(
            status_code=503,
            detail={
                'error': 'model_load_failed',
                'message': str(result.get('error') or 'model load failed'),
                'type': 'unavailable_error',
                'code': 503,
                'reason': 'model_load_failed',
                'retryable': True,
                'status': live.get('status'),
                'model_id': live.get('model_id'),
            },
        )

    note_engine_loaded(
        server_id,
        loaded_by=client_label,
        component_key=component_key,
        component_label=component_label,
        component_role=component_role,
    )
    _invalidate_status_cache()
    return _wait_until_loaded()


def _auto_stop_other_servers(cfg: dict[str, Any], target_server_id: str) -> list[str]:
    """When ``runtime_stop_others_on_load`` is enabled, unload other running
    Console engines first so the target can load without VRAM contention.

    Only acts on a ``stop-others`` GPU-contention recommendation and only on
    Console-owned (llama) servers — never embedding engines, never external
    apps. Returns the ids that were unloaded.
    """
    from core.gpu_policy import should_stop_others_on_load

    if str((cfg.get('hardware_settings') or {}).get('gpu_ownership_policy') or 'reject').strip().lower() != 'auto_switch':
        return []
    if not should_stop_others_on_load(cfg):
        return []
    from core.config import get_server, is_embedding_server, normalize_server
    from core.shared_card import is_shared

    if is_shared(get_server(cfg, target_server_id)):
        return []  # a shared-card model never stops another engine
    from core.runtimes.contention import gpu_contention_report

    try:
        report = gpu_contention_report(cfg=cfg)
    except Exception:
        return []
    if report.get('recommendation') != 'stop-others':
        return []
    stopped: list[str] = []
    for row in report.get('console_runtimes') or []:
        other_id = str(row.get('id') or '')
        if not other_id or other_id == target_server_id:
            continue
        if not row.get('loaded_models'):
            continue
        server = get_server(cfg, other_id)
        if not server:
            continue
        server = normalize_server(server)
        if is_embedding_server(server):
            continue
        try:
            result = server_unload(other_id)
        except HTTPException:
            continue
        if result.get('success'):
            stopped.append(other_id)
    return stopped


@app.get('/api/servers/{server_id}/load-plan')
def server_load_plan(
    server_id: str,
    model_path: str = Query(default=''),
    model_id: str = Query(default=''),
    gpu_device: str | None = Query(default=None),
) -> dict[str, Any]:
    from core.memory_guardrails import assess_load
    from core.server_boot import (
        checkpoint_already_loaded,
        duplicate_load_detail,
        find_target_loaded_elsewhere,
        validate_dflash_stack,
    )

    cfg = load_config()
    server = _require_server(cfg, server_id)
    candidate = dict(server)
    requested_gpu = _request_gpu_device(gpu_device)
    if requested_gpu is not None:
        from core.gpu_lock import lock_refusal, path_size_gb, reserved_refusal, server_model_size_gb

        refusal = lock_refusal(server, requested_gpu)
        if not refusal and requested_gpu != 'auto':
            size = path_size_gb(model_path) if model_path.strip() else server_model_size_gb(server, cfg)
            refusal = reserved_refusal(
                cfg.get('hardware_settings'), requested_gpu, size, server, model_path=model_path,
            )
        if refusal:
            return {'success': True, 'server_id': server_id, 'level': 'block', **refusal}
        candidate['gpu_device'] = requested_gpu
    if model_path.strip():
        candidate['adhoc_model_path'] = model_path.strip()
    if model_id.strip():
        candidate['model_id'] = model_id.strip()
    stack_check = validate_dflash_stack(
        candidate,
        cfg=cfg,
        model_path=model_path.strip() or None,
    )
    if not stack_check.get('valid'):
        return {
            'success': False,
            'level': 'repair_required',
            **stack_check,
        }
    already = checkpoint_already_loaded(
        candidate,
        cfg=cfg,
        model_path=model_path.strip() or None,
        model_id=model_id.strip() or None,
    )
    if already:
        model_name = str(already.get('model') or candidate.get('label') or 'Model')
        return {
            'success': True,
            'server_id': server_id,
            'level': 'already_loaded',
            'already_loaded': True,
            'message': f'{model_name} is already loaded on this engine.',
            'model': already.get('model'),
            'port': already.get('port'),
        }
    elsewhere = find_target_loaded_elsewhere(
        candidate,
        cfg=cfg,
        model_path=model_path.strip() or None,
        exclude_server_id=server_id,
    )
    if elsewhere:
        detail = duplicate_load_detail(elsewhere)
        return {
            'success': True,
            'server_id': server_id,
            'level': 'already_loaded',
            'already_loaded': True,
            'already_loaded_elsewhere': True,
            'message': detail['message'],
            **detail,
        }
    from core import shared_card

    if shared_card.is_shared(candidate):
        refusal = shared_card.server_refusal(candidate, cfg)
        if refusal:
            return {'success': True, 'server_id': server_id, 'level': 'block', **refusal}
        return {'success': True, 'server_id': server_id, **assess_load(candidate, cfg=cfg)}
    from core.gpu_ownership import inspect_gpu_ownership

    ownership = inspect_gpu_ownership(
        candidate,
        cfg=cfg,
        target_server_id=server_id,
        model_id=model_id.strip(),
    )
    ownership_policy = str((cfg.get('hardware_settings') or {}).get('gpu_ownership_policy') or 'reject').strip().lower()
    unresolved = [
        row for row in (ownership.get('conflicts') or [])
        if ownership_policy != 'auto_switch' or row.get('owner_type') != 'console'
    ]
    ownership['unresolved_conflicts'] = unresolved
    if unresolved:
        return {
            'success': True,
            'server_id': server_id,
            'level': 'gpu_ownership_conflict',
            'message': 'The requested GPU is already owned by another runtime.',
            'ownership': ownership,
        }
    return {
        'success': True,
        'server_id': server_id,
        **assess_load(candidate, cfg=cfg),
    }


@app.post('/api/servers/{server_id}/load')
def server_load(server_id: str, request: Request, body: ServerLoadRequest | None = None) -> dict[str, Any]:
    from core.client_identity import request_component_identity
    from core.engine_state import note_engine_loaded
    from core.memory_guardrails import assess_load
    from core.server_boot import (
        checkpoint_already_loaded,
        duplicate_load_detail,
        find_target_loaded_elsewhere,
        validate_dflash_stack,
    )

    cfg = load_config()
    component = request_component_identity(request)
    component_kwargs = {
        'component_key': str(component.get('component_key') or ''),
        'component_label': str(component.get('component_label') or ''),
        'component_role': str(component.get('component_role') or ''),
    }
    server = _require_server(cfg, server_id)
    _arm_server_engine_for_api(server_id, cfg)
    model_path = None
    model_id = None
    if body:
        patch = body.model_dump(exclude_none=True)
        model_path = patch.pop('model_path', None)
        model_id = patch.pop('model_id', None)
        if 'gpu_device' in patch:
            patch['gpu_device'] = _request_gpu_device(patch['gpu_device'])
        if patch:
            server = _persist_server_merge(cfg, server_id, patch)
    if model_path:
        server = {**server, 'adhoc_model_path': model_path}
    stack_check = validate_dflash_stack(
        server,
        cfg=cfg,
        model_path=model_path,
    )
    if not stack_check.get('valid'):
        raise HTTPException(status_code=409, detail=stack_check)
    already = checkpoint_already_loaded(server, cfg=cfg, model_path=model_path, model_id=model_id)
    if already:
        note_engine_loaded(
            server_id,
            loaded_by=_request_client_label(request),
            **component_kwargs,
        )
        _invalidate_status_cache()
        return already
    from core.gpu_ownership import GpuOwnershipConflict, enforce_gpu_ownership

    try:
        ownership = enforce_gpu_ownership(
            server,
            cfg=cfg,
            target_server_id=server_id,
            model_id=str(model_id or model_path or ''),
            unload_console_engine=lambda other_id: bool(
                server_unload(other_id).get('success')
            ),
        )
    except GpuOwnershipConflict as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc
    if _auto_stop_other_servers(cfg, server_id):
        _invalidate_status_cache()
        cfg = load_config()
        server = _require_server(cfg, server_id)
        if model_path:
            server = {**server, 'adhoc_model_path': model_path}
    # Single VRAM assess here; elsewhere/duplicate checks run inside
    # load_server_checkpoint under the load lock (avoid a second full scan).
    check = assess_load(server, cfg=cfg)
    if check.get('level') == 'block':
        _audit_load_refusal(server_id, request, check.get('message'))
        raise HTTPException(status_code=409, detail=_vram_load_block_detail(check))
    result = load_server_checkpoint(
        server,
        cfg=cfg,
        model_path=model_path,
        model_id=model_id,
        skip_memory_check=True,
    )
    if not result.get('success'):
        _audit_load_refusal(server_id, request, result.get('message') or result.get('error'))
        if result.get('already_loaded_elsewhere'):
            raise HTTPException(status_code=409, detail=duplicate_load_detail(result))
        raise HTTPException(
            status_code=409 if result.get('repair') or result.get('error_code') == 'gpu_ownership_conflict' else 400,
            detail=result,
        )
    note_engine_loaded(
        server_id,
        loaded_by=_request_client_label(request),
        **component_kwargs,
    )
    _invalidate_status_cache()
    if check.get('level') == 'warn' and check.get('message'):
        result['memory_warning'] = check['message']
    result.setdefault('gpu_device', str(server.get('gpu_device') or 'auto'))
    result.setdefault('gpu_ownership', ownership)
    return result


@app.get('/api/servers/{server_id}/inference-stats')
def server_inference_stats(server_id: str) -> dict[str, Any]:
    from core.inference_stats import fetch_inference_stats
    from core.runtime import _SERVER_STATUS_CACHE

    cfg = load_config()
    if _synthetic_engine_stub(cfg, server_id) is not None:
        return {'success': True, 'server_id': server_id, 'status': 'runtime', 'inference_stats': {}}
    server = _require_server(cfg, server_id)
    if is_embedding_server(server):
        # A router embedding engine autoloads its model to answer /slots, so a
        # token-stats poll would defeat idle unload. Embeddings have no chat
        # token counters anyway.
        return {
            'success': True,
            'server_id': server_id,
            'status': 'embedding',
            'inference_stats': {},
        }
    cached = _SERVER_STATUS_CACHE.get(server_id) or {}
    # A router listener is deliberately allowed to exist without a checkpoint.
    # Never probe /slots for that idle state: some llama-server/router builds
    # interpret a model-qualified slots request as a request to materialize the
    # preset. Status refresh must remain read-only and must not consume VRAM.
    if not cached.get('loaded_models') and not cached.get('active_model_id'):
        stats = fetch_inference_stats('', server_id=server_id)
        return {
            'success': True,
            'server_id': server_id,
            'status': str(cached.get('status') or 'running'),
            'inference_stats': stats,
        }
    # Hit /slots directly only after the status cache confirms a loaded model.
    # Never route through build_server_status — that path returns a frozen cache
    # while proxy inference is active.
    stats = fetch_inference_stats(
        str(server.get('api_url') or ''),
        server_id=server_id,
        model_id=str(
            cached.get('active_model_id')
            or server.get('model_id')
            or '',
        ),
    )
    status_label = str(cached.get('status') or ('loaded' if cached.get('loaded_models') else 'unknown'))
    return {
        'success': True,
        'server_id': server_id,
        'status': status_label,
        'inference_stats': stats,
    }


async def _abort_upstream_when_client_disconnects(
    request: Request,
    *,
    server_id: str,
    api_url: str,
    model_id: str,
) -> None:
    """While a blocking proxy waits on llama, cancel upstream if the client goes away."""
    from core.chat_proxy import cancel_active_upstream_streams
    from core.inference_stats import abort_llama_processing_slots

    sid = str(server_id or '').strip()
    while True:
        if await request.is_disconnected():
            if sid:
                cancel_active_upstream_streams(sid)
                abort_llama_processing_slots(api_url, model_id=model_id)
            return
        await asyncio.sleep(0.05)


@app.post('/api/servers/{server_id}/cancel-inference')
def cancel_server_inference(server_id: str) -> dict[str, Any]:
    """Immediately abort all Console→llama chat streams for this engine."""
    from core.chat_proxy import cancel_active_upstream_streams
    from core.inference_stats import abort_llama_processing_slots, fetch_inference_stats, is_proxy_generating, mark_inference_end

    cfg = load_config()
    server = _require_server(cfg, server_id)
    closed = cancel_active_upstream_streams(server_id)
    from core.runtime import _SERVER_STATUS_CACHE

    cached = _SERVER_STATUS_CACHE.get(server_id) or {}
    model_id = str(
        cached.get('active_model_id')
        or server.get('model_id')
        or '',
    ).strip()
    api_url = str(server.get('api_url') or '')
    stats = fetch_inference_stats(api_url, server_id=server_id, model_id=model_id)
    still_generating = bool(stats.get('generating')) or any(
        row.get('generating') for row in (stats.get('slots') or []) if isinstance(row, dict)
    )
    erased_slots = 0
    if still_generating or closed <= 0:
        erased_slots = abort_llama_processing_slots(api_url, model_id=model_id)
    for _ in range(32):
        if not is_proxy_generating(server_id):
            break
        mark_inference_end(server_id)
    from core.client_identity import clear_active_clients

    clear_active_clients(server_id)
    return {
        'success': True,
        'server_id': server_id,
        'closed_streams': closed,
        'erased_slots': erased_slots,
    }


@app.post('/api/servers/{server_id}/v1/chat/completions')
async def proxy_chat_completions(server_id: str, request: Request):
    import asyncio
    import json
    import urllib.error

    _chat_gate = None
    _chat_gate_held = False

    from core.chat_proxy import (
        apply_reasoning_policy,
        chat_upstream_read_timeout,
        empty_completion_guard,
        estimate_request_context,
        extract_stream_completion_stats,
        is_reasoning_only_chunk,
        open_upstream_chat_stream,
        resolve_disable_reasoning_for_chat,
        sse_had_content_delta,
        sse_stream_complete,
        sse_stream_error_chunk,
        SSE_KEEPALIVE_COMMENT,
        upstream_chat_completion,
        wants_stream,
    )
    from core.client_identity import LABEL_UNKNOWN_API, request_component_identity
    from core.inference_stats import mark_inference_end, mark_inference_start, note_completion_stats
    from core.local_models import model_has_reasoning
    from core.runtime import api_base_url, build_server_status

    cfg = load_config()
    client_label = _request_client_label(request)
    request_component = request_component_identity(request)
    component_key = str(request_component.get('component_key') or '').strip()
    component_role = str(request_component.get('component_role') or '').strip()
    component_label = str(request_component.get('component_label') or '').strip()
    adapter_id = str(server_id or '').strip().lower()
    if adapter_id in {'vllm', 'transformers', 'freetoken'}:
        from core.engine_state import note_engine_active_client

        note_engine_active_client(
            adapter_id,
            client_label=client_label,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        )
        adapter = _require_runtime_adapter(adapter_id)
        health = adapter.health() if callable(getattr(adapter, 'health', None)) else {}
        if not health.get('running') or not health.get('api_url'):
            raise HTTPException(
                status_code=400,
                detail=f'{adapter_id} is not running. Load a model on the Models tab first.',
            )
        from pathlib import Path as _Path

        model_path = str(health.get('active_model') or '')
        model_name = _Path(model_path).name if model_path else ''
        # vLLM on WSL registers a Linux path. Sending the Windows path, or
        # the short name "teleocr", makes it answer that the model does not exist.
        served_id = str(health.get('served_model_id') or '').strip() or model_name
        server = {
            'id': adapter_id,
            'api_url': str(health.get('api_url') or ''),
            'host': str(health.get('host') or '127.0.0.1'),
            'port': int(health.get('port') or 0),
            'model_id': served_id,
            'engine_on': True,
        }
        live = {
            'status': 'loaded',
            'active_model_id': served_id,
            'loaded_models': [served_id] if served_id else [],
        }
        raw = await request.body()
        try:
            body_json = json.loads(raw.decode('utf-8', errors='replace'))
        except Exception:
            body_json = None
        required_context = 0
    else:
        server = _require_server(cfg, server_id)
        _arm_server_engine_for_api(server_id, cfg)
        cfg = load_config()
        server = _require_server(cfg, server_id)
        raw = await request.body()
        try:
            body_json = json.loads(raw.decode('utf-8', errors='replace'))
        except Exception:
            body_json = None
        if isinstance(body_json, dict):
            from core.chat_vision import (
                chat_messages_contain_images,
                ensure_vision_ready_for_chat,
                normalize_multimodal_chat_body,
            )

            if chat_messages_contain_images(body_json):
                body_json, changed = normalize_multimodal_chat_body(body_json)
                if changed:
                    raw = json.dumps(body_json).encode('utf-8')
                vision = ensure_vision_ready_for_chat(server, cfg=cfg)
                if not vision.get('success'):
                    if vision.get('repair'):
                        raise HTTPException(status_code=409, detail=vision)
                    raise HTTPException(
                        status_code=400,
                        detail={
                            'error': {
                                'message': str(
                                    vision.get('error')
                                    or 'This model does not support image input.',
                                ),
                                'type': 'invalid_request_error',
                                'code': 400,
                                'reason': str(vision.get('reason') or 'vision_unsupported'),
                                'supports_vision': False,
                                'imageInput': False,
                            }
                        },
                    )
                cfg = load_config()
                server = _require_server(cfg, server_id)
        from core.client_identity import (
            chat_body_load_context_size,
            chat_body_min_context,
            chat_body_optimal_context,
            request_load_context_size,
            request_min_context,
            request_optimal_context,
        )

        estimated_context = (
            estimate_request_context(body_json) if isinstance(body_json, dict) else 0
        )
        # Hard floor: an explicit minimum wins, otherwise the request estimate
        # (prompt + max_tokens) is the floor.  ``X-DFlash-Load-Context`` keeps
        # its old meaning as a minimum so existing clients keep working.
        declared_min = (
            request_min_context(request)
            or chat_body_min_context(body_json)
            or request_load_context_size(request)
            or chat_body_load_context_size(body_json)
            or 0
        )
        required_context = max(estimated_context or 0, declared_min or 0)
        optimal_context = (
            request_optimal_context(request)
            or chat_body_optimal_context(body_json)
            or declared_min
            or 0
        )
        _reject_unservable_context(server, cfg, required_context)
        from core.chat_queue import chat_server_gate

        _chat_gate = chat_server_gate(server_id)
        await _chat_gate.acquire()
        _chat_gate_held = True
        try:
            live = _ensure_server_ready_for_chat(
                server_id,
                server,
                cfg,
                client_label=_request_client_label(request),
                component_key=component_key,
                component_label=component_label,
                component_role=component_role,
                required_context=required_context or None,
                optimal_context=optimal_context or 0,
            )
        except Exception:
            if _chat_gate_held:
                _chat_gate.release()
                _chat_gate_held = False
            raise

    api_url = str(server.get('api_url') or '')
    base = api_base_url(api_url)
    if not base:
        if _chat_gate_held and _chat_gate is not None:
            _chat_gate.release()
            _chat_gate_held = False
        raise HTTPException(status_code=400, detail='engine api_url not configured')
    # Non-reasoning models never negotiate reasoning: strip reasoning_effort and
    # thinking toggles so the API returns the regular chat behaviour.
    reasoning_model = model_has_reasoning(server)
    attributed = bool(client_label) and client_label != LABEL_UNKNOWN_API
    disable_reasoning, reasoning_error = resolve_disable_reasoning_for_chat(
        raw,
        reasoning=reasoning_model,
        disable_header=request.headers.get('X-Disable-Reasoning') == '1',
        attributed_client=attributed,
    )
    if reasoning_error:
        if _chat_gate_held and _chat_gate is not None:
            _chat_gate.release()
            _chat_gate_held = False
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
    raw = apply_reasoning_policy(
        raw,
        reasoning=reasoning_model,
        disable_reasoning=disable_reasoning,
    )
    content_type = request.headers.get('content-type') or 'application/json'

    # llama-server validates the model name against its loaded checkpoint id.
    # Clients may send the configured profile alias (e.g. gemma-4-12b-it-qat)
    # while the engine loaded it under a sanitized filename
    # (gemma-4-12b-it-q4-k-m), which yields "model '…' not found". Rewrite the
    # body's model field to the engine's actual loaded id so any client works.
    upstream_model_id = (
        str(live.get('active_model_id') or '')
        or (str((live.get('loaded_models') or [''])[0]) if live.get('loaded_models') else '')
        or str(server.get('model_id') or '')
    ).strip()
    if upstream_model_id:
        if not isinstance(body_json, dict):
            try:
                body_json = json.loads(raw.decode('utf-8'))
            except Exception:
                body_json = None
        if isinstance(body_json, dict) and 'model' in body_json:
            from core.client_identity import request_strict_model_match
            from core.gateway_routing import model_ids_compatible

            requested_model = str(body_json.get('model') or '').strip()
            if (
                request_strict_model_match(request)
                and requested_model
                and not model_ids_compatible(requested_model, upstream_model_id)
            ):
                if _chat_gate_held and _chat_gate is not None:
                    _chat_gate.release()
                    _chat_gate_held = False
                raise HTTPException(
                    status_code=409,
                    detail={
                        'error': {
                            'message': (
                                f"Model mismatch: requested '{requested_model}' but engine "
                                f"has '{upstream_model_id}' loaded."
                            ),
                            'type': 'invalid_request_error',
                            'code': 'model_mismatch',
                            'param': 'model',
                            'requested_model': requested_model,
                            'active_model_id': upstream_model_id,
                        }
                    },
                )
            try:
                body_json['model'] = upstream_model_id
                # Console-only load hint; llama-server OpenAI chat does not accept it.
                body_json.pop('context_size', None)
                if str(server.get('id') or '') == 'vllm':
                    # This model's own file forces a single-token pick, so OCR
                    # repeats one word ("lock") until the reply is full.
                    body_json['top_p'] = 1
                    body_json['top_k'] = -1
                    penalty = body_json.get('repetition_penalty')
                    if penalty in (None, 1, 1.0):
                        body_json['repetition_penalty'] = 1.15
                raw = json.dumps(body_json).encode('utf-8')
            except Exception:
                pass

    url = f'{base}/v1/chat/completions'

    if wants_stream(raw):
        mark_inference_start(
            server_id,
            api_url=api_url,
            model_id=str(live.get('active_model_id') or server.get('model_id') or ''),
            client_label=client_label,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        )
        close_upstream = None
        read_timeout = chat_upstream_read_timeout(cfg)
        try:
            media_type, chunks, close_upstream = await open_upstream_chat_stream(
                url,
                raw,
                content_type=content_type,
                server_id=server_id,
                read_timeout=read_timeout,
            )
        except urllib.error.HTTPError as exc:
            mark_inference_end(
                server_id,
                client_label=client_label,
                component_key=component_key,
            )
            if _chat_gate_held and _chat_gate is not None:
                _chat_gate.release()
                _chat_gate_held = False
            detail = exc.read().decode('utf-8', errors='replace')
            raise HTTPException(status_code=exc.code, detail=detail) from exc
        except Exception as exc:
            mark_inference_end(
                server_id,
                client_label=client_label,
                component_key=component_key,
            )
            if _chat_gate_held and _chat_gate is not None:
                _chat_gate.release()
                _chat_gate_held = False
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if _chat_gate_held and _chat_gate is not None:
            _chat_gate.release()
            _chat_gate_held = False

        keepalive_interval = 15.0

        async def stream_body():
            import time

            buffer = bytearray()
            sent_to_client = bytearray()
            last_yield_at = time.monotonic()
            client_got_content = False
            try:
                async for chunk in chunks:
                    # Client gone → stop reading; finally closes llama-server.
                    if await request.is_disconnected():
                        break
                    if disable_reasoning and is_reasoning_only_chunk(chunk):
                        now = time.monotonic()
                        if now - last_yield_at >= keepalive_interval:
                            yield SSE_KEEPALIVE_COMMENT
                            last_yield_at = now
                        continue
                    buffer.extend(chunk)
                    sent_to_client.extend(chunk)
                    if not client_got_content and sse_had_content_delta(chunk):
                        client_got_content = True
                    yield chunk
                    last_yield_at = time.monotonic()
                if (
                    disable_reasoning
                    and sent_to_client
                    and not client_got_content
                ):
                    if not sse_stream_complete(bytes(buffer)):
                        yield sse_stream_error_chunk('Upstream chat stream closed before completion')
                    else:
                        yield sse_stream_error_chunk(
                            'Model produced no assistant content. '
                            'Set reasoning_effort to "none", send X-Disable-Reasoning: 1, '
                            'or raise max_tokens.'
                        )
            finally:
                if close_upstream:
                    try:
                        close_upstream()
                    except Exception:
                        pass
                payload = extract_stream_completion_stats(bytes(buffer))
                if payload:
                    note_completion_stats(
                        server_id,
                        payload,
                        api_url=api_url,
                        model_id=str(live.get('active_model_id') or server.get('model_id') or ''),
                    )
                mark_inference_end(
                    server_id,
                    client_label=client_label,
                    component_key=component_key,
                )

        return StreamingResponse(
            stream_body(),
            media_type=media_type,
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no',
                'Connection': 'keep-alive',
            },
        )

    mark_inference_start(
        server_id,
        api_url=api_url,
        model_id=str(live.get('active_model_id') or server.get('model_id') or ''),
        client_label=client_label,
        component_key=component_key,
        component_label=component_label,
        component_role=component_role,
    )
    if _chat_gate_held and _chat_gate is not None:
        _chat_gate.release()
        _chat_gate_held = False
    active_model = str(live.get('active_model_id') or server.get('model_id') or '')
    disconnect_task = asyncio.create_task(
        _abort_upstream_when_client_disconnects(
            request,
            server_id=server_id,
            api_url=api_url,
            model_id=active_model,
        )
    )
    try:
        status_code, payload = await asyncio.to_thread(
            upstream_chat_completion,
            url,
            raw,
            content_type=content_type,
            server_id=server_id,
        )
        if status_code >= 400:
            return JSONResponse(content=payload, status_code=status_code)
        guard = empty_completion_guard(payload)
        if guard:
            return JSONResponse(
                status_code=422,
                content={'error': {'message': guard, 'type': 'empty_completion'}},
            )
        note_completion_stats(
            server_id,
            payload,
            api_url=api_url,
            model_id=active_model,
        )
        return JSONResponse(content=payload, status_code=status_code)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        disconnect_task.cancel()
        mark_inference_end(
            server_id,
            client_label=client_label,
            component_key=component_key,
        )


def _ensure_server_ready_for_embed(
    server_id: str,
    server: dict[str, Any],
    cfg: dict[str, Any],
    *,
    client_label: str = 'DFlash Console',
    component_key: str = '',
    component_label: str = '',
    component_role: str = '',
) -> dict[str, Any]:
    """JIT-load an embedding engine (no chat-ready gate)."""
    import time

    from core.engine_state import note_engine_active_client
    from core.runtime import build_server_status

    _arm_server_engine_for_api(server_id, cfg)

    def _wait_until_loaded(*, timeout_seconds: float = 180.0) -> dict[str, Any]:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            live_status = build_server_status(server, cfg=cfg)
            if live_status.get('status') == 'loaded' and live_status.get('loaded_models'):
                return live_status
            if live_status.get('status') in {'booting', 'running'}:
                time.sleep(2.0)
                continue
            return live_status
        live_status = build_server_status(server, cfg=cfg)
        if live_status.get('status') == 'loaded' and live_status.get('loaded_models'):
            return live_status
        raise HTTPException(
            status_code=503,
            detail={
                'error': 'model_not_loaded',
                'message': 'Embedding engine load did not complete — retry shortly.',
                'status': live_status.get('status'),
                'loaded_models': live_status.get('loaded_models') or [],
            },
        )

    live = build_server_status(server, cfg=cfg)
    if live.get('status') == 'loaded' and live.get('loaded_models'):
        note_engine_active_client(
            server_id,
            client_label=client_label,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        )
        return live
    if live.get('status') == 'booting':
        return _wait_until_loaded()
    result = load_server_checkpoint(server, cfg=cfg)
    if not result.get('success'):
        raise HTTPException(
            status_code=503,
            detail={
                'error': 'model_load_failed',
                'message': str(result.get('error') or 'embedding engine load failed'),
                'status': live.get('status'),
                'model_id': live.get('model_id'),
            },
        )
    note_engine_active_client(
        server_id,
        client_label=client_label,
        component_key=component_key,
        component_label=component_label,
        component_role=component_role,
    )
    return _wait_until_loaded()


@app.post('/api/servers/{server_id}/v1/messages')
@app.post('/api/servers/{server_id}/v1/messages/count_tokens')
async def proxy_server_messages(server_id: str, request: Request):
    """Claude-style messages, passed to a loaded engine unchanged. Never loads."""
    import asyncio

    from core import anthropic_proxy, shared_card
    from core.chat_queue import hold_chat_server_gate
    from core.client_identity import request_component_identity
    from core.context_maintenance import note_engine_active
    from core.engine_state import note_engine_active_client
    from core.inference_stats import mark_inference_end, mark_inference_start
    from core.runtime import api_base_url

    server = _require_server(load_config(), server_id)
    body = await request.body()
    counting = request.url.path.endswith('/count_tokens')
    client_label = _request_client_label(request)
    component = request_component_identity(request)
    component_key = str(component.get('component_key') or '').strip()
    async with hold_chat_server_gate(server_id):
        why = await asyncio.to_thread(anthropic_proxy.not_loaded_reason, server, body)
        if why:
            raise HTTPException(status_code=409, detail={'error': 'model_not_loaded', 'message': why})
        note_engine_active(server_id, component_key or client_label)
        note_engine_active_client(
            server_id,
            client_label=client_label,
            component_key=component_key,
            component_label=str(component.get('component_label') or ''),
            component_role=str(component.get('component_role') or ''),
        )
        shared_card.begin_call(server_id)
        if not counting:
            mark_inference_start(
                server_id,
                api_url=server['api_url'],
                model_id=server['model_id'],
                client_label=client_label,
                component_key=component_key,
                component_label=str(component.get('component_label') or ''),
                component_role=str(component.get('component_role') or ''),
            )

    def done() -> None:
        shared_card.end_call(server_id)
        if not counting:
            mark_inference_end(server_id, client_label=client_label, component_key=component_key)

    url = f"{api_base_url(server['api_url'])}/v1/messages{'/count_tokens' if counting else ''}"
    return await anthropic_proxy.forward(request, url, body, on_close=done)


@app.post('/api/external/launchers/{launcher_id}/v1/messages')
@app.post('/api/external/launchers/{launcher_id}/v1/messages/count_tokens')
async def proxy_launcher_messages(launcher_id: str, request: Request):
    """The same passthrough for an external model server. Never starts it."""
    import asyncio

    from core import anthropic_proxy, external_launchers, shared_card
    from core.chat_queue import hold_chat_server_gate

    entry = external_launchers.get_launcher(launcher_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f'unknown launcher: {launcher_id}')
    body = await request.body()
    launcher_key = str(entry.get('id') or launcher_id)
    async with hold_chat_server_gate(launcher_key):
        health = await asyncio.to_thread(
            external_launchers._http_json, str(entry.get('health_url') or ''), timeout=2.0,
        )
        if not external_launchers.health_loaded(entry, health):
            raise HTTPException(status_code=409, detail={
                'error': 'model_not_loaded',
                'message': (
                    f'{launcher_key} has no model loaded. Load it first '
                    f'(POST /api/external/launchers/{launcher_key}/load); this route never loads.'
                ),
            })
        shared_card.begin_call(launcher_key)
    tail = '/count_tokens' if request.url.path.endswith('/count_tokens') else ''
    url = f"http://127.0.0.1:{int(entry.get('port') or 0)}/v1/messages{tail}"
    return await anthropic_proxy.forward(
        request, url, body, on_close=lambda: shared_card.end_call(launcher_key),
    )


@app.post('/api/servers/{server_id}/v1/embeddings')
async def server_embeddings_proxy(server_id: str, request: Request):
    """Console-proxied OpenAI embeddings route (embedding llama-server profile)."""
    import asyncio
    import json
    import urllib.error
    import urllib.request

    from core.client_identity import request_component_identity
    from core.runtime import api_base_url

    cfg = load_config()
    server = _require_server(cfg, server_id)
    client_label = _request_client_label(request)
    component = request_component_identity(request)
    _ensure_server_ready_for_embed(
        server_id,
        server,
        cfg,
        client_label=client_label,
        component_key=str(component.get('component_key') or ''),
        component_label=str(component.get('component_label') or ''),
        component_role=str(component.get('component_role') or ''),
    )

    api_url = str(server.get('api_url') or '')
    base = api_base_url(api_url)
    if not base:
        raise HTTPException(status_code=400, detail='engine api_url not configured')
    raw = await request.body()
    try:
        body = json.loads(raw.decode('utf-8', errors='replace') or '{}')
    except (ValueError, AttributeError):
        body = {}
    input_value = body.get('input')
    if isinstance(input_value, str):
        texts = [input_value]
    elif isinstance(input_value, list):
        texts = [str(t) for t in input_value]
    else:
        raise HTTPException(status_code=400, detail='input must be a string or list of strings')

    from core.embedding_server import embed_batch

    def _run():
        items = [{'text': t} for t in texts]
        return embed_batch(server, items=items, model_id=str(body.get('model') or ''), cfg=cfg)

    try:
        result = await asyncio.to_thread(_run)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if not result.get('success'):
        raise HTTPException(status_code=502, detail=result.get('error') or 'embedding failed')

    rows = result.get('rows') or []
    data = [
        {'object': 'embedding', 'index': row.get('index'), 'embedding': row.get('embedding')}
        for row in rows
    ]
    return {
        'object': 'list',
        'data': data,
        'model': str(result.get('model') or server.get('model_id') or ''),
        'usage': result.get('usage') or {},
    }


@app.post('/api/servers/{server_id}/embed/batch')
async def server_embed_batch(server_id: str, body: EmbedBatchRequest) -> dict[str, Any]:
    """Embed a list of text items and optionally export rows as .jsonl."""
    import asyncio

    from core.embedding_server import embed_batch, embed_rows_to_jsonl

    cfg = load_config()
    server = _require_server(cfg, server_id)
    _ensure_server_ready_for_embed(
        server_id,
        server,
        cfg,
        client_label=_request_client_label(request),
    )

    def _run():
        return embed_batch(server, items=body.items, model_id=body.model, cfg=cfg)

    try:
        result = await asyncio.to_thread(_run)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if not result.get('success'):
        raise HTTPException(status_code=502, detail=result.get('error') or 'embedding failed')

    payload: dict[str, Any] = {
        'success': True,
        'rows': result.get('rows') or [],
        'model': result.get('model') or '',
        'usage': result.get('usage') or {},
        'count': len(result.get('rows') or []),
    }
    if body.export_jsonl:
        payload['jsonl'] = embed_rows_to_jsonl(result.get('rows') or [])
    return payload


@app.post('/api/servers/{server_id}/start')
def server_start(server_id: str, request: Request) -> dict[str, Any]:
    from core.client_identity import request_component_identity
    from core.engine_state import note_engine_loaded
    from core.memory_guardrails import assess_load

    cfg = load_config()
    component = request_component_identity(request)
    server = _require_server(cfg, server_id)
    check = assess_load(server, cfg=cfg)
    if check.get('level') == 'block':
        raise HTTPException(status_code=409, detail=_vram_load_block_detail(check))
    if _auto_stop_other_servers(cfg, server_id):
        _invalidate_status_cache()
    result = start_server(server, cfg=cfg)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'start failed')
    note_engine_loaded(
        server_id,
        loaded_by=_request_client_label(request),
        component_key=str(component.get('component_key') or ''),
        component_label=str(component.get('component_label') or ''),
        component_role=str(component.get('component_role') or ''),
    )
    _invalidate_status_cache()
    if check.get('level') == 'warn' and check.get('message'):
        result['memory_warning'] = check['message']
    return result


@app.post('/api/servers/{server_id}/stop')
@app.post('/api/servers/{server_id}/engine/stop')
def server_stop(server_id: str) -> dict[str, Any]:
    from core.engine_state import note_user_stopped
    from core.load_progress import append_log, stop_log_line

    cfg = load_config()
    server = get_server(cfg, server_id)
    if not server:
        adapter = _hf_engine_adapter(server_id)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f'unknown server: {server_id}')
        stop_fn = getattr(adapter, 'stop', None)
        result = stop_fn() if callable(stop_fn) else {'success': True}
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error') or 'stop failed')
        _invalidate_status_cache()
        return result
    server = normalize_server(server)
    append_log(server_id, stop_log_line())
    result = stop_server(port=int(server['port']), host=str(server['host']), api_url=server.get('api_url'))
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'stop failed')
    note_user_stopped(server_id)
    _invalidate_status_cache()
    return result


@app.post('/api/gpu/processes/{pid}/unload')
def gpu_process_unload(pid: int, body: GpuProcessUnload | None = None) -> dict[str, Any]:
    from core.gpu_processes import unload_external_gpu_process
    from core.runtimes.faster_whisper import faster_whisper_adapter

    # GPU clean-up must never drop the keep-loaded speech model (small; the
    # phone's voice link depends on it).
    fw = faster_whisper_adapter.health()
    if fw.get('keep_loaded') and int(fw.get('pid') or 0) == int(pid):
        raise HTTPException(
            status_code=409,
            detail='faster-whisper is set to stay loaded (keep_loaded); unload it from its runtime with force=true',
        )
    payload = body.model_dump(exclude_none=True) if body else {}
    result = unload_external_gpu_process(
        int(pid),
        api_url=str(payload.get('api_url') or ''),
        model_id=str(payload.get('model_id') or ''),
    )
    _invalidate_status_cache()
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'unload failed')
    return result


@app.get('/api/external/launchers')
def external_launchers_list(request: Request) -> dict[str, Any]:
    """External model servers the Console can start and stop (Strata and alike)."""
    from core.external_launchers import list_with_status, note_launcher_client

    rows = list_with_status()
    client = _request_client_label(request)
    for row in rows:
        if row.get('running') and not row.get('loaded_by'):
            updated = note_launcher_client(str(row.get('id') or ''), client)
            if updated:
                row['loaded_by'] = str(updated.get('loaded_by') or '')
    return {'success': True, 'launchers': rows}


@app.post('/api/external/launchers')
def external_launcher_register(body: dict[str, Any]) -> dict[str, Any]:
    from core.external_launchers import save_launcher

    if not str(body.get('id') or '').strip():
        raise HTTPException(status_code=400, detail='an id is required')
    if not str(body.get('command') or '').strip():
        raise HTTPException(status_code=400, detail='a command is required')
    return {'success': True, 'launcher': save_launcher(body)}


@app.post('/api/external/launchers/colibri')
def external_launcher_register_colibri(body: dict[str, Any]) -> dict[str, Any]:
    """Register the Colibri launcher that serves one GGUF (first shard of a split).

    Body: ``gguf_path`` (required), optional ``port``, ``context``, ``gpu``
    (primary Vulkan device) and ``gpu2`` (second card for experts, or null).
    """
    from core.external_launchers import register_colibri_launcher
    from core.external_models import forget_external_models

    gguf_path = str(body.get('gguf_path') or '').strip()
    if not gguf_path.lower().endswith('.gguf'):
        raise HTTPException(status_code=400, detail='gguf_path must name a .gguf file')
    options: dict[str, Any] = {}
    for key in ('port', 'context', 'gpu'):
        if body.get(key) not in (None, ''):
            try:
                options[key] = int(body[key])
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f'{key} must be a number')
    if 'gpu2' in body:
        options['gpu2'] = None if body.get('gpu2') in (None, '', 'none') else int(body['gpu2'])
    if body.get('launcher_id'):
        options['launcher_id'] = str(body['launcher_id'])
    result = register_colibri_launcher(gguf_path, **options)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'register failed')
    forget_external_models()
    return result


@app.post('/api/external/launchers/{launcher_id}/load')
def external_launcher_load(
    launcher_id: str,
    request: Request,
    body: ExternalLauncherLoad | None = None,
    wait: bool = True,
) -> dict[str, Any]:
    """Start an external model server and wait until it answers.

    ``parallel`` sets how many requests it serves at once (default 1).  Changing
    it while the server runs restarts it with the new number.
    """
    from core.external_launchers import start
    from core.external_models import forget_external_models

    payload = body.model_dump(exclude_none=True) if body else {}
    from core.gpu_lock import reserved_refusal

    refusal = reserved_refusal(load_config().get('hardware_settings'), payload.get('gpu_device'), None)
    if refusal:
        raise HTTPException(status_code=409, detail=refusal)
    result = start(
        launcher_id,
        parallel=payload.get('parallel'),
        wait=wait,
        client_label=_request_client_label(request),
        gpu_device=payload.get('gpu_device'),
    )
    _invalidate_status_cache()
    forget_external_models()
    try:
        from core.gpu_processes import _forget_external_scan

        _forget_external_scan()
    except Exception:
        pass
    if not result.get('success'):
        if result.get('error_code') == 'vram_budget':
            raise HTTPException(status_code=409, detail={'error': 'vram_budget', 'message': result.get('error')})
        raise HTTPException(status_code=400, detail=result.get('error') or 'load failed')
    return result


@app.post('/api/external/launchers/{launcher_id}/unload')
def external_launcher_unload(launcher_id: str) -> dict[str, Any]:
    from core.external_launchers import stop
    from core.external_models import forget_external_models

    result = stop(launcher_id)
    _invalidate_status_cache()
    forget_external_models()
    try:
        from core.gpu_processes import _forget_external_scan

        _forget_external_scan()
    except Exception:
        pass
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'unload failed')
    return result


@app.patch('/api/external/launchers/{launcher_id}')
def external_launcher_patch(launcher_id: str, body: ExternalLauncherPatch) -> dict[str, Any]:
    from core.external_launchers import get_launcher, save_launcher, set_parallel
    from core.external_models import forget_external_models

    entry = get_launcher(launcher_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f'unknown launcher: {launcher_id}')
    payload = body.model_dump(exclude_none=True)
    if 'parallel' in payload:
        entry = set_parallel(launcher_id, int(payload['parallel'])) or entry
    if payload.get('label'):
        entry = save_launcher({**entry, 'label': str(payload['label'])})
    forget_external_models()
    return {'success': True, 'launcher': entry}


@app.post('/api/servers/{server_id}/unload')
def server_unload(server_id: str, request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    from core.load_audit import record as _audit_record
    from core.load_progress import append_log

    _audit_record('unload', server_id, _request_client_label(request) if request is not None else 'console-internal')
    from core.config import is_embedding_server
    from core.server_boot import eject_to_router_idle
    import time

    cfg = load_config()
    if get_server(cfg, server_id) is None:
        adapter = _hf_engine_adapter(server_id)
        if adapter is not None:
            unload_fn = getattr(adapter, 'unload', None) or getattr(adapter, 'stop', None)
            result = unload_fn() if callable(unload_fn) else {'success': False, 'error': 'unload failed'}
            if not isinstance(result, dict) or not result.get('success'):
                raise HTTPException(status_code=400, detail=(result or {}).get('error') or 'unload failed')
            from core.client_identity import clear_active_clients

            clear_active_clients(str(server_id).strip().lower())
            _invalidate_status_cache()
            return {
                **result,
                'success': True,
                'unloaded': True,
                'engine_stopped': True,
                'message': 'Model unloaded.',
            }
    server = _require_server(cfg, server_id)
    _invalidate_status_cache()
    host = str(server.get('host') or '127.0.0.1')
    port = int(server.get('port') or 0)
    api_url = str(server.get('api_url') or '')
    if port <= 0 or not tcp_port_open(host, port):
        # A dead listener after Console restart does not mean the user stopped
        # the engine — preserve saved engine_on so boot can restore it.
        return {
            'success': True,
            'unloaded': False,
            'engine_stopped': True,
            'listener_ready': False,
            'message': 'Engine listener is not running; nothing to unload.',
        }
    if is_embedding_server(server):
        from core.client_identity import clear_active_clients
        from core.embedding_server import unload_embedding_models
        from core.engine_state import note_engine_idle

        result = unload_embedding_models(server)
        if not result.get('success'):
            status_code = 409 if result.get('requires_stop') else 502
            raise HTTPException(
                status_code=status_code,
                detail=result.get('error') or 'embedding unload failed',
            )
        if result.get('unloaded'):
            append_log(
                server_id,
                f"=== embedding unload {time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"model={','.join(result.get('models') or [])} ===",
            )
            note_boot_cycle_end(port)
        note_engine_idle(server_id)
        clear_active_clients(server_id)
        return {
            **result,
            'engine_stopped': False,
            'listener_ready': tcp_port_open(host, port),
            'message': 'Embedding model unloaded; router stays ready for the next request.',
        }

    from core.runtime import probe_models

    loaded_ids = probe_models(api_url)
    model_id = str((loaded_ids[0] if loaded_ids else server.get('model_id')) or '').strip()
    if not model_id:
        from core.engine_state import note_engine_idle

        note_engine_idle(server_id)
        return {
            'success': True,
            'unloaded': False,
            'engine_stopped': False,
            'listener_ready': True,
            'message': 'No model was loaded; engine listener remains ready.',
        }
    result = unload_model(api_url=api_url, model_id=model_id)
    if result.get('success'):
        append_log(server_id, f"=== model unload {time.strftime('%Y-%m-%d %H:%M:%S')} model={model_id} ===")
        note_boot_cycle_end(port)
        from core.engine_state import note_engine_idle

        listener_ready = tcp_port_open(host, port)
        if not listener_ready:
            restart = start_router_listener(server, cfg=cfg)
            listener_ready = bool(restart.get('success')) and tcp_port_open(host, port)
            if not listener_ready:
                raise HTTPException(
                    status_code=502,
                    detail=restart.get('error') or 'model unloaded but idle listener restart failed',
                )
        note_engine_idle(server_id)
        from core.client_identity import clear_active_clients

        clear_active_clients(server_id)
        return {
            **result,
            'engine_stopped': False,
            'listener_ready': listener_ready,
            'message': 'Model unloaded; engine listener remains ready.',
        }

    http_status = int(result.get('http_status') or 0)
    if http_status in (404, 405) or 'not found' in str(result.get('error') or '').lower():
        append_log(server_id, f"=== legacy unload -> idle router {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
        note_boot_cycle_end(port)
        idle_result = eject_to_router_idle(server, cfg=cfg)
        if idle_result.get('success'):
            from core.engine_state import note_engine_idle

            note_engine_idle(server_id)
            return {
                'success': True,
                'unloaded': True,
                'model': model_id,
                'engine_stopped': False,
                'listener_ready': True,
                'message': 'Legacy model ejected; engine listener remains ready.',
            }
        append_log(server_id, f"=== idle router transition failed {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
        append_log(server_id, str(idle_result.get('error') or 'unknown error'))
        raise HTTPException(status_code=400, detail=idle_result.get('error') or 'idle router transition failed')

    append_log(server_id, f"=== model unload failed {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    append_log(server_id, str(result.get('error') or 'unknown error'))
    raise HTTPException(status_code=400, detail=result.get('error') or 'model unload failed')


@app.post('/api/servers/{server_id}/reload')
def server_reload(server_id: str, request: Request) -> dict[str, Any]:
    from core.engine_state import note_engine_loaded

    cfg = load_config()
    server = _require_server(cfg, server_id)
    result = reload_server(server, cfg=cfg)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=result.get('error') or 'reload failed')
    if not result.get('starting'):
        note_engine_loaded(server_id, loaded_by=_request_client_label(request))
    _invalidate_status_cache()
    return result


@app.get('/api/logs/{server_id}')
def server_logs(server_id: str, tail: int = 200) -> dict[str, Any]:
    from core.runtime import tcp_port_open
    from core.log_utils import read_tail_lines

    cfg = load_config()
    # Keep the older log path useful for runtime clients and older Console UI
    # builds.  Runtime logs are not engine logs and must not go through
    # _require_server(), which previously turned /api/logs/transformers into a
    # noisy 404 even though the runtime log endpoint existed.
    runtime_id = _resolve_runtime_log_id_if_known(cfg, server_id)
    if runtime_id:
        return runtime_logs(runtime_id, lines=max(1, min(int(tail), 2000)))
    server = _require_server(cfg, server_id)
    log_path = ROOT / 'logs' / f'{server_id}.log'
    if not log_path.is_file():
        host = str(server.get('host') or '127.0.0.1')
        port = int(server.get('port') or 0)
        if port > 0 and tcp_port_open(host, port):
            return {
                'success': True,
                'lines': [
                    'Server is listening but was not started from DFlash Console.',
                    'Stop it here or restart from Load Model to capture developer logs.',
                ],
                'path': str(log_path),
            }
        return {'success': True, 'lines': [], 'path': str(log_path)}
    lines, truncated = read_tail_lines(log_path, max_lines=max(1, min(tail, 2000)))
    return {'success': True, 'lines': lines, 'truncated': truncated, 'path': str(log_path)}


@app.delete('/api/logs/{server_id}')
def clear_server_logs(server_id: str) -> dict[str, Any]:
    cfg = load_config()
    runtime_id = _resolve_runtime_log_id_if_known(cfg, server_id)
    if runtime_id:
        return clear_runtime_logs(runtime_id)
    _require_server(cfg, server_id)
    log_path = ROOT / 'logs' / f'{server_id}.log'
    LOG_DIR = log_path.parent
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path.write_text('', encoding='utf-8')
    return {'success': True, 'lines': [], 'path': str(log_path)}


def _allowed_model_roots(cfg: dict[str, Any]) -> list[Path]:
    return allowed_model_roots(cfg)


def _delete_allowed_roots(cfg: dict[str, Any]) -> list[Path]:
    """Library roots plus scanned folders that the Models tab can delete from."""
    roots: list[Path] = []
    seen: set[str] = set()
    candidates = [*_allowed_model_roots(cfg), *(path for path, *_rest in disk_scan_roots(cfg))]
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        roots.append(resolved)
    return roots


def _cleanup_empty_model_directories(
    cfg: dict[str, Any],
    *,
    start_paths: list[Path] | None = None,
) -> list[str]:
    """Remove empty descendants of the configured Console model root.

    Cleanup never removes the model root itself. When ``start_paths`` is
    provided, only the deleted files' ancestor chain is checked; without it,
    all empty descendants are removed for the manual cleanup action.
    """
    try:
        root = get_models_root(cfg).expanduser().resolve()
    except OSError:
        return []
    if not root.is_dir():
        return []

    candidates: set[Path] = set()
    if start_paths:
        for path in start_paths:
            try:
                current = path.expanduser().resolve()
            except OSError:
                continue
            if current.is_file():
                current = current.parent
            elif current == root or not current.is_relative_to(root):
                continue
            while current != root and current.is_relative_to(root):
                candidates.add(current)
                current = current.parent
    else:
        try:
            candidates = {
                path
                for path in root.rglob('*')
                if path.is_dir()
            }
        except OSError:
            return []

    removed: list[str] = []
    for folder in sorted(candidates, key=lambda path: len(path.parts), reverse=True):
        if folder == root or not folder.is_dir():
            continue
        try:
            next(folder.iterdir())
        except StopIteration:
            try:
                folder.rmdir()
            except OSError:
                continue
            removed.append(str(folder))
        except OSError:
            continue
    return removed


_PROTECTED_DELETE_NAMES = frozenset({
    'hub', 'huggingface', 'models', 'snapshots', 'blobs', 'refs',
})


def _assert_deletable_dir(folder: Path, allowed: list[Path]) -> None:
    if not any(folder == root or folder.is_relative_to(root) for root in allowed):
        raise HTTPException(status_code=403, detail='path not under allowed model directories')
    if any(folder == root for root in allowed) and not folder.name.startswith('models--'):
        raise HTTPException(status_code=403, detail='refusing to delete a library root')
    if folder.name.lower() in _PROTECTED_DELETE_NAMES:
        raise HTTPException(status_code=403, detail='refusing to delete a cache root')


def _stack_model_roots(cfg: dict[str, Any]) -> list[Path]:
    """Return configured and recognized browse roots usable as stack targets."""
    roots: list[Path] = []
    seen: set[str] = set()
    try:
        scan_roots = disk_scan_roots(cfg)
    except OSError:
        scan_roots = []
    candidates = [*_allowed_model_roots(cfg), *(path for path, *_rest in scan_roots)]
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        key = str(resolved).lower()
        if key not in seen:
            seen.add(key)
            roots.append(resolved)
    return roots


def _validate_gguf_under_allowed_roots(
    path_text: str,
    cfg: dict[str, Any],
    *,
    roots: list[Path] | None = None,
) -> Path:
    allowed = roots if roots is not None else _allowed_model_roots(cfg)
    try:
        return validate_model_path(
            path_text,
            cfg=cfg,
            allowed_extensions=('.gguf',),
            allowed_dirs=allowed,
            require_file=True,
        )
    except ValueError as exc:
        message = str(exc)
        status = 403 if 'under allowed' in message else 400
        raise HTTPException(status_code=status, detail=message) from exc


@app.get('/api/stacks/capable-targets')
def stacks_capable_targets() -> dict[str, Any]:
    from core.stack_match import list_capable_targets

    return list_capable_targets(cfg=load_config())


@app.get('/api/stacks/preflight')
def stacks_preflight(target_path: str = Query(..., min_length=1)) -> dict[str, Any]:
    from core.stack_match import preflight_stack_target

    cfg = load_config()
    _validate_gguf_under_allowed_roots(target_path, cfg, roots=_stack_model_roots(cfg))
    return preflight_stack_target(target_path, cfg=cfg)


@app.post('/api/stacks/find-draft')
@app.post('/api/stacks/find-and-attach-draft')
def stacks_find_and_attach_draft(body: StackDraftSearchRequest) -> dict[str, Any]:
    """Find a validated local/HF accelerator and optionally attach it."""
    from core.huggingface import start_download
    from core.stack_match import (
        match_stack_for_target,
        preflight_dflash_pair,
        replace_stack_draft,
    )
    from core.auto_register import ensure_stack_for_pair

    cfg = load_config()
    target = _validate_gguf_under_allowed_roots(
        body.target_path,
        cfg,
        roots=_stack_model_roots(cfg),
    )
    current = str(body.current_draft or '').strip() or None
    if current:
        _validate_gguf_under_allowed_roots(current, cfg, roots=_stack_model_roots(cfg))
    server = get_server(cfg, str(body.server_id or '').strip()) if body.server_id else None
    if body.server_id and not server:
        raise HTTPException(status_code=404, detail=f'unknown server: {body.server_id}')
    if server:
        configured_target = str(server.get('target_path') or '').strip()
        if configured_target:
            try:
                same_target = Path(configured_target).expanduser().resolve() == target
            except OSError:
                same_target = False
            if not same_target:
                raise HTTPException(
                    status_code=400,
                    detail='server target does not match target_path',
                )
    server_draft = str((server or {}).get('draft_path') or '').strip()
    current_for_match = current
    if not current_for_match and server_draft and Path(server_draft).expanduser().is_file():
        current_for_match = server_draft
    result = match_stack_for_target(
        target,
        cfg=cfg,
        current_draft_path=current_for_match,
        dflash_generation=body.dflash_generation,
    )
    local = [
        row for row in (result.get('local_accelerators') or [])
        if row.get('validated') or row.get('preflight', {}).get('reason_code') == 'metadata-unavailable'
    ]
    if local:
        selected = local[0]
        selected_path = str(selected.get('path') or '')
        if body.attach:
            attached = (
                replace_stack_draft(str(body.server_id), selected_path, cfg=cfg)
                if body.server_id
                else ensure_stack_for_pair(str(target), selected_path, cfg=cfg)
            )
            if not attached.get('success'):
                raise HTTPException(status_code=400, detail=str(attached.get('error') or 'could not attach accelerator'))
            _invalidate_status_cache()
            invalidate_model_catalog_cache()
            return {
                'success': True,
                'attached': True,
                'source': 'local',
                'candidate': selected,
                'match_reason': (selected.get('preflight') or {}).get('reason'),
                **attached,
            }
        return {
            'success': True,
            'attached': False,
            'source': 'local',
            'candidate': selected,
            'matches': local,
            'hf_suggestions': result.get('hf_suggestions') or [],
            'match_reason': (selected.get('preflight') or {}).get('reason'),
        }

    hf = result.get('recommended_hf') or (
        (result.get('hf_suggestions') or [None])[0]
    )
    if not hf:
        raise HTTPException(
            status_code=404,
            detail={
                'error': 'No compatible DFlash accelerator was found for this target.',
                'reason_code': 'no-match',
                'target_path': str(target),
            },
        )
    files = hf.get('download_files') or []
    filename = str(hf.get('default_download') or '').strip()
    if not filename:
        for item in files:
            name = str(item.get('filename') if isinstance(item, dict) else item).strip()
            if name.lower().endswith('.gguf') and 'dflash' in name.lower():
                filename = name
                break
    if not filename:
        raise HTTPException(
            status_code=404,
            detail={
                'error': 'A compatible Hugging Face repository was found, but it has no downloadable GGUF file.',
                'reason_code': 'no-downloadable-candidate',
                'candidate': hf,
            },
        )
    if not body.attach:
        return {
            'success': True,
            'attached': False,
            'source': 'huggingface',
            'candidate': hf,
            'match_reason': (hf.get('preflight') or {}).get('reason'),
            'download_filename': filename,
        }
    post_action = {
        'type': 'attach_dflash',
        'target_path': str(target),
        'server_id': str(body.server_id or ''),
    }
    download = start_download(
        str(hf.get('id') or ''),
        filename,
        post_action=post_action,
        cfg=cfg,
    )
    if download.get('already_installed') and download.get('path'):
        draft = Path(str(download['path'])).expanduser().resolve()
        check = preflight_dflash_pair(target, draft)
        if not check.get('validated') or not check.get('compatible'):
            raise HTTPException(status_code=400, detail=str(check.get('reason') or 'downloaded accelerator failed preflight'))
        attached = (
            replace_stack_draft(str(body.server_id), str(draft), cfg=cfg)
            if body.server_id
            else ensure_stack_for_pair(str(target), str(draft), cfg=cfg)
        )
        if not attached.get('success'):
            raise HTTPException(status_code=400, detail=str(attached.get('error') or 'could not attach accelerator'))
        _invalidate_status_cache()
        invalidate_model_catalog_cache()
        return {
            'success': True,
            'attached': True,
            'source': 'huggingface',
            'candidate': hf,
            'download': download,
            'match_reason': check.get('reason'),
            **attached,
        }
    if not download.get('success'):
        raise HTTPException(status_code=400, detail=str(download.get('error') or 'could not start accelerator download'))
    return {
        'success': True,
        'attached': False,
        'pending_attach': True,
        'source': 'huggingface',
        'candidate': hf,
        'download': download,
        'match_reason': (hf.get('preflight') or {}).get('reason'),
    }


@app.get('/api/stacks/match')
def stacks_match(
    target_path: str = Query(..., min_length=1),
    current_draft: str = Query(default=''),
    dflash_generation: str = Query(default='auto'),
) -> dict[str, Any]:
    from core.stack_match import match_stack_for_target

    cfg = load_config()
    _validate_gguf_under_allowed_roots(target_path, cfg, roots=_stack_model_roots(cfg))
    current = str(current_draft or '').strip() or None
    if current:
        _validate_gguf_under_allowed_roots(current, cfg, roots=_stack_model_roots(cfg))
    return match_stack_for_target(
        target_path,
        cfg=cfg,
        current_draft_path=current,
        dflash_generation=dflash_generation,
    )


@app.post('/api/stacks/{server_id}/replace-draft')
def stacks_replace_draft(server_id: str, body: StackReplaceDraftRequest) -> dict[str, Any]:
    from core.stack_match import replace_stack_draft

    cfg = load_config()
    _validate_gguf_under_allowed_roots(body.draft_path, cfg, roots=_stack_model_roots(cfg))
    result = replace_stack_draft(server_id, body.draft_path, cfg=cfg)
    if not result.get('success'):
        error = str(result.get('error') or 'replace failed')
        status = 404 if 'unknown server' in error else 400
        raise HTTPException(status_code=status, detail=error)
    _invalidate_status_cache()
    return result


@app.get('/api/stacks/suggest-port')
def stacks_suggest_port() -> dict[str, Any]:
    cfg = load_config()
    return {'success': True, 'port': suggest_server_port(cfg=cfg)}


@app.post('/api/servers')
def create_server(body: ServerCreateRequest) -> dict[str, Any]:
    from core.config import validate_config
    from core.model_presets import model_id_from_path, write_server_preset
    from core.stack_match import (
        infer_dflash_profile,
        is_accelerator_path,
        is_target_candidate,
        is_viable_stack_pair,
        preflight_dflash_pair,
        score_accelerator_pair,
        suggest_server_id,
    )

    cfg = load_config()
    stack_roots = _stack_model_roots(cfg)
    target = _validate_gguf_under_allowed_roots(body.target_path, cfg, roots=stack_roots)
    draft = _validate_gguf_under_allowed_roots(body.draft_path, cfg, roots=stack_roots)
    if not is_target_candidate(target):
        raise HTTPException(
            status_code=400,
            detail='Choose a full target GGUF, not a DFlash or DSpark accelerator.',
        )
    if not is_accelerator_path(draft):
        raise HTTPException(
            status_code=400,
            detail='The accelerator file must include DFlash or DSpark in its filename.',
        )
    pair_score = score_accelerator_pair(target, draft)
    if not is_viable_stack_pair(target, draft, pair_score):
        raise HTTPException(
            status_code=400,
            detail='These two files do not look like a compatible target and DFlash accelerator pair.',
        )
    pair_preflight = preflight_dflash_pair(target, draft, score=pair_score)
    if pair_preflight.get('reason_code') != 'metadata-unavailable' and not pair_preflight.get('validated'):
        raise HTTPException(
            status_code=400,
            detail=str(pair_preflight.get('reason') or 'target and accelerator failed GGUF compatibility preflight'),
        )
    server_id = str(body.id or suggest_server_id(target, cfg=cfg)).strip()
    if not server_id:
        raise HTTPException(status_code=400, detail='server id required')
    if get_server(cfg, server_id):
        raise HTTPException(status_code=409, detail=f'server already exists: {server_id}')

    profile = str(body.profile or infer_dflash_profile(target, draft)).strip()
    port = int(body.port or suggest_server_port(cfg=cfg))
    model_id = str(body.model_id or model_id_from_path(target)).strip()
    if not model_id:
        raise HTTPException(status_code=400, detail='target model has no usable identifier')

    # When the user converts an external model to a DFlash stack, bring both the
    # target GGUF and its accelerator into the Console's own models folder so the
    # pair registers under DFlash Console. copy_mode controls whether the
    # originals are kept (copy), removed (move), or left untouched (none).
    copied = None
    copy_mode = (body.copy_mode or ('copy' if body.copy_to_console else 'none')).strip().lower()
    if copy_mode in ('copy', 'move'):
        from core.library_import import import_stack_pair

        try:
            copied = import_stack_pair(
                str(target),
                str(draft),
                label=body.label.strip() or server_id,
                mode=copy_mode,
                overwrite=body.overwrite,
                cfg=cfg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if copied.get('exists'):
            return copied
        target = Path(str(copied['target_path'])).expanduser().resolve()
        draft = Path(str(copied['draft_path'])).expanduser().resolve()

    entry = normalize_server({
        'id': server_id,
        'label': body.label.strip(),
        'profile': profile,
        'port': port,
        'model_id': model_id,
        'target_path': str(target),
        'draft_path': str(draft),
        'context_size': body.context_size or 32768,
        'enabled': True,
        'engine_on': False,
    })
    servers = cfg.get('servers') or []
    if not isinstance(servers, list):
        servers = []
    servers.append(entry)
    cfg['servers'] = servers
    try:
        validate_config(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        write_server_preset(entry, cfg=cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _save_config_checked(cfg)
    invalidate_model_catalog_cache()
    result = {'success': True, 'server': entry}
    if copied:
        result['copied_to_console'] = {
            'target_path': str(target),
            'draft_path': str(draft),
            'library_path': copied.get('library_path'),
        }
    return result


@app.post('/api/fs/reveal')
def fs_reveal(path: str = Query(..., min_length=1)) -> dict[str, Any]:
    from core.fs_reveal import reveal_path

    cfg = load_config()
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail='path not found')
    allowed = _allowed_model_roots(cfg)
    if not allowed or not any(target.is_relative_to(root) for root in allowed):
        raise HTTPException(status_code=403, detail='path not under allowed model directories')
    result = reveal_path(target)
    if not result.get('success'):
        raise HTTPException(status_code=500, detail=result.get('error') or 'reveal failed')
    return result


def _servers_referencing_model(path: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Configured server profiles whose stack target/draft path equals ``path``."""
    try:
        from core.local_models import _normalize_path_key, _resolve_stack_pair
    except Exception:
        return []
    tkey = _normalize_path_key(str(path))
    servers = list(cfg.get('servers') or [])
    matching: list[dict[str, Any]] = []
    for server in servers:
        pair = _resolve_stack_pair(server, cfg=cfg)
        matched = False
        for row in (pair or []):
            if not row:
                continue
            model_path = str(row.get('path') or '')
            if model_path and _normalize_path_key(model_path) == tkey:
                matched = True
                break
        if matched:
            matching.append(server)
    return matching


def _remove_servers_from_config(cfg: dict[str, Any], servers: list[dict[str, Any]]) -> list[str]:
    """Remove the given server profiles from config and persist. Returns removed ids."""
    if not servers:
        return []
    removed_ids = [str(s.get('id') or s.get('model_id') or 'unknown') for s in servers]
    drop = {str(s.get('id') or ''): True for s in servers if s.get('id')}
    all_servers = list(cfg.get('servers') or [])
    kept = [s for s in all_servers if str(s.get('id') or '') not in drop]
    if len(kept) == len(all_servers):
        return []
    cfg['servers'] = kept
    try:
        from core.config import save_config
        save_config(cfg)
    except Exception:
        return []
    return removed_ids


def _collect_model_delete_targets(
    cfg: dict[str, Any],
    *,
    path: str = '',
    server_id: str = '',
) -> tuple[list[dict[str, Any]], list[Path], list[Path]]:
    """Resolve server profiles, GGUF files, and model folders to remove."""
    from core.local_models import _normalize_path_key, _resolve_stack_pair

    matching_servers: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    files: dict[str, Path] = {}
    folders: dict[str, Path] = {}

    if path:
        target = Path(path).expanduser().resolve()
        if target.suffix.lower() == '.gguf':
            files[_normalize_path_key(str(target))] = target
            for server in _servers_referencing_model(target, cfg):
                sid = str(server.get('id') or '')
                if sid and sid not in seen_ids:
                    seen_ids.add(sid)
                    matching_servers.append(server)
        else:
            folder = resolve_model_delete_dir(target)
            if folder is not None:
                folders[_normalize_path_key(str(folder))] = folder

    sid = str(server_id or '').strip()
    if sid and sid not in seen_ids:
        server = get_server(cfg, sid)
        if server:
            seen_ids.add(sid)
            matching_servers.append(server)

    for server in list(matching_servers):
        for row in _resolve_stack_pair(server, cfg=cfg):
            if not row:
                continue
            model_path = str(row.get('path') or '').strip()
            if not model_path:
                continue
            candidate = Path(model_path).expanduser().resolve()
            if candidate.suffix.lower() != '.gguf':
                continue
            files[_normalize_path_key(str(candidate))] = candidate

    return matching_servers, list(files.values()), list(folders.values())


@app.delete('/api/models/file')
def delete_model_file(
    path: str = Query(default=''),
    server_id: str = Query(default=''),
    source: str = Query(default=''),
    model_id: str = Query(default=''),
) -> dict[str, Any]:
    cfg = load_config()
    # Ollama models are blobs, not .gguf files, and live outside the Console's
    # model roots — delete them through Ollama (daemon or manifest + blobs).
    if str(source or '').strip().lower() == 'ollama':
        if not path:
            raise HTTPException(status_code=400, detail='path required')
        from core.local_models import _delete_ollama_model

        result = _delete_ollama_model(path, model_id=model_id)
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error') or 'delete failed')
        invalidate_model_catalog_cache()
        return result

    matching, file_paths, dir_paths = _collect_model_delete_targets(cfg, path=path, server_id=server_id)
    if not file_paths and not matching and not dir_paths:
        raise HTTPException(status_code=400, detail='nothing to delete')

    allowed = _delete_allowed_roots(cfg)
    if file_paths and (not allowed or not all(
        any(candidate.is_relative_to(root) for root in allowed)
        for candidate in file_paths
    )):
        raise HTTPException(status_code=403, detail='path not under allowed model directories')
    for folder in dir_paths:
        _assert_deletable_dir(folder, allowed)

    for server in matching:
        sid = str(server.get('id') or '')
        if not sid:
            continue
        try:
            server_unload(sid)
        except HTTPException:
            pass

    deleted_files: list[str] = []
    for candidate in file_paths:
        if not candidate.is_file():
            continue
        candidate.unlink()
        deleted_files.append(str(candidate))

    deleted_dirs: list[str] = []
    for folder in dir_paths:
        if not folder.is_dir():
            continue
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f'could not delete folder: {exc}') from exc
        deleted_dirs.append(str(folder))

    if not deleted_files and not deleted_dirs and not matching:
        raise HTTPException(status_code=400, detail='nothing to delete')

    removed = _remove_servers_from_config(cfg, matching)
    invalidate_model_catalog_cache()
    result: dict[str, Any] = {'success': True}
    if deleted_files:
        result['path'] = deleted_files[0]
        result['deleted_files'] = deleted_files
    if deleted_dirs:
        result['path'] = result.get('path') or deleted_dirs[0]
        result['deleted_dirs'] = deleted_dirs
        result['model'] = friendly_model_dir_label(deleted_dirs[0])
    cleaned_empty_dirs = _cleanup_empty_model_directories(
        cfg,
        start_paths=[*file_paths, *dir_paths],
    )
    if cleaned_empty_dirs:
        result['cleaned_empty_dirs'] = cleaned_empty_dirs
    if removed:
        result['removed_profiles'] = removed
    return result


@app.post('/api/models/cleanup')
def cleanup_model_library() -> dict[str, Any]:
    """Remove empty folders left behind under the configured model root."""
    cfg = load_config()
    cleaned = _cleanup_empty_model_directories(cfg)
    invalidate_model_catalog_cache()
    return {
        'success': True,
        'root': str(get_models_root(cfg)),
        'cleaned_empty_dirs': cleaned,
        'count': len(cleaned),
    }


class ModelImportIntoConsoleRequest(BaseModel):
    path: str = Field(..., min_length=1)
    mode: str = Field(default='copy', pattern='^(copy|move)$')
    overwrite: bool = Field(default=False)
    progress_id: str | None = Field(default=None, max_length=64)


@app.get('/api/models/import-progress/{progress_id}')
def model_import_progress(progress_id: str) -> dict[str, Any]:
    from core.library_import import get_import_progress

    row = get_import_progress(progress_id)
    if not row:
        return {'success': False, 'status': 'unknown'}
    return {'success': True, **row}


@app.post('/api/models/auto-register')
def models_auto_register() -> dict[str, Any]:
    """Register model files under the Console library (legacy alias for auto-setup)."""
    return models_auto_setup()


@app.post('/api/models/auto-setup')
def models_auto_setup() -> dict[str, Any]:
    """Upgrade plain profiles to DFlash stacks, register new models, and wire vision."""
    from core.auto_register import auto_setup_models

    cfg = load_config()
    result = auto_setup_models(cfg=cfg)
    if result.get('changed'):
        invalidate_model_catalog_cache()
    return result


@app.post('/api/stacks/ensure')
def stacks_ensure(body: StackEnsureRequest) -> dict[str, Any]:
    """Create or upgrade the engine profile for one target + accelerator pair."""
    from core.auto_register import ensure_stack_for_pair

    result = ensure_stack_for_pair(body.target_path, body.draft_path)
    if not result.get('success'):
        raise HTTPException(status_code=400, detail=str(result.get('error') or 'could not set up stack'))
    invalidate_model_catalog_cache()
    return result


@app.post('/api/models/import-into-console')
def model_import_into_console(body: ModelImportIntoConsoleRequest) -> dict[str, Any]:
    """Copy or move a single external model into the Console's own library.

    Accepts either a single ``.gguf`` file (managed by llama-server) or a
    faster-whisper **model directory** (contains ``model.bin``; managed by the
    faster-whisper STT runtime). ``mode`` is ``copy`` (default, keeps the
    original) or ``move`` (removes the original from its current location).

    When a model with the same name already exists in the Console library and
    ``overwrite`` is false, returns ``{'success': False, 'exists': True,
    'existing_path': ...}`` (HTTP 200) so the UI can ask the user whether to
    overwrite or abort instead of silently creating a duplicate.
    """
    from core.config import ensure_runtime_entry
    from core.library_import import clear_import_progress, import_single_model_file, is_faster_whisper_dir

    cfg = load_config()
    source = Path(body.path).expanduser().resolve()
    is_fw_dir = is_faster_whisper_dir(source)
    if not ((source.suffix.lower() == '.gguf' and source.is_file()) or is_fw_dir):
        raise HTTPException(status_code=400, detail='not a GGUF file or a faster-whisper model directory')
    try:
        result = import_single_model_file(
            str(source),
            mode=body.mode,
            overwrite=body.overwrite,
            progress_id=body.progress_id,
            cfg=cfg,
        )
    except ValueError as exc:
        if body.progress_id:
            clear_import_progress(body.progress_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.get('exists'):
        if body.progress_id:
            clear_import_progress(body.progress_id)
        return result
    if result.get('runtime_id') == 'faster-whisper':
        ensure_runtime_entry('faster-whisper', label='Faster-Whisper STT', cfg=cfg)
    invalidate_model_catalog_cache()
    if body.progress_id:
        clear_import_progress(body.progress_id)
    return result


if STATIC_DIR.is_dir():
    app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')

if ASSETS_DIR.is_dir():
    app.mount('/assets', StaticFiles(directory=str(ASSETS_DIR)), name='assets')


@app.get('/')
def index() -> HTMLResponse:
    index_path = STATIC_DIR / 'index.html'
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail='UI not built')
    html = index_path.read_text(encoding='utf-8')
    version = _ui_version()
    html = re.sub(
        r'((?:/static/|/assets/)[^"\']+?)(?=["\'])',
        rf'\1?v={version}',
        html,
    )
    return HTMLResponse(html, headers={'Cache-Control': 'no-store, must-revalidate'})
