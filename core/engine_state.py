"""Persist engine on/off in config.json. Checkpoints load only via UI/API — never on Console boot."""

from __future__ import annotations

import logging
import time
from typing import Any

from core.config import (
    get_server,
    is_embedding_server,
    list_servers,
    load_config,
    normalize_server,
    update_server_runtime,
)
from core.runtime import probe_models, tcp_port_open, unload_model

logger = logging.getLogger(__name__)

ENGINE_STANDBY_USER_MESSAGE = (
    'Engines are off. Open DFlash Console, go to the Engines tab, '
    'and turn on the engine toggle before loading or using models.'
)


def engine_standby_http_error() -> dict[str, Any]:
    """OpenAI-style error body when the inference pipeline is in standby."""
    return {
        'error': {
            'message': ENGINE_STANDBY_USER_MESSAGE,
            'type': 'unavailable_error',
            'code': 503,
            'reason': 'engine_off',
        }
    }


def engine_standby_result() -> dict[str, Any]:
    """Chat-ready style payload when engines are off."""
    return {
        'ready': False,
        'reason': 'engine_off',
        'engine_on': False,
        'message': ENGINE_STANDBY_USER_MESSAGE,
    }


def _restore_target_path(server: dict[str, Any], cfg: dict[str, Any]) -> str:
    """Normalized target path used to detect duplicate engines on one GGUF."""
    try:
        from core.server_boot import resolve_load_target_path

        return resolve_load_target_path(server, cfg=cfg)
    except Exception:
        return ''


def _restore_duplicate_groups(servers: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Group enabled engines that point at the same target file."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for server in servers:
        if not server.get('enabled', True) or server.get('share_gpu') is True:
            continue
        target = _restore_target_path(server, cfg)
        if not target:
            continue
        groups.setdefault(target, []).append(server)
    return {target: rows for target, rows in groups.items() if len(rows) > 1}


def _restore_duplicate_winner(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Prefer the DFlash stack when two profiles share one GGUF."""
    def rank(row: dict[str, Any]) -> tuple[int, str]:
        profile = str(row.get('profile') or '').lower()
        server_id = str(row.get('id') or '').lower()
        if 'dflash' in profile or 'dflash' in server_id:
            return (0, server_id)
        return (1, server_id)

    return sorted(rows, key=rank)[0]


def get_engine_state(server_id: str, *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    config = cfg or load_config()
    entry = get_server(config, server_id) or {}
    return {'engine_on': entry.get('engine_on') is True}


def console_pipeline_active(cfg: dict[str, Any] | None = None) -> bool:
    """True when at least one enabled engine profile is turned on by the user."""
    config = cfg or load_config()
    return any(
        s.get('enabled', True) and s.get('engine_on') is True
        for s in list_servers(config)
    )


def note_user_stopped(server_id: str) -> dict[str, Any]:
    from core.gpu_processes import _forget_external_scan
    from core.runtime import invalidate_status_payload_cache

    _forget_external_scan()
    invalidate_status_payload_cache()
    return update_server_runtime(server_id, engine_on=False)


def note_engine_on(server_id: str) -> dict[str, Any]:
    return update_server_runtime(server_id, engine_on=True)


def note_engine_idle(server_id: str) -> dict[str, Any]:
    # Keep the listener armed, but remove the previous model owner.  An idle
    # router is not being used by the Console or by the last client anymore.
    from core.client_identity import clear_active_clients

    clear_active_clients(server_id)
    return update_server_runtime(
        server_id,
        engine_on=True,
        loaded_by='',
        clear_identity=True,
    )


def note_engine_started(
    server_id: str,
    *,
    loaded_by: str,
    clear_identity: bool = True,
) -> dict[str, Any]:
    """Record the client that just started or armed an engine.

    A new start replaces the previous owner: the saved label and component
    identity belong to the old run, so they must not carry over. Without this,
    an engine the Console starts itself keeps showing yesterday's caller (for
    example ``OneVoice AI``) even when that app is not running.
    """
    from core.client_identity import LABEL_CONSOLE_UI, clear_active_clients

    clear_active_clients(server_id)
    label = str(loaded_by or '').strip() or LABEL_CONSOLE_UI
    return update_server_runtime(
        server_id,
        engine_on=True,
        loaded_by=label,
        clear_identity=clear_identity,
    )


def note_engine_owned_by_console(server_id: str) -> dict[str, Any]:
    """Attribute an engine started or adopted by the Console to the Console."""
    from core.client_identity import LABEL_CONSOLE_UI

    return note_engine_started(server_id, loaded_by=LABEL_CONSOLE_UI)


def note_engine_loaded(
    server_id: str,
    *,
    loaded_by: str | None = None,
    component_key: str | None = None,
    component_label: str | None = None,
    component_role: str | None = None,
) -> dict[str, Any]:
    """Runtime load only — config remembers engine on, not which checkpoint is in VRAM."""
    from core.load_audit import record as _audit

    _audit('load', server_id, loaded_by or component_label or 'unknown')
    if loaded_by or component_key or component_role:
        note_engine_active_client(
            server_id,
            client_label=loaded_by,
            component_key=component_key,
            component_label=component_label,
            component_role=component_role,
        )
    try:
        from core.support_journal import journal_event, note_first_server_started, record_model_event

        note_first_server_started(server_id)
        record_model_event(event='load', server_id=server_id, client=str(loaded_by or ''))
        journal_event('engine', 'checkpoint loaded', server_id=server_id, client=loaded_by or '')
    except Exception:
        pass
    return update_server_runtime(
        server_id,
        engine_on=True,
        loaded_by=loaded_by,
        component_key=component_key,
        component_label=component_label,
        component_role=component_role,
    )


def note_engine_active_client(
    server_id: str,
    *,
    client_label: str | None = None,
    component_key: str | None = None,
    component_label: str | None = None,
    component_role: str | None = None,
) -> dict[str, Any]:
    """Record which client last used this engine (chat, embed, or explicit load)."""
    from core.client_identity import component_identity, set_active_client_label, set_active_component

    label = str(client_label or '').strip()
    sid = str(server_id or '').strip()
    if not sid:
        return {'loaded_by': '', 'loaded_by_changed': False, 'component_changed': False}

    changed = set_active_client_label(sid, label) if label else False
    identity = component_identity(
        component=component_key,
        role=component_role,
        client=label,
    )
    component_changed = set_active_component(
        sid,
        component_key=identity.get('component_key'),
        component_label=component_label or identity.get('component_label'),
        component_role=component_role or identity.get('component_role'),
    ) if identity.get('component_key') else False
    if changed or component_changed:
        from core.runtime import invalidate_status_payload_cache

        invalidate_status_payload_cache()
        try:
            from core.support_journal import journal_event

            journal_event(
                'client',
                'active client changed',
                server_id=sid,
                client=label,
                component=identity.get('component_key') or '',
            )
        except Exception:
            pass
    return {
        'loaded_by': label,
        'loaded_by_changed': changed,
        'component_changed': component_changed,
        **identity,
    }


def release_gpu_checkpoints(server: dict[str, Any]) -> dict[str, Any]:
    """Unload any checkpoints from GPU on a running engine."""
    entry = normalize_server(server)
    host = str(entry.get('host') or '127.0.0.1')
    port = int(entry.get('port') or 0)
    api_url = str(entry.get('api_url') or '')
    if port <= 0 or not tcp_port_open(host, port) or not api_url:
        return {'success': True, 'unloaded': False}
    if is_embedding_server(entry):
        from core.embedding_server import unload_embedding_models

        result = unload_embedding_models(entry)
        result['requires_stop'] = bool(result.get('requires_stop'))
        return result

    unloaded: list[str] = []
    errors: list[str] = []
    loaded = probe_models(api_url)
    for model_id in loaded:
        mid = str(model_id or '').strip()
        if not mid:
            continue
        result = unload_model(api_url=api_url, model_id=mid)
        if result.get('success'):
            unloaded.append(mid)
        elif result.get('error'):
            errors.append(str(result['error']))

    return {
        'success': not errors or bool(unloaded),
        'unloaded': bool(unloaded),
        'models': unloaded,
        'errors': errors or None,
    }


def release_all_gpu_checkpoints(*, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = cfg or load_config()
    results: list[dict[str, Any]] = []
    for server in list_servers(config):
        if not server.get('enabled', True):
            continue
        host = str(server.get('host') or '127.0.0.1')
        port = int(server.get('port') or 0)
        if port <= 0 or not tcp_port_open(host, port):
            continue
        row = release_gpu_checkpoints(server)
        results.append({'server_id': server['id'], **row})
    return results


def release_and_stop_all_managed_engines(*, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Unload checkpoints and stop llama-server for every configured DFlash engine."""
    from core.runtime import stop_server

    config = cfg or load_config()
    results: list[dict[str, Any]] = []
    for server in list_servers(config):
        if not server.get('enabled', True):
            continue
        server_id = str(server.get('id') or '')
        host = str(server.get('host') or '127.0.0.1')
        port = int(server.get('port') or 0)
        api_url = str(server.get('api_url') or '')
        if port <= 0:
            continue
        release_row = release_gpu_checkpoints(server) if tcp_port_open(host, port) else {'success': True, 'unloaded': False}
        stop_row = stop_server(port=port, host=host, api_url=api_url or None) if tcp_port_open(host, port) else {'success': True, 'stopped': False}
        results.append({
            'server_id': server_id,
            'released': release_row,
            'stopped': stop_row,
        })
    return results


def restore_engines(*, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """On Console boot: restore listeners, never configured checkpoints."""
    from core.server_boot import adopt_running_engine, listener_is_ssh_tunnel, start_router_listener
    from core.embedding_server import probe_embedding_models

    config = cfg or load_config()
    results: list[dict[str, Any]] = []
    servers = list_servers(config)
    duplicates = _restore_duplicate_groups(servers, config)
    duplicate_skip: set[str] = set()
    for target, rows in duplicates.items():
        winner = _restore_duplicate_winner(rows)
        for row in rows:
            if str(row.get('id') or '') != str(winner.get('id') or ''):
                duplicate_skip.add(str(row.get('id') or ''))
                logger.warning(
                    'restore_engines: duplicate target %s shared by %s and %s — skipping %s',
                    target,
                    winner.get('id'),
                    row.get('id'),
                    row.get('id'),
                )

    for server in servers:
        if not server.get('enabled', True):
            continue
        server_id = str(server['id'])
        host = str(server.get('host') or '127.0.0.1')
        port = int(server.get('port') or 0)
        api_url = str(server.get('api_url') or '')
        if port <= 0:
            continue

        runtime = get_engine_state(server_id, cfg=config)
        port_open = tcp_port_open(host, port)

        if port_open and listener_is_ssh_tunnel(host, port):
            results.append({
                'server_id': server_id,
                'action': 'blocked_ssh_tunnel',
                'port': port,
                'message': (
                    f'Port {port} is occupied by an SSH tunnel; '
                    'the local engine was not adopted or changed.'
                ),
            })
            continue

        if server_id in duplicate_skip:
            if port_open:
                from core.runtime import stop_server

                stop_server(port=port, host=host, api_url=api_url or None)
            results.append({
                'server_id': server_id,
                'action': 'skipped_duplicate_target',
                'target_path': _restore_target_path(server, config),
            })
            continue

        if not runtime.get('engine_on'):
            if port_open:
                from core.runtime import stop_server

                stop_server(port=port, host=host, api_url=api_url or None)
                results.append({'server_id': server_id, 'action': 'stopped_orphan'})
            else:
                results.append({'server_id': server_id, 'action': 'skipped_engine_off'})
            continue

        if port_open and is_embedding_server(server):
            # Legacy Console builds started the embedding model directly with
            # -m.  Replace that listener with the router so the model can load
            # on demand and sleep after idle time.
            from core.embedding_server import embedding_router_status
            from core.runtime import stop_server

            if embedding_router_status(api_url) is None:
                stop_server(port=port, host=host, api_url=api_url or None)
                port_open = False

        if port_open:
            adopt = adopt_running_engine(server, cfg=config)
            # Startup must leave GPU memory clear. The user can load a model
            # explicitly from the Models tab after the listener is ready.
            loaded = (
                probe_embedding_models(api_url)
                if is_embedding_server(server) and api_url
                else probe_models(api_url) if api_url else []
            )
            if loaded and config.get('keep_models_loaded_on_exit') is True:
                # The previous API kept its engines on exit (API restart): the
                # model is still in use (agents, OneVoice), so keep it loaded.
                note_engine_on(server_id)
                results.append({
                    'server_id': server_id,
                    'action': 'adopted_loaded',
                    'models': loaded,
                    'release': {'success': True, 'unloaded': False, 'kept': True, 'models': loaded},
                    **adopt,
                })
                continue
            if loaded:
                release = release_gpu_checkpoints(server)
            else:
                release = {'success': True, 'unloaded': False, 'models': []}
            note_engine_idle(server_id)
            action = 'adopted_idle'
            results.append({
                'server_id': server_id,
                'action': action,
                'models': loaded or None,
                'release': release,
                **adopt,
            })
            continue

        if config.get('lazy_router_start', True) is not False:
            # Ilan 16 Dec 2026: nothing starts with the Console (default). The
            # listener and model come up when a client asks for this engine.
            results.append({'server_id': server_id, 'action': 'lazy_listener_deferred'})
            continue

        if is_embedding_server(server):
            # Embedding engines load their weights with the process, so an
            # armed engine has to be listening again after a restart: clients
            # (OneVoice/MuninnDB) call the engine port directly.
            from core.embedding_server import start_embedding_server

            started = start_embedding_server(server, cfg=config)
            if started.get('success'):
                note_engine_owned_by_console(server_id)
                results.append({
                    'server_id': server_id,
                    'action': 'started_embedding',
                    **started,
                })
            else:
                results.append({
                    'server_id': server_id,
                    'action': 'embedding_start_failed',
                    **started,
                })
            continue

        started = start_router_listener(server, cfg=config)
        if started.get('success'):
            # Start the router only; never repopulate GPU memory during a
            # Console restart.  The listener has no active client or model
            # owner until an explicit load/chat request arrives.
            note_engine_idle(server_id)
            results.append({'server_id': server_id, 'action': 'restarted_listener', **started})
            time.sleep(1.5)
        else:
            results.append({'server_id': server_id, 'action': 'restart_failed', **started})

    return results
