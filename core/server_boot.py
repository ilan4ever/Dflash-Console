"""Spawn and track llama-server via start_llama_server.ps1."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from core.config import (
    effective_parallel_slots,
    get_dflash_root,
    is_embedding_server,
    normalize_hardware_settings,
    normalize_inference_settings,
    normalize_load_settings,
    normalize_server,
)
from core.llama_engine import engine_binary
from core.memory_guardrails import plan_engine_gpu_launch
from core.log_utils import rotate_log
from core.model_presets import (
    dflash_draft_disabled,
    effective_server_profile,
    flash_attention_on,
    infer_profile_from_path,
    model_id_from_path,
    preset_path_for,
    profile_requires_draft,
    profile_uses_jinja,
    sanitize_preset_model_id,
    server_cache_types,
    write_server_preset,
)
from core.runtimes import runtime_process_identity_tokens
from core.net_listeners import pid_listening_on_port

_started_launch: dict[int, dict[str, Any]] = {}
_started_processes: dict[int, subprocess.Popen] = {}
_boot_lock = threading.Lock()
_port_locks: dict[int, threading.RLock] = {}
_port_locks_guard = threading.Lock()
_boot_attempt_at: dict[int, float] = {}
_checkpoint_load_lock = threading.Lock()

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / 'logs'


def _resolve_pwsh_exe() -> str:
    override = str(os.environ.get('PWSH_PATH', '')).strip()
    if override and Path(override).is_file():
        return override
    candidates = [
        Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'PowerShell' / '7' / 'pwsh.exe',
        Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'PowerShell' / '7' / 'pwsh.exe',
        Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'WindowsPowerShell' / 'v1.0' / 'powershell.exe',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return 'powershell.exe'


def router_start_script(dflash_root: Path) -> Path:
    """Engine launcher: PowerShell on Windows, bash companion elsewhere."""
    name = 'start_llama_server.ps1' if sys.platform == 'win32' else 'start_llama_server.sh'
    return dflash_root / 'scripts' / name


def register_started_launch(port: int, signature: dict[str, Any]) -> None:
    _started_launch[int(port)] = dict(signature)


def register_started_process(port: int, process: subprocess.Popen) -> None:
    with _port_locks_guard:
        _started_processes[int(port)] = process


def get_started_process(port: int) -> subprocess.Popen | None:
    with _port_locks_guard:
        process = _started_processes.get(int(port))
        if process is not None and process.poll() is not None:
            _started_processes.pop(int(port), None)
            return None
        return process


def forget_started_process(port: int) -> None:
    with _port_locks_guard:
        _started_processes.pop(int(port), None)


def terminate_process_tree(process: subprocess.Popen | None) -> bool:
    if process is None or process.poll() is not None:
        return False
    try:
        if sys.platform == 'win32':
            subprocess.run(
                ['taskkill', '/F', '/T', '/PID', str(process.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        else:
            os.killpg(process.pid, 15)
        process.wait(timeout=10)
        return True
    except (OSError, subprocess.TimeoutExpired):
        return False


def terminate_started_process(port: int) -> bool:
    process = get_started_process(port)
    result = terminate_process_tree(process)
    forget_started_process(port)
    return result


def _port_lock(port: int) -> threading.RLock:
    with _port_locks_guard:
        return _port_locks.setdefault(int(port), threading.RLock())


# A cold llama-server boot can take longer than a minute. A second load for the
# same port waits out the one already running instead of failing the caller.
_BOOT_JOIN_TIMEOUT_SECONDS = 150.0


def _acquire_port_boot(port: int) -> tuple[threading.RLock, bool] | None:
    """Take the per-port boot lock, waiting when another boot already holds it.

    The boolean is true when this caller waited for an in-progress boot.
    """
    lock = _port_lock(port)
    if lock.acquire(blocking=False):
        return lock, False
    if not lock.acquire(timeout=_BOOT_JOIN_TIMEOUT_SECONDS):
        return None
    return lock, True


def port_lock_for(port: int) -> threading.RLock:
    return _port_lock(port)


def wait_for_port_closed(host: str, port: int, *, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + max(0.1, float(timeout))
    while time.monotonic() < deadline:
        if not _tcp_port_open(host, port):
            return True
        time.sleep(0.1)
    return not _tcp_port_open(host, port)


def _cleanup_failed_process(port: int, host: str, process: subprocess.Popen | None = None) -> None:
    terminate_process_tree(process or get_started_process(port))
    forget_started_process(port)
    wait_for_port_closed(host, port)


def _windows_process_details(pid: int) -> tuple[str, str] | None:
    try:
        import psutil

        proc = psutil.Process(int(pid))
        name = str(proc.name() or '')
        try:
            command = ' '.join(str(part) for part in (proc.cmdline() or []))
        except (psutil.Error, OSError):
            command = ''
        return name, command
    except Exception:
        pass
    # No psutil in the runtime bundle: reuse the shared Win32_Process snapshot.
    # The old per-PID PowerShell query costs seconds per process, and the boot
    # orphan sweep asks about every listener, which delayed engine restore by
    # well over a minute.
    try:
        from core.gpu_processes import _query_process_details

        row = _query_process_details([int(pid)]).get(int(pid)) or {}
        if row:
            return str(row.get('process_name') or ''), str(row.get('command_line') or '')
    except Exception:
        pass
    query = (
        f"(Get-CimInstance Win32_Process -Filter \"ProcessId={int(pid)}\" "
        "| Select-Object Name,CommandLine | ConvertTo-Json -Compress)"
    )
    try:
        result = subprocess.run(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', query],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        import json

        details = json.loads(result.stdout)
        if not isinstance(details, dict):
            return None
        return str(details.get('Name') or ''), str(details.get('CommandLine') or '')
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None


def managed_process_identity(pid: int) -> bool:
    """Return whether a Windows process looks like a Console-managed engine.

    Matches the shared runtime process-identity token set (llama-server by
    default, plus tokens contributed by registered adapters such as Piper).
    """
    if sys.platform != 'win32':
        return True
    details = _windows_process_details(pid)
    if details is None:
        return False
    name, command = details
    hay = f'{name} {command}'.lower()
    tokens = tuple(str(token).lower() for token in runtime_process_identity_tokens())
    return any(token in hay for token in tokens)


def _posix_process_details(pid: int) -> tuple[str, str] | None:
    """(name, command line) of a process on Linux (/proc) or macOS (ps)."""
    proc = Path('/proc') / str(int(pid))
    try:
        name = (proc / 'comm').read_text(encoding='utf-8', errors='replace').strip()
        command = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode('utf-8', errors='replace').strip()
        return name, command
    except OSError:
        pass
    try:
        result = subprocess.run(
            ['ps', '-o', 'comm=', '-o', 'args=', '-p', str(int(pid))],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = result.stdout.strip()
    if result.returncode != 0 or not text:
        return None
    name, _sep, command = text.partition(' ')
    return name, command.strip()


# A bare product name, not a marker of a process this Console started: the
# user's own Ollama install must never be swept as an orphan.
_ORPHAN_SWEEP_IGNORED_TOKENS = frozenset({'ollama'})


def orphan_sweep_candidate(pid: int) -> bool:
    """Whether the startup sweep may stop the listener owned by ``pid``.

    On Windows this is ``managed_process_identity``. Elsewhere that check
    accepts every process (stop and adopt act on engines it cannot name),
    which is far too broad for a sweep that runs unasked at every start: on
    Linux it stopped any loopback listener of the user, another Console's API
    and LM Studio included. So off Windows the sweep needs a Console engine
    marker in the command line, and never touches a Console API process.
    """
    if sys.platform == 'win32':
        return managed_process_identity(pid)
    details = _posix_process_details(pid)
    if details is None:
        return False
    name, command = details
    hay = f'{name} {command}'.lower()
    if 'api.app:app' in hay:
        return False
    tokens = tuple(
        str(token).lower()
        for token in runtime_process_identity_tokens()
        if str(token).strip() and str(token).lower() not in _ORPHAN_SWEEP_IGNORED_TOKENS
    )
    return any(token in hay for token in tokens)


_SSH_FORWARD_PROCESS_NAMES = frozenset({'ssh.exe', 'plink.exe', 'putty.exe'})


def _is_ssh_forward_process(pid: int) -> bool:
    """Return whether a listener process is an SSH local/remote forward."""
    if sys.platform != 'win32':
        return False
    details = _windows_process_details(pid)
    if details is None:
        return False
    name, command = details
    process_name = Path(str(name or '').replace('\\', '/')).name.lower()
    if process_name not in _SSH_FORWARD_PROCESS_NAMES:
        return False
    tokens = str(command or '').replace('"', ' ').lower().split()
    return any(
        token in {'-l', '-r', '-d', '--localforward', '--remote-forward', '--dynamic-forward'}
        or token.startswith(('-l', '-r', '-d'))
        for token in tokens
    )


def listener_is_ssh_tunnel(host: str, port: int) -> bool:
    """True when an SSH port forward, rather than an engine, owns ``port``."""
    if int(port or 0) <= 0 or not _tcp_port_open(host, port):
        return False
    pid = listener_pid(host, port)
    return pid is not None and _is_ssh_forward_process(pid)


def listener_is_managed_engine(host: str, port: int) -> bool:
    """True when the process listening on ``port`` is a Console llama/runtime engine."""
    if int(port or 0) <= 0:
        return False
    if not _tcp_port_open(host, port):
        return False
    pid = listener_pid(host, port)
    # A forwarded production llama API can look exactly like a local
    # llama-server over HTTP. Process identity must win for SSH forwards, or
    # the Console will adopt the remote engine as one of its local engines.
    if pid is not None and _is_ssh_forward_process(pid):
        return False
    if pid is not None and managed_process_identity(pid):
        return True
    # Ask the engine itself first. A Windows process lookup starts PowerShell
    # and can sit for many seconds even when the model is already loaded.
    try:
        from core.runtime import _fetch_models_payload
    except Exception:
        _fetch_models_payload = None  # type: ignore
    if _fetch_models_payload is not None:
        api_url = f'http://{host}:{int(port)}/v1'
        if _is_llama_compatible_models_payload(_fetch_models_payload(api_url)):
            return True
    return False


def _sync_server_listen_port(server: dict[str, Any], port: int, host: str) -> None:
    server['port'] = int(port)
    server['api_url'] = f'http://{host}:{int(port)}/v1'


def ensure_managed_listen_port(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep this engine on a port we can actually bind.

    A live port is not enough — Wondershare (and similar apps) often sit on
    8090. If a foreign process owns the configured port, move the profile to a
    free port and persist the change so chat can start llama-server.
    """
    from core.config import apply_server_listen_port, load_config, suggest_server_port

    entry = normalize_server(server)
    server_id = str(entry.get('id') or '').strip()
    host = str(entry.get('host') or '127.0.0.1').strip() or '127.0.0.1'
    port = int(entry.get('port') or 0)
    if not server_id or port <= 0:
        return {'success': False, 'error': 'invalid server', 'port': port}

    if not _tcp_port_open(host, port):
        return {'success': True, 'port': port, 'reason': 'free'}
    if listener_is_ssh_tunnel(host, port):
        return {
            'success': False,
            'error': (
                f'port {port} is occupied by an SSH tunnel. '
                'Close that local forward or choose a different tunnel port before starting this engine.'
            ),
            'port': port,
            'reason': 'ssh_tunnel',
        }
    if listener_is_managed_engine(host, port):
        return {'success': True, 'port': port, 'reason': 'ours'}

    config = cfg if cfg is not None else load_config()
    new_port = int(suggest_server_port(cfg=config))
    if new_port <= 0 or new_port == port:
        return {
            'success': False,
            'error': f'port {port} is in use by an unmanaged process',
            'port': port,
            'reason': 'foreign',
        }

    persist = False
    try:
        applied = apply_server_listen_port(server_id, new_port, cfg=config, persist=True)
        persist = bool(applied.get('success'))
    except ValueError:
        apply_server_listen_port(server_id, new_port, cfg=config, persist=False)
    _sync_server_listen_port(server, new_port, host)
    return {
        'success': True,
        'port': new_port,
        'previous_port': port,
        'reason': 'rebound',
        'persisted': persist,
        'api_url': str(server.get('api_url') or ''),
    }


def get_started_launch(port: int) -> dict[str, Any]:
    return dict(_started_launch.get(int(port)) or {})



def _is_llama_compatible_models_payload(
    models: list[dict[str, Any]],
    *,
    expected_model_id: str | None = None,
) -> bool:
    """True when /v1/models looks like llama.cpp / our router (not a foreign API)."""
    if not models:
        return False
    expected = str(expected_model_id or '').strip().lower()
    for entry in models:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get('id') or entry.get('model') or '').strip()
        owned = str(entry.get('owned_by') or '').strip().lower()
        if 'llama' in owned or owned in {'llamacpp', 'llama.cpp', 'llama-cpp'}:
            return True
        if expected and model_id.lower() == expected:
            return True
        status = entry.get('status')
        if isinstance(status, dict) and str(status.get('value') or '').strip():
            # llama-server router entries expose status.value (loaded/unloaded/...)
            return True
        meta = entry.get('meta')
        if isinstance(meta, dict) and meta.get('n_ctx'):
            return True
    return False


def adopt_running_engine(server: dict[str, Any], *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Track an engine process Console did not spawn (e.g. after Console restart).

    PID ownership can flake when psutil is missing and the listen map is slow.
    If the configured api_url still returns a llama-compatible /v1/models payload,
    adopt it anyway — only refuse when the port is clearly a foreign API.
    """
    from core.runtime import _fetch_models_payload

    entry = normalize_server(server)
    port = int(entry['port'] or 0)
    host = str(entry['host'] or '127.0.0.1')
    if port <= 0:
        return {'success': False, 'adopted': False, 'error': 'invalid port'}
    if not _tcp_port_open(host, port):
        return {'success': False, 'adopted': False, 'port': port}
    if listener_is_ssh_tunnel(host, port):
        return {
            'success': False,
            'adopted': False,
            'port': port,
            'error': 'configured port is occupied by an SSH tunnel, not a local engine',
        }

    api_url = str(entry.get('api_url') or '').strip()
    models = _fetch_models_payload(api_url) if api_url else []
    llama_api = _is_llama_compatible_models_payload(
        models,
        expected_model_id=str(entry.get('model_id') or '') or None,
    )

    # Prefer the fast /v1/models probe. PID ownership via PowerShell/netstat can
    # take multiple seconds and flakes when psutil is missing — only pay that
    # cost when the API probe did not prove llama-compatibility.
    pid = None
    managed = False
    if not llama_api:
        pid = listener_pid(host, port)
        managed = pid is not None and managed_process_identity(pid)
        if not managed:
            return {
                'success': False,
                'adopted': False,
                'port': port,
                'error': 'configured port is open but is not owned by a managed llama engine',
            }
    if not api_url or not models:
        return {
            'success': False,
            'adopted': False,
            'port': port,
            'error': 'configured port is open but does not expose a compatible model API',
        }
    if not llama_api and not managed:
        return {
            'success': False,
            'adopted': False,
            'port': port,
            'error': 'configured port is open but does not expose a compatible model API',
        }

    # plan_engine_gpu_launch hits GPU enumeration (~1–4s). Skip when this port
    # is already tracked from a prior adopt/start in this process.
    cached = _started_launch.get(int(port))
    if cached:
        note_boot_cycle_end(port)
        return {
            'success': True,
            'adopted': True,
            'port': port,
            'pid': pid,
            'identity': 'managed' if managed else 'llama-api',
            'cached': True,
        }

    launch = plan_engine_gpu_launch(entry, cfg or {})
    if is_embedding_server(entry):
        from core.embedding_server import _launch_signature as embedding_launch_signature

        signature = embedding_launch_signature(entry, launch)
    else:
        signature = _launch_signature(entry, launch, cfg=cfg)
    _started_launch[port] = dict(signature)
    note_boot_cycle_end(port)
    return {
        'success': True,
        'adopted': True,
        'port': port,
        'pid': pid,
        'identity': 'managed' if managed else 'llama-api',
    }


def clear_server_tracking(port: int) -> None:
    _started_launch.pop(int(port), None)
    _boot_attempt_at.pop(int(port), None)
    forget_started_process(port)


def note_boot_cycle_end(port: int) -> None:
    """Clear stale boot-in-progress tracking after load completes or model eject."""
    _boot_attempt_at.pop(int(port), None)


def recent_boot_attempt(port: int, *, window_seconds: float = 120.0) -> bool:
    last = float(_boot_attempt_at.get(int(port)) or 0.0)
    return last > 0 and (time.time() - last) <= window_seconds


def _tcp_port_open(host: str, port: int) -> bool:
    import socket

    try:
        with socket.create_connection((host, int(port)), timeout=1.0):
            return True
    except OSError:
        return False


def listener_pid(host: str, port: int) -> int | None:
    return pid_listening_on_port(int(port), host)


def _launch_signature(
    server: dict[str, Any],
    launch: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    idle_minutes = int(server.get('idle_unload_minutes') or 0)
    # Idle unload applies only to this Console-owned llama-server listener — never
    # external apps (LM Studio, Ollama, etc.).
    idle_seconds = 0 if idle_minutes <= 0 else idle_minutes * 60
    if server.get('share_gpu') is True:
        # The Console unloads shared-card models itself: a sleeping llama-server
        # would reload on the next request without the budget check.
        idle_seconds = 0
    load = normalize_load_settings(server.get('load_settings'))
    hardware = normalize_hardware_settings((cfg or {}).get('hardware_settings'))
    infer = normalize_inference_settings(server.get('inference_settings'))
    _cache_k, cache_v = server_cache_types(server, effective_server_profile(server, cfg=cfg))
    return {
        'context': int(server.get('context_size') or 8192),
        'main_gpu': int(launch.get('main_gpu') or 0),
        'split_mode': str(launch.get('split_mode') or 'none'),
        'tensor_split': str(launch.get('tensor_split') or ''),
        'idle_unload_seconds': idle_seconds,
        'profile': str(server.get('profile') or ''),
        'gpu_layers': int(load.get('gpu_layers') or 99),
        'cpu_threads': int(load.get('cpu_threads') or 9),
        'eval_batch_size': int(load.get('eval_batch_size') or 2048),
        'physical_batch_size': int(load.get('physical_batch_size') or 512),
        # Same rule as the preset: the router's --flash-attn wins over the preset's fa.
        'flash_attention': flash_attention_on(load, cache_v),
        'parallel_slots': effective_parallel_slots(server),
        'kv_unified': load.get('kv_unified') is True,  # a change restarts the router
        'offload_kv_cache_to_gpu': hardware.get('offload_kv_cache_to_gpu') is not False,
        'model_id': str(server.get('model_id') or ''),
        'reasoning_effort': str(infer.get('reasoning_effort') or 'auto'),
        'router_mode': True,
    }


def _spawn_detached(
    cmd: list[str],
    *,
    log_path: Path,
    cwd: Path,
    handle_key: str = '',
    port: int | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.Popen:
    """Start engine; break away from Console job so restarts do not kill it."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open('a', encoding='utf-8')
    popen_kwargs: dict[str, Any] = {
        'cwd': str(cwd),
        'stdout': log_file,
        'stderr': subprocess.STDOUT,
        'stdin': subprocess.DEVNULL,
    }
    if env:
        popen_kwargs['env'] = {**os.environ, **env}
    if sys.platform == 'win32':
        create_no_window = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        create_breakaway_from_job = 0x01000000
        popen_kwargs['creationflags'] = create_no_window | create_breakaway_from_job
    else:
        popen_kwargs['start_new_session'] = True
    try:
        process = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        # WinError 5 (ERROR_ACCESS_DENIED): the Console is running inside a
        # Windows Job object that does not allow breakaway (e.g. launched from
        # the Electron desktop shell). Retry without CREATE_BREAKAWAY_FROM_JOB
        # so engines can still start; the engine then shares our job lifetime.
        if sys.platform == 'win32' and getattr(exc, 'winerror', None) == 5 and popen_kwargs.get('creationflags'):
            popen_kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            try:
                process = subprocess.Popen(cmd, **popen_kwargs)
            except Exception:
                log_file.close()
                raise
        else:
            log_file.close()
            raise
    except Exception:
        log_file.close()
        raise
    log_file.close()
    if port is not None:
        register_started_process(port, process)
    return process


def _linux_router_cmd(
    entry: dict[str, Any],
    *,
    preset_path: Path,
    signature: dict[str, Any],
    dflash_root: Path,
) -> list[str]:
    """Same router launch as the PowerShell path, via scripts/start_llama_server.sh."""
    cmd = [
        'bash',
        str(router_start_script(dflash_root)),
        '--router-mode',
        '--models-preset', str(preset_path),
        '--port', str(entry['port']),
        '--host', str(entry['host']),
        '--context-size', str(signature['context']),
        '--idle-unload-seconds', str(signature['idle_unload_seconds']),
        '--main-gpu', str(signature['main_gpu']),
        '--split-mode', str(signature['split_mode']),
        '--ngl', str(signature['gpu_layers']),
        '--threads', str(signature['cpu_threads']),
        '--batch', str(signature['eval_batch_size']),
        '--ubatch', str(signature['physical_batch_size']),
        '--flash-attn', 'on' if signature['flash_attention'] else 'off',
        '--kv-offload', 'on' if signature.get('offload_kv_cache_to_gpu', True) else 'off',
        '--parallel', str(signature.get('parallel_slots') or 4),
    ]
    if signature['tensor_split']:
        cmd.extend(['--tensor-split', signature['tensor_split']])
    reasoning_effort = str(signature.get('reasoning_effort') or 'auto')
    if reasoning_effort != 'auto':
        cmd.extend(['--reasoning-effort', reasoning_effort])
    if is_embedding_server(entry):
        cmd.append('--models-autoload')
    if not profile_uses_jinja(entry.get('profile')):
        cmd.append('--no-jinja')
    return cmd


def _spawn_router(
    entry: dict[str, Any],
    *,
    preset_path: Path,
    signature: dict[str, Any],
    log_path: Path,
) -> subprocess.Popen:
    from core.config import load_config
    from core.gpu_lock import hidden_reserved_env

    dflash_root = get_dflash_root()
    env = hidden_reserved_env(
        load_config().get('hardware_settings'),
        int(signature['main_gpu']),
        str(signature['split_mode']),
    )
    if sys.platform != 'win32':
        return _spawn_detached(
            _linux_router_cmd(entry, preset_path=preset_path, signature=signature, dflash_root=dflash_root),
            log_path=log_path,
            cwd=dflash_root,
            handle_key=str(entry['id']),
            port=int(entry['port']),
            env=env,
        )
    script = router_start_script(dflash_root)
    cmd = [
        _resolve_pwsh_exe(),
        '-NoProfile',
        '-ExecutionPolicy',
        'Bypass',
        '-File',
        str(script),
        '-RouterMode',
        '-ModelsPreset',
        str(preset_path),
        '-Port',
        str(entry['port']),
        '-HostAddress',
        str(entry['host']),
        '-ContextSize',
        str(signature['context']),
        '-IdleUnloadSeconds',
        str(signature['idle_unload_seconds']),
        '-MainGpu',
        str(signature['main_gpu']),
        '-SplitMode',
        str(signature['split_mode']),
        '-GpuLayers',
        str(signature['gpu_layers']),
        '-CpuThreads',
        str(signature['cpu_threads']),
        '-EvalBatch',
        str(signature['eval_batch_size']),
        '-PhysicalBatch',
        str(signature['physical_batch_size']),
        '-FlashAttention',
        'on' if signature['flash_attention'] else 'off',
        '-KvOffload',
        'on' if signature.get('offload_kv_cache_to_gpu', True) else 'off',
        '-Parallel',
        str(signature.get('parallel_slots') or 4),
    ]
    if signature['tensor_split']:
        cmd.extend(['-TensorSplit', signature['tensor_split']])
    reasoning_effort = str(signature.get('reasoning_effort') or 'auto')
    if reasoning_effort != 'auto':
        cmd.extend(['-ReasoningEffort', reasoning_effort])
    if is_embedding_server(entry):
        # Direct embedding clients call the engine port without going through
        # the Console proxy.  Let the router load the model itself on the first
        # /v1/embeddings request, and sleep after the idle timeout.
        cmd.append('-ModelsAutoload')
    if not profile_uses_jinja(entry.get('profile')):
        cmd.append('-NoJinja')

    return _spawn_detached(
        cmd,
        log_path=log_path,
        cwd=dflash_root,
        handle_key=str(entry['id']),
        port=int(entry['port']),
        env=env,
    )


def _port_bindable(host: str, port: int) -> tuple[bool, str | None]:
    import socket

    if port <= 0:
        return False, 'invalid port'
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, int(port)))
        return True, None
    except OSError as exc:
        winerr = getattr(exc, 'winerror', None)
        if winerr == 10013 or 'access' in str(exc).lower():
            return False, (
                f'Port {port} is blocked by Windows (Hyper-V reserved range). '
                f'Change the engine port in config.json — try 8301+ or 8088.'
            )
        if _tcp_port_open(host, port):
            return False, f'Port {port} is already in use'
        return False, f'Port {port} cannot bind: {exc}'


def _ensure_listener_port_free(entry: dict[str, Any]) -> bool:
    from core.runtime import stop_server

    port = int(entry.get('port') or 0)
    host = str(entry.get('host') or '127.0.0.1')
    api_url = str(entry.get('api_url') or '')
    if port <= 0 or not _tcp_port_open(host, port):
        return True
    pid = listener_pid(host, port)
    if pid is None or not managed_process_identity(pid):
        return False
    result = stop_server(port=port, host=host, api_url=api_url)
    return bool(result.get('success')) and wait_for_port_closed(host, port)


def start_router_listener(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    skip_preset_write: bool = False,
) -> dict[str, Any]:
    """Start one router listener at a time for each configured port."""
    port_info = ensure_managed_listen_port(server, cfg=cfg)
    if not port_info.get('success'):
        return port_info
    entry = normalize_server(server)
    port = int(entry.get('port') or 0)
    if port <= 0 or not entry.get('id'):
        return {'success': False, 'error': 'invalid server'}
    acquired = _acquire_port_boot(port)
    if acquired is None:
        return {
            'success': False,
            'error': 'timed out waiting for the model server to finish starting',
            'port': port,
        }
    lock, joined = acquired
    try:
        if joined and _tcp_port_open(str(entry.get('host') or '127.0.0.1'), port):
            return {'success': True, 'port': port, 'joined_boot': True}
        return _start_router_listener_locked(entry, cfg=cfg, skip_preset_write=skip_preset_write)
    finally:
        lock.release()


def _start_router_listener_locked(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    skip_preset_write: bool = False,
) -> dict[str, Any]:
    """Start llama-server router on the configured port without loading a model."""
    entry = normalize_server(server)
    server_id = entry['id']
    port = int(entry['port'] or 0)
    host = str(entry['host'] or '127.0.0.1')
    model_id = str(entry.get('model_id') or '').strip()
    if port <= 0 or not server_id:
        return {'success': False, 'error': 'invalid server'}

    stack_check = validate_dflash_stack(entry, cfg=cfg)
    if not stack_check.get('valid'):
        return stack_check

    bindable, bind_error = _port_bindable(host, port)
    if not bindable:
        from core.load_progress import mark_boot_failed

        mark_boot_failed(server_id, bind_error or f'port {port} unavailable')
        note_boot_cycle_end(port)
        return {'success': False, 'error': bind_error or f'port {port} unavailable', 'port': port}

    launch = plan_engine_gpu_launch(entry, cfg or {})
    signature = _launch_signature(entry, launch, cfg=cfg)

    try:
        if skip_preset_write:
            preset_path = preset_path_for(server_id)
            if not preset_path.is_file():
                raise ValueError(f'preset not found: {preset_path}')
        else:
            preset_path = write_server_preset(entry, cfg=cfg)
    except ValueError as exc:
        return {'success': False, 'error': str(exc), 'port': port}

    dflash_root = get_dflash_root(cfg)
    script = router_start_script(dflash_root)
    if not script.is_file():
        return {'success': False, 'error': f'start script not found: {script}'}

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f'{server_id}.log'
    if not _ensure_listener_port_free(entry):
        return {'success': False, 'error': f'could not free port {port}', 'port': port}
    rotate_log(log_path)
    with log_path.open('a', encoding='utf-8') as log_file:
        log_file.write(f"\n=== boot {time.strftime('%Y-%m-%d %H:%M:%S')} profile={entry['profile']} router=1 idle=1 ===\n")
        log_file.flush()

    process: subprocess.Popen | None = None
    try:
        process = _spawn_router(entry, preset_path=preset_path, signature=signature, log_path=log_path)
    except Exception as exc:
        _cleanup_failed_process(port, host, process)
        return {'success': False, 'error': str(exc), 'port': port}

    from core.load_progress import boot_failure_message, mark_boot_failed, read_log_tail

    for _ in range(120):
        if _tcp_port_open(host, port):
            with log_path.open('a', encoding='utf-8') as ready_log:
                ready_log.write(f"=== router idle ready {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
            _started_launch[port] = dict(signature)
            note_boot_cycle_end(port)
            return {'success': True, 'port': port, 'log_file': str(log_path), 'router_idle': True}
        failure = boot_failure_message(read_log_tail(server_id))
        if failure:
            mark_boot_failed(server_id, failure)
            _cleanup_failed_process(port, host, process)
            note_boot_cycle_end(port)
            return {'success': False, 'error': failure, 'port': port, 'log_file': str(log_path)}
        time.sleep(1.0)

    mark_boot_failed(server_id, f'timed out waiting for port {port}')
    _cleanup_failed_process(port, host, process)
    note_boot_cycle_end(port)
    return {'success': False, 'error': f'timed out waiting for port {port}', 'port': port, 'log_file': str(log_path)}


def eject_to_router_idle(server: dict[str, Any], *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stop a legacy direct -m server and bring up router mode with no model loaded."""
    from core.runtime import router_unload_available, stop_server

    entry = normalize_server(server)
    port = int(entry['port'] or 0)
    host = str(entry['host'] or '127.0.0.1')
    api_url = str(entry.get('api_url') or '')

    if port <= 0:
        return {'success': False, 'error': 'invalid port'}

    if router_unload_available(api_url):
        return {'success': False, 'error': 'router unload API already available'}

    stop_result = stop_server(port=port, host=host, api_url=api_url)
    if not stop_result.get('success'):
        return stop_result
    return start_router_listener(entry, cfg=cfg)


def resolve_checkpoint_load_id(
    server: dict[str, Any],
    *,
    model_path: str | None = None,
    model_id: str | None = None,
) -> str:
    entry = normalize_server(server)
    custom_path = str(model_path or entry.get('adhoc_model_path') or '').strip()
    if custom_path:
        path_obj = Path(custom_path)
        if path_obj.is_file():
            return sanitize_preset_model_id(model_id or model_id_from_path(path_obj), path_obj)
    if model_id:
        return sanitize_preset_model_id(model_id, entry.get('target_path'))
    return sanitize_preset_model_id(entry.get('model_id'), entry.get('target_path'))


def _checkpoint_tokens(value: str) -> set[str]:
    token = str(value or '').strip().lower().replace('\\', '/')
    if not token:
        return set()
    if token.startswith('library-file:'):
        token = token.split(':', 1)[1].strip()
    names = {token}
    base = token.rsplit('/', 1)[-1]
    if base:
        names.add(base)
        stem = base[:-5] if base.endswith('.gguf') else base
        names.add(stem)
        names.add(stem.replace('_', '-'))
    return {row for row in names if row}


def _checkpoint_id_loaded(load_id: str, loaded_ids: list[str]) -> bool:
    wanted = _checkpoint_tokens(load_id)
    if not wanted:
        return False
    have: set[str] = set()
    for row in loaded_ids:
        have |= _checkpoint_tokens(str(row or ''))
    return bool(wanted & have)


def _normalize_model_path(path: str | Path) -> str:
    try:
        return str(Path(path).expanduser().resolve()).lower()
    except OSError:
        return str(path).replace('\\', '/').lower()


def checkpoints_match(path_a: str, path_b: str) -> bool:
    """True when two GGUF paths refer to the same checkpoint (exact path or same name+size)."""
    left = str(path_a or '').strip()
    right = str(path_b or '').strip()
    if not left or not right:
        return False
    if _normalize_model_path(left) == _normalize_model_path(right):
        return True
    left_path = Path(left).expanduser()
    right_path = Path(right).expanduser()
    if left_path.name.lower() != right_path.name.lower():
        return False
    try:
        if left_path.is_file() and right_path.is_file():
            return left_path.stat().st_size == right_path.stat().st_size
    except OSError:
        pass
    return left_path.name.lower() == right_path.name.lower()


_FAMILY_NOISE = re.compile(
    r'^(i?q\d.*|qat|quant|quantized|compressed|gguf|it|instruct|dflash\d?|mtp|bf16|f16|fp16|f32|ud|xl|xxs|xs|[ksml]|\d+)$'
)
_FAMILY_SIZE = re.compile(r'^\d+(\.\d+)?b$')


def model_family_key(path_or_id: str) -> str:
    """Name of the base model without quant/variant words, e.g. ``gemma-31b``.

    ``gemma-4-31B_q4_0-it.gguf`` and ``Gemma-31B-it-quant.gguf`` are two files
    of the same Gemma 31B. Empty when the name has no parameter-size token, so
    unrelated names never collide.
    """
    name = Path(str(path_or_id or '').replace('\\', '/')).name.lower()
    if name.endswith('.gguf'):
        name = name[:-5]
    tokens = [t for t in re.split(r'[-_\s]+', name) if t and not _FAMILY_NOISE.match(t)]
    if not any(_FAMILY_SIZE.match(t) for t in tokens):
        return ''
    return '-'.join(tokens)


def _engine_card_index(server: dict[str, Any], cfg: dict[str, Any]) -> int | None:
    """GPU index an engine is pinned to; ``None`` when it is not a single known card."""
    raw = str(server.get('gpu_device') or '').strip().lower()
    if raw.isdigit():
        return int(raw)
    return None


def duplicate_load_detail(elsewhere: dict[str, Any]) -> dict[str, Any]:
    """Structured duplicate-load payload with a concrete server id agents can target."""
    server_id = str(elsewhere.get('server_id') or '').strip()
    label = str(elsewhere.get('label') or server_id or 'another engine').strip()
    port = int(elsewhere.get('port') or 0)
    port_text = f' (port {port})' if port else ''
    use_hint = (
        f'Use {server_id} instead — POST /api/servers/{server_id}/v1/chat/completions'
        if server_id
        else 'Unload the other copy before loading again.'
    )
    from core.load_refusal import build_refusal

    refusal = build_refusal(
        'same_model_running',
        (
            f'Refused: the same model is already loaded on {label}{port_text}. {use_hint}'
        ),
        card=elsewhere.get('card'),
        card_name=str(elsewhere.get('cardName') or ''),
        free_gb=elsewhere.get('freeGB'),
        need_gb=elsewhere.get('needGB'),
        running=[{
            'id': server_id, 'label': label, 'port': port or None,
            'gb': elsewhere.get('runningGB'), 'priority': elsewhere.get('priority'), 'role': '',
        }],
    )
    refusal.pop('message')
    return {
        **refusal,
        'error': 'model_already_loaded_elsewhere',
        'message': (
            (
                f'The same model (another file of it) is already loaded on {label}{port_text} '
                f'on this card; a second copy would fill the GPU. {use_hint}'
                if elsewhere.get('match') == 'same_model_family'
                else f'This checkpoint is already loaded on {label}{port_text}. {use_hint}'
            )
        ),
        'use_server_id': server_id,
        'hint': use_hint,
        **elsewhere,
    }


def resolve_load_target_path(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    model_path: str | None = None,
) -> str:
    custom = str(model_path or server.get('adhoc_model_path') or '').strip()
    if custom:
        return _normalize_model_path(custom)
    explicit = str(server.get('target_path') or '').strip()
    if explicit and Path(explicit).expanduser().is_file():
        return _normalize_model_path(explicit)
    from core.model_stack import resolve_model_stack

    for row in resolve_model_stack(server, cfg=cfg):
        if str(row.get('role') or '') == 'target' and row.get('path'):
            return _normalize_model_path(row['path'])
    if explicit:
        return _normalize_model_path(explicit)
    return ''


_MIN_DFLASH2_ENGINE_BUILD = 10658
_ENGINE_BUILD_RE = re.compile(r'\bbuild\s+(\d+)\b', re.I)


def _llama_server_binary(cfg: dict[str, Any] | None = None) -> Path | None:
    """Find the engine using the same roots as the Console launcher."""
    roots = [get_dflash_root(cfg)]
    try:
        from core.model_paths import get_models_root

        # Installed shells keep the Console data root separate from the
        # developer checkout that owns models and llama.cpp.
        roots.append(get_models_root(cfg).parent)
    except (OSError, TypeError, ValueError):
        pass

    onevoice_root = str(os.environ.get('ONEVOICE_ROOT') or '').strip()
    for root in roots:
        found = engine_binary(root)
        if found is not None:
            return found
    if onevoice_root:
        fallback = Path(onevoice_root) / '.tmp' / 'llama-b8418-win-cuda12' / 'llama-server.exe'
        if fallback.is_file():
            return fallback
    return None


def llama_server_capabilities(
    *,
    cfg: dict[str, Any] | None = None,
    binary: str | Path | None = None,
) -> dict[str, Any]:
    """Read the bundled engine build and expose supported DFlash generations."""
    engine = Path(binary).expanduser() if binary else _llama_server_binary(cfg)
    result: dict[str, Any] = {
        'available': bool(engine and engine.is_file()),
        'binary': str(engine) if engine else '',
        'version': '',
        'build': None,
        'dflash2': False,
    }
    if not engine or not engine.is_file():
        result['reason_code'] = 'engine-missing'
        result['message'] = 'The bundled llama-server engine is not installed.'
        return result
    try:
        completed = subprocess.run(
            [str(engine), '--version'],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result['reason_code'] = 'engine-unavailable'
        result['message'] = f'Could not inspect the bundled llama-server engine: {exc}'
        return result
    version = '\n'.join(
        part for part in (str(completed.stdout or ''), str(completed.stderr or '')) if part
    ).strip()
    result['version'] = version
    match = _ENGINE_BUILD_RE.search(version)
    if match:
        result['build'] = int(match.group(1))
        result['dflash2'] = result['build'] >= _MIN_DFLASH2_ENGINE_BUILD
        result['reason_code'] = 'ok' if result['dflash2'] else 'engine-too-old'
        result['message'] = (
            'The bundled llama-server supports DFlash2.'
            if result['dflash2']
            else (
                f'DFlash2 requires llama.cpp build {_MIN_DFLASH2_ENGINE_BUILD}+; '
                f'found build {result["build"]}.'
            )
        )
    else:
        result['reason_code'] = 'engine-version-unknown'
        result['message'] = 'The bundled llama-server build could not be identified.'
    return result


def _dflash_repair_result(
    entry: dict[str, Any],
    *,
    target_path: str = '',
    draft_path: str = '',
    reason_code: str,
    message: str,
    generation: str = '',
    preflight: dict[str, Any] | None = None,
    engine: dict[str, Any] | None = None,
) -> dict[str, Any]:
    current_draft = draft_path if Path(draft_path).expanduser().is_file() else ''
    repair_action = 'attach_draft' if target_path else 'choose_target'
    result: dict[str, Any] = {
        'success': False,
        'valid': False,
        'required': True,
        'error': 'dflash_stack_repair_required',
        'message': message,
        'reason_code': reason_code,
        'server_id': str(entry.get('id') or ''),
        'target_path': target_path,
        'draft_path': draft_path,
        'dflash_generation': generation or 'dflash1',
        'repair': {
            'action': repair_action,
            'server_id': str(entry.get('id') or ''),
            'target_path': target_path,
            'current_draft_path': current_draft,
            'dflash_generation': generation or 'dflash1',
        },
    }
    if preflight is not None:
        result['preflight'] = preflight
    if engine is not None:
        result['engine'] = engine
        result['repair']['action'] = 'update_engine'
        result['update'] = {
            'action': 'update_engine',
            'required_engine': f'llama.cpp build {_MIN_DFLASH2_ENGINE_BUILD}+',
            'engine': engine,
        }
    return result


def _ar_fallback_result(
    entry: dict[str, Any],
    target_path: str,
    *,
    reason_code: str = 'ar-fallback',
    message: str = '',
) -> dict[str, Any]:
    """Target can load without a DFlash draft — do not block external/JIT chat."""
    return {
        'success': True,
        'valid': True,
        'required': False,
        'ar_fallback': True,
        'reason_code': reason_code,
        'message': message or 'DFlash draft is not available; loading the target as AR.',
        'server_id': str(entry.get('id') or ''),
        'target_path': str(target_path),
        'draft_path': '',
    }


def _mark_dflash_draft_disabled(
    entry: dict[str, Any],
    *,
    cfg: dict[str, Any],
    error_text: str,
) -> dict[str, Any]:
    """Persist a runtime draft failure and return a target-only server entry."""
    from core.config import save_config
    from core.model_presets import ar_fallback_profile

    detail = str(error_text or 'draft model load failed').strip().replace('\n', ' ')
    if len(detail) > 240:
        detail = detail[:237].rstrip() + '...'
    fallback_profile = ar_fallback_profile(entry.get('profile'))
    fallback_entry = {
        **entry,
        'profile': fallback_profile,
        'draft_path': '',
        'dflash_draft_disabled': True,
        'dflash_draft_disabled_reason': detail,
    }

    changed = False
    servers = cfg.get('servers')
    if isinstance(servers, list):
        for row in servers:
            if not isinstance(row, dict):
                continue
            if str(row.get('id') or '').strip() != str(entry.get('id') or '').strip():
                continue
            row['dflash_draft_disabled'] = True
            row['dflash_draft_disabled_reason'] = detail
            changed = True
            break
    if changed:
        try:
            save_config(cfg)
        except (OSError, TypeError, ValueError):
            # The live target-only retry is still useful when persistence fails.
            pass
    return normalize_server(fallback_entry)


def _retry_target_without_draft_after_failure(
    entry: dict[str, Any],
    *,
    cfg: dict[str, Any],
    stack_check: dict[str, Any],
    error_text: str,
    api_url: str,
    host: str,
    port: int,
    load_id: str,
) -> dict[str, Any] | None:
    """Recover a DFlash runtime failure by loading the full target as AR."""
    if not profile_requires_draft(entry.get('profile')) or not _draft_load_error(error_text):
        return None
    target_path = str(
        stack_check.get('target_path')
        or entry.get('target_path')
        or ''
    ).strip()
    if not target_path or not Path(target_path).expanduser().is_file():
        return None

    from core.runtime import load_model, stop_server

    fallback_entry = _mark_dflash_draft_disabled(
        entry,
        cfg=cfg,
        error_text=error_text,
    )
    try:
        write_server_preset(
            fallback_entry,
            cfg=cfg,
            profile=fallback_entry.get('profile'),
            use_draft=False,
        )
    except ValueError:
        return None

    stopped = stop_server(port=port, host=host, api_url=api_url)
    if not stopped.get('success') or not wait_for_port_closed(host, port):
        return None
    listen = start_router_listener(
        fallback_entry,
        cfg=cfg,
        skip_preset_write=True,
    )
    if not listen.get('success'):
        return None
    loaded = load_model(api_url=api_url, model_id=load_id)
    if not loaded.get('success'):
        return None
    settled = _wait_for_checkpoint_load(
        api_url=api_url,
        load_id=load_id,
        host=host,
        port=port,
        server_id=str(entry.get('id') or ''),
    )
    if settled.get('status') != 'loaded':
        return None
    return {
        'success': True,
        'port': port,
        'loaded': True,
        'model': load_id,
        'ar_fallback': True,
        'draft_disabled': True,
        'message': (
            'DFlash draft loading failed; the full target is loaded without '
            'speculative acceleration.'
        ),
    }


def _normalized_model_path(path: str | Path) -> str:
    try:
        return str(Path(str(path)).expanduser().resolve()).lower()
    except OSError:
        return str(path).lower()


def _is_alias_only_dflash_stub(server: dict[str, Any]) -> bool:
    return (
        not str(server.get('target_path') or '').strip()
        and not str(server.get('draft_path') or '').strip()
    )


def repair_dflash_servers(cfg: dict[str, Any]) -> dict[str, Any]:
    """Repair or disable DFlash engine profiles that cannot load on this machine.

    Legacy upgrades sometimes ship alias-only ``qwen-dflash`` rows with no
    target/draft paths.  Discover installed pairs when possible; otherwise
    disable broken stubs so chat/JIT load never hits ``target-required``.
    """
    from core.model_presets import profile_requires_draft
    from core.model_stack import resolve_model_stack

    servers = cfg.get('servers')
    if not isinstance(servers, list):
        return {'changed': False, 'repaired': [], 'disabled': [], 'duplicates': []}

    repaired: list[dict[str, str]] = []
    disabled: list[str] = []
    duplicates: list[str] = []
    claimed_targets: dict[str, str] = {}

    dflash_servers = [
        server for server in servers
        if isinstance(server, dict) and profile_requires_draft(server.get('profile'))
    ]
    # Prefer engines with persisted paths and non-legacy ids before alias-only stubs.
    ordered = sorted(
        dflash_servers,
        key=lambda server: (
            1 if _is_alias_only_dflash_stub(server) else 0,
            1 if str(server.get('id') or '').strip() == str(server.get('profile') or '').strip() else 0,
        ),
    )

    def _reenable_owner(owner_id: str) -> None:
        for row in dflash_servers:
            if str(row.get('id') or '').strip() == owner_id:
                if row.get('enabled', True) is False:
                    row['enabled'] = True
                break

    for server in ordered:
        server_id = str(server.get('id') or '').strip()
        # A shared-card engine is a deliberate second copy: it neither owns a
        # model file nor is disabled for using one another engine also uses.
        shared = server.get('share_gpu') is True
        check = validate_dflash_stack(server, cfg=cfg)
        if check.get('valid'):
            target_path = str(check.get('target_path') or server.get('target_path') or '').strip()
            draft_path = str(check.get('draft_path') or server.get('draft_path') or '').strip()
            if target_path:
                target_key = _normalized_model_path(target_path)
                owner = None if shared else claimed_targets.get(target_key)
                if owner and owner != server_id:
                    if server.get('enabled', True) is not False or server.get('engine_on'):
                        server['enabled'] = False
                        server['engine_on'] = False
                        duplicates.append(server_id)
                    _reenable_owner(owner)
                    continue
                persisted = False
                if target_path and (
                    not str(server.get('target_path') or '').strip()
                    or not Path(str(server.get('target_path') or '')).expanduser().is_file()
                ):
                    server['target_path'] = target_path
                    persisted = True
                if draft_path and (
                    not str(server.get('draft_path') or '').strip()
                    or not Path(str(server.get('draft_path') or '')).expanduser().is_file()
                ):
                    server['draft_path'] = draft_path
                    persisted = True
                if server.get('enabled') is False and Path(target_path).expanduser().is_file():
                    server['enabled'] = True
                    persisted = True
                if persisted:
                    repaired.append({
                        'server_id': server_id,
                        'target_path': target_path,
                        'draft_path': draft_path,
                    })
                if not shared:
                    claimed_targets[target_key] = server_id
            continue

        if _is_alias_only_dflash_stub(server):
            discovered = resolve_model_stack({**server, 'target_path': '', 'draft_path': ''}, cfg=cfg)
        else:
            discovered = resolve_model_stack(server, cfg=cfg)
        target_row = next((row for row in discovered if row.get('role') == 'target'), {})
        draft_row = next(
            (row for row in discovered if str(row.get('role') or '').startswith('draft')),
            {},
        )
        target_path = str(target_row.get('path') or server.get('target_path') or '').strip()
        draft_path = str(draft_row.get('path') or server.get('draft_path') or '').strip()

        if (
            target_path
            and draft_path
            and Path(target_path).expanduser().is_file()
            and Path(draft_path).expanduser().is_file()
        ):
            target_key = _normalized_model_path(target_path)
            owner = None if shared else claimed_targets.get(target_key)
            if owner and owner != server_id:
                if server.get('enabled', True) is not False or server.get('engine_on'):
                    server['enabled'] = False
                    server['engine_on'] = False
                    duplicates.append(server_id)
                _reenable_owner(owner)
                continue
            server['target_path'] = target_path
            server['draft_path'] = draft_path
            if not shared:
                claimed_targets[target_key] = server_id
            repaired.append({
                'server_id': server_id,
                'target_path': target_path,
                'draft_path': draft_path,
            })
            continue

        if target_path and Path(target_path).expanduser().is_file():
            if not str(server.get('target_path') or '').strip():
                server['target_path'] = target_path
                repaired.append({
                    'server_id': server_id,
                    'target_path': target_path,
                    'draft_path': '',
                })
            continue

        if server.get('enabled', True) is not False or server.get('engine_on'):
            server['enabled'] = False
            server['engine_on'] = False
            disabled.append(server_id)

    changed = bool(repaired or disabled or duplicates)
    return {
        'changed': changed,
        'repaired': repaired,
        'disabled': disabled,
        'duplicates': duplicates,
    }


def validate_dflash_stack(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    model_path: str | None = None,
) -> dict[str, Any]:
    """Validate the target, draft, metadata pair, and DFlash engine requirement."""
    entry = normalize_server(server)
    custom_target = str(model_path or '').strip()
    if custom_target:
        from core.stack_match import stack_target_block_reason

        block = stack_target_block_reason(custom_target)
        if block:
            return {
                'success': True,
                'valid': True,
                'required': False,
                'adhoc': True,
                'reason_code': str(block.get('reason_code') or 'not-stack-target'),
            }
    if not profile_requires_draft(entry.get('profile')):
        return {'success': True, 'valid': True, 'required': False}

    from core.dflash_generation import infer_dflash_generation
    from core.model_stack import resolve_model_stack
    from core.stack_match import preflight_dflash_pair

    stack = resolve_model_stack(entry, cfg=cfg)
    target_row = next((row for row in stack if row.get('role') == 'target'), {})
    draft_row = next(
        (row for row in stack if str(row.get('role') or '').startswith('draft')),
        {},
    )
    target = str(model_path or entry.get('target_path') or target_row.get('path') or '').strip()
    draft = str(entry.get('draft_path') or draft_row.get('path') or '').strip()
    if (target and not Path(target).expanduser().is_file()) or (
        draft and not Path(draft).expanduser().is_file()
    ):
        fallback_stack = resolve_model_stack(
            {**entry, 'target_path': '', 'draft_path': ''},
            cfg=cfg,
        )
        fallback_target = next((row for row in fallback_stack if row.get('role') == 'target'), {})
        fallback_draft = next(
            (row for row in fallback_stack if str(row.get('role') or '').startswith('draft')),
            {},
        )
        if target and not Path(target).expanduser().is_file():
            target = str(fallback_target.get('path') or target).strip()
        if draft and not Path(draft).expanduser().is_file():
            draft = str(fallback_draft.get('path') or draft).strip()
        elif not draft:
            draft = str(fallback_draft.get('path') or '').strip()
    generation = infer_dflash_generation(draft)
    if not target:
        return _dflash_repair_result(
            entry,
            reason_code='target-required',
            message='This DFlash profile has no full target model. Choose the target in the stack wizard.',
            generation=generation,
        )
    target_file = Path(target).expanduser()
    if not target_file.is_file():
        return _dflash_repair_result(
            entry,
            target_path=target,
            reason_code='missing-target',
            message=f'DFlash target model file not found: {target}',
            generation=generation,
        )
    if not draft:
        return _ar_fallback_result(
            entry,
            str(target_file),
            reason_code='draft-required',
        )
    draft_file = Path(draft).expanduser()
    if not draft_file.is_file():
        return _ar_fallback_result(
            entry,
            str(target_file),
            reason_code='missing-draft',
            message=f'DFlash draft not found; loading target as AR: {draft}',
        )

    preflight = preflight_dflash_pair(target_file, draft_file)
    generation = str(preflight.get('dflash_generation') or generation or 'dflash1')
    if not preflight.get('compatible'):
        return _ar_fallback_result(
            entry,
            str(target_file),
            reason_code=str(preflight.get('reason_code') or 'incompatible-pair'),
            message=str(preflight.get('reason') or 'DFlash pair is incompatible; loading the target as AR.'),
        )
    if not preflight.get('validated'):
        return _ar_fallback_result(
            entry,
            str(target_file),
            reason_code='preflight-unavailable',
            message='DFlash pair could not be validated; loading the target as AR.',
        )
    if generation == 'dflash2':
        engine = llama_server_capabilities(cfg=cfg)
        if not engine.get('dflash2'):
            return _ar_fallback_result(
                entry,
                str(target_file),
                reason_code='engine-update-required',
                message=str(engine.get('message') or 'DFlash2 engine missing; loading the target as AR.'),
            )
    return {
        'success': True,
        'valid': True,
        'required': True,
        'server_id': str(entry.get('id') or ''),
        'target_path': str(target_file),
        'draft_path': str(draft_file),
        'dflash_generation': generation,
        'preflight': preflight,
    }


def dflash_live_launch_state(server: dict[str, Any]) -> bool | None:
    """Return whether the current router launch includes a draft argument."""
    if not profile_requires_draft(server.get('profile')):
        return None
    server_id = str(server.get('id') or '').strip()
    if not server_id:
        return None
    preset = preset_path_for(server_id)
    if not preset.is_file():
        return None
    try:
        return any(
            line.strip().lower().startswith('model-draft')
            for line in preset.read_text(encoding='utf-8').splitlines()
        )
    except OSError:
        return None


def find_target_loaded_elsewhere(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    model_path: str | None = None,
    exclude_server_id: str | None = None,
) -> dict[str, Any] | None:
    """True when the same GGUF target is already live on another Console engine.

    Avoids full ``build_server_status`` (which can take seconds per running
    engine via adopt/PID). Path-compare configured targets first, then only
    probe open ports with a cheap /v1/models fetch.
    """
    from core.config import is_embedding_server, list_servers
    from core.net_listeners import configured_listening_ports
    from core.runtime import probe_models

    target = resolve_load_target_path(server, cfg=cfg, model_path=model_path)
    if not target:
        return None

    config = cfg or load_config()
    self_id = str(exclude_server_id or server.get('id') or '')
    candidates: list[dict[str, Any]] = []
    for other in list_servers(config):
        other_id = str(other.get('id') or '')
        if not other_id or other_id == self_id or other.get('enabled', True) is False:
            continue
        if is_embedding_server(other):
            continue
        other_target = resolve_load_target_path(other, cfg=config)
        if not other_target:
            continue
        same_file = checkpoints_match(other_target, target)
        same_family = False
        if not same_file:
            # Another file of the same base model (a different quant) on the same
            # card is still a second copy of that model: refuse it too.
            family = model_family_key(target)
            if family and family == model_family_key(other_target):
                mine = _engine_card_index(server, config)
                theirs = _engine_card_index(other, config)
                same_family = mine is None or theirs is None or mine == theirs
        if not (same_file or same_family):
            continue
        candidates.append({**other, '_resolved_target': other_target, '_same_family': same_family})

    if not candidates:
        return None

    open_ports = configured_listening_ports(candidates)
    for other in candidates:
        other_id = str(other.get('id') or '')
        port = int(other.get('port') or 0)
        api_url = str(other.get('api_url') or '').strip()
        loaded: list[str] = []
        if port > 0 and port in open_ports and api_url:
            loaded = probe_models(api_url)
        if not loaded:
            # Prefer the cheap /v1/models probe, but retain a status-builder
            # fallback for routers that temporarily hide that endpoint.
            try:
                from core.runtime import build_server_status

                snapshot = build_server_status(other, cfg=config)
                loaded = [
                    str(item).strip()
                    for item in (snapshot.get('loaded_models') or [])
                    if str(item).strip()
                ]
            except Exception:
                loaded = []
        if not loaded:
            continue
        found = {
            'server_id': other_id,
            'label': str(other.get('label') or other_id),
            'port': port,
            'target_path': other.get('_resolved_target'),
            'requested_target_path': target,
            'match': 'same_model_family' if other.get('_same_family') else 'same_checkpoint',
        }
        found.update(_card_numbers(server, other, config))
        return found
    return None


def _card_numbers(server: dict[str, Any], other: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Card index, free and needed GB for a refusal answer. Best effort, never raises."""
    from core.load_refusal import priority_of

    out: dict[str, Any] = {'priority': priority_of(cfg, str(other.get('id') or ''))}
    try:
        from core.memory_guardrails import _estimate_load_gb, _gpu_snapshot

        card = _engine_card_index(server, cfg)
        if card is None:
            card = _engine_card_index(other, cfg)
        out['card'] = card
        out['needGB'] = _estimate_load_gb(normalize_server(dict(server)), cfg)
        out['runningGB'] = _estimate_load_gb(normalize_server(dict(other)), cfg)
        for gpu in _gpu_snapshot(cfg):
            if card is not None and int(gpu.get('index')) == card:
                out['cardName'] = str(gpu.get('name') or '')
                out['freeGB'] = gpu.get('vram_free_gb')
    except Exception:
        pass
    return out


def _running_model_paths(rows: list[dict[str, Any]]) -> list[str]:
    """GGUF paths for router rows that are actually loaded, not just registered."""
    from core.runtime import _model_state

    paths: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        state = _model_state(row)
        if state and state not in ('loaded', 'running'):
            continue
        status = row.get('status') if isinstance(row.get('status'), dict) else {}
        args = status.get('args') if isinstance(status.get('args'), list) else []
        for index, arg in enumerate(args):
            if str(arg) == '--model' and index + 1 < len(args):
                path = str(args[index + 1] or '').strip()
                if path:
                    paths.append(path)
    return paths


def _checkpoint_already_resident(
    entry: dict[str, Any],
    rows: list[dict[str, Any]],
    loaded_ids: list[str],
    *,
    load_id: str,
    model_path: str | None,
    model_id: str | None,
    path_id,
) -> bool:
    """True when this engine is already serving the checkpoint the caller asked for.

    Callers often send the engine id (``qwen3-8-...-dflash``) while llama is
    serving the file name (``qwen3.8-...``). The file on the GPU is the match.
    """
    requested = str(model_path or entry.get('adhoc_model_path') or '').strip()
    own = str(entry.get('target_path') or '').strip()
    for running in _running_model_paths(rows):
        if requested and checkpoints_match(requested, running):
            return True
        if not requested and own and checkpoints_match(own, running):
            return True
    names = [load_id]
    if requested:
        names.append(path_id(requested))
    caller = str(model_id or '').strip()
    engine_id = str(entry.get('id') or '').strip()
    if not caller or caller == engine_id:
        names.append(str(entry.get('model_id') or ''))
        if own:
            names.append(path_id(own))
    elif caller:
        names.append(caller)
    return any(_checkpoint_id_loaded(name, loaded_ids) for name in names if str(name or '').strip())


def checkpoint_already_loaded(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    model_path: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any] | None:
    """Return a success payload when the requested checkpoint is already live."""
    from core.config import is_embedding_server

    entry = normalize_server(server)
    if is_embedding_server(entry):
        return None

    port = int(entry['port'] or 0)
    host = str(entry['host'] or '127.0.0.1')
    api_url = str(entry.get('api_url') or '')
    load_id = resolve_checkpoint_load_id(entry, model_path=model_path, model_id=model_id)
    if port <= 0 or not api_url or not load_id or not _tcp_port_open(host, port):
        return None

    from core.model_presets import model_id_from_path
    from core.runtime import _fetch_models_payload, probe_models

    # Probe first (milliseconds). Only adopt/track after we know weights are live,
    # so a miss does not pay the multi-second PID identity path on every load-plan.
    rows = _fetch_models_payload(api_url)
    loaded = probe_models(api_url)
    if not _checkpoint_already_resident(
        entry,
        rows,
        loaded,
        load_id=load_id,
        model_path=model_path,
        model_id=model_id,
        path_id=model_id_from_path,
    ):
        return None
    adopt_running_engine(entry, cfg=cfg)
    note_boot_cycle_end(port)
    return {
        'success': True,
        'port': port,
        'loaded': True,
        'already_loaded': True,
        'model': load_id,
    }


def _draft_load_error(detail: Any) -> bool:
    text = str(detail or '').lower()
    return any(
        token in text
        for token in (
            'draft model',
            'model-draft',
            'failed to load draft',
            'wrong number of tensors',
            'invalid vector subscript',
        )
    )


def _explain_draft_load_error(detail: Any, draft_path: str | None = None) -> str:
    message = str(detail or 'model load failed')
    if _draft_load_error(message) and draft_path:
        from core.dflash_generation import infer_dflash_generation

        if infer_dflash_generation(draft_path) == 'dflash2':
            return (
                f'{message}. Qwen/Gemma DFlash 2 requires a llama.cpp build with '
                'DFlash2 support (PR #27342); update the bundled llama-server and retry.'
            )
    return message


def _structured_draft_load_failure(
    entry: dict[str, Any],
    stack_check: dict[str, Any],
    error_text: str,
) -> dict[str, Any] | None:
    if not profile_requires_draft(entry.get('profile')) or not _draft_load_error(error_text):
        return None
    return _dflash_repair_result(
        entry,
        target_path=str(stack_check.get('target_path') or entry.get('target_path') or ''),
        draft_path=str(stack_check.get('draft_path') or entry.get('draft_path') or ''),
        reason_code='draft-load-failed',
        message=_explain_draft_load_error(
            error_text,
            stack_check.get('draft_path') or entry.get('draft_path'),
        ),
        generation=str(stack_check.get('dflash_generation') or ''),
        preflight=stack_check.get('preflight'),
    )


def _checkpoint_load_failure_error(server_id: str, status_info: dict[str, Any]) -> str:
    from core.load_progress import model_load_failure_message, read_log_tail

    log_failure = model_load_failure_message(read_log_tail(server_id))
    if log_failure:
        return log_failure
    args = status_info.get('args') or []
    if args:
        return ' '.join(str(part) for part in args[-3:])
    return 'model load failed'


def _wait_for_checkpoint_load(
    *,
    api_url: str,
    load_id: str,
    host: str,
    port: int,
    server_id: str = '',
    timeout_seconds: float = 180.0,
) -> dict[str, Any]:
    from core.runtime import _fetch_models_payload, _model_state

    deadline = time.time() + timeout_seconds
    load_id = str(load_id or '').strip()
    while time.time() < deadline:
        rows = _fetch_models_payload(api_url)
        match = None
        for row in rows:
            row_id = str(row.get('id') or row.get('model') or '').strip()
            if row_id == load_id:
                match = row
                break
        if match is None and rows:
            match = rows[0]
        if not match:
            time.sleep(0.15)
            continue
        status = _model_state(match)
        status_info = match.get('status') if isinstance(match.get('status'), dict) else {}
        if status == 'loaded':
            return {'status': 'loaded'}
        if status == 'unloaded' and status_info.get('failed'):
            return {
                'status': 'failed',
                'error': _checkpoint_load_failure_error(server_id, status_info),
            }
        time.sleep(0.15)
    return {'status': 'timeout', 'error': f'timed out waiting for {load_id} on {host}:{port}'}


def _parent_pid(pid: int) -> int:
    """Parent process id, or 0 when unknown."""
    try:
        if sys.platform == 'win32':
            from core.gpu_processes import _windows_parent_pid_map

            return int(_windows_parent_pid_map().get(int(pid)) or 0)
        with open(f'/proc/{int(pid)}/stat', encoding='utf-8') as handle:
            stat = handle.read()
        # Field 4 (ppid) follows the ")" that closes the command name.
        return int(stat.rsplit(')', 1)[1].split()[1])
    except Exception:
        return 0


def sweep_orphan_managed_listeners(*, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Stop Console-managed llama listeners on loopback ports we no longer own."""
    from core.config import list_servers, load_config, reserved_ports
    from core.net_listeners import listening_ports_map
    from core.runtime import stop_server

    config = cfg or load_config()
    allowed: set[int] = {int(port) for port in reserved_ports(config)}
    for server in list_servers(config):
        # Every configured port belongs to the Console: an engine that is only
        # armed (engine_on false, embedding JIT) gets its listener on this port
        # later and must never be swept as an orphan.
        port = int(server.get('port') or 0)
        if port:
            allowed.add(port)
    for row in config.get('runtimes') or []:
        if not isinstance(row, dict) or row.get('enabled', True) is False:
            continue
        port = int(row.get('port') or 0)
        if port:
            allowed.add(port)

    results: list[dict[str, Any]] = []
    own_pid = os.getpid()
    listeners = listening_ports_map(force=True)
    # A router-mode llama-server on a configured port runs each model in a child
    # llama-server on a random port. That child is not an orphan: stopping it
    # unloads a live model (Gemma on 8908 and Qwen on 8095 died at API restarts).
    owners = {int(pid) for pid, ports in listeners.items() if any(int(p) in allowed for p in ports)}
    for pid, ports in listeners.items():
        if pid == own_pid or not orphan_sweep_candidate(pid):
            continue
        stray = [port for port in ports if port not in allowed]
        if not stray:
            continue
        if owners and _parent_pid(pid) in owners:
            continue
        for port in stray:
            # Stop the stale listener only. Never unload models over HTTP here:
            # an unconfigured port can still be an endpoint some app is using
            # (that is exactly how the OneVoice embedding engine got dropped).
            stop_row = stop_server(port=port, host='127.0.0.1')
            results.append({
                'port': port,
                'pid': pid,
                'action': 'stopped_orphan',
                'success': bool(stop_row.get('success')),
            })
    return results


def load_server_checkpoint(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    model_path: str | None = None,
    model_id: str | None = None,
    skip_memory_check: bool = False,
) -> dict[str, Any]:
    """Ensure router is listening, then load the configured or ad-hoc checkpoint."""
    entry = normalize_server(server)
    stack_check = validate_dflash_stack(entry, cfg=cfg, model_path=model_path)
    if not stack_check.get('valid'):
        return stack_check

    from core.config import load_config as _load_config
    from core.memory_guardrails import assess_load

    config = cfg or _load_config()
    from core.config import get_server
    from core.gpu_lock import lock_refusal, reserved_refusal, server_model_size_gb
    from core.gpu_ownership import GpuOwnershipConflict, enforce_gpu_ownership, unload_console_engine

    stored = get_server(config, str(entry.get('id') or '')) or {}
    refusal = lock_refusal(stored, entry.get('gpu_device'))
    if not refusal and str(entry.get('gpu_device') or '').isdigit():
        sized = {**entry, 'adhoc_model_path': model_path} if model_path else entry
        refusal = reserved_refusal(
            config.get('hardware_settings'),
            entry.get('gpu_device'),
            server_model_size_gb(sized, config),
            # The files about to be loaded, under the stored engine's id.
            {**entry, 'id': stored.get('id')},
            model_path=model_path or '',
        )
    if refusal:
        return {'success': False, 'error': refusal['message'], 'error_code': refusal['error']}

    try:
        ownership = enforce_gpu_ownership(
            entry,
            cfg=config,
            target_server_id=str(entry.get('id') or ''),
            model_id=str(model_id or model_path or entry.get('model_id') or ''),
            unload_console_engine=lambda other_id: unload_console_engine(other_id, cfg=config),
        )
    except GpuOwnershipConflict as exc:
        return {
            'success': False,
            'error': exc.detail.get('message') or str(exc),
            'error_code': exc.detail.get('error') or 'gpu_ownership_conflict',
            'gpu_ownership': exc.detail,
        }
    if not skip_memory_check:
        memory_check = assess_load(entry, config, exclude_server_id=str(entry.get('id') or ''))
        if memory_check.get('level') == 'block':
            return {
                'success': False,
                'error': memory_check.get('message') or 'insufficient VRAM',
                'memory': memory_check,
            }

    from core import shared_card
    from core.load_activity import track_model_load

    claimed = False
    if shared_card.is_shared(entry) and not shared_card.loaded_model_ids(str(entry.get('api_url') or '')):
        refusal = shared_card.claim(
            str(entry.get('id') or ''),
            shared_card.server_gpu_index(entry) or 0,
            shared_card.server_need_mib(entry, config),
        )
        if refusal:
            return {'success': False, 'error': refusal['message'], 'error_code': refusal['error']}
        claimed = True

    raw_name = str(model_path or model_id or entry.get('label') or entry.get('model_id') or 'Model')
    shown = Path(raw_name).name if model_path else raw_name
    with track_model_load(
        str(entry.get('id') or ''),
        label=shown,
        model_id=str(model_id or entry.get('model_id') or ''),
        model_path=str(model_path or entry.get('adhoc_model_path') or entry.get('target_path') or ''),
        runtime_id='llama-server',
    ):
        try:
            with _checkpoint_load_lock:
                return _load_server_checkpoint_locked(
                    entry,
                    cfg=config,
                    model_path=model_path,
                    model_id=model_id,
                    stack_check=stack_check,
                )
        finally:
            if claimed:
                shared_card.release(str(entry.get('id') or ''))


def _load_server_checkpoint_locked(
    entry: dict[str, Any],
    *,
    cfg: dict[str, Any],
    model_path: str | None = None,
    model_id: str | None = None,
    stack_check: dict[str, Any],
) -> dict[str, Any]:
    """Serialized model load — one cold GPU load at a time."""
    if profile_requires_draft(entry.get('profile')):
        updates: dict[str, str] = {}
        validated_target = str(stack_check.get('target_path') or '').strip()
        validated_draft = str(stack_check.get('draft_path') or '').strip()
        current_target = str(entry.get('target_path') or '').strip()
        current_draft = str(entry.get('draft_path') or '').strip()
        if validated_target and (
            not current_target or not Path(current_target).expanduser().is_file()
        ):
            updates['target_path'] = validated_target
        if validated_draft and (
            not current_draft or not Path(current_draft).expanduser().is_file()
        ):
            updates['draft_path'] = validated_draft
        if updates:
            entry = {**entry, **updates}

    custom_path = str(model_path or '').strip()
    elsewhere = find_target_loaded_elsewhere(
        entry,
        cfg=cfg,
        model_path=custom_path or None,
        exclude_server_id=str(entry.get('id') or ''),
    )
    if elsewhere:
        detail = duplicate_load_detail(elsewhere)
        return {
            'success': False,
            'already_loaded_elsewhere': True,
            'error': detail['message'],
            **detail,
        }

    from core.runtime import _fetch_models_payload, load_model, probe_models, stop_server

    port = int(entry['port'] or 0)
    host = str(entry['host'] or '127.0.0.1')
    api_url = str(entry.get('api_url') or '')
    live_draft_before_preset = (
        dflash_live_launch_state(entry)
        if _tcp_port_open(host, port)
        else None
    )
    custom_path = str(model_path or '').strip()
    if custom_path:
        path_obj = Path(custom_path)
        if not path_obj.is_file():
            return {'success': False, 'error': f'model file not found: {custom_path}'}
        from core.ocr_setup import llama_server_supports_glmocr, ocr_load_hints

        ocr_hints = ocr_load_hints(custom_path, cfg=cfg)
        if not ocr_hints.get('success'):
            return {'success': False, 'error': ocr_hints.get('error') or 'OCR setup failed', 'port': port}
        preset_entry = dict(entry)
        if ocr_hints.get('ocr'):
            if not llama_server_supports_glmocr():
                return {
                    'success': False,
                    'error': (
                        'GLM-OCR needs a newer llama-server build (b10405+). '
                        'Update llama.cpp under DFlash Console, then try again.'
                    ),
                    'port': port,
                }
            mmproj_path = str(ocr_hints.get('mmproj_path') or '').strip()
            if mmproj_path:
                preset_entry['mmproj_path'] = mmproj_path
            if ocr_hints.get('context_size'):
                preset_entry['context_size'] = int(ocr_hints['context_size'])
            load_settings = dict(preset_entry.get('load_settings') or {})
            load_settings['flash_attention'] = False
            preset_entry['load_settings'] = load_settings
        load_id = sanitize_preset_model_id(model_id or model_id_from_path(path_obj), path_obj)
        profile_source = str(path_obj)
        load_profile = infer_profile_from_path(profile_source)
        preset_entry['target_path'] = custom_path
        # The router preset section must be registered under the ad-hoc load id,
        # not the engine's configured model_id — start_router_listener rewrites
        # the preset from this entry, and load_model() below asks for load_id.
        preset_entry['model_id'] = load_id
        preset_entry['profile'] = load_profile
        if not profile_requires_draft(load_profile):
            # Plain ad-hoc GGUF: never pair it with the engine's configured
            # DFlash draft or vision projector when the preset is rewritten.
            preset_entry['draft_path'] = ''
            preset_entry['mmproj_path'] = ''
            preset_entry['vision'] = False
        try:
            write_server_preset(
                preset_entry,
                cfg=cfg,
                target_path=custom_path,
                model_id=load_id,
                profile=load_profile,
                use_draft=None if profile_requires_draft(load_profile) else False,
            )
        except ValueError as exc:
            return {'success': False, 'error': str(exc), 'port': port}

        registered_ids = {
            str(row.get('id') or row.get('model') or '').strip()
            for row in _fetch_models_payload(api_url)
        }
        registered_ids.discard('')
        from core.chat_vision import router_registration_stale

        preset_stale = router_registration_stale(preset_entry, load_id=load_id)

        if _tcp_port_open(host, port):
            adopted = adopt_running_engine(entry, cfg=cfg)
            if not adopted.get('success'):
                # Port is open but identity flaked / foreign. If the API is still
                # llama-compatible, reclaim the listener and continue load.
                # Otherwise keep the hard refuse (do not steal foreign ports).
                probe = _fetch_models_payload(api_url) if api_url else []
                if not _is_llama_compatible_models_payload(probe, expected_model_id=load_id):
                    return {'success': False, 'error': adopted.get('error') or f'port {port} is not a managed model API'}
                stop_server(port=port, host=host, api_url=api_url)
                adopted = {'success': True, 'reclaimed': True}
            already = checkpoint_already_loaded(entry, cfg=cfg, model_path=custom_path, model_id=load_id)
            if already and (
                not profile_requires_draft(entry.get('profile'))
                or dflash_draft_disabled(entry)
                or live_draft_before_preset is True
            ):
                return already
            # Healthy listener with this preset already registered: load in place.
            # Only recycle the process when the preset changed or the id is missing.
            if load_id not in registered_ids or preset_stale:
                stop_server(port=port, host=host, api_url=api_url)

        if not _tcp_port_open(host, port):
            listen = start_router_listener(preset_entry, cfg=cfg)
            if not listen.get('success'):
                return listen

        load_result = load_model(api_url=api_url, model_id=load_id)
        if load_result.get('success'):
            settled = _wait_for_checkpoint_load(
                api_url=api_url,
                load_id=load_id,
                host=host,
                port=port,
                server_id=str(entry.get('id') or ''),
            )
            if settled.get('status') == 'loaded':
                note_boot_cycle_end(port)
                return {'success': True, 'port': port, 'loaded': True, 'model': load_id, 'adhoc': True}
            return {
                'success': False,
                'error': str(
                    settled.get('error')
                    or _checkpoint_load_failure_error(str(entry.get('id') or ''), {'failed': True})
                    or 'model load failed'
                ),
                'port': port,
            }
        return {
            'success': False,
            'error': load_result.get('error') or 'model load failed',
            'port': port,
        }
    else:
        load_id = str(model_id or entry.get('model_id') or '').strip()
        if not load_id:
            return {'success': False, 'error': 'model_id required'}
        resolved_target = resolve_load_target_path(entry, cfg=cfg, model_path=model_path)
        if resolved_target and not str(entry.get('target_path') or '').strip():
            entry = {**entry, 'target_path': resolved_target}
        try:
            write_server_preset(entry, cfg=cfg)
        except ValueError as exc:
            return {'success': False, 'error': str(exc), 'port': port}

    if port <= 0:
        return {'success': False, 'error': 'invalid port'}

    registered_ids = {
        str(row.get('id') or row.get('model') or '').strip()
        for row in _fetch_models_payload(api_url)
    }
    registered_ids.discard('')

    from core.chat_vision import router_registration_stale

    preset_stale = router_registration_stale(entry, load_id=load_id)

    if _tcp_port_open(host, port):
        adopted = adopt_running_engine(entry, cfg=cfg)
        if not adopted.get('success'):
            from core.runtime import _fetch_models_payload, stop_server
            probe = _fetch_models_payload(api_url) if api_url else []
            if not _is_llama_compatible_models_payload(probe, expected_model_id=load_id):
                return {'success': False, 'error': adopted.get('error') or f'port {port} is not a managed model API'}
            stop_server(port=port, host=host, api_url=api_url)
            adopted = {'success': True, 'reclaimed': True}
        already = checkpoint_already_loaded(entry, cfg=cfg, model_path=model_path, model_id=load_id)
        if already and (
            not profile_requires_draft(entry.get('profile'))
            or dflash_draft_disabled(entry)
            or live_draft_before_preset is True
        ):
            return already
        if already or load_id not in registered_ids or preset_stale:
            stop_server(port=port, host=host, api_url=api_url)
    else:
        listen = start_router_listener(
            entry,
            cfg=cfg,
        )
        if not listen.get('success'):
            return listen

    if not _tcp_port_open(host, port):
        listen = start_router_listener(
            entry,
            cfg=cfg,
        )
        if not listen.get('success'):
            return listen

    def _attempt_load() -> dict[str, Any]:
        return load_model(api_url=api_url, model_id=load_id)

    load_result = _attempt_load()
    if load_result.get('success'):
        settled = _wait_for_checkpoint_load(
            api_url=api_url,
            load_id=load_id,
            host=host,
            port=port,
            server_id=str(entry.get('id') or ''),
        )
        if settled.get('status') == 'loaded':
            note_boot_cycle_end(port)
            return {'success': True, 'port': port, 'loaded': True, 'model': load_id, 'adhoc': bool(custom_path)}
        error_text = str(settled.get('error') or load_result.get('error') or '')
        fallback = _retry_target_without_draft_after_failure(
            entry,
            cfg=cfg,
            stack_check=stack_check,
            error_text=error_text,
            api_url=api_url,
            host=host,
            port=port,
            load_id=load_id,
        )
        if fallback:
            return fallback
        structured_failure = _structured_draft_load_failure(entry, stack_check, error_text)
        if structured_failure:
            structured_failure['port'] = port
            return structured_failure
        return {
            'success': False,
            'error': _explain_draft_load_error(
                error_text or 'model load failed',
                entry.get('draft_path'),
            ),
            'port': port,
        }
    error_text = str(load_result.get('error') or 'model load failed')
    fallback = _retry_target_without_draft_after_failure(
        entry,
        cfg=cfg,
        stack_check=stack_check,
        error_text=error_text,
        api_url=api_url,
        host=host,
        port=port,
        load_id=load_id,
    )
    if fallback:
        return fallback
    structured_failure = _structured_draft_load_failure(entry, stack_check, error_text)
    if structured_failure:
        structured_failure['port'] = port
        return structured_failure
    return {
        'success': False,
        'error': _explain_draft_load_error(
            error_text,
            entry.get('draft_path'),
        ),
        'port': port,
    }


def start_server(server: dict[str, Any], *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    port_info = ensure_managed_listen_port(server, cfg=cfg)
    if not port_info.get('success'):
        return port_info
    entry = normalize_server(server)
    port = int(entry.get('port') or 0)
    if port <= 0 or not entry.get('id'):
        return {'success': False, 'error': 'invalid server'}
    acquired = _acquire_port_boot(port)
    if acquired is None:
        return {
            'success': False,
            'error': 'timed out waiting for the model server to finish starting',
            'port': port,
        }
    lock, _joined = acquired
    try:
        return _start_server_locked(entry, cfg=cfg)
    finally:
        lock.release()


def _start_server_locked(server: dict[str, Any], *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    from core.config import is_embedding_server
    from core.embedding_server import start_embedding_server
    from core.runtime import _fetch_models_payload, load_model, probe_models, router_unload_available, stop_server

    entry = normalize_server(server)
    if is_embedding_server(entry):
        return start_embedding_server(entry, cfg=cfg)

    server_id = entry['id']
    if not server_id:
        return {'success': False, 'error': 'server id required'}
    stack_check = validate_dflash_stack(entry, cfg=cfg)
    if not stack_check.get('valid'):
        return stack_check

    port = int(entry['port'] or 0)
    host = str(entry['host'] or '127.0.0.1')
    api_url = str(entry.get('api_url') or '')
    model_id = str(entry.get('model_id') or '').strip()
    if port <= 0:
        return {'success': False, 'error': 'invalid port'}
    if not model_id:
        return {'success': False, 'error': 'model_id required'}

    launch = plan_engine_gpu_launch(entry, cfg or {})
    signature = _launch_signature(entry, launch, cfg=cfg)
    port_info = ensure_managed_listen_port(entry, cfg=cfg)
    if not port_info.get('success'):
        return port_info
    if port_info.get('reason') == 'rebound':
        entry = normalize_server(entry)
        port = int(entry.get('port') or 0)
        api_url = str(entry.get('api_url') or '')
        signature = _launch_signature(entry, launch, cfg=cfg)
        _sync_server_listen_port(server, port, host)
    port_open = _tcp_port_open(host, port)
    if port_open:
        pid = listener_pid(host, port)
        if pid is None or not managed_process_identity(pid):
            return {
                'success': False,
                'error': f'port {port} is in use by an unmanaged process',
                'port': port,
            }
    if port_open and not _fetch_models_payload(api_url):
        return {
            'success': False,
            'error': f'port {port} is in use by a server that does not expose the configured model API',
            'port': port,
        }
    loaded = probe_models(api_url) if port_open else []
    live_draft_before_preset = dflash_live_launch_state(entry) if port_open else None

    if port_open and not router_unload_available(api_url):
        stop_server(port=port, host=host, api_url=api_url)
        loaded = []

    if _tcp_port_open(host, port):
        started = _started_launch.get(port) or {}
        if started and started != signature:
            stop_server(port=port, host=host, api_url=api_url)
        elif model_id in loaded and (
            not profile_requires_draft(entry.get('profile'))
            or dflash_draft_disabled(entry)
            or live_draft_before_preset is True
        ):
            note_boot_cycle_end(port)
            return {'success': True, 'port': port, 'already_running': True, 'loaded': True}
        elif loaded:
            stop_server(port=port, host=host, api_url=api_url)
        else:
            load_result = load_model(api_url=api_url, model_id=model_id)
            if load_result.get('success'):
                _started_launch[port] = dict(signature)
                note_boot_cycle_end(port)
                return {'success': True, 'port': port, 'loaded': True, 'reused_listener': True}
            stop_server(port=port, host=host, api_url=api_url)

    with _boot_lock:
        _boot_attempt_at[port] = time.time()

    try:
        preset_path = write_server_preset(entry, cfg=cfg)
    except ValueError as exc:
        note_boot_cycle_end(port)
        return {'success': False, 'error': str(exc), 'port': port}

    dflash_root = get_dflash_root(cfg)
    script = router_start_script(dflash_root)
    if not script.is_file():
        note_boot_cycle_end(port)
        return {'success': False, 'error': f'start script not found: {script}'}

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f'{server_id}.log'
    if not _ensure_listener_port_free(entry):
        note_boot_cycle_end(port)
        return {'success': False, 'error': f'could not free port {port}', 'port': port}
    rotate_log(log_path)
    with log_path.open('a', encoding='utf-8') as log_file:
        log_file.write(f"\n=== boot {time.strftime('%Y-%m-%d %H:%M:%S')} profile={entry['profile']} router=1 ===\n")
        log_file.flush()

    process: subprocess.Popen | None = None
    try:
        process = _spawn_router(entry, preset_path=preset_path, signature=signature, log_path=log_path)
    except Exception as exc:
        _cleanup_failed_process(port, host, process)
        return {'success': False, 'error': str(exc), 'port': port}

    from core.load_progress import boot_failure_message, mark_boot_failed, read_log_tail

    for _ in range(120):
        if _tcp_port_open(host, port):
            time.sleep(1.0)
            load_result = load_model(api_url=api_url, model_id=model_id)
            if load_result.get('success'):
                _started_launch[port] = dict(signature)
                note_boot_cycle_end(port)
                return {'success': True, 'port': port, 'log_file': str(log_path), 'loaded': True}
            fallback = _retry_target_without_draft_after_failure(
                entry,
                cfg=cfg,
                stack_check=stack_check,
                error_text=str(load_result.get('error') or 'model load failed'),
                api_url=api_url,
                host=host,
                port=port,
                load_id=model_id,
            )
            if fallback:
                fallback['log_file'] = str(log_path)
                return fallback
            mark_boot_failed(server_id, load_result.get('error') or 'model load failed')
            _cleanup_failed_process(port, host, process)
            note_boot_cycle_end(port)
            return {
                'success': False,
                'error': load_result.get('error') or 'model load failed',
                'port': port,
                'log_file': str(log_path),
            }
        failure = boot_failure_message(read_log_tail(server_id))
        if failure:
            mark_boot_failed(server_id, failure)
            _cleanup_failed_process(port, host, process)
            note_boot_cycle_end(port)
            return {'success': False, 'error': failure, 'port': port, 'log_file': str(log_path)}
        time.sleep(1.0)

    mark_boot_failed(server_id, f'timed out waiting for port {port}')
    _cleanup_failed_process(port, host, process)
    note_boot_cycle_end(port)
    return {'success': False, 'error': f'timed out waiting for port {port}', 'port': port, 'log_file': str(log_path)}


def reload_server(
    server: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from core.config import is_embedding_server
    from core.embedding_server import start_embedding_server, stop_embedding_server

    entry = normalize_server(server)
    if is_embedding_server(entry):
        stop_result = stop_embedding_server(entry)
        if not stop_result.get('success'):
            return stop_result
        return start_embedding_server(entry, cfg=cfg)

    from core.runtime import stop_server

    port = int(entry['port'] or 0)
    from core.load_activity import active_model_loads

    if any(str(row.get('server_id') or '') == str(entry.get('id') or '') for row in active_model_loads()):
        return {
            'success': True,
            'starting': True,
            'already_starting': True,
            'port': port,
            'message': 'a model load is already in progress; this reload was not applied',
        }
    lock = _port_lock(port) if port > 0 else None
    if lock is not None and not lock.acquire(blocking=False):
        # A model load/boot already owns this port. Stopping it here restarted
        # the same 31B load several times when OneVoice sent a reload while its
        # chat request was still bringing the engine up. Leave the working load
        # alone and report that it is already starting.
        return {
            'success': True,
            'starting': True,
            'already_starting': True,
            'port': port,
            'message': 'a model load is already in progress; this reload was not applied',
        }
    try:
        result = stop_server(port=port, host=str(entry['host']), api_url=entry.get('api_url'))
        if not result.get('success'):
            return result
        return start_server(entry, cfg=cfg)
    finally:
        if lock is not None:
            lock.release()
