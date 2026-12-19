"""Load and persist DFlash Console configuration."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def default_user_data_root() -> Path:
    if os.name == 'nt':
        base = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / 'AppData' / 'Local'))
        return (base / 'DFlash Console').resolve()
    return (Path.home() / '.dflash-console').resolve()


def is_source_checkout(root: Path | None = None) -> bool:
    base = root if root is not None else PACKAGE_ROOT
    return (base / 'server.ps1').is_file() or (base / '.git').is_dir()


def resolve_console_root() -> Path:
    override = str(os.environ.get('DFLASH_CONSOLE_ROOT') or '').strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_source_checkout(PACKAGE_ROOT):
        return PACKAGE_ROOT
    return default_user_data_root()


def ensure_console_data_root() -> Path:
    root = resolve_console_root()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / 'config.json'
    if not config_path.is_file():
        example = PACKAGE_ROOT / 'config.example.json'
        if example.is_file():
            shutil.copy2(example, config_path)
        else:
            config_path.write_text(
                '{"ui_port": 8900, "gateway_port": 8001, "dflash_root": ".", "servers": []}\n',
                encoding='utf-8',
            )
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    return root


ROOT = resolve_console_root()
CONFIG_PATH = ROOT / 'config.json'
_CONFIG_SAVE_LOCK = threading.Lock()

VALID_PROFILES = frozenset({
    'gemma-chat',
    'gemma-ar',
    'gemma-12-ar',
    'gemma-12-dflash',
    'qwen-dflash',
    'qwen-ar',
    'bonsai',
    'bonsai-spec',
    'generic-ar',
    'nomic-embed',
})

EMBEDDING_PROFILES = frozenset({'nomic-embed'})

DEFAULT_LOAD_SETTINGS: dict[str, Any] = {
    'gpu_layers': 99,
    'cpu_threads': 9,
    'eval_batch_size': 2048,
    'physical_batch_size': 512,
    'flash_attention': True,
    'parallel_slots': 4,
}

DEFAULT_INFERENCE_SETTINGS: dict[str, Any] = {
    'temperature': 0.7,
    'top_p': 0.9,
    'top_k': 40,
    'repeat_penalty': 1.1,
    'max_tokens': 4096,
    'reasoning_effort': 'auto',
}

REASONING_EFFORT_LEVELS = ('auto', 'none', 'low', 'medium', 'high', 'max')

DEFAULT_HARDWARE_SETTINGS: dict[str, Any] = {
    # Prefer the fastest/largest GPU as a whole model — never auto layer-split.
    # Layer-split across PCIe (4090+TITAN) destroys decode speed.
    'gpu_strategy': 'single_largest',
    'enabled_gpu_indices': [],
    'limit_offload_dedicated_vram': True,
    'offload_kv_cache_to_gpu': True,
    # performance | balanced | power — see core.gpu_policy
    'gpu_performance_mode': 'balanced',
    # 0 = use mode default (desktop headroom for Windows / Chrome compositor)
    'desktop_vram_reserve_gb': 0.0,
    # Unload idle Console engines on a saturated GPU when another generation stalls.
    'gpu_relief_enabled': True,
    # Protect an occupied GPU from an unrelated model load. Auto-switch is
    # deliberately opt-in and may only unload another Console-owned engine.
    'gpu_ownership_policy': 'reject',
}

DEFAULT_DOWNLOAD_SETTINGS: dict[str, Any] = {
    # Parallel HTTP range connections for Hugging Face downloads (when the CDN supports ranges).
    'parallel_connections': 4,
}

MAX_DOWNLOAD_PARALLEL_CONNECTIONS = 8

DEFAULT_FREETOKEN_SETTINGS: dict[str, Any] = {
    'moe_backend': 'auto',
    'moe_cache_auto': True,
    'moe_cache_size': 0,
    'moe_cache_rate': 0.0,
    'memory_ratio': 0.9,
    'max_running_requests': 4,
    'max_output_tokens': 32768,
    'max_prefill_length': 8192,
    'cuda_graph_max_bs': 4,
    'max_seq_len_override': 0,
    'moe_cpu_threads': 0,
    'moe_cpu_layers': '',
    'moe_hybrid_max_fetch': 0,
    'moe_prefill_hit_d2d': False,
    'disable_moe_prefill_overlap': False,
    'enable_cache_report': False,
}

FREETOKEN_MOE_BACKENDS = frozenset({'auto', 'fused', 'offload', 'cpu', 'hybrid'})

DEFAULT_REMOTE_NODES: list[dict[str, Any]] = []

# Auto-grow context: when a chat request needs a larger per-slot context than
# the model is currently loaded with, the Console reloads the model with the
# larger context (capped at ``context_max``) so the request doesn't overflow.
# Requests that fit the loaded context share the model as-is (no reload).
DEFAULT_CONTEXT_AUTO_GROW = True
DEFAULT_CONTEXT_MAX = 131072

SPECULATIVE_PROFILES = frozenset({'gemma-chat', 'gemma-12-dflash', 'qwen-dflash', 'bonsai-spec'})
VISION_CHAT_PROFILES = frozenset({'gemma-chat', 'gemma-12-dflash', 'qwen-dflash', 'gemma-12-ar'})


def is_embedding_server(entry: dict[str, Any]) -> bool:
    if not isinstance(entry, dict):
        return False
    mode = str(entry.get('engine_mode') or '').strip().lower()
    profile = str(entry.get('profile') or '').strip().lower()
    return mode == 'embedding' or profile in EMBEDDING_PROFILES


def is_loopback_host(value: Any) -> bool:
    host = str(value or '').strip().lower()
    if host in {'', 'localhost'}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_loopback_url(value: Any) -> bool:
    url = str(value or '').strip()
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
        return False
    return is_loopback_host(parsed.hostname)


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        raise ValueError('config.json must be a JSON object')
    try:
        ui_port = int(cfg.get('ui_port') or 8900)
    except (TypeError, ValueError) as exc:
        raise ValueError('ui_port must be an integer') from exc
    if not 1 <= ui_port <= 65535:
        raise ValueError('ui_port must be between 1 and 65535')

    try:
        gateway_port = int(cfg.get('gateway_port') or DEFAULT_GATEWAY_PORT)
    except (TypeError, ValueError) as exc:
        raise ValueError('gateway_port must be an integer') from exc
    if not 1 <= gateway_port <= 65535:
        raise ValueError('gateway_port must be between 1 and 65535')

    servers = cfg.get('servers') or []
    if not isinstance(servers, list):
        raise ValueError('servers must be a list')
    seen_ids: set[str] = set()
    seen_ports: dict[int, str] = {ui_port: 'ui_port', gateway_port: 'gateway_port'}
    if gateway_port == ui_port:
        raise ValueError('gateway_port must differ from ui_port')
    for index, row in enumerate(servers):
        if not isinstance(row, dict):
            raise ValueError(f'servers[{index}] must be an object')
        server_id = str(row.get('id') or '').strip()
        if not server_id:
            raise ValueError(f'servers[{index}].id is required')
        if server_id in seen_ids:
            raise ValueError(f'duplicate server id: {server_id}')
        seen_ids.add(server_id)
        try:
            port = int(row.get('port') or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'servers[{index}].port must be an integer') from exc
        if not 1 <= port <= 65535:
            raise ValueError(f'servers[{index}].port must be between 1 and 65535')
        if port in seen_ports:
            raise ValueError(f'port {port} is already used by {seen_ports[port]}')
        seen_ports[port] = server_id
        if not is_loopback_host(row.get('host')):
            raise ValueError(f'servers[{index}].host must be loopback-only')
        api_url = row.get('api_url') or f"http://{row.get('host') or '127.0.0.1'}:{port}/v1"
        if not is_loopback_url(api_url):
            raise ValueError(f'servers[{index}].api_url must be loopback-only')

    runtimes = cfg.get('runtimes')
    if runtimes is None:
        runtimes = []
    elif not isinstance(runtimes, list):
        raise ValueError('runtimes must be a list')
    runtime_ids: set[str] = set()
    for index, row in enumerate(runtimes):
        if not isinstance(row, dict):
            raise ValueError(f'runtimes[{index}] must be an object')
        runtime_id = str(row.get('id') or '').strip()
        if not runtime_id:
            raise ValueError(f'runtimes[{index}].id is required')
        if runtime_id in runtime_ids:
            raise ValueError(f'duplicate runtime id: {runtime_id}')
        runtime_ids.add(runtime_id)
        engine = str(row.get('runtime_id') or '').strip()
        if not engine:
            raise ValueError(f'runtimes[{index}].runtime_id is required')
        if engine == 'llama-server':
            # llama-server belongs in servers[]; runtimes[] is non-llama only.
            raise ValueError(f'runtimes[{index}].runtime_id must not be llama-server')
        try:
            port = int(row.get('port') or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'runtimes[{index}].port must be an integer') from exc
        if not 0 <= port <= 65535:
            raise ValueError(f'runtimes[{index}].port must be between 0 and 65535')
        if port:
            if port in seen_ports:
                raise ValueError(f'port {port} is already used by {seen_ports[port]}')
            seen_ports[port] = f'runtime:{runtime_id}'
        if not is_loopback_host(row.get('host')):
            raise ValueError(f'runtimes[{index}].host must be loopback-only')
        api_url = row.get('api_url') or f"http://{row.get('host') or '127.0.0.1'}:{port}"
        if not is_loopback_url(api_url):
            raise ValueError(f'runtimes[{index}].api_url must be loopback-only')

    remote_nodes = cfg.get('remote_nodes')
    if remote_nodes is None:
        cfg['remote_nodes'] = []
    elif not isinstance(remote_nodes, list):
        raise ValueError('remote_nodes must be a list')
    else:
        cfg['remote_nodes'] = normalize_remote_nodes(
            remote_nodes,
            reserved_ports=set(seen_ports),
        )

    try:
        from core.api_providers import normalize_api_providers

        cfg['api_providers'] = normalize_api_providers(cfg.get('api_providers'))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f'api_providers: {exc}') from exc

    return cfg


DEFAULT_ENGINE_PORTS = (
    8090, 8091, 8092, 8093, 8094, 8095, 8096, 8097,
    8098, 8099, 8100, 8101, 8102, 8103, 8104, 8105,
)

# Non-llama runtime ports (Piper, STT, ...). Kept in a distinct band so the UI
# can tell llama engines from other runtimes at a glance.
DEFAULT_RUNTIME_PORTS = (8910, 8911, 8912, 8913, 8914, 8915, 8916, 8917)
DEFAULT_REMOTE_TUNNEL_PORT = 8990

# Console OpenAI gateway port — a single friendly OpenAI-compatible endpoint
# that proxies to the active/default engine (LM Studio uses 1234; the Console
# uses 8001 to avoid colliding with llama.cpp/OpenWebUI on 8080, vLLM on 8000,
# Ollama on 11434, GPT4All on 4891, KoboldCpp on 5001, Jan on 1337, adb on 5555).
DEFAULT_GATEWAY_PORT = 8001


def normalize_load_settings(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return dict(DEFAULT_LOAD_SETTINGS)
    flash = raw.get('flash_attention')
    result = {
        'gpu_layers': max(0, min(999, int(raw.get('gpu_layers') or DEFAULT_LOAD_SETTINGS['gpu_layers']))),
        'cpu_threads': max(1, min(64, int(raw.get('cpu_threads') or DEFAULT_LOAD_SETTINGS['cpu_threads']))),
        'eval_batch_size': max(32, min(8192, int(raw.get('eval_batch_size') or DEFAULT_LOAD_SETTINGS['eval_batch_size']))),
        'physical_batch_size': max(32, min(8192, int(raw.get('physical_batch_size') or DEFAULT_LOAD_SETTINGS['physical_batch_size']))),
        'flash_attention': flash is not False,
        'parallel_slots': max(1, min(16, int(raw.get('parallel_slots') or DEFAULT_LOAD_SETTINGS['parallel_slots']))),
    }
    # One shared KV pool: any slot may use what the others leave free (llama-server --kv-unified).
    if raw.get('kv_unified') is True:
        result['kv_unified'] = True
    mode = str(raw.get('parallel_slots_mode') or 'auto').strip().lower()
    result['parallel_slots_mode'] = 'fixed' if mode == 'fixed' else 'auto'
    requested = raw.get('requested_parallel_slots')
    if requested not in (None, ''):
        try:
            result['requested_parallel_slots'] = max(1, min(16, int(requested)))
        except (TypeError, ValueError):
            pass
    return result


def effective_parallel_slots(server: dict[str, Any] | None) -> int:
    """Slots the engine should actually be launched with.

    ``load_settings.parallel_slots`` is the CAP the user allows.  In ``auto``
    mode (the default) the engine starts with the smallest shape the policy
    asked for - one slot unless a request or the client-cohort pass asked for
    more - so context is never silently divided by four.  ``fixed`` mode keeps
    the historical behaviour of launching exactly ``parallel_slots``.
    """
    load = normalize_load_settings((server or {}).get('load_settings'))
    cap = max(1, int(load.get('parallel_slots') or 1))
    if str(load.get('parallel_slots_mode') or 'auto') == 'fixed':
        return cap
    try:
        wanted = int(load.get('requested_parallel_slots') or 0)
    except (TypeError, ValueError):
        wanted = 0
    return max(1, min(cap, wanted or 1))


def model_slots_key(path: str | Path) -> str:
    """Stable key for per-model defaults (resolved checkpoint path, lowercase)."""
    text = str(path or '').strip()
    if not text:
        return ''
    try:
        return str(Path(text).expanduser().resolve()).lower()
    except OSError:
        return text.lower()


def normalize_model_slots(raw: Any) -> dict[str, int]:
    """Per-model default parallel slots, keyed by checkpoint path."""
    if not isinstance(raw, dict):
        return {}
    result: dict[str, int] = {}
    for key, value in raw.items():
        path_key = model_slots_key(str(key or ''))
        if not path_key:
            continue
        try:
            slots = int(value)
        except (TypeError, ValueError):
            continue
        result[path_key] = max(1, min(16, slots))
    return result


def get_model_parallel_slots(cfg: dict[str, Any] | None, path: str | Path) -> int | None:
    """Default slot count saved for one model file (None when never set)."""
    slots = normalize_model_slots((cfg or {}).get('model_slots'))
    return slots.get(model_slots_key(path))


def normalize_inference_settings(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return dict(DEFAULT_INFERENCE_SETTINGS)
    effort = str(raw.get('reasoning_effort') or DEFAULT_INFERENCE_SETTINGS['reasoning_effort']).strip().lower()
    if effort not in REASONING_EFFORT_LEVELS:
        effort = DEFAULT_INFERENCE_SETTINGS['reasoning_effort']
    return {
        'temperature': max(0.0, min(2.0, float(raw.get('temperature') if raw.get('temperature') is not None else DEFAULT_INFERENCE_SETTINGS['temperature']))),
        'top_p': max(0.0, min(1.0, float(raw.get('top_p') if raw.get('top_p') is not None else DEFAULT_INFERENCE_SETTINGS['top_p']))),
        'top_k': max(0, min(200, int(raw.get('top_k') if raw.get('top_k') is not None else DEFAULT_INFERENCE_SETTINGS['top_k']))),
        'repeat_penalty': max(1.0, min(2.0, float(raw.get('repeat_penalty') if raw.get('repeat_penalty') is not None else DEFAULT_INFERENCE_SETTINGS['repeat_penalty']))),
        'max_tokens': max(256, min(32768, int(raw.get('max_tokens') if raw.get('max_tokens') is not None else DEFAULT_INFERENCE_SETTINGS['max_tokens']))),
        'reasoning_effort': effort,
    }


def normalize_download_settings(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}
    try:
        parallel = int(raw.get('parallel_connections') if raw.get('parallel_connections') is not None else DEFAULT_DOWNLOAD_SETTINGS['parallel_connections'])
    except (TypeError, ValueError):
        parallel = int(DEFAULT_DOWNLOAD_SETTINGS['parallel_connections'])
    parallel = max(1, min(MAX_DOWNLOAD_PARALLEL_CONNECTIONS, parallel))
    return {
        'parallel_connections': parallel,
    }


def normalize_freetoken_settings(raw: Any) -> dict[str, Any]:
    """Normalize the allow-listed FreeToken CLI settings.

    FreeToken is launched with a fixed argument list.  Keeping its settings
    explicit prevents config values from becoming arbitrary WSL commands while
    still exposing the important cache and scheduling controls.
    """
    if not isinstance(raw, dict):
        raw = {}
    backend = str(raw.get('moe_backend') or DEFAULT_FREETOKEN_SETTINGS['moe_backend']).strip().lower()
    if backend not in FREETOKEN_MOE_BACKENDS:
        backend = DEFAULT_FREETOKEN_SETTINGS['moe_backend']
    try:
        memory_ratio = float(
            raw.get('memory_ratio')
            if raw.get('memory_ratio') is not None
            else DEFAULT_FREETOKEN_SETTINGS['memory_ratio']
        )
    except (TypeError, ValueError):
        memory_ratio = float(DEFAULT_FREETOKEN_SETTINGS['memory_ratio'])

    def bounded_int(key: str, low: int, high: int) -> int:
        try:
            value = int(raw.get(key) if raw.get(key) is not None else DEFAULT_FREETOKEN_SETTINGS[key])
        except (TypeError, ValueError):
            value = int(DEFAULT_FREETOKEN_SETTINGS[key])
        return max(low, min(high, value))

    cache_rate_raw = raw.get('moe_cache_rate')
    try:
        cache_rate = float(
            cache_rate_raw
            if cache_rate_raw is not None
            else DEFAULT_FREETOKEN_SETTINGS['moe_cache_rate']
        )
    except (TypeError, ValueError):
        cache_rate = float(DEFAULT_FREETOKEN_SETTINGS['moe_cache_rate'])

    return {
        'moe_backend': backend,
        'moe_cache_auto': raw.get('moe_cache_auto') is not False,
        'moe_cache_size': bounded_int('moe_cache_size', 0, 100000),
        'moe_cache_rate': max(0.0, min(1.0, cache_rate)),
        'memory_ratio': max(0.1, min(0.99, memory_ratio)),
        'max_running_requests': bounded_int('max_running_requests', 1, 64),
        'max_output_tokens': bounded_int('max_output_tokens', 256, 131072),
        'max_prefill_length': bounded_int('max_prefill_length', 256, 131072),
        'cuda_graph_max_bs': bounded_int('cuda_graph_max_bs', 1, 64),
        'max_seq_len_override': bounded_int('max_seq_len_override', 0, 1048576),
        'moe_cpu_threads': bounded_int('moe_cpu_threads', 0, 256),
        'moe_cpu_layers': str(raw.get('moe_cpu_layers') or '').strip()[:80],
        'moe_hybrid_max_fetch': bounded_int('moe_hybrid_max_fetch', -1, 4096),
        'moe_prefill_hit_d2d': raw.get('moe_prefill_hit_d2d') is True,
        'disable_moe_prefill_overlap': raw.get('disable_moe_prefill_overlap') is True,
        'enable_cache_report': raw.get('enable_cache_report') is True,
    }


def _slug_node_id(value: str) -> str:
    slug = re.sub(r'[^a-z0-9]+', '-', str(value or '').strip().lower()).strip('-')
    return slug[:64] or 'node'


def normalize_remote_node(
    raw: Any,
    *,
    existing_ids: set[str] | None = None,
    reserved_ports: set[int] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError('remote node must be an object')
    label = str(raw.get('label') or '').strip() or 'Remote node'
    node_id = str(raw.get('id') or '').strip() or _slug_node_id(label)
    taken = existing_ids or set()
    base_id = node_id
    suffix = 2
    while node_id in taken:
        node_id = f'{base_id}-{suffix}'
        suffix += 1
    base_url = str(raw.get('base_url') or '').strip().rstrip('/')
    if not base_url:
        raise ValueError('remote node base_url is required')
    parsed = urlparse(base_url)
    if parsed.scheme not in {'http', 'https'} or not parsed.netloc:
        raise ValueError('remote node base_url must be http(s)://host[:port]')
    api_token = str(raw.get('api_token') or '').strip()
    ssh_host = str(raw.get('ssh_host') or '').strip()
    try:
        ssh_local_port = int(raw.get('ssh_local_port') or 0)
    except (TypeError, ValueError):
        ssh_local_port = 0
    try:
        ssh_remote_port = int(raw.get('ssh_remote_port') or 0)
    except (TypeError, ValueError):
        ssh_remote_port = 0
    if ssh_host and ssh_local_port <= 0:
        ssh_local_port = (
            int(parsed.port or 0)
            if parsed.hostname in {'127.0.0.1', 'localhost'} and parsed.port
            else DEFAULT_REMOTE_TUNNEL_PORT
        )
    if ssh_host and ssh_remote_port <= 0:
        ssh_remote_port = 8900
    if ssh_host and reserved_ports and ssh_local_port in reserved_ports:
        previous_port = ssh_local_port
        ssh_local_port = suggest_remote_tunnel_port(reserved_ports=reserved_ports)
        if parsed.hostname in {'127.0.0.1', 'localhost'} and parsed.port == previous_port:
            base_url = parsed._replace(netloc=f'{parsed.hostname}:{ssh_local_port}').geturl().rstrip('/')
    return {
        'id': node_id,
        'label': label,
        'base_url': base_url,
        'api_token': api_token,
        'enabled': raw.get('enabled') is not False,
        'ssh_host': ssh_host,
        'ssh_local_port': ssh_local_port,
        'ssh_remote_port': ssh_remote_port,
        'share_gpu': raw.get('share_gpu') is True,
    }


def normalize_remote_nodes(
    raw: Any,
    *,
    reserved_ports: set[int] | None = None,
) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError('remote_nodes must be a list')
    seen: set[str] = set()
    used_ports = set(reserved_ports or set())
    out: list[dict[str, Any]] = []
    for index, row in enumerate(raw):
        try:
            normalized = normalize_remote_node(
                row,
                existing_ids=seen,
                reserved_ports=used_ports,
            )
        except ValueError as exc:
            raise ValueError(f'remote_nodes[{index}]: {exc}') from exc
        seen.add(normalized['id'])
        if normalized.get('ssh_host'):
            used_ports.add(int(normalized.get('ssh_local_port') or 0))
        out.append(normalized)
    return out


def _server_id_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return sorted({item.strip() for item in raw if isinstance(item, str) and item.strip()})


def _priority_table(raw: Any) -> list[dict[str, Any]]:
    """Engine priority rows: 0 untouchable, 1 most important ... 9 least. First row per engine wins."""
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw:
        if not isinstance(row, dict):
            continue
        server_id = str(row.get('server_id') or '').strip()
        if not server_id or server_id in seen:
            continue
        try:
            priority = max(0, min(9, int(row.get('priority'))))
        except (TypeError, ValueError):
            continue
        seen.add(server_id)
        out.append({'server_id': server_id, 'role': str(row.get('role') or '').strip()[:40], 'priority': priority})
    return out


def _pinned_model_files(raw: Any) -> dict[str, dict[str, str]]:
    """Engine id -> the files that engine may load on a reserved card."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for server_id, files in raw.items():
        if isinstance(files, str):
            files = {'model': files}
        if not isinstance(files, dict):
            continue
        clean = {
            key: files[key].strip() for key in ('model', 'draft', 'mmproj')
            if isinstance(files.get(key), str) and files[key].strip()
        }
        if str(server_id).strip() and clean.get('model'):
            out[str(server_id).strip()] = clean
    return out


def normalize_hardware_settings(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}
    strategy = str(raw.get('gpu_strategy') or DEFAULT_HARDWARE_SETTINGS['gpu_strategy']).strip().lower()
    if strategy not in ('single_largest', 'split_evenly', 'split_by_vram'):
        strategy = DEFAULT_HARDWARE_SETTINGS['gpu_strategy']
    enabled_raw = raw.get('enabled_gpu_indices')
    enabled_indices: list[int] = []
    if isinstance(enabled_raw, list):
        for item in enabled_raw:
            try:
                enabled_indices.append(int(item))
            except (TypeError, ValueError):
                continue
    try:
        max_vram_gb = float(raw.get('max_vram_usage_gb') or 0.0)
    except (TypeError, ValueError):
        max_vram_gb = 0.0
    from core.gpu_policy import normalize_gpu_performance_mode

    try:
        desktop_reserve_gb = float(raw.get('desktop_vram_reserve_gb') or 0.0)
    except (TypeError, ValueError):
        desktop_reserve_gb = 0.0
    ownership_policy = str(
        raw.get('gpu_ownership_policy') or DEFAULT_HARDWARE_SETTINGS['gpu_ownership_policy']
    ).strip().lower()
    if ownership_policy not in ('reject', 'auto_switch'):
        ownership_policy = DEFAULT_HARDWARE_SETTINGS['gpu_ownership_policy']
    return {
        'gpu_strategy': strategy,
        'enabled_gpu_indices': enabled_indices,
        'limit_offload_dedicated_vram': raw.get('limit_offload_dedicated_vram') is not False,
        'offload_kv_cache_to_gpu': raw.get('offload_kv_cache_to_gpu') is not False,
        'max_vram_usage_gb': max(0.0, max_vram_gb),
        'gpu_performance_mode': normalize_gpu_performance_mode(
            raw.get('gpu_performance_mode') or DEFAULT_HARDWARE_SETTINGS['gpu_performance_mode']
        ),
        'desktop_vram_reserve_gb': max(0.0, desktop_reserve_gb),
        'gpu_relief_enabled': raw.get('gpu_relief_enabled') is not False,
        'reserved_gpu_indices': sorted({
            int(item) for item in (raw.get('reserved_gpu_indices') or [])
            if str(item).strip().isdigit()
        }),
        'reserved_gpu_label': str(raw.get('reserved_gpu_label') or '').strip()[:40],
        'reserved_allow_server_ids': _server_id_list(raw.get('reserved_allow_server_ids')),
        'reserved_allow_models': _pinned_model_files(raw.get('reserved_allow_models')),
        'model_priorities': _priority_table(raw.get('model_priorities')),
        'gpu_ownership_policy': ownership_policy,
    }


def normalize_ui_layout(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}
    result: dict[str, Any] = {}
    for key, lo, hi in (
        ('sidenav_width', 120, 480),
        ('inspector_width', 180, 720),
        ('logs_height', 80, 900),
        ('hf_search_left_width', 160, 720),
    ):
        if key not in raw:
            continue
        try:
            result[key] = max(lo, min(hi, int(raw[key])))
        except (TypeError, ValueError):
            continue
    if 'logs_hidden' in raw:
        result['logs_hidden'] = raw.get('logs_hidden') is True
    if 'sidenav_hidden' in raw:
        result['sidenav_hidden'] = raw.get('sidenav_hidden') is True
    if 'sidenav_hidden_mobile' in raw:
        result['sidenav_hidden_mobile'] = raw.get('sidenav_hidden_mobile') is True
    for key in ('engines_show_dflash', 'engines_show_external'):
        if key in raw:
            result[key] = raw.get(key) is not False
    if 'engines_card_filter' in raw:
        val = str(raw.get('engines_card_filter') or '').strip().lower()
        if val in ('both', 'dflash', 'external'):
            result['engines_card_filter'] = val
    elif 'engines_show_dflash' in raw or 'engines_show_external' in raw:
        show_dflash = raw.get('engines_show_dflash') is not False
        show_external = raw.get('engines_show_external') is not False
        if show_dflash and show_external:
            result['engines_card_filter'] = 'both'
        elif show_dflash:
            result['engines_card_filter'] = 'dflash'
        elif show_external:
            result['engines_card_filter'] = 'external'
        else:
            result['engines_card_filter'] = 'both'
    table_raw = raw.get('table_columns')
    if isinstance(table_raw, dict):
        table_columns: dict[str, dict[str, int]] = {}
        for table_key, cols in table_raw.items():
            if not isinstance(cols, dict):
                continue
            safe_key = str(table_key).strip()
            if not safe_key:
                continue
            normalized_cols: dict[str, int] = {}
            for col_id, width in cols.items():
                try:
                    value = int(width)
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    normalized_cols[str(col_id)] = value
            if normalized_cols:
                table_columns[safe_key] = normalized_cols
        if table_columns:
            result['table_columns'] = table_columns
    valid_views = {'chat', 'server', 'models', 'devices', 'docs', 'catalog', 'settings'}
    if 'active_view' in raw:
        view = str(raw.get('active_view') or '').strip()
        if view in valid_views:
            result['active_view'] = view
    if 'inspector_collapsed' in raw:
        result['inspector_collapsed'] = raw.get('inspector_collapsed') is True
    valid_inspector_tabs = {'info', 'load'}
    if 'inspector_tab' in raw:
        tab = str(raw.get('inspector_tab') or '').strip()
        if tab in valid_inspector_tabs:
            result['inspector_tab'] = tab
    valid_settings_panels = {
        'app-settings',
        'ws-checkpoints', 'ws-locations',
        'hw-system', 'hw-gpus', 'hw-strategy', 'hw-live',
        'gw-engines', 'gw-network', 'gw-behavior', 'gw-preset',
        'rt-runtimes',
        'int-mcp',
        'int-api-providers',
    }
    if 'settings_panel' in raw:
        panel = str(raw.get('settings_panel') or '').strip()
        if panel in valid_settings_panels:
            result['settings_panel'] = panel
    return result


def get_dflash_root(cfg: dict[str, Any] | None = None) -> Path:
    config = cfg if cfg is not None else load_config()
    raw = (
        os.environ.get('DFLASH_ROOT_OVERRIDE')
        or config.get('dflash_root')
        or os.environ.get('DFLASH_ROOT')
        or ROOT
    )
    return Path(str(raw)).resolve()


def _legacy_user_config_candidates() -> list[Path]:
    """Return older per-user config locations used by installed builds."""
    return [
        default_user_data_root() / 'config.json',
        Path.home() / 'DFlash Console' / 'config.json',
    ]


def _inherit_legacy_api_providers(data: dict[str, Any]) -> None:
    """Keep a source checkout connected to providers configured in the app.

    The development checkout and the installed Windows shell use different
    config roots. When the checkout has no provider list yet, inherit the
    existing installed provider definitions, including their locally stored
    keys, without printing or exposing those keys.
    """
    if data.get('api_providers'):
        return
    if not is_source_checkout(PACKAGE_ROOT):
        return
    try:
        current = CONFIG_PATH.resolve()
    except OSError:
        current = CONFIG_PATH
    seen: set[str] = set()
    for candidate in _legacy_user_config_candidates():
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        key = str(resolved).lower()
        if key in seen or resolved == current or not resolved.is_file():
            continue
        seen.add(key)
        try:
            with resolved.open(encoding='utf-8') as handle:
                legacy = json.load(handle)
        except (OSError, ValueError):
            continue
        providers = legacy.get('api_providers') if isinstance(legacy, dict) else None
        if isinstance(providers, list) and providers:
            data['api_providers'] = providers
            return


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {'ui_port': 8900, 'gateway_port': DEFAULT_GATEWAY_PORT, 'dflash_root': str(ROOT), 'servers': []}
    # utf-8-sig also accepts a byte-order mark. Windows PowerShell 5.1 wrote one
    # into config.json on fresh installs (setup before 0.3.301), which made
    # every API call fail with "Unexpected UTF-8 BOM".
    with CONFIG_PATH.open(encoding='utf-8-sig') as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError('config.json must be a JSON object')
    servers = data.get('servers')
    if not isinstance(servers, list):
        data['servers'] = []
    try:
        data['gateway_port'] = int(data.get('gateway_port') or DEFAULT_GATEWAY_PORT)
    except (TypeError, ValueError):
        data['gateway_port'] = DEFAULT_GATEWAY_PORT
    data['gateway_server_id'] = str(data.get('gateway_server_id') or '').strip()
    data['hardware_settings'] = normalize_hardware_settings(data.get('hardware_settings'))
    data['download_settings'] = normalize_download_settings(data.get('download_settings'))
    data['model_slots'] = normalize_model_slots(data.get('model_slots'))
    if 'remote_nodes' in data:
        data['remote_nodes'] = normalize_remote_nodes(data.get('remote_nodes'))
    from core.api_providers import normalize_api_providers

    _inherit_legacy_api_providers(data)
    data['api_providers'] = normalize_api_providers(data.get('api_providers'))
    if 'ui_layout' in data:
        data['ui_layout'] = normalize_ui_layout(data.get('ui_layout'))
    return validate_config(data)


def reserved_ports(cfg: dict[str, Any] | None = None) -> dict[int, str]:
    """Map of every reserved port (ui + gateway + servers + runtimes) to its owner label."""
    config = cfg or load_config()
    ports: dict[int, str] = {
        int(config.get('ui_port') or 8900): 'ui_port',
        int(config.get('gateway_port') or DEFAULT_GATEWAY_PORT): 'gateway_port',
    }
    for row in config.get('servers') or []:
        if not isinstance(row, dict):
            continue
        port = int(row.get('port') or 0)
        if port:
            ports[port] = f"server:{str(row.get('id') or '')}"
    for row in config.get('runtimes') or []:
        if not isinstance(row, dict):
            continue
        port = int(row.get('port') or 0)
        if port:
            ports[port] = f"runtime:{str(row.get('id') or '')}"
    return ports


def _loopback_port_is_live(port: int, *, timeout: float = 0.4) -> bool:
    import socket

    try:
        with socket.create_connection(('127.0.0.1', int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def suggest_remote_tunnel_port(
    *,
    reserved_ports: set[int] | None = None,
) -> int:
    """Choose a local SSH-forward port outside the Console engine ranges."""
    used = {int(port) for port in (reserved_ports or set()) if int(port or 0) > 0}
    for offset in range(64):
        port = DEFAULT_REMOTE_TUNNEL_PORT + offset
        if port in used or _loopback_port_is_live(port):
            continue
        return port
    candidate = DEFAULT_REMOTE_TUNNEL_PORT + 64
    while candidate < 65535 and (candidate in used or _loopback_port_is_live(candidate)):
        candidate += 1
    return candidate


def suggest_server_port(*, cfg: dict[str, Any] | None = None) -> int:
    """Suggest a free llama engine port.

    Skips ports reserved in config and ports with a live listener so a
    foreign app sitting on 8090 cannot block Qwen from starting.
    """
    config = cfg or load_config()
    used = set(reserved_ports(config))
    for port in DEFAULT_ENGINE_PORTS:
        if port in used:
            continue
        if _loopback_port_is_live(port):
            used.add(port)
            continue
        return port
    candidate = (max(used) + 1) if used else 8090
    while candidate < 65535 and (candidate in used or _loopback_port_is_live(candidate)):
        candidate += 1
    return candidate


def suggest_runtime_port(*, cfg: dict[str, Any] | None = None) -> int:
    """Suggest a free port for a non-llama runtime (prefers the 8910+ band).

    Skips ports that are already reserved in config AND ports with a live
    listener (e.g. an orphaned worker from a previous session still holding a
    port), so two runtimes never collide on the same loopback port.
    """
    config = cfg or load_config()
    used = set(reserved_ports(config))
    for port in DEFAULT_RUNTIME_PORTS:
        if port in used:
            continue
        if _loopback_port_is_live(port):
            used.add(port)
            continue
        return port
    candidate = (max(used) + 1) if used else 8910
    while candidate < 65535 and _loopback_port_is_live(candidate):
        candidate += 1
    return candidate


def _running_under_pytest() -> bool:
    """True anywhere in a pytest process: during a test and between tests.

    PYTEST_CURRENT_TEST is unset between tests, so a background thread that a
    test started could still save its fake config over the real config.json
    (it replaced a developer's config on 2026-11-24).
    """
    return bool(os.environ.get('PYTEST_CURRENT_TEST')) or 'pytest' in sys.modules


def save_config(cfg: dict[str, Any]) -> None:
    validate_config(cfg)
    if _running_under_pytest():
        default_cfg = (ROOT / 'config.json').resolve()
        try:
            if CONFIG_PATH.resolve() == default_cfg:
                return
        except OSError:
            if CONFIG_PATH == ROOT / 'config.json':
                return
    payload = json.dumps(cfg, indent=2) + '\n'
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_name = ''
    with _CONFIG_SAVE_LOCK:
        with _config_file_lock() as locked:
            if not locked:
                return
            try:
                fd, temp_name = tempfile.mkstemp(
                    prefix=f'.{CONFIG_PATH.name}.',
                    suffix='.tmp',
                    dir=str(CONFIG_PATH.parent),
                    text=True,
                )
                with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                _replace_config_file(temp_name)
                temp_name = ''
            finally:
                if temp_name:
                    try:
                        os.unlink(temp_name)
                    except OSError:
                        pass


def _replace_config_file(temp_name: str) -> None:
    """Atomically replace config, tolerating short Windows file locks.

    Electron, antivirus, and file-indexing readers can briefly deny the
    destination during an otherwise valid save. Keep the atomic replacement,
    but retry the transient Windows failure before surfacing HTTP 500.
    """
    attempts = 6 if os.name == 'nt' else 1
    for attempt in range(attempts):
        try:
            os.replace(temp_name, CONFIG_PATH)
            return
        except PermissionError:
            if attempt >= attempts - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


@contextmanager
def _config_file_lock(*, timeout_s: float = 15.0) -> Iterator[bool]:
    lock_path = CONFIG_PATH.with_name(f'{CONFIG_PATH.name}.lock')
    acquired = False
    with lock_path.open('a+b') as handle:
        handle.seek(0)
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt

            deadline = time.monotonic() + max(0.1, float(timeout_s))
            while time.monotonic() < deadline:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl

            deadline = time.monotonic() + max(0.1, float(timeout_s))
            while time.monotonic() < deadline:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    time.sleep(0.05)
        if not acquired:
            yield False
            return
        try:
            yield True
        finally:
            if os.name == 'nt':
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def update_server_runtime(
    server_id: str,
    *,
    engine_on: bool | None = None,
    loaded_by: str | None = None,
    component_key: str | None = None,
    component_label: str | None = None,
    component_role: str | None = None,
    clear_identity: bool = False,
) -> dict[str, Any]:
    cfg = load_config()
    entry = get_server(cfg, server_id)
    if not entry:
        return {'engine_on': False}

    changed = False
    if engine_on is not None and (entry.get('engine_on') is True) != bool(engine_on):
        entry['engine_on'] = bool(engine_on)
        changed = True
    if clear_identity:
        # A fresh start replaces the previous run's caller attribution.  The
        # stored owner is runtime state too; retaining it while the listener
        # is idle makes an unloaded engine look as though an app still owns it.
        for key in ('loaded_by', 'component_key', 'component_label', 'component_role'):
            if entry.pop(key, None) is not None:
                changed = True
    if loaded_by is not None:
        label = str(loaded_by or '').strip()
        if label and entry.get('loaded_by') != label:
            entry['loaded_by'] = label
            changed = True
    for key, value in (
        ('component_key', component_key),
        ('component_label', component_label),
        ('component_role', component_role),
    ):
        if value is None:
            continue
        text = str(value or '').strip()
        if text and entry.get(key) != text:
            entry[key] = text
            changed = True
    if changed:
        entry.pop('checkpoint_loaded', None)
        save_config(cfg)

    return {
        'engine_on': entry.get('engine_on') is True,
        'loaded_by': str(entry.get('loaded_by') or '').strip(),
        'component_key': str(entry.get('component_key') or '').strip(),
        'component_label': str(entry.get('component_label') or '').strip(),
        'component_role': str(entry.get('component_role') or '').strip(),
    }


def apply_server_listen_port(
    server_id: str,
    port: int,
    *,
    cfg: dict[str, Any] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Move an engine profile to ``port`` and keep ``api_url`` in sync."""
    config = cfg if cfg is not None else load_config()
    entry = get_server(config, server_id)
    if not entry:
        return {'success': False, 'error': 'server not found'}
    host = str(entry.get('host') or '127.0.0.1').strip() or '127.0.0.1'
    new_port = int(port)
    api_url = f'http://{host}:{new_port}/v1'
    entry['port'] = new_port
    entry['api_url'] = api_url
    if persist:
        save_config(config)
    return {'success': True, 'port': new_port, 'api_url': api_url, 'host': host}


def get_server(cfg: dict[str, Any], server_id: str) -> dict[str, Any] | None:
    for entry in cfg.get('servers') or []:
        if isinstance(entry, dict) and str(entry.get('id') or '') == server_id:
            return entry
    return None


def infer_server_profile(entry: dict[str, Any]) -> str:
    """Pick a sane default profile when config omits one.

    Legacy engines like ``gemma-12b-ar`` must not fall back to ``gemma-chat``
    (31B + DFlash draft) when they only expose a 12B API alias.
    """
    server_id = str(entry.get('id') or '').strip().lower()
    model_id = str(entry.get('model_id') or '').strip().lower()

    if 'embed' in server_id or server_id.startswith('nomic'):
        return 'nomic-embed'

    if server_id in {'gemma-12b-ar', 'gemma-12-ar'} or (
        '12b' in server_id and '-ar' in server_id
    ):
        return 'gemma-12-ar'

    if 'dflash' in server_id or 'dflash' in model_id:
        if '12' in server_id or '12b' in model_id:
            return 'gemma-12-dflash'
        if 'qwen' in server_id or 'qwen' in model_id:
            return 'qwen-dflash'
        return 'gemma-chat'

    if 'qwen' in server_id or 'qwen' in model_id:
        return 'qwen-ar'

    if 'bonsai' in server_id:
        return 'bonsai-spec' if 'spec' in server_id else 'bonsai'

    if 'gemma' in model_id and '12' in model_id and '31' not in model_id:
        return 'gemma-12-ar'
    if 'gemma' in model_id and '31' in model_id:
        return 'gemma-chat'

    return 'gemma-chat'


def normalize_tensor_split(raw: Any) -> str:
    """Return a llama.cpp ``--tensor-split`` value ("0.5,0.5") or '' when invalid."""
    if isinstance(raw, (list, tuple)):
        parts = [str(item) for item in raw]
    else:
        parts = str(raw or '').replace(';', ',').split(',')
    weights: list[float] = []
    for part in parts:
        text = part.strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError:
            return ''
        if value < 0 or value != value:
            return ''
        weights.append(value)
    total = sum(weights)
    if len(weights) < 2 or total <= 0:
        return ''
    return ','.join(f'{value / total:.4f}' for value in weights)


def normalize_server(entry: dict[str, Any]) -> dict[str, Any]:
    port = int(entry.get('port') or 0)
    host = str(entry.get('host') or '127.0.0.1').strip() or '127.0.0.1'
    api_url = str(entry.get('api_url') or f'http://{host}:{port}/v1').strip().rstrip('/')
    idle_minutes = entry.get('idle_unload_minutes')
    if idle_minutes is None:
        # No idle unload unless an entry asks for it: models stay loaded until an
        # API call unloads them (Ilan 19 Dec 2026 01:07).
        idle_seconds = int(entry.get('idle_unload_seconds') or 0)
        idle_minutes = max(0, round(idle_seconds / 60))
    target_path = str(entry.get('target_path') or '').strip()
    draft_path = str(entry.get('draft_path') or '').strip()
    result = {
        'id': str(entry.get('id') or '').strip(),
        'label': str(entry.get('label') or entry.get('id') or 'Server').strip(),
        'profile': str(entry.get('profile') or infer_server_profile(entry)).strip(),
        'port': port,
        'host': host,
        'api_url': api_url,
        'model_id': str(entry.get('model_id') or '').strip(),
        'gpu_device': str(entry.get('gpu_device') or 'auto').strip().lower() or 'auto',
        'context_size': max(2048, int(entry.get('context_size') or 8192)),
        'context_max': max(2048, int(entry.get('context_max') or DEFAULT_CONTEXT_MAX)),
        'idle_unload_minutes': max(0, int(idle_minutes or 0)),
        'enabled': entry.get('enabled', True) is not False,
        'engine_on': entry.get('engine_on') is True,
        'loaded_by': str(entry.get('loaded_by') or '').strip(),
        'component_key': str(entry.get('component_key') or '').strip(),
        'component_label': str(entry.get('component_label') or '').strip(),
        'component_role': str(entry.get('component_role') or '').strip(),
        'load_settings': normalize_load_settings(entry.get('load_settings')),
        'inference_settings': normalize_inference_settings(entry.get('inference_settings')),
    }
    if target_path:
        result['target_path'] = target_path
    if draft_path:
        result['draft_path'] = draft_path
    if entry.get('dflash_draft_disabled') is True:
        result['dflash_draft_disabled'] = True
        reason = str(entry.get('dflash_draft_disabled_reason') or '').strip()
        if reason:
            result['dflash_draft_disabled_reason'] = reason
    mmproj_path = str(entry.get('mmproj_path') or '').strip()
    if mmproj_path:
        result['mmproj_path'] = mmproj_path
    tensor_split = normalize_tensor_split(entry.get('tensor_split'))
    if tensor_split:
        # Per-engine layer split, used when gpu_device is 'auto' (e.g. keep a big
        # model inside each GPU's memory cap instead of the 2:1 by-VRAM default).
        result['tensor_split'] = tensor_split
    if entry.get('vision') is False:
        result['vision'] = False
    if entry.get('gpu_locked') is True:
        result['gpu_locked'] = True
    if entry.get('share_gpu') is True:
        # Loads beside other models under the 90% card budget (core/shared_card.py).
        result['share_gpu'] = True
        need = int(entry.get('vram_need_mib') or 0)
        if need > 0:
            result['vram_need_mib'] = need
    from core.model_presets import clamp_server_context_fields

    result = clamp_server_context_fields(result)
    engine_mode = str(entry.get('engine_mode') or '').strip().lower()
    profile_name = str(result.get('profile') or '').strip().lower()
    if engine_mode:
        result['engine_mode'] = engine_mode
    elif profile_name in EMBEDDING_PROFILES:
        result['engine_mode'] = 'embedding'
    pooling = str(entry.get('pooling') or '').strip().lower()
    if pooling:
        result['pooling'] = pooling
    elif profile_name in EMBEDDING_PROFILES:
        result['pooling'] = 'mean'
    embed_raw = entry.get('embedding_settings')
    if isinstance(embed_raw, dict):
        result['embedding_settings'] = {
            'dimensions': int(embed_raw.get('dimensions') or 768),
            'parameters': str(embed_raw.get('parameters') or '137M'),
            'architecture': str(embed_raw.get('architecture') or 'nomic-bert'),
            'model_family': str(embed_raw.get('model_family') or 'nomic-embed-text'),
            'model_version': str(embed_raw.get('model_version') or 'v1.5'),
        }
    elif profile_name in EMBEDDING_PROFILES:
        result['embedding_settings'] = {
            'dimensions': 768,
            'parameters': '137M',
            'architecture': 'nomic-bert',
            'model_family': 'nomic-embed-text',
            'model_version': 'v1.5',
        }
    return result


def list_servers(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    data = cfg or load_config()
    result: list[dict[str, Any]] = []
    for entry in data.get('servers') or []:
        if not isinstance(entry, dict):
            continue
        normalized = normalize_server(entry)
        if normalized['id']:
            result.append(normalized)
    return result


def normalize_runtime(entry: dict[str, Any]) -> dict[str, Any]:
    """Normalize one non-llama runtime entry from ``runtimes[]``."""
    port = int(entry.get('port') or 0)
    host = str(entry.get('host') or '127.0.0.1').strip() or '127.0.0.1'
    api_url = str(entry.get('api_url') or f'http://{host}:{port}').strip().rstrip('/')
    device_policy = str(entry.get('device_policy') or 'auto').strip().lower()
    if device_policy not in ('auto', 'gpu', 'cpu'):
        device_policy = 'auto'
    return {
        'id': str(entry.get('id') or '').strip(),
        'runtime_id': str(entry.get('runtime_id') or '').strip(),
        'label': str(entry.get('label') or entry.get('id') or 'Runtime').strip(),
        'port': port,
        'host': host,
        'api_url': api_url,
        'gpu_device': _normalize_runtime_gpu_device(entry.get('gpu_device')),
        'device_policy': device_policy,
        'default_voice': str(entry.get('default_voice') or '').strip(),
        'default_model': str(entry.get('default_model') or '').strip(),
        'vram_budget_mb': max(0, int(entry.get('vram_budget_mb') or 0)),
        'allow_cpu_fallback': entry.get('allow_cpu_fallback') is not False,
        'enabled': entry.get('enabled', True) is not False,
        **({'keep_loaded': True} if entry.get('keep_loaded') else {}),
        # STT-specific settings (faster-whisper + whisper.cpp)
        'compute_type': str(entry.get('compute_type') or 'auto').strip(),
        'language': str(entry.get('language') or '').strip(),
        'task': str(entry.get('task') or 'transcribe').strip() or 'transcribe',
        'beam_size': max(1, min(16, int(entry.get('beam_size') or 5))),
        'vad_filter': entry.get('vad_filter') is not False,  # on unless turned off (stops Whisper inventing words on silence)
        'temperature': max(0.0, min(2.0, float(entry.get('temperature') if entry.get('temperature') is not None else 0.0))),
        'cpu_threads': max(0, int(entry.get('cpu_threads') or 0)),
        'num_workers': max(0, int(entry.get('num_workers') or 0)),
        'freetoken_settings': (
            normalize_freetoken_settings(entry.get('freetoken_settings'))
            if str(entry.get('runtime_id') or '').strip().lower() == 'freetoken'
            else {}
        ),
    }


def _normalize_runtime_gpu_device(raw: Any) -> str:
    value = str(raw or 'auto').strip().lower()
    if value in {'', 'auto', 'default'}:
        return 'auto'
    try:
        return str(max(0, min(128, int(value))))
    except (TypeError, ValueError):
        return 'auto'


def list_runtimes(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    data = cfg or load_config()
    result: list[dict[str, Any]] = []
    for entry in data.get('runtimes') or []:
        if not isinstance(entry, dict):
            continue
        normalized = normalize_runtime(entry)
        if normalized['id']:
            result.append(normalized)
    return result


def ensure_runtime_entry(
    runtime_id: str,
    *,
    label: str = '',
    port: int = 0,
    device_policy: str = 'auto',
    defaults: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add a ``runtimes[]`` entry for a non-llama runtime if missing, then persist.

    Fresh installs and first imports need a persistent entry so the Speech &
    runtimes settings panel lists the runtime and its settings survive restarts.
    Idempotent: an existing entry for ``runtime_id`` is returned unchanged.
    """
    config = dict(cfg or load_config())
    entries = config.get('runtimes')
    if not isinstance(entries, list):
        entries = []
    for entry in entries:
        if isinstance(entry, dict) and str(entry.get('runtime_id') or '') == str(runtime_id):
            return entry
    entry = {
        'id': f'runtime-{runtime_id}',
        'runtime_id': str(runtime_id),
        'label': str(label or runtime_id),
        'port': int(port) or 0,
        'device_policy': str(device_policy or 'auto'),
        'enabled': True,
    }
    if isinstance(defaults, dict):
        entry.update(defaults)
    entries.append(entry)
    config['runtimes'] = entries
    try:
        save_config(config)
    except Exception:
        pass
    return entry


def normalize_model_libraries(raw: Any, *, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    from core.model_paths import normalize_model_libraries as _normalize

    return _normalize(raw, cfg=cfg or load_config())
