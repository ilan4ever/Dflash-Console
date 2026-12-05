"""Hugging Face Hub search and download helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from core.config import PACKAGE_ROOT, ROOT, load_config, normalize_download_settings
from core.dflash_generation import dflash_generation_label, repo_dflash_generation
from core.model_paths import allowed_model_roots, get_download_dir, get_library_by_id

HF_API = 'https://huggingface.co/api'
HF_BASE = 'https://huggingface.co'
logger = logging.getLogger(__name__)
_readme_memory: dict[str, str] = {}
_readme_memory_lock = threading.Lock()
_readme_fetch_locks: dict[str, threading.Lock] = {}
_files_memory: dict[str, list[dict[str, Any]]] = {}
_files_memory_lock = threading.Lock()
_files_bg_running: set[str] = set()
_files_bg_lock = threading.Lock()
_files_disk_loaded = False
_FILES_CACHE_PATH = ROOT / 'logs' / 'hf-files-cache.json'
_local_repo_resolution_cache: dict[str, str] = {}
_local_repo_resolution_lock = threading.Lock()

HF_CATEGORIES: dict[str, dict[str, Any]] = {
    'supported': {
        'label': 'Supported in Console',
        'search': '',
        'filter': '',
        'gguf_only': False,
        'composite': True,
    },
    'all': {
        'label': 'All models',
        'search': '',
        'filter': '',
        'gguf_only': False,
    },
    'dflash': {
        'label': 'DFlash 1 Accelerator',
        'search': 'dflash gguf',
        'filter': 'gguf',
        'gguf_only': True,
    },
    'dflash2': {
        'label': 'DFlash 2 Accelerator',
        'search': 'dflash2 gguf',
        'filter': 'gguf',
        'gguf_only': True,
    },
    'text-generation': {
        'label': 'Text generation',
        'search': 'gguf',
        'filter': 'text-generation',
        'gguf_only': True,
    },
    'all-gguf': {
        'label': 'All GGUF',
        'search': 'gguf',
        'filter': 'gguf',
        'gguf_only': True,
    },
    'text-to-speech': {
        'label': 'Text-to-speech',
        'search': '',
        'filter': 'text-to-speech',
        'gguf_only': False,
    },
    'automatic-speech-recognition': {
        'label': 'Speech-to-text',
        'search': '',
        'filter': 'automatic-speech-recognition',
        'gguf_only': False,
    },
    'image-to-text': {
        'label': 'OCR / image-to-text',
        'search': '',
        'filter': 'image-to-text',
        'gguf_only': False,
    },
    'feature-extraction': {
        'label': 'Embeddings',
        'search': '',
        'filter': 'feature-extraction',
        'gguf_only': False,
    },
}

SUPPORTED_SOURCE_CATEGORIES = (
    'dflash',
    'all-gguf',
    'automatic-speech-recognition',
    'text-to-speech',
    'image-to-text',
    'feature-extraction',
)

_SUPPORTED_MODALITIES = frozenset({
    'llm',
    'vision',
    'embedding',
    'speech-to-text',
    'text-to-speech',
})

# Pipeline components such as Wan2.2's ``models_t5_*.pth`` / ``*_VAE.pth``
# are part of the repo download, so they must count toward the on-disk total.
_DOWNLOAD_EXTENSIONS = (
    '.gguf', '.safetensors', '.onnx', '.bin', '.pt', '.pth', '.ckpt', '.ggml', '.mlmodel',
)


def _use_gguf_only(category: str | None) -> bool:
    cat_key = str(category or 'dflash').strip().lower()
    cat = HF_CATEGORIES.get(cat_key, HF_CATEGORIES['dflash'])
    if cat_key in ('supported', 'all'):
        return False
    return bool(cat.get('gguf_only', True))


_download_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_HISTORY_PATH = ROOT / 'logs' / 'hf-download-history.json'
_PENDING_PATH = ROOT / 'logs' / 'hf-download-pending.json'
_MAX_HISTORY = 200
_history_loaded = False
_pending_loaded = False
_cleared_ids: set[str] = set()
_discover_roots_override: list[Path] | None = None
_disk_scan_at = 0.0
_incomplete_scan_at = 0.0
_incomplete_scan_lock = threading.Lock()
_DISK_SCAN_TTL = 60.0
_MIN_DISK_FILE_BYTES = 10_000
_repo_lookup_lock = threading.Lock()
_repo_lookup_inflight: dict[str, threading.Event] = {}
_repo_lookup_results: dict[str, list[dict[str, Any]]] = {}


def _is_under_allowed_model_root(path: Path, cfg: dict[str, Any]) -> bool:
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return False
    for root in allowed_model_roots(cfg):
        try:
            if resolved.is_relative_to(root.expanduser().resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def _hf_headers(*, accept_json: bool = True) -> dict[str, str]:
    headers = {'User-Agent': 'DFlash-Console/0.1'}
    if accept_json:
        headers['Accept'] = 'application/json'
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token.strip()}'
    return headers


def _parse_link_next(header: str | None) -> str | None:
    for part in str(header or '').split(','):
        piece = part.strip()
        if 'rel="next"' not in piece and "rel='next'" not in piece:
            continue
        start = piece.find('<')
        end = piece.find('>')
        if start >= 0 and end > start:
            return piece[start + 1:end]
    return None


def _run_with_timeout(func, timeout: float):
    """Run func with a wall-clock cap. urllib timeouts often do not fire on Windows."""
    from concurrent.futures import ThreadPoolExecutor, wait

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(func)
        done, _ = wait((future,), timeout=max(0.05, float(timeout)))
        if not done:
            raise TimeoutError(f'timed out after {timeout}s')
        return future.result(timeout=0)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# Cached session. Must not share its name with _requests_ipv4_session() below: the
# def would rebind the name, and the "cached" value would be the function itself.
_REQUESTS_IPV4_SESSION: Any = None
_requests_ipv4_lock = threading.Lock()


def _curl_available() -> bool:
    import shutil

    return bool(shutil.which('curl.exe') or shutil.which('curl'))


def _http_host(url: str) -> str:
    return urllib.parse.urlparse(str(url or '')).netloc.lower().split(':', 1)[0]


def _parse_curl_response(raw: bytes) -> tuple[bytes, dict[str, str]]:
    blocks = raw.split(b'\r\n\r\n')
    if len(blocks) < 2:
        blocks = raw.split(b'\n\n')
    body = blocks[-1]
    header_block = blocks[-2] if len(blocks) >= 2 else b''
    hdrs: dict[str, str] = {}
    for line in header_block.decode('latin-1', errors='replace').splitlines():
        if line.lower().startswith('http/'):
            continue
        if ':' not in line:
            continue
        key, value = line.split(':', 1)
        hdrs[key.strip()] = value.strip()
    return body, hdrs


def _http_bytes_curl(url: str, *, timeout: float, headers: dict[str, str]) -> tuple[bytes, dict[str, str]]:
    """Windows-friendly GET — curl resolves IPv4 quickly when Python stalls on IPv6."""
    import shutil
    import subprocess

    curl = shutil.which('curl.exe') or shutil.which('curl')
    if not curl:
        raise RuntimeError('curl not found')
    budget = max(1.0, float(timeout))
    cmd = [
        curl,
        '-sS',
        '-L',
        '--connect-timeout',
        str(min(8, int(budget))),
        '--max-time',
        str(max(1, int(budget))),
        '-D',
        '-',
        '-o',
        '-',
    ]
    for key, value in headers.items():
        cmd.extend(['-H', f'{key}: {value}'])
    cmd.append(url)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=budget + 5.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f'timed out after {budget}s') from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode('utf-8', errors='replace').strip() or f'curl exit {proc.returncode}'
        raise urllib.error.URLError(detail)
    body, hdrs = _parse_curl_response(proc.stdout)
    return body, hdrs


def _requests_ipv4_session():
    global _REQUESTS_IPV4_SESSION
    if _REQUESTS_IPV4_SESSION is not None:
        return _REQUESTS_IPV4_SESSION
    with _requests_ipv4_lock:
        if _REQUESTS_IPV4_SESSION is not None:
            return _REQUESTS_IPV4_SESSION
        import socket

        import requests
        from requests.adapters import HTTPAdapter

        class _IPv4HTTPAdapter(HTTPAdapter):
            def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
                import urllib3.util.connection as urllib3_connection

                urllib3_connection.allowed_gai_family = lambda: socket.AF_INET
                super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)

        session = requests.Session()
        adapter = _IPv4HTTPAdapter(pool_connections=4, pool_maxsize=8)
        session.mount('https://', adapter)
        session.mount('http://', adapter)
        _REQUESTS_IPV4_SESSION = session
        return _REQUESTS_IPV4_SESSION


def _http_bytes(url: str, *, timeout: float = 20.0, accept_json: bool = True) -> tuple[bytes, dict[str, str]]:
    """GET bytes with a timeout that actually fires on Windows (requests/urllib3)."""
    headers = _hf_headers(accept_json=accept_json)
    timeout = max(0.2, float(timeout))
    connect = min(8.0, timeout)
    host = _http_host(url)
    if os.name == 'nt' and host.endswith('huggingface.co') and _curl_available():
        try:
            return _http_bytes_curl(url, timeout=timeout, headers=headers)
        except (TimeoutError, urllib.error.URLError, OSError, RuntimeError):
            pass
    try:
        import requests
    except ImportError:
        if _curl_available():
            return _http_bytes_curl(url, timeout=timeout, headers=headers)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), {str(key): str(value) for key, value in resp.headers.items()}
    try:
        resp = _requests_ipv4_session().get(
            url,
            headers=headers,
            timeout=(connect, timeout),
            allow_redirects=True,
        )
    except requests.Timeout as exc:
        raise TimeoutError(str(exc) or f'timed out after {timeout}s') from exc
    except requests.RequestException as exc:
        raise urllib.error.URLError(str(exc)) from exc
    if resp.status_code >= 400:
        raise urllib.error.HTTPError(
            url,
            int(resp.status_code),
            str(resp.reason or ''),
            hdrs=resp.headers,
            fp=None,
        )
    return resp.content, {str(key): str(value) for key, value in resp.headers.items()}


def _request_json(url: str, *, timeout: float = 20.0) -> Any:
    payload, _next = _request_json_page(url, timeout=timeout)
    return payload


def _request_json_page(url: str, *, timeout: float = 20.0) -> tuple[Any, str | None]:
    body, headers = _http_bytes(url, timeout=timeout, accept_json=True)
    payload = json.loads(body.decode('utf-8', errors='replace') or 'null')
    return payload, _parse_link_next(headers.get('Link') or headers.get('link'))


def _request_text(url: str, *, timeout: float = 20.0) -> str:
    body, _headers = _http_bytes(url, timeout=timeout, accept_json=False)
    return body.decode('utf-8', errors='replace')


def _parse_iso_ts(iso_ts: str | None):
    if not iso_ts:
        return None
    try:
        from datetime import datetime, timezone

        value = str(iso_ts)
        if value.endswith('Z'):
            value = value[:-1] + '+00:00'
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (TypeError, ValueError):
        return None


def _time_ago(iso_ts: str | None) -> str:
    dt = _parse_iso_ts(iso_ts)
    if not dt:
        return '—'
    from datetime import datetime, timezone

    seconds = max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
    if seconds < 3600:
        return f'{max(1, seconds // 60)}m ago'
    if seconds < 86400:
        return f'{seconds // 3600}h ago'
    return f'{seconds // 86400}d ago'


def _days_since(iso_ts: str | None) -> int | None:
    dt = _parse_iso_ts(iso_ts)
    if not dt:
        return None
    from datetime import datetime, timezone

    seconds = max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
    return seconds // 86400


def _format_downloads(count: int | float | None) -> str:
    value = int(count or 0)
    if value >= 1_000_000:
        return f'{value / 1_000_000:.1f}M'
    if value >= 1000:
        return f'{value / 1000:.1f}k'
    return str(value)


def _size_from_hub_storage(raw: dict[str, Any] | None) -> tuple[float | None, str]:
    """Repo disk size from Hub usedStorage — no file-tree walk."""
    if not isinstance(raw, dict):
        return None, '—'
    used = raw.get('usedStorage')
    if not isinstance(used, (int, float)):
        used = raw.get('used_storage')
    if not isinstance(used, (int, float)) or float(used) <= 0:
        return None, '—'
    from core.hf_model_fit import bytes_to_size_gb

    size_gb = bytes_to_size_gb(used)
    if not isinstance(size_gb, (int, float)) or float(size_gb) <= 0:
        return None, '—'
    return float(size_gb), f'{float(size_gb):g} GB'


_PARAM_B_RE = re.compile(r'(\d+(?:\.\d+)?)\s*b\b', re.I)
_PARAM_M_RE = re.compile(r'(?<![a-z0-9])(\d+(?:\.\d+)?)\s*m(?:-|$|\b)', re.I)


def estimate_disk_size_from_name(repo_id: str, *, has_gguf: bool = False) -> tuple[float | None, str]:
    """Rough on-disk size from the parameter tag in the repo name (1B, 270M)."""
    name = str(repo_id or '').split('/')[-1].lower().replace('_', '-')
    billions = [float(match) for match in _PARAM_B_RE.findall(name)]
    millions = [float(match) / 1000.0 for match in _PARAM_M_RE.findall(name)]
    params_b = max(billions + millions) if billions or millions else None
    if not params_b or params_b <= 0 or params_b > 2000:
        return None, '—'
    size_gb = round(params_b * (0.55 if has_gguf else 2.0), 2)
    if size_gb <= 0:
        return None, '—'
    return size_gb, f'~{size_gb:g} GB'


def _download_size_from_repo_info(
    raw: dict[str, Any] | None,
) -> tuple[float | None, str, int | None, str]:
    """Card size for the current revision, with provenance ('files' / 'quant')."""
    if not isinstance(raw, dict):
        return None, '—', None, ''
    from core.hf_model_fit import bytes_to_size_gb

    siblings = raw.get('siblings')
    files = _model_files(siblings, gguf_only=False)
    if not files:
        return None, '—', None, ''
    has_gguf = any(str(row.get('filename') or '').lower().endswith('.gguf') for row in files)
    if has_gguf:
        total_bytes = _preferred_quant_bytes(files)
        source = 'quant'
    else:
        total_bytes = _repo_snapshot_bytes(siblings)
        source = 'files'
    size_gb = bytes_to_size_gb(total_bytes)
    if not size_gb:
        return None, '—', None, ''
    return float(size_gb), f'{float(size_gb):g} GB', int(total_bytes or 0), source


def fetch_used_storage_size(repo_id: str, *, timeout: float = 4.0) -> dict[str, Any] | None:
    """Hub size for catalog list cards — current revision, not repo history."""
    repo = str(repo_id or '').strip().strip('/')
    if not repo or '/' not in repo:
        return None
    encoded = urllib.parse.quote(repo, safe='/')
    url = f'{HF_API}/models/{encoded}?blobs=true'
    try:
        raw = _request_json(url, timeout=timeout)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    size_gb, size_label, size_bytes, source = _download_size_from_repo_info(raw)
    if not size_gb:
        stored_gb, stored_label = _size_from_hub_storage(raw)
        if stored_gb and stored_gb > 0:
            size_gb = stored_gb
            size_label = stored_label
            used = raw.get('usedStorage')
            if not isinstance(used, (int, float)):
                used = raw.get('used_storage')
            size_bytes = int(used) if isinstance(used, (int, float)) and used > 0 else None
            source = 'hub_storage'
    if not size_gb:
        summary = _summary_from_model(raw)
        size_gb = summary.get('size_gb')
        size_label = str(summary.get('size_label') or '').strip()
        source = str(summary.get('size_source') or '').strip() or 'estimate'
    if not isinstance(size_gb, (int, float)) or float(size_gb) <= 0:
        return None
    if not size_label or size_label in ('—', '0 GB', '0.0 GB'):
        size_label = f'{float(size_gb):g} GB'
    if not size_bytes or int(size_bytes) <= 0:
        size_bytes = int(float(size_gb) * (1024 ** 3))
    return {
        'id': repo,
        'size_gb': float(size_gb),
        'size_label': size_label,
        'size_bytes': int(size_bytes),
        'size_source': source or 'estimate',
    }


def _entry_name(entry: dict[str, Any] | None) -> str:
    if not isinstance(entry, dict):
        return ''
    return str(entry.get('rfilename') or entry.get('path') or entry.get('filename') or '').strip()


def _entry_size_bytes(entry: dict[str, Any] | None) -> int | None:
    """Best available file size. Prefer LFS blob size over a tiny pointer."""
    if not isinstance(entry, dict):
        return None
    candidates: list[int] = []
    for key in ('size_bytes', 'size'):
        value = entry.get(key)
        if isinstance(value, int) and value > 0:
            candidates.append(value)
    lfs = entry.get('lfs')
    if isinstance(lfs, dict):
        value = lfs.get('size')
        if isinstance(value, int) and value > 0:
            candidates.append(value)
    if not candidates:
        return None
    return max(candidates)


def _model_files(siblings: list[Any] | None, *, gguf_only: bool = True) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    allowed = ('.gguf',) if gguf_only else _DOWNLOAD_EXTENSIONS
    for entry in siblings or []:
        if not isinstance(entry, dict):
            continue
        name = _entry_name(entry)
        lower = name.lower()
        if not name or not any(lower.endswith(ext) for ext in allowed):
            continue
        size = _entry_size_bytes(entry)
        from core.hf_model_fit import bytes_to_hf_size_label, bytes_to_size_gb

        size_gb = bytes_to_size_gb(size)
        files.append({
            'filename': name,
            'size_bytes': size if isinstance(size, int) and size > 0 else None,
            'size_gb': size_gb,
            'size_label': bytes_to_hf_size_label(size) if size else '',
            'label': name.split('/')[-1],
            'format': Path(name).suffix.lower().lstrip('.') or 'file',
        })
    files.sort(key=_catalog_file_sort_key)
    return files


def _gguf_files(siblings: list[Any] | None) -> list[dict[str, Any]]:
    return _model_files(siblings, gguf_only=True)


def _files_as_siblings(files: list[Any] | None) -> list[dict[str, Any]]:
    siblings: list[dict[str, Any]] = []
    for entry in files or []:
        if not isinstance(entry, dict):
            continue
        name = _entry_name(entry)
        if not name:
            continue
        row = {'rfilename': name, 'path': name}
        size = _entry_size_bytes(entry)
        if size:
            row['size'] = size
        siblings.append(row)
    return siblings


def _siblings_have_file_sizes(
    siblings: list[Any] | None,
    *,
    extensions: tuple[str, ...] = _DOWNLOAD_EXTENSIONS,
) -> bool:
    for entry in siblings or []:
        if not isinstance(entry, dict):
            continue
        name = _entry_name(entry).lower()
        if not name or not any(name.endswith(ext) for ext in extensions):
            continue
        size = _entry_size_bytes(entry)
        if isinstance(size, int) and size > 0:
            return True
    return False


def _tree_entry_is_dir(row: dict[str, Any]) -> bool:
    typ = str(row.get('type') or '').lower()
    if typ == 'directory':
        return True
    if typ == 'file':
        return False
    path = str(row.get('path') or '').strip()
    if not path or _entry_size_bytes(row):
        return False
    name = path.split('/')[-1]
    return '.' not in name


def _sibling_parent_dirs(siblings: list[Any] | None) -> list[str]:
    dirs: list[str] = []
    seen: set[str] = set()
    for entry in siblings or []:
        name = _entry_name(entry) if isinstance(entry, dict) else ''
        if '/' not in name:
            continue
        parent = name.rsplit('/', 1)[0].strip('/')
        if parent and parent not in seen:
            seen.add(parent)
            dirs.append(parent)
    return dirs


def _fetch_repo_tree(repo: str, *, recursive: bool = False, path: str = '') -> list[dict[str, Any]]:
    """Return HF tree entries (with sizes). Falls back to empty list on error."""
    encoded = urllib.parse.quote(repo, safe='/')
    rel = str(path or '').strip().strip('/')
    suffix = f'tree/main/{urllib.parse.quote(rel, safe="/")}' if rel else 'tree/main'
    if recursive:
        suffix += '?recursive=1'
    url = f'{HF_API}/models/{encoded}/{suffix}'
    timeout = 22.0 if recursive else 10.0
    try:
        payload = _request_json(url, timeout=timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    return [row for row in payload if isinstance(row, dict)]


def _fetch_repo_siblings_with_blobs(repo: str, *, timeout: float = 15.0) -> list[dict[str, Any]]:
    """Hub model info with blob sizes — fallback when the tree listing is folders-only."""
    encoded = urllib.parse.quote(repo, safe='/')
    try:
        payload = _request_json(
            f'{HF_API}/models/{encoded}?blobs=true',
            timeout=max(0.5, float(timeout)),
        )
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    siblings = payload.get('siblings')
    return [row for row in siblings if isinstance(row, dict)] if isinstance(siblings, list) else []


def repo_file_sizes(repo_id: str, *, timeout: float = 15.0) -> dict[str, int]:
    """File name -> size in bytes for a Hugging Face repository (Hub API).

    Empty when the Hub cannot be reached or lists no files. Files whose size the
    Hub does not report are left out.
    """
    repo = str(repo_id or '').strip().strip('/')
    if not repo or '/' not in repo:
        return {}
    sizes: dict[str, int] = {}
    for row in _fetch_repo_siblings_with_blobs(repo, timeout=timeout):
        name = _entry_name(row)
        size = _entry_size_bytes(row)
        if name and isinstance(size, int) and size > 0:
            sizes[name] = size
    return sizes


def _siblings_from_api_payload(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    siblings = payload.get('siblings')
    if not isinstance(siblings, list):
        return []
    return [row for row in siblings if isinstance(row, dict) and _entry_name(row)]


def _fetch_repo_siblings_http(repo: str, *, timeout: float = 90.0) -> list[dict[str, Any]]:
    """Fast Hub siblings via HTTP — parallel plain JSON and blobs=true."""
    encoded = urllib.parse.quote(repo, safe='/')
    budget = max(5.0, float(timeout))
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    def fetch_json() -> list[dict[str, Any]]:
        payload = _request_json(f'{HF_API}/models/{encoded}', timeout=budget)
        return _siblings_from_api_payload(payload)

    def fetch_blobs() -> list[dict[str, Any]]:
        payload = _request_json(f'{HF_API}/models/{encoded}?blobs=true', timeout=budget)
        return _siblings_from_api_payload(payload)

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        futures = [pool.submit(fetch_json), pool.submit(fetch_blobs)]
        done, _pending = wait(futures, timeout=budget + 1.0, return_when=FIRST_COMPLETED)
        for fut in done:
            try:
                rows = fut.result(timeout=0) or []
                if rows:
                    return rows
            except Exception:
                pass
        wait(futures, timeout=max(1.0, budget))
        for fut in futures:
            try:
                rows = fut.result(timeout=0) or []
                if rows:
                    return rows
            except Exception:
                pass
        return []
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _fetch_repo_siblings_hub_api(repo: str) -> list[dict[str, Any]]:
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    token_value = str(token).strip() if token and str(token).strip() else None
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token_value)
        return _sibling_rows_from_info(api.model_info(repo))
    except Exception:
        return []


def _preferred_size_folders(tree: list[dict[str, Any]], siblings: list[Any] | None) -> list[str]:
    folders = list(_sibling_parent_dirs(siblings))
    seen = set(folders)
    for row in tree:
        if not _tree_entry_is_dir(row):
            continue
        path = str(row.get('path') or '').strip().strip('/')
        if path and path not in seen:
            seen.add(path)
            folders.append(path)
    folders.sort(key=_quant_rank)
    return folders


def _blob_tree_from_siblings(blobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'path': _entry_name(row),
            'rfilename': _entry_name(row),
            'size': _entry_size_bytes(row),
            'lfs': row.get('lfs'),
            'type': 'file',
        }
        for row in blobs
        if _entry_name(row)
    ]


def _resolve_repo_tree(
    repo: str,
    siblings: list[Any] | None,
    *,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Fetch the smallest Hub tree needed to fill missing file sizes."""
    if _siblings_have_file_sizes(siblings):
        return []

    def timed_out() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    # One Hub round-trip with LFS sizes — avoid walking every quant folder first.
    blobs = _fetch_repo_siblings_with_blobs(repo)
    blob_tree = _blob_tree_from_siblings(blobs) if blobs else []
    if blob_tree and _siblings_have_file_sizes(_siblings_with_sizes(siblings, blob_tree)):
        return blob_tree

    if timed_out():
        return blob_tree

    tree = _fetch_repo_tree(repo, recursive=False)
    if _siblings_have_file_sizes(_siblings_with_sizes(siblings, tree)):
        return tree

    extra: list[dict[str, Any]] = []
    for folder in _preferred_size_folders(tree, siblings)[:4]:
        if timed_out():
            break
        extra.extend(_fetch_repo_tree(repo, path=folder, recursive=False))
        combined = tree + extra
        if _siblings_have_file_sizes(_siblings_with_sizes(siblings, combined)):
            return combined
        if timed_out():
            break
        extra.extend(_fetch_repo_tree(repo, path=folder, recursive=True))
        combined = tree + extra
        if _siblings_have_file_sizes(_siblings_with_sizes(siblings, combined)):
            return combined

    if blob_tree and _siblings_have_file_sizes(_siblings_with_sizes(siblings, blob_tree)):
        return tree + extra + blob_tree

    if timed_out():
        return tree + extra + blob_tree

    file_count = sum(1 for row in tree if not _tree_entry_is_dir(row))
    if not extra and (len(tree) <= 64 or file_count == 0):
        recursive = _fetch_repo_tree(repo, recursive=True)
        if recursive:
            return recursive
    return tree + extra


def _siblings_with_sizes(siblings: list[Any] | None, tree: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Merge model siblings with tree sizes when the Hub omits size on siblings."""
    size_by_name: dict[str, int] = {}
    for row in tree or []:
        path = _entry_name(row)
        if not path:
            continue
        size = _entry_size_bytes(row)
        if isinstance(size, int) and size > 0:
            size_by_name[path] = size

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in siblings or []:
        if not isinstance(entry, dict):
            continue
        name = _entry_name(entry)
        if not name:
            continue
        row = dict(entry)
        row['rfilename'] = name
        if name in size_by_name and not _entry_size_bytes(row):
            row['size'] = size_by_name[name]
        merged.append(row)
        seen.add(name)
    for path, size in size_by_name.items():
        if path in seen:
            continue
        merged.append({'rfilename': path, 'path': path, 'size': size})
    return merged


def _siblings_for_download_list(
    repo: str,
    siblings: list[Any] | None,
    *,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Ensure GGUF/download siblings include on-disk sizes for catalog quant labels."""
    rows = [entry for entry in (siblings or []) if isinstance(entry, dict)]
    if not rows:
        return rows
    merged = _siblings_with_sizes(rows, [])
    if _siblings_have_file_sizes(merged):
        return merged
    # Non-GGUF repositories only need one blob listing: it yields the real size
    # of every current-revision file (weights, .pth components, configs) so the
    # catalog card matches the download total.
    if not any(_entry_name(row).lower().endswith('.gguf') for row in rows):
        budget = 6.0
        if deadline is not None:
            budget = max(0.5, min(budget, deadline - time.monotonic()))
        try:
            blobs = _run_with_timeout(
                lambda: _fetch_repo_siblings_with_blobs(repo),
                timeout=budget,
            ) or []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            blobs = []
        if blobs:
            enriched = _siblings_with_sizes(rows, _blob_tree_from_siblings(blobs))
            if _siblings_have_file_sizes(enriched):
                return enriched
        return merged
    tree = _resolve_repo_tree(repo, rows, deadline=deadline)
    enriched = _siblings_with_sizes(rows, tree)
    return enriched if enriched else merged


def _quant_rank(filename: str) -> int:
    """Lower rank = better default download.

    Ilan wants the smallest file that keeps the quality: IQ4_XS and Q4_K_S are
    within about 1% of Q4_K_M and several GB smaller, so they lead.
    """
    lower = str(filename or '').lower()
    if 'imatrix' in lower or lower.endswith('.part'):
        return 10_000
    ranked: list[tuple[str, int]] = [
        ('iq4_xs', 0),
        ('q4_k_s', 1),
        ('q4_k_m', 2),
        ('q4_0', 3),
        ('q5_k_m', 3),
        ('q5_k_s', 4),
        ('q3_k_m', 5),
        ('q3_k_s', 6),
        ('q4_k_l', 7),
        ('q5_0', 8),
        ('q6_k', 9),
        ('q8_0', 10),
        ('q2_k', 20),
        ('q2_k_s', 21),
        ('iq4_nl', 40),
        ('iq3_xxs', 50),
        ('iq3_s', 51),
        ('iq2_xxs', 60),
        ('iq2_xs', 61),
        ('iq2_s', 62),
        ('iq1_s', 70),
        ('q8_0', 80),
        ('f16', 900),
        ('bf16', 901),
        ('f32', 902),
    ]
    best = 500
    for token, rank in ranked:
        if token in lower:
            best = min(best, rank)
    return best


def _catalog_file_sort_key(row: dict[str, Any]) -> tuple[int, int, int, int]:
    filename = str(row.get('filename') or '')
    return (
        0 if str(row.get('format')) == 'gguf' else 1,
        1 if 'imatrix' in filename.lower() else 0,
        _quant_rank(filename),
        int(row.get('size_bytes') or 0),
    )


def _preferred_gguf_file(files: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not files:
        return None
    from core.hf_local_match import is_auxiliary_gguf_filename

    pool = [
        row for row in files
        if (
            str(row.get('format') or '').lower() == 'gguf'
            or str(row.get('filename') or '').lower().endswith('.gguf')
        )
        and not is_auxiliary_gguf_filename(str(row.get('filename') or ''))
    ]
    if not pool:
        return None
    return min(pool, key=_catalog_file_sort_key)


def _size_from_preferred_file(preferred: dict[str, Any] | None) -> tuple[float | None, str]:
    if not preferred:
        return None, '—'
    size_gb = preferred.get('size_gb')
    if not isinstance(size_gb, (int, float)) or float(size_gb) <= 0:
        return None, '—'
    return float(size_gb), f'{float(size_gb):g} GB'


def _preferred_quant_bytes(files: list[dict[str, Any]] | None) -> int | None:
    """Total bytes of the preferred GGUF quant, summing its shards."""
    preferred = _preferred_gguf_file(files or [])
    if not preferred:
        return None
    from core.hf_model_fit import _shard_group_key

    key = _shard_group_key(str(preferred.get('filename') or ''))
    total = 0
    for row in files or []:
        if _shard_group_key(str(row.get('filename') or '')) != key:
            continue
        try:
            total += int(row.get('size_bytes') or 0)
        except (TypeError, ValueError):
            continue
    return total or None


def _size_from_preferred_quant(files: list[dict[str, Any]]) -> tuple[float | None, str]:
    """Card disk size for the preferred quant, summing GGUF shards."""
    from core.hf_model_fit import bytes_to_size_gb

    preferred = _preferred_gguf_file(files)
    if not preferred:
        return None, '—'
    size_gb = bytes_to_size_gb(_preferred_quant_bytes(files))
    if size_gb:
        return float(size_gb), f'{float(size_gb):g} GB'
    return _size_from_preferred_file(preferred)


def _catalog_file_size_bytes(row: dict[str, Any]) -> int:
    try:
        size_bytes = int(row.get('size_bytes') or 0)
    except (TypeError, ValueError):
        size_bytes = 0
    if size_bytes > 0:
        return size_bytes
    size_gb = row.get('size_gb')
    if isinstance(size_gb, (int, float)) and float(size_gb) > 0:
        return int(float(size_gb) * (1024 ** 3))
    return 0


def build_download_options(files: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Collapse shard groups into download rows with summed on-disk totals."""
    from collections import defaultdict

    from core.hf_model_fit import _SHARD_RE, _shard_group_key, bytes_to_hf_size_label, bytes_to_size_gb

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    singles: list[dict[str, Any]] = []
    for row in files or []:
        if not isinstance(row, dict):
            continue
        filename = str(row.get('filename') or '').strip()
        if not filename:
            continue
        base = filename.replace('\\', '/').split('/')[-1]
        if _SHARD_RE.match(base):
            groups[_shard_group_key(filename)].append(row)
        else:
            singles.append(row)

    options: list[dict[str, Any]] = []

    def _sharded_label(filename: str, expected: int) -> str:
        parts = filename.replace('\\', '/').split('/')
        component = parts[-2].strip().lower() if len(parts) > 1 else ''
        names = {
            'text_encoder': 'Text encoder',
            'text-encoder': 'Text encoder',
            'transformer': 'Transformer weights',
            'transformers': 'Transformer weights',
            'vae': 'VAE',
            'unet': 'UNet weights',
            'tokenizer': 'Tokenizer',
        }
        title = names.get(component)
        return f'{title} ({expected} files)' if title else f'Full model ({expected} files)'

    def _append_option(
        *,
        filename: str,
        files_in_group: list[str],
        label: str,
        kind: str,
        shard_count: int,
        file_count: int,
        total_bytes: int,
        fmt: str,
        incomplete: bool,
    ) -> None:
        options.append({
            'filename': filename,
            'files': files_in_group,
            'label': label,
            'kind': kind,
            'shard_count': shard_count,
            'file_count': file_count,
            'size_bytes': total_bytes if total_bytes > 0 else None,
            'size_gb': bytes_to_size_gb(total_bytes) if total_bytes > 0 else None,
            'size_label': bytes_to_hf_size_label(total_bytes) if total_bytes > 0 else '',
            'format': fmt,
            'incomplete': incomplete,
        })

    for rows in groups.values():
        rows = sorted(rows, key=lambda row: str(row.get('filename') or ''))
        first = rows[0]
        filename = str(first.get('filename') or '')
        base = filename.replace('\\', '/').split('/')[-1]
        match = _SHARD_RE.match(base)
        if not match:
            singles.extend(rows)
            continue
        expected = int(match.group('total'))
        listed = len(rows)
        total_bytes = sum(_catalog_file_size_bytes(row) for row in rows)
        prefix = str(match.group('prefix') or '').replace('\\', '/').split('/')[-1]
        ext = str(match.group('suffix') or '').lstrip('.').lower()
        is_gguf = ext == 'gguf'
        if expected > 1:
            if is_gguf:
                label = prefix or base
                title = f'{label} ({expected} files)'
                kind = 'quant'
            else:
                title = _sharded_label(filename, expected)
                kind = 'sharded'
        else:
            title = prefix or base
            kind = 'quant' if is_gguf else 'file'
        _append_option(
            filename=filename,
            files_in_group=[str(row.get('filename') or '') for row in rows],
            label=title,
            kind=kind,
            shard_count=expected,
            file_count=listed,
            total_bytes=total_bytes,
            fmt=ext or 'file',
            incomplete=listed < expected,
        )

    for row in singles:
        filename = str(row.get('filename') or '')
        total_bytes = _catalog_file_size_bytes(row)
        ext = Path(filename).suffix.lower().lstrip('.') or 'file'
        _append_option(
            filename=filename,
            files_in_group=[filename],
            label=filename.replace('\\', '/').split('/')[-1],
            kind='quant' if ext == 'gguf' else 'file',
            shard_count=1,
            file_count=1,
            total_bytes=total_bytes,
            fmt=ext,
            incomplete=False,
        )

    from core.hf_local_match import is_auxiliary_gguf_filename

    # Model weights first (smallest to largest), then sidecars such as
    # mmproj / MTP heads, so the first option is never a helper file.
    options.sort(key=lambda row: (
        0 if row.get('kind') == 'quant' else 1,
        1 if is_auxiliary_gguf_filename(str(row.get('filename') or '')) else 0,
        int(row.get('size_bytes') or 0),
        str(row.get('label') or '').lower(),
        str(row.get('filename') or '').lower(),
    ))
    return options


def default_download_option(
    options: list[dict[str, Any]] | None,
    preferred_filename: str = '',
) -> dict[str, Any] | None:
    """The download option holding the preferred quant (any of its shards)."""
    from core.hf_local_match import is_auxiliary_gguf_filename

    rows = [row for row in options or [] if isinstance(row, dict)]
    wanted = str(preferred_filename or '').strip()
    if wanted:
        for row in rows:
            if wanted == row.get('filename') or wanted in (row.get('files') or []):
                return row
    return next(
        (row for row in rows if not is_auxiliary_gguf_filename(str(row.get('filename') or ''))),
        rows[0] if rows else None,
    )


def _preferred_gguf_size(siblings: list[Any] | None) -> tuple[float | None, str]:
    return _size_from_preferred_quant(_gguf_files(siblings))


def _repo_snapshot_bytes(siblings: list[Any] | None) -> int | None:
    """Total bytes of the current revision — what a repo download actually fetches.

    Hub ``usedStorage`` counts every stored revision (superseded LFS blobs
    included), so it overstates a fresh download.  ``None`` means the sibling
    list lacks sizes and the caller must fall back.
    """
    total = 0
    files = 0
    for entry in siblings or []:
        if not isinstance(entry, dict):
            continue
        name = _entry_name(entry)
        if not name:
            continue
        raw_size = entry.get('size')
        if isinstance(raw_size, int) and raw_size <= 0:
            continue
        size = _entry_size_bytes(entry)
        if not isinstance(size, int) or size <= 0:
            return None
        total += size
        files += 1
    return total if files else None


def _preferred_download_size(siblings: list[Any] | None) -> tuple[float | None, str]:
    files = _model_files(siblings, gguf_only=False)
    if not files:
        return None, '—'
    has_gguf = any(str(row.get('filename') or '').lower().endswith('.gguf') for row in files)
    if has_gguf:
        return _size_from_preferred_quant(files)
    from core.hf_model_fit import bytes_to_size_gb

    # Diffusers / multi-component repos download the whole snapshot (weights +
    # text encoder + VAE + configs), not just the first shard group.
    snapshot_bytes = _repo_snapshot_bytes(siblings)
    if snapshot_bytes:
        size_gb = bytes_to_size_gb(snapshot_bytes)
        if size_gb:
            return float(size_gb), f'{float(size_gb):g} GB'
    options = build_download_options(files)
    if options:
        size_gb = options[0].get('size_gb')
        if isinstance(size_gb, (int, float)) and float(size_gb) > 0:
            return float(size_gb), f'{float(size_gb):g} GB'
    from core.hf_model_fit import repo_disk_size_gb

    disk_gb = repo_disk_size_gb(files, has_gguf=False)
    if disk_gb and disk_gb > 0:
        return float(disk_gb), f'{float(disk_gb):g} GB'
    return None, '—'


_ACCELERATOR_MAX_SIZE_GB = 8.0


def _is_accelerator_only_repo(
    siblings: list[Any] | None,
    *,
    repo_id: str = '',
    size_gb: float | None = None,
) -> bool:
    """True when the repo ships DFlash draft weights only, not a full target model."""
    largest_gb, _ = _largest_gguf_size(siblings)
    effective_gb = largest_gb
    if size_gb is not None:
        effective_gb = max(float(size_gb), float(largest_gb or 0))
    if effective_gb is not None and effective_gb > _ACCELERATOR_MAX_SIZE_GB:
        return False

    files = _gguf_files(siblings)
    if files:
        names = [str(row.get('filename') or '').lower() for row in files]
        if names and all('dflash' in name or 'dspark' in name for name in names):
            return True
        return False
    repo_lower = str(repo_id or '').lower()
    if 'dflash' not in repo_lower and 'dspark' not in repo_lower:
        return False
    if re.search(r'-dflash(?:[-_.]|/|$)|dflash-gguf', repo_lower):
        param = re.search(r'\b(\d+(?:\.\d+)?)\s*b\b', repo_lower)
        if param and float(param.group(1)) >= 30 and effective_gb is None:
            return False
        return True
    param = re.search(r'\b(\d+(?:\.\d+)?)\s*b\b', repo_lower)
    if param and size_gb is not None and float(size_gb) < 6 and float(param.group(1)) >= 7:
        return True
    return False


def _largest_gguf_size(siblings: list[Any] | None) -> tuple[float | None, str]:
    from core.hf_local_match import is_auxiliary_gguf_filename

    gguf_files = [
        row for row in _gguf_files(siblings)
        if not is_auxiliary_gguf_filename(str(row.get('filename') or ''))
    ]
    sized = [row for row in gguf_files if isinstance(row.get('size_gb'), (int, float))]
    if not sized:
        return None, '—'
    largest = max(sized, key=lambda row: int(row.get('size_bytes') or 0))
    size_gb = float(largest['size_gb'])
    label = f'{size_gb:g} GB'
    return size_gb, label


def _author_avatar_url(author: str) -> str:
    author = str(author or '').strip()
    if not author:
        return ''
    return f'{HF_BASE}/{urllib.parse.quote(author, safe="")}/avatar'


_LAB_PATTERNS: list[tuple[str, str]] = [
    ('Google', r'gemma|google/|google-|\bgoogle\b'),
    ('Qwen', r'qwen'),
    ('Meta', r'meta-llama|\bllama[-\d]|\bllama\b|facebook'),
    ('Mistral AI', r'\bmistral\b'),
    ('Microsoft', r'\bphi[-\d]|\bphi\b|microsoft'),
    ('DeepSeek', r'deepseek'),
    ('Apple', r'openelm|\bapple\b'),
    ('IBM', r'\bgranite\b|\bibm\b'),
    ('NVIDIA', r'nemotron|nvidia'),
    ('BAAI', r'\bbge[-_]|baai'),
    ('z-lab', r'z-lab|zlabs'),
    ('LM Studio', r'lmstudio|lm-studio|lm studio'),
    ('Cohere', r'command-r|cohere'),
    ('Anthropic', r'\bclaude\b|anthropic'),
    ('OpenAI', r'\bgpt-oss\b|openai'),
    ('Alibaba', r'\btongyi\b|alibaba'),
]

_AUTHOR_LAB_ALIASES = {
    'google': 'Google',
    'meta-llama': 'Meta',
    'mistralai': 'Mistral AI',
    'microsoft': 'Microsoft',
    'deepseek-ai': 'DeepSeek',
    'qwen': 'Qwen',
    'z-lab': 'z-lab',
    'lmstudio': 'LM Studio',
    'lmstudio-community': 'LM Studio',
    'nvidia': 'NVIDIA',
    'ibm-granite': 'IBM',
    'cohere': 'Cohere',
    'anthropics': 'Anthropic',
    'openai': 'OpenAI',
}


def _lab_from_patterns(text: str) -> str:
    haystack = str(text or '').lower().replace('llama.cpp', ' ')
    if not haystack.strip():
        return ''
    for label, pattern in _LAB_PATTERNS:
        if re.search(pattern, haystack, flags=re.I):
            return label
    return ''


def _author_lab_alias(author: str) -> str:
    key = str(author or '').strip().lower()
    if not key:
        return ''
    if key in _AUTHOR_LAB_ALIASES:
        return _AUTHOR_LAB_ALIASES[key]
    if key.endswith('-ai') and key[:-3] in _AUTHOR_LAB_ALIASES:
        return _AUTHOR_LAB_ALIASES[key[:-3]]
    return ''


def _base_model_hint(readme: str) -> str:
    text = str(readme or '').strip()
    if not text.startswith('---'):
        return ''
    parts = text.split('---', 2)
    if len(parts) < 3:
        return ''
    block = parts[1]
    values: list[str] = []
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if stripped.startswith('base_model'):
            _, _, rhs = stripped.partition(':')
            rhs = rhs.strip().strip('"').strip("'")
            if rhs:
                values.append(rhs)
            continue
        if values and stripped.startswith('- '):
            values.append(stripped[2:].strip().strip('"').strip("'"))
    return ' '.join(values)


def infer_model_lab(
    *,
    repo_id: str = '',
    author: str = '',
    tags: list[str] | None = None,
    title: str = '',
    base_model: str = '',
) -> str:
    # The publisher (author) is the "lab" the UI groups and filters by —
    # prefer its alias over base-model/tag patterns so e.g.
    # microsoft/VibeVoice-Realtime-0.5B (built on Qwen) is labeled Microsoft,
    # not Qwen.
    alias = _author_lab_alias(author)
    if alias:
        return alias
    if base_model:
        matched = _lab_from_patterns(base_model)
        if matched:
            return matched
    haystack = ' '.join([
        repo_id,
        author,
        title,
        base_model,
        ' '.join(tags or []),
    ])
    matched = _lab_from_patterns(haystack)
    if matched:
        return matched
    clean_author = str(author or '').strip()
    if clean_author:
        return clean_author.replace('-', ' ').title()
    return 'Unknown'


def _readme_body(readme: str) -> str:
    text = str(readme or '').strip()
    if text.startswith('---'):
        parts = text.split('---', 2)
        if len(parts) >= 3:
            return parts[2].strip()
    return text


def _truncate_text(text: str, limit: int = 160) -> str:
    value = ' '.join(str(text or '').split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)].rstrip() + '…'


def _title_from_readme(readme: str, fallback: str = '') -> str:
    for line in _readme_body(readme).splitlines():
        stripped = line.strip()
        if stripped.startswith('# '):
            return stripped[2:].strip()
    return str(fallback or '').strip()


def _description_from_readme(readme: str, *, limit: int = 160) -> str:
    lines = _readme_body(readme).splitlines()
    start = 0
    if lines and lines[0].strip().startswith('#'):
        start = 1
    paragraph: list[str] = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            if paragraph:
                break
            continue
        if stripped.startswith('#'):
            if paragraph:
                break
            continue
        paragraph.append(stripped)
    return _truncate_text(' '.join(paragraph), limit)


def _card_description(card: dict[str, Any] | None) -> str:
    data = card if isinstance(card, dict) else {}
    return str(data.get('short_description') or data.get('description') or '').strip()


def _cached_readme(repo: str) -> str:
    with _readme_memory_lock:
        return str(_readme_memory.get(repo) or '')


def _store_readme(repo: str, text: str) -> str:
    value = str(text or '')
    if value.strip():
        with _readme_memory_lock:
            _readme_memory[repo] = value
    return value


def _readme_from_hub(repo: str, *, network: bool = True) -> str:
    from huggingface_hub import hf_hub_download

    with _readme_memory_lock:
        lock = _readme_fetch_locks.setdefault(repo, threading.Lock())
    with lock:
        cached = _cached_readme(repo)
        if cached.strip():
            return cached
        token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
        kwargs: dict[str, Any] = {'repo_id': repo, 'filename': 'README.md'}
        if token and str(token).strip():
            kwargs['token'] = str(token).strip()
        try:
            path = hf_hub_download(**kwargs, local_files_only=True)
        except Exception:
            if not network:
                raise
            path = hf_hub_download(**kwargs)
        return Path(path).read_text(encoding='utf-8', errors='replace')


def _readme_urls(repo: str) -> tuple[str, ...]:
    quoted = urllib.parse.quote(repo, safe='/')
    return (
        f'{HF_BASE}/{quoted}/resolve/main/README.md',
        f'{HF_BASE}/{quoted}/raw/main/README.md',
        f'{HF_BASE}/{quoted}/resolve/main/readme.md',
        f'{HF_BASE}/{quoted}/resolve/master/README.md',
    )


def _fetch_readme_head(repo_id: str, *, max_chars: int = 8000, timeout: float = 1.0) -> str:
    repo = str(repo_id or '').strip().strip('/')
    if not repo:
        return ''
    cached = _cached_readme(repo)
    if cached.strip():
        return cached[:max_chars]
    budget = max(0.2, float(timeout))
    deadline = time.monotonic() + budget
    timed_out = False
    for candidate in _readme_urls(repo):
        remaining = deadline - time.monotonic()
        if remaining < 0.15:
            timed_out = True
            break
        try:
            text = _request_text(candidate, timeout=remaining)
            if text.strip():
                return _store_readme(repo, text)[:max_chars]
        except urllib.error.HTTPError:
            continue
        except (urllib.error.URLError, TimeoutError, OSError):
            timed_out = True
            break
    try:
        hub_text = _readme_from_hub(repo, network=budget >= 8.0 and not timed_out)
        if hub_text.strip():
            return _store_readme(repo, hub_text)[:max_chars]
    except Exception:
        pass
    if timed_out:
        raise TimeoutError(f'readme fetch timed out after {budget}s')
    return ''


def _enrich_model_card(model: dict[str, Any]) -> dict[str, Any]:
    row = dict(model)
    fallback_title = str(row.get('label') or row.get('id') or '').strip()
    card_desc = str(row.get('description') or '').strip()
    current_title = str(row.get('title') or fallback_title).strip()
    needs_title = not current_title or current_title == fallback_title
    needs_desc = not card_desc
    if not needs_title and not needs_desc:
        row['title'] = current_title
        return row
    try:
        readme = _fetch_readme_head(str(row.get('id') or ''))
    except TimeoutError:
        readme = ''
    if readme:
        if needs_title:
            row['title'] = _title_from_readme(readme, fallback_title) or fallback_title
        if needs_desc:
            row['description'] = _description_from_readme(readme) or card_desc
        base_model = _base_model_hint(readme)
        row['lab'] = infer_model_lab(
            repo_id=str(row.get('id') or ''),
            author=str(row.get('author') or ''),
            tags=list(row.get('tags') or []),
            title=str(row.get('title') or fallback_title),
            base_model=base_model,
        )
    row.setdefault('title', fallback_title)
    row.setdefault(
        'lab',
        infer_model_lab(
            repo_id=str(row.get('id') or ''),
            author=str(row.get('author') or ''),
            tags=list(row.get('tags') or []),
            title=str(row.get('title') or fallback_title),
        ),
    )
    return row


def _enrich_models_from_readme(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not models:
        return models
    from concurrent.futures import ThreadPoolExecutor, as_completed

    enriched: list[dict[str, Any] | None] = [None] * len(models)
    with ThreadPoolExecutor(max_workers=min(8, len(models))) as pool:
        futures = {
            pool.submit(_enrich_model_card, row): idx
            for idx, row in enumerate(models)
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                enriched[idx] = future.result()
            except Exception:
                enriched[idx] = models[idx]
    return [row if row is not None else models[idx] for idx, row in enumerate(enriched)]


def _transformers_runtime_available() -> bool:
    try:
        from core.runtimes.transformers_hf import TransformersRuntimeAdapter
        return TransformersRuntimeAdapter.is_installed()
    except Exception:
        return False


def _vllm_runtime_available() -> bool:
    try:
        from core.runtimes.vllm import VllmRuntimeAdapter
        return VllmRuntimeAdapter.is_installed()
    except Exception:
        return False


def _hf_modality_fields(
    *,
    pipeline_tag: str,
    has_gguf: bool,
    tags: list[str],
    label: str,
    downloadable: bool,
) -> dict[str, Any]:
    """Phase 0: derive modality/runtime/kind metadata for a catalog row."""
    tag = str(pipeline_tag or '').lower()
    hay = ' '.join([str(label or ''), ' '.join(str(t) for t in tags or [])]).lower()
    if tag == 'automatic-speech-recognition' or 'whisper' in hay or 'faster-whisper' in hay:
        modality, runtime_id, kind = 'speech-to-text', 'stt', 'repo'
    elif tag == 'text-to-speech' or 'piper' in hay or 'tts' in hay or 'kokoro' in hay:
        if 'vibevoice' in hay or 'vibevoice' in str(label or '').lower():
            modality, runtime_id, kind = 'text-to-speech', 'vibevoice', 'repo'
        else:
            modality, runtime_id, kind = 'text-to-speech', 'piper', 'repo'
    elif tag == 'feature-extraction':
        modality = 'embedding'
        runtime_id = 'llama-server' if has_gguf else ''
        kind = 'file' if has_gguf else 'repo'
    elif tag in ('image-to-text', 'image-text-to-text') or 'vision' in hay or 'mmproj' in hay:
        modality = 'vision'
        runtime_id = 'llama-server' if has_gguf else ''
        kind = 'file' if has_gguf else 'repo'
    elif has_gguf:
        modality, runtime_id, kind = 'llm', 'llama-server', 'file'
    elif tag == 'text2text-generation' or 't5' in hay or 'seq2seq' in hay:
        modality, runtime_id, kind = 'translation', 'transformers', 'repo'
    elif tag in ('text-generation', 'conversational', 'question-answering') or not has_gguf:
        modality, runtime_id, kind = 'llm', 'transformers', 'repo'
    else:
        modality, runtime_id, kind = 'llm', '', 'repo'
    task = {
        'speech-to-text': 'transcribe',
        'text-to-speech': 'speech',
        'embedding': 'embed',
        'vision': 'vision',
        'translation': 'translate',
        'llm': 'chat',
    }.get(modality, 'chat')
    from core.hf_engines import HF_LLM_ENGINES, preferred_hf_runtime

    transformers_ready = runtime_id == 'transformers' and _transformers_runtime_available()
    vllm_ready = runtime_id == 'transformers' and _vllm_runtime_available()
    engines: list[str] = []
    if runtime_id == 'transformers':
        runtime_id = preferred_hf_runtime()
        engines = list(HF_LLM_ENGINES)
    return {
        'modality': modality,
        'runtime_id': runtime_id,
        'engines': engines,
        'kind': kind,
        'catalog_visible': True,
        'downloadable': bool(downloadable) or has_gguf or kind == 'repo',
        'runnable': (runtime_id == 'llama-server' and has_gguf) or transformers_ready or vllm_ready,
        'family': '',
        'task': task,
    }


def _summary_from_model(raw: dict[str, Any]) -> dict[str, Any]:
    repo_id = str(raw.get('id') or raw.get('modelId') or '')
    author = str(raw.get('author') or (repo_id.split('/')[0] if '/' in repo_id else ''))
    card = raw.get('cardData') if isinstance(raw.get('cardData'), dict) else {}
    description = _truncate_text(_card_description(card))
    tags = [str(t) for t in (raw.get('tags') or []) if t]
    siblings = raw.get('siblings')
    downloadable = _model_files(siblings, gguf_only=False)
    last_modified = str(raw.get('lastModified') or raw.get('createdAt') or '')
    size_gb, size_label = _preferred_gguf_size(siblings)
    size_source = 'quant' if size_gb else ''
    if size_gb is None:
        size_gb, size_label = _preferred_download_size(siblings)
        size_source = 'files' if size_gb else ''
    updated_days = _days_since(last_modified)
    repo_label = repo_id.split('/')[-1] if '/' in repo_id else repo_id
    lab = infer_model_lab(repo_id=repo_id, author=author, tags=tags, title=repo_label)
    has_gguf = any(name.endswith('.gguf') for name in tags) or bool(_gguf_files(siblings))
    gguf_files = _gguf_files(siblings)
    download_options = build_download_options(downloadable)
    if not size_gb or float(size_gb) <= 0:
        from core.hf_model_fit import repo_disk_size_gb

        files_for_size = gguf_files if has_gguf else downloadable
        disk_gb = repo_disk_size_gb(files_for_size, has_gguf=has_gguf)
        if disk_gb and disk_gb > 0:
            size_gb = disk_gb
            size_label = f'{disk_gb:g} GB'
            size_source = 'files'
    if not size_gb or float(size_gb) <= 0:
        # ``usedStorage`` covers every stored revision, so it is only a fallback
        # for repos whose per-file sizes the Hub does not expose.
        stored_gb, stored_label = _size_from_hub_storage(raw)
        if stored_gb and stored_gb > 0:
            size_gb = stored_gb
            size_label = stored_label
            size_source = 'hub_storage'
    if (not size_gb or float(size_gb) <= 0) or str(size_label or '').strip() in ('', '—', '0 GB', '0.0 GB'):
        est_gb, est_label = estimate_disk_size_from_name(repo_id, has_gguf=has_gguf)
        if est_gb:
            size_gb = est_gb
            size_label = est_label
            size_source = 'estimate'
    elif has_gguf and len(gguf_files) > 1:
        # usedStorage is the sum of every quant in the repo — not the file you download.
        stored_gb, _stored_label = _size_from_hub_storage(raw)
        if stored_gb and size_gb and float(stored_gb) == float(size_gb):
            est_gb, est_label = estimate_disk_size_from_name(repo_id, has_gguf=True)
            if est_gb:
                size_gb = est_gb
                size_label = est_label
                size_source = 'estimate'
    if has_gguf and isinstance(size_gb, (int, float)):
        param = _PARAM_B_RE.search(repo_label.replace('_', '-'))
        if param and float(param.group(1)) >= 7 and float(size_gb) < 6:
            est_gb, est_label = estimate_disk_size_from_name(repo_id, has_gguf=True)
            if est_gb:
                size_gb = est_gb
                size_label = est_label
                size_source = 'estimate'
    if isinstance(size_gb, (int, float)) and float(size_gb) <= 0:
        size_gb = None
        size_label = '—'
        size_source = ''
    accelerator_only = _is_accelerator_only_repo(siblings, repo_id=repo_id, size_gb=size_gb)
    accel_gen = repo_dflash_generation(repo_id, repo_label) if accelerator_only else None
    modality_fields = _hf_modality_fields(
        pipeline_tag=str(raw.get('pipeline_tag') or ''),
        has_gguf=has_gguf,
        tags=tags,
        label=repo_label,
        downloadable=bool(downloadable),
    )
    return {
        'id': repo_id,
        'author': author,
        'lab': lab,
        'author_avatar_url': _author_avatar_url(author),
        'label': repo_label,
        'title': repo_label,
        'downloads': int(raw.get('downloads') or 0),
        'downloads_label': _format_downloads(raw.get('downloads')),
        'likes': int(raw.get('likes') or 0),
        'last_modified': last_modified,
        'updated_ago': _time_ago(last_modified),
        'updated_days': updated_days,
        'size_gb': size_gb,
        'size_label': size_label,
        'size_source': size_source,
        'accelerator_only': accelerator_only,
        'dflash_generation': accel_gen,
        'dflash_generation_label': dflash_generation_label(accel_gen) if accel_gen else None,
        'tags': tags,
        'pipeline_tag': str(raw.get('pipeline_tag') or ''),
        'description': description,
        'gguf_count': len(gguf_files),
        'file_count': len(downloadable),
        'has_gguf': has_gguf,
        'has_files': bool(downloadable),
        'gguf_files': gguf_files,
        'download_files': downloadable,
        'download_options': download_options,
        'size_bytes': int(size_gb * (1024 ** 3)) if isinstance(size_gb, (int, float)) and size_gb > 0 else None,
        **modality_fields,
    }


def get_model_revision_metadata(repo_id: str, *, timeout: float = 20.0) -> dict[str, Any]:
    """Return the Hub commit and current file manifest for update checks.

    This intentionally uses the repository commit SHA rather than a local
    directory mtime.  The manifest is kept small enough for the update cache
    and contains every Hub file so a staged repository replacement can verify
    what it downloaded.
    """
    repo = str(repo_id or '').strip().strip('/')
    if not repo or repo.count('/') != 1:
        return {'success': False, 'error': 'a Hugging Face repo id is required'}
    encoded = urllib.parse.quote(repo, safe='/')
    try:
        raw = _request_json(
            f'{HF_API}/models/{encoded}?blobs=true',
            timeout=max(0.5, float(timeout)),
        )
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {'success': False, 'error': str(exc)}
    if not isinstance(raw, dict):
        return {'success': False, 'error': 'Hugging Face returned invalid repository metadata'}
    siblings = raw.get('siblings') if isinstance(raw.get('siblings'), list) else []
    siblings = [row for row in siblings if isinstance(row, dict) and _entry_name(row)]
    if not siblings:
        siblings = _fetch_repo_siblings_with_blobs(repo, timeout=max(0.5, float(timeout) / 2))
    files = []
    for item in siblings:
        name = _entry_name(item)
        if not name:
            continue
        lfs = item.get('lfs') if isinstance(item.get('lfs'), dict) else {}
        files.append({
            'filename': name,
            'size_bytes': int(_entry_size_bytes(item) or 0),
            # Per-file content identity: LFS sha256 for large files, git blob
            # id otherwise.  Update checks compare these, not the repo commit.
            'sha256': str(lfs.get('sha256') or lfs.get('oid') or '').strip().lower(),
            'blob_id': str(item.get('blobId') or item.get('oid') or '').strip().lower(),
        })
    return {
        'success': True,
        'repo_id': repo,
        'revision': str(raw.get('sha') or raw.get('lastCommitId') or '').strip(),
        'last_modified': str(raw.get('lastModified') or raw.get('createdAt') or '').strip(),
        'files': files,
    }


def _row_needs_size_enrich(row: dict[str, Any]) -> bool:
    size_gb = row.get('size_gb')
    has_gguf = bool(row.get('has_gguf') or row.get('accelerator_only'))
    if isinstance(size_gb, (int, float)) and 0 < float(size_gb) < 0.05 and has_gguf:
        return True
    label = str(row.get('size_label') or '').strip()
    if label.startswith('~'):
        # Parameter-name estimates should be replaced by measured Hub sizes
        # when the caller explicitly requested enrichment.
        return True
    if label and label not in ('—', '0 GB', '0.0 GB'):
        return False
    if isinstance(size_gb, (int, float)) and float(size_gb) > 0:
        return False
    return True


_SIZE_MERGE_FIELDS = (
    'size_gb',
    'size_label',
    'size_bytes',
    'gguf_files',
    'download_files',
    'download_options',
    'gguf_count',
    'file_count',
    'has_gguf',
    'has_files',
    'accelerator_only',
)


def _merge_size_fields(row: dict[str, Any], summary: dict[str, Any]) -> None:
    for field in _SIZE_MERGE_FIELDS:
        if field in summary:
            row[field] = summary[field]


def _enrich_summaries_sizes(
    rows: list[dict[str, Any]],
    raw_items: list[dict[str, Any]] | None = None,
    *,
    max_fetches: int | None = None,
) -> list[dict[str, Any]]:
    """Fill missing list-card sizes from the Hub tree (parallel)."""
    if not rows:
        return rows
    fetch_limit = len(rows) if max_fetches is None else max(0, int(max_fetches))
    if fetch_limit <= 0:
        return rows

    from concurrent.futures import ThreadPoolExecutor, as_completed

    raw_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_items or []:
        if not isinstance(item, dict):
            continue
        repo_id = str(item.get('id') or item.get('modelId') or '').strip()
        if repo_id:
            raw_by_id[repo_id] = item

    futures: dict[Any, tuple[int, dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=min(8, fetch_limit)) as pool:
        for index, row in enumerate(rows):
            if not _row_needs_size_enrich(row):
                continue
            repo_id = str(row.get('id') or '').strip()
            if not repo_id:
                continue
            if len(futures) >= fetch_limit:
                break
            raw = raw_by_id.get(repo_id)
            if not raw:
                siblings = _files_as_siblings(row.get('gguf_files') or row.get('download_files') or [])
                raw = {
                    'id': repo_id,
                    'siblings': siblings,
                    'tags': list(row.get('tags') or []),
                    'pipeline_tag': row.get('pipeline_tag') or '',
                    'author': row.get('author') or '',
                    'downloads': row.get('downloads') or 0,
                    'likes': row.get('likes') or 0,
                    'lastModified': row.get('last_modified') or '',
                    'cardData': {'description': row.get('description') or ''},
                }
            futures[pool.submit(_resolve_repo_tree, repo_id, raw.get('siblings'))] = (index, raw)

        for future in as_completed(futures):
            index, raw = futures[future]
            try:
                tree = future.result()
            except Exception:
                continue
            if not tree:
                continue
            enriched = dict(raw)
            enriched['siblings'] = _siblings_with_sizes(raw.get('siblings'), tree)
            _merge_size_fields(rows[index], _summary_from_model(enriched))
    return rows


def _summaries_from_models(
    raw_models: list[dict[str, Any]],
    *,
    enrich_sizes: bool = False,
) -> list[dict[str, Any]]:
    """Build summaries and fill missing GGUF sizes from the Hub tree."""
    raw_items = [item for item in raw_models if isinstance(item, dict)]
    rows = [_summary_from_model(item) for item in raw_items]
    if enrich_sizes and rows:
        return _enrich_summaries_sizes(rows, raw_items)
    return rows


def _normalize_repo_slug(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', str(value or '').strip().lower()).strip('-')


_FILENAME_TAIL_RE = re.compile(
    r'(?:[\s|]+-?\s*|\s+)[^\s/]+\.(?:gguf|safetensors|bin|pt|pth|onnx|ggml)\s*$',
    re.I,
)
_FILE_EXT_RE = re.compile(r'(?i)\.(?:gguf|safetensors|bin|pt|pth|onnx|ggml)\s*$')
# A pasted GGUF filename ends in the quant (Q6_K, IQ4_XS, Q4_0). That token is
# not part of the Hugging Face repo id.
_QUANT_SEGMENT_RE = re.compile(
    r'(?i)(?:^|(?<=[\s/_-]))(?:ud[-_])?(?:iq\d+(?:[_-][a-z0-9]+)*|q\d+(?:[_-][a-z0-9]+)*)(?=$|[\s/_-])',
)
_PRECISION_SEGMENT_RE = re.compile(
    r'(?i)(?:^|(?<=[\s/_-]))(?:bf16|fp16|fp32|f16|f32)(?=$|[\s/_-])',
)
_CLEAN_REPO_RE = re.compile(r'^[\w][\w.-]*/[\w][\w.-]*$')
# Display names people paste in front of a model, mapped to the Hub account.
_CREATOR_PREFIXES = (
    ('lm studio', 'lmstudio-community'),
    ('the bloke', 'TheBloke'),
    ('unsloth', 'unsloth'),
    ('bartowski', 'bartowski'),
    ('lmstudio', 'lmstudio-community'),
    ('thebloke', 'TheBloke'),
    ('mradermacher', 'mradermacher'),
    ('google', 'google'),
)


def _strip_pasted_quant(text: str) -> str:
    cleaned = _QUANT_SEGMENT_RE.sub(' ', text)
    cleaned = _PRECISION_SEGMENT_RE.sub(' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    cleaned = re.sub(r'[-_\s]+$', '', cleaned)
    cleaned = re.sub(r'^[-_\s]+', '', cleaned)
    return cleaned.strip()


def _rewrite_creator_prefix(text: str) -> str:
    lower = text.lower()
    for prefix, org in _CREATOR_PREFIXES:
        if not (lower.startswith(prefix + ' ') or lower.startswith(prefix + '/')):
            continue
        rest = text[len(prefix):].lstrip(' /')
        if not rest:
            return org
        if text[len(prefix):].startswith('/'):
            return f'{org}/{rest}'
        return f'{org} {rest}'
    return text


def normalize_hf_search_query(query: str) -> str:
    """Turn pasted download identifiers into a Hub search string.

    Last-downloads copy often looks like ``org/repo - file.gguf`` or
    ``Unsloth gemma-4-31B-it-Q6_K``. Hugging Face repos do not include the
    quant filename, so that suffix is dropped and a known creator name is
    kept as the account.
    """
    text = str(query or '').replace('\u2013', '-').replace('\u2014', '-').strip()
    text = text.replace('\n', ' ').replace('\t', ' ')
    text = _FILENAME_TAIL_RE.sub('', text).strip(' -|')
    text = _FILE_EXT_RE.sub('', text).strip()
    stripped = _strip_pasted_quant(text)
    if stripped:
        text = stripped
    text = re.sub(r'\s+', ' ', text).strip()
    text = _rewrite_creator_prefix(text)
    first = text.split(' ', 1)[0] if text else ''
    # A pasted sentence often keeps the final period: org/repo.
    first = first.rstrip('.,;:!?)]}\'"')
    if _CLEAN_REPO_RE.match(first):
        return first
    return text


def _is_repo_id_query(query: str) -> bool:
    needle = normalize_hf_search_query(query).strip().strip('/')
    if ' ' in needle or needle.count('/') != 1:
        return False
    return bool(_CLEAN_REPO_RE.match(needle))


def _fetch_repo_summary_light(repo_id: str, *, category: str = 'dflash') -> dict[str, Any] | None:
    """Fast repo-id lookup for catalog search — metadata and files, no README/tree walk."""
    repo = str(repo_id or '').strip().strip('/')
    if not repo or '/' not in repo:
        return None
    url = f'{HF_API}/models/{urllib.parse.quote(repo, safe="/")}'
    try:
        raw = _request_json(url, timeout=25)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None

    siblings = raw.get('siblings')
    if not _siblings_have_file_sizes(siblings):
        blobs = _fetch_repo_siblings_with_blobs(repo)
        if blobs:
            siblings = _siblings_with_sizes(siblings, _blob_tree_from_siblings(blobs))

    enriched = dict(raw)
    enriched['siblings'] = siblings
    summary = _summary_from_model(enriched)
    summary['category'] = str(category or 'dflash')
    return summary


def _cached_model_detail(repo_id: str, *, category: str) -> dict[str, Any]:
    from core.hf_catalog_cache import get_or_fetch_detail

    payload = get_or_fetch_detail(
        repo_id=repo_id,
        category=category,
        fetcher=lambda rid=repo_id, cat=category: get_model_detail(rid, category=cat),
    )
    model = payload.get('model') if isinstance(payload.get('model'), dict) else None
    if model is not None:
        _apply_live_local_state(model, repo_id)
    return payload


def _apply_live_local_state(model: dict[str, Any], repo_id: str) -> None:
    """Refresh download/incomplete flags that the detail cache cannot know."""
    from core.hf_local_match import repo_install_incomplete

    state = _repo_download_state(str(model.get('id') or repo_id))
    if state:
        model['download'] = state
    else:
        model.pop('download', None)
    folder = str(state.get('path') or '').strip()
    if not folder:
        installs = model.get('local_installs') if isinstance(model.get('local_installs'), dict) else {}
        for rows in installs.values():
            if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                folder = str(rows[0].get('path') or '').strip()
                if folder:
                    break
    if not folder:
        folder = _repo_folder_on_disk(str(model.get('id') or repo_id))
    if not folder:
        return
    incomplete = repo_install_incomplete(folder)
    model['local_incomplete'] = incomplete
    if incomplete:
        model['local_ready'] = False
        model['catalog_ready_to_load'] = False


def _repo_folder_on_disk(repo_id: str) -> str:
    """``<model root>/<org>/<name>`` when that folder exists."""
    parts = str(repo_id or '').strip().strip('/').split('/')
    if len(parts) != 2:
        return ''
    try:
        for root in allowed_model_roots(load_config()):
            candidate = Path(root).expanduser() / parts[0] / parts[1]
            if candidate.is_dir():
                return str(candidate)
    except (OSError, TypeError, ValueError):
        return ''
    return ''


def _repo_download_state(repo_id: str) -> dict[str, Any]:
    """Active or resumable download for a repo, for catalog badges."""
    repo = str(repo_id or '').strip().lower()
    if not repo:
        return {}
    _ensure_download_history_loaded()
    with _jobs_lock:
        rows = [dict(job) for job in _download_jobs.values()]
    best: dict[str, Any] = {}
    for job in rows:
        if str(job.get('repo_id') or '').strip().lower() != repo:
            continue
        status = str(job.get('status') or '')
        if status not in {'downloading', 'incomplete'}:
            continue
        state = {
            'state': status,
            'job_id': str(job.get('id') or ''),
            'progress': job.get('progress'),
            'bytes_read': job.get('bytes_read'),
            'bytes_total': job.get('bytes_total'),
            'shard_present': job.get('shard_present'),
            'shard_total': job.get('shard_total'),
            'path': str(job.get('path') or ''),
        }
        if status == 'downloading':
            return state
        best = best or state
    return best


def _lookup_hf_repo_models(needle: str, *, category: str = 'all') -> list[dict[str, Any]]:
    """Resolve a full repo id or slug (e.g. deepseek/deepseek-v4-flash) to Hub models."""
    query = str(needle or '').strip().strip('/')
    if not query:
        return []

    cache_key = f'{str(category or "all").strip().lower()}|{query.lower()}'
    with _repo_lookup_lock:
        if cache_key in _repo_lookup_results:
            return [dict(row) for row in _repo_lookup_results[cache_key]]
        inflight = _repo_lookup_inflight.get(cache_key)
        if inflight is None:
            inflight = threading.Event()
            _repo_lookup_inflight[cache_key] = inflight
            owner = True
        else:
            owner = False
    if not owner:
        inflight.wait(timeout=120.0)
        with _repo_lookup_lock:
            cached = _repo_lookup_results.get(cache_key)
        return [dict(row) for row in cached] if cached else []

    models: list[dict[str, Any]] = []
    try:
        models = _lookup_hf_repo_models_uncached(query, category=category)
    finally:
        with _repo_lookup_lock:
            _repo_lookup_results[cache_key] = models
            done = _repo_lookup_inflight.pop(cache_key, None)
        if done:
            done.set()
    return [dict(row) for row in models]


def _lookup_hf_repo_models_uncached(query: str, *, category: str = 'all') -> list[dict[str, Any]]:
    normalized = query.lower()
    slug = _normalize_repo_slug(query.split('/')[-1] if '/' in query else query)
    found: dict[str, dict[str, Any]] = {}

    def add_model(model: dict[str, Any] | None) -> None:
        if not isinstance(model, dict):
            return
        repo_id = str(model.get('id') or '').strip()
        if repo_id and repo_id not in found:
            found[repo_id] = model

    light = _fetch_repo_summary_light(query, category=category)
    if light:
        add_model(light)
        if str(light.get('id') or '').strip().lower() == normalized:
            return list(found.values())
    if '/' in query:
        _org, _name = query.split('/', 1)
        if _name and not _name.lower().endswith('gguf'):
            add_model(_fetch_repo_summary_light(f'{_org}/{_name}-GGUF', category=category))

    search_terms = []
    if '/' in query:
        search_terms.append(query)
    if slug:
        search_terms.append(slug.replace('-', ' '))
        search_terms.append(slug)
    for term in search_terms:
        params = {
            'limit': 12,
            'sort': 'downloads',
            'direction': '-1',
            'full': 'true',
            'search': term,
        }
        try:
            payload = _request_json(f'{HF_API}/models?{urllib.parse.urlencode(params)}', timeout=20)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict):
                continue
            repo_id = str(item.get('id') or item.get('modelId') or '').strip()
            if not repo_id:
                continue
            repo_slug = _normalize_repo_slug(repo_id.split('/')[-1])
            repo_lower = repo_id.lower()
            if repo_lower == normalized or (
                slug and (repo_slug == slug or slug in repo_slug or repo_slug in slug)
            ):
                add_model(_summary_from_model(item))

    models = list(found.values())
    # Enrich only the best match with full detail (README/files) when needed.
    query_author = query.split('/')[0].lower() if '/' in query else ''

    def _lookup_sort_key(row: dict[str, Any]) -> tuple[int, int, int, int, int]:
        repo_id = str(row.get('id') or '').lower()
        repo_author = repo_id.split('/')[0] if '/' in repo_id else ''
        repo_slug = _normalize_repo_slug(repo_id.split('/')[-1] if '/' in repo_id else repo_id)
        close_slug = bool(slug and repo_slug in {slug, f'{slug}-gguf'})
        return (
            0 if repo_id == normalized else 1,
            0 if query_author and repo_author == query_author else 1,
            0 if close_slug else 1,
            0 if slug and repo_slug == slug else 1,
            -int(row.get('downloads') or 0),
        )

    models.sort(key=_lookup_sort_key)
    best_id = str(models[0].get('id') or '').strip() if models else ''
    if best_id and not models[0].get('download_files') and not models[0].get('gguf_files'):
        detail = _cached_model_detail(best_id, category=category)
        if detail.get('success') and isinstance(detail.get('model'), dict):
            found[best_id] = detail['model']
            models = list(found.values())
            models.sort(key=_lookup_sort_key)
    return models


def _supported_sort_key(row: dict[str, Any]) -> tuple[int, int, int]:
    return (
        0 if 'dflash' in str(row.get('id') or '').lower() else 1,
        0 if bool(row.get('has_gguf')) or int(row.get('gguf_count') or 0) > 0 else 1,
        -int(row.get('downloads') or 0),
    )


def _search_supported_repo_query(
    query: str,
    *,
    limit: int,
    sort: str,
) -> dict[str, Any]:
    """Fast path for org/repo searches — one lookup instead of six modality fan-out."""
    needle = str(query or '').strip()
    normalized = needle.strip().strip('/').lower()
    response_limit = max(1, min(int(limit), 50))
    summary = _fetch_repo_summary_light(needle, category='supported')
    if isinstance(summary, dict) and str(summary.get('id') or '').strip().lower() == normalized:
        candidates = [summary]
    else:
        candidates = list(_lookup_hf_repo_models(needle, category='supported'))
    matches = [
        row for row in candidates
        if _is_console_supported_model(row)
    ]
    matches.sort(key=_supported_sort_key)
    models = matches[:response_limit]
    if any(_row_needs_size_enrich(row) for row in models):
        models = _enrich_summaries_sizes(models, max_fetches=1)
    from core.config import load_config
    from core.hf_model_fit import annotate_hf_models_fit

    annotate_hf_models_fit(models, cfg=load_config(), category='supported')
    return {
        'success': True,
        'models': models,
        'query': needle,
        'category': 'supported',
        'sort': sort,
    }


def _finalize_search_models(
    models: list[dict[str, Any]],
    *,
    needle: str,
    cat_key: str,
    response_limit: int,
) -> list[dict[str, Any]]:
    from core.config import load_config
    from core.hf_catalog_cache import get_cached_detail
    from core.hf_local_match import annotate_models_local_installs
    from core.hf_model_fit import annotate_hf_models_fit

    config = load_config()
    for row in models:
        label = str(row.get('size_label') or '').strip()
        if label and label not in ('—', '0 GB', '0.0 GB'):
            continue
        size_gb = row.get('size_gb')
        if isinstance(size_gb, (int, float)) and float(size_gb) > 0:
            continue
        repo_id = str(row.get('id') or '')
        if not repo_id:
            continue
        cached = get_cached_detail(repo_id=repo_id, category=cat_key)
        cached_model = (cached or {}).get('payload', {}).get('model')
        if not isinstance(cached_model, dict):
            continue
        cached_label = str(cached_model.get('size_label') or '').strip()
        if cached_label and cached_label != '—':
            row['size_label'] = cached_label
            if isinstance(cached_model.get('size_gb'), (int, float)):
                row['size_gb'] = float(cached_model['size_gb'])
            if isinstance(cached_model.get('size_bytes'), int):
                row['size_bytes'] = cached_model['size_bytes']
    annotate_models_local_installs(models, cfg=config)
    if cat_key == 'dflash':
        models = [
            row for row in models
            if row.get('accelerator_only')
            and str(row.get('dflash_generation') or repo_dflash_generation(str(row.get('id') or ''))) != 'dflash2'
        ]
    elif cat_key == 'dflash2':
        models = [
            row for row in models
            if row.get('accelerator_only')
            and str(row.get('dflash_generation') or repo_dflash_generation(str(row.get('id') or ''))) == 'dflash2'
        ]
    models = models[:response_limit]
    annotate_hf_models_fit(models, cfg=config, category=cat_key)
    from core.hf_catalog_recommend import apply_catalog_recommendations

    return apply_catalog_recommendations(models, query=needle)


def _search_models_by_repo_id(
    needle: str,
    *,
    limit: int = 25,
    sort: str = 'downloads',
    category: str = 'all',
    enrich_sizes: bool = True,
) -> dict[str, Any]:
    """Resolve org/repo directly on Hugging Face without slow text search."""
    cat_key = str(category or 'all').strip().lower()
    normalized = needle.strip().strip('/').lower()
    response_limit = max(1, min(int(limit), 50))
    summary = _fetch_repo_summary_light(needle, category=cat_key)
    if isinstance(summary, dict) and str(summary.get('id') or '').strip().lower() == normalized:
        models = [summary]
    else:
        models = _lookup_hf_repo_models(needle, category=cat_key)
    if enrich_sizes and any(_row_needs_size_enrich(row) for row in models):
        models = _enrich_summaries_sizes(models, max_fetches=min(2, len(models)))
    models = _finalize_search_models(
        models,
        needle=needle,
        cat_key=cat_key,
        response_limit=response_limit,
    )
    return {
        'success': True,
        'models': models,
        'query': needle,
        'category': cat_key,
        'sort': sort,
        'limit': response_limit,
    }


def _prepend_repo_lookup(
    models: list[dict[str, Any]],
    needle: str,
    *,
    category: str,
    supported_only: bool = False,
) -> list[dict[str, Any]]:
    """When the user types an org/repo id, resolve it even if text search returned other rows."""
    if not needle or '/' not in needle:
        return models
    matches = _lookup_hf_repo_models(needle, category=category)
    if supported_only:
        matches = [row for row in matches if _is_console_supported_model(row)]
    if not matches:
        return models
    merged: dict[str, dict[str, Any]] = {str(row.get('id') or ''): row for row in models if row.get('id')}
    for row in reversed(matches):
        repo_id = str(row.get('id') or '').strip()
        if repo_id:
            merged[repo_id] = row
    return list(merged.values())


def _is_console_supported_model(row: dict[str, Any]) -> bool:
    """True when a catalog row can be downloaded or run in DFlash Console."""
    if bool(row.get('accelerator_only')):
        return True
    if bool(row.get('runnable')):
        return True
    if bool(row.get('has_gguf')) or int(row.get('gguf_count') or 0) > 0:
        return True
    modality = str(row.get('modality') or '').strip().lower()
    if modality in ('llm', 'embedding', 'vision'):
        if modality == 'llm' and str(row.get('runtime_id') or '') in {'transformers', 'vllm'}:
            return bool(
                row.get('downloadable')
                or row.get('has_files')
                or int(row.get('file_count') or 0) > 0
            )
        return False
    if modality not in _SUPPORTED_MODALITIES:
        return False
    return bool(
        row.get('downloadable')
        or row.get('has_files')
        or int(row.get('file_count') or 0) > 0
    )


def _search_supported_models(
    query: str = '',
    *,
    limit: int = 25,
    sort: str = 'downloads',
) -> dict[str, Any]:
    """Merge supported Console modalities (GGUF, STT, TTS, OCR, embeddings)."""
    needle = str(query or '').strip()
    if _is_repo_id_query(needle):
        return _search_supported_repo_query(needle, limit=limit, sort=sort)
    response_limit = max(1, min(int(limit), 50))
    sort_key = sort if sort in ('downloads', 'likes', 'lastModified', 'createdAt') else 'downloads'
    per_source = response_limit if needle else max(
        8,
        (response_limit + len(SUPPORTED_SOURCE_CATEGORIES) - 1) // len(SUPPORTED_SOURCE_CATEGORIES),
    )

    from concurrent.futures import ThreadPoolExecutor, as_completed

    merged: dict[str, dict[str, Any]] = {}

    def fetch_category(category: str) -> list[dict[str, Any]]:
        from core.hf_catalog_cache import search_with_cache

        payload = search_with_cache(
            query=needle,
            sort=sort_key,
            category=category,
            limit=per_source,
            enrich_sizes=False,
            fetcher=lambda cat=category: search_models(
                needle,
                limit=per_source,
                sort=sort_key,
                category=cat,
                enrich_sizes=False,
            ),
        )
        return [row for row in (payload.get('models') or []) if isinstance(row, dict)]

    with ThreadPoolExecutor(max_workers=len(SUPPORTED_SOURCE_CATEGORIES)) as pool:
        futures = {
            pool.submit(fetch_category, category): category
            for category in SUPPORTED_SOURCE_CATEGORIES
        }
        for future in as_completed(futures):
            try:
                rows = future.result()
            except Exception:
                continue
            for row in rows:
                repo_id = str(row.get('id') or '').strip()
                if not repo_id or repo_id in merged:
                    continue
                if _is_console_supported_model(row):
                    merged[repo_id] = row

    models = list(merged.values())
    models = _prepend_repo_lookup(models, needle, category='supported', supported_only=True)
    models.sort(key=_supported_sort_key)
    models = models[:response_limit]
    models = _enrich_summaries_sizes(models)
    from core.config import load_config
    from core.hf_model_fit import annotate_hf_models_fit

    annotate_hf_models_fit(models, cfg=load_config(), category='supported')
    return {'success': True, 'models': models, 'query': needle, 'category': 'supported'}


def search_models(
    query: str = '',
    *,
    limit: int = 25,
    sort: str = 'downloads',
    category: str = 'dflash',
    gguf_only: bool | None = None,
    enrich_sizes: bool = True,
) -> dict[str, Any]:
    needle = normalize_hf_search_query(query)
    cat_key = str(category or 'dflash').strip().lower()
    response_limit = max(1, min(int(limit), 50))
    if cat_key == 'supported':
        return _search_supported_models(query=needle, limit=response_limit, sort=sort)
    if _is_repo_id_query(needle):
        return _search_models_by_repo_id(
            needle,
            limit=response_limit,
            sort=sort,
            category=cat_key,
            enrich_sizes=enrich_sizes,
        )
    cat = HF_CATEGORIES.get(cat_key, HF_CATEGORIES['dflash'])
    use_gguf_only = cat.get('gguf_only', True) if gguf_only is None else gguf_only
    hf_limit = 50 if cat_key == 'dflash' and not needle else response_limit
    params: dict[str, str | int] = {
        'limit': hf_limit,
        'sort': sort if sort in ('downloads', 'likes', 'lastModified', 'createdAt') else 'downloads',
        'direction': '-1',
        'full': 'true',
    }
    if needle:
        if use_gguf_only and 'gguf' not in needle.lower():
            params['search'] = f'{needle} gguf'
            params['filter'] = 'gguf'
        else:
            params['search'] = needle
            if use_gguf_only:
                params['filter'] = 'gguf'
            elif cat.get('filter'):
                params['filter'] = str(cat['filter'])
    else:
        default_search = str(cat.get('search') or '')
        if default_search:
            params['search'] = default_search
        if cat.get('filter'):
            params['filter'] = str(cat['filter'])
    url = f'{HF_API}/models?{urllib.parse.urlencode(params)}'
    hf_timeout = 12.0 if needle else 20.0
    try:
        payload = _request_json(url, timeout=hf_timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        return {
            'success': False,
            'error': 'huggingface_timeout' if isinstance(exc, TimeoutError) else str(exc),
            'models': [],
            'category': cat_key,
            'query': needle,
        }
    if not isinstance(payload, list):
        return {'success': False, 'error': 'unexpected Hugging Face response', 'models': [], 'category': cat_key}
    # Category ``all`` returns mixed Safetensors/GGUF repos. Fully enriching every
    # row walks Hub trees (can hang the catalog UI for 60s+). Cap Hub size fetches.
    if cat_key == 'all' and needle:
        size_fetch_cap = 0
    elif cat_key == 'all':
        size_fetch_cap = 2
    else:
        size_fetch_cap = None
    models = _summaries_from_models(payload, enrich_sizes=False)
    if enrich_sizes:
        models = _enrich_summaries_sizes(
            models,
            payload,
            max_fetches=size_fetch_cap if size_fetch_cap is not None else len(models),
        )
    if use_gguf_only:
        models = [
            row for row in models
            if row.get('has_gguf') or row.get('gguf_count', 0) > 0 or 'gguf' in ' '.join(row.get('tags') or []).lower()
        ]
        if not models:
            models = [_summary_from_model(item) for item in payload if isinstance(item, dict)]
    elif cat_key != 'all-gguf':
        models = [row for row in models if row.get('has_files') or row.get('file_count', 0) > 0]
    if not models and needle:
        fallback_params: dict[str, str | int] = {
            'limit': params['limit'],
            'sort': params['sort'],
            'direction': '-1',
            'full': 'true',
            'search': needle,
        }
        if use_gguf_only:
            fallback_params['filter'] = 'gguf'
        elif cat.get('filter'):
            fallback_params['filter'] = str(cat['filter'])
        try:
            fallback_payload = _request_json(f'{HF_API}/models?{urllib.parse.urlencode(fallback_params)}')
            if isinstance(fallback_payload, list):
                models = _summaries_from_models(fallback_payload, enrich_sizes=False)
                if enrich_sizes:
                    models = _enrich_summaries_sizes(
                        models,
                        fallback_payload,
                        max_fetches=size_fetch_cap if size_fetch_cap is not None else len(models),
                    )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            pass
    # Exact repo-id lookup: when the user types a full "org/repo" id (e.g.
    # deepseek/deepseek-v4-flash) the search may still miss it — resolve directly.
    models = _prepend_repo_lookup(models, needle, category=cat_key, supported_only=False)
    # Hugging Face orders search hits mostly by popularity. Apply the same
    # name-aware ranking as the local index so a versioned model query such as
    # "Qwen Image 2.1" is not led by unrelated, more popular Qwen models.
    if needle:
        from core.hf_catalog_index import _rank_rows

        # Keep the name ranking: re-sorting by downloads put "Qwen3-4B" above
        # "Qwen4-35B" for the query "Qwen 4".
        models = _rank_rows(needle, models)
    else:
        models.sort(
            key=lambda row: (
                0 if 'dflash' in str(row.get('id') or '').lower() else 1,
                0 if str(row.get('pipeline_tag') or '') == 'text-generation' else 1,
                -int(row.get('downloads') or 0),
            ),
        )
    models = _finalize_search_models(
        models,
        needle=needle,
        cat_key=cat_key,
        response_limit=response_limit,
    )
    return {'success': True, 'models': models, 'query': needle, 'category': cat_key}


def _model_detail_from_local(repo: str, *, category: str, readme: str = '') -> dict[str, Any]:
    """Card payload when Hugging Face is slow — list/index metadata, no file tree."""
    from core.hf_catalog_index import get_indexed_model

    row = get_indexed_model(repo) or {}
    text = str(readme or '').strip()
    title = str(row.get('title') or row.get('label') or repo)
    description = str(row.get('description') or '').strip()
    if text:
        title = _title_from_readme(text, title) or title
        if not description:
            description = _description_from_readme(text, limit=320)
    model = {
        **row,
        'id': repo,
        'title': title,
        'description': description,
        'gguf_files': list(row.get('gguf_files') or []),
        'download_files': list(row.get('download_files') or []),
        'download_options': list(row.get('download_options') or []),
        'default_download': '',
        'readme': text,
        'readme_pending': not bool(text),
        'url': f'{HF_BASE}/{repo}',
        'category': str(category or 'dflash'),
        'detail_partial': True,
    }
    return {'success': True, 'partial': True, 'model': model}


def get_model_readme(repo_id: str, *, timeout: float = 90.0) -> dict[str, Any]:
    """Fetch README only — used when the full detail call timed out."""
    repo = str(repo_id or '').strip().strip('/')
    if not repo or '/' not in repo:
        return {'success': False, 'error': 'invalid repo id'}
    budget = max(0.5, float(timeout))
    try:
        text = _run_with_timeout(
            lambda: _fetch_readme_head(repo, max_chars=120_000, timeout=budget),
            timeout=budget + 0.4,
        ) or ''
        return {
            'success': True,
            'repo_id': repo,
            'readme': text,
            'pending': False,
        }
    except TimeoutError:
        return {'success': True, 'repo_id': repo, 'readme': '', 'pending': True}


def _ensure_files_disk() -> None:
    global _files_disk_loaded
    if _files_disk_loaded:
        return
    with _files_memory_lock:
        if _files_disk_loaded:
            return
        _files_disk_loaded = True
        if not _FILES_CACHE_PATH.is_file():
            return
        try:
            payload = json.loads(_FILES_CACHE_PATH.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return
        entries = payload.get('repos') if isinstance(payload, dict) else None
        if not isinstance(entries, dict):
            return
        for repo, siblings in entries.items():
            key = str(repo or '').strip()
            if not key or key in _files_memory or not isinstance(siblings, list):
                continue
            rows = [row for row in siblings if isinstance(row, dict) and _entry_name(row)]
            if rows:
                _files_memory[key] = rows


def _save_files_disk() -> None:
    with _files_memory_lock:
        data = {key: list(val) for key, val in _files_memory.items() if val}
    if len(data) > 400:
        data = dict(list(data.items())[-300:])
    try:
        _FILES_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _FILES_CACHE_PATH.with_suffix('.tmp')
        tmp.write_text(
            json.dumps({'version': 1, 'repos': data}, ensure_ascii=False),
            encoding='utf-8',
        )
        tmp.replace(_FILES_CACHE_PATH)
    except OSError:
        pass


def _cached_siblings(repo: str) -> list[dict[str, Any]]:
    _ensure_files_disk()
    with _files_memory_lock:
        cached = _files_memory.get(repo)
        return list(cached) if cached else []


def _store_siblings(repo: str, siblings: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    rows = [
        row for row in (siblings or [])
        if isinstance(row, dict) and _entry_name(row)
    ]
    if rows:
        with _files_memory_lock:
            _files_memory[repo] = rows
        _save_files_disk()
    return rows


def _sibling_rows_from_info(info: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in getattr(info, 'siblings', None) or []:
        name = str(getattr(item, 'rfilename', '') or '').strip()
        if not name:
            continue
        row: dict[str, Any] = {'rfilename': name}
        size = getattr(item, 'size', None)
        if isinstance(size, int) and size > 0:
            row['size'] = size
        rows.append(row)
    return rows


def _schedule_siblings_background(repo: str) -> None:
    with _files_bg_lock:
        if repo in _files_bg_running or _cached_siblings(repo):
            return
        _files_bg_running.add(repo)

    def _run() -> None:
        try:
            _siblings_from_hub(repo)
        finally:
            with _files_bg_lock:
                _files_bg_running.discard(repo)

    threading.Thread(target=_run, name=f'hf-files-{repo}', daemon=True).start()


def _siblings_from_hub(repo: str) -> list[dict[str, Any]]:
    cached = _cached_siblings(repo)
    if cached:
        return cached
    siblings = _fetch_repo_siblings_http(repo, timeout=90.0)
    if not siblings:
        siblings = _fetch_repo_siblings_hub_api(repo)
    if not siblings:
        siblings = _fetch_repo_siblings_with_blobs(repo, timeout=90.0)
    return _store_siblings(repo, siblings)


def _files_payload(
    repo: str,
    siblings: list[dict[str, Any]] | None,
    *,
    category: str,
    pending: bool = False,
) -> dict[str, Any]:
    use_gguf_only = _use_gguf_only(category)
    gguf_files = _gguf_files(siblings)
    downloadable = _model_files(siblings, gguf_only=use_gguf_only)
    files = gguf_files if use_gguf_only else downloadable
    options = build_download_options(files)
    preferred = str(options[0].get('filename') or '') if options else ''
    return {
        'success': True,
        'pending': pending,
        'repo_id': repo,
        'download_files': files,
        'gguf_files': gguf_files,
        'download_options': options,
        'default_download': preferred,
        'has_files': bool(files),
        'file_count': len(files),
        'has_gguf': bool(gguf_files),
        'gguf_count': len(gguf_files),
    }


def get_model_files(repo_id: str, *, category: str = 'all', timeout: float = 100.0) -> dict[str, Any]:
    """Fetch downloadable files only — used when the full detail call timed out."""
    repo = str(repo_id or '').strip().strip('/')
    if not repo or '/' not in repo:
        return {'success': False, 'error': 'invalid repo id'}
    budget = max(0.5, float(timeout))
    size_deadline = time.monotonic() + min(14.0, budget)

    def _finalize(siblings: list[Any] | None) -> dict[str, Any]:
        rows = list(siblings or [])
        if not rows:
            _schedule_siblings_background(repo)
            return _files_payload(repo, [], category=category, pending=True)
        enriched = _siblings_for_download_list(repo, rows, deadline=size_deadline)
        if enriched:
            _store_siblings(repo, enriched)
        return _files_payload(repo, enriched or rows, category=category, pending=False)

    cached = _cached_siblings(repo)
    if cached:
        return _finalize(cached)
    try:
        siblings = _run_with_timeout(
            lambda: _siblings_from_hub(repo),
            timeout=budget + 0.4,
        ) or []
    except TimeoutError:
        _schedule_siblings_background(repo)
        return _files_payload(repo, [], category=category, pending=True)
    except Exception as exc:
        _schedule_siblings_background(repo)
        payload = _files_payload(repo, [], category=category, pending=True)
        payload['error'] = str(exc)
        return payload
    return _finalize(siblings)


def resolve_local_hf_repo(path: str, *, timeout: float = 12.0) -> dict[str, Any]:
    """Find the HF repo containing a local model file when its path is flat.

    A folder name is not a repository identity.  When a local model was
    copied outside the normal ``org/repo`` layout, search Hugging Face by the
    exact filename and confirm the file exists in the candidate repository
    before returning it.
    """
    normalized_path = str(path or '').strip()
    filename = normalized_path.replace('\\', '/').rsplit('/', 1)[-1].strip()
    if not filename or len(filename) > 240:
        return {'success': False, 'error': 'a model filename is required'}
    cache_key = filename.lower()
    with _local_repo_resolution_lock:
        cached = _local_repo_resolution_cache.get(cache_key)
    if cached:
        return {'success': True, 'repo_id': cached, 'filename': filename, 'match': 'exact_filename'}

    search = search_models(
        filename,
        limit=12,
        category='all-gguf',
        enrich_sizes=False,
    )
    candidates = [
        str(row.get('id') or '').strip()
        for row in (search.get('models') or [])
        if isinstance(row, dict) and '/' in str(row.get('id') or '')
    ]
    for repo_id in candidates:
        files = get_model_files(repo_id, category='all', timeout=timeout)
        entries = files.get('gguf_files') or files.get('download_files') or []
        for entry in entries:
            remote_name = str(
                entry.get('filename')
                or entry.get('path')
                or entry.get('rfilename')
                or '',
            ).replace('\\', '/')
            if remote_name.rsplit('/', 1)[-1].lower() != cache_key:
                continue
            with _local_repo_resolution_lock:
                _local_repo_resolution_cache[cache_key] = repo_id
            return {
                'success': True,
                'repo_id': repo_id,
                'filename': filename,
                'remote_filename': remote_name,
                'match': 'exact_filename',
            }
    return {
        'success': False,
        'filename': filename,
        'error': f'No Hugging Face repository contains {filename}',
    }


def _fetch_detail_sources(repo: str, url: str, hub_timeout: float) -> tuple[Any, Exception | None, str, bool]:
    """Load model JSON and README in parallel so a hung info call cannot skip README."""
    from concurrent.futures import ThreadPoolExecutor, wait

    readme_timeout = max(0.2, min(8.0, float(hub_timeout)))
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        info_fut = pool.submit(lambda: _request_json(url, timeout=hub_timeout))
        readme_fut = pool.submit(
            lambda: _fetch_readme_head(repo, max_chars=120_000, timeout=readme_timeout),
        )
        wait((info_fut, readme_fut), timeout=float(hub_timeout) + 0.8)
        raw = None
        info_err: Exception | None = None
        if info_fut.done():
            try:
                raw = info_fut.result(timeout=0)
            except Exception as exc:
                info_err = exc
        else:
            info_err = TimeoutError(f'timed out after {hub_timeout}s')
        readme = ''
        readme_pending = False
        if readme_fut.done():
            try:
                readme = readme_fut.result(timeout=0) or ''
            except Exception:
                readme_pending = True
        else:
            readme_pending = True
        if readme.strip():
            readme_pending = False
        return raw, info_err, readme, readme_pending
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def get_model_detail(
    repo_id: str,
    *,
    category: str = 'dflash',
    hub_timeout: float = 8.0,
) -> dict[str, Any]:
    repo = normalize_hf_search_query(repo_id).strip().strip('/')
    if not repo or '/' not in repo or ' ' in repo:
        return {'success': False, 'error': 'invalid repo id'}
    use_gguf_only = _use_gguf_only(category)
    url = f'{HF_API}/models/{urllib.parse.quote(repo, safe="/")}'
    hub_timeout = max(0.2, float(hub_timeout))
    raw, info_err, readme, readme_pending = _fetch_detail_sources(repo, url, hub_timeout)
    if isinstance(info_err, urllib.error.HTTPError) and info_err.code == 404:
        return {'success': False, 'error': f'model not found: {repo}'}
    if info_err is not None or not isinstance(raw, dict):
        local = _model_detail_from_local(repo, category=str(category or 'dflash'), readme=readme)
        if info_err is not None:
            local['error'] = str(info_err)
        if readme_pending and not str(local['model'].get('readme') or '').strip():
            local['model']['readme_pending'] = True
        return local

    card = raw.get('cardData') if isinstance(raw.get('cardData'), dict) else {}
    tags = [str(t) for t in (raw.get('tags') or []) if t]
    siblings = raw.get('siblings') if isinstance(raw.get('siblings'), list) else []
    has_downloadable = bool(_model_files(siblings, gguf_only=False) or _gguf_files(siblings))
    if not has_downloadable:
        try:
            blobs = _run_with_timeout(
                lambda: _fetch_repo_siblings_with_blobs(repo),
                timeout=min(4.5, hub_timeout + 0.5),
            ) or []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            blobs = []
        if blobs:
            siblings = _siblings_with_sizes(siblings, _blob_tree_from_siblings(blobs))
    size_deadline = time.monotonic() + min(12.0, float(hub_timeout) + 2.0)
    siblings = _siblings_for_download_list(repo, siblings, deadline=size_deadline)
    if siblings:
        _store_siblings(repo, siblings)
    gguf_files = _gguf_files(siblings)
    downloadable_files = _model_files(siblings, gguf_only=use_gguf_only)
    files = gguf_files if use_gguf_only else downloadable_files
    download_options = build_download_options(files)
    preferred = _preferred_gguf_file(files) if use_gguf_only or gguf_files else None
    if not preferred and download_options:
        preferred = {'filename': download_options[0].get('filename')}
    enriched_raw = dict(raw)
    enriched_raw['siblings'] = siblings
    summary = _summary_from_model(enriched_raw)
    default_option = default_download_option(
        download_options, str(preferred.get('filename') or '') if preferred else '',
    )
    snapshot_gb = None
    if not use_gguf_only and not gguf_files:
        from core.hf_model_fit import bytes_to_size_gb

        snapshot_gb = bytes_to_size_gb(_repo_snapshot_bytes(siblings))
    if snapshot_gb:
        # A diffusers/multi-component repo downloads every file, not one group.
        summary['size_gb'] = float(snapshot_gb)
        summary['size_label'] = f'{float(snapshot_gb):g} GB'
        summary['size_source'] = 'files'
    elif default_option and isinstance(default_option.get('size_gb'), (int, float)) and float(default_option['size_gb']) > 0:
        summary['size_gb'] = float(default_option['size_gb'])
        summary['size_label'] = f"{float(default_option['size_gb']):g} GB"
    elif not use_gguf_only and not gguf_files:
        from core.hf_model_fit import repo_disk_size_gb

        disk_gb = repo_disk_size_gb(files, has_gguf=False)
        if disk_gb and disk_gb > 0:
            summary['size_gb'] = float(disk_gb)
            summary['size_label'] = f'{float(disk_gb):g} GB'
    description = _truncate_text(_card_description(card) or summary.get('description') or '')
    title = str(summary.get('title') or summary.get('label') or repo).strip()
    if readme:
        title = _title_from_readme(readme, title) or title
        if not description:
            description = _description_from_readme(readme, limit=320)

    from core.config import load_config
    from core.hf_local_match import (
        find_repo_local_installs,
        is_catalog_ready_to_load,
        local_installs_for_files,
        repo_install_incomplete,
    )

    config = load_config()
    filenames = [str(item.get('filename') or '') for item in files if item.get('filename')]
    local_installs = local_installs_for_files(repo, filenames, cfg=config)
    all_repo_installs = find_repo_local_installs(repo, cfg=config, weights_only=False)
    weight_repo_installs = find_repo_local_installs(repo, cfg=config, weights_only=True)
    # Missing weight shards mean the download never finished — not "installed".
    complete_installs = [
        row for row in weight_repo_installs
        if not repo_install_incomplete(row.get('path'))
    ]
    local_incomplete = bool(weight_repo_installs) and not complete_installs
    download_state = _repo_download_state(repo)

    from core.hf_model_fit import assess_hf_model_fit

    model_payload = {
        **summary,
        'title': title,
        'description': description,
        'tags': tags,
        'gguf_files': gguf_files,
        'download_files': files,
        'download_options': download_options,
        'default_download': (
            str(default_option.get('filename') or '') if default_option
            else (preferred.get('filename') if preferred else '')
        ),
        'accelerator_only': _is_accelerator_only_repo(
            siblings,
            repo_id=repo,
            size_gb=float(preferred['size_gb']) if preferred and isinstance(preferred.get('size_gb'), (int, float)) else summary.get('size_gb'),
        ),
        'local_installs': local_installs,
        'local_ready': bool(complete_installs),
        'local_incomplete': local_incomplete,
        'download': download_state,
        'local_auxiliary_only': bool(all_repo_installs) and not weight_repo_installs,
        'catalog_ready_to_load': is_catalog_ready_to_load(repo, title=title, tags=tags, cfg=config) and bool(complete_installs),
        'readme': readme,
        'readme_pending': bool(readme_pending) and not bool(str(readme or '').strip()),
        'url': f'{HF_BASE}/{repo}',
        'gated': bool(raw.get('gated')),
        'private': bool(raw.get('private')),
        'category': str(category or 'dflash'),
    }
    model_payload.update(
        assess_hf_model_fit(
            model_payload,
            cfg=config,
            gguf_files=gguf_files,
            download_files=files,
        ),
    )

    return {
        'success': True,
        'model': model_payload,
    }


_TRANSFORMERS_COMPANION_FILES = (
    'config.json',
    'tokenizer.json',
    'tokenizer.model',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'preprocessor_config.json',
    'generation_config.json',
    'vocab.json',
    'vocab.txt',
    'merges.txt',
    'recipe.yaml',
    'model.safetensors.index.json',
    'pytorch_model.bin.index.json',
)

_TRANSFORMERS_QUANT_DIR_RE = re.compile(
    r'^(?:fp\d+|bf16|int\d+|nf\d+|awq|gptq|gguf|onnx|bnb|exl2|hqq|mxfp\d+)$',
    re.IGNORECASE,
)

_TRANSFORMERS_QUANT_DIR_NAMES = (
    'fp8', 'fp16', 'bf16', 'int2', 'int3', 'int4', 'int8', 'nf4', 'awq', 'gptq', 'gguf', 'onnx',
)


def _transformers_remote_prefix(dest_dir: Path, *, filename: str = '') -> str:
    """Remote path prefix for companions of weights living in *dest_dir*.

    Examples: ``fp8/`` when dest is ``.../repo/fp8``; ``''`` for the repo root.
    When the weight was flattened to the repo root but the selected Hub path was
    nested (``fp8/model.safetensors``), fall back to the filename parent.
    """
    try:
        target = Path(dest_dir).expanduser().resolve()
    except OSError:
        target = Path(dest_dir)
    name = str(target.name or '').strip()
    if name and _TRANSFORMERS_QUANT_DIR_RE.match(name):
        return f'{name}/'
    if name:
        try:
            parent = target.parent
            if parent.is_dir():
                sibling_quants = {
                    p.name
                    for p in parent.iterdir()
                    if p.is_dir() and _TRANSFORMERS_QUANT_DIR_RE.match(p.name)
                }
                if name in sibling_quants:
                    return f'{name}/'
        except OSError:
            pass
    remote_name = str(filename or '').replace('\\', '/').strip().strip('/')
    if '/' in remote_name:
        return remote_name.rsplit('/', 1)[0] + '/'
    return ''


def _transformers_hub_local_dir(dest_dir: Path, prefix: str) -> Path:
    """Directory passed to hf_hub_download so a remote prefix maps onto dest_dir."""
    folder = str(prefix or '').strip().strip('/')
    if folder and dest_dir.name == folder:
        return dest_dir.parent
    return dest_dir


def _transformers_companion_allow_patterns(prefix: str) -> list[str]:
    """Allow-list paths/patterns for companions under the selected weight prefix."""
    p = str(prefix or '')
    patterns = [f'{p}{name}' for name in _TRANSFORMERS_COMPANION_FILES]
    patterns.append(f'{p}tokenizer*')
    patterns.append(f'{p}*.py')
    patterns.append(f'{p}model-*-of-*.safetensors')
    return patterns


def _transformers_ignore_patterns(prefix: str) -> list[str]:
    """Ignore sibling quant packs and unrelated large alternate weights."""
    selected = str(prefix or '').strip().strip('/').lower()
    ignores: list[str] = []
    for name in _TRANSFORMERS_QUANT_DIR_NAMES:
        if name.lower() == selected:
            continue
        ignores.append(f'{name}/**')
        ignores.append(f'{name}/*')
    if selected:
        # Scoped to a quant folder: do not pull root / other-pack weights.
        ignores.append('model.safetensors')
        ignores.append('model-*-of-*.safetensors')
        ignores.append('pytorch_model.bin')
        ignores.append('*.gguf')
    else:
        # Root selection: never pull nested quant weight trees.
        ignores.append('*/model.safetensors')
        ignores.append('*/model-*-of-*.safetensors')
        ignores.append('**/*.gguf')
    return ignores


def _ensure_companion_beside_weights(dest_dir: Path, downloaded: Path, remote_path: str) -> Path:
    """Make sure the companion basename sits next to the selected weight file."""
    target = dest_dir / Path(str(remote_path).replace('\\', '/')).name
    try:
        src = Path(downloaded)
    except OSError:
        return target
    try:
        if src.is_file() and src.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            if (not target.is_file()) or target.stat().st_size != src.stat().st_size:
                import shutil

                shutil.copy2(src, target)
    except OSError:
        pass
    return target


def _local_weight_bytes(dest_dir: Path) -> int:
    total = 0
    try:
        for path in dest_dir.iterdir():
            if not path.is_file():
                continue
            lower = path.name.lower()
            if lower == 'model.safetensors' or (
                lower.startswith('model-') and lower.endswith('.safetensors')
            ):
                try:
                    total += int(path.stat().st_size)
                except OSError:
                    continue
    except OSError:
        return total
    return total


def _transformers_completion_remote_files(
    repo_id: str,
    dest_dir: Path,
    *,
    prefix: str,
) -> list[tuple[str, int]]:
    """Missing companion + same-prefix shard paths with estimated byte sizes.

    Never includes unrelated quant folders (other of fp8/int4/int8/root packs).
    """
    prefix_norm = str(prefix or '')
    siblings: list[dict[str, Any]] = []
    try:
        siblings = _fetch_repo_siblings_with_blobs(str(repo_id), timeout=20.0) or []
    except Exception:
        siblings = []

    sibling_by_name: dict[str, dict[str, Any]] = {}
    for entry in siblings:
        name = _entry_name(entry).replace('\\', '/').lstrip('/')
        if name:
            sibling_by_name[name] = entry

    def under_prefix(remote: str) -> bool:
        remote = remote.replace('\\', '/').lstrip('/')
        if prefix_norm:
            return remote.startswith(prefix_norm)
        # Root selection: only top-level paths (no quant subfolders).
        return '/' not in remote

    candidates: list[str] = []
    for base in _TRANSFORMERS_COMPANION_FILES:
        candidates.append(f'{prefix_norm}{base}')

    for name, entry in sibling_by_name.items():
        if not under_prefix(name):
            continue
        rest = name[len(prefix_norm):] if prefix_norm else name
        if '/' in rest:
            continue
        lower = rest.lower()
        size = int(_entry_size_bytes(entry) or 0)
        if lower.startswith('tokenizer'):
            candidates.append(name)
        elif lower.endswith('.py') and 0 < size <= 512_000:
            candidates.append(name)

    for shard_name in _missing_weight_shard_filenames(dest_dir):
        candidates.append(f'{prefix_norm}{shard_name}')

    out: list[tuple[str, int]] = []
    seen: set[str] = set()
    for remote in candidates:
        remote = str(remote or '').replace('\\', '/').lstrip('/')
        if not remote or remote in seen:
            continue
        if not under_prefix(remote):
            continue
        # Hard guard: never schedule another quant pack's weights.
        parts = remote.split('/')
        if len(parts) > 1:
            top = parts[0].lower()
            selected = prefix_norm.strip('/').lower()
            if _TRANSFORMERS_QUANT_DIR_RE.match(top) and top != selected:
                continue
            if not selected and parts[-1].lower().endswith(('.safetensors', '.bin', '.gguf')):
                # Nested large weights when selecting root — skip.
                if parts[-1].lower().startswith('model') or parts[-1].lower().endswith('.gguf'):
                    continue
        seen.add(remote)
        local_name = remote.rsplit('/', 1)[-1]
        local_path = dest_dir / local_name
        if local_path.is_file():
            continue
        entry = sibling_by_name.get(remote)
        if siblings and entry is None and not local_name.endswith('.safetensors'):
            # Optional companion not present on the Hub for this prefix.
            continue
        size = int(_entry_size_bytes(entry) or 0) if entry else 0
        if size <= 0:
            if local_name.endswith('.safetensors'):
                try:
                    present = [
                        p for p in dest_dir.glob('model-*-of-*.safetensors') if p.is_file()
                    ]
                    if present:
                        size = max(int(p.stat().st_size) for p in present)
                except OSError:
                    size = 0
            elif local_name.endswith(('.json', '.txt', '.yaml', '.model')):
                size = 64_000
            elif local_name.endswith('.py'):
                size = 8_000
            else:
                size = 16_000
        out.append((remote, size))
    return out


def _complete_transformers_repo_files(repo_id: str, dest_dir: Path, *, job_id: str = '') -> None:
    """Finish a SafeTensors download with same-prefix companions only.

    Fetches config/tokenizer/preprocessor helpers and missing shards for the
    selected weight folder — never an unfiltered whole-repo snapshot (which
    would pull sibling fp8/int4/int8 packs and giant alternate weights).
    """
    try:
        target = dest_dir.expanduser().resolve()
    except OSError:
        return
    if not target.is_dir():
        return
    has_weights = (target / 'model.safetensors').is_file() or any(target.glob('model-*.safetensors'))
    if not has_weights:
        return

    from core.local_models import _weight_shard_status

    shard_status = _weight_shard_status(target)
    incomplete_shards = bool(shard_status.get('incomplete'))
    has_config = (target / 'config.json').is_file()
    has_tokenizer = (target / 'tokenizer.json').is_file() or (target / 'tokenizer.model').is_file()
    if has_config and has_tokenizer and not incomplete_shards:
        return

    filename = ''
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        if job:
            filename = str(job.get('filename') or '')

    prefix = _transformers_remote_prefix(target, filename=filename)
    pending = _transformers_completion_remote_files(str(repo_id), target, prefix=prefix)
    if not pending and not incomplete_shards:
        return

    weight_bytes = _local_weight_bytes(target)
    companion_estimate = sum(max(0, int(size)) for _, size in pending)
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        if job:
            job['status'] = 'downloading'
            job['kind'] = 'repo-complete'
            job['detail'] = 'Downloading model files…'
            read0 = int(job.get('bytes_read') or 0)
            if read0 <= 0:
                read0 = weight_bytes
            old_total = int(job.get('bytes_total') or 0)
            new_total = max(old_total, read0) + companion_estimate
            job['bytes_read'] = read0
            job['bytes_total'] = new_total
            job['disk_bytes'] = read0
            if new_total > 0 and read0 > 0:
                job['progress'] = round(min(99.0, (read0 / new_total) * 100), 1)
            base_read = read0
        else:
            base_read = weight_bytes

    if not pending:
        final_status = _weight_shard_status(target)
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if job:
                job['path'] = str(target)
                if final_status.get('incomplete'):
                    job['incomplete'] = True
                    present = int(final_status.get('shard_present') or 0)
                    total = int(final_status.get('shard_total') or 0)
                    job['error'] = f'Incomplete model: {present}/{total} weight shards on disk'
                    job['progress'] = max(float(job.get('progress') or 0), 99.0)
                    job['detail'] = f'Fetching remaining files ({present}/{total})…'
                else:
                    job['progress'] = 100.0
                    job.pop('incomplete', None)
                    job.pop('detail', None)
        return

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return

    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    hub_local = _transformers_hub_local_dir(target, prefix)
    total_n = len(pending)
    downloaded_extra = 0

    try:
        for index, (remote, size) in enumerate(pending, start=1):
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                if not job or str(job.get('status') or '') != 'downloading':
                    return
                job['kind'] = 'repo-complete'
                job['detail'] = f'Fetching remaining files ({index}/{total_n})…'
            try:
                downloaded = hf_hub_download(
                    repo_id=str(repo_id),
                    filename=remote,
                    local_dir=str(hub_local),
                    local_dir_use_symlinks=False,
                    token=token.strip() if token else None,
                )
                local_path = _ensure_companion_beside_weights(target, Path(str(downloaded)), remote)
            except Exception as exc:
                is_shard = remote.rsplit('/', 1)[-1].lower().endswith('.safetensors')
                if is_shard:
                    with _jobs_lock:
                        job = _download_jobs.get(job_id)
                        if job:
                            job['post_action_error'] = f'companion files: {exc}'
                            job['incomplete'] = True
                    raise
                # Optional companion missing — keep going.
                continue

            added = int(size or 0)
            try:
                if local_path.is_file():
                    added = int(local_path.stat().st_size)
            except OSError:
                pass
            downloaded_extra += max(0, added)
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                if not job or str(job.get('status') or '') != 'downloading':
                    return
                job['bytes_read'] = int(base_read) + downloaded_extra
                job['disk_bytes'] = int(job['bytes_read'])
                total = int(job.get('bytes_total') or 0)
                if total > 0 and job['bytes_read'] > 0:
                    job['progress'] = round(min(99.0, (job['bytes_read'] / total) * 100), 1)
                _refresh_job_speed(job)
            _sync_repo_shard_fields(job_id, target)
    except Exception as exc:
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if job:
                job['post_action_error'] = f'companion files: {exc}'
                if incomplete_shards or _missing_weight_shard_filenames(target):
                    job['incomplete'] = True
        return

    final_status = _weight_shard_status(target)
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        if job:
            job['path'] = str(target)
            if final_status.get('incomplete'):
                job['incomplete'] = True
                present = int(final_status.get('shard_present') or 0)
                total = int(final_status.get('shard_total') or 0)
                job['error'] = f'Incomplete model: {present}/{total} weight shards on disk'
                job['progress'] = max(float(job.get('progress') or 0), 99.0)
                job['detail'] = f'Fetching remaining files ({present}/{total})…'
            else:
                job['progress'] = 100.0
                job.pop('incomplete', None)
                job.pop('detail', None)


_DOWNLOAD_CHUNK = 8 * 1024 * 1024
_MIN_PARALLEL_BYTES = 32 * 1024 * 1024
_MAX_DOWNLOAD_CONNECTIONS = 8
_DOWNLOAD_RETRY_SECONDS = 5.0
_PENDING_SAVE_INTERVAL_SECONDS = 12.0
_PENDING_SAVE_BYTES = 5 * 1024 * 1024
_last_pending_save_at: dict[str, float] = {}
_last_pending_save_bytes: dict[str, int] = {}
_BENCHMARK_REPO_ID = 'bartowski/Qwen3.8-27B-GGUF'
_BENCHMARK_FILENAME = 'Qwen3.8-27B-Q6_K_L.gguf'
_DEFAULT_BENCHMARK_MIB = 32


def get_download_parallel_connections(cfg: dict[str, Any] | None = None) -> int:
    config = cfg or load_config()
    settings = normalize_download_settings(config.get('download_settings'))
    return int(settings['parallel_connections'])


def _hf_download_headers() -> dict[str, str]:
    headers = {
        'User-Agent': 'DFlash-Console/0.1',
        'Accept-Encoding': 'identity',
    }
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token.strip()}'
    return headers


def _is_transient_download_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        code = int(getattr(exc, 'code', 0) or 0)
        return code in (408, 429, 500, 502, 503, 504)
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, 'reason', None)
        if reason is None or isinstance(reason, str):
            return True
        if isinstance(reason, (TimeoutError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return True
        if isinstance(reason, OSError):
            return True
        return False
    if isinstance(exc, OSError):
        text = str(exc).lower()
        return 'ended early' in text or 'incomplete' in text
    return False


def _set_job_retrying(job_id: str, retrying: bool) -> None:
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        if not job:
            return
        if retrying:
            job['retrying'] = True
            job['speed_bps'] = 0.0
            job['eta_seconds'] = None
        else:
            job.pop('retrying', None)


def _split_byte_ranges(total: int, connections: int) -> list[tuple[int, int]]:
    size = max(1, int(total))
    parts = max(1, min(int(connections), size))
    chunk = size // parts
    ranges: list[tuple[int, int]] = []
    start = 0
    for index in range(parts):
        end = size - 1 if index == parts - 1 else start + chunk - 1
        ranges.append((start, end))
        start = end + 1
    return ranges


def _connection_count(total: int, *, ranged: bool, parallel_connections: int | None = None) -> int:
    if not ranged or total < _MIN_PARALLEL_BYTES:
        return 1
    desired = parallel_connections
    if desired is None:
        desired = get_download_parallel_connections()
    try:
        count = int(desired)
    except (TypeError, ValueError):
        count = int(normalize_download_settings({})['parallel_connections'])
    return max(1, min(_MAX_DOWNLOAD_CONNECTIONS, count))


def _download_range_to_file(
    url: str,
    headers: dict[str, str],
    dest: Path,
    start: int,
    end: int,
) -> int:
    req_headers = dict(headers)
    req_headers['Range'] = f'bytes={start}-{end}'
    req = urllib.request.Request(url, headers=req_headers)
    written = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        with dest.open('r+b') as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = resp.read(min(_DOWNLOAD_CHUNK, remaining))
                if not chunk:
                    raise OSError(f'range {start}-{end} ended early')
                handle.write(chunk)
                nbytes = len(chunk)
                written += nbytes
                remaining -= nbytes
    return written


def _benchmark_single_stream(url: str, headers: dict[str, str], dest: Path, end: int) -> float:
    dest.unlink(missing_ok=True)
    with dest.open('wb') as handle:
        handle.truncate(end + 1)
    started = time.perf_counter()
    _download_range_to_file(url, headers, dest, 0, end)
    elapsed = time.perf_counter() - started
    return (end + 1) / max(elapsed, 1e-6)


def _benchmark_parallel_stream(url: str, headers: dict[str, str], dest: Path, end: int, connections: int) -> float:
    dest.unlink(missing_ok=True)
    total = end + 1
    with dest.open('wb') as handle:
        handle.truncate(total)
    ranges = _split_byte_ranges(total, connections)
    errors: list[BaseException] = []

    def worker(start: int, stop: int) -> None:
        try:
            _download_range_to_file(url, headers, dest, start, stop)
        except BaseException as exc:
            errors.append(exc)

    started = time.perf_counter()
    threads = [threading.Thread(target=worker, args=item, daemon=True) for item in ranges]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    if errors:
        raise errors[0]
    return total / max(elapsed, 1e-6)


def benchmark_download_connections(
    connections: list[int] | None = None,
    *,
    test_mib: int = _DEFAULT_BENCHMARK_MIB,
    repo_id: str = _BENCHMARK_REPO_ID,
    filename: str = _BENCHMARK_FILENAME,
) -> dict[str, Any]:
    """Measure HF download throughput for 1..N parallel range connections."""
    test_mib = max(8, min(128, int(test_mib)))
    test_bytes = test_mib * 1024 * 1024
    wanted = connections or [1, 2, 4, 6, 8]
    normalized: list[int] = []
    seen: set[int] = set()
    for item in wanted:
        try:
            count = max(1, min(_MAX_DOWNLOAD_CONNECTIONS, int(item)))
        except (TypeError, ValueError):
            continue
        if count in seen:
            continue
        seen.add(count)
        normalized.append(count)
    if not normalized:
        normalized = [1, 2, 4, 6, 8]

    url = f'{HF_BASE}/{repo_id}/resolve/main/{urllib.parse.quote(filename, safe="/")}'
    headers = _hf_download_headers()
    try:
        final_url, file_total, ranged = _probe_hf_download(url, headers)
    except Exception as exc:
        return {'success': False, 'error': str(exc)}

    if not ranged or file_total <= 0:
        return {
            'success': False,
            'error': 'Benchmark file does not support ranged downloads — parallel mode unavailable.',
        }

    end = min(test_bytes, file_total) - 1
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix='hf-bench-') as tmp:
        tmp_path = Path(tmp)
        for count in normalized:
            dest = tmp_path / f'sample-{count}.part'
            row: dict[str, Any] = {'connections': count}
            try:
                if count <= 1:
                    bps = _benchmark_single_stream(final_url, headers, dest, end)
                else:
                    bps = _benchmark_parallel_stream(final_url, headers, dest, end, count)
                row['bps'] = round(bps, 1)
                row['mbps'] = round(bps / (1024 * 1024), 2)
                row['success'] = True
            except Exception as exc:
                row['success'] = False
                row['error'] = str(exc)
            results.append(row)
            time.sleep(0.35)

    ok_rows = [row for row in results if row.get('success')]
    best = max(ok_rows, key=lambda row: float(row.get('bps') or 0), default=None)
    single = next((row for row in ok_rows if int(row.get('connections') or 0) <= 1), None)
    gain_pct = None
    if best and single and float(single.get('bps') or 0) > 0:
        gain_pct = round((float(best['bps']) / float(single['bps']) - 1.0) * 100.0, 1)

    return {
        'success': bool(ok_rows),
        'repo_id': repo_id,
        'filename': filename,
        'test_mib': test_mib,
        'test_bytes': end + 1,
        'results': results,
        'best_connections': int(best['connections']) if best else None,
        'best_mbps': best.get('mbps') if best else None,
        'gain_vs_single_pct': gain_pct,
    }


def _refresh_job_speed(job: dict[str, Any], *, now: float | None = None) -> None:
    current = float(now if now is not None else time.time())
    read = int(job.get('bytes_read') or 0)
    last_at = float(job.get('_speed_at') or job.get('started_at') or current)
    last_bytes = int(job.get('_speed_bytes') or 0)
    elapsed = current - last_at
    if elapsed < 0.35 and job.get('speed_bps'):
        return
    if elapsed < 0.2:
        return
    instant = max(0.0, (read - last_bytes) / elapsed)
    previous = float(job.get('speed_bps') or 0)
    job['speed_bps'] = round((instant * 0.55 + previous * 0.45) if previous else instant, 1)
    job['_speed_at'] = current
    job['_speed_bytes'] = read
    remain = int(job.get('bytes_total') or 0) - read
    speed = float(job.get('speed_bps') or 0)
    job['eta_seconds'] = int(remain / speed) if speed > 1 and remain > 0 else None


def _add_job_bytes(job_id: str, nbytes: int, total: int | None) -> None:
    if nbytes <= 0 and not total:
        return
    save_pending = False
    read = 0
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        if not job:
            return
        job['bytes_read'] = int(job.get('bytes_read') or 0) + max(0, int(nbytes))
        if total:
            job['bytes_total'] = int(total)
        if int(nbytes) > 0:
            job.pop('retrying', None)
        read = int(job.get('bytes_read') or 0)
        known = int(job.get('bytes_total') or 0)
        job['progress'] = round(read / known * 100, 1) if known > 0 and read > 0 else None
        _refresh_job_speed(job)
        save_pending = int(nbytes) > 0
    if save_pending:
        _maybe_save_pending_during_download(job_id, read)


def _public_download_job(job: dict[str, Any]) -> dict[str, Any]:
    row = dict(job)
    for key in ('_speed_at', '_speed_bytes', 'post_action'):
        row.pop(key, None)
    return row


def _estimate_parallel_bytes_written(part: Path, total: int, connections: int) -> int:
    if not part.is_file() or total <= 0:
        return 0
    ranges = _split_byte_ranges(total, max(1, int(connections)))
    written = 0
    for start, end in ranges:
        if _range_appears_complete(part, start, end):
            written += end - start + 1
    progress = _load_part_progress(part)
    progress_bytes = int(progress.get('bytes_read') or 0)
    return min(int(total), max(written, progress_bytes))


def _inspect_download_files(dest: Path, *, total: int | None = None) -> dict[str, Any]:
    final = dest
    part = dest.with_suffix(dest.suffix + '.part')
    total_known = int(total or 0)
    connections = _connection_count(total_known, ranged=True, parallel_connections=get_download_parallel_connections()) if total_known > 0 else 1
    if final.is_file() and _looks_like_complete_download(final, total=total_known or None):
        try:
            size = int(final.stat().st_size)
        except OSError:
            size = 0
        return {
            'final_exists': True,
            'part_exists': part.is_file(),
            'disk_bytes': size,
            'complete': True,
            'needs_finalize': False,
        }
    if part.is_file():
        try:
            part_size = int(part.stat().st_size)
        except OSError:
            part_size = 0
        estimated = _estimate_parallel_bytes_written(part, total_known, connections) if total_known > 0 else part_size
        if total_known > 0 and estimated >= total_known and _looks_like_complete_download(part, total=total_known):
            return {
                'final_exists': False,
                'part_exists': True,
                'disk_bytes': total_known,
                'complete': True,
                'needs_finalize': True,
            }
        return {
            'final_exists': False,
            'part_exists': True,
            'disk_bytes': estimated,
            'complete': False,
            'needs_finalize': False,
        }
    return {
        'final_exists': False,
        'part_exists': False,
        'disk_bytes': 0,
        'complete': False,
        'needs_finalize': False,
    }


def _has_resumable_part(dest: Path, *, total: int | None = None) -> bool:
    part = dest.with_suffix(dest.suffix + '.part')
    if not part.is_file():
        return False
    total_known = int(total or 0)
    inspect = _inspect_download_files(dest, total=total_known or None)
    return bool(inspect.get('part_exists')) and not inspect.get('complete')


def _directory_download_bytes(path: Path) -> int:
    """Sum downloaded payload bytes for a repo folder.

    Counts finished weight/config files in the repo root and in-progress
    Hugging Face ``*.incomplete`` blobs under ``.cache``. Every interrupted
    attempt leaves its own partial blob for the same file, so only the largest
    partial per file is counted — otherwise progress can exceed 100%.
    """
    total = 0
    try:
        if not path.is_dir():
            return 0
        weight_ext = {
            '.safetensors', '.bin', '.pt', '.pth', '.gguf', '.onnx',
            '.msgpack', '.h5', '.ot', '.pkl',
        }
        partials: dict[str, int] = {}
        for file_path in path.rglob('*'):
            if not file_path.is_file():
                continue
            name = file_path.name.lower()
            rel = str(file_path.relative_to(path)).replace('\\', '/').lower()
            if name.endswith('.progress.json') or name.endswith('.metadata'):
                continue
            if name in {'.gitattributes', '.gitignore'}:
                continue
            try:
                size = int(file_path.stat().st_size)
            except OSError:
                continue
            # In-progress HF hub blobs.
            if name.endswith('.incomplete') or '/.cache/huggingface/download/' in f'/{rel}':
                if name.endswith('.incomplete'):
                    key = name.rsplit('.', 2)[0] if name.count('.') >= 2 else name
                    partials[key] = max(partials.get(key, 0), size)
                continue
            # Finished model/config files only (ignore README/images/etc.).
            suffix = file_path.suffix.lower()
            if suffix in weight_ext or name in {
                'config.json', 'tokenizer.json', 'tokenizer.model',
                'tokenizer_config.json', 'special_tokens_map.json',
                'generation_config.json', 'preprocessor_config.json',
                'model.safetensors.index.json', 'pytorch_model.bin.index.json',
            }:
                total += size
        total += sum(partials.values())
    except OSError:
        return total
    return total


def _repo_expected_bytes(repo_id: str, *, fallback: int | None = None) -> int | None:
    """Best-effort full-repo byte total for progress denominators."""
    repo = str(repo_id or '').strip()
    if not repo:
        return int(fallback) if fallback else None
    # Prefer the actual Hub file sizes. Cached catalog estimates can be far
    # off for repos that also ship .pth/.bin weights (Wan2.2 reports "50 GB"
    # while the real snapshot is ~34 GB), and a wrong denominator leaves the
    # progress bar stuck below 100%.
    try:
        blobs = _fetch_repo_siblings_with_blobs(repo)
        total = 0
        for row in blobs or []:
            size = _entry_size_bytes(row)
            if isinstance(size, int) and size > 0:
                total += size
        if total > 0:
            return total
    except Exception:
        pass
    try:
        from core.local_models import _lookup_hf_repo_size_gb

        gb = _lookup_hf_repo_size_gb(repo, allow_fetch=True)
        if isinstance(gb, (int, float)) and float(gb) > 0:
            return int(float(gb) * (1024 ** 3))
    except Exception:
        pass
    try:
        from core.local_models import _catalog_repo_size_gb

        gb = _catalog_repo_size_gb(repo)
        if isinstance(gb, (int, float)) and float(gb) > 0:
            return int(float(gb) * (1024 ** 3))
    except Exception:
        pass
    return int(fallback) if fallback else None


def _missing_weight_shard_filenames(dest: Path) -> list[str]:
    """Return missing sharded weight filenames for a partial HF repo folder."""
    from core.local_models import _weight_shard_status

    status = _weight_shard_status(dest)
    if not status.get('incomplete'):
        return []
    prefix = str(status.get('shard_prefix') or 'model').strip() or 'model'
    total = int(status.get('shard_total') or 0)
    if total <= 1:
        return []
    present = {
        path.name
        for path in dest.glob(f'{prefix}-*-of-*.safetensors')
        if path.is_file()
    }
    missing: list[str] = []
    for index in range(1, total + 1):
        name = f'{prefix}-{index:05d}-of-{total:05d}.safetensors'
        if name not in present:
            missing.append(name)
    return missing


def _apply_shard_status_to_job(job: dict[str, Any], status: dict[str, Any]) -> None:
    """Update shard counters on an in-memory job dict (caller must hold _jobs_lock)."""
    job['shard_present'] = int(status.get('shard_present') or 0)
    job['shard_total'] = int(status.get('shard_total') or 0)
    job['incomplete'] = bool(status.get('incomplete'))


def _sync_repo_shard_fields(job_id: str, dest: Path) -> dict[str, Any]:
    """Refresh shard_present/total on a repo download job from disk."""
    from core.local_models import _weight_shard_status

    status = _weight_shard_status(dest)
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        if job:
            _apply_shard_status_to_job(job, status)
    return status


def _pipeline_component_prefix(dest: Path) -> str:
    """Return ``text_encoder/`` when dest is a folder inside a diffusion pipeline repo."""
    try:
        target = dest.expanduser().resolve()
    except OSError:
        return ''
    name = str(target.name or '').strip()
    if not name or name.startswith('.'):
        return ''
    parent = target.parent
    try:
        if not (parent / 'model_index.json').is_file():
            return ''
    except OSError:
        return ''
    return f'{name}/'


def _hoist_nested_component_shards(dest: Path) -> None:
    """Move shards that resume saved under dest/dest.name/ back beside the other shards."""
    try:
        target = dest.expanduser().resolve()
    except OSError:
        return
    nested = target / target.name
    if not nested.is_dir():
        return
    try:
        nested_files = list(nested.glob('*.safetensors'))
    except OSError:
        return
    for path in nested_files:
        if not path.is_file():
            continue
        landing = target / path.name
        if landing.exists():
            continue
        try:
            path.replace(landing)
        except OSError:
            continue


def _download_missing_repo_shards(
    repo_id: str,
    dest: Path,
    *,
    job_id: str = '',
    remote_prefix: str = '',
) -> None:
    """Fetch any missing weight shards after snapshot_download stops early."""
    missing = _missing_weight_shard_filenames(dest)
    if not missing:
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    prefix = str(remote_prefix or '')
    local_dir = _transformers_hub_local_dir(dest, prefix)
    total_missing = len(missing)
    for index, filename in enumerate(missing, start=1):
        remote_name = f'{prefix}{filename}' if prefix else filename
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if not job or str(job.get('status') or '') != 'downloading':
                return
            job['detail'] = f'Downloading shard {index}/{total_missing}: {filename}'
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_name,
                local_dir=str(local_dir),
                local_dir_use_symlinks=False,
                token=token.strip() if token else None,
            )
        except Exception as exc:
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                if job:
                    job['error'] = str(exc)
            raise
        _sync_repo_shard_fields(job_id, dest)
        disk_bytes = _directory_download_bytes(dest)
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if not job or str(job.get('status') or '') != 'downloading':
                return
            job['bytes_read'] = disk_bytes
            job['disk_bytes'] = disk_bytes
            total = int(job.get('bytes_total') or 0)
            if total > 0 and disk_bytes > 0:
                job['progress'] = round(min(99.0, (disk_bytes / total) * 100), 1)
            _refresh_job_speed(job)


def _incomplete_repo_job_id(repo_id: str) -> str:
    """Stable job id without '/' so path routes and encodeURIComponent stay valid."""
    repo = str(repo_id or '').strip().strip('/').lower()
    return f'incomplete::{repo.replace("/", "--")}'


def _same_download_path(left: str | Path | None, right: str | Path | None) -> bool:
    """Compare download destinations without making same-repo jobs collide."""
    left_text = str(left or '').strip()
    right_text = str(right or '').strip()
    if not left_text or not right_text:
        return False
    try:
        return Path(left_text).expanduser().resolve() == Path(right_text).expanduser().resolve()
    except (OSError, RuntimeError):
        return os.path.normcase(os.path.normpath(left_text)) == os.path.normcase(os.path.normpath(right_text))


def _infer_repo_id_from_download_path(
    repo_id: str,
    dest: str | Path,
    cfg: dict[str, Any],
) -> str:
    """Recover the parent repo for a component folder with a stale repo id."""
    current = str(repo_id or '').strip().strip('/')
    try:
        target = Path(str(dest)).expanduser().resolve()
    except (OSError, RuntimeError):
        return current
    for root in allowed_model_roots(cfg):
        try:
            relative = target.relative_to(root.expanduser().resolve())
        except (OSError, ValueError):
            continue
        parts = relative.parts
        if len(parts) < 3:
            continue
        candidate_root = root.joinpath(*parts[:2])
        if not candidate_root.is_dir():
            continue
        if not any((candidate_root / marker).is_file() for marker in (
            'config.json',
            'model_index.json',
            'README.md',
        )):
            continue
        candidate = '/'.join(parts[:2])
        if current.lower() != candidate.lower():
            return candidate
    return current


def _incomplete_repo_job_id_candidates(job_id: str | None = None, repo_id: str | None = None) -> list[str]:
    """Return current + legacy incomplete job ids for lookup/migration."""
    ids: list[str] = []
    raw = str(job_id or '').strip()
    if raw:
        ids.append(raw)
        if raw.startswith('incomplete::') and '/' in raw:
            ids.append(_incomplete_repo_job_id(raw[len('incomplete::'):]))
        elif raw.startswith('incomplete::') and '--' in raw[len('incomplete::'):]:
            legacy = 'incomplete::' + raw[len('incomplete::'):].replace('--', '/', 1)
            ids.append(legacy)
    repo = str(repo_id or '').strip().strip('/')
    if repo:
        ids.append(_incomplete_repo_job_id(repo))
        ids.append(f'incomplete::{repo.lower()}')
    out: list[str] = []
    seen: set[str] = set()
    for item in ids:
        key = str(item or '').strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _enrich_download_job(job: dict[str, Any]) -> dict[str, Any]:
    row = _public_download_job(job)
    path_text = str(job.get('path') or '').strip()
    if not path_text:
        return row
    try:
        dest = Path(path_text).expanduser().resolve()
    except OSError:
        return row
    total = int(row.get('bytes_total') or 0)
    status = str(row.get('status') or '')
    kind = str(row.get('kind') or '').strip().lower()

    # Repo / shard-folder downloads are directories — measure folder size directly.
    if dest.is_dir() and (kind in {'repo', 'repo-complete'} or not str(row.get('filename') or '').strip()):
        from core.local_models import _weight_shard_status

        disk_bytes = _directory_download_bytes(dest) if status == 'downloading' else int(row.get('bytes_read') or row.get('disk_bytes') or 0)
        if status != 'downloading' and disk_bytes <= 0:
            try:
                disk_bytes = sum(
                    int(path.stat().st_size)
                    for path in dest.glob('model-*-of-*.safetensors')
                    if path.is_file()
                )
            except OSError:
                disk_bytes = 0
        shard_status = _weight_shard_status(dest)
        row['disk_bytes'] = disk_bytes
        row['shard_present'] = int(shard_status.get('shard_present') or row.get('shard_present') or 0)
        row['shard_total'] = int(shard_status.get('shard_total') or row.get('shard_total') or 0)
        row['disk_complete'] = False
        row['has_part_file'] = False
        row['needs_finalize'] = False
        # Repair stale/underestimated totals (cached sizes only — no Hub fetch while listing).
        if total <= 0 or (disk_bytes > 0 and disk_bytes > total):
            try:
                from core.local_models import _catalog_repo_size_gb

                cached_gb = _catalog_repo_size_gb(str(row.get('repo_id') or ''))
                refreshed = int(float(cached_gb) * (1024 ** 3)) if isinstance(cached_gb, (int, float)) and cached_gb > 0 else None
            except Exception:
                refreshed = None
            if refreshed and refreshed > total:
                total = refreshed
                row['bytes_total'] = total
        if status == 'downloading':
            row['bytes_read'] = disk_bytes
            if total > 0 and disk_bytes > 0:
                row['progress'] = round(min(99.0, (disk_bytes / total) * 100), 1)
        elif status == 'incomplete' and disk_bytes > 0:
            row['bytes_read'] = disk_bytes
            if total > 0:
                row['progress'] = round(min(99.0, (disk_bytes / total) * 100), 1)
        elif status == 'done' and disk_bytes > 0:
            row['bytes_read'] = disk_bytes if total <= 0 else min(disk_bytes, total)
            if total > 0:
                row['progress'] = 100.0
        return row

    inspect = _inspect_download_files(dest, total=total or None)
    row['disk_bytes'] = int(inspect.get('disk_bytes') or 0)
    row['disk_complete'] = bool(inspect.get('complete'))
    row['has_part_file'] = bool(inspect.get('part_exists'))
    row['needs_finalize'] = bool(inspect.get('needs_finalize'))
    disk_bytes = int(row.get('disk_bytes') or 0)
    if status in {'done', 'error', 'incomplete'} and not inspect.get('complete') and inspect.get('part_exists'):
        row['status'] = 'incomplete'
        row['bytes_read'] = disk_bytes
        if total > 0 and disk_bytes > 0:
            row['progress'] = round(disk_bytes / total * 100, 1)
        row.pop('finished_at', None)
    elif status == 'downloading' and disk_bytes > int(row.get('bytes_read') or 0):
        row['bytes_read'] = disk_bytes
        if total > 0 and disk_bytes > 0:
            row['progress'] = round(min(disk_bytes, total) / total * 100, 1)
    elif status == 'done' and inspect.get('complete') and disk_bytes > 0:
        row['bytes_read'] = disk_bytes if total <= 0 else min(disk_bytes, total)
    return row


def _file_arrived_at(path: Path) -> float:
    st = path.stat()
    birth = getattr(st, 'st_birthtime', None)
    if birth and float(birth) > 0:
        return float(birth)
    if os.name == 'nt':
        return float(st.st_ctime)
    return float(st.st_mtime)


def _disk_job_id(path: Path) -> str:
    key = str(path).replace('\\', '/').lower().encode('utf-8')
    return 'disk-' + hashlib.sha1(key).hexdigest()[:16]


def _infer_repo_id(path: Path) -> str:
    parts = list(path.parts)
    lower = [part.lower() for part in parts]
    for idx in range(len(parts) - 1, -1, -1):
        if lower[idx] not in {'models', 'hub', 'huggingface'}:
            continue
        if idx + 2 >= len(parts):
            continue
        org = parts[idx + 1]
        repo = parts[idx + 2]
        if org.lower() in {'models', 'hub', 'huggingface'}:
            continue
        if org.startswith('models--'):
            return org[len('models--'):].replace('--', '/', 1)
        # A repository layout has an org, repo, and file below the marker.
        # Do not turn a flat local folder into a made-up HF repo.
        if idx + 3 < len(parts) and org and repo and '/' not in org and '/' not in repo:
            return f'{org}/{repo}'
    # Download roots outside the conventional "models" folder still use the
    # unambiguous <org>/<repo>/<file> shape.
    if not any(marker in lower for marker in ('models', 'hub', 'huggingface')) and len(path.parts) >= 3:
        return f'{path.parent.parent.name}/{path.parent.name}'
    return ''


def _is_disk_history_file(path: Path) -> bool:
    name = path.name.lower()
    if name.startswith('.') or name.endswith(('.tmp', '.part', '.incomplete', '.json')):
        return False
    return any(name.endswith(ext) for ext in _DOWNLOAD_EXTENSIONS)


def _discover_roots(cfg: dict[str, Any] | None = None) -> list[Path]:
    if _discover_roots_override is not None:
        return [Path(root) for root in _discover_roots_override]
    from core.model_paths import enabled_scan_roots, get_download_dir

    roots: list[Path] = []
    seen: set[str] = set()
    candidates = [get_download_dir(cfg)]
    candidates.extend(path for path, *_rest in enabled_scan_roots(cfg))
    for raw in candidates:
        try:
            path = Path(raw).expanduser().resolve()
        except OSError:
            continue
        key = str(path).lower()
        if key in seen or not path.is_dir():
            continue
        seen.add(key)
        roots.append(path)
    return roots


def _collect_disk_download_jobs(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    grouped: dict[Path, list[Path]] = {}
    found = 0
    for root in _discover_roots(cfg):
        try:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    name for name in dirnames
                    if not name.startswith('.') and name.lower() not in {'__pycache__', '.git', 'blobs'}
                ]
                current = Path(dirpath)
                for name in filenames:
                    path = current / name
                    if not _is_disk_history_file(path):
                        continue
                    try:
                        if path.stat().st_size < _MIN_DISK_FILE_BYTES:
                            continue
                    except OSError:
                        continue
                    grouped.setdefault(path.parent, []).append(path)
                    found += 1
                    if found >= 800:
                        break
                if found >= 800:
                    break
        except OSError:
            continue
        if found >= 800:
            break

    root_keys = {str(root).replace('\\', '/').lower() for root in _discover_roots(cfg)}
    rows: list[dict[str, Any]] = []
    for parent, files in grouped.items():
        files.sort(key=lambda item: item.stat().st_size if item.exists() else 0, reverse=True)
        at_root = str(parent).replace('\\', '/').lower() in root_keys
        batches = [[item] for item in files] if at_root else [files]
        for batch in batches:
            primary = batch[0]
            try:
                arrived = max(_file_arrived_at(item) for item in batch)
                size = sum(item.stat().st_size for item in batch if item.exists())
            except OSError:
                continue
            repo_id = _infer_repo_id(primary)
            filename = primary.name if len(batch) == 1 else f'{len(batch)} files'
            path = primary if len(batch) == 1 else parent
            rows.append({
                'id': _disk_job_id(path),
                'repo_id': repo_id,
                'filename': filename,
                'status': 'done',
                'progress': 100.0,
                'bytes_read': size,
                'bytes_total': size,
                'speed_bps': 0.0,
                'eta_seconds': None,
                'path': str(path),
                'library_id': '',
                'started_at': arrived,
                'finished_at': arrived,
                'kind': 'disk',
                'origin': 'disk',
            })
    return rows


def _known_history_paths() -> set[str]:
    known: set[str] = set()
    for job in _download_jobs.values():
        raw = str(job.get('path') or '').strip()
        if not raw:
            continue
        known.add(raw.replace('\\', '/').lower())
        try:
            known.add(str(Path(raw).resolve()).replace('\\', '/').lower())
        except OSError:
            pass
    return known


def _merge_disk_download_history(*, force: bool = False) -> int:
    global _disk_scan_at
    now = time.time()
    if not force and _disk_scan_at and now - _disk_scan_at < _DISK_SCAN_TTL:
        return 0
    _disk_scan_at = now
    discovered = _collect_disk_download_jobs()
    added = 0
    with _jobs_lock:
        known_paths = _known_history_paths()
        for row in discovered:
            job_id = str(row.get('id') or '')
            if not job_id or job_id in _download_jobs or job_id in _cleared_ids:
                continue
            path_key = str(row.get('path') or '').replace('\\', '/').lower()
            if path_key and path_key in known_paths:
                continue
            _download_jobs[job_id] = row
            added += 1
    if added:
        try:
            _save_download_history()
        except OSError:
            pass
    return added


def _supplemental_history_paths() -> list[Path]:
    """Other Console data roots may hold HF download history (split Electron install)."""
    from core.config import default_user_data_root

    paths: list[Path] = []
    try:
        primary = _HISTORY_PATH.resolve()
    except OSError:
        primary = _HISTORY_PATH
    default_primary = (ROOT / 'logs' / 'hf-download-history.json').resolve()
    if primary != default_primary:
        # Custom history paths are isolated profiles (or test fixtures). Do
        # not merge machine-wide history into them.
        return []
    candidates: list[Path] = [
        PACKAGE_ROOT / 'logs' / 'hf-download-history.json',
        default_user_data_root() / 'logs' / 'hf-download-history.json',
    ]
    try:
        cfg = load_config()
        dflash_root = str(cfg.get('dflash_root') or '').strip()
        if dflash_root:
            candidates.append(Path(dflash_root).expanduser() / 'logs' / 'hf-download-history.json')
    except (OSError, TypeError, ValueError):
        pass
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved == primary or not resolved.is_file():
            continue
        if resolved not in paths:
            paths.append(resolved)
    return paths


def _ingest_history_payload(payload: dict[str, Any]) -> None:
    if not isinstance(payload, dict):
        return
    cleared = payload.get('cleared_ids')
    if isinstance(cleared, list):
        _cleared_ids.update(str(item).strip() for item in cleared if str(item).strip())
    rows = payload.get('jobs')
    if not isinstance(rows, list):
        return
    with _jobs_lock:
        for row in rows:
            if not isinstance(row, dict):
                continue
            job_id = str(row.get('id') or '').strip()
            if not job_id or job_id in _download_jobs or job_id in _cleared_ids:
                continue
            if str(row.get('status') or '') == 'downloading':
                continue
            _download_jobs[job_id] = dict(row)


def _ensure_download_history_loaded() -> None:
    global _history_loaded
    if _history_loaded:
        return
    _history_loaded = True
    if _HISTORY_PATH.is_file():
        try:
            _ingest_history_payload(json.loads(_HISTORY_PATH.read_text(encoding='utf-8')))
        except (OSError, json.JSONDecodeError):
            pass
    for alt_path in _supplemental_history_paths():
        try:
            _ingest_history_payload(json.loads(alt_path.read_text(encoding='utf-8')))
        except (OSError, json.JSONDecodeError):
            continue


def _save_download_history() -> None:
    with _jobs_lock:
        finished = [
            _public_download_job(job)
            for job in _download_jobs.values()
            if str(job.get('status') or '') != 'downloading'
        ]
        cleared = sorted(_cleared_ids)
    finished.sort(key=lambda row: float(row.get('finished_at') or row.get('started_at') or 0), reverse=True)
    _HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _HISTORY_PATH.write_text(
        json.dumps({'version': 2, 'cleared_ids': cleared, 'jobs': finished[:_MAX_HISTORY]}, indent=2),
        encoding='utf-8',
    )


def _pending_job_snapshot(job: dict[str, Any]) -> dict[str, Any]:
    row = _public_download_job(job)
    for key in ('path', 'library_id', 'kind', 'started_at', 'bytes_read', 'bytes_total'):
        if key in job:
            row[key] = job.get(key)
    post_action = job.get('post_action')
    if isinstance(post_action, dict):
        row['post_action'] = post_action
    return row


def _save_pending_downloads() -> None:
    with _jobs_lock:
        pending = [
            _pending_job_snapshot(job)
            for job in _download_jobs.values()
            if str(job.get('status') or '') == 'downloading'
        ]
    _write_json_atomic(_PENDING_PATH, {'version': 1, 'jobs': pending})


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON via a temp file so a crash never truncates the resume list."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _clear_pending_downloads() -> None:
    try:
        if _PENDING_PATH.is_file():
            _PENDING_PATH.unlink()
    except OSError:
        pass


def _load_pending_downloads() -> list[dict[str, Any]]:
    if not _PENDING_PATH.is_file():
        return []
    try:
        payload = json.loads(_PENDING_PATH.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return []
    rows = payload.get('jobs') if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    return [dict(row) for row in rows if isinstance(row, dict)]


def _remove_pending_job(job_id: str) -> None:
    key = str(job_id or '').strip()
    if not key:
        return
    rows = [row for row in _load_pending_downloads() if str(row.get('id') or '').strip() != key]
    if not rows:
        _clear_pending_downloads()
        return
    _write_json_atomic(_PENDING_PATH, {'version': 1, 'jobs': rows})


def _mark_job_finished(job_id: str, status: str, **fields: Any) -> None:
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        if not job:
            return
        job['status'] = status
        job['finished_at'] = time.time()
        if status == 'done':
            job['progress'] = 100.0
            job['speed_bps'] = 0.0
            job['eta_seconds'] = None
        job.update(fields)
    try:
        _save_download_history()
    except OSError:
        pass
    if status != 'downloading':
        _remove_pending_job(job_id)
        try:
            _save_pending_downloads()
        except OSError:
            pass


def _part_progress_path(part: Path) -> Path:
    return part.with_name(part.name + '.progress.json')


def _range_key(start: int, end: int) -> str:
    return f'{int(start)}-{int(end)}'


def _load_part_progress(part: Path) -> dict[str, Any]:
    path = _part_progress_path(part)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _save_part_progress(part: Path, *, total: int, completed_ranges: list[str], bytes_read: int) -> None:
    path = _part_progress_path(part)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            'version': 1,
            'total': int(total),
            'bytes_read': int(bytes_read),
            'completed_ranges': sorted(set(completed_ranges)),
        }, indent=2),
        encoding='utf-8',
    )


def _delete_part_progress(part: Path) -> None:
    try:
        _part_progress_path(part).unlink(missing_ok=True)
    except OSError:
        pass


def _range_appears_complete(part: Path, start: int, end: int) -> bool:
    """Best-effort check that a parallel range was fully written (tail is non-zero)."""
    span = end - start + 1
    if span <= 0:
        return True
    try:
        with part.open('rb') as handle:
            check_len = min(4096, span)
            handle.seek(end - check_len + 1)
            chunk = handle.read(check_len)
            return len(chunk) == check_len and any(byte != 0 for byte in chunk)
    except OSError:
        return False


def _maybe_save_pending_during_download(job_id: str, bytes_read: int) -> None:
    key = str(job_id or '').strip()
    if not key:
        return
    now = time.time()
    last_at = float(_last_pending_save_at.get(key) or 0)
    last_bytes = int(_last_pending_save_bytes.get(key) or 0)
    if now - last_at < _PENDING_SAVE_INTERVAL_SECONDS and bytes_read - last_bytes < _PENDING_SAVE_BYTES:
        return
    try:
        _save_pending_downloads()
    except OSError:
        pass
    _last_pending_save_at[key] = now
    _last_pending_save_bytes[key] = bytes_read


def _probe_hf_download(url: str, headers: dict[str, str]) -> tuple[str, int, bool]:
    req = urllib.request.Request(url, headers=headers, method='HEAD')
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get('Content-Length') or 0)
            accept = 'bytes' in str(resp.headers.get('Accept-Ranges') or '').lower()
            return resp.geturl() or url, total, accept and total > 0
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError):
        return url, 0, False


def _download_range(
    job_id: str,
    url: str,
    headers: dict[str, str],
    dest: Path,
    start: int,
    end: int,
    total: int,
) -> None:
    req_headers = dict(headers)
    req_headers['Range'] = f'bytes={start}-{end}'
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=600) as resp:
        with dest.open('r+b') as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = resp.read(min(_DOWNLOAD_CHUNK, remaining))
                if not chunk:
                    raise OSError(f'range {start}-{end} ended early')
                handle.write(chunk)
                remaining -= len(chunk)
                _add_job_bytes(job_id, len(chunk), total)


def _download_parallel(
    job_id: str,
    url: str,
    headers: dict[str, str],
    dest: Path,
    total: int,
    connections: int,
    *,
    resume: bool = False,
) -> None:
    ranges = _split_byte_ranges(total, connections)
    progress = _load_part_progress(dest) if resume else {}
    completed = set(progress.get('completed_ranges') or [])
    if not dest.is_file() or dest.stat().st_size != total:
        with dest.open('wb') as handle:
            handle.truncate(total)
        completed.clear()
    elif not resume:
        with dest.open('wb') as handle:
            handle.truncate(total)
        completed.clear()
    errors: list[BaseException] = []

    def worker(start: int, end: int) -> None:
        key = _range_key(start, end)
        try:
            if key in completed or _range_appears_complete(dest, start, end):
                return
            _download_range(job_id, url, headers, dest, start, end, total)
            completed.add(key)
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                bytes_read = int(job.get('bytes_read') or 0) if job else 0
            _save_part_progress(dest, total=total, completed_ranges=sorted(completed), bytes_read=bytes_read)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=item, daemon=True) for item in ranges]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    if dest.stat().st_size != total:
        raise OSError('incomplete parallel download')
    _delete_part_progress(dest)


def _download_single(
    job_id: str,
    url: str,
    headers: dict[str, str],
    dest: Path,
    total: int | None = None,
) -> None:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=600) as resp:
        known = int(total or resp.headers.get('Content-Length') or 0)
        with dest.open('wb') as handle:
            while True:
                chunk = resp.read(_DOWNLOAD_CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                _add_job_bytes(job_id, len(chunk), known or None)


def _download_single_resume(
    job_id: str,
    url: str,
    headers: dict[str, str],
    dest: Path,
    start_offset: int,
    total: int,
) -> None:
    offset = max(0, int(start_offset))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        with dest.open('wb') as handle:
            if offset > 0:
                handle.truncate(offset)
    req_headers = dict(headers)
    req_headers['Range'] = f'bytes={offset}-'
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=600) as resp:
        with dest.open('r+b') as handle:
            handle.seek(offset)
            while True:
                chunk = resp.read(_DOWNLOAD_CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                _add_job_bytes(job_id, len(chunk), total)


def _looks_like_complete_download(path: Path, *, total: int | None = None) -> bool:
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size < 1024:
        return False
    if total is not None and int(total) > 0 and size < int(total):
        return False
    try:
        with path.open('rb') as handle:
            head = handle.read(4)
            if head == b'GGUF':
                if size <= 64:
                    return False
                handle.seek(max(0, size - 8192))
                tail = handle.read(8192)
                return any(byte != 0 for byte in tail)
            if size > 4096:
                handle.seek(max(0, size - 4096))
                tail = handle.read(4096)
                return any(byte != 0 for byte in tail)
            return size > 0
    except OSError:
        return False


def _cleanup_incomplete_download(dest: Path, *, total: int | None = None) -> bool:
    removed = False
    part = dest.with_suffix(dest.suffix + '.part')
    if dest.is_file() and not _looks_like_complete_download(dest, total=total):
        try:
            dest.unlink()
            removed = True
        except OSError:
            pass
    if part.is_file():
        try:
            part.unlink()
            removed = True
        except OSError:
            pass
        _delete_part_progress(part)
    return removed


def _finish_safetensors_download_job(job_id: str, dest: Path, **extra: Any) -> None:
    """Mark a SafeTensors download done, or incomplete when shards are missing."""
    payload = dict(extra)
    with _jobs_lock:
        job = _download_jobs.get(job_id) or {}
        incomplete = bool(job.get('incomplete'))
        error = str(job.get('error') or '').strip()
    if incomplete:
        payload.setdefault('error', error or 'Incomplete model: missing weight shards')
        payload.setdefault('path', str(dest.parent if dest.suffix.lower() == '.safetensors' else dest))
        _mark_job_finished(job_id, 'incomplete', **payload)
    else:
        _mark_job_finished(job_id, 'done', **payload)
    from core.local_models import invalidate_model_catalog_cache
    invalidate_model_catalog_cache()


def _run_dflash_attach_post_action(
    post_action: dict[str, Any],
    draft_path: Path,
) -> dict[str, Any]:
    """Validate and attach a downloaded accelerator exactly once."""
    if post_action.get('type') != 'attach_dflash':
        return {}
    from core.stack_match import preflight_dflash_pair

    target_path = str(post_action.get('target_path') or '').strip()
    check = preflight_dflash_pair(target_path, draft_path)
    if not check.get('compatible') or not check.get('validated'):
        return {
            'success': False,
            'error': str(check.get('reason') or 'downloaded accelerator failed compatibility preflight'),
            'preflight': check,
        }
    cfg = None
    server_id = str(post_action.get('server_id') or '').strip()
    if server_id:
        from core.stack_match import replace_stack_draft

        result = replace_stack_draft(server_id, str(draft_path), cfg=cfg)
    else:
        from core.auto_register import ensure_stack_for_pair

        result = ensure_stack_for_pair(target_path, str(draft_path), cfg=cfg)
    if not result.get('success'):
        return {
            'success': False,
            'error': str(result.get('error') or 'could not attach downloaded accelerator'),
            'preflight': check,
        }
    return {
        'success': True,
        'result': result,
        'preflight': check,
    }


def _download_worker_once(job_id: str, repo_id: str, filename: str, dest: Path, *, resume: bool = False) -> None:
    url = f'{HF_BASE}/{repo_id}/resolve/main/{urllib.parse.quote(filename, safe="/")}'
    headers = _hf_download_headers()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    part_size = tmp.stat().st_size if tmp.is_file() else 0
    final_url, total, ranged = _probe_hf_download(url, headers)
    if dest.is_file():
        if _looks_like_complete_download(dest, total=total or None):
            _mark_job_finished(job_id, 'done', path=str(dest))
            return
        try:
            dest.unlink()
        except OSError:
            pass
    with _jobs_lock:
        job = _download_jobs.get(job_id)
        known_read = int(job.get('bytes_read') or 0) if job else 0
    if total > 0:
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if job:
                job['bytes_total'] = int(total)
                if resume and known_read > 0:
                    job['bytes_read'] = min(known_read, int(total))
                    known_read = int(job['bytes_read'] or 0)
                    job['progress'] = round(known_read / total * 100, 1) if known_read > 0 else None
                elif resume and tmp.is_file() and total > 0:
                    connections = _connection_count(total, ranged=ranged, parallel_connections=get_download_parallel_connections())
                    estimated = _estimate_parallel_bytes_written(tmp, total, connections) if part_size >= total else part_size
                    if estimated > 0 and estimated < total:
                        job['bytes_read'] = estimated
                        known_read = estimated
                        job['progress'] = round(estimated / total * 100, 1)
        _add_job_bytes(job_id, 0, total)
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            known_read = int(job.get('bytes_read') or 0) if job else 0
    if (
        total > 0
        and known_read >= total
        and tmp.is_file()
        and _looks_like_complete_download(tmp, total=total)
    ):
        tmp.replace(dest)
        _delete_part_progress(tmp)
        if dest.suffix.lower() == '.safetensors':
            _complete_transformers_repo_files(repo_id, dest.parent, job_id=job_id)
        post_action = None
        with _jobs_lock:
            post_action = (_download_jobs.get(job_id) or {}).get('post_action')
        extra: dict[str, Any] = {'path': str(dest)}
        if isinstance(post_action, dict) and post_action.get('type') == 'wire_vision':
            try:
                from core.vision_setup import wire_vision_after_download

                wire_vision_after_download({**post_action, 'mmproj_path': str(dest)})
            except Exception as exc:
                extra['post_action_error'] = str(exc)
        if isinstance(post_action, dict) and post_action.get('type') == 'attach_dflash':
            attached = _run_dflash_attach_post_action(post_action, dest)
            extra['attach_result'] = attached
            if not attached.get('success'):
                extra['post_action_error'] = attached.get('error')
        try:
            from core.auto_register import auto_setup_models

            auto_setup_models(download_vision=False)
        except Exception:
            pass
        if dest.suffix.lower() == '.safetensors':
            _finish_safetensors_download_job(job_id, dest, **extra)
        else:
            _mark_job_finished(job_id, 'done', **extra)
            from core.local_models import invalidate_model_catalog_cache
            invalidate_model_catalog_cache()
        return

    connections = _connection_count(total, ranged=ranged, parallel_connections=get_download_parallel_connections())
    resumed = False
    if resume and tmp.is_file() and total > 0:
        if known_read <= 0 and part_size >= total:
            known_read = _estimate_parallel_bytes_written(tmp, total, connections)
            if known_read > 0:
                with _jobs_lock:
                    job = _download_jobs.get(job_id)
                    if job:
                        job['bytes_read'] = min(known_read, int(total))
                        known_read = int(job.get('bytes_read') or 0)
                        job['progress'] = round(known_read / total * 100, 1) if known_read > 0 else None
        if known_read > 0 and known_read < total:
            if connections > 1 and ranged:
                _download_parallel(job_id, final_url, headers, tmp, total, connections, resume=True)
                resumed = True
            elif ranged:
                offset = known_read if part_size >= total else (part_size if part_size < total else known_read)
                _download_single_resume(job_id, final_url, headers, tmp, offset, total)
                resumed = True
    elif resume and tmp.is_file() and part_size > 0 and total > 0 and part_size < total and ranged:
        _download_single_resume(job_id, final_url, headers, tmp, part_size, total)
        resumed = True

    if not resumed:
        if tmp.is_file() and known_read <= 0:
            try:
                tmp.unlink()
            except OSError:
                pass
            _delete_part_progress(tmp)
        if connections > 1 and total > 0 and ranged:
            try:
                _download_parallel(job_id, final_url, headers, tmp, total, connections, resume=False)
            except Exception as exc:
                if _is_transient_download_error(exc):
                    raise
                with _jobs_lock:
                    job = _download_jobs.get(job_id)
                    if job:
                        job['progress'] = None
                        job['speed_bps'] = 0.0
                        job['eta_seconds'] = None
                        job['_speed_at'] = time.time()
                        job['_speed_bytes'] = int(job.get('bytes_read') or 0)
                _download_single(job_id, final_url, headers, tmp, total)
        else:
            _download_single(job_id, final_url or url, headers, tmp, total or None)
    tmp.replace(dest)
    _delete_part_progress(tmp)
    if dest.suffix.lower() == '.safetensors':
        _complete_transformers_repo_files(repo_id, dest.parent, job_id=job_id)
    post_action = None
    with _jobs_lock:
        post_action = (_download_jobs.get(job_id) or {}).get('post_action')
    extra = {'path': str(dest)}
    if isinstance(post_action, dict) and post_action.get('type') == 'wire_vision':
        try:
            from core.vision_setup import wire_vision_after_download

            wire_vision_after_download({**post_action, 'mmproj_path': str(dest)})
        except Exception as exc:
            extra['post_action_error'] = str(exc)
    if isinstance(post_action, dict) and post_action.get('type') == 'attach_dflash':
        attached = _run_dflash_attach_post_action(post_action, dest)
        extra['attach_result'] = attached
        if not attached.get('success'):
            extra['post_action_error'] = attached.get('error')
    try:
        from core.auto_register import auto_setup_models

        auto_setup_models(download_vision=False)
    except Exception:
        pass
    if dest.suffix.lower() == '.safetensors':
        _finish_safetensors_download_job(job_id, dest, **extra)
    else:
        _mark_job_finished(job_id, 'done', **extra)
        from core.local_models import invalidate_model_catalog_cache
        invalidate_model_catalog_cache()


def _download_worker(job_id: str, repo_id: str, filename: str, dest: Path, *, resume: bool = False) -> None:
    attempt = 0
    while True:
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if not job or str(job.get('status') or '') != 'downloading':
                return
        try:
            _set_job_retrying(job_id, False)
            _download_worker_once(job_id, repo_id, filename, dest, resume=resume or attempt > 0)
            return
        except Exception as exc:
            if not _is_transient_download_error(exc):
                _mark_job_finished(job_id, 'error', error=str(exc))
                return
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                if not job or str(job.get('status') or '') != 'downloading':
                    return
            _set_job_retrying(job_id, True)
            try:
                _save_pending_downloads()
            except OSError:
                pass
            time.sleep(_DOWNLOAD_RETRY_SECONDS)
            attempt += 1


def start_download(
    repo_id: str,
    filename: str,
    *,
    library_id: str | None = None,
    dest_path: str | None = None,
    post_action: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = cfg or load_config()
    repo = str(repo_id or '').strip().strip('/')
    name = str(filename or '').strip()
    lower = name.lower()
    if not repo or '/' not in repo or not any(lower.endswith(ext) for ext in _DOWNLOAD_EXTENSIONS):
        return {'success': False, 'error': 'repo_id and downloadable filename required'}
    if dest_path:
        dest = Path(str(dest_path)).expanduser().resolve()
        if not _is_under_allowed_model_root(dest, config):
            return {'success': False, 'error': 'download destination is not under an allowed model directory'}
        if isinstance(post_action, dict) and post_action.get('type') == 'wire_vision':
            target = Path(str(post_action.get('model_path') or '')).expanduser().resolve()
            if not target.is_file() or not _is_under_allowed_model_root(target, config):
                return {'success': False, 'error': 'vision model path is not under an allowed model directory'}
            if dest.parent != target.parent:
                return {'success': False, 'error': 'vision projector must be downloaded next to the model'}
    else:
        library = get_library_by_id(library_id, config) if library_id else None
        root = Path(str((library or {}).get('path') or get_download_dir(config))).expanduser().resolve()
        author, repo_name = repo.split('/', 1)
        dest = root / author / repo_name / Path(name).name
    from core.hf_local_match import find_local_matches

    probe_total = 0
    if dest.is_file() or dest.with_suffix(dest.suffix + '.part').is_file():
        try:
            probe_url = f'{HF_BASE}/{repo}/resolve/main/{urllib.parse.quote(name, safe="/")}'
            _, probe_total, _ = _probe_hf_download(probe_url, _hf_download_headers())
        except Exception:
            probe_total = 0
        if not _has_resumable_part(dest, total=probe_total or None):
            _cleanup_incomplete_download(dest, total=probe_total or None)

    if dest.is_file():
        if post_action and post_action.get('type') == 'wire_vision':
            try:
                from core.vision_setup import wire_vision_after_download

                wire_vision_after_download({**post_action, 'mmproj_path': str(dest)})
            except Exception as exc:
                return {'success': False, 'error': str(exc), 'path': str(dest)}
            return {
                'success': True,
                'already_installed': True,
                'path': str(dest),
                'wired': True,
                'message': 'Vision projector already present; wired to engine.',
            }
        return {
            'success': False,
            'error': 'This model file is already installed on this PC',
            'already_installed': True,
            'matches': [{
                'path': str(dest.resolve()),
                'filename': dest.name,
                'library_label': 'local',
                'match_type': 'exact_path',
            }],
            'path': str(dest.resolve()),
        }
    if not dest_path:
        existing = find_local_matches(repo, name, cfg=config)
        if existing:
            return {
                'success': False,
                'error': 'This model file is already installed on this PC',
                'already_installed': True,
                'matches': existing,
                'path': existing[0].get('path'),
            }
        from core.library_import import find_existing_in_console_library

        console_existing = find_existing_in_console_library(name, cfg=config, repo_id=repo)
        if console_existing:
            return {
                'success': False,
                'error': 'This model file is already in the DFlash Console library',
                'already_installed': True,
                'matches': console_existing,
                'path': console_existing[0].get('path'),
            }
    suffix = abs(hash(repo + name + str(dest))) % 1_000_000
    job_id = f'{int(time.time())}-{suffix:06d}'
    with _jobs_lock:
        _download_jobs[job_id] = {
            'id': job_id,
            'repo_id': repo,
            'filename': name,
            'status': 'downloading',
            'progress': None,
            'bytes_read': 0,
            'bytes_total': None,
            'speed_bps': 0.0,
            'eta_seconds': None,
            'path': str(dest),
            'library_id': (library_id or '') if not dest_path else '',
            'started_at': time.time(),
            'finished_at': None,
            'post_action': post_action,
            'kind': 'vision' if isinstance(post_action, dict) else '',
        }
    try:
        _save_pending_downloads()
    except OSError:
        pass
    thread = threading.Thread(target=_download_worker, args=(job_id, repo, name, dest), daemon=True)
    thread.start()
    return {
        'success': True,
        'job_id': job_id,
        'path': str(dest),
        'library_id': (library_id or '') if not dest_path else '',
    }


def _repo_download_worker(job_id: str, repo_id: str, dest: Path) -> None:
    # Repository downloads go through plain HTTP so partial files stay
    # visible/resumable; the Xet backend keeps chunks in a separate cache
    # where progress cannot be measured and may stall on some networks.
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        _mark_job_finished(job_id, 'error', error=f'huggingface_hub is not installed: {exc}')
        return
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    stop_poll = threading.Event()

    def _poll_repo_progress() -> None:
        from core.local_models import _weight_shard_status

        while not stop_poll.wait(1.0):
            try:
                disk_bytes = _directory_download_bytes(dest)
                shard_status = _weight_shard_status(dest)
            except OSError:
                continue
            refreshed_total: int | None = None
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                if not job or str(job.get('status') or '') != 'downloading':
                    continue
                total = int(job.get('bytes_total') or 0)
                need_total_refresh = total <= 0 or disk_bytes > total
            if need_total_refresh:
                refreshed_total = _repo_expected_bytes(repo_id, fallback=total or None)
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                if not job or str(job.get('status') or '') != 'downloading':
                    continue
                total = int(job.get('bytes_total') or 0)
                if refreshed_total and refreshed_total > total:
                    total = refreshed_total
                    job['bytes_total'] = total
                previous = int(job.get('bytes_read') or 0)
                if disk_bytes >= previous:
                    job['bytes_read'] = disk_bytes
                    job['disk_bytes'] = disk_bytes
                    if total > 0 and disk_bytes > 0:
                        job['progress'] = round(min(99.0, (disk_bytes / total) * 100), 1)
                    elif job.get('progress') is None or float(job.get('progress') or 0) < 5.0:
                        job['progress'] = 5.0
                    job['detail'] = 'Fetching repository files…'
                    _apply_shard_status_to_job(job, shard_status)
                    _refresh_job_speed(job)

    try:
        dest.mkdir(parents=True, exist_ok=True)
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if job:
                seeded = _directory_download_bytes(dest)
                if seeded > int(job.get('bytes_read') or 0):
                    job['bytes_read'] = seeded
                    job['disk_bytes'] = seeded
                total = int(job.get('bytes_total') or 0)
                if total > 0 and int(job.get('bytes_read') or 0) > 0:
                    job['progress'] = round(min(99.0, (int(job['bytes_read']) / total) * 100), 1)
                else:
                    job['progress'] = max(float(job.get('progress') or 0), 5.0)
                job['detail'] = 'Fetching remaining repository files…'
                job['_speed_at'] = time.time()
                job['_speed_bytes'] = int(job.get('bytes_read') or 0)
        poller = threading.Thread(
            target=_poll_repo_progress,
            name=f'hf-repo-progress-{job_id[:24]}',
            daemon=True,
        )
        poller.start()
        try:
            # A pipeline component folder (text_encoder, vae, …) must not receive
            # a full-repo snapshot. That nests the missing shard one level down
            # and the folder stays "3/4" forever.
            component_prefix = _pipeline_component_prefix(dest)
            if component_prefix:
                _hoist_nested_component_shards(dest)
                _download_missing_repo_shards(
                    repo_id,
                    dest,
                    job_id=job_id,
                    remote_prefix=component_prefix,
                )
                local_dir = str(dest)
            else:
                download_kwargs = {
                    'repo_id': repo_id,
                    'local_dir': str(dest),
                    'token': token.strip() if token else None,
                }
                try:
                    local_dir = snapshot_download(
                        **download_kwargs,
                        local_dir_use_symlinks=False,
                    )
                except TypeError:
                    # huggingface_hub 2.x removed this flag.
                    local_dir = snapshot_download(**download_kwargs)
                target = Path(str(local_dir))
                # snapshot_download can return while shard files are still missing.
                _download_missing_repo_shards(repo_id, target, job_id=job_id)
        finally:
            stop_poll.set()
            poller.join(timeout=2.0)
        from core.local_models import _weight_shard_status, invalidate_model_catalog_cache

        target = Path(str(local_dir))
        status = _weight_shard_status(target)
        if status.get('incomplete'):
            present = int(status.get('shard_present') or 0)
            total = int(status.get('shard_total') or 0)
            disk_bytes = _directory_download_bytes(target)
            _mark_job_finished(
                job_id,
                'incomplete',
                path=str(target),
                incomplete=True,
                resumable=True,
                shard_present=present,
                shard_total=total,
                bytes_read=disk_bytes or None,
                error=f'Incomplete model: {present}/{total} weight shards on disk',
            )
        else:
            disk_bytes = _directory_download_bytes(target)
            with _jobs_lock:
                job = _download_jobs.get(job_id)
                if job and disk_bytes > 0:
                    job['bytes_read'] = disk_bytes
                    job['disk_bytes'] = disk_bytes
                    if not job.get('bytes_total'):
                        job['bytes_total'] = disk_bytes
            _mark_job_finished(job_id, 'done', path=str(target), error=None, incomplete=False)
        invalidate_model_catalog_cache()
    except Exception as exc:
        stop_poll.set()
        _mark_job_finished(job_id, 'error', error=str(exc))


def start_repo_download(
    repo_id: str,
    *,
    library_id: str | None = None,
    dest_path: str | None = None,
    cfg: dict[str, Any] | None = None,
    allow_incomplete_resume: bool = False,
) -> dict[str, Any]:
    """Download a full Hugging Face model repository into the models library."""
    config = cfg or load_config()
    repo = str(repo_id or '').strip().strip('/')
    if not repo or '/' not in repo:
        return {'success': False, 'error': 'repo_id is required (org/name)'}
    if dest_path:
        dest = Path(str(dest_path)).expanduser().resolve()
        if not _is_under_allowed_model_root(dest, config):
            return {'success': False, 'error': 'download destination is not under an allowed model directory'}
    else:
        library = get_library_by_id(library_id, config) if library_id else None
        root = Path(str((library or {}).get('path') or get_download_dir(config))).expanduser().resolve()
        author, repo_name = repo.split('/', 1)
        dest = root / author / repo_name

    repo = _infer_repo_id_from_download_path(repo, dest, config)

    # Resume incomplete shard folders instead of treating them as fully installed.
    incomplete_local = False
    if dest.is_dir():
        from core.local_models import _weight_shard_status

        incomplete_local = bool(_weight_shard_status(dest).get('incomplete'))
    if dest.is_dir() and any(dest.iterdir()) and not (allow_incomplete_resume or incomplete_local):
        from core.hf_local_match import find_repo_local_installs
        existing = find_repo_local_installs(repo, cfg=config)
        if existing:
            return {
                'success': False,
                'error': 'This model repository is already installed on this PC',
                'already_installed': True,
                'matches': existing,
                'path': existing[0].get('path'),
            }

    # Reuse an existing incomplete job id when resuming the same folder/repo.
    resume_job_id = ''
    prior: dict[str, Any] = {}
    with _jobs_lock:
        incomplete_matches = [
            (str(job_id), job)
            for job_id, job in _download_jobs.items()
            if str(job.get('status') or '') == 'incomplete'
            and _same_download_path(job.get('path'), dest)
        ]
        if incomplete_matches:
            preferred = next(
                (
                    item for item in incomplete_matches
                    if str(item[1].get('repo_id') or '').strip().lower() == repo.lower()
                ),
                incomplete_matches[0],
            )
            resume_job_id, prior = preferred[0], dict(preferred[1])
            # A discovered component folder can leave a stale history row with
            # a malformed repo id. Keep one resumable job for this destination.
            for duplicate_id, _duplicate in incomplete_matches:
                if duplicate_id != resume_job_id:
                    _download_jobs.pop(duplicate_id, None)
        for job in _download_jobs.values():
            if (
                str(job.get('status') or '') == 'downloading'
                and _same_download_path(job.get('path'), dest)
            ):
                return {
                    'success': True,
                    'job_id': str(job.get('id') or ''),
                    'path': str(job.get('path') or dest),
                    'kind': 'repo',
                    'already_running': True,
                }

    # Prefer slash-free incomplete ids so UI resume URLs stay valid.
    preferred_incomplete_id = _incomplete_repo_job_id(repo)
    if resume_job_id and resume_job_id != preferred_incomplete_id and resume_job_id.startswith('incomplete::'):
        with _jobs_lock:
            old = _download_jobs.pop(resume_job_id, None)
            if old is not None:
                old['id'] = preferred_incomplete_id
                _download_jobs[preferred_incomplete_id] = old
                resume_job_id = preferred_incomplete_id
                prior = dict(old)

    job_id = resume_job_id or f'{int(time.time())}-{abs(hash(repo + str(dest))) % 1_000_000:06d}'
    seeded_read = int(prior.get('bytes_read') or prior.get('disk_bytes') or 0)
    if seeded_read <= 0 and dest.is_dir():
        seeded_read = _directory_download_bytes(dest)
    seeded_total = prior.get('bytes_total')
    expected = _repo_expected_bytes(repo, fallback=int(seeded_total) if seeded_total else None)
    if expected and (not seeded_total or int(seeded_total) < expected):
        seeded_total = expected
    with _jobs_lock:
        _download_jobs[job_id] = {
            'id': job_id,
            'repo_id': repo,
            'filename': '',
            'status': 'downloading',
            'progress': round((seeded_read / int(seeded_total)) * 100, 1) if seeded_total and seeded_read else None,
            'bytes_read': seeded_read or 0,
            'bytes_total': int(seeded_total) if seeded_total else None,
            'disk_bytes': seeded_read or None,
            'speed_bps': 0.0,
            'eta_seconds': None,
            'path': str(dest),
            'library_id': (library_id or '') if not dest_path else '',
            'started_at': time.time(),
            'finished_at': None,
            'post_action': None,
            'kind': 'repo',
            'resumable': True,
            'incomplete': False,
            'error': None,
            'shard_present': prior.get('shard_present'),
            'shard_total': prior.get('shard_total'),
            'detail': 'Starting repository download…',
        }
    try:
        _save_pending_downloads()
    except OSError:
        pass
    thread = threading.Thread(target=_repo_download_worker, args=(job_id, repo, dest), daemon=True)
    thread.start()
    return {
        'success': True,
        'job_id': job_id,
        'path': str(dest),
        'library_id': (library_id or '') if not dest_path else '',
        'kind': 'repo',
    }


def repair_stale_download_jobs(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Re-open finished download rows that still have an incomplete .part file on disk."""
    config = cfg or load_config()
    _ensure_download_history_loaded()
    repaired: list[str] = []
    with _jobs_lock:
        rows = list(_download_jobs.items())
    for job_id, job in rows:
        if str(job.get('status') or '') not in {'done', 'error', 'incomplete'}:
            continue
        path_text = str(job.get('path') or '').strip()
        if not path_text:
            continue
        try:
            dest = Path(path_text).expanduser().resolve()
        except OSError:
            continue
        if not _is_under_allowed_model_root(dest, config):
            continue
        inspect = _inspect_download_files(dest, total=int(job.get('bytes_total') or 0) or None)
        if inspect.get('complete'):
            if inspect.get('needs_finalize') and dest.with_suffix(dest.suffix + '.part').is_file():
                with _jobs_lock:
                    live = _download_jobs.get(job_id)
                    if not live:
                        continue
                    live['status'] = 'downloading'
                    live['finished_at'] = None
                    live['error'] = None
                    live['bytes_read'] = int(inspect.get('disk_bytes') or 0)
                repaired.append(job_id)
            continue
        if not inspect.get('part_exists'):
            continue
        disk_bytes = int(inspect.get('disk_bytes') or 0)
        with _jobs_lock:
            live = _download_jobs.get(job_id)
            if not live:
                continue
            live['status'] = 'downloading'
            live['finished_at'] = None
            live['error'] = None
            live['bytes_read'] = disk_bytes
            total = int(live.get('bytes_total') or 0)
            live['progress'] = round(disk_bytes / total * 100, 1) if total > 0 and disk_bytes > 0 else None
        repaired.append(job_id)
    for job_id in repaired:
        with _jobs_lock:
            job = _download_jobs.get(job_id)
            if not job:
                continue
            repo = str(job.get('repo_id') or '').strip()
            name = str(job.get('filename') or '').strip()
            path_text = str(job.get('path') or '').strip()
        if not repo or not name or not path_text:
            continue
        try:
            dest = Path(path_text).expanduser().resolve()
        except OSError:
            continue
        thread = threading.Thread(
            target=_download_worker,
            args=(job_id, repo, name, dest),
            kwargs={'resume': True},
            daemon=True,
        )
        thread.start()
    if repaired:
        try:
            _save_pending_downloads()
            _save_download_history()
        except OSError:
            pass
    return {'success': True, 'repaired': repaired, 'count': len(repaired)}


def resume_interrupted_downloads(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Restart Hugging Face downloads that were active when the server last stopped."""
    config = cfg or load_config()
    _ensure_download_history_loaded()
    pending = _load_pending_downloads()
    resumed: list[str] = []
    skipped: list[str] = []
    for row in pending:
        job_id = str(row.get('id') or '').strip()
        repo = str(row.get('repo_id') or '').strip()
        name = str(row.get('filename') or '').strip()
        path_text = str(row.get('path') or '').strip()
        kind = str(row.get('kind') or '').strip().lower()
        if not job_id or not repo or not path_text:
            skipped.append(job_id or 'invalid')
            continue
        try:
            dest = Path(path_text).expanduser().resolve()
        except OSError:
            skipped.append(job_id)
            continue
        if not _is_under_allowed_model_root(dest, config):
            skipped.append(job_id)
            continue

        # Full-repo / shard-folder downloads (no single filename).
        if kind in {'repo', 'repo-complete'} or (dest.is_dir() and not name):
            with _jobs_lock:
                already = any(
                    str(job.get('status') or '') == 'downloading'
                    and str(job.get('repo_id') or '').strip().lower() == repo.lower()
                    for job in _download_jobs.values()
                )
            if already:
                skipped.append(job_id)
                continue
            result = start_repo_download(
                repo,
                dest_path=str(dest),
                library_id=str(row.get('library_id') or '') or None,
                cfg=config,
                allow_incomplete_resume=True,
            )
            if result.get('success'):
                resumed.append(str(result.get('job_id') or job_id))
            else:
                skipped.append(job_id)
            continue

        if not name:
            skipped.append(job_id)
            continue
        if dest.is_file() and _inspect_download_files(dest, total=int(row.get('bytes_total') or 0) or None).get('complete'):
            with _jobs_lock:
                _download_jobs[job_id] = {
                    **row,
                    'status': 'done',
                    'progress': 100.0,
                    'path': str(dest),
                    'finished_at': time.time(),
                }
            _remove_pending_job(job_id)
            skipped.append(job_id)
            continue
        with _jobs_lock:
            already = any(
                str(job.get('status') or '') == 'downloading'
                and str(job.get('repo_id') or '') == repo
                and str(job.get('filename') or '') == name
                for job in _download_jobs.values()
            )
            if already:
                skipped.append(job_id)
                continue
            restored = dict(row)
            restored['status'] = 'downloading'
            restored['speed_bps'] = 0.0
            restored['eta_seconds'] = None
            restored['finished_at'] = None
            restored['error'] = None
            _download_jobs[job_id] = restored
        thread = threading.Thread(
            target=_download_worker,
            args=(job_id, repo, name, dest),
            kwargs={'resume': True},
            daemon=True,
        )
        thread.start()
        resumed.append(job_id)
    if not pending:
        _clear_pending_downloads()
    repair = repair_stale_download_jobs(cfg=config)
    orphans = _resume_orphaned_repo_downloads(cfg=config)
    resumed.extend(orphans)
    return {
        'success': True,
        'resumed': resumed,
        'skipped': skipped,
        'count': len(resumed),
        'repaired': repair.get('repaired') or [],
        'repaired_count': repair.get('count') or 0,
    }


def _repo_cache_has_partials(dest: Path) -> bool:
    """True when an interrupted HF snapshot left ``.incomplete`` blobs behind."""
    cache = dest / '.cache' / 'huggingface'
    if not cache.is_dir():
        return False
    try:
        return any(path.is_file() for path in cache.rglob('*.incomplete'))
    except OSError:
        return False


def _resume_orphaned_repo_downloads(cfg: dict[str, Any] | None = None) -> list[str]:
    """Continue repo downloads that a restart interrupted (no pending entry).

    A folder is only resumed when it still holds Hugging Face ``.incomplete``
    blobs, i.e. a download was genuinely cut off mid-flight.  Folders the user
    abandoned are listed as resumable instead of being fetched automatically.
    """
    config = cfg or load_config()
    resumed: list[str] = []
    try:
        discovered = _discover_incomplete_repo_jobs(config)
    except Exception as exc:  # never block startup on a discovery failure
        logger.warning('incomplete repo discovery failed: %s', exc)
        return resumed
    for row in discovered:
        path_text = str(row.get('path') or '').strip()
        repo = str(row.get('repo_id') or '').strip()
        if not path_text or not repo:
            continue
        try:
            dest = Path(path_text).expanduser().resolve()
        except OSError:
            continue
        if not _is_under_allowed_model_root(dest, config):
            continue
        if not _repo_cache_has_partials(dest):
            continue
        with _jobs_lock:
            already = any(
                str(job.get('status') or '') == 'downloading'
                and _same_download_path(job.get('path'), dest)
                for job in _download_jobs.values()
            )
        if already:
            continue
        result = start_repo_download(
            repo,
            dest_path=str(dest),
            cfg=config,
            allow_incomplete_resume=True,
        )
        if result.get('success'):
            resumed.append(str(result.get('job_id') or ''))
            logger.info('auto-resumed interrupted repo download %s -> %s', repo, dest)
    return resumed


def get_download_job(job_id: str) -> dict[str, Any]:
    _ensure_download_history_loaded()
    with _jobs_lock:
        job = _download_jobs.get(str(job_id or '').strip())
        if not job:
            return {'success': False, 'error': 'unknown job'}
        return {'success': True, 'job': _public_download_job(job)}


def _is_console_download_job(job: dict[str, Any]) -> bool:
    """True when DFlash Console started the download (HF job), not a disk scan."""
    if str(job.get('origin') or '').strip().lower() == 'disk':
        return False
    if str(job.get('kind') or '').strip().lower() == 'disk':
        return False
    job_id = str(job.get('id') or '').strip()
    if job_id.startswith('disk-'):
        return False
    return True


def _is_nested_component_copy(path: Path) -> bool:
    """True for accidental nests such as ``text_encoder/text_encoder``."""
    try:
        target = Path(path).expanduser().resolve()
    except OSError:
        return False
    if not target.is_dir():
        return False
    parent = target.parent
    if parent.name.lower() != target.name.lower():
        return False
    try:
        return (parent / 'model_index.json').is_file() or (parent.parent / 'model_index.json').is_file()
    except OSError:
        return False


def _drop_nested_component_jobs() -> None:
    """Remove incomplete rows that only point at a nested component copy."""
    dropped = False
    with _jobs_lock:
        for job_id, job in list(_download_jobs.items()):
            if str(job.get('status') or '') != 'incomplete':
                continue
            path_text = str(job.get('path') or '').strip()
            if not path_text or not _is_nested_component_copy(Path(path_text)):
                continue
            _download_jobs.pop(job_id, None)
            _cleared_ids.add(job_id)
            dropped = True
    if not dropped:
        return
    try:
        _save_download_history()
    except OSError:
        pass


def _discovery_roots(config: dict[str, Any]) -> list[tuple[Path, str, Any, str]]:
    """Model roots used to find shard folders (tests pin this to a temp dir)."""
    if _discover_roots_override is not None:
        return [(Path(root), 'override', None, 'override') for root in _discover_roots_override]
    from core.model_paths import disk_scan_roots

    return disk_scan_roots(config)


def _discover_incomplete_repo_jobs(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Find local HF folders with missing weight shards and expose them as resumable jobs."""
    config = cfg or load_config()
    from core.local_models import (
        _bytes_to_size_gb,
        _catalog_repo_size_gb,
        _path_model_display_name,
        _weight_shard_status,
    )

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root, _source, _preset, _label in _discovery_roots(config):
        try:
            if not root.is_dir():
                continue
            # Any shard prefix counts: model-…, pytorch_model-…,
            # diffusion_pytorch_model-… (diffusers pipelines).
            shard_files = [
                path
                for pattern in ('*-of-*.safetensors', '*-of-*.bin')
                for path in root.rglob(pattern)
            ]
        except OSError:
            continue
        parents = {path.parent for path in shard_files if path.is_file()}
        for parent in parents:
            key = str(parent).lower()
            if key in seen:
                continue
            seen.add(key)
            status = _weight_shard_status(parent)
            if not status.get('incomplete'):
                continue
            # A failed resume can leave text_encoder/text_encoder/. That nest is
            # not a second model.
            if _is_nested_component_copy(parent):
                continue
            display, publisher = _path_model_display_name(parent)
            repo_id = f'{publisher}/{display}' if publisher and display else display
            if '/' not in str(repo_id):
                continue
            present = int(status.get('shard_present') or 0)
            total = int(status.get('shard_total') or 0)
            disk_bytes = 0
            try:
                disk_bytes = sum(
                    int(Path(item).stat().st_size)
                    for item in status.get('shard_files') or []
                    if Path(item).is_file()
                )
            except OSError:
                disk_bytes = 0
            expected_bytes = _repo_expected_bytes(repo_id)
            if expected_bytes is None and present > 0 and total > present and disk_bytes > 0:
                expected_bytes = int(disk_bytes * (total / present))
            expected_gb = round(expected_bytes / (1024 ** 3), 2) if expected_bytes else None
            job_id = _incomplete_repo_job_id(repo_id)
            found.append({
                'id': job_id,
                'repo_id': repo_id,
                'filename': '',
                'status': 'incomplete',
                'progress': round((present / total) * 100, 1) if total else None,
                'bytes_read': disk_bytes or None,
                'bytes_total': expected_bytes,
                'disk_bytes': disk_bytes or None,
                'speed_bps': 0.0,
                'eta_seconds': None,
                'path': str(parent),
                'library_id': '',
                'started_at': parent.stat().st_mtime if parent.exists() else time.time(),
                'finished_at': None,
                'post_action': None,
                'kind': 'repo',
                'incomplete': True,
                'resumable': True,
                'shard_present': present,
                'shard_total': total,
                'error': f'Incomplete model: {present}/{total} weight shards on disk',
                'size_gb': _bytes_to_size_gb(disk_bytes),
                'expected_size_gb': expected_gb,
            })
    return found


def _merge_incomplete_repo_jobs(cfg: dict[str, Any] | None = None, *, force: bool = False) -> None:
    """Persist discovered incomplete shard folders into the download job table."""
    global _incomplete_scan_at
    now = time.time()
    if not force and _incomplete_scan_at and now - _incomplete_scan_at < 300.0:
        return
    with _incomplete_scan_lock:
        if not force and _incomplete_scan_at and time.time() - _incomplete_scan_at < 300.0:
            return
        _incomplete_scan_at = time.time()
    _drop_nested_component_jobs()
    discovered = _discover_incomplete_repo_jobs(cfg)
    if not discovered:
        return
    with _jobs_lock:
        active_repos = {
            str(job.get('repo_id') or '').strip().lower()
            for job in _download_jobs.values()
            if str(job.get('status') or '') == 'downloading'
        }
        for row in discovered:
            repo = str(row.get('repo_id') or '').strip().lower()
            if not repo:
                continue
            job_id = str(row.get('id') or '')
            row_path = row.get('path')
            existing_same_id = _download_jobs.get(job_id)
            if (
                existing_same_id
                and str(existing_same_id.get('status') or '') in {'incomplete', 'error'}
                and any(
                    str(candidate.get('status') or '') == 'downloading'
                    and candidate_id != job_id
                    and _same_download_path(candidate.get('path'), row_path)
                    for candidate_id, candidate in _download_jobs.items()
                )
            ):
                _download_jobs.pop(job_id, None)
                continue
            for legacy_id, old in list(_download_jobs.items()):
                if legacy_id == job_id or not _same_download_path(old.get('path'), row_path):
                    continue
                if str(old.get('status') or '') not in {'incomplete', 'error'}:
                    continue
                active_same_path = any(
                    str(candidate.get('status') or '') == 'downloading'
                    and _same_download_path(candidate.get('path'), row_path)
                    for candidate_id, candidate in _download_jobs.items()
                    if candidate_id != legacy_id
                )
                if active_same_path:
                    _download_jobs.pop(legacy_id, None)
                    continue
                if job_id not in _download_jobs:
                    migrated = dict(old)
                    migrated.update({
                        'id': job_id,
                        'repo_id': row.get('repo_id'),
                        'path': row_path,
                    })
                    _download_jobs.pop(legacy_id, None)
                    _download_jobs[job_id] = migrated
            # Migrate legacy slash-containing incomplete ids.
            for legacy_id in _incomplete_repo_job_id_candidates(job_id=job_id, repo_id=repo):
                if legacy_id == job_id:
                    continue
                old = _download_jobs.get(legacy_id)
                if old and str(old.get('status') or '') == 'incomplete':
                    migrated = dict(old)
                    migrated['id'] = job_id
                    _download_jobs.pop(legacy_id, None)
                    _download_jobs[job_id] = migrated
                    break
            existing = _download_jobs.get(job_id)
            if repo in active_repos and not (existing and str(existing.get('status') or '') == 'downloading'):
                continue
            if existing and str(existing.get('status') or '') == 'downloading':
                continue
            # Keep user-dismissed incomplete jobs out of the queue.
            cleared_hit = any(cid in _cleared_ids for cid in _incomplete_repo_job_id_candidates(job_id=job_id, repo_id=repo))
            if cleared_hit and not (existing and str(existing.get('status') or '') == 'incomplete'):
                continue
            if existing and str(existing.get('status') or '') == 'incomplete':
                existing.update({
                    'bytes_read': row.get('bytes_read'),
                    'bytes_total': row.get('bytes_total'),
                    'disk_bytes': row.get('disk_bytes'),
                    'progress': row.get('progress'),
                    'shard_present': row.get('shard_present'),
                    'shard_total': row.get('shard_total'),
                    'error': row.get('error'),
                    'path': row.get('path'),
                    'resumable': True,
                    'incomplete': True,
                })
                continue
            if existing and str(existing.get('status') or '') not in {'error', 'done'}:
                continue
            _download_jobs[job_id] = dict(row)
            _cleared_ids.discard(job_id)


def resume_download_job(job_id: str, *, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resume an incomplete or failed download."""
    _ensure_download_history_loaded()
    _merge_incomplete_repo_jobs(cfg)
    key = str(job_id or '').strip()
    if not key:
        return {'success': False, 'error': 'job_id is required'}
    with _jobs_lock:
        job = {}
        resolved_key = ''
        for candidate in _incomplete_repo_job_id_candidates(job_id=key):
            found = _download_jobs.get(candidate)
            if found:
                job = dict(found)
                resolved_key = candidate
                break
        if not job:
            # Also allow resume by exact id for normal file downloads.
            found = _download_jobs.get(key)
            if found:
                job = dict(found)
                resolved_key = key
    if not job:
        return {'success': False, 'error': 'unknown job'}
    key = resolved_key or key
    status = str(job.get('status') or '')
    if status == 'downloading':
        return {'success': True, 'job_id': key, 'already_running': True, 'path': job.get('path')}
    if status not in {'incomplete', 'error'}:
        return {'success': False, 'error': f'cannot resume job with status {status or "unknown"}'}

    repo = str(job.get('repo_id') or '').strip()
    path_text = str(job.get('path') or '').strip()
    kind = str(job.get('kind') or '').strip().lower()
    filename = str(job.get('filename') or '').strip()

    # Prefer full-repo resume for incomplete shard folders.
    if kind == 'repo' or (path_text and Path(path_text).is_dir()) or (filename.lower().endswith('.safetensors') and '-of-' in filename.lower()):
        dest = path_text
        if dest and Path(dest).is_file():
            dest = str(Path(dest).parent)
        if not repo:
            return {'success': False, 'error': 'repo_id missing for incomplete download'}
        return start_repo_download(
            repo,
            dest_path=dest or None,
            library_id=str(job.get('library_id') or '') or None,
            cfg=cfg,
            allow_incomplete_resume=True,
        )

    if not repo or not filename:
        return {'success': False, 'error': 'repo_id and filename required to resume file download'}
    return start_download(
        repo,
        filename,
        library_id=str(job.get('library_id') or '') or None,
        dest_path=path_text or None,
        cfg=cfg,
    )


def _path_inside(path: str, folder: str) -> bool:
    left = str(path or '').replace('\\', '/').rstrip('/').lower()
    right = str(folder or '').replace('\\', '/').rstrip('/').lower()
    if not left or not right:
        return False
    return left == right or left.startswith(right + '/')


def _drop_superseded_file_rows(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hide single-file rows covered by an active whole-repository download.

    The old per-shard job finishes one file and shows "Complete" while the
    repository is still missing files — misleading in Last downloads.
    """
    folders = [
        str(job.get('path') or '')
        for job in jobs
        if str(job.get('kind') or '').strip().lower() in {'repo', 'repo-complete'}
        and str(job.get('status') or '') in {'downloading', 'incomplete'}
        and str(job.get('path') or '').strip()
    ]
    if not folders:
        return jobs
    kept: list[dict[str, Any]] = []
    for job in jobs:
        kind = str(job.get('kind') or '').strip().lower()
        if (
            str(job.get('status') or '') == 'done'
            and kind not in {'repo', 'repo-complete', 'disk'}
            and any(_path_inside(str(job.get('path') or ''), folder) for folder in folders)
        ):
            continue
        kept.append(job)
    return kept


def list_download_jobs(
    *,
    active_only: bool = False,
    discover: bool = False,
    console_only: bool = True,
    fast: bool = False,
) -> dict[str, Any]:
    _ensure_download_history_loaded()
    if not fast and not console_only:
        _merge_disk_download_history(force=discover)
    # Active download views must include resumable shard jobs as well; callers
    # that only want a passive history still avoid the disk scan.
    if not fast and discover:
        _merge_incomplete_repo_jobs(force=True)
    with _jobs_lock:
        raw_jobs = [dict(job) for job in _download_jobs.values()]
    jobs = [_enrich_download_job(job) for job in raw_jobs]
    if console_only:
        jobs = [job for job in jobs if _is_console_download_job(job)]
    jobs = _drop_superseded_file_rows(jobs)
    if active_only:
        jobs = [
            job for job in jobs
            if str(job.get('status') or '') in {'downloading', 'incomplete'}
        ]
    jobs.sort(
        key=lambda row: float(row.get('finished_at') or row.get('started_at') or 0),
        reverse=True,
    )
    active_count = sum(
        1 for job in jobs
        if str(job.get('status') or '') in {'downloading', 'incomplete'}
    )
    return {
        'success': True,
        'jobs': jobs,
        'count': len(jobs),
        'active_count': active_count,
    }


def clear_download_job(job_id: str) -> dict[str, Any]:
    _ensure_download_history_loaded()
    key = str(job_id or '').strip()
    if not key:
        return {'success': False, 'error': 'job_id is required'}
    with _jobs_lock:
        job = _download_jobs.get(key)
        if not job:
            return {'success': False, 'error': 'unknown job'}
        if str(job.get('status') or '') == 'downloading':
            return {'success': False, 'error': 'cannot clear an active download'}
        _cleared_ids.add(key)
        del _download_jobs[key]
    try:
        _save_download_history()
    except OSError as exc:
        return {'success': False, 'error': str(exc)}
    return {'success': True, 'cleared': key}


def clear_download_history() -> dict[str, Any]:
    _ensure_download_history_loaded()
    cleared = 0
    with _jobs_lock:
        stale = [
            key
            for key, job in _download_jobs.items()
            if str(job.get('status') or '') != 'downloading'
        ]
        for key in stale:
            _cleared_ids.add(key)
            del _download_jobs[key]
        cleared = len(stale)
    try:
        _save_download_history()
    except OSError as exc:
        return {'success': False, 'error': str(exc)}
    return {'success': True, 'cleared': cleared}


def save_pending_downloads() -> None:
    """Persist in-progress downloads so they can resume after a server restart."""
    _save_pending_downloads()
