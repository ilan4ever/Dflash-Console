"""faster-whisper (CTranslate2) STT runtime adapter (server mode).

Wraps a long-lived Python worker (``runtimes/faster-whisper/server.py``) that
loads faster-whisper models — **model directories** containing ``model.bin``
(a CTranslate2 snapshot) — and serves a minimal loopback HTTP API. The Console
adapter proxies the OpenAI-shaped ``POST /v1/audio/transcriptions`` onto the
worker's ``/transcribe`` endpoint, exactly like the whisper.cpp adapter.

The worker runs under a dedicated venv (``runtimes/faster-whisper/venv``)
built with a Python version that ships ``ctranslate2`` wheels; if that venv is
missing the adapter falls back to the Console's own interpreter when
``faster_whisper`` is importable there.

Process identity: ``runtimes/faster-whisper/server.py`` appears in the worker
command line, so ``managed_process_identity`` / ``server.ps1`` can adopt, stop,
and clean up orphaned workers without mistaking a foreign python process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from core.config import ROOT, suggest_runtime_port
from core.platform_paths import venv_cuda_lib_env, venv_python
from core.runtimes.base import EXECUTION_MODE_SERVER, MODALITY_SPEECH_TO_TEXT, RUNTIME_FASTER_WHISPER

FW_BUNDLE = ROOT / 'runtimes' / 'faster-whisper'
FW_SERVER = FW_BUNDLE / 'server.py'
FW_VENV_PY = venv_python(FW_BUNDLE / 'venv')
FW_MANIFEST = FW_BUNDLE / 'manifest.json'

LOG_DIR = ROOT / 'logs' / 'runtimes'
FW_LOG = LOG_DIR / 'faster-whisper.log'

# Identity token: a path-segment substring in the command line of our worker.
FW_PROCESS_TOKEN = f'runtimes{os.sep}faster-whisper{os.sep}server.py'

# Default STT inference/load settings. ``device``/``compute_type`` default to
# auto so faster-whisper picks GPU (float16) when a CUDA device is present.
_DEFAULT_SETTINGS: dict[str, Any] = {
    'device': 'auto',
    'compute_type': 'auto',
    'language': '',
    'task': 'transcribe',
    'beam_size': 5,
    'vad_filter': True,
    'temperature': 0.0,
    'cpu_threads': 0,
    'num_workers': 0,
}

_STATE_LOCK = threading.Lock()
_PROFILE: dict[str, Any] = {}
_PROCESS: subprocess.Popen | None = None
_ACTIVE_MODEL = ''
_DEVICE = ''
_COMPUTE_TYPE = ''
_PORT = 0
_HOST = '127.0.0.1'


def _log_line(text: str) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with FW_LOG.open('a', encoding='utf-8') as handle:
            handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")
    except OSError:
        pass


def _tcp_open(host: str, port: int, *, timeout: float = 1.0) -> bool:
    import socket

    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _is_our_worker(host: str, port: int, *, timeout: float = 1.0) -> bool:
    """True when ``host:port`` answers /health as the faster-whisper worker."""
    try:
        with urllib.request.urlopen(f'http://{host}:{int(port)}/health', timeout=timeout) as resp:
            return 'DFlashFasterWhisper' in str(resp.headers.get('Server') or '')
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def is_faster_whisper_dir(path: str | Path) -> bool:
    """True when ``path`` is a directory containing a faster-whisper ``model.bin``."""
    try:
        target = Path(str(path)).expanduser().resolve()
    except OSError:
        return False
    if not target.is_dir():
        return False
    if (target / 'model.bin').is_file():
        return True
    # HF snapshot layout: some snapshots keep model.bin at the top level, but
    # also accept a nested models--<org>--<name> snapshot directory directly.
    return False


def _runtime_profile() -> dict[str, Any]:
    """The faster-whisper entry of config.runtimes[] (empty when missing)."""
    try:
        from core.config import load_config

        for entry in load_config().get('runtimes') or []:
            if isinstance(entry, dict) and str(entry.get('runtime_id') or '') == RUNTIME_FASTER_WHISPER:
                return dict(entry)
    except Exception:
        pass
    return {}


def keep_loaded_enabled(profile: dict[str, Any] | None = None) -> bool:
    """``keep_loaded: true`` on the runtime entry: load at start, never auto-unload."""
    entry = _runtime_profile() if profile is None else profile
    return bool(entry.get('keep_loaded'))


def default_model_path(profile: dict[str, Any] | None = None) -> str:
    """Model directory to load when none is loaded.

    ``default_model`` on the runtime entry wins; otherwise base.en under
    ``models/whisper`` (small and fast, enough for phone voice notes).
    """
    entry = _runtime_profile() if profile is None else profile
    candidates: list[Path] = []
    configured = str(entry.get('default_model') or '').strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    whisper_dir = ROOT / 'models' / 'whisper'
    candidates.append(whisper_dir / 'Systran_faster-whisper-base.en')
    try:
        candidates.extend(sorted(p for p in whisper_dir.iterdir() if 'base.en' in p.name.lower()))
    except OSError:
        pass
    for candidate in candidates:
        if is_faster_whisper_dir(candidate):
            return str(candidate.resolve())
    return ''


def _option_headers(options: dict[str, Any] | None) -> dict[str, str]:
    """Per-request STT settings as worker headers (unset values are skipped)."""
    from urllib.parse import quote

    opts = options or {}
    headers: dict[str, str] = {}
    if opts.get('vad_filter') is not None:
        headers['X-Vad-Filter'] = 'true' if opts['vad_filter'] else 'false'
    if opts.get('beam_size') is not None:
        headers['X-Beam-Size'] = str(int(opts['beam_size']))
    if opts.get('temperature') is not None:
        headers['X-Temperature'] = str(float(opts['temperature']))
    prompt = str(opts.get('prompt') or '').strip()
    if prompt:
        # Headers are latin-1 only; quote so Hebrew prompts survive.
        headers['X-Prompt'] = quote(prompt[:800])
    return headers


class FasterWhisperRuntimeAdapter:
    runtime_id = RUNTIME_FASTER_WHISPER
    modalities = (MODALITY_SPEECH_TO_TEXT,)
    execution_mode = EXECUTION_MODE_SERVER
    process_identity_tokens = (FW_PROCESS_TOKEN,)

    # -- install / health ---------------------------------------------------

    @staticmethod
    def is_installed() -> bool:
        if FW_SERVER.is_file() and FW_VENV_PY.is_file():
            return True
        # Fallback: the Console's own interpreter may already have faster_whisper.
        try:
            import faster_whisper  # noqa: F401
            return True
        except Exception:
            return False

    def python(self) -> str:
        """The interpreter used to run the worker (dedicated venv preferred)."""
        if FW_VENV_PY.is_file():
            return str(FW_VENV_PY)
        return sys.executable

    def health(self) -> dict[str, Any]:
        with _STATE_LOCK:
            running = _PROCESS is not None and _PROCESS.poll() is None
            port = _PORT
            model = _ACTIVE_MODEL
            device = _DEVICE
            compute_type = _COMPUTE_TYPE
            pid = _PROCESS.pid if running and _PROCESS is not None else 0
        profile = _runtime_profile()
        return {
            'ok': True,
            'runtime_id': self.runtime_id,
            'installed': self.is_installed(),
            'execution_mode': self.execution_mode,
            'running': running,
            'port': port,
            'active_model': model,
            'device': device,
            'compute_type': compute_type,
            'pid': pid,
            'keep_loaded': keep_loaded_enabled(profile),
            'default_model': default_model_path(profile),
            'bundle': str(FW_BUNDLE),
            'python': self.python(),
            'worker': str(FW_SERVER),
        }

    def start(self, profile: dict[str, Any]) -> dict[str, Any]:
        with _STATE_LOCK:
            _PROFILE.clear()
            _PROFILE.update(dict(profile or {}))
        if not self.is_installed():
            return {
                'success': False,
                'error': 'faster-whisper runtime is not installed under runtimes/faster-whisper/ (venv with faster-whisper missing)',
            }
        if not FW_SERVER.is_file():
            return {'success': False, 'error': 'faster-whisper worker script missing under runtimes/faster-whisper/server.py'}
        self._ensure_worker()
        self.write_manifest()
        _log_line('faster-whisper adapter started (server mode)')
        return {'success': True, 'started': True, 'runtime_id': self.runtime_id}

    def stop(self) -> dict[str, Any]:
        self._terminate()
        _log_line('faster-whisper adapter stopped')
        return {'success': True, 'stopped': True, 'runtime_id': self.runtime_id}

    def load(self, model: dict[str, Any]) -> dict[str, Any]:
        global _ACTIVE_MODEL, _DEVICE, _COMPUTE_TYPE
        model_path = str((model or {}).get('path') or '').strip()
        if not model_path:
            return {'success': False, 'error': 'model path is required to load a faster-whisper model'}
        path_obj = Path(model_path).expanduser().resolve()
        if path_obj.is_file() and path_obj.suffix.lower() == '.gguf':
            return {
                'success': False,
                'error': 'this is a GGUF model — use the whisper.cpp (STT) runtime instead of faster-whisper',
            }
        if not path_obj.is_dir():
            return {'success': False, 'error': f'faster-whisper model must be a directory, not found: {model_path}'}
        if not (path_obj / 'model.bin').is_file():
            return {'success': False, 'error': f'model.bin not found in faster-whisper model directory: {model_path}'}
        worker = self._ensure_worker()
        if not worker.get('success'):
            return worker
        with _STATE_LOCK:
            port = _PORT
        if port <= 0:
            return {'success': False, 'error': 'faster-whisper worker is not running'}

        # When loaded through /api/models/load the adapter's start() was never
        # called with the config profile, so pull the persisted runtime profile
        # (device policy + STT settings) from config.runtimes[].
        with _STATE_LOCK:
            profile = dict(_PROFILE)
        if not profile:
            try:
                from core.config import ensure_runtime_entry, load_config
                entry = ensure_runtime_entry(self.runtime_id, label='Faster-Whisper STT', cfg=load_config())
                if isinstance(entry, dict):
                    with _STATE_LOCK:
                        _PROFILE.clear()
                        _PROFILE.update(entry)
                    profile = dict(entry)
            except Exception:
                pass

        settings = dict(_DEFAULT_SETTINGS)
        load_settings = (model or {}).get('load_settings') or {}
        if isinstance(load_settings, dict):
            for key, value in load_settings.items():
                if key in _DEFAULT_SETTINGS and value is not None:
                    settings[key] = value
        # The runtime profile (config runtimes[]) carries persisted STT settings.
        for key in _DEFAULT_SETTINGS:
            if key in ('device',):
                continue
            if key in profile and profile[key] is not None and profile[key] != '':
                settings[key] = profile[key]
        # device_policy on the runtime profile maps to the faster-whisper device.
        policy = str(profile.get('device_policy') or 'auto').strip().lower()
        requested_gpu = str((model or {}).get('gpu_device') or '').strip().lower()
        device_index = None
        if requested_gpu not in ('', 'auto', 'automatic', 'default'):
            settings['device'] = 'cuda'
            device_index = int(requested_gpu)
        elif settings.get('device') in ('auto', '', None):
            settings['device'] = {'gpu': 'cuda', 'cpu': 'cpu'}.get(policy, 'auto')
        if settings.get('compute_type') in ('auto', '', None):
            if settings['device'] == 'cuda':
                settings['compute_type'] = 'float16'
            elif settings['device'] == 'cpu':
                settings['compute_type'] = 'int8'

        payload = dict(settings)
        payload['model_dir'] = str(path_obj)
        if device_index is not None:
            payload['device_index'] = device_index
        result = self._request('POST', '/load', payload)
        if not result.get('success'):
            return {'success': False, 'error': result.get('error') or 'faster-whisper load failed'}
        with _STATE_LOCK:
            _ACTIVE_MODEL = str(path_obj)
            _DEVICE = str(result.get('device') or settings.get('device') or '')
            _COMPUTE_TYPE = str(result.get('compute_type') or settings.get('compute_type') or '')
        _log_line(f'faster-whisper model loaded: {path_obj.name} (device={_DEVICE} compute_type={_COMPUTE_TYPE})')
        return {
            'success': True,
            'loaded': True,
            'runtime_id': self.runtime_id,
            'model': str(path_obj),
            'device': _DEVICE,
            'compute_type': _COMPUTE_TYPE,
            'port': port,
            'host': _HOST,
            'api_url': f'http://{_HOST}:{port}',
        }

    def ensure_default_loaded(self, reason: str = '') -> dict[str, Any]:
        """Load the default model unless a model is already up (keep-loaded / on demand)."""
        with _STATE_LOCK:
            running = _PROCESS is not None and _PROCESS.poll() is None
            ready = running and _PORT > 0 and bool(_ACTIVE_MODEL)
            model = _ACTIVE_MODEL
        if ready:
            return {'success': True, 'already_loaded': True, 'model': model}
        path = default_model_path()
        if not path:
            return {'success': False, 'error': 'no faster-whisper model found to load (set default_model on the runtime)'}
        _log_line(f'loading default model {Path(path).name} ({reason or "on demand"})')
        return self.load({'path': path})

    def unload(self, force: bool = False) -> dict[str, Any]:
        global _ACTIVE_MODEL, _DEVICE, _COMPUTE_TYPE
        if not force and keep_loaded_enabled():
            _log_line('unload refused: faster-whisper is set to stay loaded (keep_loaded)')
            return {
                'success': False,
                'kept_loaded': True,
                'runtime_id': self.runtime_id,
                'error': 'faster-whisper is set to stay loaded (keep_loaded); unload with force=true',
            }
        self._request('POST', '/unload', {})
        with _STATE_LOCK:
            _ACTIVE_MODEL = ''
            _DEVICE = ''
            _COMPUTE_TYPE = ''
        self._terminate()
        _log_line('faster-whisper model unloaded; worker stopped')
        return {'success': True, 'unloaded': True, 'runtime_id': self.runtime_id}

    def openai_routes(self) -> list[str]:
        return ['/v1/audio/transcriptions']

    # -- worker lifecycle ---------------------------------------------------

    def _ensure_worker(self) -> dict[str, Any]:
        """Start the worker if it is not already running; returns success."""
        with _STATE_LOCK:
            running = _PROCESS is not None and _PROCESS.poll() is None
            port = _PORT
        if running and port > 0:
            return {'success': True, 'port': port}
        return self._start_server()

    def _start_server(self, attempt: int = 1) -> dict[str, Any]:
        global _PROCESS, _PORT
        self._terminate()
        if not self.is_installed():
            return {'success': False, 'error': 'faster-whisper runtime is not installed'}
        port = int(_PROFILE.get('port') or 0) if attempt == 1 else 0
        if port <= 0:
            port = suggest_runtime_port()
        host = '127.0.0.1'
        python = self.python()
        cmd = [python, str(FW_SERVER), '--host', host, '--port', str(port)]
        popen_kwargs: dict[str, Any] = {'cwd': str(FW_BUNDLE)}
        if sys.platform == 'win32':
            popen_kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        else:
            # _terminate() stops it with os.killpg(pid): that needs its own process group.
            popen_kwargs['start_new_session'] = True
            # CTranslate2 dlopens cuBLAS/cuDNN; on Linux they come from the venv's
            # nvidia-* pip wheels, which the loader only finds via LD_LIBRARY_PATH.
            env = venv_cuda_lib_env(FW_BUNDLE / 'venv')
            if env is not None:
                popen_kwargs['env'] = env
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_file = FW_LOG.open('a', encoding='utf-8')
        popen_kwargs['stdout'] = log_file
        popen_kwargs['stderr'] = subprocess.STDOUT
        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            log_file.close()
            return {'success': False, 'error': f'could not start faster-whisper worker: {exc}'}
        log_file.close()

        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            # The port must answer as *our* worker: at Console start another
            # runtime (transformers) can pick the same free port a moment
            # earlier; then our worker fails to bind and exits.
            if proc.poll() is None and _is_our_worker(host, port):
                with _STATE_LOCK:
                    _PROCESS = proc
                    _PORT = port
                _log_line(f'faster-whisper worker up on {host}:{port}')
                return {'success': True, 'port': port}
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        try:
            proc.kill()
        except OSError:
            pass
        _log_line(f'faster-whisper worker failed to become ready (port {port})')
        if attempt < 3:
            # Port taken by someone else in the meantime: try the next free one.
            return self._start_server(attempt + 1)
        return {'success': False, 'error': f'faster-whisper worker did not become ready on port {port}'}

    def _terminate(self) -> None:
        global _PROCESS, _PORT
        with _STATE_LOCK:
            proc = _PROCESS
            _PROCESS = None
            _PORT = 0
        if proc is not None and proc.poll() is None:
            try:
                if sys.platform == 'win32':
                    subprocess.run(
                        ['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                        capture_output=True,
                        timeout=10,
                        check=False,
                    )
                else:
                    os.killpg(proc.pid, 15)
                proc.wait(timeout=10)
            except (OSError, subprocess.SubprocessError):
                pass

    # -- HTTP to the worker -------------------------------------------------

    def _request(self, method: str, path: str, payload: Any = None, *, headers: dict[str, str] | None = None, timeout: float = 240.0) -> dict[str, Any]:
        with _STATE_LOCK:
            port = _PORT
        if port <= 0:
            return {'success': False, 'error': 'faster-whisper worker is not running'}
        url = f'http://{_HOST}:{port}{path}'
        data: bytes | None = None
        request_headers: dict[str, str] = dict(headers or {})
        if payload is not None:
            if isinstance(payload, bytes):
                data = payload
                request_headers.setdefault('Content-Type', 'application/octet-stream')
            else:
                data = json.dumps(payload).encode('utf-8')
                request_headers.setdefault('Content-Type', 'application/json')
        req = urllib.request.Request(url, data=data, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')[:400] if exc.fp else str(exc)
            _log_line(f'worker {method} {path} HTTP {exc.code}: {detail}')
            return {'success': False, 'error': f'faster-whisper worker returned HTTP {exc.code}: {detail}'}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            _log_line(f'worker {method} {path} error: {exc}')
            return {'success': False, 'error': f'faster-whisper worker request failed: {exc}'}
        ctype = resp.headers.get('Content-Type', '') if hasattr(resp, 'headers') else ''
        try:
            if 'application/json' in ctype or raw[:1] == b'{':
                decoded = json.loads(raw.decode('utf-8', errors='replace'))
                if isinstance(decoded, dict):
                    return decoded
            return {'success': True, 'text': raw.decode('utf-8', errors='replace')}
        except (ValueError, UnicodeDecodeError):
            return {'success': True, 'text': raw.decode('utf-8', errors='replace')}

    # -- transcribe ---------------------------------------------------------

    def transcribe(
        self,
        audio: bytes,
        *,
        filename: str = 'audio.wav',
        language: str = '',
        response_format: str = 'json',
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Transcribe ``audio``; ``options`` may override per request:
        ``vad_filter`` (bool), ``beam_size`` (int), ``temperature`` (float),
        ``prompt`` (str). Missing keys keep the loaded model's settings."""
        with _STATE_LOCK:
            running = _PROCESS is not None and _PROCESS.poll() is None
            port = _PORT
        if not running or port <= 0 or not _ACTIVE_MODEL:
            # Load the default model on demand instead of failing: phone voice
            # notes must work right after a Console restart.
            loaded = self.ensure_default_loaded('on demand: transcription request')
            if not loaded.get('success'):
                return {
                    'success': False,
                    'error': f"faster-whisper is not running and the default model did not load: {loaded.get('error') or 'unknown error'}",
                }
        if not audio:
            return {'success': False, 'error': 'audio data is required'}
        headers = {'X-Response-Format': response_format or 'json'}
        if language:
            headers['X-Language'] = language
        with _STATE_LOCK:
            task = str(_PROFILE.get('task') or _DEFAULT_SETTINGS['task'])
        if task:
            headers['X-Task'] = task
        headers.update(_option_headers(options))
        result = self._request('POST', '/transcribe', audio, headers=headers)
        if not result.get('success'):
            return result
        text = str(result.get('text') or '')
        _log_line(f'transcribe ok audio_bytes={len(audio)} text_chars={len(text)}')
        return {'success': True, 'text': text}

    # -- manifest -----------------------------------------------------------

    def write_manifest(self) -> Path:
        try:
            payload = {
                'version': 1,
                'runtime_id': self.runtime_id,
                'worker': str(FW_SERVER),
                'python': self.python(),
                'execution_mode': self.execution_mode,
                'generated_by': 'core.runtimes.faster_whisper',
            }
            temporary = FW_MANIFEST.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            temporary.replace(FW_MANIFEST)
        except OSError:
            pass
        return FW_MANIFEST


# Module-level singleton used by the registry.
faster_whisper_adapter = FasterWhisperRuntimeAdapter()
