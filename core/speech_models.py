"""Speech models the Chat page needs: a Whisper model (mic) and a Piper voice (read aloud).

The Chat page asks :func:`status` what is on this PC.  When the recommended
model is missing it offers a download; :func:`start_download` fetches it from
Hugging Face in a background thread (to a ``.part`` file, renamed when
complete) and :func:`status` reports the progress.

Recommended models (the ones OneVoice uses):

- speech to text: faster-whisper ``base.en`` (OneVoice's dictation model:
  small, loads in seconds, runs on the CPU so it never waits for the GPU),
  reused from the Hugging Face cache when present, else saved to
  ``runtimes/faster-whisper/models/``;
- text to speech: Piper ``en_US-amy-medium`` (female voice), saved to
  ``runtimes/piper/voices/`` next to the other voices.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from core.config import ROOT

STT_MODELS_DIR = ROOT / 'runtimes' / 'faster-whisper' / 'models'
STT_RUNTIME = 'faster-whisper'
STT_DIR_NAME = 'faster-whisper-base.en'
PIPER_VOICES_DIR = ROOT / 'runtimes' / 'piper' / 'voices'

_HF = 'https://huggingface.co'

RECOMMENDED: dict[str, dict[str, Any]] = {
    'stt': {
        'id': 'faster-whisper-base.en',
        'label': 'Whisper base.en',
        'note': 'The dictation model OneVoice uses: small and fast, runs on the CPU (English).',
        'size_bytes': 147_769_510,
        'files': [
            (f'{_HF}/Systran/faster-whisper-base.en/resolve/main/{name}', f'{STT_DIR_NAME}/{name}')
            for name in ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt')
        ],
    },
    'tts': {
        'id': 'en_US-amy-medium',
        'label': 'Amy (female, US English)',
        'note': 'Piper voice used by OneVoice. Light: runs on the CPU.',
        'size_bytes': 63_201_294,
        'files': [
            (f'{_HF}/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx', 'en_US-amy-medium.onnx'),
            (f'{_HF}/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx.json', 'en_US-amy-medium.onnx.json'),
        ],
    },
}

_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _target_dir(kind: str) -> Path:
    return STT_MODELS_DIR if kind == 'stt' else PIPER_VOICES_DIR


def recommended_path(kind: str) -> Path:
    if kind == 'stt':
        return STT_MODELS_DIR / STT_DIR_NAME
    return _target_dir(kind) / RECOMMENDED[kind]['files'][0][1]


def _recommended_ready(kind: str) -> bool:
    folder = _target_dir(kind)
    return all((folder / name).is_file() for _url, name in RECOMMENDED[kind]['files'])


def _hf_cache_dirs() -> list[Path]:
    roots: list[Path] = []
    if os.environ.get('HF_HUB_CACHE'):
        roots.append(Path(os.environ['HF_HUB_CACHE']))
    if os.environ.get('HF_HOME'):
        roots.append(Path(os.environ['HF_HOME']) / 'hub')
    roots.append(Path.home() / '.cache' / 'huggingface' / 'hub')
    return [r for r in roots if r.is_dir()]


def stt_models() -> list[dict[str, Any]]:
    """faster-whisper model folders on this PC, base.en first.

    Looks in the Console's own folder and in the Hugging Face cache, where
    OneVoice and other apps keep ``Systran/faster-whisper-*`` models.
    """
    found: list[Path] = []
    if STT_MODELS_DIR.is_dir():
        found += [d for d in sorted(STT_MODELS_DIR.iterdir()) if (d / 'model.bin').is_file()]
    for root in _hf_cache_dirs():
        for repo in sorted(root.glob('models--Systran--faster-whisper-*')):
            found += [d for d in sorted((repo / 'snapshots').glob('*')) if (d / 'model.bin').is_file()]

    def rank(path: Path) -> tuple[int, int, str]:
        text = str(path).lower()
        size = 0 if 'base.en' in text else 1 if 'small.en' in text else 2
        return (size, 0 if STT_MODELS_DIR in path.parents else 1, text)

    seen: set[str] = set()
    rows = []
    for path in sorted(found, key=rank):
        if str(path) in seen:
            continue
        seen.add(str(path))
        name = path.name if STT_MODELS_DIR in path.parents else path.parent.parent.name.replace('models--Systran--', '')
        rows.append({'path': str(path), 'name': name, 'size_bytes': (path / 'model.bin').stat().st_size})
    return rows


def _job(kind: str) -> dict[str, Any] | None:
    with _LOCK:
        job = _JOBS.get(kind)
        return dict(job) if job else None


def status(*, stt_health: dict[str, Any] | None = None,
           voices: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    health = stt_health or {}
    voice_ids = [str(v.get('id') or '') for v in (voices or [])]
    tts_rec = RECOMMENDED['tts']['id']
    return {
        'success': True,
        'stt': {
            'recommended': _public(RECOMMENDED['stt'], ready=_recommended_ready('stt'), path=str(recommended_path('stt'))),
            'models': stt_models(),
            'runtime': STT_RUNTIME,
            'loaded': bool(health.get('running')) and bool(health.get('active_model')),
            'active_model': str(health.get('active_model') or ''),
            'installed': bool(health.get('installed', True)),
            'download': _job('stt'),
        },
        'tts': {
            'recommended': _public(RECOMMENDED['tts'], ready=tts_rec in voice_ids, path=str(recommended_path('tts'))),
            'voices': voice_ids,
            'download': _job('tts'),
        },
    }


def _public(rec: dict[str, Any], *, ready: bool, path: str) -> dict[str, Any]:
    return {
        'id': rec['id'],
        'label': rec['label'],
        'note': rec['note'],
        'size_bytes': rec['size_bytes'],
        'ready': ready,
        'path': path,
    }


def start_download(kind: str) -> dict[str, Any]:
    if kind not in RECOMMENDED:
        return {'success': False, 'error': f'unknown speech model kind: {kind}'}
    if _recommended_ready(kind):
        return {'success': True, 'already_installed': True, 'download': _job(kind)}
    with _LOCK:
        job = _JOBS.get(kind)
        if job and job.get('state') == 'running':
            return {'success': True, 'download': dict(job)}
        job = {
            'state': 'running',
            'label': RECOMMENDED[kind]['label'],
            'done_bytes': 0,
            'total_bytes': int(RECOMMENDED[kind]['size_bytes']),
            'started_at': time.time(),
            'error': '',
        }
        _JOBS[kind] = job
    threading.Thread(target=_download, args=(kind,), daemon=True, name=f'speech-download-{kind}').start()
    return {'success': True, 'download': dict(job)}


def _set(kind: str, **fields: Any) -> None:
    with _LOCK:
        _JOBS.setdefault(kind, {}).update(fields)


def _download(kind: str) -> None:
    folder = _target_dir(kind)
    done_before = 0
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for url, name in RECOMMENDED[kind]['files']:
            final = folder / name
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.is_file():
                done_before += final.stat().st_size
                continue
            part = final.with_name(final.name + '.part')
            req = urllib.request.Request(url, headers={'User-Agent': 'dflash-console'})
            with urllib.request.urlopen(req, timeout=60) as resp, part.open('wb') as out:
                total = int(resp.headers.get('Content-Length') or 0)
                if total and len(RECOMMENDED[kind]['files']) == 1:
                    _set(kind, total_bytes=total)
                got = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
                    _set(kind, done_bytes=done_before + got)
            if total and got != total:
                part.unlink(missing_ok=True)
                raise OSError(f'download of {name} stopped early ({got} of {total} bytes)')
            part.replace(final)
            done_before += got
        _set(kind, state='done', done_bytes=done_before, finished_at=time.time())
    except Exception as exc:  # network, disk, HTTP errors
        _set(kind, state='error', error=str(exc) or exc.__class__.__name__)
