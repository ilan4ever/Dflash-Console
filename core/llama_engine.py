"""Which llama.cpp build the Console runs, and whether a newer one is out.

``<root>/llama.cpp/current.txt`` names the active build folder (for example
``build-b13171``, an unpacked official release).  Without it, or when that
folder has no server binary, the Console uses the previous ``build/bin``
layout, so removing the file is the rollback.

``scripts/llama-engine.ps1`` and ``scripts/start_llama_server.sh`` apply the
same order.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from core.version import APP_VERSION

POINTER_NAME = 'current.txt'
# Key of the engine row in the component version cache.
COMPONENT_KEY = 'llama.cpp'
_BINARY_NAMES = ('llama-server.exe', 'llama-server')
_FALLBACK_DIRS = ('build/bin/Release', 'build/bin')
_BUILD_TAG_RE = re.compile(r'^b(\d+)$')
_VERSION_BUILD_RE = re.compile(r'\bbuild\s+(\d+)\b', re.I)
RELEASES_URL = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15'


def _pointed_dir(base: Path) -> str:
    try:
        return (base / POINTER_NAME).read_text(encoding='utf-8-sig').strip()
    except (OSError, UnicodeError):
        return ''


def engine_binary(root: str | Path) -> Path | None:
    """Return the llama-server to run under one root, or None."""
    base = Path(root) / 'llama.cpp'
    pointed = _pointed_dir(base)
    for folder in ([pointed] if pointed else []) + list(_FALLBACK_DIRS):
        for name in _BINARY_NAMES:
            candidate = base / folder / name
            if candidate.is_file():
                return candidate
    return None


def installed_build() -> str:
    """``b13171`` for the engine the Console would start, or ''."""
    from core.server_boot import _llama_server_binary

    engine = _llama_server_binary()
    if engine is None:
        return ''
    try:
        completed = subprocess.run(
            [str(engine), '--version'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=20,
            check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except (OSError, subprocess.SubprocessError):
        return ''
    match = _VERSION_BUILD_RE.search(f'{completed.stdout or ""}\n{completed.stderr or ""}')
    return f'b{match.group(1)}' if match else ''


def latest_build_from_releases(releases: list[dict[str, Any]]) -> str:
    """Highest ``bNNNN`` tag; other tags on the same repo are not engine builds."""
    builds = [
        int(match.group(1))
        for row in releases
        if isinstance(row, dict) and not row.get('draft')
        for match in [_BUILD_TAG_RE.match(str(row.get('tag_name') or ''))]
        if match
    ]
    return f'b{max(builds)}' if builds else ''


def latest_build() -> str:
    request = urllib.request.Request(
        RELEASES_URL,
        headers={
            'Accept': 'application/vnd.github+json',
            'User-Agent': f'DFlash-Console/{APP_VERSION}',
        },
    )
    with urllib.request.urlopen(request, timeout=8.0) as response:
        payload = json.loads(response.read().decode('utf-8', errors='replace'))
    tag = latest_build_from_releases(payload if isinstance(payload, list) else [])
    if not tag:
        raise ValueError('GitHub returned no llama.cpp build release')
    return tag
