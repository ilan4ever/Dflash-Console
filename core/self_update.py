"""Update a Linux Git checkout of the Console to a GitHub release.

The Windows desktop app has its own installer. On Linux the Console runs from
a Git checkout, so "Update now" runs scripts/update-linux.sh: it moves the
checkout to the release tag, installs the dependencies, and restarts the
server. The script runs outside the server process, because the restart
stops the server (and, with systemd, everything in its service).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT = Path('scripts') / 'update-linux.sh'
STATUS_FILE = Path('logs') / 'self-update.json'
SERVICE = 'dflash-console.service'
# A run that has not finished after this long is treated as stuck.
RUNNING_TIMEOUT_SECONDS = 15 * 60
_VERSION = re.compile(r'^v?(\d+(?:\.\d+)+)$')


def can_self_update(root: Path, platform: str | None = None) -> bool:
    platform = platform or sys.platform
    return (
        platform.startswith('linux')
        and (root / '.git').exists()
        and (root / SCRIPT).is_file()
    )


def release_tag(version: str) -> str:
    match = _VERSION.match(str(version or '').strip())
    if not match:
        raise ValueError(f'Not a release version: {version!r}')
    return f'v{match.group(1)}'


def read_status(root: Path, now: float | None = None) -> dict[str, Any]:
    try:
        data = json.loads((root / STATUS_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {'state': 'idle', 'message': ''}
    if not isinstance(data, dict):
        return {'state': 'idle', 'message': ''}
    now = time.time() if now is None else now
    if data.get('state') in ('running', 'restarting'):
        try:
            age = now - float(data.get('at') or 0)
        except (TypeError, ValueError):
            age = RUNNING_TIMEOUT_SECONDS + 1
        if age > RUNNING_TIMEOUT_SECONDS:
            data = {**data, 'state': 'failed',
                    'message': 'The update stopped without finishing. See logs/self-update.log.'}
    return data


def _write_status(root: Path, state: str, message: str, version: str) -> None:
    path = root / STATUS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({'state': state, 'message': message, 'version': version, 'at': time.time()}),
        encoding='utf-8',
    )


def _has_user_service() -> bool:
    if not shutil.which('systemctl'):
        return False
    result = subprocess.run(
        ['systemctl', '--user', 'cat', SERVICE],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    return result.returncode == 0


def _command(root: Path, tag: str) -> list[str]:
    script = str(root / SCRIPT)
    if _has_user_service() and shutil.which('systemd-run'):
        # Its own transient unit: restarting dflash-console.service would
        # otherwise stop the script along with the server.
        return [
            'systemd-run', '--user', '--collect', '--quiet',
            f'--unit=dflash-self-update-{int(time.time())}',
            'bash', script, tag,
        ]
    return ['bash', script, tag]


def start_self_update(root: Path, version: str, *, spawn=subprocess.Popen) -> dict[str, Any]:
    if not can_self_update(root):
        raise RuntimeError('This copy of DFlash Console cannot update itself.')
    tag = release_tag(version)
    current = read_status(root)
    if current.get('state') in ('running', 'restarting'):
        return {'success': True, 'started': False, **current}
    _write_status(root, 'running', f'Starting the update to {tag}…', tag[1:])
    spawn(
        _command(root, tag),
        cwd=str(root),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env={**os.environ},
    )
    return {'success': True, 'started': True, **read_status(root)}
