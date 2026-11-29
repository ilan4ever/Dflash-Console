"""Linux "Update now": a Git checkout updates itself to a GitHub release."""
import json
import time
from pathlib import Path

import pytest

from core import access_control
from core.self_update import (
    STATUS_FILE,
    can_self_update,
    read_status,
    release_tag,
    start_self_update,
)

ROOT = Path(__file__).resolve().parents[1]


def _checkout(tmp_path: Path) -> Path:
    (tmp_path / '.git').mkdir()
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts' / 'update-linux.sh').write_text('#!/bin/bash\n', encoding='utf-8')
    return tmp_path


def test_only_a_linux_git_checkout_can_update_itself(tmp_path):
    root = _checkout(tmp_path)
    assert can_self_update(root, platform='linux') is True
    assert can_self_update(root, platform='win32') is False
    (root / '.git').rmdir()
    assert can_self_update(root, platform='linux') is False


def test_release_tag_accepts_versions_only():
    assert release_tag('0.3.302') == 'v0.3.302'
    assert release_tag('v0.3.302') == 'v0.3.302'
    for bad in ('', 'main', '0.3.302; rm -rf /', '--force', 'v1'):
        with pytest.raises(ValueError):
            release_tag(bad)


def test_start_spawns_the_script_detached_and_records_progress(tmp_path, monkeypatch):
    root = _checkout(tmp_path)
    monkeypatch.setattr('core.self_update.can_self_update', lambda _root: True)
    monkeypatch.setattr('core.self_update._has_user_service', lambda: False)
    calls = []
    result = start_self_update(root, '0.3.302', spawn=lambda cmd, **kw: calls.append((cmd, kw)))
    assert result['started'] is True
    cmd, kw = calls[0]
    assert cmd == ['bash', str(root / 'scripts' / 'update-linux.sh'), 'v0.3.302']
    assert kw['start_new_session'] is True
    assert read_status(root)['state'] == 'running'

    again = start_self_update(root, '0.3.302', spawn=lambda cmd, **kw: calls.append((cmd, kw)))
    assert again['started'] is False
    assert len(calls) == 1, 'a second click does not start a second update'


def test_service_installs_run_the_script_outside_the_service(tmp_path, monkeypatch):
    root = _checkout(tmp_path)
    monkeypatch.setattr('core.self_update.can_self_update', lambda _root: True)
    monkeypatch.setattr('core.self_update._has_user_service', lambda: True)
    monkeypatch.setattr('core.self_update.shutil.which', lambda name: f'/usr/bin/{name}')
    calls = []
    start_self_update(root, 'v0.3.302', spawn=lambda cmd, **kw: calls.append(cmd))
    assert calls[0][:3] == ['systemd-run', '--user', '--collect']
    assert calls[0][-2:] == [str(root / 'scripts' / 'update-linux.sh'), 'v0.3.302']


def test_a_stuck_run_is_reported_as_failed(tmp_path):
    path = tmp_path / STATUS_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'state': 'running', 'message': 'x', 'at': time.time() - 3600}), encoding='utf-8')
    assert read_status(tmp_path)['state'] == 'failed'
    assert read_status(tmp_path / 'missing')['state'] == 'idle'


def test_routes_are_registered_with_safe_access():
    assert 'POST /api/self-update' in access_control.CONSOLE_LOCAL_ONLY_ROUTES
    assert 'GET /api/self-update' in access_control.CONSOLE_SESSION_ROUTES


def test_page_offers_update_now():
    page = (ROOT / 'static' / 'index.html').read_text(encoding='utf-8')
    script = (ROOT / 'static' / 'js' / 'release-notice.js').read_text(encoding='utf-8')
    assert 'id="serverUpdateModal"' in page
    assert 'id="dfReleaseNoticeUpdate"' in page
    assert "'/api/self-update'" in script
    assert 'can_self_update' in script
