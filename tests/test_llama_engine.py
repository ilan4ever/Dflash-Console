"""Which llama.cpp build the Console runs, and the newer-release notice."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from core import component_versions, components_hub, llama_engine

REPO = Path(__file__).resolve().parents[1]


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')
    return path


def _old_build(root: Path) -> Path:
    return _touch(root / 'llama.cpp' / 'build' / 'bin' / 'Release' / 'llama-server.exe')


def _new_build(root: Path) -> Path:
    return _touch(root / 'llama.cpp' / 'build-b13171' / 'llama-server.exe')


def test_pointer_selects_the_new_build(tmp_path):
    _old_build(tmp_path)
    new = _new_build(tmp_path)
    (tmp_path / 'llama.cpp' / 'current.txt').write_text('build-b13171\r\n', encoding='utf-8-sig')

    assert llama_engine.engine_binary(tmp_path) == new


def test_without_pointer_the_old_build_is_used(tmp_path):
    old = _old_build(tmp_path)
    _new_build(tmp_path)

    assert llama_engine.engine_binary(tmp_path) == old


def test_pointer_to_a_missing_build_falls_back(tmp_path):
    old = _old_build(tmp_path)
    (tmp_path / 'llama.cpp' / 'current.txt').write_text('build-b99999\n', encoding='utf-8')

    assert llama_engine.engine_binary(tmp_path) == old


def test_no_engine_at_all(tmp_path):
    assert llama_engine.engine_binary(tmp_path) is None


def test_server_boot_and_embedding_server_follow_the_pointer(tmp_path, monkeypatch):
    from core import embedding_server, server_boot

    _old_build(tmp_path)
    new = _new_build(tmp_path)
    (tmp_path / 'llama.cpp' / 'current.txt').write_text('build-b13171', encoding='utf-8')
    monkeypatch.setattr(server_boot, 'get_dflash_root', lambda cfg=None: tmp_path)
    monkeypatch.setattr(embedding_server, 'get_dflash_root', lambda cfg=None: tmp_path)

    assert server_boot._llama_server_binary({}) == new
    assert embedding_server.llama_server_binary(cfg={}) == new


@pytest.mark.skipif(sys.platform != 'win32', reason='PowerShell launcher is Windows only')
def test_powershell_launchers_resolve_the_same_build(tmp_path):
    shell = shutil.which('pwsh') or shutil.which('powershell')
    new = _new_build(tmp_path)
    old = _old_build(tmp_path)
    helper = REPO / 'scripts' / 'llama-engine.ps1'
    command = f". '{helper}'; Get-LlamaEngineBinary -Root '{tmp_path}'"

    def resolve() -> Path:
        result = subprocess.run(
            [shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', command],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return Path(result.stdout.strip())

    assert resolve() == old
    (tmp_path / 'llama.cpp' / 'current.txt').write_text('build-b13171\n', encoding='utf-8')
    assert resolve() == new


def test_latest_build_ignores_other_tags():
    releases = [
        {'tag_name': 'v1.1.1'},
        {'tag_name': 'b13171'},
        {'tag_name': 'b13200', 'draft': True},
        {'tag_name': 'b13159'},
    ]

    assert llama_engine.latest_build_from_releases(releases) == 'b13171'
    assert llama_engine.latest_build_from_releases([{'tag_name': 'v1.1.1'}]) == ''


def _gguf_row(monkeypatch, *, installed: str, latest: str) -> dict:
    monkeypatch.setattr(component_versions, 'version_snapshot', lambda: {
        'versions': {
            'llama.cpp': {
                'installed_version': installed,
                'latest_version': latest,
                'version_update_available': component_versions.is_newer(latest, installed),
            },
        },
    })
    payload = components_hub.list_components_payload()
    return next(row for row in payload['components'] if row['id'] == 'dflash-gguf')


def test_components_show_a_newer_llama_cpp(monkeypatch):
    row = _gguf_row(monkeypatch, installed='b13171', latest='b13200')

    assert row['status'] == 'update_available'
    assert row['needs_attention'] is True
    assert (row['installed_version'], row['latest_version']) == ('b13171', 'b13200')


def test_components_stay_quiet_on_the_newest_llama_cpp(monkeypatch):
    row = _gguf_row(monkeypatch, installed='b13171', latest='b13171')

    assert row['status'] == 'installed'
    assert row['update_available'] is False
    assert row['installed_version'] == 'b13171'


def test_version_refresh_reads_llama_cpp(monkeypatch):
    monkeypatch.setattr(component_versions, '_pypi_latest', lambda package: '1.0.0')
    monkeypatch.setattr(component_versions, '_manifest', lambda runtime_id: {})
    monkeypatch.setattr(llama_engine, 'installed_build', lambda: 'b10702')
    monkeypatch.setattr(llama_engine, 'latest_build', lambda: 'b13171')
    component_versions.invalidate()

    row = component_versions.refresh_versions(force=True)['versions']['llama.cpp']
    component_versions.invalidate()

    assert row['installed_version'] == 'b10702'
    assert row['latest_version'] == 'b13171'
    assert row['version_update_available'] is True
