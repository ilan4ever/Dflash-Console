"""Per-app token reports: split by calling program and Claude Code surface."""

from __future__ import annotations

from core import app_usage, caller_process, claude_code_usage


def test_project_from_text():
    assert caller_process.project_from_text(r'C:\dev\OneVoice-AI-NEW\runtime\python\x.exe') == 'OneVoice-AI-NEW'
    assert caller_process.project_from_text('', '"c:/dev/AI-Fierwall/app.py" --port 1') == 'AI-Fierwall'
    assert caller_process.project_from_text(r'C:\Windows\python.exe') == ''


def test_caller_identity_ignores_remote_requests():
    class Req:
        client = type('C', (), {'host': '192.168.1.9', 'port': 5000})()
        scope = {'server': ('0.0.0.0', 8900)}

    assert caller_process.caller_identity(Req()) == {'pid': '', 'process': '', 'project': ''}


def test_same_name_from_two_projects_gets_two_cards(monkeypatch):
    rows = [
        {'app': 'OneVoice AI', 'source': 'OneVoice', 'route': 'local', 'total_tokens': 10, 'ts': 1},
        {'app': 'OneVoice AI', 'source': 'OneVoice-AI-NEW', 'route': 'local', 'total_tokens': 20, 'ts': 2},
        {'app': 'Strata', 'source': 'Strata', 'route': 'local', 'total_tokens': 5, 'ts': 3},
    ]
    monkeypatch.setattr('core.usage_log.iter_usage_rows', lambda since=None: iter(rows))
    monkeypatch.setattr('core.harness_usage.default_roots', list)
    monkeypatch.setattr('core.claude_code_usage.default_roots', list)
    names = {r['app']: r for r in app_usage.build_all(0)['apps']}
    assert set(names) == {'OneVoice AI (OneVoice)', 'OneVoice AI (OneVoice-AI-NEW)', 'Strata'}
    assert names['OneVoice AI (OneVoice-AI-NEW)']['project'] == 'OneVoice-AI-NEW'


def test_claude_surface_names(monkeypatch):
    monkeypatch.setattr(claude_code_usage, '_has_extension', lambda folder: '.cursor' in str(folder))
    assert claude_code_usage.surface_name('claude-vscode') == 'Cursor'
    assert claude_code_usage.surface_name('sdk-cli') == 'Desktop app / SDK'
    assert claude_code_usage.surface_name('cli') == 'Terminal'


def test_gateway_usage_routes_local_only(monkeypatch):
    from fastapi.testclient import TestClient

    from api.gateway import gateway_app

    monkeypatch.setattr('core.app_usage.build_all', lambda days=7: {'days': days, 'apps': []})
    local = TestClient(gateway_app, client=('127.0.0.1', 50001))
    assert local.get('/v1/usage/apps?days=1').json() == {'days': 1.0, 'apps': []}
    assert local.get('/v1/usage?by=app').status_code == 200
    remote = TestClient(gateway_app, client=('192.168.1.50', 50001))
    assert remote.get('/v1/usage/apps').status_code == 403


def test_omniroute_reader_skips_connection_tests(tmp_path):
    import sqlite3

    from core import omniroute_usage

    db = tmp_path / 'storage.sqlite'
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE call_logs (timestamp TEXT, provider TEXT, model TEXT, tokens_in INT, '
                'tokens_out INT, tokens_cache_read INT, api_key_name TEXT, status INT)')
    con.execute("INSERT INTO call_logs VALUES ('2026-12-04T10:00:00Z','opencode','connection-test',0,0,NULL,NULL,200)")
    con.execute("INSERT INTO call_logs VALUES ('2026-12-04T10:01:00Z','deepseek','deepseek-chat',100,20,60,'harness',200)")
    con.commit()
    con.close()
    rows = list(omniroute_usage.iter_usage_rows(db))
    assert len(rows) == 1
    assert (rows[0]['app'], rows[0]['total_tokens'], rows[0]['cached_tokens']) == ('harness', 120, 60)
