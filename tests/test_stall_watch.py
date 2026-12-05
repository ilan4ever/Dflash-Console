import time

from core import stall_watch


def test_quick_routes_only():
    assert stall_watch.is_quick('GET', '/api/models')
    assert not stall_watch.is_quick('POST', '/api/models')
    assert not stall_watch.is_quick('GET', '/api/servers/x/v1/models')
    assert not stall_watch.is_quick('GET', '/api/hf/download-status')


def test_slow_request_triggers_and_dump_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(stall_watch, 'DUMP_PATH', tmp_path / 'stall.log')
    monkeypatch.setattr(stall_watch, '_LAST_DUMP', 0.0)
    monkeypatch.setattr(stall_watch, '_LOOP_BEAT', 0.0)
    token = stall_watch.begin('GET', '/api/models')
    try:
        assert stall_watch.check() == ''
        reason = stall_watch.check(time.monotonic() + stall_watch.SLOW_REQUEST_SECONDS + 1)
        assert 'GET /api/models' in reason
        assert stall_watch.dump(reason) is True
        assert stall_watch.dump(reason) is False  # rate-limited
        text = (tmp_path / 'stall.log').read_text(encoding='utf-8')
        assert 'in flight' in text and '--- thread' in text
    finally:
        stall_watch.end(token)


def test_missed_heartbeat_triggers(monkeypatch):
    monkeypatch.setattr(stall_watch, '_LOOP_BEAT', time.monotonic() - 60)
    assert 'heartbeat' in stall_watch.check()
