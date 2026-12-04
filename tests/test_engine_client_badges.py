"""Engine cards: which apps are using a model now, recently, or last."""

from __future__ import annotations

from core import client_identity as ci


def _labels(badges):
    return [(b['label'], b['active']) for b in badges]


def test_loader_label_until_another_app_uses_it(monkeypatch):
    sid = 'test-badges-a'
    ci.clear_active_clients(sid)
    assert _labels(ci.engine_client_badges(sid, 'OneVoice AI')) == [('OneVoice AI', False)]
    ci.begin_active_client(sid, 'DeepSeek Harness')
    assert _labels(ci.engine_client_badges(sid, 'OneVoice AI')) == [('DeepSeek Harness', True)]
    ci.end_active_client(sid, 'DeepSeek Harness')
    assert _labels(ci.engine_client_badges(sid, 'OneVoice AI')) == [('DeepSeek Harness', False)]
    ci.clear_active_clients(sid)


def test_several_apps_at_once_then_recent_then_last_only(monkeypatch):
    sid = 'test-badges-b'
    ci.clear_active_clients(sid)
    clock = [1000.0]
    monkeypatch.setattr(ci.time, 'time', lambda: clock[0])
    ci.begin_active_client(sid, 'OneVoice AI')
    clock[0] += 1
    ci.begin_active_client(sid, 'Strata')
    assert _labels(ci.engine_client_badges(sid)) == [('Strata', True), ('OneVoice AI', True)]
    clock[0] += 5
    ci.end_active_client(sid, 'OneVoice AI')
    clock[0] += 5
    ci.end_active_client(sid, 'Strata')
    # Both stay for two minutes, newest first.
    assert _labels(ci.engine_client_badges(sid)) == [('Strata', False), ('OneVoice AI', False)]
    clock[0] += ci.RECENT_CLIENT_SECONDS + 1
    # Then only the last app that used it.
    assert _labels(ci.engine_client_badges(sid)) == [('Strata', False)]
    ci.clear_active_clients(sid)
    assert ci.engine_client_badges(sid) == []


def test_servers_payload_gets_live_badges():
    from api.app import _with_live_client_badges

    sid = 'test-badges-c'
    ci.clear_active_clients(sid)
    stale = [{'label': 'Old app', 'active': False, 'last_used': None}]
    payload = {'servers': [{'id': sid, 'loaded_by': 'Old app', 'client_badges': stale,
                            'visible_cards': [{'id': 'card', 'client_badges': stale}]}]}
    ci.begin_active_client(sid, 'OneVoice AI')
    out = _with_live_client_badges(payload)
    server = out['servers'][0]
    assert [(b['label'], b['active']) for b in server['client_badges']][0] == ('OneVoice AI', True)
    assert server['visible_cards'][0]['client_badges'] == server['client_badges']
    ci.clear_active_clients(sid)
