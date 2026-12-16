"""16 Dec 2026, Qwen reload at 262144: the load that followed an unload did nothing.

logs/load-audit.log:
  [2026-12-16 22:46:37] unload qwen4-35b-a3b-ud-q3-k-xl-00001-of-00002 who=Unknown API client ok
  [2026-12-16 22:46:38] load qwen4-35b-a3b-ud-q3-k-xl-00001-of-00002 who=Unknown API client ok
logs/qwen4-35b-...log, the old instance was still exiting, and no new one started:
  661.17.720.085 E srv    operator(): http client error: Could not establish connection
  661.18.416.866 I srv           run: instance name=qwen4-35b-a3b-ud-q3-k-xl-00001-of-00002 exited with status 0
"""
import io
import json

from core import runtime

ID = 'qwen4-35b-a3b-ud-q3-k-xl-00001-of-00002'


def test_unload_returns_only_after_the_router_dropped_the_model(monkeypatch):
    states = ['loaded', 'loaded', 'unloaded']  # the router answers before the instance exits
    seen = []

    def rows(_url):
        seen.append(states.pop(0) if len(states) > 1 else states[0])
        return [{'id': ID, 'status': {'value': seen[-1]}}]

    monkeypatch.setattr(runtime.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(json.dumps({'success': True}).encode()))
    monkeypatch.setattr(runtime, '_fetch_models_payload', rows)
    monkeypatch.setattr(runtime.time, 'sleep', lambda _s: None)
    assert runtime.unload_model(api_url='http://127.0.0.1:8092/v1', model_id=ID)['success']
    assert seen and seen[-1] == 'unloaded'
