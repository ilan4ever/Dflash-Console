"""Follow-up to job 20261215113905: a load that cannot fit is REFUSED with a clear answer.

Real case (logs/api-access.log, 2026-12-15):
  17:01:39 POST /api/servers/gemma-31b-it-quant-dflash/load -> 200 client=OneVoice AI
  while :8091 (gemma-31b-dflash) already held Gemma 31B on GPU 0 (card 47.6 of 49.1 GB).
The caller must get HTTP 409 with {refused:true, reason, card, freeGB, needGB, running:[...]},
and the card is never freed by the Console on its own.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

import api.app as app
import core.memory_guardrails as guardrails
from core.config import normalize_hardware_settings

RESIDENT = {
    'id': 'gemma-31b-dflash', 'label': 'Gemma 31B DFlash', 'port': 8091,
    'loaded_models': ['gemma-4-31b-it-dflash'], 'estimated_gb': 20.1, 'is_embedding': False, 'gpu_index': 0,
}
PLAN = {
    'gpu_count': 1,
    'allocations': [{'index': 0, 'name': 'RTX 4090 D', 'vram_gb': 49.14, 'vram_free_gb': 23.0, 'required_gb': 21.4}],
    'fits': True, 'usage_ratio': 0.93, 'gpu_required_gb': 21.4, 'main_gpu': 0,
}


def _assess(monkeypatch, cfg=None, server=None):
    monkeypatch.setattr(guardrails, '_load_plan', lambda *a, **k: dict(PLAN))
    monkeypatch.setattr(guardrails, 'count_loaded_console_engines', lambda c, exclude_server_id=None: (1, [dict(RESIDENT)]))
    return guardrails.assess_load(server or {'id': 'gemma-31b-it-quant-dflash', 'model_id': 'x'}, cfg or {})


def test_refusal_answer_has_the_documented_fields(monkeypatch):
    plan = _assess(monkeypatch)
    r = plan['refusal']
    assert r['refused'] is True
    assert r['reason'] == 'card_over_90'
    assert r['card'] == 0
    assert r['freeGB'] == 23.0 and r['needGB'] == 21.4
    assert [row['id'] for row in r['running']] == ['gemma-31b-dflash']
    assert r['message'] == plan['message']


def test_vram_block_detail_is_the_refusal_payload(monkeypatch):
    detail = app._vram_load_block_detail(_assess(monkeypatch))
    assert detail['refused'] is True and detail['reason'] == 'card_over_90'
    assert detail['error'] == 'insufficient_vram'  # old key kept for existing callers
    assert detail['running'][0]['port'] == 8091


def test_server_load_refusal_is_http_409_and_logged(monkeypatch, tmp_path):
    from core import load_audit

    monkeypatch.setattr(load_audit, 'AUDIT_PATH', tmp_path / 'audit.log')
    monkeypatch.setattr(app, 'load_config', lambda: {
        'ui_port': 8900, 'hardware_settings': {'enabled_gpu_indices': [0]},
        'servers': [{'id': 'q', 'label': 'Q', 'profile': 'qwen-ar', 'port': 8096, 'host': '127.0.0.1',
                     'api_url': 'http://127.0.0.1:8096/v1', 'model_id': 'q', 'engine_on': True}],
    })
    monkeypatch.setattr('core.server_boot.checkpoint_already_loaded', lambda *a, **k: None)
    blocked = _assess(monkeypatch)
    monkeypatch.setattr('core.memory_guardrails.assess_load', lambda *a, **k: blocked)
    with pytest.raises(HTTPException) as exc:
        app.server_load('q', request=type('Req', (), {'headers': {}})())
    assert exc.value.status_code == 409
    assert exc.value.detail['refused'] is True
    assert 'refused' in (tmp_path / 'audit.log').read_text(encoding='utf-8')


def test_duplicate_model_refusal_has_the_same_fields():
    from core.server_boot import duplicate_load_detail

    d = duplicate_load_detail({
        'server_id': 'gemma-31b-dflash', 'label': 'Gemma 31B DFlash', 'port': 8091,
        'match': 'same_model_family', 'card': 0, 'freeGB': 23.0, 'needGB': 21.4,
    })
    assert d['refused'] is True and d['reason'] == 'same_model_running'
    assert d['running'][0]['id'] == 'gemma-31b-dflash'
    assert d['card'] == 0 and d['freeGB'] == 23.0 and d['needGB'] == 21.4


def test_priority_table_is_normalised_and_kept():
    hw = normalize_hardware_settings({'model_priorities': [
        {'server_id': 'gemma-31b-it-quant-dflash', 'role': 'Researcher', 'priority': 2},
        {'server_id': 'qwen-coder', 'role': 'Coder', 'priority': 99},
        {'server_id': 'gemma-31b-it-quant-dflash', 'priority': 7},
        {'server_id': '', 'priority': 1},
    ]})
    assert hw['model_priorities'] == [
        {'server_id': 'gemma-31b-it-quant-dflash', 'role': 'Researcher', 'priority': 2},
        {'server_id': 'qwen-coder', 'role': 'Coder', 'priority': 9},
    ]


def test_lower_priority_request_is_refused_naming_the_higher_one(monkeypatch):
    cfg = {'hardware_settings': {'model_priorities': [
        {'server_id': 'gemma-31b-dflash', 'role': 'Researcher', 'priority': 1},
        {'server_id': 'qwen-coder', 'role': 'Coder', 'priority': 3},
    ]}}
    plan = _assess(monkeypatch, cfg=cfg, server={'id': 'qwen-coder', 'model_id': 'q'})
    r = plan['refusal']
    assert r['reason'] == 'lower_priority'
    assert r['running'][0]['priority'] == 1
    assert 'Researcher' in r['message'] and 'never unloads' in r['message']


def test_auto_switch_never_unloads_an_engine_of_higher_priority(monkeypatch):
    from core import gpu_ownership as own

    cfg = {'hardware_settings': {
        'gpu_ownership_policy': 'auto_switch',
        'model_priorities': [
            {'server_id': 'gemma-31b-dflash', 'priority': 1},
            {'server_id': 'qwen-coder', 'priority': 3},
        ],
    }}
    conflict = {'gpu_index': 0, 'owner_type': 'console', 'owner_id': 'gemma-31b-dflash',
                'owner_label': 'Gemma 31B DFlash', 'vram_gb': 20.1}
    monkeypatch.setattr(own, 'inspect_gpu_ownership', lambda *a, **k: {
        'conflicts': [conflict], 'requested_gpu_indices': [0]})
    unloaded: list[str] = []
    with pytest.raises(own.GpuOwnershipConflict):
        own.enforce_gpu_ownership(
            {'id': 'qwen-coder'}, cfg=cfg, target_server_id='qwen-coder',
            unload_console_engine=lambda sid: unloaded.append(sid) or True,
        )
    assert unloaded == []


def test_saving_priorities_does_not_reload_engines(monkeypatch):
    seen = {}
    monkeypatch.setattr(app, 'load_config', lambda: {'hardware_settings': {}})
    monkeypatch.setattr(app, '_save_config_checked', lambda cfg: None)
    monkeypatch.setattr('core.hardware_apply.hardware_reload_plan',
                        lambda cfg, force_reload=False, **k: seen.setdefault('force', force_reload) and {} or {})
    app.patch_hardware(app.HardwarePatch(model_priorities=[{'server_id': 'a', 'priority': 2}]))
    assert seen['force'] is False
