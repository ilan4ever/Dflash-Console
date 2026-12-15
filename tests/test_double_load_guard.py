"""Real case 15 Dec 2026 17:01 (IST): two Gemma 31B copies on the RTX 4090 D.

Log lines (logs/api-access.log):
  [2026-12-15 17:00:54] PATCH /api/servers/gemma-31b-it-quant-dflash -> 200 client=OneVoice AI
  [2026-12-15 17:01:39] POST /api/servers/gemma-31b-it-quant-dflash/load -> 200 (44528 ms) client=OneVoice AI
Router :8091 (gemma-31b-dflash, gemma-4-31B_q4_0-it.gguf, draft gemma-4-31B-it-DFlash-Q4_K_M.gguf)
was already loaded on GPU 0; :8908 loaded Gemma-31B-it-quant.gguf (same draft) on GPU 0 -> card 97%.
"""
from __future__ import annotations

import core.memory_guardrails as guardrails
from core.server_boot import find_target_loaded_elsewhere

DRAFT = r'C:\dev\Dflash-Console\models\google\gemma-draft\gemma-4-31B-it-DFlash-Q4_K_M.gguf'


def _cfg(second_gpu: str = '0') -> dict:
    return {
        'hardware_settings': {'enabled_gpu_indices': [0, 1]},
        'servers': [
            {
                'id': 'gemma-31b-dflash', 'label': 'Gemma 31B DFlash', 'port': 8091, 'host': '127.0.0.1',
                'api_url': 'http://127.0.0.1:8091/v1', 'model_id': 'gemma-4-31b-it-dflash',
                'profile': 'gemma-chat', 'gpu_device': '0', 'enabled': True,
                'target_path': r'C:\dev\Dflash-Console\models\google\gemma-4-31B-it-qat-q4_0-gguf\gemma-4-31B_q4_0-it.gguf',
                'draft_path': DRAFT,
            },
            {
                'id': 'gemma-31b-it-quant-dflash', 'label': 'Gemma 31B quant', 'port': 8908, 'host': '127.0.0.1',
                'api_url': 'http://127.0.0.1:8908/v1', 'model_id': 'gemma-31b-it-quant',
                'profile': 'gemma-chat', 'gpu_device': second_gpu, 'enabled': True,
                'target_path': r'C:\dev\Dflash-Console\models\CompressedGemma\gemma-4-31B-it-compressed\Gemma-31B-it-quant.gguf',
                'draft_path': DRAFT,
            },
        ],
    }


def _live(monkeypatch):
    monkeypatch.setattr('core.net_listeners.configured_listening_ports', lambda servers: {8091, 8908})
    monkeypatch.setattr(
        'core.runtime.probe_models',
        lambda api_url: ['gemma-4-31b-it-dflash'] if '8091' in api_url else [],
    )


def test_second_gemma_31b_on_same_card_is_refused(monkeypatch):
    cfg = _cfg()
    _live(monkeypatch)
    found = find_target_loaded_elsewhere(cfg['servers'][1], cfg=cfg, exclude_server_id='gemma-31b-it-quant-dflash')
    assert found is not None
    assert found['server_id'] == 'gemma-31b-dflash'


def test_same_model_family_on_other_card_is_allowed(monkeypatch):
    cfg = _cfg(second_gpu='1')
    _live(monkeypatch)
    assert find_target_loaded_elsewhere(
        cfg['servers'][1], cfg=cfg, exclude_server_id='gemma-31b-it-quant-dflash',
    ) is None


def test_load_that_pushes_card_over_90_percent_is_blocked_naming_residents(monkeypatch):
    # 17:04 card: 47.6 of 49.1 GB used after the second copy (21.4 GB) was added.
    monkeypatch.setattr(guardrails, '_load_plan', lambda *a, **k: {
        'gpu_count': 1,
        'allocations': [{'index': 0, 'vram_gb': 49.14, 'vram_free_gb': 23.0, 'required_gb': 21.4}],
        'fits': True, 'usage_ratio': 0.93, 'gpu_required_gb': 21.4, 'main_gpu': 0,
    })
    monkeypatch.setattr(guardrails, 'count_loaded_console_engines', lambda cfg, exclude_server_id=None: (1, [{
        'id': 'gemma-31b-dflash', 'label': 'Gemma 31B DFlash', 'port': 8091,
        'loaded_models': ['gemma-4-31b-it-dflash'], 'estimated_gb': 20.1, 'is_embedding': False, 'gpu_index': 0,
    }]))
    plan = guardrails.assess_load({'id': 'x', 'model_id': 'x'}, {})
    assert plan['level'] == 'block'
    assert '90%' in plan['message']
    assert 'Gemma 31B DFlash' in plan['message']


def test_load_under_90_percent_is_not_blocked(monkeypatch):
    monkeypatch.setattr(guardrails, '_load_plan', lambda *a, **k: {
        'gpu_count': 1,
        'allocations': [{'index': 0, 'vram_gb': 49.14, 'vram_free_gb': 40.0, 'required_gb': 21.4}],
        'fits': True, 'usage_ratio': 0.5, 'gpu_required_gb': 21.4, 'main_gpu': 0,
    })
    monkeypatch.setattr(guardrails, 'count_loaded_console_engines', lambda cfg, exclude_server_id=None: (0, []))
    assert guardrails.assess_load({'id': 'x', 'model_id': 'x'}, {})['level'] == 'ok'


def test_load_audit_line_names_who_asked(tmp_path, monkeypatch):
    from core import load_audit

    monkeypatch.setattr(load_audit, 'AUDIT_PATH', tmp_path / 'load-audit.log')
    load_audit.record('load', 'gemma-31b-it-quant-dflash', 'OneVoice AI', outcome='refused', detail='already on gemma-31b-dflash')
    text = (tmp_path / 'load-audit.log').read_text(encoding='utf-8')
    assert 'load' in text and 'gemma-31b-it-quant-dflash' in text
    assert 'who=OneVoice AI' in text and 'refused' in text
