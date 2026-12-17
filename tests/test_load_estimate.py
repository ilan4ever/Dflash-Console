"""Real case (runtime/evidence/guard-live-20261215.txt): card 25.4 of 48 GB, Gemma 31B quant estimated
16.56 GB (87.5%, allowed), real load took the card to 44.5 GB (+19.1 GB, 92.7%)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.load_audit as load_audit
import core.memory_guardrails as guardrails

GEMMA = {
    'id': 'gemma-31b-it-quant-dflash', 'model_id': 'gemma-31b-it-quant', 'context_size': 65536,
    'target_path': 'C:/m/Gemma-31B-it-quant.gguf', 'draft_path': 'C:/m/draft.gguf',
    'mmproj_path': 'C:/m/mmproj-BF16.gguf', 'load_settings': {'gpu_layers': 99},
}


def _sizes(monkeypatch):
    sizes = {'C:/m/Gemma-31B-it-quant.gguf': 12.21, 'C:/m/draft.gguf': 0.85, 'C:/m/mmproj-BF16.gguf': 1.12}
    monkeypatch.setattr(guardrails, '_path_size_gb', lambda path: sizes.get(str(path), 0.0))
    monkeypatch.setattr(guardrails, '_component_size_gb', lambda row: sizes.get(str(row.get('path')), 0.0))
    monkeypatch.setattr(guardrails, 'resolve_model_stack', lambda server, cfg=None: [
        {'role': 'target', 'path': server['target_path']}, {'role': 'draft', 'path': server['draft_path']},
    ])
    monkeypatch.setattr(guardrails, '_gpu_snapshot', lambda cfg: [
        {'index': 0, 'name': 'RTX 4090 D', 'vram_gb': 48.0, 'vram_free_gb': 21.4},  # 4090 limit is 95% (17 Dec)
    ])
    monkeypatch.setattr(guardrails, 'count_loaded_console_engines', lambda c, exclude_server_id=None: (0, []))


def test_gemma_estimate_covers_the_measured_load(monkeypatch):
    _sizes(monkeypatch)
    plan = guardrails.assess_load(GEMMA, {})
    assert plan['gpu_required_gb'] >= 19.1
    assert plan['level'] == 'block'
    assert plan['refusal']['reason'] == 'card_over_90'


def test_load_with_the_engines_own_model_path_keeps_drafter_and_vision(monkeypatch):
    _sizes(monkeypatch)
    plan = guardrails.assess_load({**GEMMA, 'adhoc_model_path': GEMMA['target_path']}, {})
    assert plan['gpu_required_gb'] >= 19.1


def test_audit_line_says_where_the_request_came_from(monkeypatch, tmp_path):
    monkeypatch.setattr(load_audit, 'AUDIT_PATH', tmp_path / 'audit.log')
    monkeypatch.setattr(load_audit, '_process_on_port', lambda port: 'pid=4242 node.exe')
    token = load_audit.set_requester('127.0.0.1', 51234, 'node')
    try:
        load_audit.record('load', 'qwen4', 'Unknown API client')
    finally:
        load_audit.reset_requester(token)
    load_audit.record('unload', 'qwen4', 'console-internal')
    first, second = (tmp_path / 'audit.log').read_text(encoding='utf-8').splitlines()
    assert 'from=127.0.0.1:51234 pid=4242 node.exe ua=node' in first
    assert 'from=' not in second
