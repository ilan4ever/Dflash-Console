"""Ilan 17 Dec 2026 11:02: the RTX 4090 may fill to 95%; other cards stay at 90%."""
from core.memory_guardrails import _card_over_budget, card_budget_ratio


def plan(name, total, free, need, index=0):
    return {'allocations': [{'index': index, 'name': name, 'vram_gb': total, 'vram_free_gb': free, 'required_gb': need}]}


def test_ratios():
    assert card_budget_ratio({}, 0, 'NVIDIA GeForce RTX 4090 D') == 0.95
    assert card_budget_ratio({}, 1, 'NVIDIA TITAN RTX') == 0.90
    assert card_budget_ratio({'card_budget': {'1': 0.93}}, 1, 'NVIDIA TITAN RTX') == 0.93
    assert card_budget_ratio({'card_budget': {'0': 1.5}}, 0, 'RTX 4090') == 0.98


def test_4090_at_92_percent_loads():
    assert _card_over_budget(plan('NVIDIA GeForce RTX 4090 D', 48.0, 37.9, 34.16), [], {}) is None


def test_4090_over_95_refused_with_95_in_message():
    r = _card_over_budget(plan('NVIDIA GeForce RTX 4090 D', 48.0, 30.0, 29.0), [], {})
    assert r and 'over the 95% limit' in r['message']


def test_titan_still_90():
    r = _card_over_budget(plan('NVIDIA TITAN RTX', 24.0, 4.0, 2.0, index=1), [], {})
    assert r and 'over the 90% limit' in r['message']
