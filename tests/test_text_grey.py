"""Engines-page text must stay at or under #d5dce3.

The live grey check (job 20261213151404, text-grey-home.json) failed on these
lines. Anything greyer than that cap is counted; coloured text is not.

/ span.lm-loaded-by-app-badge rgb(236, 253, 245) "Unknown API client"
/ span.lm-loaded-by-detail rgba(226, 232, 240, 0.78) "PID 44400, 52916, 72532"
/ span.lm-stack-disk-part rgb(229, 231, 235) "0.4 GB"
/ span.lm-stack-disk-part.lm-stack-disk-total rgb(226, 232, 240) "29.16 GB"
/ span.lbl rgba(255, 255, 255, 0.72) "DECODE"
/ span.val rgb(255, 255, 255) "89 t/s"
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHELL = (ROOT / 'static' / 'css' / 'dflash-shell.css').read_text(encoding='utf-8')

# Same cap as scripts/ops/fix-checks/text-grey.mjs (luminance of #d5dce3).
MOST = 220.5

# Selector block -> the log line that block painted.
CASES = (
    (
        '.df-shell .lm-model-card-loaded-by-prompt .lm-loaded-by-app-badge {',
        'span.lm-loaded-by-app-badge rgb(236, 253, 245) "Unknown API client"',
    ),
    (
        '.df-shell .lm-model-card-loaded-by-prompt .lm-loaded-by-detail {',
        'span.lm-loaded-by-detail rgba(226, 232, 240, 0.78) "PID 44400, 52916, 72532"',
    ),
    (
        '.df-shell .lm-model-card-compact .lm-model-card-metric.lm-model-card-tag-metric {',
        'span.lm-stack-disk-part rgb(229, 231, 235) "0.4 GB"',
    ),
    (
        '.df-shell .lm-model-card-compact.selected .lm-model-card-metric.lm-model-card-tag-metric {',
        'span.lm-stack-disk-part rgb(229, 231, 235) "0.4 GB"',
    ),
    (
        '.df-shell .lm-model-card-metric.lm-stack-disk .lm-stack-disk-total {',
        'span.lm-stack-disk-part.lm-stack-disk-total rgb(226, 232, 240) "29.16 GB"',
    ),
    (
        '.df-shell .lm-model-card-compact.selected .lm-model-card-metric.lm-stack-disk .lm-stack-disk-total {',
        'span.lm-stack-disk-part.lm-stack-disk-total rgb(226, 232, 240) "29.16 GB"',
    ),
    (
        '.df-shell .lm-model-card-compact .lm-model-card-token-metric.is-live .lbl {',
        'span.lbl rgba(255, 255, 255, 0.72) "DECODE"',
    ),
    (
        '.df-shell .lm-model-card-compact .lm-model-card-token-metric.is-live {',
        'span.val rgb(255, 255, 255) "89 t/s"',
    ),
    (
        '.df-shell .lm-model-card-compact.selected .lm-model-card-token-metric.is-live {',
        'span.val rgb(255, 255, 255) "89 t/s"',
    ),
)


def _luminance(color: str):
    raw = color.strip().split('!')[0].strip()
    if raw.startswith('var('):
        return None
    if raw.startswith('#'):
        hex_color = raw[1:]
        if len(hex_color) == 3:
            hex_color = ''.join(ch * 2 for ch in hex_color)
        channels = [int(hex_color[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        nums = re.findall(r'[\d.]+', raw)
        if len(nums) < 3:
            return None
        channels = [float(n) for n in nums[:3]]
        if len(nums) > 3 and float(nums[3]) < 0.5:
            return None
    red, green, blue = channels
    if max(red, green, blue) - min(red, green, blue) > 48:
        return None
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _rule_color(selector: str) -> str:
    start = SHELL.index(selector)
    block = SHELL[start:SHELL.index('}', start)]
    match = re.search(r'(?<![\w-])color\s*:\s*([^;]+)', block)
    assert match, selector
    return match.group(1).strip()


def test_engines_text_grey_spans_from_20261213151404():
    too_bright = []
    for selector, log_line in CASES:
        color = _rule_color(selector)
        light = _luminance(color)
        if light is None or light > MOST:
            too_bright.append(f'{log_line} <= {selector} color {color} lum {light}')
    assert not too_bright
