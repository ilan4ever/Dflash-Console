"""Low data mode: the PC is on a phone hotspot, so background downloads wait.

The switch is a small JSON file, ``{"on": true}``. ``DFLASH_LOW_DATA_FILE`` names it; without that, the file of a
Nexus_Agent project next to this one is read (it owns the switch). No file, or one that can't be read, means off.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from core.config import ROOT


def _flag_path() -> Path:
    named = os.environ.get('DFLASH_LOW_DATA_FILE', '').strip()
    return Path(named) if named else ROOT.parent / 'Nexus_Agent' / 'data' / 'low-data.json'


def low_data_on() -> bool:
    try:
        payload = json.loads(_flag_path().read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get('on') is True
