"""16 Dec 2026: a 1M model read as {} (u64 arrays), so context was capped at 131072; shared KV pool setting."""
import struct

from core.config import normalize_load_settings
from core.gguf_meta import read_gguf_context_length


def _s(text):
    raw = text.encode()
    return struct.pack('<Q', len(raw)) + raw


def test_context_length_survives_a_u64_array(tmp_path):
    path = tmp_path / 'm.gguf'
    path.write_bytes(
        b'GGUF' + struct.pack('<IQQ', 3, 0, 3)
        + _s('qwen4exp.context_length') + struct.pack('<II', 4, 1048576)
        + _s('qwen4exp.ple.head_offsets') + struct.pack('<IIQ', 9, 10, 2) + struct.pack('<QQ', 1, 2)
        + _s('general.file_type') + struct.pack('<IQ', 10, 7)
    )
    assert read_gguf_context_length(path) == 1048576


def test_kv_unified_is_kept_only_when_on():
    assert normalize_load_settings({'kv_unified': True})['kv_unified'] is True
    assert 'kv_unified' not in normalize_load_settings({'parallel_slots': 2})
