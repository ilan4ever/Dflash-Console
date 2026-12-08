"""Sidecar GGUFs kept in folders (MTP/, mmproj) must never become the default download."""

from core.hf_local_match import is_auxiliary_gguf_filename
from core.huggingface import build_download_options, default_download_option

GB = 1_000_000_000


def _row(name: str, size: int) -> dict:
    return {'filename': name, 'size_bytes': size, 'format': 'gguf'}


FILES = [
    _row('mmproj-BF16.gguf', int(0.9 * GB)),
    _row('MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf', int(2.0 * GB)),
    _row('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', int(23.66 * GB)),
    _row('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', int(11.52 * GB)),
    _row('UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf', int(16.16 * GB)),
    _row('UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf', int(11.52 * GB)),
]


def test_sidecars_in_folders_are_auxiliary():
    assert is_auxiliary_gguf_filename('MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf')
    assert is_auxiliary_gguf_filename('mmproj/model-f16.gguf')
    assert is_auxiliary_gguf_filename('sub\\mtp-x.gguf')
    assert not is_auxiliary_gguf_filename('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf')


def test_weights_come_before_sidecars():
    options = build_download_options(FILES)
    names = [row['filename'] for row in options]
    assert names[-2:] == ['mmproj-BF16.gguf', 'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf']
    assert names[0].startswith('UD-Q2_K_XL/')


def test_default_option_matches_any_shard_of_the_preferred_quant():
    options = build_download_options(FILES)
    pick = default_download_option(options, 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf')
    assert pick['filename'].startswith('UD-Q4_K_M/')
    assert pick['shard_count'] == 2
    assert pick['size_gb'] > 30


def test_default_option_without_preference_skips_sidecars():
    options = build_download_options([FILES[0], FILES[1], FILES[2], FILES[3]])
    pick = default_download_option(options)
    assert pick['filename'].startswith('UD-Q4_K_M/')
