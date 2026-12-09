"""Per-engine tensor split: an 'auto' engine can carry its own layer split."""

from core.config import normalize_server, normalize_tensor_split
from core.gpu_devices import resolve_role_gpu_launch_params

GPUS = [
    {'index': 0, 'name': 'NVIDIA GeForce RTX 4090 D', 'vram_gb': 48.0, 'vram_free_gb': 25.0},
    {'index': 1, 'name': 'NVIDIA TITAN RTX', 'vram_gb': 24.0, 'vram_free_gb': 21.0},
]
HW = {'gpu_strategy': 'split_by_vram', 'enabled_gpu_indices': [0, 1]}


def test_normalize_tensor_split_values():
    assert normalize_tensor_split('1,1') == '0.5000,0.5000'
    assert normalize_tensor_split([3, 1]) == '0.7500,0.2500'
    assert normalize_tensor_split('0.52; 0.48') == '0.5200,0.4800'
    for bad in ('', None, '1', 'a,b', '-1,2', '0,0'):
        assert normalize_tensor_split(bad) == ''


def test_normalize_server_keeps_valid_split_and_drops_cleared():
    base = {'id': 'q', 'port': 8095}
    assert normalize_server({**base, 'tensor_split': '1,1'})['tensor_split'] == '0.5000,0.5000'
    assert 'tensor_split' not in normalize_server({**base, 'tensor_split': ''})


def test_auto_engine_uses_its_own_split():
    launch = resolve_role_gpu_launch_params(
        'auto', model_id='qwen3.8-27b-q6', gpus=GPUS, hardware=HW,
        context_size=65536, required_gb=33.0, tensor_split='0.45,0.55',
    )
    assert launch['split_mode'] == 'layer'
    assert launch['tensor_split'] == '0.4500,0.5500'
    assert launch['main_gpu'] == 1  # largest share hosts draft + mmproj


def test_split_ignored_for_pinned_gpu_or_wrong_count():
    pinned = resolve_role_gpu_launch_params(
        '0', model_id='qwen3.8-27b-q6', gpus=GPUS, hardware=HW, tensor_split='1,1',
    )
    assert pinned['split_mode'] == 'none' and pinned['main_gpu'] == 0
    wrong = resolve_role_gpu_launch_params(
        'auto', model_id='small-1b', gpus=GPUS, hardware=HW, tensor_split='1,1,1',
    )
    assert wrong['tensor_split'] != '0.3333,0.3333,0.3333'


def test_split_with_one_zero_share_means_single_gpu():
    launch = resolve_role_gpu_launch_params(
        'auto', model_id='qwen3.8-27b-q6', gpus=GPUS, hardware=HW, tensor_split='0,1',
    )
    assert launch == {'gpu_device': 'auto', 'main_gpu': 1, 'split_mode': 'none', 'tensor_split': ''}


def test_router_preset_gets_the_engine_split(tmp_path, monkeypatch):
    from core.model_presets import write_server_preset

    gguf = tmp_path / 'qwen-27b.gguf'
    gguf.write_bytes(b'fake')
    monkeypatch.setattr('core.model_presets.PRESET_DIR', tmp_path / 'presets')
    monkeypatch.setattr('core.gpu_devices.query_gpu_devices', lambda: list(GPUS))
    path = write_server_preset(
        {
            'id': 'qwen', 'model_id': 'qwen-27b', 'profile': 'generic-ar',
            'context_size': 8192, 'load_settings': {}, 'gpu_device': 'auto',
            'tensor_split': '0.5000,0.5000',
        },
        cfg={'hardware_settings': HW},
        target_path=str(gguf), model_id='qwen-27b', profile='generic-ar', use_draft=False,
    )
    text = path.read_text(encoding='utf-8')
    assert 'split-mode = layer' in text
    assert 'tensor-split = 0.5000,0.5000' in text
