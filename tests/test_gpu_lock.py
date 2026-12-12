"""Engine GPU locks and reserved cards."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core import gpu_lock, gpu_relief
from core.config import normalize_hardware_settings, normalize_server
from core.gpu_devices import resolve_role_gpu_launch_params

GPUS = [
    {'index': 0, 'name': 'NVIDIA GeForce RTX 4090 D', 'vram_gb': 24.0, 'vram_free_gb': 3.0},
    {'index': 1, 'name': 'NVIDIA TITAN RTX', 'vram_gb': 24.0, 'vram_free_gb': 22.0},
]
HARDWARE = {'reserved_gpu_indices': [1], 'reserved_gpu_label': 'dictation'}
LOCKED = {'id': 'gemma', 'port': 8908, 'gpu_device': '0', 'gpu_locked': True}


def test_settings_keep_the_lock_and_the_reserved_card():
    assert normalize_server(LOCKED)['gpu_locked'] is True
    hw = normalize_hardware_settings(HARDWARE)
    assert (hw['reserved_gpu_indices'], hw['reserved_gpu_label']) == ([1], 'dictation')


@pytest.mark.parametrize('strategy', ['single_largest', 'split_by_vram', 'split_evenly'])
@pytest.mark.parametrize('tensor_split', ['', '0.5,0.5'])
def test_auto_never_puts_a_large_model_on_the_reserved_card(strategy, tensor_split):
    launch = resolve_role_gpu_launch_params(
        'auto', model_id='gemma-31b', gpus=GPUS, required_gb=20.0,
        hardware={**HARDWARE, 'gpu_strategy': strategy}, tensor_split=tensor_split,
    )
    assert (launch['main_gpu'], launch['split_mode']) == (0, 'none')


def test_auto_may_still_put_a_small_model_on_the_reserved_card():
    full = [{**GPUS[0], 'vram_free_gb': 0.5}, GPUS[1]]
    launch = resolve_role_gpu_launch_params(
        'auto', model_id='nomic', gpus=full, required_gb=0.3, hardware=HARDWARE,
    )
    assert launch['main_gpu'] == 1


def test_locked_engine_refuses_a_repin_request():
    assert gpu_lock.lock_refusal(LOCKED, '0') is None
    assert gpu_lock.lock_refusal(LOCKED, None) is None
    for wanted in ('1', 'auto'):
        assert gpu_lock.lock_refusal(LOCKED, wanted)['error'] == 'gpu_locked'
    with pytest.raises(gpu_lock.GpuPlacementRefused):
        gpu_lock.check_engine_patch(LOCKED, {'gpu_device': '1'}, cfg={})
    gpu_lock.check_engine_patch(LOCKED, {'gpu_device': '1', 'gpu_locked': False}, cfg={})


def test_reserved_card_refuses_large_and_unsized_models_only():
    assert gpu_lock.reserved_refusal(HARDWARE, '1', 20.0)['error'] == 'gpu_reserved'
    assert gpu_lock.reserved_refusal(HARDWARE, '1', None)['error'] == 'gpu_reserved'
    assert gpu_lock.reserved_refusal(HARDWARE, '1', 0.14) is None
    assert gpu_lock.reserved_refusal(HARDWARE, '0', 20.0) is None
    assert gpu_lock.reserved_refusal(HARDWARE, 'auto', 20.0) is None


def test_relief_leaves_a_locked_engine_alone():
    cfg = {'servers': [dict(LOCKED)], 'hardware_settings': HARDWARE}
    rows = [{'id': 'gemma', 'gpu_index': 0, 'estimated_gb': 20.0}]
    with patch.object(gpu_relief, 'count_loaded_console_engines', return_value=(1, rows)), \
         patch.object(gpu_relief, 'save_config') as save:
        assert gpu_relief._relief_candidates(
            cfg, stalled_server_id='other', stalled_gpu_index=0, generating_ids=set(),
        ) == []
        assert gpu_relief._set_server_gpu_device(cfg, 'gemma', 1) is False
    save.assert_not_called()
    assert cfg['servers'][0]['gpu_device'] == '0'


def test_relief_never_moves_a_large_model_to_the_reserved_card():
    gpus = [{'index': 1, 'vram_total_gb': 24.0, 'vram_used_gb': 1.0}]
    cfg = {'hardware_settings': HARDWARE}
    assert gpu_relief._pick_alternate_gpu(cfg, exclude_index=0, required_gb=10.0, gpus=gpus) is None


def test_relief_never_moves_a_small_model_to_the_reserved_card():
    # nomic-embed (0.24 GB) was picked for GPU 1 while the card was reserved.
    cfg = {'hardware_settings': {'reserved_gpu_indices': [1], 'enabled_gpu_indices': [0, 1]}}
    gpus = [{'index': 1, 'vram_total_gb': 24.0, 'vram_used_gb': 2.0}]
    assert gpu_relief._pick_alternate_gpu(cfg, exclude_index=0, required_gb=0.24, gpus=gpus) is None


def test_runtime_on_auto_is_sent_to_a_free_card(tmp_path):
    model = tmp_path / 'model.bin'
    model.write_bytes(b'x')
    cfg = {'hardware_settings': HARDWARE}
    with patch.object(gpu_lock, 'path_size_gb', return_value=8.0), \
         patch('core.gpu_devices.query_gpu_devices', return_value=GPUS):
        assert gpu_lock.runtime_gpu_choice(cfg, requested=None, configured='auto', model_path=str(model)) == '0'
        with pytest.raises(gpu_lock.GpuPlacementRefused):
            gpu_lock.runtime_gpu_choice(cfg, requested='1', configured='', model_path=str(model))


def test_api_refuses_a_repin_of_a_locked_engine():
    from fastapi.testclient import TestClient

    import api.app as app_module

    cfg = {'servers': [dict(LOCKED)], 'hardware_settings': HARDWARE}
    with patch.object(app_module, 'load_config', return_value=cfg), \
         patch.object(app_module, '_save_config_checked') as save:
        client = TestClient(app_module.app, client=('127.0.0.1', 5000), base_url='http://127.0.0.1')
        response = client.patch('/api/servers/gemma', json={'gpu_device': '1'})
    assert response.status_code == 409, response.text
    assert 'locked' in response.text
    save.assert_not_called()


def test_node_borrow_refuses_a_reserved_titan():
    from core.node_borrow import remote_load_plan

    state = {'gpus': [{'index': 1, 'name': 'NVIDIA TITAN RTX', 'vram_free_gb': 22.0, 'reserved_for': 'dictation'}]}
    row = {'server_id': 'q', 'gpu_device': '1', 'size_gb': 10.0}
    ok, why = remote_load_plan(state, row, {'allow_remote_load': True})
    assert not ok and 'reserved for dictation' in why


def test_engine_off_the_reserved_card_cannot_see_it(monkeypatch):
    from core import gpu_devices
    from core.gpu_lock import hidden_reserved_env

    monkeypatch.setattr(gpu_devices, 'query_gpu_devices', lambda: [{'index': 0}, {'index': 1}])
    hardware = {'reserved_gpu_indices': [1]}

    assert hidden_reserved_env(hardware, 0, 'none') == {
        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
        'CUDA_VISIBLE_DEVICES': '0',
    }
    # An engine placed on the reserved card (a small one) keeps seeing it.
    assert hidden_reserved_env(hardware, 1, 'none') == {}
    # Nothing reserved, or a split launch: untouched.
    assert hidden_reserved_env({}, 0, 'none') == {}
    assert hidden_reserved_env(hardware, 0, 'layer') == {}
    # Hiding a lower card would renumber --main-gpu, so it is left alone.
    assert hidden_reserved_env({'reserved_gpu_indices': [0]}, 1, 'none') == {}


def test_router_spawn_passes_the_hidden_env(monkeypatch, tmp_path):
    from core import config, gpu_devices, server_boot

    monkeypatch.setattr(gpu_devices, 'query_gpu_devices', lambda: [{'index': 0}, {'index': 1}])
    monkeypatch.setattr(config, 'load_config', lambda: {'hardware_settings': {'reserved_gpu_indices': [1]}})
    seen = {}
    monkeypatch.setattr(server_boot, '_spawn_detached', lambda cmd, **kwargs: seen.update(kwargs))
    signature = dict.fromkeys(
        ['context', 'idle_unload_seconds', 'gpu_layers', 'cpu_threads', 'eval_batch_size',
         'physical_batch_size', 'flash_attention', 'parallel_slots'], 1,
    )
    signature.update(main_gpu=0, split_mode='none', tensor_split='')

    server_boot._spawn_router(
        {'id': 'x', 'port': 1, 'host': '127.0.0.1', 'profile': 'gemma-chat'},
        preset_path=tmp_path / 'p.ini', signature=signature, log_path=tmp_path / 'x.log',
    )

    assert seen['env']['CUDA_VISIBLE_DEVICES'] == '0'


# Ilan, 12 Dec 2026 17:32: one named engine may use the reserved card.
ALLOW = {**HARDWARE, 'reserved_allow_server_ids': ['nexus-qwen38-rco']}
ALLOWED = {
    'id': 'nexus-qwen38-rco', 'port': 8912, 'gpu_device': '0', 'gpu_locked': True,
    'target_path': 'C:/models/rco.gguf',
}


def test_settings_keep_the_allow_list_clean():
    hw = normalize_hardware_settings(
        {**HARDWARE, 'reserved_allow_server_ids': [' nexus-qwen38-rco ', '', None, 'nexus-qwen38-rco']},
    )
    assert hw['reserved_allow_server_ids'] == ['nexus-qwen38-rco']
    assert hw['reserved_gpu_indices'] == [1]
    assert normalize_hardware_settings(HARDWARE)['reserved_allow_server_ids'] == []
    assert normalize_hardware_settings({'reserved_allow_server_ids': 'gemma'})['reserved_allow_server_ids'] == []


def test_only_a_listed_engine_passes_the_reserved_card():
    assert gpu_lock.reserved_refusal(ALLOW, '1', 16.0, ALLOWED) is None
    assert gpu_lock.reserved_refusal(ALLOW, '1', 16.0, LOCKED)['error'] == 'gpu_reserved'
    assert gpu_lock.reserved_refusal(ALLOW, '1', 16.0)['error'] == 'gpu_reserved'
    assert gpu_lock.reserved_refusal(ALLOW, '1', None)['error'] == 'gpu_reserved'
    assert gpu_lock.reserved_refusal(ALLOW, '1', None, LOCKED)['error'] == 'gpu_reserved'
    assert gpu_lock.reserved_refusal(HARDWARE, '1', 16.0, ALLOWED)['error'] == 'gpu_reserved'


def test_listed_engine_may_not_bring_another_model_along():
    assert gpu_lock.reserved_refusal(ALLOW, '1', 16.0, ALLOWED, model_path=ALLOWED['target_path']) is None
    other = gpu_lock.reserved_refusal(ALLOW, '1', 16.0, ALLOWED, model_path='C:/models/other.gguf')
    assert other['error'] == 'gpu_reserved'


def test_engine_patch_moves_only_a_listed_engine_to_the_reserved_card():
    move = {'gpu_device': '1', 'gpu_locked': False}
    cfg = {'hardware_settings': ALLOW}
    with patch.object(gpu_lock, 'server_model_size_gb', return_value=16.0):
        gpu_lock.check_engine_patch(ALLOWED, move, cfg=cfg)
        with pytest.raises(gpu_lock.GpuPlacementRefused):
            gpu_lock.check_engine_patch(LOCKED, move, cfg=cfg)


def test_changing_only_the_allow_list_reloads_no_engine():
    from fastapi.testclient import TestClient

    import api.app as app_module
    from core import hardware_apply

    cfg = {'servers': [], 'hardware_settings': dict(HARDWARE)}
    with patch.object(app_module, 'load_config', return_value=cfg), \
         patch.object(app_module, '_save_config_checked'), \
         patch.object(hardware_apply, 'hardware_reload_plan', return_value={}) as plan:
        client = TestClient(app_module.app, client=('127.0.0.1', 5000), base_url='http://127.0.0.1')
        response = client.patch('/api/hardware', json={'reserved_allow_server_ids': ['nexus-qwen38-rco']})
    assert response.status_code == 200, response.text
    assert response.json()['hardware_settings']['reserved_allow_server_ids'] == ['nexus-qwen38-rco']
    assert plan.call_args.kwargs['force_reload'] is False
