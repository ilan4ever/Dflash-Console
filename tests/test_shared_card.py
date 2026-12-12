"""Models that live beside others on one card: the 90% budget and idle unload."""

from __future__ import annotations

import json

import pytest

import core.external_launchers as launchers
from core import shared_card
from core.config import normalize_server
from core.gpu_ownership import GpuOwnershipConflict, enforce_gpu_ownership
from core.server_boot import _launch_signature

UUID = 'GPU-00000000-1111-2222-3333-444444444444'
ENTRY = {
    'id': 'side', 'label': 'Side', 'port': 8911, 'model_id': 'side', 'gpu_device': '0',
    'share_gpu': True, 'vram_need_mib': 17000, 'idle_unload_minutes': 10,
}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    shared_card.reset_for_tests()
    card = {'used_mib': 26000, 'total_mib': 49140, 'uuid': UUID}
    monkeypatch.setattr(shared_card, 'card_memory', lambda index=0: dict(card))
    monkeypatch.setattr(shared_card, 'loaded_model_ids', lambda api_url: [])
    yield card
    shared_card.reset_for_tests()


def test_config_keeps_the_shared_card_fields():
    row = normalize_server(ENTRY)
    assert row['share_gpu'] is True and row['vram_need_mib'] == 17000


def test_load_fits_beside_other_engines_without_stopping_them(_clean):
    stopped: list[str] = []
    cfg = {'servers': [ENTRY], 'hardware_settings': {'gpu_ownership_policy': 'auto_switch'}}
    result = enforce_gpu_ownership(
        normalize_server(ENTRY), cfg=cfg, target_server_id='side',
        unload_console_engine=lambda sid: stopped.append(sid) or True,
    )
    assert result['released_console_engines'] == [] and stopped == []


def test_load_over_90_percent_is_refused_with_why(_clean):
    _clean['used_mib'] = 30000  # 30000 + 17000 > 44226
    with pytest.raises(GpuOwnershipConflict) as caught:
        enforce_gpu_ownership(normalize_server(ENTRY), cfg={'servers': [ENTRY]}, target_server_id='side')
    assert caught.value.detail['error'] == 'vram_budget'
    assert '90%' in caught.value.detail['message'] and '30000' in caught.value.detail['message']


def test_a_model_already_in_memory_is_not_refused(_clean, monkeypatch):
    _clean['used_mib'] = 43000
    monkeypatch.setattr(shared_card, 'loaded_model_ids', lambda api_url: ['side'])
    assert shared_card.server_refusal(normalize_server(ENTRY)) is None


def test_two_loads_at_once_cannot_both_claim_the_same_room(_clean):
    assert shared_card.claim('a', 0, 12000) is None
    assert shared_card.claim('b', 0, 12000)['error'] == 'vram_budget'
    shared_card.release('a')
    assert shared_card.claim('b', 0, 12000) is None


def test_no_card_reading_means_no_load(monkeypatch):
    monkeypatch.setattr(shared_card, 'card_memory', lambda index=0: None)
    assert shared_card.claim('a', 0, 1000)['error'] == 'vram_budget'


def test_console_does_the_idle_unload_so_no_request_can_reload_it():
    signature = _launch_signature(normalize_server(ENTRY), {'main_gpu': 0})
    assert signature['idle_unload_seconds'] == 0


def test_idle_server_model_is_unloaded_after_ten_minutes(monkeypatch):
    unloaded: list[str] = []
    monkeypatch.setattr(shared_card, 'loaded_model_ids', lambda api_url: ['side'])
    monkeypatch.setattr(shared_card, 'engine_busy', lambda server: False)
    monkeypatch.setattr(shared_card, '_unload_server', lambda server: unloaded.append(server['id']))
    monkeypatch.setattr(launchers, 'launchers', lambda: [])
    other = {'id': 'other', 'port': 8912, 'idle_unload_minutes': 10}
    cfg = {'servers': [ENTRY, other]}

    shared_card.tick_idle(cfg, now=1000.0)          # first sight: start the clock
    shared_card.tick_idle(cfg, now=1500.0)
    assert unloaded == []
    shared_card.touch('side', now=1500.0)           # a call counts as activity
    shared_card.tick_idle(cfg, now=1700.0)
    assert unloaded == []
    shared_card.tick_idle(cfg, now=2101.0)
    assert unloaded == ['side']


def test_a_busy_model_is_not_unloaded(monkeypatch):
    unloaded: list[str] = []
    monkeypatch.setattr(shared_card, 'loaded_model_ids', lambda api_url: ['side'])
    monkeypatch.setattr(shared_card, 'engine_busy', lambda server: False)
    monkeypatch.setattr(shared_card, '_unload_server', lambda server: unloaded.append(server['id']))
    monkeypatch.setattr(launchers, 'launchers', lambda: [])
    cfg = {'servers': [ENTRY]}
    shared_card.tick_idle(cfg, now=1000.0)
    shared_card.begin_call('side')                  # a long stream through the Console
    shared_card.tick_idle(cfg, now=5000.0)
    assert unloaded == []


def _strata(tmp_path) -> dict:
    base = tmp_path / 'base.json'
    base.write_text(json.dumps({
        'exe': 'strata-dsv41.exe', 'args': ['--pack', 'D:/pack', '--tp', '1'], 'gpu': 0,
        'lib_dirs': ['C:/gone'], 'port': 8080, 'log': 'x.log',
    }), encoding='utf-8')
    return {
        'id': 'strata-deepseek', 'kind': 'strata', 'command': 'python',
        'args': ['serve/server.py', '--engine', 'strata', '--config', str(tmp_path / 'run.json'), '--port', '8190'],
        'config': str(tmp_path / 'run.json'), 'config_base': str(base), 'cwd': str(tmp_path),
        'port': 8190, 'health_url': 'http://127.0.0.1:8190/health',
        'share_gpu': True, 'vram_need_mib': 14000, 'gpu_index': 0, 'idle_unload_minutes': 10,
        'engine_args': ['--ssd-cache', '24', '--cpu-threads', '12'],
        'reserve_over_used_mib': 7000, 'lib_dirs': ['C:/dev/libs'],
    }


def _fake_start(tmp_path, monkeypatch, entry):
    started: list[dict] = []

    class _Process:
        pid = 1

        def poll(self):
            return None

    def popen(argv, **kwargs):
        started.append({'argv': argv, 'env': kwargs.get('env'),
                        'config': json.loads((tmp_path / 'run.json').read_text(encoding='utf-8'))})
        return _Process()

    monkeypatch.setattr(launchers, 'get_launcher', lambda lid: dict(entry))
    monkeypatch.setattr(launchers, 'set_parallel', lambda lid, n: dict(entry))
    monkeypatch.setattr(launchers, '_http_json', lambda *a, **k: None)
    monkeypatch.setattr(launchers, '_processes_for', lambda row: [])
    monkeypatch.setattr(launchers, 'LOG_DIR', tmp_path)
    monkeypatch.setattr(launchers.subprocess, 'Popen', popen)
    monkeypatch.setattr(launchers, '_STARTING', {})

    def no_ownership(row):
        raise AssertionError('a shared-card launcher uses the 90% budget, not ownership')

    monkeypatch.setattr(launchers, '_dflash_ownership_check', no_ownership)
    return started


def test_reserve_is_measured_at_every_load(tmp_path, monkeypatch, _clean):
    entry = _strata(tmp_path)
    started = _fake_start(tmp_path, monkeypatch, entry)
    for used in (26000, 4000):
        _clean['used_mib'] = used
        launchers._STARTING.clear()
        assert launchers.start('strata-deepseek', wait=False)['success'] is True

    first, second = (row['config'] for row in started)
    assert first['args'][-2:] == ['--reserve-mib', '33000']
    assert second['args'][-2:] == ['--reserve-mib', '11000']
    assert first['args'][:4] == ['--pack', 'D:/pack', '--tp', '1']
    assert first['args'][4:8] == ['--ssd-cache', '24', '--cpu-threads', '12']
    assert first['lib_dirs'] == ['C:/dev/libs'] and first['port'] == 8190
    assert first['env']['CUDA_VISIBLE_DEVICES'] == UUID
    assert started[0]['env']['CUDA_VISIBLE_DEVICES'] == UUID


def test_launcher_load_over_budget_or_on_another_card_starts_nothing(tmp_path, monkeypatch, _clean):
    entry = _strata(tmp_path)
    started = _fake_start(tmp_path, monkeypatch, entry)
    result = launchers.start('strata-deepseek', wait=False, gpu_device='1')
    assert result['success'] is False and 'GPU 0' in result['error']
    _clean['used_mib'] = 40000
    result = launchers.start('strata-deepseek', wait=False)
    assert result['success'] is False and result['error_code'] == 'vram_budget'
    assert '90%' in result['error'] and started == []


def test_idle_launcher_is_stopped_after_ten_minutes(tmp_path, monkeypatch):
    entry = _strata(tmp_path)
    stopped: list[str] = []
    monkeypatch.setattr(launchers, 'launchers', lambda: [entry, {'id': 'strata', 'port': 8080}])
    monkeypatch.setattr(launchers, '_http_json', lambda *a, **k: {'loaded': True})
    monkeypatch.setattr(launchers, 'stop', lambda lid: stopped.append(lid) or {'success': True})
    monkeypatch.setattr(shared_card, 'launcher_busy', lambda row: False)
    shared_card.tick_idle({'servers': []}, now=1000.0)
    shared_card.tick_idle({'servers': []}, now=1599.0)
    assert stopped == []
    shared_card.tick_idle({'servers': []}, now=1601.0)
    assert stopped == ['strata-deepseek']


def test_each_strata_server_and_engine_is_credited_to_its_own_launcher(tmp_path, monkeypatch):
    qwen = {'id': 'strata', 'kind': 'strata', 'config': 'C:\\dev\\Strata\\qwen.json'}
    deep = _strata(tmp_path)
    (tmp_path / 'run.json').write_text(
        json.dumps({'exe': 'C:\\e\\strata-dsv41.exe', 'args': ['--pack', 'D:\\packs\\deep']}), encoding='utf-8')
    monkeypatch.setattr(launchers, 'launchers', lambda: [qwen, deep])
    server = launchers.launcher_for_process(
        process_name='python.exe', command_line=f'python server.py --engine strata --config {deep["config"]}')
    engine = launchers.launcher_for_process(
        process_name='C:\\e\\strata-dsv41.exe', command_line='strata-dsv41.exe --pack D:\\packs\\deep --serve')
    other = launchers.launcher_for_process(
        process_name='strata.exe', command_line='strata.exe --serve')
    assert (server['id'], engine['id'], other['id']) == ('strata-deepseek', 'strata-deepseek', 'strata')


def test_shared_card_engine_is_not_disabled_as_a_duplicate(monkeypatch):
    """A shared-card copy of another engine's model survives a Console start (12 Dec 2026)."""
    from core import engine_state, server_boot

    monkeypatch.setattr(
        server_boot, 'validate_dflash_stack',
        lambda server, **kwargs: {'valid': True, 'target_path': 'C:/m/q.gguf', 'draft_path': ''},
    )
    owner = {'id': 'owner-dflash', 'profile': 'qwen-dflash', 'enabled': True, 'engine_on': True,
             'target_path': 'C:/m/q.gguf'}
    copy = {**owner, 'id': 'a-shared-copy', 'share_gpu': True}
    for rows in ([dict(owner), dict(copy)], [dict(copy), dict(owner)]):
        report = server_boot.repair_dflash_servers({'servers': rows})
        assert report['duplicates'] == []
        assert all(row['enabled'] and row['engine_on'] for row in rows)

    monkeypatch.setattr(engine_state, '_restore_target_path', lambda server, cfg: 'C:/m/q.gguf')
    assert engine_state._restore_duplicate_groups([owner, copy], {}) == {}
