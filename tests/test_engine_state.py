from __future__ import annotations

import json
from pathlib import Path

import pytest

import core.config as config
import core.engine_state as engine_state


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / 'config.json'
    path.write_text(
        json.dumps({
            'ui_port': 8900,
            'lazy_router_start': False,
            'servers': [{
                'id': 'gemma-31b-dflash',
                'enabled': True,
                'host': '127.0.0.1',
                'port': 8090,
                'api_url': 'http://127.0.0.1:8090/v1',
                'model_id': 'demo',
                'engine_on': True,
            }],
        }),
        encoding='utf-8',
    )
    monkeypatch.setattr(config, 'CONFIG_PATH', path)
    return path


def test_console_pipeline_active_reflects_engine_on(config_file: Path):
    assert engine_state.console_pipeline_active() is True
    engine_state.note_user_stopped('gemma-31b-dflash')
    assert engine_state.console_pipeline_active() is False


def test_engine_standby_http_error_shape():
    detail = engine_state.engine_standby_http_error()
    assert detail['error']['reason'] == 'engine_off'
    assert 'Engines tab' in detail['error']['message']


def test_runtime_saved_in_config(config_file: Path):
    engine_state.note_engine_on('gemma-31b-dflash')
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    row = saved['servers'][0]
    assert row['engine_on'] is True
    assert 'checkpoint_loaded' not in row


def test_stop_clears_config(config_file: Path):
    engine_state.note_engine_on('gemma-31b-dflash')
    engine_state.note_user_stopped('gemma-31b-dflash')
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    row = saved['servers'][0]
    assert row['engine_on'] is False


def test_restore_stops_orphan_listener_when_saved_off(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    engine_state.note_user_stopped('gemma-31b-dflash')
    stop_calls: list[str] = []

    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(engine_state, 'probe_models', lambda api_url: ['demo-model'])
    monkeypatch.setattr(
        'core.server_boot.adopt_running_engine',
        lambda *args, **kwargs: {'success': True, 'adopted': True},
    )
    monkeypatch.setattr(
        'core.runtime.stop_server',
        lambda *args, **kwargs: stop_calls.append('stop') or {'success': True},
    )

    results = engine_state.restore_engines()
    assert results[0]['action'] == 'stopped_orphan'
    assert stop_calls == ['stop']
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    assert saved['servers'][0]['engine_on'] is False


def test_restore_skips_when_engine_off(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    engine_state.note_user_stopped('gemma-31b-dflash')
    calls: list[str] = []

    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.server_boot.start_router_listener',
        lambda *args, **kwargs: calls.append('start') or {'success': True},
    )

    results = engine_state.restore_engines()
    assert results[0]['action'] == 'skipped_engine_off'
    assert calls == []


def test_release_and_stop_all_managed_engines(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    release_calls: list[str] = []
    stop_calls: list[str] = []

    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(
        engine_state,
        'release_gpu_checkpoints',
        lambda server: release_calls.append(str(server.get('id'))) or {'success': True, 'unloaded': True, 'models': ['demo-model']},
    )
    monkeypatch.setattr(
        'core.runtime.stop_server',
        lambda **kwargs: stop_calls.append(str(kwargs.get('port'))) or {'success': True, 'stopped': True},
    )

    results = engine_state.release_and_stop_all_managed_engines()
    assert len(results) == 1
    assert results[0]['server_id'] == 'gemma-31b-dflash'
    assert release_calls == ['gemma-31b-dflash']
    assert stop_calls == ['8090']


def test_restore_adopts_loaded_checkpoint_on_console_boot(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(engine_state, 'probe_models', lambda api_url: ['demo-model'])
    monkeypatch.setattr(
        'core.server_boot.adopt_running_engine',
        lambda *args, **kwargs: {'success': True, 'adopted': True},
    )
    release_calls: list[str] = []
    monkeypatch.setattr(
        engine_state,
        'release_gpu_checkpoints',
        lambda *args, **kwargs: release_calls.append('release') or {'unloaded': True, 'models': ['demo-model']},
    )

    results = engine_state.restore_engines()
    assert results[0]['action'] == 'adopted_idle'
    assert results[0]['models'] == ['demo-model']
    assert release_calls == ['release']
    assert results[0]['release']['unloaded'] is True
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    assert saved['servers'][0]['engine_on'] is True


def test_restore_starts_listener_without_loading_checkpoint(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    listen_calls: list[str] = []

    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.server_boot.start_router_listener',
        lambda *args, **kwargs: listen_calls.append('listen') or {'success': True},
    )

    results = engine_state.restore_engines()
    assert listen_calls == ['listen']
    assert results[0]['action'] == 'restarted_listener'


def test_restore_adopts_idle_listener_without_checkpoint(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    stop_calls: list[str] = []

    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(engine_state, 'probe_models', lambda api_url: [])
    monkeypatch.setattr(
        'core.server_boot.adopt_running_engine',
        lambda *args, **kwargs: {'success': True, 'adopted': True},
    )
    monkeypatch.setattr(
        'core.runtime.stop_server',
        lambda *args, **kwargs: stop_calls.append('stop') or {'success': True},
    )

    results = engine_state.restore_engines()
    assert results[0]['action'] == 'adopted_idle'
    assert stop_calls == []
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    assert saved['servers'][0]['engine_on'] is True


def test_restore_starts_armed_embedding_server_on_boot(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved['servers'][0].update({
        'profile': 'nomic-embed',
        'engine_mode': 'embedding',
        'model_id': 'nomic-embed-text',
    })
    config_file.write_text(json.dumps(saved), encoding='utf-8')

    embedding_calls: list[str] = []
    router_calls: list[str] = []
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.embedding_server.start_embedding_server',
        lambda *args, **kwargs: embedding_calls.append('embedding') or {'success': True},
    )
    monkeypatch.setattr(
        'core.server_boot.start_router_listener',
        lambda *args, **kwargs: router_calls.append('router') or {'success': True},
    )

    results = engine_state.restore_engines()

    assert results[0]['action'] == 'started_embedding'
    assert embedding_calls == ['embedding']
    assert router_calls == []


def test_restore_skips_duplicate_target_paths(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved['servers'].append({
        'id': 'gemma-31b-dflash-copy',
        'enabled': True,
        'host': '127.0.0.1',
        'port': 8091,
        'api_url': 'http://127.0.0.1:8091/v1',
        'model_id': 'demo',
        'engine_on': True,
        'target_path': r'C:\models\demo.gguf',
    })
    saved['servers'][0]['target_path'] = r'C:\models\demo.gguf'
    config_file.write_text(json.dumps(saved), encoding='utf-8')

    starts: list[str] = []
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.server_boot.start_router_listener',
        lambda server, **kwargs: starts.append(str(server.get('id'))) or {'success': True},
    )
    monkeypatch.setattr(
        'core.server_boot.resolve_load_target_path',
        lambda server, **kwargs: str(server.get('target_path') or ''),
    )

    results = engine_state.restore_engines()
    actions = {row['server_id']: row['action'] for row in results}
    assert actions['gemma-31b-dflash'] == 'restarted_listener'
    assert actions['gemma-31b-dflash-copy'] == 'skipped_duplicate_target'
    assert starts == ['gemma-31b-dflash']


def test_restore_starts_embedding_even_when_port_is_closed(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved['servers'][0].update({
        'profile': 'nomic-embed',
        'engine_mode': 'embedding',
        'model_id': 'nomic-embed-text',
    })
    config_file.write_text(json.dumps(saved), encoding='utf-8')

    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    embedding_calls: list[str] = []
    monkeypatch.setattr(
        'core.embedding_server.start_embedding_server',
        lambda *args, **kwargs: embedding_calls.append('embedding') or {'success': True},
    )

    results = engine_state.restore_engines()
    assert results[0]['action'] == 'started_embedding'
    assert embedding_calls == ['embedding']


def _update_first_server(config_file: Path, **updates) -> None:
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved['servers'][0].update(updates)
    config_file.write_text(json.dumps(saved), encoding='utf-8')


def test_restore_embedding_resets_stale_caller_to_console(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    # Yesterday's embedding client must not own the card after a Console boot.
    _update_first_server(
        config_file,
        profile='nomic-embed',
        engine_mode='embedding',
        model_id='nomic-embed-text',
        loaded_by='OneVoice AI',
        component_key='onevoice.embedding',
        component_label='OneVoice AI',
        component_role='embedding',
    )
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.embedding_server.start_embedding_server',
        lambda *args, **kwargs: {'success': True},
    )

    results = engine_state.restore_engines()

    assert results[0]['action'] == 'started_embedding'
    row = json.loads(config_file.read_text(encoding='utf-8'))['servers'][0]
    assert row['loaded_by'] == 'DFlash Console'
    assert 'component_key' not in row
    assert 'component_label' not in row
    assert 'component_role' not in row


def test_restore_adopted_idle_engine_clears_stale_caller(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    _update_first_server(
        config_file,
        loaded_by='OneVoice AI',
        component_key='onevoice.ocr',
        component_label='OneVoice OCR',
        component_role='image_ocr',
    )
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(engine_state, 'probe_models', lambda api_url: [])
    monkeypatch.setattr(
        'core.server_boot.adopt_running_engine',
        lambda *args, **kwargs: {'success': True, 'adopted': True},
    )

    results = engine_state.restore_engines()

    assert results[0]['action'] == 'adopted_idle'
    row = json.loads(config_file.read_text(encoding='utf-8'))['servers'][0]
    assert row.get('loaded_by', '') == ''
    assert 'component_key' not in row


def test_restore_keeps_loaded_checkpoint_when_keep_on_exit(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    """API restart with keep_models_loaded_on_exit: a loaded model stays loaded."""
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved['keep_models_loaded_on_exit'] = True
    config_file.write_text(json.dumps(saved), encoding='utf-8')
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(engine_state, 'probe_models', lambda api_url: ['demo-model'])
    monkeypatch.setattr(
        'core.server_boot.adopt_running_engine',
        lambda *args, **kwargs: {'success': True, 'adopted': True},
    )
    release_calls: list[str] = []
    monkeypatch.setattr(
        engine_state,
        'release_gpu_checkpoints',
        lambda *args, **kwargs: release_calls.append('release') or {'unloaded': True},
    )

    results = engine_state.restore_engines()
    assert results[0]['action'] == 'adopted_loaded'
    assert results[0]['models'] == ['demo-model']
    assert release_calls == []
    assert json.loads(config_file.read_text(encoding='utf-8'))['servers'][0]['engine_on'] is True


def test_restore_never_loads_a_model_at_start(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    """Ilan 16 Dec 2026: models load only when a client asks, never at Console start."""
    def boom(*args, **kwargs):
        raise AssertionError('a model load was called during Console start')

    monkeypatch.setattr('core.server_boot.load_server_checkpoint', boom)
    monkeypatch.setattr('core.server_boot.load_model', boom, raising=False)
    monkeypatch.setattr('core.runtime.load_model', boom, raising=False)
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.server_boot.start_router_listener',
        lambda *args, **kwargs: {'success': True},
    )
    results = engine_state.restore_engines()
    assert [r['action'] for r in results] == ['restarted_listener']


def test_lazy_router_start_defers_listeners_until_a_client_asks(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved['lazy_router_start'] = True
    config_file.write_text(json.dumps(saved), encoding='utf-8')
    calls: list[str] = []
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.server_boot.start_router_listener',
        lambda *args, **kwargs: calls.append('listen') or {'success': True},
    )
    results = engine_state.restore_engines()
    assert calls == []
    assert results[0]['action'] == 'lazy_listener_deferred'


def test_lazy_router_start_still_adopts_a_running_listener(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved['lazy_router_start'] = True
    config_file.write_text(json.dumps(saved), encoding='utf-8')
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: True)
    monkeypatch.setattr(engine_state, 'probe_models', lambda api_url: [])
    monkeypatch.setattr(
        'core.server_boot.adopt_running_engine',
        lambda *args, **kwargs: {'success': True, 'adopted': True},
    )
    results = engine_state.restore_engines()
    assert results[0]['action'] == 'adopted_idle'


def test_lazy_router_start_is_the_default(config_file: Path, monkeypatch: pytest.MonkeyPatch):
    """Ilan 16 Dec 2026: with no setting in config.json nothing starts with the Console."""
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    saved.pop('lazy_router_start', None)
    config_file.write_text(json.dumps(saved), encoding='utf-8')
    calls: list[str] = []
    monkeypatch.setattr(engine_state, 'tcp_port_open', lambda host, port: False)
    monkeypatch.setattr(
        'core.server_boot.start_router_listener',
        lambda *args, **kwargs: calls.append('listen') or {'success': True},
    )
    results = engine_state.restore_engines()
    assert calls == []
    assert [r['action'] for r in results] == ['lazy_listener_deferred']
