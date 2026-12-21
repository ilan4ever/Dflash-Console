"""Model-library page errors seen by an outside user: Add at This PC, unknown 'transformers', scan timeout."""
import re
from pathlib import Path

import pytest
from starlette.testclient import TestClient

import api.app as app_module

STATIC = Path(__file__).resolve().parents[1] / 'static'


@pytest.mark.parametrize('suffix', ['inference-stats', 'status', 'chat-ready'])
def test_polling_a_synthetic_engine_row_is_not_a_404(suffix, monkeypatch):
    monkeypatch.setattr(app_module, 'load_config', lambda: {'servers': []})
    client = TestClient(app_module.app, client=('127.0.0.1', 50000))
    res = client.get(f'/api/servers/transformers/{suffix}')
    assert res.status_code == 200, res.text
    assert res.json().get('success') is True


def test_unknown_plain_server_is_still_404(monkeypatch):
    monkeypatch.setattr(app_module, 'load_config', lambda: {'servers': []})
    client = TestClient(app_module.app, client=('127.0.0.1', 50000))
    assert client.get('/api/servers/nope/status').status_code == 404


def test_add_button_is_disabled_at_this_pc_root():
    js = (STATIC / 'js' / 'library-browse-live.js').read_text(encoding='utf-8')
    assert re.search(r"getElementById\('libraryBrowseAdd'\)[^;]*\.disabled\s*=", js) or 'updateAddButton' in js
    assert 'Open a drive or folder first' in js


def test_custom_scan_has_a_timeout_that_fits_a_real_scan():
    js = (STATIC / 'js' / 'library-scan-live.js').read_text(encoding='utf-8')
    call = re.search(r"api\(`/api/model-libraries/scan[^;]*;", js, re.S).group(0)
    m = re.search(r'timeoutMs:\s*(\d+)', call)
    assert m and int(m.group(1)) >= 120000
    assert 'still scanning' in js.lower()
