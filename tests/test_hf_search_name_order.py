from core import huggingface


def _repo(repo_id, downloads, tag='text-generation'):
    return {
        'id': repo_id,
        'downloads': downloads,
        'likes': 1,
        'pipeline_tag': tag,
        'tags': ['gguf'],
        'siblings': [{'rfilename': 'model-Q4_K_M.gguf'}],
    }


def test_versioned_query_keeps_name_order(monkeypatch):
    payload = [
        _repo('Qwen/Qwen3-4B', 11_200_000),
        _repo('Qwen/Qwen3-4B-GGUF', 943_900),
        _repo('unsloth/Qwen4-35B-A3B-GGUF', 3_600_000, tag='image-text-to-text'),
    ]
    monkeypatch.setattr(huggingface, '_request_json', lambda *a, **k: payload)
    result = huggingface.search_models('Qwen 4', category='all', enrich_sizes=False)
    ids = [row['id'] for row in result['models']]
    assert ids[0] == 'unsloth/Qwen4-35B-A3B-GGUF'


def test_recommendations_follow_the_query():
    from core.hf_catalog_recommend import apply_catalog_recommendations

    rows = [
        {'id': 'Qwen/Qwen3-4B-GGUF', 'downloads': 943_900, 'has_gguf': True, 'fits_machine': True},
        {'id': 'unsloth/Qwen4-35B-A3B-GGUF', 'downloads': 3_600_000, 'has_gguf': True, 'fits_machine': True},
    ]
    picked = [row['id'] for row in apply_catalog_recommendations(rows, query='Qwen 4') if row.get('catalog_recommended')]
    assert picked and all('Qwen4' in repo for repo in picked)
