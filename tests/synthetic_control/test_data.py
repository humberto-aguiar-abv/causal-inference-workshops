import hashlib
import json
import numpy as np
import pandas as pd
import pytest
from src.synthetic_control.data import validate_panel, split_panel, load_california_panel, normalize_california


def fixture_panel():
    rows = [(u,y,float(y),u=='California',y>=3) for u in ['California','A','B'] for y in range(1,5)]
    return pd.DataFrame(rows,columns=['unit','year','outcome','is_treated_unit','post'])


def test_grid_flags_and_boundaries():
    p = fixture_panel().sample(frac=1,random_state=2)
    valid = validate_panel(p,'California',['B','A'],[1,2,3,4])
    assert len(valid) == 12
    split = split_panel(valid,'California',['A','B'],[1],[2],[1,2],[3,4],3)
    assert list(split['pre'].index) == [1,2] and list(split['post'].index) == [3,4]
    with pytest.raises(ValueError): split_panel(valid,'California',['A','B'],[1,2],[2],[1,2],[3,4],3)
    for broken in [pd.concat([p,p.iloc[:1]]), p.iloc[:-1], p.assign(outcome=np.nan), p.assign(year=1.5), p.assign(is_treated_unit=False)]:
        with pytest.raises(ValueError): validate_panel(broken,'California',['A','B'],[1,2,3,4])
    with pytest.raises(ValueError): validate_panel(p,'California',['A','A'],[1,2,3,4])


def test_checksum_mismatch_and_missing_cache(tmp_path):
    manifest = tmp_path/'source.json'; cache = tmp_path/'source.csv'
    manifest.write_text(json.dumps({'sha256': '0'*64}))
    with pytest.raises(FileNotFoundError): load_california_panel(cache,manifest)
    cache.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'): load_california_panel(cache,manifest)


def test_exposure_semantics():
    frame = pd.DataFrame({'State':['California'], 'Year':[1988], 'PacksPerCapita':[10.], 'treated':[1]})
    with pytest.raises(ValueError,match='exposure'): normalize_california(frame)


def test_explicit_first_download_then_offline_verified_cache(tmp_path, monkeypatch):
    import io
    import src.synthetic_control.data as module
    labels = ['California'] + [f'State {i:02d}' for i in range(38)]
    raw = pd.DataFrame([(state, year, 100.0 + i, int(state == 'California' and year >= 1989))
                        for i, state in enumerate(labels) for year in range(1970, 2001)],
                       columns=['State','Year','PacksPerCapita','treated'])
    content = raw.to_csv(index=False, sep=';').encode()
    manifest = tmp_path / 'source.json'; cache = tmp_path / 'cache.csv'
    manifest.write_text(json.dumps({'revision':None,'sha256':None}))
    monkeypatch.setattr(module, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(module, 'MANIFEST', manifest)
    monkeypatch.setattr(module, 'CACHE', cache)
    calls = []
    def response(url, timeout):
        calls.append(url)
        return io.BytesIO(json.dumps({'sha':'a'*40}).encode() if len(calls) == 1 else content)
    monkeypatch.setattr(module, 'urlopen', response)
    module.download()
    saved = json.loads(manifest.read_text())
    assert saved['revision'] == 'a'*40 and saved['sha256'] == hashlib.sha256(content).hexdigest()
    assert len(saved['donor_labels']) == 38 and cache.read_bytes() == content
    monkeypatch.setattr(module, 'urlopen', lambda *a, **k: pytest.fail('loader must be offline'))
    result = module.load_california_panel(cache, manifest)
    assert len(result) == 1209 and result.query("unit == 'California' and year == 1988").is_treated_unit.iloc[0]
    assert not result.query("unit == 'California' and year == 1988").post.iloc[0]


def test_download_failure_does_not_replace_cache(tmp_path, monkeypatch):
    import src.synthetic_control.data as module
    manifest = tmp_path/'source.json'; cache = tmp_path/'cache.csv'
    manifest.write_text(json.dumps({'revision':'a'*40,'url':'https://example.invalid/data','sha256':'0'*64}))
    cache.write_bytes(b'previous cache')
    monkeypatch.setattr(module, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(module, 'MANIFEST', manifest)
    monkeypatch.setattr(module, 'CACHE', cache)
    def fail(*args, **kwargs): raise OSError('offline')
    monkeypatch.setattr(module, 'urlopen', fail)
    with pytest.raises(OSError, match='offline'): module.download()
    assert cache.read_bytes() == b'previous cache'


def test_missing_evaluation_is_reported_not_filled():
    panel = fixture_panel()
    panel = panel.loc[~((panel.unit == 'A') & (panel.year == 4))]
    result = split_panel(panel,'California',['A','B'],[1],[2],[1,2],[3,4],3)
    assert result['post'] is None and not result['audit']['evaluation_available']
    assert result['audit']['missing_cells'] == 1 and len(result['pre']) == 2
