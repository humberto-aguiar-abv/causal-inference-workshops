import io
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.meta_learners.crossfit import crossfit_nuisances, fit_binary_outcome_nuisances, predict_binary_outcomes
from src.meta_learners.data import SOURCE_COLUMNS, audit_raw
from src.meta_learners.learners import HurdleRegressor, crossfit_hurdle
from src.meta_learners.library import SeparateArmRegressor, fit_econml
from src.meta_learners.robustness import fit_doubleml, irm_sensitivity
from src.meta_learners.simulation import simulate_campaign


def _source():
    rows = [
        [1, '1) $0 - $100', 40., 1, 0, 'Urban', 0, 'Web', 'Mens E-Mail', 1, 0, 0.],
        [2, '1) $0 - $100', 40., 1, 0, 'Urban', 0, 'Web', 'No E-Mail', 1, 1, 10.],
        [2, '1) $0 - $100', 40., 1, 0, 'Urban', 0, 'Web', 'Womens E-Mail', 0, 0, 0.],
    ]
    return pd.DataFrame(rows, columns=SOURCE_COLUMNS)


def test_source_audit_validates_and_does_not_drop_repeated_features():
    source = _source()
    content = source.to_csv(index=False).encode()
    frame, audit = audit_raw(content, expected_rows=None)
    assert len(frame) == 3 and audit['source_rows'] == 3
    assert audit['arm_counts'] == {'Mens E-Mail': 1, 'No E-Mail': 1, 'Womens E-Mail': 1}
    assert frame.row_id.is_unique and all(s.startswith(audit['sha256']) for s in frame.row_id)
    broken = source.copy()
    broken.loc[0, 'segment'] = 'Unknown'
    with pytest.raises(ValueError, match='labels'):
        audit_raw(broken.to_csv(index=False).encode(), expected_rows=None)
    with pytest.raises(ValueError, match='schema'):
        audit_raw(source.drop(columns='spend').to_csv(index=False).encode(), expected_rows=None)


def test_download_requires_review_and_rejects_changed_bytes(tmp_path, monkeypatch):
    import hashlib
    import json
    import src.meta_learners.data as module
    content = _source().to_csv(index=False).encode()
    digest = hashlib.sha256(content).hexdigest()
    manifest = tmp_path / 'references/meta_learners/source.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'url': 'https://example.test/data.csv', 'sha256': None}))
    candidate = tmp_path / 'work/candidate.csv'
    cache = tmp_path / 'data/hillstrom.csv'
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'MANIFEST', manifest)
    monkeypatch.setattr(module, 'CANDIDATE', candidate)
    monkeypatch.setattr(module, 'CACHE', cache)
    monkeypatch.setattr(module, 'urlopen', lambda *args, **kwargs: io.BytesIO(content))
    original_audit = module.audit_raw
    monkeypatch.setattr(module, 'audit_raw', lambda data: original_audit(data, expected_rows=None))
    module.download()
    assert candidate.read_bytes() == content and not cache.exists()
    assert json.loads(manifest.read_text())['sha256'] is None
    with pytest.raises(ValueError, match='checksum'):
        module.accept_candidate('a'*64)
    module.accept_candidate(digest)
    assert cache.read_bytes() == content
    assert json.loads(manifest.read_text())['sha256'] == digest
    reviewed = json.loads(manifest.read_text())
    reviewed['source_kind'] = 'reviewed third-party mirror; publisher bytes unavailable for direct comparison'
    manifest.write_text(json.dumps(reviewed))
    module.accept_candidate(digest)
    assert json.loads(manifest.read_text())['source_kind'] == reviewed['source_kind']
    monkeypatch.setattr(module, 'urlopen', lambda *args, **kwargs: io.BytesIO(content + b'\n'))
    with pytest.raises(ValueError, match='checksum changed'):
        module.download()


def test_fold_fit_spy_held_out_rows_are_absent(monkeypatch):
    import src.meta_learners.crossfit as module
    frame, _ = simulate_campaign(150, seed=21, assignment='randomized')
    calls = []
    original = module._fit_model
    def spy(x, y, **kwargs):
        calls.append(set(x.index))
        return original(x, y, **kwargs)
    monkeypatch.setattr(module, '_fit_model', spy)
    nuisance = crossfit_nuisances(frame, ['L', 'R', 'B'], folds=3, seed=42, known_propensity=.5, tune=False)
    assert len(calls) == 9
    for fold in range(3):
        held = set(np.flatnonzero(nuisance.fold == fold))
        for train_index in calls[3*fold:3*fold+3]:
            assert not (held & train_index)


def test_hurdle_checks_positive_outcomes_and_supports_cloning():
    x = np.arange(40.).reshape(-1, 1)
    y = np.where(np.arange(40) % 2, 10. + np.arange(40), 0.)
    model = clone(HurdleRegressor()).fit(x, y)
    assert np.isfinite(model.predict(x)).all()
    with pytest.raises(ValueError, match='insufficient'):
        HurdleRegressor().fit(x, np.zeros(40))
    with pytest.raises(ValueError, match='nonnegative'):
        HurdleRegressor().fit(x, np.full(40, -1.))


def test_hurdle_oof_unavailable_when_no_positive_spend():
    frame, _ = simulate_campaign(100, seed=12, assignment='randomized')
    frame['outcome'] = 0.
    pred, audit = crossfit_hurdle(frame, ['L', 'R', 'B'], folds=2)
    assert np.isnan(pred).all()
    assert audit.status.str.contains('insufficient').all()


def test_arm_regression_adapter_matches_independent_ridge():
    from sklearn.linear_model import Ridge
    x = np.arange(40.).reshape(20, 2)
    treatment = np.tile([0., 1.], 10)
    y = x[:, 0] + treatment * (2 + x[:, 1])
    fitted = SeparateArmRegressor(alpha=1.).fit(np.column_stack((x, treatment)), y)
    for arm in (0, 1):
        expected = Ridge(alpha=1.).fit(x[treatment == arm], y[treatment == arm]).predict(x)
        actual = fitted.predict(np.column_stack((x, np.full(len(x), arm))))
        np.testing.assert_allclose(actual, expected)


def test_binary_outcome_models_return_probabilities_and_reject_no_events():
    from sklearn.model_selection import KFold
    frame, _ = simulate_campaign(300, seed=25, assignment='randomized')
    frame['conversion'] = (np.arange(len(frame)) % 3 == 0).astype(int)
    fit = fit_binary_outcome_nuisances(frame, ['L', 'R', 'B'])
    p0, p1 = predict_binary_outcomes(fit, frame)
    assert all(np.all((p >= 0) & (p <= 1)) for p in (p0, p1))
    assert all(isinstance(m.cv, KFold) and isinstance(m.estimator.cv, KFold) for m in fit['models'])
    frame['conversion'] = 0
    with pytest.raises(ValueError, match='lacks'):
        fit_binary_outcome_nuisances(frame, ['L', 'R', 'B'])


def test_econml_disjoint_controls_and_prediction_shapes():
    frame, _ = simulate_campaign(250, seed=20)
    with pytest.raises(ValueError, match='disjoint'):
        fit_econml(frame, ['L', 'R'], controls=['L'], folds=2)
    for method in ['dml', 'dr', 'linear_dr']:
        model = fit_econml(frame, ['R', 'B'], controls=['L'], method=method, folds=2)
        assert np.isfinite(model.effect(frame[['R', 'B']].to_numpy()[:5])).all()


def test_econml_dr_matches_manual_scores_with_same_folds_and_nuisances():
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import StratifiedKFold
    from src.meta_learners.scores import dr_scores
    frame, _ = simulate_campaign(250, seed=30, assignment='randomized')
    x = frame[['R', 'B']].to_numpy()
    w = frame[['L']].to_numpy()
    a, y = frame.treatment.to_numpy(), frame.outcome.to_numpy()
    joined = np.column_stack((x, w, a))
    m0, m1 = np.empty(len(frame)), np.empty(len(frame))
    for training, held in StratifiedKFold(2, shuffle=True, random_state=42).split(x, a):
        model = SeparateArmRegressor(alpha=1.).fit(joined[training], y[training])
        m0[held] = model.predict(np.column_stack((x[held], w[held], np.zeros(len(held)))))
        m1[held] = model.predict(np.column_stack((x[held], w[held], np.ones(len(held)))))
    score = dr_scores(y, a, np.full(len(a), .5), m0, m1)
    manual = LinearRegression().fit(x, score.scores)
    library = fit_econml(frame, ['R', 'B'], controls=['L'], method='dr', folds=2, known_propensity=.5)
    np.testing.assert_allclose(library.effect(x), manual.predict(x), rtol=1e-9, atol=1e-9)


def test_irm_sensitivity_zero_strength_and_widening():
    frame, _ = simulate_campaign(300, seed=23)
    model = fit_doubleml(frame, ['L', 'R', 'B'], model='IRM', folds=2)
    out = irm_sensitivity(model, strengths=(0., .01, .05))
    assert np.isclose(out.theta_lower.iloc[0], model.coef[0])
    assert np.isclose(out.theta_upper.iloc[0], model.coef[0])
    assert np.all(np.diff(out.theta_upper - out.theta_lower) >= 0)
