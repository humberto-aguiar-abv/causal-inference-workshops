import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from src.synthetic_control.examples import artificial_panel
from src.synthetic_control.estimator import SyntheticControlFitError, estimate_effects, fit_synthetic_control, predict_synthetic


def test_known_artificial_effect_and_zero_variant():
    for effect in (-5, 0):
        panel = artificial_panel(effect=effect)
        fit = fit_synthetic_control(panel.loc[1:12, 'Treated'], panel.loc[1:12, ['A', 'B']], 13)
        gaps, mean = estimate_effects(fit, panel.Treated, panel[['B', 'A']])
        np.testing.assert_allclose(fit.weights, [.25, .75], atol=1e-5, rtol=0)
        assert np.sqrt(np.mean(gaps.loc[1:12, 'gap'] ** 2)) < 1e-4
        np.testing.assert_allclose(gaps.loc[13:24, 'gap'], effect, atol=1e-4, rtol=0)
        assert abs(mean - effect) < 1e-4


def test_leakage_and_alignment():
    panel = artificial_panel()
    fit = fit_synthetic_control(panel.loc[1:12, 'Treated'], panel.loc[1:12, ['A', 'B']], 13)
    changed = panel.copy(); changed.loc[13:, 'Treated'] += 500; changed.loc[13:, 'A'] += 20
    again = fit_synthetic_control(changed.loc[1:12, 'Treated'], changed.loc[1:12, ['B', 'A']], 13)
    pd.testing.assert_series_equal(fit.weights, again.weights)
    assert not predict_synthetic(fit, panel[['A','B']]).equals(predict_synthetic(fit, changed[['A','B']]))
    with pytest.raises(ValueError): fit_synthetic_control(panel.Treated, panel[['A','B']], 13)
    with pytest.raises(ValueError): predict_synthetic(fit, panel[['A']])
    with pytest.raises(ValueError): estimate_effects(fit, panel.Treated.iloc[:-1], panel[['A','B']])


def test_bad_solver_results_are_blocked(monkeypatch):
    panel = artificial_panel()
    for success, weights in [(False, [.25,.75]), (True, [np.nan, 1]), (True, [.5,.6]), (True, [-.1,1.1])]:
        def bad(*args, **kwargs):
            return OptimizeResult(x=np.array(weights), success=success, fun=1., message='mock', status=1, nit=1)
        monkeypatch.setattr('src.synthetic_control.estimator.minimize', bad)
        with pytest.raises(SyntheticControlFitError):
            fit_synthetic_control(panel.loc[1:12,'Treated'], panel.loc[1:12,['A','B']], 13)


def test_boundary_and_collinear_fit():
    panel = artificial_panel(effect=0)
    donor = panel.loc[1:12, ['A', 'B']]
    boundary = fit_synthetic_control(donor['A'].rename('treated'), donor, 13)
    np.testing.assert_allclose(boundary.weights, [1.,0.], atol=1e-5)
    collinear = pd.DataFrame({'a': donor.A, 'b': donor.A})
    fit = fit_synthetic_control(donor.A.rename('treated'), collinear, 13)
    np.testing.assert_allclose(predict_synthetic(fit, collinear), donor.A, atol=1e-6)


def test_shifted_path_has_feasible_weights_and_large_pre_error():
    p = artificial_panel(shift=1000)
    fit = fit_synthetic_control(p.loc[1:12,'Treated'], p.loc[1:12,['A','B']], 13)
    assert (fit.weights >= -1e-8).all() and abs(fit.weights.sum()-1) <= 1e-8
    assert ((p.loc[1:12,'Treated'] - predict_synthetic(fit,p.loc[1:12,['A','B']])) > 0).all()
