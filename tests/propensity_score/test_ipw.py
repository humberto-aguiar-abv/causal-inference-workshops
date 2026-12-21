"""Tests for inverse probability weighting."""

import numpy as np
import pandas as pd

from src.propensity_score.ipw import (
    compute_ipw_weights,
    ate_ipw,
    ipw_estimate,
    ipw_se,
    truncate_weights,
    effective_sample_size,
)


def test_weights_positive_and_finite():
    rng = np.random.default_rng(0)
    ps = rng.uniform(0.1, 0.9, 100)
    treatment = rng.binomial(1, 0.5, 100)
    w = compute_ipw_weights(ps, treatment, estimator="hajek")
    assert np.all(np.isfinite(w))
    assert np.all(w > 0)


def test_hajek_weights_sum_to_n_per_arm():
    rng = np.random.default_rng(1)
    ps = rng.uniform(0.2, 0.8, 200)
    treatment = np.array([1] * 100 + [0] * 100)
    w = compute_ipw_weights(ps, treatment, estimator="hajek")
    assert abs(w[treatment == 1].sum() - 100) < 1e-6
    assert abs(w[treatment == 0].sum() - 100) < 1e-6


def test_ht_weights_raw_sum_propensity_inverse():
    ps = np.full(100, 0.5)
    treatment = np.array([1] * 50 + [0] * 50)
    w = compute_ipw_weights(ps, treatment, estimator="ht")
    # HT: 1/0.5 = 2 for all units
    assert np.allclose(w, 2.0)


def test_truncate_weights_clamps_range():
    w = np.array([1.0, 2.0, 3.0, 100.0, 1000.0])
    w_t = truncate_weights(w, q_low=0.25, q_high=0.75)
    assert np.max(w_t) <= 100.0
    assert np.min(w_t) >= 1.0


def test_truncate_reduces_max_weight():
    rng = np.random.default_rng(11)
    ps = np.concatenate([rng.uniform(0.9, 0.99, 50), rng.uniform(0.01, 0.1, 50)])
    treatment = np.array([1] * 50 + [0] * 50)
    raw = compute_ipw_weights(ps, treatment, estimator="ht")
    trunc = compute_ipw_weights(ps, treatment, estimator="ht", truncate=(0.01, 0.99))
    assert np.max(trunc) < np.max(raw)


def test_ht_and_hajek_differ_under_correct_ps():
    """The two normalizations are distinct estimators, not the same function."""
    rng = np.random.default_rng(3)
    n = 2000
    ps = rng.uniform(0.2, 0.8, n)
    treatment = rng.binomial(1, ps, n)
    y1 = rng.normal(1500, 50, n)
    y0 = rng.normal(0, 50, n)
    outcome = np.where(treatment == 1, y1, y0)
    w = compute_ipw_weights(ps, treatment, estimator="ht")
    ate_ht = ate_ipw(outcome, treatment, w, estimator="ht")
    ate_hajek = ate_ipw(outcome, treatment, w, estimator="hajek")
    # Both are consistent for 1500 ...
    assert abs(ate_ht - 1500.0) < 150.0
    assert abs(ate_hajek - 1500.0) < 150.0
    # ... but they are not numerically identical
    assert abs(ate_ht - ate_hajek) > 1e-6


def test_ipw_estimate_recovers_ate_when_ps_correct():
    rng = np.random.default_rng(3)
    n = 2000
    ps = np.full(n, 0.5)
    treatment = np.array([1] * 1000 + [0] * 1000)
    y1 = rng.normal(1500, 50, n)
    y0 = rng.normal(0, 50, n)
    outcome = np.where(treatment == 1, y1, y0)
    res = ipw_estimate(pd.DataFrame({"treatment": treatment, "outcome": outcome}), ps)
    assert abs(res.ate_hajek - 1500.0) < 50.0
    assert res.se_hajek > 0
    assert res.se_ht > 0


def test_ipw_estimate_structure():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({
        "treatment": np.array([1] * 50 + [0] * 50),
        "outcome": np.concatenate([rng.normal(100, 5, 50), rng.normal(80, 5, 50)]),
    })
    ps = np.full(100, 0.5)
    res = ipw_estimate(df, ps, estimator="hajek")
    assert "max_weight" in res.weight_stats
    assert "pct_weights_gt_10" in res.weight_stats
    assert "n_effective" in res.weight_stats
    assert not np.isnan(res.ate_hajek)


def test_effective_sample_size_shrinks_with_skew():
    w_equal = np.ones(100)
    w_skewed = np.concatenate([np.ones(99), np.full(1, 100.0)])
    assert effective_sample_size(w_equal) == 100.0
    assert effective_sample_size(w_skewed) < 60.0


def test_ipw_se_positive():
    rng = np.random.default_rng(12)
    y = rng.normal(100, 20, 200)
    a = np.array([1] * 100 + [0] * 100)
    w = compute_ipw_weights(np.full(200, 0.5), a, estimator="ht")
    se = ipw_se(y, a, w, estimator="hajek")
    assert se > 0


def test_ht_se_retains_random_assignment_variation_with_constant_arm_outcomes():
    y = np.array([10., 10., 4., 4.])
    a = np.array([1, 1, 0, 0])
    assert ipw_se(y, a, np.full(4, 2.), estimator="ht") == 7.


def test_hajek_se_uses_arm_denominators_and_is_scale_invariant():
    y = np.array([10., 20., 2., 6.])
    a = np.array([1, 1, 0, 0])
    raw = np.array([5., 5., 1.25, 1.25])
    # Ratio-estimator influence values are [-10, 10, 4, -4].
    expected = np.sqrt(14.5)
    assert np.isclose(ipw_se(y, a, raw), expected)
    rescaled = raw * np.where(a == 1, 7., .3)
    assert np.isclose(ipw_se(y, a, rescaled), expected)


def test_result_ate_respects_selected_estimator():
    df = pd.DataFrame({"treatment": [1, 1, 0, 0], "outcome": [10., 20., 2., 6.]})
    for estimator, expected in [("ht", 35.), ("hajek", 11.)]:
        result = ipw_estimate(df, np.full(4, .2), estimator=estimator)
        assert result.ate == expected
        assert result.estimator == estimator
        assert result.se_method == "fixed_propensity"
        assert result.weight_stats["n_effective_treated"] == 2.
        assert result.weight_stats["n_effective_control"] == 2.


def test_hajek_equals_weighted_treatment_regression_for_arbitrary_weights():
    import statsmodels.api as sm
    y = np.array([4., 6., 10., 15., 20., 11.])
    a = np.array([0, 0, 0, 1, 1, 1])
    w = np.array([1., 7., 3., 5., 2., 8.])
    fit = sm.WLS(y, sm.add_constant(a), weights=w).fit()
    assert np.isclose(ate_ipw(y, a, w), fit.params[1])
