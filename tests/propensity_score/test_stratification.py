"""Tests for stratification / subclassification."""

import numpy as np
import pandas as pd

from src.propensity_score.stratification import stratify_and_estimate


def test_stratification_returns_pooled_ate():
    rng = np.random.default_rng(8)
    n = 1000
    ps = np.tile(np.linspace(0.05, 0.95, 10), 100)
    treatment = rng.binomial(1, ps)
    outcome = np.where(treatment == 1, rng.normal(100, 5, n), rng.normal(80, 5, n))
    df = pd.DataFrame({"treatment": treatment, "outcome": outcome})
    res = stratify_and_estimate(df, ps, n_strata=5)
    assert not np.isnan(res.pooled_ate)
    assert len(res.strata) == 5
    assert not res.stratum_df.empty


def test_each_stratum_has_counts():
    rng = np.random.default_rng(9)
    ps = rng.uniform(0.1, 0.9, 500)
    treatment = rng.binomial(1, ps, 500)
    outcome = rng.normal(50, 10, 500)
    df = pd.DataFrame({"treatment": treatment, "outcome": outcome})
    res = stratify_and_estimate(df, ps, n_strata=5)
    for r in res.strata:
        assert r.n_treated >= 0
        assert r.n_control >= 0
        assert r.weight >= 0


def test_weights_sum_to_one():
    rng = np.random.default_rng(10)
    ps = rng.uniform(0.1, 0.9, 400)
    treatment = rng.binomial(1, ps, 400)
    outcome = rng.normal(50, 10, 400)
    df = pd.DataFrame({"treatment": treatment, "outcome": outcome})
    res = stratify_and_estimate(df, ps, n_strata=4)
    assert abs(res.stratum_df["weight"].sum() - 1.0) < 1e-6


def test_unsupported_stratum_does_not_impute_a_zero_effect():
    df = pd.DataFrame({"treatment": [1, 0, 1, 1], "outcome": [10., 0., 10., 10.]})
    result = stratify_and_estimate(df, np.array([.1, .2, .8, .9]), n_strata=2)
    assert result.strata[0].ate == 10.
    assert np.isnan(result.strata[1].ate)
    assert np.isnan(result.pooled_ate)
    assert np.isnan(result.pooled_se)
    assert sum(s.weight for s in result.strata) == 1.


def test_constant_scores_form_one_stratum():
    df = pd.DataFrame({"treatment": [1, 1, 0, 0], "outcome": [10., 12., 2., 4.]})
    result = stratify_and_estimate(df, np.full(4, .5))
    assert len(result.strata) == 1
    assert result.strata[0].weight == 1.
    assert result.pooled_ate == 8.
    assert np.isclose(result.pooled_se, np.sqrt(2.))


def test_singleton_arm_does_not_impute_zero_variance():
    df = pd.DataFrame({"treatment": [1, 0, 0], "outcome": [10., 2., 4.]})
    result = stratify_and_estimate(df, np.full(3, .5))
    assert result.pooled_ate == 7.
    assert np.isnan(result.strata[0].se)
    assert np.isnan(result.pooled_se)


def test_supported_strata_pool_exact_mean_differences():
    df = pd.DataFrame({"treatment": [1, 1, 0, 0] * 2,
                       "outcome": [12., 10., 2., 4., 30., 32., 10., 12.]})
    result = stratify_and_estimate(df, np.array([.1] * 4 + [.9] * 4), n_strata=2)
    assert result.pooled_ate == 14.
    assert np.isclose(result.pooled_se, 1.)
