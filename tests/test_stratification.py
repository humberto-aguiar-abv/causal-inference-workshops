"""Tests for stratification / subclassification."""

import numpy as np
import pandas as pd

from src.stratification import stratify_and_estimate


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
