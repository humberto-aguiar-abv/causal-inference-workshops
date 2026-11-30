"""Tests for propensity score matching."""

import numpy as np
import pandas as pd

from src.psm import nearest_neighbor_match, compute_att


def test_nearest_neighbor_match_returns_pairs():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "propensity": np.concatenate([rng.uniform(0.6, 0.9, 30), rng.uniform(0.1, 0.4, 30)]),
        "treatment": [1] * 30 + [0] * 30,
        "outcome": np.concatenate([rng.normal(100, 10, 30), rng.normal(80, 10, 30)]),
    })
    res = nearest_neighbor_match(df, caliper=1.0)
    assert res.n_matched == 30
    assert res.n_unmatched_treated == 0
    assert len(res.pairs) == 30
    assert not res.matched_df.empty


def test_caliper_leaves_unmatched():
    rng = np.random.default_rng(6)
    df = pd.DataFrame({
        "propensity": np.concatenate([rng.uniform(0.9, 1.0, 10), rng.uniform(0.0, 0.1, 10)]),
        "treatment": [1] * 10 + [0] * 10,
        "outcome": np.concatenate([rng.normal(100, 1, 10), rng.normal(80, 1, 10)]),
    })
    res = nearest_neighbor_match(df, caliper=0.05)
    assert res.n_matched == 0
    assert res.n_unmatched_treated == 10


def test_att_recovers_tau_when_groups_balanced():
    rng = np.random.default_rng(7)
    n = 400
    df = pd.DataFrame({
        "propensity": np.full(n, 0.5),
        "treatment": np.array([1] * 200 + [0] * 200),
        "outcome": np.concatenate([rng.normal(1000, 10, 200), rng.normal(800, 10, 200)]),
    })
    res = nearest_neighbor_match(df, caliper=1.0)
    assert abs(res.att - 200.0) < 5.0


def test_compute_att():
    df = pd.DataFrame({
        "treatment": [1, 1, 0, 0],
        "outcome": [10.0, 12.0, 4.0, 6.0],
    })
    assert compute_att(df) == 6.0
