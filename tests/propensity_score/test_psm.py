"""Tests for propensity score matching."""

import numpy as np
import pandas as pd

from src.propensity_score.psm import nearest_neighbor_match, compute_att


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


def test_exact_pairs_and_pair_metadata():
    df = pd.DataFrame({
        "treatment": [1, 1, 0, 0], "propensity": [.2, .8, .21, .79],
        "outcome": [10., 12., 3., 5.],
    }, index=["t1", "t2", "c1", "c2"])
    result = nearest_neighbor_match(df, caliper=.02)
    assert result.pairs == [("t1", "c1"), ("t2", "c2")]
    assert result.att == 7.
    for pair_id, (t, c) in enumerate(result.pairs):
        pair = result.matched_df[result.matched_df._pair_id == pair_id]
        assert list(pair.treatment) == [1, 0]
        assert list(pair.outcome) == [df.loc[t, "outcome"], df.loc[c, "outcome"]]


def test_controls_are_not_reused_after_exhaustion():
    df = pd.DataFrame({"treatment": [1, 1, 1, 0],
                       "propensity": [.3, .4, .5, .35], "outcome": [10, 11, 12, 4]})
    result = nearest_neighbor_match(df)
    assert result.pairs == [(0, 3)]
    assert result.n_unmatched_treated == 2
    assert np.isnan(result.att_se)
    reused = nearest_neighbor_match(df, replace=True)
    assert reused.pairs == [(0, 3), (1, 3), (2, 3)]
    assert reused.att == 7.
    assert np.isnan(reused.att_se)  # Shared control: independent-pair SE is inappropriate.


def test_empty_or_absent_arms_return_no_matches():
    df = pd.DataFrame({"treatment": [1, 1, 0], "propensity": [.4, .5, .6], "outcome": [1, 2, 0]})
    for subset in [df.iloc[:0], df.iloc[:2], df.iloc[2:]]:
        result = nearest_neighbor_match(subset)
        assert result.n_matched == 0
        assert result.n_unmatched_treated == int((subset.treatment == 1).sum())
        assert result.matched_df.empty
        assert "_pair_id" in result.matched_df
        assert np.isnan(result.att)


def test_greedy_order_ties_and_caliper_boundary():
    df = pd.DataFrame({"treatment": [1, 1, 0, 0],
                       "propensity": [.5, .25, .25, .75], "outcome": [10, 11, 4, 5]})
    result = nearest_neighbor_match(df, caliper=.25)
    assert result.pairs == [(0, 2)]  # First control wins tie; remaining gap exceeds caliper.
    assert result.n_unmatched_treated == 1
