"""Tests for diagnostics."""

import numpy as np
import pandas as pd

from src.propensity_score.diagnostics import (
    compute_smd,
    compute_all_smds,
    smd_pre_post,
    smd_within_strata,
    love_plot,
    overlap_plot,
    weight_diagnostics,
    truncate_weights,
)


def test_compute_smd_balanced_is_near_zero():
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({
        "x": np.concatenate([rng.normal(0, 1, n // 2), rng.normal(0, 1, n // 2)]),
        "treatment": [1] * (n // 2) + [0] * (n // 2),
    })
    smd = compute_smd(df, "x")
    assert smd < 0.1


def test_compute_smd_imbalanced_is_large():
    df = pd.DataFrame({
        "x": np.concatenate([np.full(50, 10.0), np.full(50, 0.0)]),
        "treatment": [1] * 50 + [0] * 50,
    })
    smd = compute_smd(df, "x")
    assert smd > 1.0


def test_compute_all_smds_shape():
    df = pd.DataFrame({
        "a": np.random.default_rng(1).normal(size=100),
        "b": np.random.default_rng(2).normal(size=100),
        "treatment": np.array([1] * 50 + [0] * 50),
    })
    res = compute_all_smds(df, ["a", "b"])
    assert len(res) == 2
    assert set(res.columns) == {"covariate", "smd"}


def test_smd_pre_post_detects_improvement():
    rng = np.random.default_rng(3)
    df_pre = pd.DataFrame({
        "x": np.concatenate([rng.normal(10, 1, 50), rng.normal(0, 1, 50)]),
        "treatment": [1] * 50 + [0] * 50,
    })
    df_post = pd.DataFrame({
        "x": np.concatenate([rng.normal(1, 1, 50), rng.normal(1, 1, 50)]),
        "treatment": [1] * 50 + [0] * 50,
    })
    res = smd_pre_post(df_pre, df_post, ["x"])
    assert res["smd_pre"].iloc[0] > res["smd_post"].iloc[0]


def test_love_plot_returns_figure():
    smd_df = pd.DataFrame({
        "covariate": ["a", "b"],
        "smd_pre": [0.5, 0.3],
        "smd_post": [0.05, 0.02],
    })
    fig = love_plot(smd_df)
    assert fig is not None


def test_overlap_plot_returns_figure_and_diag():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"treatment": [1] * 50 + [0] * 50})
    ps = np.concatenate([rng.uniform(0.6, 0.9, 50), rng.uniform(0.1, 0.4, 50)])
    fig, diag = overlap_plot(df, ps)
    assert fig is not None
    assert "overlap_min" in diag


def test_weight_diagnostics_structure():
    rng = np.random.default_rng(5)
    w = rng.uniform(1, 5, 100)
    a = np.array([1] * 50 + [0] * 50)
    fig, stats = weight_diagnostics(w, a)
    assert fig is not None
    assert "max_weight" in stats


def test_truncate_weights_clamps():
    w = np.array([0.5, 1.0, 2.0, 50.0, 200.0])
    w_t = truncate_weights(w, q_low=0.25, q_high=0.75)
    assert np.max(w_t) <= 50.0
    assert np.min(w_t) >= 0.5


def test_smd_within_strata_structure():
    rng = np.random.default_rng(20)
    n = 400
    df = pd.DataFrame({
        "x": np.concatenate([rng.normal(0, 1, n // 2), rng.normal(0, 1, n // 2)]),
        "treatment": [1] * (n // 2) + [0] * (n // 2),
    })
    df["_stratum"] = pd.qcut(df["x"], q=4, labels=False, duplicates="drop")
    out = smd_within_strata(df, ["x"], stratum_column="_stratum")
    assert len(out) == 4
    assert "max_abs_smd" in out.columns
    assert (out["max_abs_smd"] >= 0).all()


def test_smd_within_strata_detects_within_stratum_imbalance():
    """A covariate imbalanced inside strata must show up in the diagnostic."""
    rng = np.random.default_rng(21)
    n = 600
    # 'x' defines the strata and is independent of treatment, so every stratum
    # contains both arms; 'z' is shifted by treatment, so it is imbalanced everywhere.
    x = rng.normal(size=n)
    treatment = rng.binomial(1, 0.5, n)
    z = treatment * 1.0 + rng.normal(0, 1, n)

    df = pd.DataFrame({"x": x, "z": z, "treatment": treatment})
    df["_stratum"] = pd.qcut(df["x"], q=4, labels=False, duplicates="drop")

    overall_smd = compute_smd(df, "z")
    out = smd_within_strata(df, ["z"], stratum_column="_stratum")
    assert overall_smd > 0.5
    assert out["max_abs_smd"].max() > 0.5
    # every stratum contains both arms here
    assert out["max_abs_smd"].notna().all()


def test_sparse_bin_counts_both_arms():
    from src.propensity_score.diagnostics import unsupported_units
    df = pd.DataFrame({"treatment": [1, 1, 0, 0]})
    table, count = unsupported_units(df, np.full(4, .5), grid=1)
    assert count == 4
    assert table.n_unsupported.sum() == 4
    assert unsupported_units(df, np.full(4, .5), grid=1, min_opposite=2)[1] == 0


def test_single_arm_overlap_is_unavailable_and_all_observations_sparse():
    from src.propensity_score.diagnostics import unsupported_units
    df = pd.DataFrame({"treatment": [1, 1, 1]})
    ps = np.array([.8, .9, .95])
    _, diag = overlap_plot(df, ps)
    assert np.isnan(diag["overlap_min"])
    assert np.isnan(diag["overlap_max"])
    assert unsupported_units(df, ps)[1] == 3


def test_undefined_stratum_balance_is_not_a_pass():
    df = pd.DataFrame({"treatment": [1, 1, 0, 0], "x": [1., 2., 3., 4.], "_stratum": [0, 0, 1, 1]})
    out = smd_within_strata(df, ["x"])
    assert out.max_abs_smd.isna().all()


def test_weight_diagnostics_include_arm_ess():
    _, stats = weight_diagnostics(np.array([1., 1., 1., 3.]), np.array([1, 1, 0, 0]))
    assert stats["n_effective_treated"] == 2.
    assert np.isclose(stats["n_effective_control"], 1.6)
