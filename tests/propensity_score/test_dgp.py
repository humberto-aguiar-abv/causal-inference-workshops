"""Tests for the data generating process."""

import numpy as np
import pandas as pd

from src.propensity_score.dgp import DGPParams, generate_data, true_ate, true_propensity


def test_generate_data_shape_and_columns():
    df = generate_data(n=1000, overlap_strength=1.0, tau=1500.0, seed=42)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1000
    assert set(df.columns) == {"age", "income", "education", "treatment", "outcome"}


def test_generate_data_ranges():
    df = generate_data(n=1000, overlap_strength=1.0, seed=42)
    assert df["age"].min() >= 18
    assert df["age"].max() <= 80
    assert df["income"].min() >= 20000
    assert df["income"].max() <= 150000
    assert set(df["education"].unique()).issubset({0, 1, 2})
    assert set(df["treatment"].unique()).issubset({0, 1})


def test_treatment_rate_changes_with_overlap_strength():
    df_low = generate_data(n=2000, overlap_strength=1.0, seed=1)
    df_high = generate_data(n=2000, overlap_strength=6.0, seed=1)
    # Stronger overlap_strength -> more extreme propensity scores
    assert df_high["treatment"].mean() > df_low["treatment"].mean() + .3


def test_true_ate_known():
    assert true_ate(1500.0) == 1500.0


def test_true_propensity_in_unit_interval():
    X = np.array([[40.0, 60000.0, 1.0], [20.0, 30000.0, 0.0]])
    coeffs = np.array([0.03, 0.00004, 0.5])
    ps = true_propensity(X, coeffs)
    assert np.all(ps >= 0) and np.all(ps <= 1)


def test_reproducibility_same_seed():
    df1 = generate_data(n=500, overlap_strength=1.0, seed=7)
    df2 = generate_data(n=500, overlap_strength=1.0, seed=7)
    pd.testing.assert_frame_equal(df1, df2)


def test_overlap_strength_extreme_propensity():
    df_good = generate_data(n=3000, overlap_strength=1.0, seed=3)
    df_poor = generate_data(n=3000, overlap_strength=6.0, seed=3)
    X = np.column_stack([np.ones(len(df_good)), df_good[["age", "income", "education"]]])
    base = np.array([0., .03, .00004, .5])
    intercept = np.array([-4., 0., 0., 0.])
    ps_good = true_propensity(X, intercept + base)
    ps_poor = true_propensity(X, intercept + 6 * base)
    assert np.all((ps_good > 0) & (ps_good < 1))
    assert ps_poor.mean() > .99
    assert np.mean(ps_poor > .99) > np.mean(ps_good > .99)
    assert df_poor.treatment.mean() > df_good.treatment.mean() + .3
