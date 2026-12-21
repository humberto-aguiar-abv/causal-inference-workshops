"""Tests for propensity score estimation."""

import numpy as np
import pandas as pd

from src.propensity_score.ps_estimation import estimate_propensity, add_propensity_scores


def test_estimate_propensity_output_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    treatment = rng.binomial(1, 0.5, size=200)
    res = estimate_propensity(X, treatment, feature_names=["a", "b", "c"])
    assert res.propensity.shape == (200,)
    assert np.all(res.propensity >= 0) and np.all(res.propensity <= 1)
    assert res.coefficients is not None
    assert list(res.coefficients["feature"]) == ["a", "b", "c"]


def test_estimate_propensity_separates_groups():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(0, 1, 500), rng.normal(0, 1, 500)])
    # Strong signal: treatment perfectly correlated with X0 sign
    treatment = (X[:, 0] > 0).astype(int)
    res = estimate_propensity(X, treatment, use_statsmodels=False)
    ps_treated = res.propensity[treatment == 1]
    ps_control = res.propensity[treatment == 0]
    assert ps_treated.mean() > ps_control.mean()


def test_add_propensity_scores_attaches_column():
    df = pd.DataFrame({"x": np.arange(50), "t": np.random.default_rng(2).binomial(1, 0.5, 50)})
    df_out, res = add_propensity_scores(
        df, df[["x"]].values, df["t"].values, feature_names=["x"]
    )
    assert "propensity" in df_out.columns
    assert len(df_out) == len(df)
    assert np.allclose(df_out["propensity"].values, res.propensity)


def test_statsmodels_recovers_known_assignment_coefficients():
    from src.propensity_score.dgp import generate_data
    df = generate_data(n=20000, seed=17)
    result = estimate_propensity(df[["age", "income", "education"]], df.treatment,
                                 feature_names=["age", "income", "education"], use_statsmodels=True)
    expected = np.array([-4., .03, .00004, .5])
    # Check recovery against the known model in standard-error units.
    assert np.all(np.abs(result.coefficients.coef.values - expected) < 4 * result.coefficients.std_err.values)
    assert result.model.mle_retvals["converged"]
    assert np.allclose(result.model.predict(), result.propensity)


def test_sklearn_and_statsmodels_agree_on_workshop_scale():
    from src.propensity_score.dgp import generate_data
    df = generate_data(seed=42)
    X = df[["age", "income", "education"]]
    sklearn = estimate_propensity(X, df.treatment)
    statsmodels = estimate_propensity(X, df.treatment, use_statsmodels=True)
    assert np.max(np.abs(sklearn.propensity - statsmodels.propensity)) < .005
