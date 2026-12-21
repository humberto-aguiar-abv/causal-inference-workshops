"""Reject malformed data before broadcasting or integer coercion changes it."""

import numpy as np
import pandas as pd
import pytest

from src.propensity_score.ipw import compute_ipw_weights, ate_ipw, ipw_se, ipw_estimate, truncate_weights
from src.propensity_score.psm import nearest_neighbor_match
from src.propensity_score.ps_estimation import estimate_propensity
from src.propensity_score.stratification import stratify_and_estimate
from src.propensity_score.diagnostics import compute_smd, unsupported_units


@pytest.mark.parametrize("scores", [np.array([[.2], [.8]]), [.5], [np.nan, .5], [-.1, .5], [.5, 1.1]])
def test_invalid_propensity_vectors(scores):
    with pytest.raises(ValueError):
        compute_ipw_weights(scores, [1, 0])


@pytest.mark.parametrize("treatment", [[1, .5], [1, 2], [np.nan, 0], [[1], [0]], [1, 1]])
def test_invalid_treatment_is_not_coerced(treatment):
    with pytest.raises(ValueError):
        compute_ipw_weights([.3, .7], treatment)
    with pytest.raises(ValueError):
        estimate_propensity(np.array([[1.], [2.]]), treatment)


@pytest.mark.parametrize("q", [(1, 0), (-.1, .9), (.1, 1.1), (.5, .5), (.1,), (np.nan, .9)])
def test_invalid_truncation_bounds(q):
    with pytest.raises(ValueError):
        compute_ipw_weights([.3, .7], [1, 0], truncate=q)
    if len(q) == 2:
        with pytest.raises(ValueError):
            truncate_weights([1., 2.], *q)


def test_unknown_estimator_is_rejected_everywhere():
    df = pd.DataFrame({"treatment": [1, 0], "outcome": [2., 1.]})
    for call in [lambda: compute_ipw_weights([.3, .7], [1, 0], estimator="typo"),
                 lambda: ate_ipw([2, 1], [1, 0], [1, 1], estimator="typo"),
                 lambda: ipw_se([2, 1], [1, 0], [1, 1], estimator="typo"),
                 lambda: ipw_estimate(df, [.3, .7], estimator="typo")]:
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("weights", [[-1., 1.], [0., 1.], [np.inf, 1.], [[1.], [1.]], [1.]])
def test_invalid_outcome_weights(weights):
    with pytest.raises(ValueError):
        ate_ipw([2., 1.], [1, 0], weights)
    with pytest.raises(ValueError):
        ipw_se([2., 1.], [1, 0], weights)


@pytest.mark.parametrize("eps", [0, -.1, .5, np.nan])
def test_invalid_epsilon(eps):
    with pytest.raises(ValueError):
        compute_ipw_weights([.3, .7], [1, 0], eps=eps)


def test_matching_rejects_ambiguous_indices_and_invalid_calipers():
    df = pd.DataFrame({"treatment": [1, 0], "outcome": [2., 1.], "propensity": [.5, .5]})
    for caliper in [-.1, np.nan, np.inf]:
        with pytest.raises(ValueError):
            nearest_neighbor_match(df, caliper=caliper)
    df.index = [0, 0]
    with pytest.raises(ValueError, match="unique"):
        nearest_neighbor_match(df)


@pytest.mark.parametrize("n_strata", [0, -1, 1.5, True])
def test_invalid_stratum_counts(n_strata):
    df = pd.DataFrame({"treatment": [1, 0], "outcome": [2., 1.]})
    with pytest.raises(ValueError):
        stratify_and_estimate(df, [.3, .7], n_strata=n_strata)


def test_features_and_diagnostics_validate_dimensions():
    with pytest.raises(ValueError):
        estimate_propensity(np.array([1., 2.]), [1, 0])
    with pytest.raises(ValueError):
        estimate_propensity(np.array([[1.], [np.nan]]), [1, 0])
    with pytest.raises(ValueError):
        estimate_propensity(np.array([[1.], [2.]]), [1, 0], feature_names=["x", "y"])
    df = pd.DataFrame({"treatment": [1, 0], "x": [2., 1.]})
    with pytest.raises(ValueError):
        compute_smd(df, "x", weights=np.ones((2, 1)))
    with pytest.raises(ValueError):
        unsupported_units(df, [.3, .7], grid=0)
