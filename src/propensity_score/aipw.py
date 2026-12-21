"""Augmented inverse probability weighting for an average treatment effect.

AIPW combines a propensity score and two conditional outcome regressions.
The score estimator is consistent if either the treatment model or both
outcome regressions are consistent, under the usual causal assumptions and
regularity conditions. Neither model repairs unmeasured confounding or lack
of overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ._validation import binary_treatment, propensity_vector, vector


@dataclass
class AIPWResult:
    """ATE, diagnostic scores, and an illustrative fixed-nuisance standard error."""

    ate: float
    se: float
    scores: np.ndarray
    propensity: np.ndarray
    mu1: np.ndarray
    mu0: np.ndarray
    n_clipped: int
    outcome_models: tuple[object, object] | None = None
    se_method: str = "fixed_nuisance"


def aipw_from_predictions(
    outcome: np.ndarray,
    treatment: np.ndarray,
    propensity: np.ndarray,
    mu1: np.ndarray,
    mu0: np.ndarray,
    eps: float = 1e-8,
) -> AIPWResult:
    """Compute AIPW from row-aligned propensity and potential-outcome predictions.

    ``mu1`` and ``mu0`` estimate E[Y | T=1, X] and E[Y | T=0, X] for
    every customer, including counterfactual predictions. Probabilities are
    clipped to [eps, 1-eps]; the number changed is returned. Clipping can
    introduce bias if the propensity model is the only correct nuisance model.

    The score-based SE treats nuisance predictions as fixed. It is an
    illustrative approximation, not a generic full-procedure confidence
    interval under misspecification or flexible same-sample fitting.
    """
    if not np.isfinite(eps) or not 0 < eps < .5:
        raise ValueError("eps must be between 0 and 0.5")
    y = vector(outcome, "outcome")
    t = binary_treatment(treatment, len(y))
    raw_p = propensity_vector(propensity, len(y))
    mu1 = vector(mu1, "mu1", len(y))
    mu0 = vector(mu0, "mu0", len(y))
    p = np.clip(raw_p, eps, 1 - eps)
    scores = mu1 - mu0 + t * (y - mu1) / p - (1 - t) * (y - mu0) / (1 - p)
    return AIPWResult(
        ate=float(np.mean(scores)),
        se=float(np.std(scores, ddof=1) / np.sqrt(len(y))) if len(y) > 1 else np.nan,
        scores=scores,
        propensity=p,
        mu1=mu1,
        mu0=mu0,
        n_clipped=int(np.count_nonzero(p != raw_p)),
    )


def aipw_estimate(
    df: pd.DataFrame,
    X: np.ndarray | pd.DataFrame,
    propensity: np.ndarray,
    treatment_column: str = "treatment",
    outcome_column: str = "outcome",
    eps: float = 1e-8,
) -> AIPWResult:
    """Fit separate linear outcome models and estimate the ATE with AIPW.

    X and propensity must be aligned with df rows. Models are fitted and
    evaluated on the same sample for teaching transparency. Use
    ``aipw_from_predictions`` with out-of-fold predictions for cross-fitting
    or other nuisance-model specifications. Cross-fitting alone does not
    remove the need for appropriate inference and identifying assumptions.
    """
    y = vector(df[outcome_column], "outcome")
    t = binary_treatment(df[treatment_column], len(y))
    features = np.asarray(X, dtype=float)
    if (features.ndim != 2 or features.shape[0] != len(y)
            or not features.shape[1] or not np.isfinite(features).all()):
        raise ValueError("X must be a finite feature matrix aligned with df")
    model0 = LinearRegression().fit(features[t == 0], y[t == 0])
    model1 = LinearRegression().fit(features[t == 1], y[t == 1])
    result = aipw_from_predictions(
        y, t, propensity, model1.predict(features), model0.predict(features), eps
    )
    result.outcome_models = (model0, model1)
    return result
