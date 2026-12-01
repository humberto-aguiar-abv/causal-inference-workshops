"""Inverse Probability Weighting (IPW).

Implements the two classical normalizations of the inverse-probability-weighted
estimator, plus weight truncation for stability:

* **Horvitz-Thompson (HT)** - both arms are normalized by the full sample
  size ``n``.
* **Hajek (self-normalized)** - each arm is normalized by its own sum of
  weights. This equals the coefficient of treatment in a weighted
  regression on an intercept and binary treatment, for any positive weights.

Both estimators are consistent when the propensity model is correct. They
can differ in finite samples and under propensity model misspecification.
Their agreement is not a test of correct model specification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import (
    binary_treatment, check_estimator, check_quantiles,
    propensity_vector, vector, weight_vector,
)


@dataclass
class IPWResult:
    """Container for IPW output."""

    weights: np.ndarray
    raw_weights: np.ndarray
    ate_ht: float
    ate_hajek: float
    se_ht: float
    se_hajek: float
    weight_stats: dict
    truncation_applied: bool
    truncation_quantiles: tuple[float, float] | None = None
    estimator: str = "hajek"
    se_method: str = "fixed_propensity"

    @property
    def ate(self) -> float:
        """Point estimate for the estimator this result was built with."""
        return self.ate_ht if self.estimator == "ht" else self.ate_hajek


def compute_ipw_weights(
    propensity: np.ndarray,
    treatment: np.ndarray,
    estimator: str = "hajek",
    truncate: tuple[float, float] | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute IPW weights.

    Parameters
    ----------
    propensity : array-like of shape (n_units,)
        Estimated propensity scores P(A=1 | X).
    treatment : array-like of shape (n_units,)
        Binary treatment indicator (0/1).
    estimator : {'ht', 'hajek'}, default 'hajek'
        'ht' returns raw Horvitz-Thompson weights: 1/e for treated,
        1/(1-e) for control.
        'hajek' normalizes the weights so they sum to the arm size within
        each treatment arm (the standard practice for weighted regression).
    truncate : tuple of (q_low, q_high), optional
        Quantiles for weight truncation (e.g. (0.01, 0.99)). Weights below
        the q_low quantile are raised to it; weights above q_high are capped.
    eps : float
        Floor for propensity scores to avoid division by zero.

    Returns
    -------
    np.ndarray
        Weight per unit.
    """
    check_estimator(estimator)
    if not np.isfinite(eps) or not 0 < eps < 0.5:
        raise ValueError("eps must be between 0 and 0.5")
    a = binary_treatment(treatment)
    e = np.clip(propensity_vector(propensity, len(a)), eps, 1.0 - eps)

    # Raw Horvitz-Thompson weights
    w = np.where(a == 1, 1.0 / e, 1.0 / (1.0 - e))

    # Optional truncation (winsorization) at the given quantiles
    if truncate is not None:
        q_low, q_high = check_quantiles(truncate)
        lo = np.quantile(w, q_low)
        hi = np.quantile(w, q_high)
        w = np.clip(w, lo, hi)

    # Hajek normalization: weights sum to the arm size within each arm
    if estimator == "hajek":
        n_t = int(np.sum(a == 1))
        n_c = int(np.sum(a == 0))
        w_t = w[a == 1].sum()
        w_c = w[a == 0].sum()
        if w_t > 0:
            w[a == 1] = w[a == 1] * (n_t / w_t)
        if w_c > 0:
            w[a == 0] = w[a == 0] * (n_c / w_c)

    return w


def _arm_moments(
    y: np.ndarray,
    a: np.ndarray,
    w: np.ndarray,
    estimator: str,
) -> tuple[float, float, float]:
    """Return (mu1, mu0, ate) for the requested normalization."""
    n = len(y)
    t = a == 1
    c = a == 0
    if estimator == "ht":
        # Both arms normalized by the full sample size n.
        mu1 = float(np.sum(w[t] * y[t]) / n)
        mu0 = float(np.sum(w[c] * y[c]) / n)
    else:  # hajek: normalized by the arm's own sum of weights
        sw_t = float(np.sum(w[t]))
        sw_c = float(np.sum(w[c]))
        mu1 = float(np.sum(w[t] * y[t]) / sw_t) if sw_t > 0 else np.nan
        mu0 = float(np.sum(w[c] * y[c]) / sw_c) if sw_c > 0 else np.nan
    return mu1, mu0, mu1 - mu0


def ipw_se(
    y: np.ndarray,
    a: np.ndarray,
    w: np.ndarray,
    estimator: str = "hajek",
) -> float:
    """Influence-function SE with propensity scores treated as fixed.

    HT uses the signed weighted outcome. Hajek uses arm-centered residuals
    divided by the average arm weight. The result does not include fitting
    the propensity model or estimating truncation thresholds, and is neither
    a general lower nor upper bound for that full procedure's uncertainty.
    For smooth IPW procedures, use a joint estimating-equation sandwich or
    a bootstrap that refits the complete procedure for full inference.
    """
    check_estimator(estimator)
    y = vector(y, "outcome")
    a = binary_treatment(a, len(y))
    w = weight_vector(w, len(y))
    if any(w[a == arm].sum() <= 0 for arm in (0, 1)):
        raise ValueError("each arm must have positive total weight")
    n = len(y)
    mu1, mu0, ate = _arm_moments(y, a, w, estimator)
    if estimator == "ht":
        psi = np.where(a == 1, w * y, -w * y) - ate
    else:
        psi = (
            (a == 1) * w * (y - mu1) / (w[a == 1].sum() / n)
            - (a == 0) * w * (y - mu0) / (w[a == 0].sum() / n)
        )
    return float(np.std(psi, ddof=0) / np.sqrt(n))


def ate_ipw(
    outcome: np.ndarray,
    treatment: np.ndarray,
    weights: np.ndarray,
    estimator: str = "hajek",
) -> float:
    """Estimate the ATE from IPW weights.

    Parameters
    ----------
    outcome : array-like of shape (n_units,)
        Observed outcome.
    treatment : array-like of shape (n_units,)
        Binary treatment indicator.
    weights : array-like of shape (n_units,)
        IPW weights (raw or normalized; see ``compute_ipw_weights``).
    estimator : {'ht', 'hajek'}, default 'hajek'
        'ht' normalizes both arms by n; 'hajek' normalizes each arm by its
        own sum of weights.

    Returns
    -------
    float
        Estimated ATE.
    """
    check_estimator(estimator)
    y = vector(outcome, "outcome")
    a = binary_treatment(treatment, len(y))
    w = weight_vector(weights, len(y))
    if any(w[a == arm].sum() <= 0 for arm in (0, 1)):
        raise ValueError("each arm must have positive total weight")
    _, _, ate = _arm_moments(y, a, w, estimator)
    return float(ate)


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size: (sum w)^2 / sum(w^2)."""
    w = weight_vector(weights, allow_empty=True)
    denom = float(np.sum(w**2))
    if denom == 0:
        return 0.0
    return float(np.sum(w) ** 2 / denom)


def ipw_estimate(
    df: pd.DataFrame,
    propensity: np.ndarray,
    treatment_column: str = "treatment",
    outcome_column: str = "outcome",
    estimator: str = "hajek",
    truncate: tuple[float, float] | None = None,
) -> IPWResult:
    """End-to-end IPW estimation with diagnostics.

    Both normalizations are always computed so they can be compared; the
    ``estimator`` argument decides which weights are returned in ``weights``.

    Parameters
    ----------
    df : pd.DataFrame
        Source data.
    propensity : array-like
        Estimated propensity scores aligned with df rows.
    treatment_column : str
        Name of the treatment column.
    outcome_column : str
        Name of the outcome column.
    estimator : {'ht', 'hajek'}
        Which normalization to return the weights for.
    truncate : tuple of (q_low, q_high), optional
        Weight truncation quantiles.

    Returns
    -------
    IPWResult
    """
    check_estimator(estimator)
    y = vector(df[outcome_column], "outcome")
    a = binary_treatment(df[treatment_column], len(y))

    raw_weights = compute_ipw_weights(propensity, a, estimator="ht", truncate=truncate)
    normalized_weights = compute_ipw_weights(
        propensity, a, estimator="hajek", truncate=truncate
    )

    mu1_ht, mu0_ht, ate_ht = _arm_moments(y, a, raw_weights, "ht")
    mu1_hj, mu0_hj, ate_hj = _arm_moments(y, a, raw_weights, "hajek")

    weight_stats = {
        "max_weight": float(np.max(raw_weights)),
        "mean_weight": float(np.mean(raw_weights)),
        "pct_weights_gt_10": float(np.mean(raw_weights > 10) * 100),
        "pct_weights_gt_100": float(np.mean(raw_weights > 100) * 100),
        "sum_treated": float(np.sum(raw_weights[a == 1])),
        "sum_control": float(np.sum(raw_weights[a == 0])),
        "n_effective": effective_sample_size(raw_weights),
        "n_effective_treated": effective_sample_size(raw_weights[a == 1]),
        "n_effective_control": effective_sample_size(raw_weights[a == 0]),
        "mu1_ht": mu1_ht,
        "mu0_ht": mu0_ht,
        "mu1_hajek": mu1_hj,
        "mu0_hajek": mu0_hj,
    }

    return IPWResult(
        weights=raw_weights if estimator == "ht" else normalized_weights,
        raw_weights=raw_weights,
        ate_ht=ate_ht,
        ate_hajek=ate_hj,
        se_ht=ipw_se(y, a, raw_weights, estimator="ht"),
        se_hajek=ipw_se(y, a, raw_weights, estimator="hajek"),
        weight_stats=weight_stats,
        truncation_applied=truncate is not None,
        truncation_quantiles=truncate,
        estimator=estimator,
    )


def ipw_compare(
    df: pd.DataFrame,
    propensity: np.ndarray,
    treatment_column: str = "treatment",
    outcome_column: str = "outcome",
    truncate: tuple[float, float] | None = None,
) -> dict[str, IPWResult]:
    """Run IPW under HT, Hajek, and (optionally) truncated variants."""
    results = {}
    results["ht"] = ipw_estimate(
        df, propensity, treatment_column, outcome_column, estimator="ht",
        truncate=truncate,
    )
    results["hajek"] = ipw_estimate(
        df, propensity, treatment_column, outcome_column, estimator="hajek",
        truncate=truncate,
    )
    return results


def truncate_weights(
    weights: np.ndarray,
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> np.ndarray:
    """Truncate (winsorize) weights at the q_low and q_high quantiles."""
    q_low, q_high = check_quantiles((q_low, q_high))
    w = weight_vector(weights)
    lo = np.quantile(w, q_low)
    hi = np.quantile(w, q_high)
    return np.clip(w, lo, hi)
