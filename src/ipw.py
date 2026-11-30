"""Inverse Probability Weighting (IPW).

Implements the two classical normalizations of the inverse-probability-weighted
estimator, plus weight truncation for stability:

* **Horvitz-Thompson (HT)** - both arms are normalized by the full sample
  size ``n``. This is the estimator whose standard error reflects the
  implied effective sample size of the weights.
* **Hajek (self-normalized)** - each arm is normalized by its own sum of
  weights. Under a misspecified propensity model this collapses to the
  *weighted regression* estimator, which makes it easy to diagnose a
  misspecification: both drift to the same biased value.

Both estimators are consistent when the propensity model is correct. They
differ in finite samples, in their standard errors, and — most instructively
— in how they fail when the propensity model is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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

    @property
    def ate(self) -> float:
        """Point estimate for the estimator this result was built with."""
        return self.ate_hajek if not np.isnan(self.ate_hajek) else self.ate_ht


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
    e = np.clip(np.asarray(propensity, dtype=float), eps, 1.0 - eps)
    a = np.asarray(treatment, dtype=int).ravel()

    # Raw Horvitz-Thompson weights
    w = np.where(a == 1, 1.0 / e, 1.0 / (1.0 - e))

    # Optional truncation (winsorization) at the given quantiles
    if truncate is not None:
        q_low, q_high = truncate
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
    """Approximate standard error of the IPW ATE (sandwich/influence function).

    The propensity scores are treated as known, so this standard error does
    **not** propagate the uncertainty of the propensity model itself. It is
    therefore a lower bound on the true sampling uncertainty; bootstrap the
    whole pipeline (including PS refitting) when you need that.

    The estimating function is
        psi_i = w_i * [ t_i (y_i - mu1) - (1 - t_i)(y_i - mu0) ]
    and Var(ate_hat) ~ sum_i (psi_i - psi_bar)^2 / n^2.
    """
    n = len(y)
    mu1, mu0, _ = _arm_moments(y, a, w, estimator)
    psi = w * ((a == 1).astype(float) * (y - mu1) - (a == 0).astype(float) * (y - mu0))
    return float(np.sqrt(np.sum((psi - psi.mean()) ** 2)) / n)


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
    y = np.asarray(outcome, dtype=float)
    a = np.asarray(treatment, dtype=int).ravel()
    w = np.asarray(weights, dtype=float)
    _, _, ate = _arm_moments(y, a, w, estimator)
    return float(ate)


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size: (sum w)^2 / sum(w^2)."""
    w = np.asarray(weights, dtype=float)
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
    y = df[outcome_column].values
    a = df[treatment_column].values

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
    w = np.asarray(weights, dtype=float)
    lo = np.quantile(w, q_low)
    hi = np.quantile(w, q_high)
    return np.clip(w, lo, hi)
