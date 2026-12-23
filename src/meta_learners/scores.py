"""Orthogonal and doubly robust scores with explicit numerical checks."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScoreResult:
    scores: np.ndarray
    estimate: float
    standard_error: float
    n_clipped: int
    target: str
    inference: str


def _vector(value, name, n=None):
    x = np.asarray(value, dtype=float)
    if x.ndim != 1 or not len(x) or (n is not None and len(x) != n) or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite aligned nonempty vector")
    return x


def dr_scores(y, treatment, propensity, mu0, mu1, *, clip=1e-6):
    """DR potential-outcome difference; score SE conditions on fitted nuisances."""
    y = _vector(y, "outcome")
    a = _vector(treatment, "treatment", len(y))
    p = _vector(propensity, "propensity", len(y))
    m0 = _vector(mu0, "mu0", len(y))
    m1 = _vector(mu1, "mu1", len(y))
    if not np.isin(a, [0, 1]).all() or set(a) != {0, 1}:
        raise ValueError("both binary treatment arms are required")
    if not np.isfinite(clip) or not 0 < clip < .5 or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid propensity or clipping threshold")
    e = np.clip(p, clip, 1-clip)
    values = m1-m0 + a*(y-m1)/e - (1-a)*(y-m0)/(1-e)
    se = float(values.std(ddof=1)/np.sqrt(len(y))) if len(y) > 1 else float("nan")
    return ScoreResult(values, float(values.mean()), se, int(np.count_nonzero(e != p)),
                       "ATE or conditional DR pseudo-outcome", "evaluation sample; fitted nuisances treated as fixed")


def plr_score(y, treatment, propensity, outcome_mean, *, denominator_tol=1e-12):
    """Partialling-out PLR coefficient and its denominator-aware influence SE."""
    y = _vector(y, "outcome")
    a = _vector(treatment, "treatment", len(y))
    e = _vector(propensity, "propensity", len(y))
    ell = _vector(outcome_mean, "outcome_mean", len(y))
    if set(a) != {0, 1} or np.any((e < 0) | (e > 1)):
        raise ValueError("invalid treatment or propensity")
    residual_a, residual_y = a-e, y-ell
    denominator = np.mean(residual_a**2)
    if denominator <= denominator_tol:
        raise ValueError("insufficient residual treatment variation")
    theta = np.mean(residual_a*residual_y)/denominator
    influence = residual_a*(residual_y-theta*residual_a)/denominator
    se = float(influence.std(ddof=1)/np.sqrt(len(y)))
    return ScoreResult(influence, float(theta), se, 0, "PLR overlap-weighted effect", "orthogonal score influence SE")
