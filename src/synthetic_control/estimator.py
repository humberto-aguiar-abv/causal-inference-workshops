"""Classical synthetic control with labeled inputs and simplex weights."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class SyntheticControlFitError(RuntimeError):
    """Optimization failed or returned an infeasible result."""


@dataclass(frozen=True)
class SyntheticControlResult:
    weights: pd.Series
    fit_years: tuple
    intervention_year: int
    scale: float
    feature_specification: str
    objective: float
    success: bool
    status: int
    message: str
    iterations: int
    min_weight: float
    sum_error: float


def _validate_matrix(donors):
    if not isinstance(donors, pd.DataFrame) or donors.empty:
        raise ValueError("donors must be a nonempty labeled DataFrame")
    if donors.index.has_duplicates or donors.columns.has_duplicates:
        raise ValueError("donor years and identities must be unique")
    if any(not isinstance(x, str) or not x.strip() for x in donors.columns):
        raise ValueError("donor identities must be nonempty strings")
    try:
        years = np.asarray(donors.index, dtype=float)
        values = donors.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("donor years and outcomes must be numeric") from exc
    if not np.isfinite(years).all() or not np.equal(years, np.floor(years)).all():
        raise ValueError("years must be finite integers")
    if not np.isfinite(values).all():
        raise ValueError("donor outcomes must be finite")


def fit_synthetic_control(treated, donors, intervention_year, ftol=1e-10, maxiter=2000, feasibility_tol=1e-8):
    """Fit pre-intervention annual outcomes with nonnegative, sum-one weights."""
    _validate_matrix(donors)
    if not isinstance(treated, pd.Series) or treated.index.has_duplicates:
        raise ValueError("treated must be a Series with unique years")
    if treated.name in donors.columns:
        raise ValueError("treated unit cannot be a donor")
    if set(treated.index) != set(donors.index):
        raise ValueError("treated and donor years must match")
    donors = donors.sort_index().reindex(sorted(donors.columns), axis=1)
    treated = treated.reindex(donors.index)
    if np.any(np.asarray(donors.index, dtype=float) >= intervention_year):
        raise ValueError("fitting years must precede intervention")
    y = treated.to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("treated outcomes must be finite")
    x = donors.to_numpy(dtype=float)
    scale = float(x.std(ddof=0)) or 1.0
    x, y = x / scale, y / scale
    n = x.shape[1]
    objective = lambda w: float(np.mean((y - x @ w) ** 2))
    gradient = lambda w: 2 * x.T @ (x @ w - y) / len(y)
    result = minimize(objective, np.full(n, 1 / n), jac=gradient, method="SLSQP",
                      bounds=[(0, 1)] * n,
                      constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1,
                                   "jac": lambda w: np.ones(n)},
                      options={"ftol": ftol, "maxiter": maxiter})
    w = np.asarray(result.x, dtype=float)
    if (not result.success or w.shape != (n,) or not np.isfinite(w).all()
            or not np.isfinite(result.fun) or not np.isfinite(objective(w))
            or np.min(w) < -feasibility_tol or np.max(w) > 1 + feasibility_tol
            or abs(w.sum() - 1) > feasibility_tol):
        raise SyntheticControlFitError(f"SLSQP failed or returned infeasible weights: {result.message}")
    return SyntheticControlResult(pd.Series(w, index=donors.columns, name="weight"),
                                  tuple(donors.index), int(intervention_year), scale,
                                  "annual pre-treatment outcomes; V=I/K; common donor scale",
                                  float(objective(w)), bool(result.success), int(result.status),
                                  str(result.message), int(result.nit), float(w.min()),
                                  float(abs(w.sum() - 1)))


def predict_synthetic(result, donors):
    """Predict in original units, matching donor identities rather than positions."""
    _validate_matrix(donors)
    if set(donors.columns) != set(result.weights.index):
        raise ValueError("prediction donor identities do not match fit")
    return donors.loc[:, result.weights.index].astype(float).dot(result.weights).rename("synthetic")


def estimate_effects(result, treated, donors):
    """Return all labeled gaps and the equally weighted post-intervention mean."""
    prediction = predict_synthetic(result, donors)
    if treated.index.has_duplicates or set(treated.index) != set(prediction.index):
        raise ValueError("treated and prediction years must match")
    observed = treated.reindex(prediction.index).astype(float)
    if not np.isfinite(observed).all():
        raise ValueError("treated outcomes must be finite")
    table = pd.DataFrame({"observed": observed, "synthetic": prediction})
    table["gap"] = table.observed - table.synthetic
    table["post"] = table.index >= result.intervention_year
    post = table.loc[table.post, "gap"]
    return table, float(post.mean()) if len(post) else np.nan
