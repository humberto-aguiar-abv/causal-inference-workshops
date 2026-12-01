"""Input checks shared by the workshop estimators."""

import numpy as np


def vector(values, name, length=None, allow_empty=False):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if length is not None and len(result) != length:
        raise ValueError(f"{name} must have length {length}")
    if not allow_empty and not len(result):
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def binary_treatment(values, length=None, require_both=True, allow_empty=False):
    result = vector(values, "treatment", length, allow_empty)
    if not np.isin(result, [0, 1]).all():
        raise ValueError("treatment must contain only 0 and 1")
    if require_both and np.unique(result).size != 2:
        raise ValueError("both treatment arms are required")
    return result.astype(int)


def propensity_vector(values, length=None, allow_empty=False):
    result = vector(values, "propensity", length, allow_empty)
    if ((result < 0) | (result > 1)).any():
        raise ValueError("propensity scores must be between 0 and 1")
    return result


def weight_vector(values, length=None, allow_empty=False):
    result = vector(values, "weights", length, allow_empty)
    if (result < 0).any():
        raise ValueError("weights must be nonnegative")
    return result


def check_estimator(estimator):
    if estimator not in ("ht", "hajek"):
        raise ValueError("estimator must be 'ht' or 'hajek'")


def check_quantiles(quantiles):
    q = np.asarray(quantiles, dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all() or not 0 <= q[0] < q[1] <= 1:
        raise ValueError("truncation quantiles must satisfy 0 <= low < high <= 1")
    return q
