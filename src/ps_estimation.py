"""Propensity score estimation via logistic regression.

Provides a sklearn-based default estimator (fast, dependency-light) and a
statsmodels-based alternative that returns coefficient summaries for
pedagogical inspection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ._validation import binary_treatment


@dataclass
class PSModelResult:
    """Container for propensity score estimation output."""

    propensity: np.ndarray
    model: object
    coefficients: pd.DataFrame | None = None
    intercept: float | None = None


def estimate_propensity(
    X: np.ndarray | pd.DataFrame,
    treatment: np.ndarray | pd.Series,
    feature_names: list[str] | None = None,
    use_statsmodels: bool = False,
) -> PSModelResult:
    """Estimate propensity scores P(A=1 | X) via logistic regression.

    Parameters
    ----------
    X : array-like of shape (n_units, n_features)
        Pre-treatment covariates.
    treatment : array-like of shape (n_units,)
        Binary treatment indicator (0/1).
    feature_names : list of str, optional
        Names of the covariates, used for the coefficient table.
    use_statsmodels : bool, default False
        If True, fit with statsmodels Logit to obtain coefficient inference
        (standard errors, p-values), without regularization. Otherwise uses
        scikit-learn with L2 regularization (C=1).

    Returns
    -------
    PSModelResult
        propensity : predicted propensity scores (n_units,)
        model : fitted estimator object
        coefficients : coefficient table when feature names are supplied;
            statsmodels also includes standard errors and p-values
        intercept : intercept term
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[1] == 0 or not np.isfinite(X_arr).all():
        raise ValueError("X must be a finite two-dimensional feature matrix")
    y = binary_treatment(treatment, X_arr.shape[0])
    if feature_names is not None and len(feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names must match the number of features")

    if use_statsmodels:
        import statsmodels.api as sm

        X_with_const = sm.add_constant(X_arr, has_constant="add")
        model = sm.Logit(y, X_with_const).fit(disp=0)
        propensity = model.predict(X_with_const)
        names = feature_names if feature_names is not None else [f"x{i}" for i in range(X_arr.shape[1])]
        coef_table = pd.DataFrame(
            {
                "coef": model.params,
                "std_err": model.bse,
                "pvalue": model.pvalues,
            },
            index=["const"] + list(names),
        )
        return PSModelResult(
            propensity=propensity,
            model=model,
            coefficients=coef_table,
            intercept=float(model.params[0]),
        )

    model = LogisticRegression(
        C=1.0, solver="newton-cholesky", max_iter=1000, random_state=42
    )
    model.fit(X_arr, y)
    propensity = model.predict_proba(X_arr)[:, 1]
    coef_table = None
    if feature_names is not None:
        coef_table = pd.DataFrame(
            {
                "feature": feature_names,
                "coef": model.coef_[0],
            }
        )
    return PSModelResult(
        propensity=propensity,
        model=model,
        coefficients=coef_table,
        intercept=float(model.intercept_[0]),
    )


def add_propensity_scores(
    df: pd.DataFrame,
    X: np.ndarray | pd.DataFrame,
    treatment: np.ndarray | pd.Series,
    feature_names: list[str] | None = None,
    use_statsmodels: bool = False,
    ps_column: str = "propensity",
) -> tuple[pd.DataFrame, PSModelResult]:
    """Convenience wrapper: estimate PS and attach to a DataFrame copy.

    Returns the augmented DataFrame and the PSModelResult.
    """
    result = estimate_propensity(X, treatment, feature_names, use_statsmodels)
    df_out = df.copy()
    df_out[ps_column] = result.propensity
    return df_out, result
