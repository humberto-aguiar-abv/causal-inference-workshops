"""Stratification / subclassification on the propensity score.

Divides units into quantile strata of the propensity score, estimates the
within-stratum treatment effect, and pools across strata (weighted by stratum
size) to obtain an ATE estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import binary_treatment, propensity_vector, vector


@dataclass
class StratumResult:
    """Result for a single propensity-score stratum."""

    stratum: int
    n_treated: int
    n_control: int
    ate: float
    se: float
    weight: float  # stratum share of the full sample


@dataclass
class StratificationResult:
    """Container for stratification output."""

    pooled_ate: float
    pooled_se: float
    strata: list[StratumResult]
    stratum_df: pd.DataFrame


def stratify_and_estimate(
    df: pd.DataFrame,
    propensity: np.ndarray,
    treatment_column: str = "treatment",
    outcome_column: str = "outcome",
    n_strata: int = 5,
    ps_column: str = "propensity",
) -> StratificationResult:
    """Stratify units into propensity-score quantiles and estimate pooled ATE.

    Missing an arm in any stratum makes the full-sample estimate unavailable.
    Singleton arms allow a point estimate but not a variance estimate.
    Standard errors treat stratum assignments as fixed; finite bins may retain
    confounding even with a correctly specified propensity model.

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
    n_strata : int, default 5
        Number of quantile strata (quintiles by default).
    ps_column : str
        Column name under which to store propensity scores in the output frame.

    Returns
    -------
    StratificationResult
    """
    if isinstance(n_strata, bool) or not isinstance(n_strata, (int, np.integer)) or n_strata < 1:
        raise ValueError("n_strata must be a positive integer")
    binary_treatment(df[treatment_column], require_both=False)
    vector(df[outcome_column], "outcome", len(df))
    scores = propensity_vector(propensity, len(df))
    df_out = df.copy()
    df_out[ps_column] = scores

    # A constant score defines one stratum; qcut otherwise returns all NaNs.
    if np.unique(scores).size == 1:
        df_out["_stratum"] = 0
    else:
        df_out["_stratum"] = pd.qcut(
            scores, q=n_strata, labels=False, duplicates="drop"
        )

    strata_results: list[StratumResult] = []
    n_total = len(df_out)

    for s in sorted(df_out["_stratum"].dropna().unique()):
        sub = df_out[df_out["_stratum"] == s]
        treated = sub[sub[treatment_column] == 1]
        control = sub[sub[treatment_column] == 0]
        n_t = len(treated)
        n_c = len(control)
        weight = len(sub) / n_total

        if n_t == 0 or n_c == 0:
            ate = np.nan
            se = np.nan
        else:
            y_t = treated[outcome_column].values
            y_c = control[outcome_column].values
            ate = float(y_t.mean() - y_c.mean())
            var_t = y_t.var(ddof=1) if n_t > 1 else np.nan
            var_c = y_c.var(ddof=1) if n_c > 1 else np.nan
            se = float(np.sqrt(var_t / n_t + var_c / n_c))

        strata_results.append(
            StratumResult(
                stratum=int(s),
                n_treated=n_t,
                n_control=n_c,
                ate=ate,
                se=se,
                weight=weight,
            )
        )

    # Every nonempty stratum contributes to the full-sample target. Missing
    # an arm makes that target unavailable; silently skipping it imputes zero.
    if strata_results and all(np.isfinite(r.ate) for r in strata_results):
        pooled_ate = float(sum(r.ate * r.weight for r in strata_results))
        pooled_var = sum((r.weight ** 2) * (r.se ** 2) for r in strata_results)
        pooled_se = float(np.sqrt(pooled_var))
    else:
        pooled_ate = np.nan
        pooled_se = np.nan

    stratum_df = pd.DataFrame(
        [
            {
                "stratum": r.stratum,
                "n_treated": r.n_treated,
                "n_control": r.n_control,
                "ate": r.ate,
                "se": r.se,
                "weight": r.weight,
            }
            for r in strata_results
        ]
    )

    return StratificationResult(
        pooled_ate=pooled_ate,
        pooled_se=pooled_se,
        strata=strata_results,
        stratum_df=stratum_df,
    )
