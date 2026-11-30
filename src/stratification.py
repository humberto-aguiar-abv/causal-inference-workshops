"""Stratification / subclassification on the propensity score.

Divides units into quantile strata of the propensity score, estimates the
within-stratum treatment effect, and pools across strata (weighted by stratum
size) to obtain an ATE estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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
    df_out = df.copy()
    df_out[ps_column] = np.asarray(propensity, dtype=float)

    # Assign strata by propensity score quintiles
    try:
        df_out["_stratum"] = pd.qcut(
            df_out[ps_column], q=n_strata, labels=False, duplicates="drop"
        )
    except ValueError:
        # Fallback: equal-width bins if qcut fails (e.g. too few unique values)
        df_out["_stratum"] = pd.cut(
            df_out[ps_column], bins=n_strata, labels=False, include_lowest=True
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
            var_t = y_t.var(ddof=1) if n_t > 1 else 0.0
            var_c = y_c.var(ddof=1) if n_c > 1 else 0.0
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

    # Pool across strata weighted by stratum share (ignoring empty strata)
    valid = [r for r in strata_results if not np.isnan(r.ate)]
    if valid:
        pooled_ate = float(sum(r.ate * r.weight for r in valid))
        # Variance of a weighted average of independent stratum estimates
        pooled_var = sum((r.weight**2) * (r.se**2) for r in valid)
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
