r"""Data generating process for the retail loyalty propensity score workshop.

Implements the DAG:

    Age, Income, Education (X)  ->  VIP upgrade (T)  ->  Annual spend (Y)
             \_____________________/                 /
                     \_____________________________/

No unmeasured confounders. Baseline DGP contains no mediators or colliders.
The true ATE is known analytically (tau) for validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DGPParams:
    """Explicit functional-form parameters for the synthetic DGP."""

    n: int = 5000
    tau: float = 1500.0
    overlap_strength: float = 1.0
    seed: int = 42
    outcome_noise: float = 100.0

    # Outcome model: Y(0) = 1000 + 5*Age + 0.02*Income + 200*Education + eps
    outcome_intercept: float = 1000.0
    outcome_age_coef: float = 5.0
    outcome_income_coef: float = 0.02
    outcome_education_coef: float = 200.0

    # Treatment model: logit(p(T=1|X)) = -4 + 0.03*Age + 0.00004*Income + 0.5*Education
    treatment_intercept: float = -4.0
    treatment_age_coef: float = 0.03
    treatment_income_coef: float = 0.00004
    treatment_education_coef: float = 0.5


def true_ate(tau: float) -> float:
    """Known Average Treatment Effect under the DGP."""
    return tau


def true_propensity(X: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """True propensity score p(T=1 | X) via the logistic link."""
    logit = X @ coeffs
    return 1.0 / (1.0 + np.exp(-logit))


def _clip_values(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(values, lo, hi)


def generate_data(
    n: int = 5000,
    overlap_strength: float = 1.0,
    tau: float = 1500.0,
    seed: int = 42,
    outcome_noise: float = 100.0,
) -> pd.DataFrame:
    """Generate a synthetic retail loyalty observational dataset.

    Treatment is opt-in to a paid VIP tier (1) versus a standard account (0);
    outcome is annual spend in currency units. Under the default constant
    effect, VIP increases annual spend by 1,500 currency units per customer.

    Parameters
    ----------
    n : int
        Number of units.
    overlap_strength : float
        Scales the treatment-assignment coefficients. Larger values push
        propensity scores toward 0 or 1, creating poorer overlap / positivity
        problems (1.0 good, 2.0 poor, 4.0 extremely sparse). The logistic
        probabilities remain strictly between zero and one mathematically;
        finite samples may nevertheless contain only one treatment arm.
    tau : float
        True additive treatment effect.
    seed : int
        Random seed for reproducibility.
    outcome_noise : float
        Standard deviation of the outcome noise term.

    Returns
    -------
    pd.DataFrame
        Columns: age, income, education, treatment, outcome.
    """
    rng = np.random.default_rng(seed)
    params = DGPParams(
        n=n,
        tau=tau,
        overlap_strength=overlap_strength,
        seed=seed,
        outcome_noise=outcome_noise,
    )

    # Confounders L
    age = _clip_values(rng.normal(40.0, 12.0, size=n), 18.0, 80.0)
    income = _clip_values(rng.normal(60000.0, 15000.0, size=n), 20000.0, 150000.0)
    education = rng.choice([0, 1, 2], size=n, p=[0.3, 0.4, 0.3])

    # Treatment assignment model (scaled by overlap_strength)
    logit_ps = (
        params.treatment_intercept
        + overlap_strength * params.treatment_age_coef * age
        + overlap_strength * params.treatment_income_coef * income
        + overlap_strength * params.treatment_education_coef * education
    )
    ps = 1.0 / (1.0 + np.exp(-logit_ps))
    treatment = rng.binomial(1, ps, size=n)

    # Potential outcomes
    eps = rng.normal(0.0, params.outcome_noise, size=n)
    y0 = (
        params.outcome_intercept
        + params.outcome_age_coef * age
        + params.outcome_income_coef * income
        + params.outcome_education_coef * education
        + eps
    )
    y1 = y0 + tau

    # Observed outcome
    outcome = treatment * y1 + (1 - treatment) * y0

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "education": education,
            "treatment": treatment,
            "outcome": outcome,
        }
    )
    return df


def generate_dgp_report(df: pd.DataFrame) -> dict:
    """Summarize the generated dataset: ATE, overlap metrics, group balance."""
    treated = df[df["treatment"] == 1]
    control = df[df["treatment"] == 0]
    return {
        "n": len(df),
        "n_treated": len(treated),
        "n_control": len(control),
        "treat_rate": df["treatment"].mean(),
        "mean_outcome_treated": treated["outcome"].mean(),
        "mean_outcome_control": control["outcome"].mean(),
        "naive_ate": treated["outcome"].mean() - control["outcome"].mean(),
        "ps_min": df.get("propensity", pd.Series([np.nan])).min(),
        "ps_max": df.get("propensity", pd.Series([np.nan])).max(),
    }
