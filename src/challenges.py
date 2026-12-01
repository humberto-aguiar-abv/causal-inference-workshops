"""Hands-on coding challenges for the propensity score workshop.

Each challenge exposes a prompt (for participants) and a solution key
(revealed after the exercise). Solutions live here so they can be unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dgp import generate_data, true_ate
from .diagnostics import smd_pre_post
from .ipw import compute_ipw_weights, ipw_estimate
from .ps_estimation import estimate_propensity
from .psm import nearest_neighbor_match


@dataclass
class Challenge:
    name: str
    prompt: str
    solution_fn: callable


CHALLENGE_1_PROMPT = """
### Challenge 1: Caliper-based Propensity Score Matching

Implement 1:1 nearest-neighbor PSM with a caliper of 0.1 (in propensity-score
units). Using the good-overlap dataset (overlap_strength=1.0):

1. Estimate propensity scores via logistic regression.
2. Match treated units to controls with `caliper=0.1`.
3. Report:
   - Number of treated units matched / unmatched.
   - Post-match standardized mean differences (SMDs) for each covariate.
   - The effect among matched treated units vs. the true effect (1500).
     Here the effect is constant, so this target equals the ATT and ATE.

Are all post-match SMDs below 0.10? How close is the matched ATT to 1500?
"""


def challenge_1_solution(seed: int = 42) -> dict:
    df = generate_data(n=5000, overlap_strength=1.0, tau=1500.0, seed=seed)
    ps_result = estimate_propensity(
        df[["age", "income", "education"]].values,
        df["treatment"].values,
        feature_names=["age", "income", "education"],
    )
    df_ps = df.copy()
    df_ps["propensity"] = ps_result.propensity

    match = nearest_neighbor_match(df_ps, ps_column="propensity", caliper=0.1)
    matched = match.matched_df

    smds = smd_pre_post(df_ps, matched, covariates=["age", "income", "education"])

    return {
        "n_matched": match.n_matched,
        "n_unmatched_treated": match.n_unmatched_treated,
        "att": match.att,
        "true_ate": true_ate(1500.0),
        "att_error": abs(match.att - 1500.0),
        "smds": smds,
        "all_balanced": bool((smds["smd_post"].abs() < 0.10).all()),
    }


CHALLENGE_2_PROMPT = """
### Challenge 2: IPW with Weight Truncation

Using the poor-overlap dataset (overlap_strength=2.0):

1. Estimate propensity scores.
2. Compute IPW weights under Hajek normalization.
3. Compare the untruncated Hajek ATE vs. a truncated version (1st–99th
   percentile) vs. the Horvitz-Thompson ATE to the true ATE (1500).
4. Inspect weight diagnostics: max weight, % weights > 10.

Which estimator is closest to 1500? How does truncation affect the estimate
and the extreme-weight share?
"""


def challenge_2_solution(seed: int = 42) -> dict:
    df = generate_data(n=5000, overlap_strength=2.0, tau=1500.0, seed=seed)
    ps_result = estimate_propensity(
        df[["age", "income", "education"]].values,
        df["treatment"].values,
        feature_names=["age", "income", "education"],
    )
    df_ps = df.copy()
    df_ps["propensity"] = ps_result.propensity

    results = {
        "ht": ipw_estimate(df_ps, ps_result.propensity, estimator="ht"),
        "hajek": ipw_estimate(df_ps, ps_result.propensity, estimator="hajek"),
        "hajek_truncated": ipw_estimate(
            df_ps, ps_result.propensity, estimator="hajek", truncate=(0.01, 0.99)
        ),
    }

    return {
        "ht_ate": results["ht"].ate_ht,
        "ht_se": results["ht"].se_ht,
        "hajek_ate": results["hajek"].ate_hajek,
        "hajek_se": results["hajek"].se_hajek,
        "hajek_truncated_ate": results["hajek_truncated"].ate_hajek,
        "true_ate": true_ate(1500.0),
        "weight_stats_untruncated": results["hajek"].weight_stats,
        "weight_stats_truncated": results["hajek_truncated"].weight_stats,
    }


CHALLENGES = [
    Challenge("challenge_1", CHALLENGE_1_PROMPT, challenge_1_solution),
    Challenge("challenge_2", CHALLENGE_2_PROMPT, challenge_2_solution),
]
