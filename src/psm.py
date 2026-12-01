"""Propensity Score Matching (PSM): 1:1 nearest-neighbor matching.

Implements caliper matching on the propensity score scale and estimates the
effect among matched treated units (the full ATT only with adequate coverage).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import binary_treatment, propensity_vector, vector


@dataclass
class PSMResult:
    """Container for PSM output."""

    matched_df: pd.DataFrame
    pairs: list[tuple[object, object]]
    n_matched: int
    n_unmatched_treated: int
    att: float
    att_se: float = np.nan


def nearest_neighbor_match(
    df: pd.DataFrame,
    ps_column: str = "propensity",
    treatment_column: str = "treatment",
    caliper: float | None = None,
    replace: bool = False,
    outcome_column: str = "outcome",
) -> PSMResult:
    """1:1 nearest-neighbor propensity score matching.

    Matches each treated unit to the closest control unit by absolute
    propensity-score distance. Optionally enforces a caliper (max allowed
    distance) and allows or disallows reuse of control units. Matching is
    greedy in treated dataframe order; ties use control dataframe order.
    The target is the effect among matched treated units. With heterogeneous
    effects this need not equal the full ATT. att_se is a descriptive paired
    SE for disjoint pairs, not a full correction for matching or PS fitting.
    It is unavailable (NaN) with replacement or fewer than two pairs.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing treatment, propensity scores, and outcome.
    ps_column : str
        Name of the propensity score column.
    treatment_column : str
        Name of the binary treatment column.
    caliper : float, optional
        Maximum allowed propensity-score distance for a match. Units whose
        nearest neighbor is farther than caliper are left unmatched.
    replace : bool, default False
        If True, control units can be matched to multiple treated units.
    outcome_column : str
        Name of the outcome column.

    Returns
    -------
    PSMResult
    """
    if not df.index.is_unique:
        raise ValueError("matching requires a unique dataframe index")
    if caliper is not None and (not np.isfinite(caliper) or caliper < 0):
        raise ValueError("caliper must be finite and nonnegative")
    binary_treatment(df[treatment_column], require_both=False, allow_empty=True)
    propensity_vector(df[ps_column], len(df), allow_empty=True)
    vector(df[outcome_column], "outcome", len(df), allow_empty=True)
    treated_idx = df.index[df[treatment_column] == 1].tolist()
    control_idx = df.index[df[treatment_column] == 0].tolist()

    ps_treated = df.loc[treated_idx, ps_column].values
    ps_control = df.loc[control_idx, ps_column].values

    pairs: list[tuple[object, object]] = []
    used_controls: set = set()
    control_position = {idx: pos for pos, idx in enumerate(control_idx)}

    for t_idx, t_ps in zip(treated_idx, ps_treated):
        if not control_idx or (not replace and len(used_controls) == len(control_idx)):
            break
        distances = np.abs(ps_control - t_ps)
        if not replace:
            distances = distances.copy()
            for c_idx in used_controls:
                distances[control_position[c_idx]] = np.inf
        nearest_pos = int(np.argmin(distances))
        nearest_dist = float(distances[nearest_pos])
        if caliper is not None and nearest_dist > caliper:
            continue
        c_idx = control_idx[nearest_pos]
        pairs.append((t_idx, c_idx))
        if not replace:
            used_controls.add(c_idx)

    n_matched = len(pairs)
    n_unmatched_treated = len(treated_idx) - n_matched

    if n_matched == 0:
        return PSMResult(
            matched_df=df.iloc[:0].copy().assign(_pair_id=pd.Series(dtype=int)),
            pairs=[],
            n_matched=0,
            n_unmatched_treated=len(treated_idx),
            att=np.nan,
            att_se=np.nan,
        )

    treated_rows = [df.loc[t] for t, _ in pairs]
    control_rows = [df.loc[c] for _, c in pairs]
    matched_df = pd.concat(
        [pd.DataFrame(treated_rows), pd.DataFrame(control_rows)],
        ignore_index=True,
    )
    matched_df["_pair_id"] = np.tile(np.arange(n_matched), 2)

    diffs = []
    for t_idx, c_idx in pairs:
        diffs.append(df.loc[t_idx, outcome_column] - df.loc[c_idx, outcome_column])
    diffs = np.array(diffs, dtype=float)
    att = float(np.mean(diffs))
    att_se = (
        float(np.std(diffs, ddof=1) / np.sqrt(n_matched))
        if n_matched > 1 and not replace else np.nan
    )

    return PSMResult(
        matched_df=matched_df,
        pairs=pairs,
        n_matched=n_matched,
        n_unmatched_treated=n_unmatched_treated,
        att=att,
        att_se=att_se,
    )


def compute_att(
    df: pd.DataFrame,
    treatment_column: str = "treatment",
    outcome_column: str = "outcome",
) -> float:
    """Unadjusted mean difference; generally not a causal ATT or ATE."""
    treated = df[df[treatment_column] == 1][outcome_column]
    control = df[df[treatment_column] == 0][outcome_column]
    return float(treated.mean() - control.mean())
