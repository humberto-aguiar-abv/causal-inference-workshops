"""Diagnostic and validation framework for propensity score methods.

Computes standardized mean differences (SMD), Love plots, overlap / common
support density plots, and IPW weight diagnostics (truncation, Hajek vs HT).
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .ipw import truncate_weights


@dataclass
class SMDResult:
    """SMD for a single covariate, pre and post adjustment."""

    covariate: str
    smd_pre: float
    smd_post: float
    balanced_post: bool  # True if |smd_post| < 0.10


def compute_smd(
    df: pd.DataFrame,
    covariate: str,
    treatment_column: str = "treatment",
    weights: np.ndarray | None = None,
) -> float:
    """Standardized Mean Difference for one covariate.

    SMD = |mean_treated - mean_control| / pooled_std.

    Optionally computes a weighted SMD when weights are supplied (for IPW
    balance checks).
    """
    treated = df[df[treatment_column] == 1]
    control = df[df[treatment_column] == 0]

    if weights is not None:
        w = np.asarray(weights, dtype=float)
        w_t = w[df[treatment_column] == 1]
        w_c = w[df[treatment_column] == 0]
        y_t = treated[covariate].values
        y_c = control[covariate].values
        if np.sum(w_t) == 0 or np.sum(w_c) == 0:
            return np.nan
        mean_t = np.sum(w_t * y_t) / np.sum(w_t)
        mean_c = np.sum(w_c * y_c) / np.sum(w_c)
        var_t = np.sum(w_t * (y_t - mean_t) ** 2) / np.sum(w_t)
        var_c = np.sum(w_c * (y_c - mean_c) ** 2) / np.sum(w_c)
        pooled_var = (var_t + var_c) / 2.0
    else:
        mean_t = treated[covariate].mean()
        mean_c = control[covariate].mean()
        var_t = treated[covariate].var(ddof=1)
        var_c = control[covariate].var(ddof=1)
        pooled_var = (var_t + var_c) / 2.0

    pooled_sd = np.sqrt(max(pooled_var, 1e-12))
    if pooled_sd == 0:
        return 0.0
    return float(abs(mean_t - mean_c) / pooled_sd)


def compute_all_smds(
    df: pd.DataFrame,
    covariates: list[str],
    treatment_column: str = "treatment",
    weights: np.ndarray | None = None,
) -> pd.DataFrame:
    """SMD for every covariate, returned as a DataFrame."""
    rows = []
    for cov in covariates:
        smd = compute_smd(df, cov, treatment_column, weights)
        rows.append({"covariate": cov, "smd": smd})
    return pd.DataFrame(rows)


def smd_pre_post(
    df_pre: pd.DataFrame,
    df_post: pd.DataFrame,
    covariates: list[str],
    treatment_column: str = "treatment",
    post_weights: np.ndarray | None = None,
    threshold: float = 0.10,
) -> pd.DataFrame:
    """Pre- and post-adjustment SMDs side by side with balance flags."""
    rows = []
    for cov in covariates:
        smd_pre = compute_smd(df_pre, cov, treatment_column)
        smd_post = compute_smd(df_post, cov, treatment_column, post_weights)
        rows.append(
            {
                "covariate": cov,
                "smd_pre": smd_pre,
                "smd_post": smd_post,
                "balanced_pre": abs(smd_pre) < threshold,
                "balanced_post": abs(smd_post) < threshold,
            }
        )
    return pd.DataFrame(rows)


def smd_within_strata(
    df: pd.DataFrame,
    covariates: list[str],
    stratum_column: str = "_stratum",
    treatment_column: str = "treatment",
) -> pd.DataFrame:
    """SMD computed *within* each stratum.

    This is the correct balance diagnostic for a subclassification analysis.
    A pooled SMD across strata is misleading here: strata are deliberately
    different from one another, so a pooled comparison confounds
    "balance within strata" with "strata differ from each other".

    Returns a DataFrame with one row per stratum and a ``max_abs_smd`` column.
    """
    rows = []
    for s, sub in df.groupby(stratum_column, observed=True):
        row = {"stratum": int(s)}
        for cov in covariates:
            row[f"smd_{cov}"] = compute_smd(sub, cov, treatment_column)
        smd_vals = [row[f"smd_{c}"] for c in covariates]
        row["max_abs_smd"] = float(np.nanmax(np.abs(smd_vals)))
        rows.append(row)
    return pd.DataFrame(rows)


def love_plot(
    smd_df: pd.DataFrame,
    threshold: float = 0.10,
    figsize: tuple[int, int] = (8, 5),
) -> plt.Figure:
    """Love plot: pre vs post SMD per covariate with a balance threshold line.

    Expects smd_df with columns ['covariate', 'smd_pre', 'smd_post'].
    """
    fig, ax = plt.subplots(figsize=figsize)
    covariates = smd_df["covariate"].tolist()
    y_pos = np.arange(len(covariates))[::-1]

    ax.scatter(smd_df["smd_pre"], y_pos, color="tab:red", label="Pre-adjustment", zorder=3)
    ax.scatter(smd_df["smd_post"], y_pos, color="tab:blue", label="Post-adjustment", zorder=3)

    for i, (_, row) in enumerate(smd_df.iterrows()):
        ax.plot([row["smd_pre"], row["smd_post"]], [y_pos[i], y_pos[i]],
                color="gray", alpha=0.5, zorder=2)

    ax.axvline(threshold, color="black", linestyle="--", linewidth=1)
    ax.axvline(-threshold, color="black", linestyle="--", linewidth=1)
    ax.axvline(0, color="black", linestyle=":", linewidth=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(covariates)
    ax.set_xlabel("Standardized Mean Difference (SMD)")
    ax.set_title("Love Plot: Covariate Balance Pre vs Post Adjustment")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def overlap_plot(
    df: pd.DataFrame,
    propensity: np.ndarray,
    treatment_column: str = "treatment",
    ps_column: str = "propensity",
    figsize: tuple[int, int] = (8, 5),
) -> tuple[plt.Figure, dict]:
    """Density plot of propensity scores by treatment arm (common support).

    Returns the figure and a dict of overlap diagnostics.
    """
    df_out = df.copy()
    df_out[ps_column] = np.asarray(propensity, dtype=float)
    treated = df_out[df_out[treatment_column] == 1][ps_column]
    control = df_out[df_out[treatment_column] == 0][ps_column]

    fig, ax = plt.subplots(figsize=figsize)
    sns.kdeplot(treated, ax=ax, fill=True, alpha=0.5, label="Treated", color="tab:red")
    sns.kdeplot(control, ax=ax, fill=True, alpha=0.5, label="Control", color="tab:blue")
    ax.set_xlabel("Propensity Score P(A=1 | L)")
    ax.set_ylabel("Density")
    ax.set_title("Overlap / Common Support: Propensity Score by Treatment Arm")
    ax.legend()
    fig.tight_layout()

    # Overlap diagnostics
    diag = {
        "ps_treated_min": float(treated.min()),
        "ps_treated_max": float(treated.max()),
        "ps_control_min": float(control.min()),
        "ps_control_max": float(control.max()),
        "overlap_min": float(max(treated.min(), control.min())),
        "overlap_max": float(min(treated.max(), control.max())),
    }
    return fig, diag


def weight_diagnostics(
    weights: np.ndarray,
    treatment: np.ndarray,
    figsize: tuple[int, int] = (8, 4),
) -> tuple[plt.Figure, dict]:
    """Histogram of IPW weights with summary stats."""
    a = np.asarray(treatment, dtype=int).ravel()
    w = np.asarray(weights, dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes[0].hist(w[a == 1], bins=50, alpha=0.7, label="Treated", color="tab:red")
    axes[0].hist(w[a == 0], bins=50, alpha=0.7, label="Control", color="tab:blue")
    axes[0].set_xlabel("IPW Weight")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Weight Distribution by Treatment Arm")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(w, bins=50, alpha=0.7, color="tab:gray")
    axes[1].set_xlabel("IPW Weight")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Weight Distribution (All Units)")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()

    stats = {
        "max_weight": float(np.max(w)),
        "mean_weight": float(np.mean(w)),
        "pct_gt_10": float(np.mean(w > 10) * 100),
        "pct_gt_100": float(np.mean(w > 100) * 100),
        "pct_gt_1000": float(np.mean(w > 1000) * 100),
        "sum_treated": float(np.sum(w[a == 1])),
        "sum_control": float(np.sum(w[a == 0])),
    }
    return fig, stats
