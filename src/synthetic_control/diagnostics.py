"""Transparent pre-fit, placebo, and sensitivity summaries for synthetic control."""
import numpy as np
import pandas as pd

from .estimator import SyntheticControlFitError, estimate_effects, fit_synthetic_control


def fit_metrics(gaps):
    gaps = pd.Series(gaps, dtype=float)
    if gaps.empty or gaps.index.has_duplicates or not np.isfinite(gaps).all():
        raise ValueError("gaps must be nonempty, finite and uniquely indexed")
    years = np.asarray(gaps.index, dtype=float)
    if not np.isfinite(years).all():
        raise ValueError("years must be finite")
    mspe = float(np.mean(gaps.to_numpy() ** 2))
    slope = float(np.polyfit(years - years.mean(), gaps, 1)[0]) if len(years) > 1 else np.nan
    return {"mspe": mspe, "rmspe": float(np.sqrt(mspe)), "mae": float(gaps.abs().mean()),
            "residual_mean": float(gaps.mean()), "residual_slope": slope}


def effective_donors(weights):
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or (w < -1e-8).any() or abs(w.sum()-1) > 1e-8:
        raise ValueError("weights must form a finite simplex")
    return float(1 / np.sum(w ** 2))


def balance_table(treated, donors, result):
    synthetic = donors.loc[:, result.weights.index].dot(result.weights)
    return pd.DataFrame({"treated": treated, "synthetic": synthetic, "donor_average": donors.mean(axis=1),
                         "residual": treated - synthetic})


def placebo_rank(california_ratio, ratios):
    """Conservative upper-tail fraction; unavailable when no comparisons exist."""
    ratios = np.asarray(ratios, dtype=float)
    ratios = ratios[np.isfinite(ratios)]
    if not np.isfinite(california_ratio) or len(ratios) == 0:
        return {"fraction": np.nan, "count_ge": 0, "n_placebos": len(ratios), "resolution": np.nan}
    count = int(np.sum(ratios >= california_ratio))
    return {"fraction": (1 + count) / (len(ratios) + 1), "count_ge": count,
            "n_placebos": len(ratios), "resolution": 1 / (len(ratios) + 1)}


def placebo_analysis(matrix, treated_unit, donors, intervention_year, fit_years, post_years):
    """Refit each donor against remaining unexposed donors, recording failures."""
    donors = list(donors)
    if treated_unit in donors or len(set(donors)) != len(donors) or len(donors) < 2:
        raise ValueError("placebo donors must be unique, exclude the treated unit, and include at least two states")
    donors = sorted(donors)
    rows, gap_series = [], {}
    for pseudo in donors:
        controls = [x for x in donors if x != pseudo]
        row = {"unit": pseudo, "status": "failed", "pre_mspe": np.nan, "post_mspe": np.nan,
               "ratio": np.nan, "ratio_available": False, "donor_count": len(controls), "message": ""}
        try:
            fit = fit_synthetic_control(matrix.loc[fit_years, pseudo], matrix.loc[fit_years, controls], intervention_year)
            gaps, _ = estimate_effects(fit, matrix[pseudo], matrix[controls])
            pre_m = fit_metrics(gaps.loc[fit_years, "gap"])["mspe"]
            post_m = fit_metrics(gaps.loc[post_years, "gap"])["mspe"]
            row.update(status="success", pre_mspe=pre_m, post_mspe=post_m,
                       ratio=post_m / pre_m if pre_m > 1e-12 else np.nan,
                       ratio_available=pre_m > 1e-12, message=fit.message)
            gap_series[pseudo] = gaps.gap
        except (SyntheticControlFitError, ValueError) as exc:
            row["message"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows).set_index("unit"), pd.DataFrame(gap_series)


def placebo_comparisons(placebos, california_pre_mspe, california_post_mspe):
    ca_ratio = california_post_mspe / california_pre_mspe if california_pre_mspe > 1e-12 else np.nan
    valid = placebos.status.eq("success") & placebos.ratio_available
    screen = valid & (placebos.pre_mspe <= 5 * california_pre_mspe) if california_pre_mspe > 1e-12 else valid & False
    return {"california_ratio": ca_ratio, "all": placebo_rank(ca_ratio, placebos.loc[valid, "ratio"]),
            "screened": placebo_rank(ca_ratio, placebos.loc[screen, "ratio"]),
            "screen_usable": bool(california_pre_mspe > 1e-12),
            "excluded_failed": placebos.index[placebos.status.ne("success")].tolist(),
            "excluded_unavailable": placebos.index[placebos.status.eq("success") & ~placebos.ratio_available].tolist(),
            "excluded_screen": placebos.index[valid & ~screen].tolist()}


def sensitivity_refits(matrix, treated_unit, donors, fit_years, intervention_year, baseline):
    """Run all prespecified donor removals and pre-window alternatives."""
    specs = [(f"remove {name}", [x for x in donors if x != name], list(fit_years))
             for name in baseline.weights.index[baseline.weights > 1e-6]]
    specs += [(f"{start}-1988", list(donors), list(range(start, intervention_year))) for start in (1975, 1980)]
    rows, trajectories = [], {}
    for label, controls, years in specs:
        row = {"specification": label, "status": "failed", "pre_rmspe": np.nan,
               "mean_post_effect": np.nan, "message": "", "fit_years": tuple(years)}
        try:
            if not controls:
                raise ValueError("no donors remain")
            fit = fit_synthetic_control(matrix.loc[years, treated_unit], matrix.loc[years, controls], intervention_year)
            table, mean = estimate_effects(fit, matrix[treated_unit], matrix[controls])
            row.update(status="success", pre_rmspe=fit_metrics(table.loc[years, "gap"])["rmspe"],
                       mean_post_effect=mean, message=fit.message)
            trajectories[label] = table.synthetic
        except (SyntheticControlFitError, ValueError) as exc:
            row["message"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows).set_index("specification"), pd.DataFrame(trajectories)
