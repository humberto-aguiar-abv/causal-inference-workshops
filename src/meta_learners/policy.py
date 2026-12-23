"""Freeze development policies and compare independent DR policy scores."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class FrozenPolicy:
    model_id: str
    cutoff: float
    tie_boundary: str
    fraction_development: float
    capacity: float

    def apply(self, scores, row_ids, *, model_id):
        if model_id != self.model_id:
            raise ValueError("policy cutoff belongs to another fitted model")
        scores, ids = np.asarray(scores, float), np.asarray(row_ids).astype(str)
        if scores.ndim != 1 or len(scores) != len(ids) or not np.isfinite(scores).all():
            raise ValueError("scores and IDs must be finite and aligned")
        return (scores > self.cutoff) | ((scores == self.cutoff) & (ids <= self.tie_boundary))


def freeze_top_fraction(scores, row_ids, *, model_id, capacity=.2):
    scores, ids = np.asarray(scores, float), np.asarray(row_ids).astype(str)
    if scores.ndim != 1 or len(scores) != len(ids) or len(set(ids)) != len(ids) or not np.isfinite(scores).all():
        raise ValueError("scores and unique row IDs must align")
    if not 0 < capacity < 1 or len(scores) < 2 or np.ptp(scores) == 0:
        raise ValueError("nonconstant scores and a capacity between zero and one are required")
    k = max(1, min(len(scores)-1, int(np.ceil(capacity*len(scores)))))
    order = np.lexsort((ids, -scores))
    selected = order[:k]
    cutoff = float(scores[selected[-1]])
    boundary = max(ids[selected][scores[selected] == cutoff])
    return FrozenPolicy(model_id, cutoff, str(boundary), k/len(scores), capacity)


def policy_scores(action, dr_effect, *, margin=.4, contact_cost=.05):
    action, phi = np.asarray(action), np.asarray(dr_effect, float)
    if action.ndim != 1 or phi.ndim != 1 or len(action) != len(phi) or not np.isin(action, [0, 1]).all() or not np.isfinite(phi).all():
        raise ValueError("policy actions and scores must align and be valid")
    if not np.isfinite(margin) or not np.isfinite(contact_cost) or margin < 0 or contact_cost < 0:
        raise ValueError("margin and cost must be finite and nonnegative")
    return action*(margin*phi-contact_cost)


def outcome_value_scores(action, treatment, outcome, propensity, mu0, mu1):
    """Independent DR outcome-value score for a frozen deterministic action."""
    arrays = [np.asarray(v, dtype=float) for v in (action, treatment, outcome, propensity, mu0, mu1)]
    if any(v.ndim != 1 or len(v) != len(arrays[0]) or not np.isfinite(v).all() for v in arrays):
        raise ValueError("policy score inputs must be finite and aligned")
    pi, a, y, e, m0, m1 = arrays
    if not np.isin(pi, [0, 1]).all() or not np.isin(a, [0, 1]).all() or np.any((e <= 0) | (e >= 1)):
        raise ValueError("invalid binary action/treatment or unsupported propensity")
    m_pi = np.where(pi == 1, m1, m0)
    m_a = np.where(a == 1, m1, m0)
    p_pi = np.where(pi == 1, e, 1-e)
    return m_pi + (a == pi)*(y-m_a)/p_pi


def paired_value(action, comparator, dr_effect, *, margin=.4, contact_cost=.05):
    difference = policy_scores(action, dr_effect, margin=margin, contact_cost=contact_cost) - policy_scores(comparator, dr_effect, margin=margin, contact_cost=contact_cost)
    if len(difference) < 2:
        raise ValueError("at least two evaluation rows are required")
    estimate = float(difference.mean())
    se = float(difference.std(ddof=1)/np.sqrt(len(difference)))
    return {"estimate": estimate, "se": se, "ci95": (estimate-1.96*se, estimate+1.96*se), "scores": difference,
            "inference": "conditional on frozen model, cutoff and training-fitted nuisances"}


def prioritization_contrast(action, dr_effect):
    action, phi = np.asarray(action), np.asarray(dr_effect, float)
    if len(action) != len(phi) or action.ndim != 1 or not np.isin(action, [0, 1]).all() or not np.isfinite(phi).all():
        raise ValueError("actions and DR effects must align")
    p = np.mean(action)
    if not 0 < p < 1 or np.sum(action) < 2 or np.sum(1-action) < 2:
        return {"estimate": np.nan, "se": np.nan, "reason": "insufficient selected or remaining observations"}
    m1, m0 = phi[action == 1].mean(), phi[action == 0].mean()
    influence = action/p*(phi-m1)-(1-action)/(1-p)*(phi-m0)
    estimate = float(m1-m0)
    se = float(influence.std(ddof=1)/np.sqrt(len(phi)))
    return {"estimate": estimate, "se": se, "ci95": (estimate-1.96*se, estimate+1.96*se), "n_selected": int(sum(action)), "n_other": int(sum(1-action)), "inference": "conditional on frozen rule and fitted nuisances"}


def holm_adjust(pvalues):
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("p-values must be finite and in [0, 1]")
    order = np.argsort(p)
    corrected = np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]).clip(max=1)
    result = np.empty(len(p))
    result[order] = corrected
    return result


def precision_scenarios(variances, sample_sizes, effects, alpha=.05):
    """Normal approximation for a 1:1 randomized policy comparison."""
    rows = []
    z = norm.ppf(1-alpha/2)
    for variance in variances:
        for n in sample_sizes:
            for effect in effects:
                if variance <= 0 or n <= 0:
                    raise ValueError("variance and sample size must be positive")
                # variance is the common individual outcome variance in each arm.
                se = np.sqrt(4*variance/n)
                power = norm.sf(z-effect/se)+norm.cdf(-z-effect/se)
                rows.append({"variance_per_arm": variance, "total_n": n, "effect": effect, "se": se, "ci_half_width": z*se, "power": power})
    return rows
