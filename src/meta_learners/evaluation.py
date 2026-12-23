"""Held-out selection losses and independent descriptive evaluation."""
import numpy as np
import pandas as pd


def validation_losses(y, treatment, nuisance, prediction, constant, *, row_ids):
    if not np.array_equal(np.asarray(row_ids), nuisance.row_id):
        raise ValueError("evaluation row IDs and nuisance predictions must align")
    y, a, f = map(lambda v: np.asarray(v, float), (y, treatment, prediction))
    if any(v.ndim != 1 or len(v) != len(y) or not np.isfinite(v).all() for v in (a, f)):
        raise ValueError("evaluation vectors must be finite and aligned")
    from .scores import dr_scores
    phi = dr_scores(y, a, nuisance.propensity, nuisance.mu0, nuisance.mu1).scores
    ra, ry = a-nuisance.propensity, y-nuisance.outcome_mean
    loss = float(np.mean((ry-ra*f)**2))
    reference = float(np.mean((ry-ra*constant)**2))
    return {"dr_proxy_mse": float(np.mean((phi-f)**2)), "r_loss": loss,
            "excess_r_loss": loss-reference, "normalized_r_score": 1-loss/reference if reference > 1e-12 else np.nan}


def pehe(prediction, truth):
    p, t = np.asarray(prediction, float), np.asarray(truth, float)
    if p.shape != t.shape or p.ndim != 1 or not (np.isfinite(p).all() and np.isfinite(t).all()):
        raise ValueError("predictions and conditional simulation truth must align")
    mse = np.mean((p-t)**2)
    return {"pehe": float(mse), "root_pehe": float(np.sqrt(mse))}


def prioritization_curve(prediction, scores, row_ids):
    prediction, scores, row_ids = np.asarray(prediction), np.asarray(scores), np.asarray(row_ids)
    if prediction.ndim != 1 or len(prediction) != len(scores) or len(scores) != len(row_ids):
        raise ValueError("curve inputs must align")
    order = np.lexsort((row_ids, -prediction))
    fraction = np.arange(1, len(scores)+1)/len(scores)
    return pd.DataFrame({"fraction": fraction, "gain": np.cumsum(scores[order])/len(scores), "random_baseline": fraction*np.mean(scores)})
