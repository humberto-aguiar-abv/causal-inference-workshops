"""Known-truth campaign simulations; oracle information is separate from inputs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit


@dataclass(frozen=True)
class SimulationTruth:
    row_id: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray
    cate: np.ndarray
    propensity: np.ndarray
    y0: np.ndarray
    y1: np.ndarray
    population_ate: float
    restricted_cate: np.ndarray


def simulate_campaign(n=4000, *, seed=42, assignment="observational", effect="heterogeneous", hidden_treatment=0.0, hidden_outcome=0.0):
    """Return observed rows and an isolated oracle record, using common RNG draws.

    `U` is baseline and is returned in observed rows for explicit full-adjustment
    demonstrations; callers must deliberately omit it for the biased comparison.
    """
    if n < 2 or assignment not in {"randomized", "observational", "imbalanced", "weak_overlap"}:
        raise ValueError("invalid sample size or assignment scenario")
    if effect not in {"heterogeneous", "constant", "null"}:
        raise ValueError("invalid effect scenario")
    rng = np.random.default_rng(seed)
    l = rng.normal(size=n)
    r = rng.uniform(-1, 1, size=n)
    b = rng.binomial(1, .5, size=n)
    u = rng.normal(size=n)
    eps0, eps1 = rng.normal(0, 5, (2, n))
    draws = rng.uniform(size=n)
    mu0 = 20 + 5*l + 3*r*r + 2*b + hidden_outcome*u
    tau = 4 + 3*r - 4*b + 2*np.sin(np.pi*l) if effect == "heterogeneous" else np.full(n, 2.0 if effect == "constant" else 0.0)
    mu1 = mu0 + tau
    index = .8*l - .6*r + .5*b + hidden_treatment*u
    if assignment == "randomized":
        propensity = np.full(n, .5)
    elif assignment == "imbalanced":
        propensity = np.full(n, .8)
    elif assignment == "weak_overlap":
        propensity = .01 + .98*expit(3*index)
    else:
        propensity = .1 + .8*expit(index)
    treatment = (draws < propensity).astype(int)
    y0, y1 = mu0 + eps0, mu1 + eps1
    ids = np.array([f"sim-{seed}-{i}" for i in range(n)])
    observed = pd.DataFrame({"row_id": ids, "L": l, "R": r, "B": b, "U": u,
                             "treatment": treatment, "outcome": np.where(treatment, y1, y0)})
    restricted = 4 + 3*r - 4*b if effect == "heterogeneous" else tau.copy()
    return observed, SimulationTruth(ids, mu0, mu1, tau, propensity, y0, y1,
                                     2.0 if effect != "null" else 0.0, restricted)


def restricted_r_truth(r, b):
    """Integrate the observational overlap-weighted R target for X=(R,B)."""
    r, b = np.asarray(r, float), np.asarray(b, float)
    if r.shape != b.shape:
        raise ValueError("R and B must align")
    # Gauss-Hermite quadrature integrates the independent standard-normal L.
    nodes, weights = np.polynomial.hermite.hermgauss(60)
    l = np.sqrt(2)*nodes
    w = weights / np.sqrt(np.pi)
    e = .1 + .8*expit(.8*l[None, :] - .6*r[:, None] + .5*b[:, None])
    overlap = e*(1-e)
    tau = 4 + 3*r[:, None] - 4*b[:, None] + 2*np.sin(np.pi*l[None, :])
    return np.sum(w*overlap*tau, axis=1) / np.sum(w*overlap, axis=1)
