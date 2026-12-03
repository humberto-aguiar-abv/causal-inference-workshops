# Propensity Score Workshop — Retail Loyalty Tier Upgrade

A hands-on, reproducible workshop on **Propensity Score** methods: estimation, matching
(PSM), inverse probability weighting (IPW), augmented IPW (AIPW), and stratification/subclassification — with
diagnostics (balance, overlap, weight stability) and the pitfalls that break them in
practice.

The fictional study asks how opting into a paid VIP subscription affects annual
customer spend compared with remaining on a standard account. Age, income, and
education influence both opt-in and baseline purchasing power. Treatment is $T=1$
for VIP and $T=0$ for standard, $X$ denotes the baseline covariates, and
$p(T=1 \mid X)$ is the propensity score. Annual spend is $Y$, in currency units.

The synthetic data generating process sets the true ATE to **1,500 currency units
of incremental annual spend per customer**. A targeted credit-line upgrade is a
related application that would require a separately defined intervention.

---

## Quick start (participants)

### Prerequisites

- Docker Engine 20.10+ and Docker Compose v2 (`docker compose`)
- ~2 GB free disk space for the image

### Start the workshop environment

```bash
cd causal-inference-workshops
make build     # first time only: builds the image (~2-3 min)
make run      # starts JupyterLab in the background
```

Then open **<http://localhost:8888>** in your browser (no token/password required) and
navigate to `notebooks/5_propensity_score/propensity_score_workshop.ipynb`.

Run cells top-to-bottom with **Shift+Enter**, or use **Run → Run All Cells**.

### Tear down

```bash
make stop     # stop the container (keeps the image)
make clean    # stop + remove container, volumes, and image
```

### Useful extras

```bash
make shell    # interactive bash shell inside the container
make test     # run the unit test suite inside the container
make logs     # follow container logs
make help     # list all targets
```

---

## Workshop agenda

| Section | Topic | Outcome |
|---|---|---|
| 0 | Setup & environment | Reproducible workspace, seeded RNG |
| 1 | Foundations | Unconfoundedness, positivity, balancing property, the DAG |
| 2 | Synthetic DGP & ground truth | Known ATE = 1500, three overlap regimes |
| 3 | Propensity score estimation | Logistic regression, PS diagnostics |
| 4 | Overlap / common support | Positivity violations, trimming decisions |
| 5 | Propensity score matching | 1:1 NN matching, calipers, ATT |
| 6 | Inverse probability weighting | HT vs Hajek, truncation |
| 7 | Doubly robust AIPW | Propensity and outcome models, ATE |
| 8 | Stratification | Quintile subclassification, pooled ATE |
| 9 | Diagnostics | SMD, Love plots, weight distributions |
| 10 | Validation vs. truth | Realized errors vs. the true ATE |
| 11 | Pitfalls | Misspecification, mediators, colliders, variance |
| 12 | Hands-on challenges | Two exercises with a solutions key |
| 13 | Wrap-up | Choosing a method for your problem |

---

## Repository layout

```
causal-inference-workshops/
├── Plan/
│   ├── instructions.md            # original workshop brief
│   └── plan.md                    # implementation plan
├── References/                    # source material for the curriculum
├── notebooks/
│   └── 5_propensity_score/propensity_score_workshop.ipynb
├── src/
│   ├── dgp.py                     # data generating process (known ATE)
│   ├── ps_estimation.py           # propensity score estimation
│   ├── psm.py                     # nearest-neighbor matching
│   ├── aipw.py                    # doubly robust AIPW estimator
│   ├── ipw.py                     # HT / Hajek weights, truncation
│   ├── stratification.py          # propensity-score subclassification
│   ├── diagnostics.py             # SMD, Love plot, overlap, weight stats
│   └── challenges.py              # exercises + solutions key
├── tests/                         # pytest suite for every module
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
└── README.md
```

---

## Running without Docker (optional)

Use Python 3.11 (the Docker version). Dependency ranges are not an exact lockfile;
small numerical differences across versions are possible.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -v          # verify the install
jupyter lab                         # open the notebook manually
```

---

## Core API

```python
from src.dgp import generate_data, true_ate
from src.ps_estimation import estimate_propensity
from src.psm import nearest_neighbor_match
from src.ipw import ipw_estimate, compute_ipw_weights
from src.aipw import aipw_estimate, aipw_from_predictions
from src.stratification import stratify_and_estimate
from src.diagnostics import smd_pre_post, love_plot, overlap_plot
```

---

## A note on identification

Propensity score methods require a sufficient baseline adjustment set, consistency,
no interference, and positivity. Covariate balance cannot prove that unmeasured
confounding is absent. IV, DiD, and RDD require different substantive assumptions;
choose a design from the scientific setting rather than a universal ranking.

The workshop reports realized errors for one dataset and Monte Carlo bias across
simulated datasets. Its IPW SEs use distinct HT/Hajek influence functions with
propensities and truncation thresholds treated as fixed; they are not bounds on
full-procedure uncertainty. For smooth IPW, consider a joint sandwich or a bootstrap
that refits all estimation steps. Ordinary bootstrap inference is not automatically
valid for fixed-neighbor matching.

Matching is greedy in dataframe order and targets retained treated units. The paired
SE is descriptive and unavailable with replacement or fewer than two pairs.
Stratification returns an unavailable full-sample estimate if any stratum lacks an
arm; singleton arms have unavailable variance. Kish ESS describes weight
concentration and is reported separately by arm, not as a fraction of causal information.

AIPW combines propensity and outcome predictions. The example uses in-sample
linear outcome regressions; `aipw_from_predictions` also accepts externally
computed or cross-fitted nuisance predictions. Its score-based SE treats those
predictions as fixed and is illustrative under misspecification.
