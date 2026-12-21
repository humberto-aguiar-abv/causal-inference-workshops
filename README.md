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
├── references/                    # local, ignored source material and SCM brief
├── notebooks/
│   ├── 5_propensity_score/propensity_score_workshop.ipynb
│   └── 6_synthetic_control/synthetic_control_workshop.ipynb
├── src/
│   ├── propensity_score/          # propensity-score estimators and diagnostics
│   └── synthetic_control/         # SCM data, estimator, and diagnostics
├── tests/
│   ├── propensity_score/          # propensity-score workshop tests
│   ├── synthetic_control/         # SCM workshop tests
│   └── conftest.py                # shared test setup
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
from src.propensity_score.dgp import generate_data, true_ate
from src.propensity_score.ps_estimation import estimate_propensity
from src.propensity_score.psm import nearest_neighbor_match
from src.propensity_score.ipw import ipw_estimate, compute_ipw_weights
from src.propensity_score.aipw import aipw_estimate, aipw_from_predictions
from src.propensity_score.stratification import stratify_and_estimate
from src.propensity_score.diagnostics import smd_pre_post, love_plot, overlap_plot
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

---

## Synthetic Control workshop

The [Synthetic Control notebook](notebooks/6_synthetic_control/synthetic_control_workshop.ipynb) is a three-hour workshop using California's Proposition 99 and the published, retrospectively restricted pool of 38 donor states. It teaches outcome-history SCM, chronological validation, placebos, donor sensitivity, and qualified communication of California-specific effects in annual cigarette packs per resident. The workshops use separate packages: `src/propensity_score/` and `src/synthetic_control/`, with matching test directories. The existing propensity-score modules moved from `src.<module>` to `src.propensity_score.<module>`; update external imports to the new paths. The Synthetic Control imports and acquisition command are unchanged.

Use Python 3.11 and create the repository-local environment, then acquire the data once before workshop time:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.synthetic_control.data --download
.venv/bin/python -m pytest tests/ -v
.venv/bin/python -m pytest tests/synthetic_control/test_notebook.py -v
.venv/bin/python -m jupyterlab
```

The explicit data download freezes and verifies the upstream revision and checksum; later notebook runs work offline. The CSV is ignored locally; provenance, data dictionary, licensing and recovery instructions are in [data/synthetic_control/README.md](data/synthetic_control/README.md). The current `source.json` has no pinned revision or checksum yet: network access was unavailable during implementation, so the first successful acquisition must populate and review those fields before they can be versioned. The dataset is a sales proxy and its source pool was retrospectively restricted; package license terms do not independently clear redistribution of third-party data.

For local validation, configure temporary and runtime files inside `work/`, including `TMPDIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR`, `JUPYTER_RUNTIME_DIR`, and `PYTHONPYCACHEPREFIX`; use `pytest --basetemp=work/tmp/pytest -o cache_dir=work/cache/pytest`. Notebook execution tests use a temporary kernelspec tied to the test interpreter, a 180-second per-cell timeout, and save executed copies under `work/notebook-runs/`. They require a verified local data cache and skip explicitly when it is unavailable. Record measured run times and tested package versions here after those executions complete; they were blocked by unavailable network access during this implementation.
