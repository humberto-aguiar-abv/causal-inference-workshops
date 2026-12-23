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

The explicit data download freezes and verifies the upstream revision and checksum; later notebook runs work offline. The CSV is ignored locally; provenance, data dictionary, licensing and recovery instructions are in [data/synthetic_control/README.md](data/synthetic_control/README.md). The manifest now pins upstream revision `70c1ce3eac58e28c30b67435ca377bb48baa9b8a` and SHA-256 `550d24c2f743507d097692d181bdbbf36c6168a39a0b6fc831cc89d98082f7de`. The dataset is a sales proxy and its source pool was retrospectively restricted; package license terms do not independently clear redistribution of third-party data.

For local validation, configure temporary and runtime files inside `work/`, including `TMPDIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR`, `JUPYTER_RUNTIME_DIR`, and `PYTHONPYCACHEPREFIX`; use `pytest --basetemp=work/tmp/pytest -o cache_dir=work/cache/pytest`. Notebook execution tests use a temporary kernelspec tied to the test interpreter, a 180-second per-cell timeout, and save executed copies under `work/notebook-runs/`. They require a verified local data cache and skip explicitly when it is unavailable. On 2026-12-22, the two fresh-kernel runs took 11.45 and 11.82 seconds with Python 3.11.14, NumPy 1.26.4, pandas 2.3.3 and SciPy 1.17.1; the full Synthetic Control suite passed.

## Causal meta-learners workshop

The [meta-learners notebook](notebooks/7_meta_learners/meta_learners_workshop.ipynb)
teaches heterogeneous effects, cross-fitting, S/T/X/R learners, DML and doubly robust
learning, independent evaluation, sensitivity, and policy decisions. Its 18 modules
can span multiple sessions. The public example compares assignment to men's email
with assignment to no email; spend is measured over two weeks and includes zeros.
The primary 0.5 within-comparison assignment probability is an explicit idealized
analysis assumption, not a verified exact conditional allocation probability.

The implementation uses Python 3.11, EconML 0.16.0, and DoubleML 0.10.1. The
`constraints-py311.txt` file records the Python 3.11.14 environment used for
the checks. Install into the prescribed shared environment with:

```bash
source /home/humberto-aguiar/projects/.venv/bin/activate
python -c "import sys; print(sys.executable, sys.version)"
python -m pip install -r requirements.txt -c constraints-py311.txt
python -m pip check
python -m src.meta_learners.data --download
python -m pytest tests/meta_learners/ -v
python -m pytest tests/ -v
python -m jupyterlab
```

The downloader verifies the reviewed source checksum before replacing the local
cache. The manifest is under `references/meta_learners/` and the raw CSV remains
ignored under `data/meta_learners/`. See the [data guide](references/meta_learners/data_README.md)
for attribution, feature timing, usage rights, setup and recovery. The publisher
endpoint returned HTTP 502, so the user approved the revision-pinned third-party
mirror documented there. Its bytes could not be compared with the unavailable
publisher download; redistribution rights remain unverified.

The new package lives in `src/meta_learners/`; use its row-aligned out-of-fold
nuisance records and independently fitted evaluation nuisances rather than fitting
preprocessing on all observations. Test execution requires the reviewed cache. The
fresh-kernel tests skip explicitly when it is absent; a skip is not completion
evidence. Executed copies and timing reports go under `work/meta_learners/`.
On 2026-12-22, offline fresh-kernel executions of the real-data notebook took
35.51 seconds from the repository root and 37.98 seconds from the notebook
directory, with single-threaded numerical libraries on Python 3.11.14. The test
uses a conservative 600-second per-cell timeout; runtime and memory needs depend
on the machine. In this run the development-selected S-learner produced effectively
constant scores, so ranked CATE targeting and its prespecified contrasts are
reported as unavailable; the baseline policies still have independent estimates.
Set `WORKSHOP_RUN_FOREST=1` before starting Jupyter for the simulated causal-forest
extension. The 500-repetition simulated score and policy-regret
check can be reproduced with `python -m src.meta_learners.robustness --slow` and
writes its report under `work/meta_learners/`. The existing California cache was acquired and checked
separately using its own pinned source manifest.
