"""Execute the teaching workflow and check numerical reporting contracts."""

import contextlib
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/5_propensity_score/propensity_score_workshop.ipynb"


@pytest.fixture(scope="module")
def workshop():
    notebook = json.loads(NOTEBOOK.read_text())
    namespace = {"__name__": "__main__", "display": lambda *args, **kwargs: None}
    outputs = {}
    original_show = plt.show
    plt.show = lambda *args, **kwargs: plt.close("all")
    try:
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    exec(compile("".join(cell["source"]), f"notebook-cell-{index}", "exec"), namespace)
                outputs[cell.get("id", str(index))] = stream.getvalue()
    finally:
        plt.show = original_show
        plt.close("all")
    return namespace, outputs


def test_notebook_estimates_and_error_decomposition(workshop):
    ns, _ = workshop
    matched = ns["psm_caliper"]
    assert matched.n_matched == 1913
    assert np.isclose(ns["baseline_gap"], 25.7624, atol=.02)
    assert np.isclose(ns["noise_gap"], -.096, atol=.02)
    assert np.isclose(1500 + ns["baseline_gap"] + ns["noise_gap"], matched.att)
    assert set(ns["results_df"]["SE interpretation"]) >= {"Fixed propensity", "Paired approximation"}
    assert np.isfinite(ns["results_df"].Estimate).all()


def test_notebook_prints_ht_se_for_ht_row(workshop):
    ns, outputs = workshop
    row = next(line for line in outputs["b89ff8a4"].splitlines() if line.startswith("HT (no truncation)"))
    printed_se = float(row.split()[-4])
    assert np.isclose(printed_se, ns["res_ht"].se_ht, atol=.051)
    assert not np.isclose(printed_se, ns["res_ht"].se_hajek, atol=.051)


def test_notebook_tolerance_is_not_reported_as_coverage(workshop):
    ns, _ = workshop
    assert "Within 50 of truth (not CI coverage)" in ns["final"].columns
    assert not any(column.startswith("Covers truth") for column in ns["final"].columns)
    assert "Error" in ns["results_df"]


def test_notebook_regime_diagnostics_handle_an_absent_arm(workshop):
    ns, _ = workshop
    # This DGP seed has no controls at strength 4.
    df = ns["generate_data"](n=5000, overlap_strength=4., seed=2)
    assert df.treatment.nunique() == 1
    scores = ns["regime_propensity"](df, 4.)
    assert scores.shape == (len(df),)
    assert np.isfinite(scores).all()
    assert ns["unsupported_units"](df, scores)[1] == len(df)
