"""Verified California data acquisition and strict, labeled panel preparation."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "synthetic_control"
MANIFEST = DATA_DIR / "source.json"
CACHE = DATA_DIR / "california_prop99.csv"
API = "https://api.github.com/repos/synth-inference/synthdid/commits/master"


def _manifest():
    return json.loads(MANIFEST.read_text())


def validate_panel(panel, treated_unit, donors, years):
    """Validate an explicit complete unit/year grid independently of case size."""
    required = {"unit", "year", "outcome", "is_treated_unit", "post"}
    if not required.issubset(panel.columns):
        raise ValueError(f"panel missing columns: {sorted(required - set(panel.columns))}")
    if not isinstance(treated_unit, str) or not treated_unit.strip():
        raise ValueError("treated unit must be a nonempty string")
    donors, years = list(donors), list(years)
    if not donors or len(set(donors)) != len(donors) or treated_unit in donors:
        raise ValueError("donors must be unique, nonempty, and exclude the treated unit")
    if any(not isinstance(x, str) or not x.strip() for x in donors):
        raise ValueError("donor labels must be nonempty strings")
    if not years or len(set(years)) != len(years):
        raise ValueError("years must be nonempty and unique")
    frame = panel.copy()
    if frame.unit.isna().any() or not frame.unit.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("unit names must be nonempty strings")
    try:
        year_values = pd.to_numeric(frame.year, errors="raise").to_numpy(dtype=float)
        outcomes = pd.to_numeric(frame.outcome, errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid year or outcome") from exc
    if not np.isfinite(year_values).all() or not np.equal(year_values, np.floor(year_values)).all():
        raise ValueError("years must be finite integers")
    if not np.isfinite(outcomes).all():
        raise ValueError("outcomes must be finite")
    frame["year"] = year_values.astype(int)
    frame["outcome"] = outcomes
    if frame.duplicated(["unit", "year"]).any():
        raise ValueError("duplicate unit-year keys")
    expected = pd.MultiIndex.from_product([[treated_unit, *donors], years], names=["unit", "year"])
    actual = pd.MultiIndex.from_frame(frame[["unit", "year"]])
    if len(actual) != len(expected) or len(expected.difference(actual)) or len(actual.difference(expected)):
        raise ValueError("missing or unexpected unit-year cells")
    if not frame.is_treated_unit.map(lambda x: isinstance(x, (bool, np.bool_))).all():
        raise ValueError("treated identity must be Boolean")
    if not frame.post.map(lambda x: isinstance(x, (bool, np.bool_))).all():
        raise ValueError("post must be Boolean")
    if not (frame.is_treated_unit == frame.unit.eq(treated_unit)).all():
        raise ValueError("inconsistent treated identity")
    if (frame.groupby("year").post.nunique() != 1).any():
        raise ValueError("post must agree across units within each year")
    return frame.sort_values(["unit", "year"]).reset_index(drop=True)


def normalize_california(raw):
    """Check source exposure and normalize the published 39-by-31 panel."""
    expected = {"State", "Year", "PacksPerCapita", "treated"}
    if set(raw.columns) != expected:
        raise ValueError(f"source schema drift: expected {sorted(expected)}, got {list(raw.columns)}")
    frame = raw.rename(columns={"State": "unit", "Year": "year", "PacksPerCapita": "outcome"}).copy()
    year = pd.to_numeric(frame.year, errors="raise")
    exposure = pd.to_numeric(frame.treated, errors="raise")
    if not exposure.isin([0, 1]).all() or not exposure.eq((frame.unit.eq("California") & year.ge(1989)).astype(int)).all():
        raise ValueError("source exposure flag is inconsistent with California and 1989")
    frame["is_treated_unit"] = frame.unit.eq("California")
    frame["post"] = year.ge(1989)
    frame = frame.drop(columns="treated")
    units = sorted(frame.unit.dropna().unique())
    if "California" not in units or len(units) != 39:
        raise ValueError("expected California and 38 donor states")
    return validate_panel(frame, "California", [x for x in units if x != "California"], range(1970, 2001))


def _validated_bytes(content, manifest):
    expected = manifest.get("sha256")
    if not expected:
        raise ValueError("source manifest is not frozen; run the explicit download setup")
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("CSV checksum mismatch; explicit recovery required")
    return normalize_california(pd.read_csv(io.BytesIO(content), sep=";"))


def load_california_panel(path=CACHE, manifest_path=MANIFEST):
    """Read a previously acquired cache; never perform network I/O."""
    path, manifest_path = Path(path), Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"data cache missing: {path}; run python -m src.synthetic_control.data --download")
    return _validated_bytes(path.read_bytes(), json.loads(manifest_path.read_text()))


def split_panel(panel, treated_unit, donors, train_years, validation_years, pre_years, post_years, intervention_year):
    """Return chronological labeled matrices and a coverage audit."""
    groups = [list(train_years), list(validation_years), list(pre_years), list(post_years)]
    train, validation, pre, post = map(set, groups)
    if any(not x or len(x) != len(set(x)) for x in groups) or train & validation or train | validation != pre or pre & post:
        raise ValueError("windows must be nonempty, with disjoint train/validation partitioning pre")
    if max(train) >= min(validation) or max(pre) >= intervention_year or min(post) < intervention_year:
        raise ValueError("windows violate chronological intervention boundary")
    # Pre-treatment coverage is mandatory; incomplete post coverage is an unavailable evaluation.
    pre_rows = panel.loc[panel.year.isin(pre)]
    frame = validate_panel(pre_rows, treated_unit, donors, sorted(pre))
    if frame.post.any():
        raise ValueError("post flag disagrees with intervention year")
    extra = panel.loc[~panel.year.isin(pre | post)]
    if not extra.empty:
        raise ValueError("unexpected years outside the declared windows")
    post_rows = panel.loc[panel.year.isin(post)].copy()
    expected_units = {treated_unit, *donors}
    if post_rows.duplicated(["unit", "year"]).any() or not set(post_rows.unit).issubset(expected_units):
        raise ValueError("duplicate or unexpected evaluation cells")
    if not post_rows.empty:
        numeric = pd.to_numeric(post_rows.outcome, errors="raise")
        if not np.isfinite(numeric).all():
            raise ValueError("evaluation outcomes must be finite")
        if not post_rows.post.map(lambda value: isinstance(value, (bool, np.bool_)) and value).all():
            raise ValueError("post flag disagrees with intervention year")
        if not post_rows.is_treated_unit.map(lambda value: isinstance(value, (bool, np.bool_))).all():
            raise ValueError("treated identity must be Boolean")
        if not post_rows.is_treated_unit.eq(post_rows.unit.eq(treated_unit)).all():
            raise ValueError("inconsistent treated identity")
    missing = len(expected_units) * len(post) - len(post_rows)
    pre_matrix = frame.pivot(index="year", columns="unit", values="outcome").sort_index()
    pre_matrix = pre_matrix[[treated_unit, *sorted(donors)]]
    post_matrix = None
    if missing == 0:
        combined = validate_panel(pd.concat([frame, post_rows]), treated_unit, donors, sorted(pre | post))
        post_matrix = combined.pivot(index="year", columns="unit", values="outcome").loc[sorted(post), [treated_unit, *sorted(donors)]]
    return {"train": pre_matrix.loc[sorted(train)], "validation": pre_matrix.loc[sorted(validation)],
            "pre": pre_matrix, "post": post_matrix,
            "audit": {"units": len(pre_matrix.columns), "years": len(pre | post),
                      "missing_cells": missing, "evaluation_available": missing == 0}}


def download():
    """Explicitly freeze a source on first acquisition; thereafter require its checksum."""
    manifest = _manifest()
    if not manifest.get("revision"):
        with urlopen(API, timeout=30) as response:
            revision = json.load(response)["sha"]
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("upstream returned an invalid commit identifier")
        url = f"https://raw.githubusercontent.com/synth-inference/synthdid/{revision}/data/california_prop99.csv"
        with urlopen(url, timeout=30) as response:
            content = response.read()
        normalized = normalize_california(pd.read_csv(io.BytesIO(content), sep=";"))
        from datetime import date
        manifest.update(revision=revision, url=url, sha256=hashlib.sha256(content).hexdigest(),
                        retrieval_date=date.today().isoformat(),
                        donor_labels=sorted(normalized.loc[~normalized.is_treated_unit, "unit"].unique().tolist()))
    else:
        with urlopen(manifest["url"], timeout=30) as response:
            content = response.read()
        _validated_bytes(content, manifest)
    # Resolve paths before creating or replacing files: never follow a repository symlink outward.
    temp_dir = ROOT / "work" / "tmp"
    for directory in (DATA_DIR, temp_dir):
        if os.path.commonpath((str(ROOT), str(directory.resolve()))) != str(ROOT):
            raise ValueError("refusing to write outside the repository")
        directory.mkdir(parents=True, exist_ok=True)
    for destination, payload in ((CACHE, content), (MANIFEST, (json.dumps(manifest, indent=2) + "\n").encode())):
        if os.path.commonpath((str(ROOT), str(destination.parent.resolve()))) != str(ROOT):
            raise ValueError("refusing to write outside the repository")
        with tempfile.NamedTemporaryFile(dir=temp_dir, delete=False) as tmp:
            tmp.write(payload)
            temp_path = tmp.name
        os.replace(temp_path, destination)
    print(f"Verified cache: {CACHE}; SHA-256 {manifest['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="explicitly acquire and verify the cache")
    args = parser.parse_args()
    if args.download:
        try:
            download()
        except (URLError, OSError, ValueError) as exc:
            parser.exit(1, f"Data acquisition failed: {exc}\n")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
