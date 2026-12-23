"""Reviewable acquisition and preparation of the Hillstrom campaign data."""
from __future__ import annotations

import argparse
from datetime import date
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
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "references/meta_learners/hillstrom_source.json"
CACHE = ROOT / "data/meta_learners/hillstrom.csv"
CANDIDATE = ROOT / "work/meta_learners/hillstrom.candidate.csv"
BASELINE = ("recency", "history", "mens", "womens", "zip_code", "newbie", "channel")
SOURCE_COLUMNS = ("recency", "history_segment", "history", "mens", "womens", "zip_code", "newbie", "channel", "segment", "visit", "conversion", "spend")
TREATMENT_LABELS = {"Mens E-Mail": 1, "No E-Mail": 0}
ALL_LABELS = set(TREATMENT_LABELS) | {"Womens E-Mail"}


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _atomic_write(path, content):
    path = Path(path)
    if os.path.commonpath((str(ROOT.resolve()), str(path.parent.resolve()))) != str(ROOT.resolve()):
        raise ValueError("refusing to write outside repository")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            if temp.exists():
                temp.unlink()


def validate_features(features, *, allow_history_segment=False):
    """Require a unique, pre-assignment subset; never infer eligibility by dtype."""
    columns = list(features)
    allowed = set(BASELINE) | ({"history_segment"} if allow_history_segment else set())
    if not columns or len(columns) != len(set(columns)) or not set(columns) <= allowed:
        raise ValueError("features must be unique allowed pre-treatment columns")
    return columns


def audit_raw(content, *, expected_rows=64000):
    """Validate full publisher bytes before selecting arms, retaining repeated rows."""
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise ValueError("unable to parse source CSV") from exc
    if tuple(frame.columns) != SOURCE_COLUMNS:
        raise ValueError("source schema drift: expected " + ", ".join(SOURCE_COLUMNS))
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"expected {expected_rows} source rows; found {len(frame)}")
    if frame.segment.isna().any() or set(frame.segment.unique()) != ALL_LABELS:
        raise ValueError("unknown or missing source treatment labels")
    numeric = ("recency", "history", "mens", "womens", "newbie", "visit", "conversion", "spend")
    for name in numeric:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"{name} contains missing or nonfinite values")
    for name in ("mens", "womens", "newbie", "visit", "conversion"):
        if not frame[name].isin([0, 1]).all():
            raise ValueError(f"{name} must be binary")
    if (frame[["recency", "history", "spend"]] < 0).any().any():
        raise ValueError("recency, history and spend must be nonnegative")
    digest = _sha(content)
    frame.insert(0, "row_id", [f"{digest}:{i}" for i in range(len(frame))])
    info = {
        "source_rows": len(frame),
        "arm_counts": {str(k): int(v) for k, v in frame.segment.value_counts().items()},
        "missing": {str(k): int(v) for k, v in frame.isna().sum().items()},
        "categories": {c: sorted(frame[c].dropna().astype(str).unique().tolist()) for c in ("history_segment", "zip_code", "channel", "segment")},
        "repeated_baseline_rows": int(frame.duplicated(list(BASELINE)).sum()),
        "conversion_positive_spend_disagreements": int((frame.conversion.ne(frame.spend.gt(0).astype(int))).sum()),
        "sha256": digest,
    }
    return frame, info


def load_hillstrom(path=None, manifest_path=None):
    """Read only a reviewed cache; return selected rows and a full-source audit."""
    path, manifest_path = Path(path or CACHE), Path(manifest_path or MANIFEST)
    if not path.is_file():
        raise FileNotFoundError("Hillstrom cache missing; run python -m src.meta_learners.data --download and review it")
    manifest = json.loads(manifest_path.read_text())
    expected = manifest.get("sha256")
    if not expected or _sha(path.read_bytes()) != expected:
        raise ValueError("Hillstrom cache is unfrozen or checksum does not match reviewed source")
    raw, audit = audit_raw(path.read_bytes())
    selected = raw.loc[raw.segment.isin(TREATMENT_LABELS)].copy()
    selected["treatment"] = selected.segment.map(TREATMENT_LABELS).astype(int)
    if selected.treatment.nunique() != 2:
        raise ValueError("selected data lacks a treatment arm")
    return selected.reset_index(drop=True), audit


def split_rows(frame, *, seed=42, group_column=None):
    """Stratified 60/20/20 split with row ID manifests and no outcome stratification."""
    if frame.row_id.isna().any() or frame.row_id.duplicated().any():
        raise ValueError("row IDs must be unique and nonmissing")
    if group_column is not None:
        raise ValueError("grouped data require a prespecified group-aware split protocol")
    if set(frame.treatment.unique()) != {0, 1}:
        raise ValueError("both treatment arms are required")
    train, rest = train_test_split(frame.index.to_numpy(), test_size=.4, random_state=seed, stratify=frame.treatment)
    validation, test = train_test_split(rest, test_size=.5, random_state=seed, stratify=frame.loc[rest, "treatment"])
    result = {name: frame.loc[index].copy() for name, index in [("train", train), ("validation", validation), ("test", test)]}
    if any(part.treatment.nunique() != 2 for part in result.values()):
        raise ValueError("a split lacks a treatment arm")
    return result, {name: part.row_id.tolist() for name, part in result.items()}


def download():
    manifest = json.loads(MANIFEST.read_text())
    with urlopen(manifest["url"], timeout=60) as response:
        content = response.read()
    _, audit = audit_raw(content)
    if manifest.get("sha256"):
        if audit["sha256"] != manifest["sha256"]:
            raise ValueError("upstream checksum changed; manual source review required")
        _atomic_write(CACHE, content)
        print(f"Verified cache: {CACHE}; SHA-256 {audit['sha256']}")
    else:
        _atomic_write(CANDIDATE, content)
        print(json.dumps(audit, indent=2))
        print(f"Candidate staged at {CANDIDATE}; review publisher terms and accept the displayed checksum explicitly.")


def accept_candidate(checksum, *, candidate_path=None, source_url=None, revision=None):
    candidate = Path(candidate_path or CANDIDATE)
    if os.path.commonpath((str(ROOT.resolve()), str(candidate.resolve()))) != str(ROOT.resolve()):
        raise ValueError("candidate must be inside the repository")
    if not candidate.is_file():
        raise FileNotFoundError("candidate missing; run --download first")
    if source_url is not None:
        if (not source_url.startswith('https://') or not revision or len(revision) != 40
                or any(c not in '0123456789abcdef' for c in revision) or revision not in source_url):
            raise ValueError("reviewed mirror requires an HTTPS URL containing its full commit revision")
    elif revision is not None:
        raise ValueError("a mirror revision requires an explicit source URL")
    content = candidate.read_bytes()
    _, audit = audit_raw(content)
    if len(checksum) != 64 or checksum.lower() != audit["sha256"]:
        raise ValueError("acceptance checksum does not match the staged candidate")
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("sha256") and manifest["sha256"] != checksum.lower():
        raise ValueError("source already frozen; review and explicitly update provenance before replacing it")
    if source_url is not None:
        manifest['publisher_url'] = manifest.get('publisher_url', manifest['url'])
        manifest['url'] = source_url
        manifest['revision'] = revision
        manifest['source_kind'] = 'reviewed third-party mirror; publisher bytes unavailable for direct comparison'
    elif not manifest.get('source_kind'):
        manifest['source_kind'] = 'publisher download'
    manifest.update(sha256=checksum.lower(), retrieval_date=date.today().isoformat(), source_rows=audit["source_rows"], arm_counts=audit["arm_counts"], categories=audit["categories"])
    _atomic_write(CACHE, content)
    _atomic_write(MANIFEST, (json.dumps(manifest, indent=2) + "\n").encode())
    print(f"Accepted reviewed source: {CACHE}; SHA-256 {checksum.lower()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true")
    group.add_argument("--accept-sha256", metavar="SHA256")
    parser.add_argument('--candidate', help='reviewed candidate path within the repository')
    parser.add_argument('--source-url', help='explicitly reviewed immutable mirror URL, when not using the publisher')
    parser.add_argument('--revision', help='full commit revision embedded in the reviewed mirror URL')
    args = parser.parse_args()
    try:
        if args.download:
            if args.candidate or args.source_url or args.revision:
                raise ValueError('candidate and source arguments apply only to --accept-sha256')
            download()
        else:
            accept_candidate(args.accept_sha256, candidate_path=args.candidate, source_url=args.source_url, revision=args.revision)
    except (URLError, OSError, ValueError) as exc:
        parser.exit(1, f"Hillstrom acquisition failed: {exc}\n")


if __name__ == "__main__":
    main()
