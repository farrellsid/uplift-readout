"""Data layer: hashing/verification, Criteo loading, Michigan cleaning.

`data/raw/` is meant to be a junction to the pinned raw-data folder on another drive. When the
local ``data/raw`` is absent, ``RAW_DIR`` falls back to that folder's absolute path on my
machine. A junction at ``data/raw`` is preferred automatically when it exists.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CRITEO_FEATURES = tuple(f"f{i}" for i in range(12))

CRITEO_CSV_NAME = "criteo-research-uplift-v2.1.csv.gz"
CRITEO_PARQUET_NAME = "criteo-uplift-v2.1.parquet"

# sha256 of data/raw/criteo-research-uplift-v2.1.csv.gz, pinned by the plan.
CRITEO_SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
# sha256 of data/raw/criteo-uplift-v2.1.parquet, recorded in data/raw/SHA256SUMS.txt.
CRITEO_PARQUET_SHA256 = "d88944c973bdd24e28e0fdf54ee9251bfdc4f3c69247e8ddfc62ff0d8bda2707"

_LOCAL_RAW = Path("data/raw")
_FALLBACK_RAW = Path("E:/career-projects/uplift-causal/raw")
RAW_DIR = _LOCAL_RAW if _LOCAL_RAW.exists() else _FALLBACK_RAW
MICHIGAN_DIR = RAW_DIR / "michigan"

MICHIGAN_ARMS = ("Control", "Civic Duty", "Hawthorne", "Self", "Neighbors")
# Pre-2006 vote-history columns used to build the "vote-history count" band for publishing.
HISTORY = ("g2000", "g2002", "p2000", "p2002", "p2004")


class HashMismatch(Exception):
    """Raised when a file's sha256 does not match the expected value."""


def sha256(path, chunk_size: int = 1 << 20) -> str:
    """Stream a file's sha256 hex digest without loading it fully into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected_hex: str) -> bool:
    """Raise HashMismatch if path's sha256 does not equal expected_hex, else return True."""
    actual = sha256(path)
    if actual != expected_hex:
        raise HashMismatch(f"{path}: expected {expected_hex}, got {actual}")
    return True


def feature_hash(df: pd.DataFrame, cols) -> np.ndarray:
    """Hash rows of df[cols] at float64 precision so identical feature vectors collide.

    Used both to group rows for the split (and the bootstrap cluster id) and to measure
    duplicate feature vectors in the profile. Vectorised via pandas' row hashing rather than
    a Python-level loop, since Criteo has ~14M rows.
    """
    vals = df[list(cols)].astype(np.float64)
    return pd.util.hash_pandas_object(vals, index=False).to_numpy()


def _parse_sumsfile(path: Path) -> dict:
    sums = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        hexhash, _, name = line.partition(" ")
        sums[name.lstrip("*")] = hexhash
    return sums


def _yesno(series: pd.Series) -> pd.Series:
    mapped = series.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if mapped.isna().any():
        bad = series[mapped.isna()].unique().tolist()
        raise ValueError(f"unrecognised yes/no value(s): {bad}")
    return mapped.astype(int)


def clean_michigan(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Michigan voter file: strip arm labels, code yes/no columns, derive age/sex.

    g2004 is kept (it is in the raw file) but is constant "yes" for everyone by the trial's
    sample definition, so it carries no information; learners must not use it.
    """
    out = pd.DataFrame(index=raw.index)

    treatment = raw["treatment"].astype(str).str.strip()
    unknown = sorted(set(treatment) - set(MICHIGAN_ARMS))
    if unknown:
        raise ValueError(f"unknown treatment arm(s): {unknown}")
    out["treatment"] = treatment

    for col in ("voted", "g2000", "g2002", "g2004", "p2000", "p2002", "p2004"):
        if col in raw.columns:
            out[col] = _yesno(raw[col])

    out["age_2006"] = 2006 - raw["yob"].astype(int)
    out["female"] = (raw["sex"].astype(str).str.strip().str.lower() == "female").astype(int)

    for col in ("hh_id", "cluster", "hh_size"):
        if col in raw.columns:
            out[col] = raw[col]

    return out


def load_michigan(path=None) -> pd.DataFrame:
    """Load and clean the Michigan voter file (data/raw/michigan/social_pressure.dta)."""
    path = Path(path) if path is not None else MICHIGAN_DIR / "social_pressure.dta"
    raw = pd.read_stata(path)
    return clean_michigan(raw)


def load_criteo(cols) -> pd.DataFrame:
    """Load only the requested columns of the Criteo parquet (memory rule: never the full file)."""
    path = RAW_DIR / CRITEO_PARQUET_NAME
    return pd.read_parquet(path, columns=list(cols))


def _verify_all() -> bool:
    ok = True
    sums = _parse_sumsfile(RAW_DIR / "SHA256SUMS.txt")
    for name, expected in sums.items():
        path = RAW_DIR / name
        try:
            verify(path, expected)
            print(f"OK   {name}")
        except FileNotFoundError:
            print(f"MISSING {name}")
            ok = False
        except HashMismatch as e:
            print(f"MISMATCH {e}")
            ok = False

    msums = _parse_sumsfile(MICHIGAN_DIR / "sha256.txt")
    for name, expected in msums.items():
        path = MICHIGAN_DIR / name
        try:
            verify(path, expected)
            print(f"OK   michigan/{name}")
        except FileNotFoundError:
            print(f"MISSING michigan/{name}")
            ok = False
        except HashMismatch as e:
            print(f"MISMATCH {e}")
            ok = False
    return ok


def main(argv) -> int:
    if len(argv) != 1 or argv[0] != "verify":
        print("usage: python -m upl.data verify")
        return 2
    ok = _verify_all()
    if ok:
        print("ALL HASHES OK")
        return 0
    print("HASH VERIFICATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
