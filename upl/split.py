"""Grouped train/test split and mega-cluster detection (plan §6, "mega-clusters")."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from upl.data import CRITEO_FEATURES, feature_hash, load_criteo

MEGA_CLUSTER_THRESHOLD = 1000


def mega_clusters(group_ids, threshold: int = MEGA_CLUSTER_THRESHOLD) -> np.ndarray:
    """Boolean mask: True for rows whose group has more than `threshold` rows."""
    group_ids = np.asarray(group_ids)
    _, inverse, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    return counts[inverse] > threshold


def grouped_split(group_ids, frac: float, seed: int, force_train=None) -> np.ndarray:
    """Boolean mask, True = test half. Whole groups move together; `force_train` groups are
    always False (train), regardless of `frac`.

    Groups are shuffled with a seeded RNG and assigned to the test half greedily in that
    order until the target row count (frac * n) is reached, rather than flipping an
    independent coin per group. A coin flip only matches `frac` in expectation; Criteo has
    millions of unevenly sized clusters and the plan asks for a 50/50 split, so the realised
    split should land close to 50/50 rather than merely average to it over repeated runs.
    """
    group_ids = np.asarray(group_ids)
    n = len(group_ids)
    force_train = np.zeros(n, dtype=bool) if force_train is None else np.asarray(force_train, dtype=bool)

    uniq, inverse = np.unique(group_ids, return_inverse=True)
    n_groups = len(uniq)
    counts = np.bincount(inverse, minlength=n_groups)

    group_forced = np.zeros(n_groups, dtype=bool)
    np.logical_or.at(group_forced, inverse, force_train)

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_groups)

    target = frac * n
    group_is_test = np.zeros(n_groups, dtype=bool)
    acc = 0
    for g in order:
        if group_forced[g] or acc >= target:
            continue
        group_is_test[g] = True
        acc += counts[g]

    return group_is_test[inverse]


SEED = 20261222
SPLIT_FRAC = 0.5
OUT_PATH = Path("data/processed/criteo_split.parquet")


def _build_criteo_split():
    from upl import experiments

    df = load_criteo(list(CRITEO_FEATURES))
    fhash = feature_hash(df, list(CRITEO_FEATURES))
    n = len(df)

    mega = mega_clusters(fhash, MEGA_CLUSTER_THRESHOLD)
    is_test = grouped_split(fhash, SPLIT_FRAC, SEED, force_train=mega)

    out = pd.DataFrame({
        "row": np.arange(n, dtype=np.int64),
        "fhash": fhash,
        "is_test": is_test,
    })
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    n_train = int((~is_test).sum())
    n_test = int(is_test.sum())
    mega_excluded_share = float(mega.sum()) / n

    experiments.log_run("split:criteo", "n_train_rows", n_train, "baseline")
    experiments.log_run("split:criteo", "n_test_rows", n_test, "baseline")
    experiments.log_run("split:criteo", "mega_excluded_share", mega_excluded_share, "baseline")

    print(f"wrote {OUT_PATH}: n_train={n_train} n_test={n_test} mega_excluded_share={mega_excluded_share:.6f}")


def main(argv) -> int:
    if len(argv) != 1 or argv[0] != "criteo":
        print("usage: python -m upl.split criteo")
        return 2
    _build_criteo_split()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
