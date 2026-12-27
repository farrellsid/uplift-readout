"""Descriptive profile of the Criteo data (plan A0): duplicates, cluster structure, balance.

Row counts (criteo_rows, criteo_dup_rows) describe the whole public file. Everything else
(cluster structure, arm balance, outcome rates) is computed on the TRAINING half only, so
this profile cannot be accused of peeking at the pre-registered test half.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from upl.data import CRITEO_FEATURES, load_criteo
from upl.publish import check_table
from upl.split import OUT_PATH as SPLIT_PATH

PROFILE_PATH = Path("results/criteo_profile.md")

SIZE_BIN_EDGES = [0, 1, 10, 100, 1000, np.inf]
SIZE_BIN_LABELS = ["1", "2-10", "11-100", "101-1000", ">1000"]

LICENCE_NOTE = (
    "Criteo panel: subsampled data, not real incrementality; features are anonymous. "
    "Diemert, Betlei, Renaudin & Amini (2018), \"A Large Scale Benchmark for Uplift Modeling\", "
    "AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0."
)


def _cluster_size_distribution(fhash: pd.Series) -> pd.Series:
    sizes = fhash.groupby(fhash).transform("size")
    bucket = pd.cut(sizes, bins=SIZE_BIN_EDGES, labels=SIZE_BIN_LABELS)
    return bucket.value_counts(normalize=True).reindex(SIZE_BIN_LABELS).fillna(0.0)


def _arm_spanning_share(fhash: pd.Series, treatment: pd.Series) -> float:
    spans = treatment.groupby(fhash).agg(lambda s: s.nunique() > 1)
    return float(spans.mean())


def compute_criteo_profile() -> dict:
    split = pd.read_parquet(SPLIT_PATH, columns=["row", "fhash", "is_test"])
    n_rows = len(split)

    # "Exact duplicate rows" (plan §6, ~1,259,545) means identical on every original column,
    # not just the 12 features: two rows sharing a feature vector but a different outcome are
    # not an exact duplicate. feature_hash's clusters (n_clusters, below) are the coarser,
    # feature-only grouping used for the split and bootstrap.
    full_cols = list(CRITEO_FEATURES) + ["treatment", "conversion", "visit", "exposure"]
    full = load_criteo(full_cols)
    dup_rows = int(full.duplicated(keep="first").sum())
    labels_all = full[["treatment", "visit", "exposure"]]
    del full

    train = split.loc[~split["is_test"]]
    labels = labels_all.iloc[train["row"].to_numpy()]
    labels.index = train.index
    df = pd.concat([train[["fhash"]], labels], axis=1)

    n_clusters_train = int(df["fhash"].nunique())
    size_dist = _cluster_size_distribution(df["fhash"])
    arm_spanning_share = _arm_spanning_share(df["fhash"], df["treatment"])

    treated = df["treatment"] == 1
    control = ~treated

    return {
        "criteo_rows": n_rows,
        "criteo_dup_rows": dup_rows,
        "n_clusters": n_clusters_train,
        "cluster_size_share_1": float(size_dist["1"]),
        "cluster_size_share_2_10": float(size_dist["2-10"]),
        "cluster_size_share_11_100": float(size_dist["11-100"]),
        "cluster_size_share_101_1000": float(size_dist["101-1000"]),
        "cluster_size_share_gt1000": float(size_dist[">1000"]),
        "arm_spanning_share": arm_spanning_share,
        "treat_share": float(df["treatment"].mean()),
        "visit_rate_t": float(df.loc[treated, "visit"].mean()),
        "visit_rate_c": float(df.loc[control, "visit"].mean()),
        "exposure_rate_t": float(df.loc[treated, "exposure"].mean()),
    }


def _write_markdown(stats: dict) -> None:
    table = pd.DataFrame({"metric": list(stats.keys()), "value": list(stats.values())})
    check_table(table)  # no forbidden columns, and no "n" column so the cell-size check is a no-op here

    lines = [
        "# Criteo profile (A0)",
        "",
        f"_{LICENCE_NOTE}_",
        "",
        "Aggregates only; no rows, feature vectors, or per-row scores. Everything beyond the "
        "two row counts below is computed on the training half of the 50/50 grouped split "
        "(seed 20261222), never the pre-registered test half.",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for metric, value in stats.items():
        lines.append(f"| {metric} | {value} |")
    lines.append("")
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text("\n".join(lines), encoding="utf-8")


def _log_runs(stats: dict) -> None:
    from upl import experiments

    for metric, value in stats.items():
        experiments.log_run("profile:criteo", metric, value, "baseline")


def main(argv) -> int:
    if len(argv) != 1 or argv[0] != "criteo":
        print("usage: python -m upl.profile criteo")
        return 2
    stats = compute_criteo_profile()
    _write_markdown(stats)
    _log_runs(stats)
    print(f"wrote {PROFILE_PATH}")
    for k, v in stats.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
