"""Michigan voter-mailer trial (Gerber, Green & Larimer 2008): verify, replicate published
turnout, and build the Neighbors + Control household split.

``profile`` replicates the paper's published per-arm turnout on the WHOLE public file (all
five arms, 344,084 people); this is a check against numbers Gerber et al. already published,
not a peek at any held-out half, so it needs no gate. ``split`` only ever CREATES a partition
of the Neighbors+Control rows; it never reads one, so it needs no gate either. Nothing in this
module touches a pre-registered test half (that is `upl.mich`, after the pre-registration).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from upl.data import HISTORY, MICHIGAN_DIR, _parse_sumsfile, load_michigan, verify, HashMismatch
from upl.publish import check_table
from upl.split import grouped_split

SEED = 20261222
SPLIT_FRAC = 0.5
SPLIT_OUT_PATH = Path("data/processed/michigan_split.parquet")
PROFILE_PATH = Path("results/michigan_profile.md")

# Short suffixes for experiments.csv metric names, in the order the paper gives the published
# figures (Control, Civic Duty, Hawthorne, Self, Neighbors).
ARM_SUFFIX = {
    "Control": "control",
    "Civic Duty": "civic",
    "Hawthorne": "hawthorne",
    "Self": "self",
    "Neighbors": "neighbors",
}

# Published turnout (Gerber, Green & Larimer 2008), same order, reproduced in r_output.txt's
# OLS intercept + per-arm coefficient (e.g. Neighbors: 0.29664 + 0.08131 = 0.37795 -> 0.378).
PUBLISHED_TURNOUT = {
    "control": 0.297,
    "civic": 0.315,
    "hawthorne": 0.322,
    "self": 0.345,
    "neighbors": 0.378,
}
REPLICATION_TOLERANCE_PP = 0.2  # percentage points; the profile step stops above this

MICHIGAN_LICENCE_NOTE = (
    "A re-analysis of Gerber, Green & Larimer (2008); heterogeneity in this trial was first "
    "shown by Kunzel et al. (2019)."
)
MICHIGAN_RULES_NOTE = (
    "Six publishing rules: the individual file is never re-hosted (downloaded "
    "from Dataverse by DOI with a hash check); aggregates only, no cell under 100, never "
    "hh_id/cluster/yob or any id; no linkage or re-identification is attempted, stated here; "
    "non-partisan wording, the Neighbors mailer is described and quoted but never called "
    "\"shaming\", and backlash from it was not measured by this trial; this page evaluates a "
    "published trial and is not a campaign targeting tool; the Canada Learning Bond appears "
    "only as one line after naming Michigan, elsewhere on the site."
)


def _verify_michigan() -> bool:
    ok = True
    sums = _parse_sumsfile(MICHIGAN_DIR / "sha256.txt")
    for name, expected in sums.items():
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


def compute_turnout(df: pd.DataFrame) -> dict:
    """Per-arm turnout (mean of `voted`), keyed by the ARM_SUFFIX short names."""
    rates = df.groupby("treatment")["voted"].mean()
    return {f"turnout_{ARM_SUFFIX[arm]}": float(rates[arm]) for arm in ARM_SUFFIX}


def turnout_diffs_pp(turnout: dict) -> dict:
    """turnout_<arm> minus the published value, in percentage points."""
    return {
        f"turnout_diff_pp_{suffix}": (turnout[f"turnout_{suffix}"] - published) * 100
        for suffix, published in PUBLISHED_TURNOUT.items()
    }


def compute_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Balance table: mean of each HISTORY column, age_2006, hh_size, female, plus n, per arm."""
    cols = list(HISTORY) + ["age_2006", "hh_size", "female"]
    out = df.groupby("treatment")[cols].mean()
    out["n"] = df.groupby("treatment").size()
    out = out.reset_index().rename(columns={"treatment": "arm"})
    return out[["arm", "n"] + cols]


def compute_michigan_profile(df: pd.DataFrame | None = None) -> dict:
    df = load_michigan() if df is None else df

    turnout = compute_turnout(df)
    diffs = turnout_diffs_pp(turnout)
    balance = compute_balance(df)

    stats = {
        "michigan_rows": int(len(df)),
        "michigan_n_hh": int(df["hh_id"].nunique()),
        "n_neighbors": int((df["treatment"] == "Neighbors").sum()),
        "n_control": int((df["treatment"] == "Control").sum()),
        **turnout,
        **diffs,
    }
    return stats, balance


def max_abs_turnout_diff_pp(diffs: dict) -> float:
    return max(abs(v) for v in diffs.values())


def _write_markdown(stats: dict, balance: pd.DataFrame) -> None:
    turnout_rows = [(k, v) for k, v in stats.items() if k.startswith("turnout_") and "diff" not in k]
    diff_rows = [(k, v) for k, v in stats.items() if k.startswith("turnout_diff_pp_")]
    count_rows = [(k, v) for k, v in stats.items() if k in ("michigan_rows", "michigan_n_hh", "n_neighbors", "n_control")]

    turnout_table = pd.DataFrame({"metric": [k for k, _ in turnout_rows], "value": [v for _, v in turnout_rows]})
    diff_table = pd.DataFrame({"metric": [k for k, _ in diff_rows], "value": [v for _, v in diff_rows]})
    count_table = pd.DataFrame({"metric": [k for k, _ in count_rows], "value": [v for _, v in count_rows]})
    check_table(turnout_table)
    check_table(diff_table)
    check_table(count_table)
    check_table(balance)

    lines = [
        "# Michigan profile: verify + replicate published turnout",
        "",
        f"_{MICHIGAN_LICENCE_NOTE}_",
        "",
        MICHIGAN_RULES_NOTE,
        "",
        "Aggregates only; no individual rows. Turnout and balance are computed on the whole "
        "public file (all five arms) -- this is a check against Gerber, Green & Larimer's "
        "already-published numbers, not a read of any held-out test half.",
        "",
        "## Row and household counts",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k, v in count_rows:
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "## Turnout per arm, vs the paper",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k, v in turnout_rows:
        lines.append(f"| {k} | {v:.4f} |")
    lines += [
        "",
        f"Published (Table, Gerber et al. 2008): control 0.297, civic 0.315, hawthorne 0.322, "
        f"self 0.345, neighbors 0.378. Replication tolerance: {REPLICATION_TOLERANCE_PP} pp.",
        "",
        "| metric | value (pp) |",
        "|---|---|",
    ]
    for k, v in diff_rows:
        lines.append(f"| {k} | {v:+.4f} |")
    lines += [
        "",
        "## Balance by arm (HISTORY columns, age, household size, sex)",
        "",
        "| " + " | ".join(balance.columns) + " |",
        "|" + "---|" * len(balance.columns),
    ]
    for _, row in balance.iterrows():
        cells = []
        for c in balance.columns:
            v = row[c]
            cells.append(f"{v}" if c in ("arm", "n") else f"{v:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text("\n".join(lines), encoding="utf-8")


def _log_runs(stats: dict, balance: pd.DataFrame) -> None:
    from upl import experiments

    for metric, value in stats.items():
        experiments.log_run("profile:michigan", metric, value, "baseline")

    for _, row in balance.iterrows():
        arm = ARM_SUFFIX[row["arm"]]
        for col in list(HISTORY) + ["age_2006", "hh_size", "female", "n"]:
            experiments.log_run("profile:michigan", f"balance_{col}_{arm}", row[col], "baseline")


def _run_profile() -> int:
    df = load_michigan()
    stats, balance = compute_michigan_profile(df)
    _write_markdown(stats, balance)
    _log_runs(stats, balance)

    print(f"wrote {PROFILE_PATH}")
    for k, v in stats.items():
        print(f"  {k} = {v}")

    max_diff = max_abs_turnout_diff_pp(turnout_diffs_pp({k: v for k, v in stats.items() if k.startswith("turnout_")}))
    if max_diff > REPLICATION_TOLERANCE_PP:
        print(f"REPLICATION MISS: max |diff| = {max_diff:.4f} pp > {REPLICATION_TOLERANCE_PP} pp -> stop and investigate")
        return 1
    return 0


def build_michigan_split(df: pd.DataFrame) -> pd.DataFrame:
    """Neighbors + Control rows only, 50/50 grouped by hh_id. Returns a frame with columns
    `row` (position in `df`) and `is_test`, for the rows selected."""
    sel = df["treatment"].isin(("Neighbors", "Control"))
    rows = np.flatnonzero(sel.to_numpy())
    hh_id = df.loc[sel, "hh_id"].to_numpy()

    is_test = grouped_split(hh_id, SPLIT_FRAC, SEED)
    return pd.DataFrame({"row": rows.astype(np.int64), "is_test": is_test})


def _run_split() -> int:
    from upl import experiments

    df = load_michigan()
    out = build_michigan_split(df)

    SPLIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(SPLIT_OUT_PATH, index=False)

    n_train = int((~out["is_test"]).sum())
    n_test = int(out["is_test"].sum())
    experiments.log_run("split:michigan", "n_train_rows", n_train, "baseline")
    experiments.log_run("split:michigan", "n_test_rows", n_test, "baseline")

    print(f"wrote {SPLIT_OUT_PATH}: n_train={n_train} n_test={n_test}")
    return 0


def main(argv) -> int:
    if len(argv) != 1 or argv[0] not in ("verify", "profile", "split"):
        print("usage: python -m upl.michigan verify|profile|split")
        return 2

    cmd = argv[0]
    if cmd == "verify":
        ok = _verify_michigan()
        print("ALL HASHES OK" if ok else "HASH VERIFICATION FAILED")
        return 0 if ok else 1
    if cmd == "profile":
        return _run_profile()
    return _run_split()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
