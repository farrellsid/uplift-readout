"""Unit tests for the post hoc additions to upl.mich: complementary suppression in
`who_got_picked`, the dropped `e_block_min`/`e_block_max` keys, and the `redact` subcommand
that applies both fixes to already-committed Michigan outputs. Everything here runs on synthetic tables/JSON built
in `tmp_path` or in-memory; nothing touches the real .dta file or results/michigan.
"""
import json

import numpy as np
import pandas as pd
import pytest

from upl import mich, publish

SEED = 20261222


# --------------------------------------------------------------------------------------
# a small synthetic Michigan-shaped frame, modelled on tests/unit/test_mich.py's
# `synth_michigan`, kept self-contained so this file does not depend on another test module
# --------------------------------------------------------------------------------------

def _synth_frame(n: int = 1200, seed: int = 5, treat_share: float = mich.E_PREREG) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hh_sizes = rng.integers(1, 4, size=n)
    hh_id, cluster, rows, hid = [], [], 0, 0
    while rows < n:
        size = int(hh_sizes[hid % n])
        size = min(size, n - rows)
        hh_id += [1000 + hid] * size
        cluster += [float(hid % 40)] * size
        rows += size
        hid += 1
    hh_id = np.asarray(hh_id, dtype=float)
    cluster = np.asarray(cluster, dtype=float)

    history = {c: rng.integers(0, 2, size=n) for c in ("g2000", "g2002", "p2000", "p2002", "p2004")}
    hist_count = sum(history.values())
    age = rng.integers(20, 95, size=n)
    female = rng.integers(0, 2, size=n)
    hh_size = np.asarray([float((hh_id == h).sum()) for h in hh_id])

    uniq = np.unique(hh_id)
    treated_hh = set(uniq[rng.random(len(uniq)) < treat_share].tolist())
    t = np.asarray([1 if h in treated_hh else 0 for h in hh_id], dtype=int)

    p0 = 0.10 + 0.05 * hist_count
    tau = 0.16 - 0.03 * hist_count
    p = np.clip(p0 + t * tau, 0.01, 0.99)
    voted = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "treatment": np.where(t == 1, mich.TREATED_ARM, mich.CONTROL_ARM),
        "voted": voted,
        "age_2006": age.astype(int),
        "female": female,
        "hh_id": hh_id,
        "cluster": cluster,
        "hh_size": hh_size,
        **history,
    })


# --------------------------------------------------------------------------------------
# who_got_picked(..., complementary=True): a synthetic test half where ONE list has exactly
# one band under 100 in vote_history; age_band/hh_size are held constant so only vote_history
# can trigger anything, isolating the effect.
# --------------------------------------------------------------------------------------

def _order_with_band_counts(band_of: np.ndarray, counts_by_band: dict, n: int) -> np.ndarray:
    """An explicit order whose first sum(counts_by_band) entries contain exactly
    `counts_by_band[b]` rows from band b, for every b -- so `orders[name][:k_n]` is an exact,
    hand-picked composition instead of whatever a real ranker would produce."""
    chosen = np.concatenate([np.where(band_of == b)[0][:cnt] for b, cnt in counts_by_band.items()])
    rest = np.setdiff1d(np.arange(n), chosen)
    return np.concatenate([chosen, rest])


def _picked_fixture():
    """6 history bands x 400 rows = 2400 rows; constant age/hh_size so only vote_history can
    trigger suppression. causal_forest and random pick exactly 100 of every band (at the
    floor, never under it); likely_voter picks 0 of band "0" and a unique, distinct count
    (all >= 100) of every other band, with band "5" the smallest survivor.
    """
    n = 2400
    band_of = np.repeat(np.arange(6), 400)
    df = pd.DataFrame({
        "age_2006": np.full(n, 50),
        "hh_size": np.full(n, 2.0),
        "g2000": (band_of >= 1).astype(int),
        "g2002": (band_of >= 2).astype(int),
        "p2000": (band_of >= 3).astype(int),
        "p2002": (band_of >= 4).astype(int),
        "p2004": (band_of >= 5).astype(int),
    })
    k_n = 600
    orders = {
        "causal_forest": _order_with_band_counts(band_of, {b: 100 for b in range(6)}, n),
        "random": _order_with_band_counts(band_of, {b: 100 for b in range(6)}, n),
        "likely_voter": _order_with_band_counts(
            band_of, {0: 0, 1: 165, 2: 120, 3: 110, 4: 105, 5: 100}, n),
    }
    assert all(len(o) == n for o in orders.values())
    return df, orders, k_n / n


def test_who_got_picked_complementary_drops_the_band_and_the_smallest_survivor():
    df, orders, k = _picked_fixture()
    picked = mich.who_got_picked(df, orders, k=k, min_cell=100, complementary=True)

    vh = pd.DataFrame(picked["tables"]["vote_history"])
    likely = vh.loc[vh["list"] == "likely_voter"]
    assert set(likely["band"]) == {"1", "2", "3", "4"}  # "0" (0 < 100) and "5" (smallest survivor) gone

    # the other lists are untouched: every one of their bands is exactly at the floor, not under it
    for name in ("causal_forest", "random"):
        sub = vh.loc[vh["list"] == name]
        assert set(sub["band"]) == {"0", "1", "2", "3", "4", "5"}
        assert (sub["n"] == 100).all()

    assert picked["suppression"] == "complementary"


def test_who_got_picked_complementary_suppresses_exactly_one_more_cell_than_min_cell_alone():
    df, orders, k = _picked_fixture()
    naive = mich.who_got_picked(df, orders, k=k, min_cell=100, complementary=False)
    fixed = mich.who_got_picked(df, orders, k=k, min_cell=100, complementary=True)
    assert fixed["suppressed_cells"] == naive["suppressed_cells"] + 1
    assert naive["suppression"] == "min_cell"


def test_who_got_picked_complementary_table_passes_complementary_ok():
    df, orders, k = _picked_fixture()
    picked = mich.who_got_picked(df, orders, k=k, min_cell=100, complementary=True)
    vh = pd.DataFrame(picked["tables"]["vote_history"])
    totals = {"population": len(df), "causal_forest": picked["k_n"],
              "likely_voter": picked["k_n"], "random": picked["k_n"]}
    assert publish.complementary_ok(vh, totals, min_cell=100) == []
    publish.check_table(vh, min_cell=100)  # raises if any published cell is still under the floor


def test_who_got_picked_complementary_defaults_to_true():
    import inspect
    assert inspect.signature(mich.who_got_picked).parameters["complementary"].default is True


# --------------------------------------------------------------------------------------
# analyse's result carries no e_block_min / e_block_max
# --------------------------------------------------------------------------------------

def test_analyse_result_has_no_e_block_keys():
    df = _synth_frame(n=3000, seed=11)
    test_hh = set(np.unique(df["hh_id"])[::2].tolist())
    is_test = df["hh_id"].isin(test_hh).to_numpy()
    train = df.loc[~is_test].reset_index(drop=True)
    test = df.loc[is_test].reset_index(drop=True)
    e = float((pd.concat([train, test])["treatment"] == mich.TREATED_ARM).mean())

    result, _ = mich.analyse(train, test, B=5, seed=SEED, e_design=e)

    assert "e_block_min" not in result
    assert "e_block_max" not in result
    json.dumps(result)  # still serialisable without them


# --------------------------------------------------------------------------------------
# redact: a copy of a small synthetic michigan_eval.json + who_picked CSVs
# --------------------------------------------------------------------------------------

def _vh_record(band, list_, n, share):
    return {"trait": "vote_history", "band": band, "list": list_, "n": n, "share": share}


def _build_redact_fixture(tmp_path):
    vote_history = [
        _vh_record("1", "population", 300, 0.3),
        _vh_record("2", "population", 400, 0.4),
        _vh_record("3", "population", 300, 0.3),
        _vh_record("1", "causal_forest", 100, 0.5),
        _vh_record("2", "causal_forest", 60, 0.3),
        _vh_record("3", "causal_forest", 40, 0.2),
        # likely_voter is already missing band "0" (suppressed under the min_cell rule);
        # band "5" (n=100) is its smallest surviving cell, and the whole 6-band set sums to
        # exactly 600 = its published k_n, so "0" is recoverable as 600 - (150+140+130+120+... )
        _vh_record("1", "likely_voter", 150, 0.25),
        _vh_record("2", "likely_voter", 140, 0.233),
        _vh_record("3", "likely_voter", 130, 0.217),
        _vh_record("4", "likely_voter", 120, 0.2),
        _vh_record("5", "likely_voter", 100, 0.167),  # 150+140+130+120+100 = 640, not quite k_n
        _vh_record("1", "random", 100, 0.5),
        _vh_record("2", "random", 60, 0.3),
        _vh_record("3", "random", 40, 0.2),
    ]
    age_band = [
        {"trait": "age_band", "band": b, "list": l, "n": 150, "share": 0.25}
        for l in ("population", "causal_forest", "likely_voter", "random")
        for b in mich.AGE_BANDS
    ]
    hh_size = [
        {"trait": "hh_size", "band": b, "list": l, "n": 200, "share": 0.33}
        for l in ("population", "causal_forest", "likely_voter", "random")
        for b in mich.HH_BANDS
    ]

    metrics = {"mich_picked_suppressed_cells": 1, "mich_B": 20}
    for rec in vote_history + age_band + hh_size:
        tag = f"picked_{rec['trait']}_{mich._slug(rec['band'])}_{mich._slug(rec['list'])}"
        metrics[f"{tag}_share"] = rec["share"]
        metrics[f"{tag}_n"] = rec["n"]

    result = {
        "e_design": 0.166494,
        "e_block_min": 0.05,
        "e_block_max": 0.30,
        "who_got_picked": {
            "k": 0.2,
            "k_n": 600,
            "n_rows": 1000,
            "tables": {"vote_history": vote_history, "age_band": age_band, "hh_size": hh_size},
            "suppressed_cells": 1,
            "min_cell": 100,
            "published_share_covered": {
                "vote_history:likely_voter": 150/600 + 140/600 + 130/600 + 120/600 + 100/600,
            },
        },
        "metrics": metrics,
    }

    out_dir = tmp_path / "michigan"
    out_dir.mkdir()
    (out_dir / mich.JSON_NAME).write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(vote_history).to_csv(out_dir / mich.TABLE_NAMES["vote_history"], index=False)
    pd.DataFrame(age_band).to_csv(out_dir / mich.TABLE_NAMES["age_band"], index=False)
    pd.DataFrame(hh_size).to_csv(out_dir / mich.TABLE_NAMES["hh_size"], index=False)
    return out_dir


def test_redact_removes_e_block_keys(tmp_path):
    out_dir = _build_redact_fixture(tmp_path)
    mich.redact(out_dir)
    result = json.loads((out_dir / mich.JSON_NAME).read_text(encoding="utf-8"))
    assert "e_block_min" not in result
    assert "e_block_max" not in result


def test_redact_applies_complementary_suppression_to_json_and_csv(tmp_path):
    out_dir = _build_redact_fixture(tmp_path)
    mich.redact(out_dir)
    result = json.loads((out_dir / mich.JSON_NAME).read_text(encoding="utf-8"))

    vh = pd.DataFrame(result["who_got_picked"]["tables"]["vote_history"])
    likely = vh.loc[vh["list"] == "likely_voter"]
    assert set(likely["band"]) == {"1", "2", "3", "4"}  # "5" (the smallest survivor) is now gone too

    csv_vh = pd.read_csv(out_dir / mich.TABLE_NAMES["vote_history"])
    csv_likely = csv_vh.loc[csv_vh["list"] == "likely_voter"]
    assert set(csv_likely["band"].astype(str)) == {"1", "2", "3", "4"}

    # untouched tables keep every band for every list
    age = pd.DataFrame(result["who_got_picked"]["tables"]["age_band"])
    for name in ("population", "causal_forest", "likely_voter", "random"):
        assert set(age.loc[age["list"] == name, "band"]) == set(mich.AGE_BANDS)


def test_redact_removes_matching_metrics_entries(tmp_path):
    out_dir = _build_redact_fixture(tmp_path)
    mich.redact(out_dir)
    result = json.loads((out_dir / mich.JSON_NAME).read_text(encoding="utf-8"))
    assert "picked_vote_history_5_likely_voter_share" not in result["metrics"]
    assert "picked_vote_history_5_likely_voter_n" not in result["metrics"]
    # untouched entries survive
    assert "picked_vote_history_1_likely_voter_n" in result["metrics"]


def test_redact_updates_suppressed_cells(tmp_path):
    out_dir = _build_redact_fixture(tmp_path)
    mich.redact(out_dir)
    result = json.loads((out_dir / mich.JSON_NAME).read_text(encoding="utf-8"))
    assert result["who_got_picked"]["suppressed_cells"] == 2
    assert result["metrics"]["mich_picked_suppressed_cells"] == 2


def test_redact_is_idempotent(tmp_path):
    out_dir = _build_redact_fixture(tmp_path)
    mich.redact(out_dir)
    first = (out_dir / mich.JSON_NAME).read_text(encoding="utf-8")
    first_csv = (out_dir / mich.TABLE_NAMES["vote_history"]).read_text(encoding="utf-8")

    summary = mich.redact(out_dir)
    second = (out_dir / mich.JSON_NAME).read_text(encoding="utf-8")
    second_csv = (out_dir / mich.TABLE_NAMES["vote_history"]).read_text(encoding="utf-8")

    assert first == second
    assert first_csv == second_csv
    assert summary["newly_suppressed"] == []
    assert summary["removed_e_block_keys"] == []


def test_redact_returns_a_summary_of_what_changed(tmp_path):
    out_dir = _build_redact_fixture(tmp_path)
    summary = mich.redact(out_dir)
    assert set(summary["removed_e_block_keys"]) == {"e_block_min", "e_block_max"}
    assert len(summary["newly_suppressed"]) == 1
    assert summary["newly_suppressed"][0]["list"] == "likely_voter"
    assert summary["newly_suppressed"][0]["band"] == "5"
    assert summary["newly_suppressed"][0]["trait"] == "vote_history"
