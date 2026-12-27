"""Unit tests for `upl.mich refit` (post hoc): the spread of M1, M2 and the
20% paired difference over seeded refits of the three fitted rankers.

Everything runs on a synthetic Michigan-shaped fixture, in the style of
`tests/unit/test_mich_fixpass.py`: nothing here reads the real .dta file, needs a later step's
output or says anything about the real trial. What it pins is the arithmetic the refit check adds:

* each seed refits causal_forest, t_learner and likely_voter on the training half with a fresh
  seed and scores them against the SAME fixed test-half AIPW scores -- the cross-fit nuisance
  model (`upl.sim.crossfit_nuisance`) is expensive and must run exactly once, not once per seed;
* two different seeds give two different fitted forests, so M1 and the 20% paired difference
  differ across seeds;
* the summary's mean/sd/min/max over the per-seed values match plain numpy;
* the result is points only -- no bootstrap SE is produced or claimed.
"""
import json

import numpy as np
import pandas as pd
import pytest

from upl import mich

SEED = 20261222


# --------------------------------------------------------------------------------------
# fixtures (same shape as tests/unit/test_mich.py's / test_mich_fixpass.py's)
# --------------------------------------------------------------------------------------

def synth_michigan(n: int = 2000, seed: int = 7, treat_share: float = mich.E_PREREG,
                   n_blocks: int = 30) -> pd.DataFrame:
    """A frame with the same columns and shapes the cleaned Michigan file has."""
    rng = np.random.default_rng(seed)
    hh_sizes = rng.integers(1, 4, size=n)
    hh_id, cluster, rows, hid = [], [], 0, 0
    while rows < n:
        size = min(int(hh_sizes[hid % n]), n - rows)
        hh_id += [1000 + hid] * size
        cluster += [float(hid % n_blocks)] * size
        rows += size
        hid += 1
    hh_id = np.asarray(hh_id, dtype=float)
    cluster = np.asarray(cluster, dtype=float)

    history = {c: rng.integers(0, 2, size=n)
               for c in ("g2000", "g2002", "p2000", "p2002", "p2004")}
    hist_count = sum(history.values())
    hh_size = np.asarray([float((hh_id == h).sum()) for h in hh_id])

    uniq = np.unique(hh_id)
    treated_hh = set(uniq[rng.random(len(uniq)) < treat_share].tolist())
    t = np.asarray([1 if h in treated_hh else 0 for h in hh_id], dtype=int)

    p = np.clip(0.10 + 0.05 * hist_count + t * (0.16 - 0.03 * hist_count), 0.01, 0.99)
    return pd.DataFrame({
        "treatment": np.where(t == 1, mich.TREATED_ARM, mich.CONTROL_ARM),
        "voted": (rng.random(n) < p).astype(int),
        "age_2006": rng.integers(20, 95, size=n).astype(int),
        "female": rng.integers(0, 2, size=n),
        "hh_id": hh_id,
        "cluster": cluster,
        "hh_size": hh_size,
        **history,
    })


@pytest.fixture(scope="module")
def halves():
    df = synth_michigan()
    test_hh = set(np.unique(df["hh_id"])[::2].tolist())
    is_test = df["hh_id"].isin(test_hh).to_numpy()
    return (df.loc[~is_test].reset_index(drop=True), df.loc[is_test].reset_index(drop=True))


@pytest.fixture(scope="module")
def e_design(halves):
    """The fixture's own realised Neighbors share: the synthetic population does not match
    the real trial's committed 0.166494, so this is passed as an override rather than taking
    the strict-checked `design_propensity` path (same pattern as test_mich_fixpass.py)."""
    train, test = halves
    both = pd.concat([train, test])
    return float((both["treatment"] == mich.TREATED_ARM).mean())


@pytest.fixture(scope="module")
def fixed_scores(halves, e_design):
    """The test half's AIPW scores, computed once -- exactly what `refit` hands to every
    seed's `refit_once` call instead of re-cross-fitting."""
    train, test = halves
    X_test = mich.feature_matrix(test)
    t_test, y_test = mich.treated(test), mich.outcome(test)
    mu0, mu1 = mich.crossfit_nuisance(X_test, t_test, y_test, folds=mich.N_FOLDS, seed=SEED)
    return mich.aipw_scores(y_test, t_test, mu0, mu1, e_design), X_test


# --------------------------------------------------------------------------------------
# refit_once: one seeded refit of the three fitted rankers, points only
# --------------------------------------------------------------------------------------

def test_refit_once_returns_the_three_named_quantities(halves, fixed_scores):
    train, _test = halves
    scores, X_test = fixed_scores
    row = mich.refit_once(train, X_test, scores, mich.REFIT_SEED_BASE)

    assert set(row) == {"seed", "m1", "m2", "diff20"}
    assert row["seed"] == mich.REFIT_SEED_BASE
    for key in ("m1", "m2", "diff20"):
        assert np.isfinite(row[key])


def test_two_seeds_give_two_different_forests(halves, fixed_scores):
    """The CIs condition on one fitted model. A second seed must fit a
    genuinely different forest, so M1 and the 20% paired difference move."""
    train, _test = halves
    scores, X_test = fixed_scores
    row_a = mich.refit_once(train, X_test, scores, mich.REFIT_SEED_BASE)
    row_b = mich.refit_once(train, X_test, scores, mich.REFIT_SEED_BASE + 1)

    assert row_a["m1"] != row_b["m1"]
    assert row_a["diff20"] != row_b["diff20"]
    # same seed, same inputs -> the same refit (determinism, not fresh randomness each call)
    row_a_again = mich.refit_once(train, X_test, scores, mich.REFIT_SEED_BASE)
    assert row_a_again == row_a


def test_refit_once_m1_is_causal_forest_minus_likely_voter_rate(halves, fixed_scores):
    """M1's definition (addendum §5) must still hold inside a single refit."""
    train, _test = halves
    scores, X_test = fixed_scores
    X_train = mich.feature_matrix(train)
    t_train, y_train = mich.treated(train), mich.outcome(train)

    cf = mich.RANKER_CLASSES["causal_forest"](seed=mich.REFIT_SEED_BASE).fit(
        X_train, t_train, y_train)
    likely = mich.RANKER_CLASSES["likely_voter"](seed=mich.REFIT_SEED_BASE).fit(
        X_train, t_train, y_train)
    ones = np.ones(len(scores))

    order_cf = np.argsort(-cf.predict(X_test), kind="stable")
    order_likely = np.argsort(-likely.predict(X_test), kind="stable")
    from upl import boot
    rate_cf = boot.weighted_rate(None, scores[order_cf], ones, weight=mich.RATE_METHOD)
    rate_likely = boot.weighted_rate(None, scores[order_likely], ones, weight=mich.RATE_METHOD)

    row = mich.refit_once(train, X_test, scores, mich.REFIT_SEED_BASE)
    assert row["m1"] == pytest.approx(rate_cf - rate_likely)
    assert row["m2"] == pytest.approx(rate_cf)


# --------------------------------------------------------------------------------------
# refit: the full seeded loop, the cross-fit called exactly once, the summary spread
# --------------------------------------------------------------------------------------

def test_refit_calls_the_cross_fit_exactly_once(monkeypatch, halves, e_design, tmp_path):
    train, test = halves
    calls = []
    real = mich.crossfit_nuisance

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mich, "crossfit_nuisance", counting)
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    fx = mich.refit(seeds=3, out=tmp_path / "refit_smoke", e_design=e_design)

    assert len(calls) == 1
    assert fx["n_seeds"] == 3
    assert len(fx["per_seed"]) == 3


def test_refit_summary_matches_numpy_on_the_per_seed_values(monkeypatch, halves, e_design,
                                                             tmp_path):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    fx = mich.refit(seeds=4, out=tmp_path / "refit_smoke", e_design=e_design)

    for key in ("m1", "m2", "diff20"):
        values = np.asarray([row[key] for row in fx["per_seed"]], dtype=float)
        spread = fx["spread"][key]
        assert spread["mean"] == pytest.approx(float(values.mean()))
        assert spread["sd"] == pytest.approx(float(np.std(values, ddof=1)))
        assert spread["min"] == pytest.approx(float(values.min()))
        assert spread["max"] == pytest.approx(float(values.max()))


def test_refit_seeds_are_the_fp5_base_offset_by_index(monkeypatch, halves, e_design, tmp_path):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    fx = mich.refit(seeds=3, out=tmp_path / "refit_smoke", e_design=e_design)

    assert fx["seed_base"] == mich.REFIT_SEED_BASE == 20261401
    assert [row["seed"] for row in fx["per_seed"]] == [20261401, 20261402, 20261403]


def test_refit_is_points_only_no_bootstrap_keys(monkeypatch, halves, e_design, tmp_path):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    fx = mich.refit(seeds=2, out=tmp_path / "refit_smoke", e_design=e_design)

    for row in fx["per_seed"]:
        assert set(row) == {"seed", "m1", "m2", "diff20"}
        for key in ("m1", "m2", "diff20"):
            assert not isinstance(row[key], dict)  # no se/ci_lo/ci_hi anywhere in a row


def test_refit_rejects_fewer_than_two_seeds(monkeypatch, halves, e_design, tmp_path):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    with pytest.raises(ValueError, match="at least 2"):
        mich.refit(seeds=1, out=tmp_path / "refit_smoke", e_design=e_design)


def test_refit_requires_an_out_directory(monkeypatch, halves, e_design):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    with pytest.raises(ValueError, match="out"):
        mich.refit(seeds=2, out=None, e_design=e_design)


# --------------------------------------------------------------------------------------
# the written JSON, the fx_ metric names and the ledger-only-under-results/ rule
# --------------------------------------------------------------------------------------

def test_refit_writes_json_serialisable_output(monkeypatch, halves, e_design, tmp_path):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    out_dir = tmp_path / "refit_smoke"
    fx = mich.refit(seeds=2, out=out_dir, e_design=e_design)

    json_path = out_dir / mich.REFIT_JSON_NAME
    assert json_path.exists()
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    assert on_disk["n_seeds"] == fx["n_seeds"]
    json.dumps(fx)  # raises on a numpy scalar left in the payload


def test_refit_metrics_use_the_named_fx_metric_names(monkeypatch, halves, e_design, tmp_path):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    fx = mich.refit(seeds=2, out=tmp_path / "refit_smoke", e_design=e_design)
    metrics = fx["metrics"]

    required = {"fx_mich_refit_n_seeds"}
    for key in ("m1", "m2", "diff20"):
        for stat in ("mean", "sd", "min", "max"):
            required.add(f"fx_mich_refit_{key}_{stat}")
    assert set(metrics) == required
    for name, value in metrics.items():
        assert np.isfinite(value), name
    assert metrics["fx_mich_refit_n_seeds"] == 2.0


def test_refit_logs_nothing_when_out_is_not_under_results(monkeypatch, halves, e_design,
                                                           tmp_path):
    """Smoke runs under data/processed/ (or any tmp dir) must not touch the ledger."""
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)

    logged = []
    import upl.experiments as experiments
    monkeypatch.setattr(experiments, "log_run",
                        lambda *a, **kw: logged.append((a, kw)))

    mich.refit(seeds=2, out=tmp_path / "refit_smoke", e_design=e_design)
    assert logged == []


def test_refit_logs_under_results_dir(monkeypatch, halves, e_design, tmp_path):
    train, test = halves
    monkeypatch.setattr(mich, "_frame_and_split", lambda: (None, None))
    monkeypatch.setattr(mich, "load_training_half", lambda frame, split: train)
    monkeypatch.setattr(mich, "load_test_half", lambda repo_root, frame, split: test)
    monkeypatch.setattr(mich, "RESULTS_DIR", tmp_path / "results")

    logged = []
    import upl.experiments as experiments
    monkeypatch.setattr(experiments, "log_run",
                        lambda *a, **kw: logged.append((a, kw)))

    out_dir = tmp_path / "results" / "michigan"
    fx = mich.refit(seeds=2, out=out_dir, e_design=e_design)
    assert len(logged) == len(fx["metrics"])
    arms = {call[0][0] for call in logged}
    assert arms == {mich.ARM}


# --------------------------------------------------------------------------------------
# gate-first (the loader of the held-out half is never reached before the gate)
# --------------------------------------------------------------------------------------

def test_refit_calls_the_gate_first(monkeypatch, tmp_path):
    calls = []

    def boom(repo_root="."):
        calls.append(repo_root)
        raise mich.gate.GateClosed("shut")

    def never(*a, **kw):  # pragma: no cover - must not be reached
        raise AssertionError("the data was read before the gate was checked")

    monkeypatch.setattr(mich.gate, "require_michigan_preregistered", boom)
    monkeypatch.setattr(mich, "_frame_and_split", never)
    with pytest.raises(mich.gate.GateClosed):
        mich.refit(seeds=2, out=tmp_path / "out")
    assert calls == ["."]


# --------------------------------------------------------------------------------------
# CLI wiring
# --------------------------------------------------------------------------------------

def test_refit_cli_calls_refit_with_parsed_args(monkeypatch, capsys):
    calls = []

    def fake_refit(seeds, out, **kwargs):
        calls.append((seeds, out))
        return {
            "n_seeds": seeds, "seed_base": mich.REFIT_SEED_BASE, "per_seed": [],
            "spread": {k: {"mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0}
                       for k in ("m1", "m2", "diff20")},
            "metrics": {}, "label": mich.MICHIGAN_LICENCE_NOTE,
        }

    monkeypatch.setattr(mich, "refit", fake_refit)
    code = mich.main(["refit", "--seeds", "7", "--out", "results/michigan"])
    assert code == 0
    assert calls == [(7, "results/michigan")]
    assert "m1" in capsys.readouterr().out
