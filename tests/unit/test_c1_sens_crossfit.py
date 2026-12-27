"""The GroupKFold-by-feature-hash nuisance sensitivity (`upl.c1 sens-crossfit`).

The finding this covers: on the Criteo test half the AIPW ATE is
0.007496 while the raw difference in visit rates is 0.010430, about 14 standard errors apart,
and the cross-fitted mu1 averages 0.0485 on treated rows but 0.0444 on control rows. Two
candidate causes: own-arm leakage between duplicate feature vectors through the pre-registered
*ungrouped* 5-fold KFold, or real covariate imbalance between arms. The sensitivity re-runs the
nuisance cross-fit with folds grouped by the feature hash, so twins cannot sit in the fold their
own twin's model was fitted on, and reports both schemes side by side.

Every test here runs on synthetic data with *planted duplicate rows*: no Criteo column, no
gated half, no real model. The real run takes hours and is not part of the test suite.

Not part of the acceptance suite.
"""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from upl import aipw, c1, experiments, gate, rate

SEED = 7
N_ROWS = 400
GROUP_SIZE = 5           # five identical feature vectors per hash: the planted twins
N_GROUPS = N_ROWS // GROUP_SIZE
N_FEATURES = 12


# --------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------

def _scores_frame(seed=SEED):
    """A `c1_scores.parquet`-shaped frame: one fhash per planted group of twins."""
    rng = np.random.default_rng(seed)
    fhash = np.repeat(np.arange(N_GROUPS, dtype=np.uint64), GROUP_SIZE)
    t = (rng.random(N_ROWS) < 0.85).astype(np.int8)
    y = (rng.random(N_ROWS) < 0.04 + 0.02 * t).astype(np.int8)
    mu0 = rng.uniform(0.02, 0.05, N_ROWS)
    mu1 = rng.uniform(0.03, 0.07, N_ROWS)
    e = np.full(N_ROWS, 0.85)

    frame = pd.DataFrame({
        "row": np.arange(N_ROWS, dtype=np.int64),
        "fhash": fhash,
        "treatment": t,
        "visit": y,
        "mu0": mu0.astype(np.float32),
        "mu1": mu1.astype(np.float32),
        "e_hat_logistic": e.astype(np.float32),
        "aipw_logistic": aipw.aipw_scores(y, t, mu0, mu1, e),
    })
    for name in c1.SENS_RANKERS:
        frame[f"priority_{name}"] = rng.random(N_ROWS).astype(np.float32)
    return frame


@pytest.fixture
def frame():
    return _scores_frame()


@pytest.fixture
def gkf_arrays(frame):
    """A second, deliberately different nuisance pair standing in for the grouped cross-fit."""
    rng = np.random.default_rng(SEED + 1)
    mu0 = rng.uniform(0.02, 0.05, len(frame))
    mu1 = rng.uniform(0.03, 0.07, len(frame))
    scores = aipw.aipw_scores(frame["visit"].to_numpy(), frame["treatment"].to_numpy(),
                              mu0, mu1, frame["e_hat_logistic"].to_numpy(dtype=np.float64))
    return mu0, mu1, scores


@pytest.fixture
def world(tmp_path, monkeypatch, frame):
    """Everything `sens_crossfit` reaches for, pointed at a synthetic tmp-only world."""
    rng = np.random.default_rng(SEED + 2)
    X = rng.standard_normal((N_ROWS, N_FEATURES))
    X[:] = np.repeat(X[::GROUP_SIZE], GROUP_SIZE, axis=0)  # twins share their feature vector
    full = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEATURES)])

    # the two trees are kept apart, as in the repo: per-row artefacts under processed/,
    # publishable results under results/
    processed = tmp_path / "processed"
    results = tmp_path / "results"
    processed.mkdir()
    scores_path = processed / "c1_scores.parquet"
    frame.to_parquet(scores_path, index=False)

    monkeypatch.setattr(c1, "load_criteo", lambda cols: full[list(cols)])
    monkeypatch.setattr(c1, "PROCESSED_DIR", processed)
    monkeypatch.setattr(c1, "RESULTS_DIR", results)
    monkeypatch.setattr(c1, "SCORES_PATH", scores_path)
    monkeypatch.setattr(c1, "SENS_GKF_SCORES_PATH", processed / "c1_scores_gkf.parquet")
    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "experiments.csv")

    calls = []
    monkeypatch.setattr(gate, "require_preregistered", lambda root=".": calls.append(root))
    return {"tmp": tmp_path, "processed": processed, "results": results,
            "frame": frame, "gate_calls": calls}


# --------------------------------------------------------------------------------------
# the folds: no feature-hash group may be split
# --------------------------------------------------------------------------------------

def test_no_fhash_group_is_split_across_groupkfold_folds(frame):
    groups = frame["fhash"].to_numpy()
    fold_of = c1.grouped_folds(groups, folds=c1.N_FOLDS, seed=SEED)

    assert len(fold_of) == len(groups)
    assert set(np.unique(fold_of)) == set(range(c1.N_FOLDS)), "every fold is used"
    per_group = pd.DataFrame({"g": groups, "f": fold_of}).groupby("g")["f"].nunique()
    assert int(per_group.max()) == 1, "a feature-hash group sat in more than one fold"


def test_the_pre_registered_ungrouped_kfold_does_split_groups(frame):
    """The reason this sensitivity exists: the pre-registered fold scheme splits twins."""
    groups = frame["fhash"].to_numpy()
    fold_of = np.empty(len(groups), dtype=np.int16)
    kf = KFold(n_splits=c1.N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_fit, out_idx) in enumerate(kf.split(np.empty((len(groups), 0)))):
        fold_of[out_idx] = f
    per_group = pd.DataFrame({"g": groups, "f": fold_of}).groupby("g")["f"].nunique()
    assert int(per_group.max()) > 1, "the contrast this sensitivity measures would not exist"


def test_grouped_folds_are_reproducible_and_move_with_the_seed(frame):
    groups = frame["fhash"].to_numpy()
    a = c1.grouped_folds(groups, folds=c1.N_FOLDS, seed=SEED)
    b = c1.grouped_folds(groups, folds=c1.N_FOLDS, seed=SEED)
    c = c1.grouped_folds(groups, folds=c1.N_FOLDS, seed=SEED + 1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_the_grouped_cross_fit_never_fits_on_a_twin_of_a_row_it_predicts(monkeypatch, frame):
    """Direct leakage check: for every nuisance model, the rows it predicts share no
    feature-hash group with the rows it was fitted on."""
    groups = frame["fhash"].to_numpy()
    n = len(groups)
    rng = np.random.default_rng(SEED)
    # column 0 carries the row index, so a recorder can map features back to rows
    X = np.column_stack([np.arange(n, dtype=float), rng.standard_normal((n, 2))])

    recorders = []

    class _Recorder:
        def __init__(self, ids):
            self.fit_ids = set(int(i) for i in ids)
            self.predicted = []

        def proba1(self, Xp):
            self.predicted.append(set(int(i) for i in np.asarray(Xp)[:, 0]))
            return np.zeros(len(Xp))

    def fake_fit(Xf, yf, seed, sample_weight=None):
        rec = _Recorder(np.asarray(Xf)[:, 0])
        recorders.append(rec)
        return rec

    monkeypatch.setattr(c1.learners_mod, "fit_classifier", fake_fit)
    c1.crossfit_nuisance(X, frame["treatment"].to_numpy(), frame["visit"].to_numpy(),
                         folds=c1.N_FOLDS, seed=SEED, groups=groups)

    assert recorders, "the grouped cross-fit fitted no nuisance model at all"
    for rec in recorders:
        fit_groups = set(groups[sorted(rec.fit_ids)].tolist()) if rec.fit_ids else set()
        for predicted in rec.predicted:
            predicted_groups = set(groups[sorted(predicted)].tolist())
            assert not (fit_groups & predicted_groups), (
                "a nuisance model predicted a row whose twin was in its own fit")


def test_the_default_cross_fit_is_the_pre_registered_ungrouped_one(frame):
    """`groups=None` must stay byte-for-byte the pre-registered path (upl.sim.crossfit_nuisance)."""
    from upl import sim

    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((len(frame), 3))
    t = frame["treatment"].to_numpy()
    y = frame["visit"].to_numpy()
    mine = c1.crossfit_nuisance(X, t, y, folds=c1.N_FOLDS, seed=SEED)
    theirs = sim.crossfit_nuisance(X, t, y, folds=c1.N_FOLDS, seed=SEED)
    assert np.array_equal(mine[0], theirs[0])
    assert np.array_equal(mine[1], theirs[1])


# --------------------------------------------------------------------------------------
# the side-by-side summary
# --------------------------------------------------------------------------------------

ARM_KEYS = ("ate_aipw", "mu1_treated", "mu1_control", "mu0_treated", "mu0_control",
            "delta_exp")


def test_the_summary_has_every_key_the_interface_lists(frame, gkf_arrays):
    mu0_g, mu1_g, scores_g = gkf_arrays
    res = c1.sens_summary(frame, mu0_g, mu1_g, scores_g, B=5, seed=SEED)

    assert set(res["arms"]) == {"kf", "gkf"}
    for name, armres in res["arms"].items():
        for key in ARM_KEYS:
            assert key in armres, f"{name} arm is missing {key}"
        for pid in ("p1", "p2", "p3"):
            assert pid in armres["delta_exp"], f"{name} arm is missing {pid}"
            assert {"estimate", "se"} <= set(armres["delta_exp"][pid])
    assert {"estimate", "se"} <= set(res["raw_difference"])
    assert res["label"] == c1.POST_HOC
    assert set(("p1", "p2", "p3")) <= set(res["gkf_minus_kf"])


def test_per_arm_mu_means_are_computed_on_the_right_rows(frame, gkf_arrays):
    mu0_g, mu1_g, scores_g = gkf_arrays
    res = c1.sens_summary(frame, mu0_g, mu1_g, scores_g, B=5, seed=SEED)

    t = frame["treatment"].to_numpy() == 1
    for name, (mu0, mu1, scores) in {
        "kf": (frame["mu0"].to_numpy(dtype=np.float64), frame["mu1"].to_numpy(dtype=np.float64),
               frame["aipw_logistic"].to_numpy(dtype=np.float64)),
        "gkf": (mu0_g, mu1_g, scores_g),
    }.items():
        armres = res["arms"][name]
        assert armres["mu1_treated"] == pytest.approx(float(mu1[t].mean()))
        assert armres["mu1_control"] == pytest.approx(float(mu1[~t].mean()))
        assert armres["mu0_treated"] == pytest.approx(float(mu0[t].mean()))
        assert armres["mu0_control"] == pytest.approx(float(mu0[~t].mean()))
        assert armres["ate_aipw"] == pytest.approx(float(scores.mean()))
        # the arms must not be swapped: treated-row means come from treated rows only
        assert armres["mu1_treated"] != pytest.approx(float(mu1.mean()))


def test_the_raw_difference_is_the_difference_in_observed_visit_rates(frame, gkf_arrays):
    mu0_g, mu1_g, scores_g = gkf_arrays
    res = c1.sens_summary(frame, mu0_g, mu1_g, scores_g, B=5, seed=SEED)

    t = frame["treatment"].to_numpy() == 1
    y = frame["visit"].to_numpy(dtype=np.float64)
    expected = float(y[t].mean() - y[~t].mean())
    assert res["raw_difference"]["estimate"] == pytest.approx(expected)
    se = np.sqrt(y[t].var(ddof=1) / t.sum() + y[~t].var(ddof=1) / (~t).sum())
    assert res["raw_difference"]["se"] == pytest.approx(float(se), rel=1e-6)


def test_delta_exp_points_equal_the_rate_qini_differences(frame, gkf_arrays):
    mu0_g, mu1_g, scores_g = gkf_arrays
    res = c1.sens_summary(frame, mu0_g, mu1_g, scores_g, B=5, seed=SEED)

    for name, scores in {"kf": frame["aipw_logistic"].to_numpy(dtype=np.float64),
                         "gkf": scores_g}.items():
        rates = {r: rate.rate(frame[f"priority_{r}"].to_numpy(), scores, method="qini")
                 for r in c1.SENS_RANKERS}
        for pid, learner in c1.SENS_FAMILY:
            expected = rates[learner] - rates["exposure"]
            got = res["arms"][name]["delta_exp"][pid]["estimate"]
            assert got == pytest.approx(expected, rel=1e-9, abs=1e-12)
            assert res["arms"][name]["rate_qini"][learner] == pytest.approx(rates[learner])


def test_the_two_schemes_are_paired_on_the_same_resamples(frame, gkf_arrays):
    """gkf_minus_kf is a paired difference of the two schemes' own point estimates."""
    mu0_g, mu1_g, scores_g = gkf_arrays
    res = c1.sens_summary(frame, mu0_g, mu1_g, scores_g, B=6, seed=SEED)
    for pid, _learner in c1.SENS_FAMILY:
        gkf = res["arms"]["gkf"]["delta_exp"][pid]["estimate"]
        kf = res["arms"]["kf"]["delta_exp"][pid]["estimate"]
        assert res["gkf_minus_kf"][pid]["estimate"] == pytest.approx(gkf - kf)
        assert res["gkf_minus_kf"][pid]["se"] > 0


def test_the_summary_carries_no_identifying_key_and_is_json_serialisable(frame, gkf_arrays):
    mu0_g, mu1_g, scores_g = gkf_arrays
    res = c1.sens_summary(frame, mu0_g, mu1_g, scores_g, B=5, seed=SEED)
    text = json.dumps(res)  # raises on numpy scalars or arrays

    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for v in node:
                yield from keys(v)

    assert not ({"fhash", "cluster", "hh_id", "row"} & set(keys(res)))
    assert "priority_" not in text


def test_a_bootstrap_needs_at_least_two_resamples(frame, gkf_arrays):
    mu0_g, mu1_g, scores_g = gkf_arrays
    with pytest.raises(ValueError):
        c1.sens_summary(frame, mu0_g, mu1_g, scores_g, B=1, seed=SEED)


# --------------------------------------------------------------------------------------
# the command: gate first, paths, logging
# --------------------------------------------------------------------------------------

def test_sens_crossfit_calls_the_gate_before_it_reads_anything(tmp_path, monkeypatch):
    def shut(root="."):
        raise gate.GateClosed("shut")

    monkeypatch.setattr(gate, "require_preregistered", shut)
    monkeypatch.setattr(c1, "_load_sens_frame",
                        lambda *a, **k: pytest.fail("read the scores with the gate shut"))
    monkeypatch.setattr(c1, "load_criteo",
                        lambda cols: pytest.fail("read Criteo with the gate shut"))
    with pytest.raises(gate.GateClosed):
        c1.sens_crossfit(B=5, out=tmp_path / "x.json", limit=10)


def test_a_limit_run_refuses_an_out_path_outside_data_processed(world, monkeypatch):
    monkeypatch.setattr(c1, "_load_sens_frame",
                        lambda *a, **k: pytest.fail("read the scores before checking --out"))
    with pytest.raises(ValueError):
        c1.sens_crossfit(B=5, out=world["results"] / "sens_crossfit.json", limit=10)


def test_a_limit_run_writes_its_json_and_logs_nothing(world):
    out = world["processed"] / "c1_gkf_smoke.json"
    res = c1.sens_crossfit(B=5, out=out, limit=200)

    assert out.exists()
    assert res["n_rows"] == 200
    assert res["limit"] == 200
    assert world["gate_calls"], "the gate was never called"
    assert not (world["tmp"] / "experiments.csv").exists(), "a limit run must log nothing"
    # the real per-row artefact is never overwritten by a smoke run
    assert not (world["processed"] / "c1_scores_gkf.parquet").exists()
    assert (world["processed"] / "c1_gkf_smoke_scores.parquet").exists()


def test_a_full_run_writes_the_gkf_parquet_and_logs_every_fx_metric(world):
    out = world["results"] / "sens_crossfit.json"
    res = c1.sens_crossfit(B=5, out=out)

    assert out.exists()
    assert res["limit"] is None
    assert (world["processed"] / "c1_scores_gkf.parquet").exists()
    logged = pd.read_csv(world["tmp"] / "experiments.csv")
    assert set(res["metrics"]) <= set(logged["metric"])
    assert all(m.startswith("fx_") for m in res["metrics"]), "post hoc rows are fx_ rows"


def test_the_metric_names_are_the_ones_the_interface_fixes(world):
    res = c1.sens_crossfit(B=5, out=world["processed"] / "smoke.json", limit=200)
    expected = {"fx_c1_raw_diff", "fx_c1_raw_diff_se"}
    for scheme in ("kf", "gkf"):
        expected |= {f"fx_c1_{scheme}_ate_aipw",
                     f"fx_c1_{scheme}_mu1_treated", f"fx_c1_{scheme}_mu1_control",
                     f"fx_c1_{scheme}_mu0_treated", f"fx_c1_{scheme}_mu0_control"}
        for pid in ("p1", "p2", "p3"):
            expected |= {f"fx_c1_{scheme}_{pid}_delta_exp", f"fx_c1_{scheme}_{pid}_delta_exp_se"}
    assert expected <= set(res["metrics"])


def test_the_gkf_scores_parquet_has_the_grouped_nuisance_and_no_feature_vector(world):
    c1.sens_crossfit(B=5, out=world["results"] / "sens_crossfit.json")
    written = pd.read_parquet(world["processed"] / "c1_scores_gkf.parquet")

    assert len(written) == N_ROWS
    assert set(written.columns) == set(c1.SENS_GKF_COLUMNS)
    assert not any(c.startswith("f") and c[1:].isdigit() for c in written.columns)
    # the grouped cross-fit is its own fit, not a copy of the pre-registered one
    assert not np.allclose(written["mu1"].to_numpy(), world["frame"]["mu1"].to_numpy())


def test_the_cli_parses_limit_and_B(monkeypatch, capsys):
    seen = {}

    def fake(B, out, limit=None, seed=c1.SEED, repo_root="."):
        seen.update({"B": B, "out": str(out), "limit": limit})
        return {"n_rows": 1, "n_clusters": 1, "limit": limit, "arms": {}, "metrics": {},
                "raw_difference": {"estimate": 0.0, "se": 1.0}, "gkf_minus_kf": {}}

    monkeypatch.setattr(c1, "sens_crossfit", fake)
    assert c1.main(["sens-crossfit", "--limit", "200000", "--B", "5",
                    "--out", "data/processed/c1_gkf_smoke.json"]) == 0
    assert seen == {"B": 5, "out": "data/processed/c1_gkf_smoke.json", "limit": 200000}
