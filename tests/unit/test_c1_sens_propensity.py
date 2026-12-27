"""The flexible-propensity sensitivity (`upl.c1 sens-propensity`).

The finding this covers: the pre-registered propensity is an L2-logistic model
whose clipped e-hat spans only 0.846-0.875, so P10 compared two nearly identical flat
propensities and could not show that the result is independent of the propensity version. A
flexible LightGBM classifier of treatment on the features has AUC 0.510, a top-decile treated
share of 0.869 against about 0.846 elsewhere, and an upper tail near 0.99: assignment is more
uneven than the logistic model can express. This sensitivity cross-fits that flexible
propensity (2 folds, grouped by the feature hash, clipped to [0.01, 0.99]) and reports the AUC,
the decile split, IPW with no outcome model, AIPW against the primary mu0/mu1, and P1-P3
Delta_exp beside the pre-registered logistic version.

Every test here runs on synthetic data with a **planted** propensity: no Criteo column, no gated
half, no real model except the LightGBM the command itself fits on a few hundred synthetic rows.
The real run takes hours and is not part of the test suite.

Not part of the acceptance suite.
"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

from upl import aipw, c1, experiments, gate, rate

SEED = 11
GROUP_SIZE = 5            # five identical feature vectors per hash: the planted twins
N_GROUPS = 400
N_ROWS = N_GROUPS * GROUP_SIZE
N_FEATURES = 12


# --------------------------------------------------------------------------------------
# fixtures: a world where treatment really does depend on the features
# --------------------------------------------------------------------------------------

def _expit(z):
    return 1.0 / (1.0 + np.exp(-z))


def _normal_cdf(z):
    return ndtr(np.asarray(z, dtype=np.float64))


def _world_data(seed=SEED, n_groups=N_GROUPS, group_size=GROUP_SIZE):
    """Features, a planted propensity, treatment, outcomes and a `c1_scores.parquet` frame.

    Twins (rows sharing a feature hash) share their whole feature vector, so the planted
    propensity is constant within a group while the realised treatment is not: exactly the
    structure that makes a grouped cross-fit a different thing from an ungrouped one.
    """
    n = n_groups * group_size
    rng = np.random.default_rng(seed)
    X = np.repeat(rng.standard_normal((n_groups, N_FEATURES)), group_size, axis=0)
    fhash = np.repeat(np.arange(n_groups, dtype=np.uint64), group_size)

    # planted: assignment leans on f0 and f1, so a flexible classifier can find it and the
    # flat logistic e-hat (0.85 everywhere, below) cannot.
    e_true = _expit(1.5 * X[:, 0] + 0.8 * X[:, 1] + 1.9)
    t = (rng.random(n) < e_true).astype(np.int8)
    p0 = np.clip(0.04 + 0.03 * X[:, 0], 0.005, 0.5)       # outcome leans on f0 as well
    y = (rng.random(n) < p0 + 0.02 * t).astype(np.int8)

    mu0 = np.clip(p0, 0.005, 0.5)
    mu1 = mu0 + 0.02
    e_log = np.full(n, 0.85)                               # stands in for the flat logistic e-hat

    frame = pd.DataFrame({
        "row": np.arange(n, dtype=np.int64),
        "fhash": fhash,
        "treatment": t,
        "visit": y,
        "mu0": mu0.astype(np.float32),
        "mu1": mu1.astype(np.float32),
        "e_hat_logistic": e_log.astype(np.float32),
        "aipw_logistic": aipw.aipw_scores(y, t, mu0, mu1, e_log),
    })
    for name in c1.SENS_RANKERS:
        frame[f"priority_{name}"] = rng.random(n).astype(np.float32)
    features = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEATURES)])
    return features, frame, e_true


@pytest.fixture
def world_data():
    return _world_data()


@pytest.fixture
def frame(world_data):
    return world_data[1]


@pytest.fixture
def e_flex(frame):
    """A second, deliberately different propensity standing in for the cross-fitted one."""
    rng = np.random.default_rng(SEED + 1)
    return rng.uniform(0.55, 0.98, len(frame))


@pytest.fixture
def world(tmp_path, monkeypatch, world_data):
    """Everything `sens_propensity` reaches for, pointed at a synthetic tmp-only world."""
    features, frame, _e_true = world_data

    processed = tmp_path / "processed"
    results = tmp_path / "results"
    processed.mkdir()
    scores_path = processed / "c1_scores.parquet"
    frame.to_parquet(scores_path, index=False)

    monkeypatch.setattr(c1, "load_criteo", lambda cols: features[list(cols)])
    monkeypatch.setattr(c1, "PROCESSED_DIR", processed)
    monkeypatch.setattr(c1, "RESULTS_DIR", results)
    monkeypatch.setattr(c1, "SCORES_PATH", scores_path)
    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "experiments.csv")

    calls = []
    monkeypatch.setattr(gate, "require_preregistered", lambda root=".": calls.append(root))
    return {"tmp": tmp_path, "processed": processed, "results": results,
            "frame": frame, "gate_calls": calls}


# --------------------------------------------------------------------------------------
# the folds: two of them, grouped by the feature hash
# --------------------------------------------------------------------------------------

def test_the_propensity_cross_fit_uses_two_folds_grouped_by_fhash(frame):
    assert c1.FLEXPS_FOLDS == 2, "a 2-fold cross-fit was fixed in advance for this propensity"
    groups = frame["fhash"].to_numpy()
    fold_of = c1.grouped_folds(groups, folds=c1.FLEXPS_FOLDS, seed=SEED)

    assert set(np.unique(fold_of)) == {0, 1}
    per_group = pd.DataFrame({"g": groups, "f": fold_of}).groupby("g")["f"].nunique()
    assert int(per_group.max()) == 1, "a feature-hash group sat in more than one fold"


def test_the_cross_fitted_propensity_never_fits_on_a_twin_of_a_row_it_predicts(monkeypatch, frame):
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
            return np.full(len(Xp), 0.5)

    def fake_fit(Xf, yf, seed, sample_weight=None):
        rec = _Recorder(np.asarray(Xf)[:, 0])
        recorders.append(rec)
        return rec

    monkeypatch.setattr(c1.learners_mod, "fit_classifier", fake_fit)
    c1.crossfit_propensity(X, frame["treatment"].to_numpy(), groups,
                           folds=c1.FLEXPS_FOLDS, seed=SEED)

    assert len(recorders) == c1.FLEXPS_FOLDS, "one propensity model per fold"
    for rec in recorders:
        fit_groups = set(groups[sorted(rec.fit_ids)].tolist())
        for predicted in rec.predicted:
            predicted_groups = set(groups[sorted(predicted)].tolist())
            assert not (fit_groups & predicted_groups), (
                "a propensity model predicted a row whose twin was in its own fit")


def test_the_cross_fitted_propensity_covers_every_row_exactly_once(world_data):
    features, frame, _e = world_data
    X = features.to_numpy()
    e = c1.crossfit_propensity(X, frame["treatment"].to_numpy(), frame["fhash"].to_numpy(),
                               folds=c1.FLEXPS_FOLDS, seed=SEED)
    assert e.shape == (len(frame),)
    assert np.isfinite(e).all()
    assert ((e >= 0.0) & (e <= 1.0)).all(), "a propensity must be a probability"


def test_the_fitted_propensity_finds_the_planted_assignment_rule(world_data):
    """If this fails the command is not actually learning T ~ X: the whole sensitivity is moot."""
    features, frame, _e = world_data
    e = c1.crossfit_propensity(features.to_numpy(), frame["treatment"].to_numpy(),
                               frame["fhash"].to_numpy(), folds=c1.FLEXPS_FOLDS, seed=SEED)
    auc = roc_auc_score(frame["treatment"].to_numpy(), e)
    assert auc > 0.6, f"out-of-fold AUC {auc:.3f} on a planted rule: nothing was learnt"


# --------------------------------------------------------------------------------------
# clipping
# --------------------------------------------------------------------------------------

def test_the_propensity_is_clipped_to_the_interval(frame):
    assert c1.FLEXPS_CLIP == (0.01, 0.99)
    n = len(frame)
    extreme = np.full(n, 0.5)
    extreme[: n // 4] = 0.0          # would divide by zero in the treated IPW term
    extreme[-(n // 4):] = 1.0        # ... and in the control term

    res = c1.sens_propensity_summary(frame, extreme, B=2, seed=SEED)
    block = res["propensity"]["flexps"]

    assert block["e_clipped_min"] == pytest.approx(0.01)
    assert block["e_clipped_max"] == pytest.approx(0.99)
    assert block["e_min"] == pytest.approx(0.0), "the raw range is reported as it is"
    assert block["e_max"] == pytest.approx(1.0)
    assert block["clipped_share"] == pytest.approx(0.5, abs=0.01)
    for value in res["estimators"]["flexps"].values():
        assert np.isfinite(value), "clipping is what keeps the estimators finite"


# --------------------------------------------------------------------------------------
# IPW with no outcome model recovers the planted effect
# --------------------------------------------------------------------------------------

def test_ipw_with_no_outcome_model_recovers_the_planted_effect():
    """A big synthetic trial with a known, strongly varying propensity and a constant effect.

    The raw difference in means is badly biased by the planted confounding; IPW at the true
    propensity, with no outcome model at all, recovers the planted 0.02.
    """
    n_groups, group_size = 60_000, 2
    n = n_groups * group_size
    rng = np.random.default_rng(SEED + 5)
    x = np.repeat(rng.standard_normal(n_groups), group_size)
    # e rises with x and stays inside the clip bounds, so IPW at this propensity is exactly
    # unbiased and no weight exceeds 1/0.3: the test measures the estimator, not the clipping.
    e_true = 0.3 + 0.5 * _normal_cdf(x)
    t = (rng.random(n) < e_true).astype(np.int8)
    p0 = np.clip(0.25 + 0.15 * x, 0.02, 0.9)          # outcome rises with x, as e does
    tau = 0.02
    y = (rng.random(n) < p0 + tau * t).astype(np.int8)

    frame = pd.DataFrame({
        "row": np.arange(n, dtype=np.int64),
        "fhash": np.repeat(np.arange(n_groups, dtype=np.uint64), group_size),
        "treatment": t,
        "visit": y,
        "mu0": np.zeros(n, dtype=np.float32),
        "mu1": np.zeros(n, dtype=np.float32),
        "e_hat_logistic": np.full(n, 0.7, dtype=np.float32),
        "aipw_logistic": aipw.aipw_scores(y, t, np.zeros(n), np.zeros(n), np.full(n, 0.7)),
    })
    for name in c1.SENS_RANKERS:
        frame[f"priority_{name}"] = rng.random(n).astype(np.float32)

    res = c1.sens_propensity_summary(frame, e_true, B=2, seed=SEED)

    ipw = res["estimators"]["flexps"]["ipw_ate"]
    raw = res["raw_difference"]["estimate"]
    assert ipw == pytest.approx(tau, abs=0.01), f"IPW at the true propensity gave {ipw:+.4f}"
    assert abs(raw - tau) > 0.05, (
        f"the planted confounding did not bite (raw {raw:+.4f}): the test proves nothing")
    # the self-normalised variant is reported beside it and agrees here
    assert res["estimators"]["flexps"]["ipw_ate_hajek"] == pytest.approx(tau, abs=0.01)


def test_the_ipw_estimator_is_the_horvitz_thompson_difference(frame, e_flex):
    res = c1.sens_propensity_summary(frame, e_flex, B=2, seed=SEED)
    t = frame["treatment"].to_numpy().astype(float)
    y = frame["visit"].to_numpy().astype(float)
    e = np.clip(e_flex, *c1.FLEXPS_CLIP)
    expected = float(np.mean(t * y / e) - np.mean((1 - t) * y / (1 - e)))
    assert res["estimators"]["flexps"]["ipw_ate"] == pytest.approx(expected, rel=1e-12)


def test_the_aipw_line_reuses_the_primary_outcome_models(frame, e_flex):
    res = c1.sens_propensity_summary(frame, e_flex, B=2, seed=SEED)
    expected = float(aipw.aipw_scores(frame["visit"].to_numpy(), frame["treatment"].to_numpy(),
                                     frame["mu0"].to_numpy(dtype=np.float64),
                                     frame["mu1"].to_numpy(dtype=np.float64),
                                     np.clip(e_flex, *c1.FLEXPS_CLIP)).mean())
    assert res["estimators"]["flexps"]["aipw_ate"] == pytest.approx(expected, rel=1e-12)
    # and the pre-registered arm's AIPW is the column score already in the parquet
    assert res["estimators"]["logistic"]["aipw_ate"] == pytest.approx(
        float(frame["aipw_logistic"].mean()), rel=1e-12)


# --------------------------------------------------------------------------------------
# the decile split and the AUC, computed on the cross-fitted e
# --------------------------------------------------------------------------------------

def test_the_top_decile_share_is_computed_on_the_cross_fitted_e(frame):
    """A planted e that puts the most-treated rows on top: the shares are then exact."""
    n = len(frame)
    t = frame["treatment"].to_numpy()
    order_by_treated = np.argsort(-t, kind="stable")      # treated rows first
    planted = np.empty(n)
    planted[order_by_treated] = np.linspace(0.9, 0.2, n)  # e decreasing in that order

    res = c1.sens_propensity_summary(frame, planted, B=2, seed=SEED)
    block = res["propensity"]["flexps"]

    n_top = n // 10
    top = order_by_treated[:n_top]
    rest = order_by_treated[n_top:]
    assert block["top_decile_rows"] == n_top
    assert block["top_decile_treated_share"] == pytest.approx(float(t[top].mean()))
    assert block["rest_treated_share"] == pytest.approx(float(t[rest].mean()))
    assert block["top_decile_treated_share"] == pytest.approx(1.0), "planted: all treated on top"
    assert block["top_decile_minus_rest"] == pytest.approx(
        block["top_decile_treated_share"] - block["rest_treated_share"])


def test_the_flat_logistic_e_hat_has_no_decile_signal(frame, e_flex):
    """The finding itself: a flat propensity cannot show uneven assignment."""
    res = c1.sens_propensity_summary(frame, e_flex, B=2, seed=SEED)
    logistic = res["propensity"]["logistic"]
    assert logistic["e_max"] - logistic["e_min"] == pytest.approx(0.0, abs=1e-9)
    assert logistic["auc"] == pytest.approx(0.5)


def test_the_auc_is_sklearns_auc_of_the_cross_fitted_scores(frame, e_flex):
    res = c1.sens_propensity_summary(frame, e_flex, B=2, seed=SEED)
    expected = float(roc_auc_score(frame["treatment"].to_numpy(), e_flex))
    assert res["propensity"]["flexps"]["auc"] == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------------------------------------
# the side-by-side summary
# --------------------------------------------------------------------------------------

def test_the_summary_reports_both_propensity_versions_side_by_side(frame, e_flex):
    res = c1.sens_propensity_summary(frame, e_flex, B=3, seed=SEED)

    assert set(res["propensity"]) == {"logistic", "flexps"}
    assert set(res["estimators"]) == {"logistic", "flexps"}
    assert set(res["arms"]) == {"logistic", "flexps"}
    for name, block in res["propensity"].items():
        for key in ("auc", "e_min", "e_max", "top_decile_treated_share", "rest_treated_share"):
            assert key in block, f"{name} is missing {key}"
    for name, block in res["estimators"].items():
        assert {"ipw_ate", "aipw_ate"} <= set(block), f"{name} is missing an estimator"
    for name, block in res["arms"].items():
        for pid in ("p1", "p2", "p3"):
            assert {"estimate", "se"} <= set(block["delta_exp"][pid]), f"{name} {pid}"
    assert set(("p1", "p2", "p3")) <= set(res["flexps_minus_logistic"])
    assert res["label"] == c1.POST_HOC


def test_delta_exp_points_equal_the_rate_qini_differences(frame, e_flex):
    res = c1.sens_propensity_summary(frame, e_flex, B=3, seed=SEED)
    flex_scores = aipw.aipw_scores(frame["visit"].to_numpy(), frame["treatment"].to_numpy(),
                                   frame["mu0"].to_numpy(dtype=np.float64),
                                   frame["mu1"].to_numpy(dtype=np.float64),
                                   np.clip(e_flex, *c1.FLEXPS_CLIP))
    for name, scores in {"logistic": frame["aipw_logistic"].to_numpy(dtype=np.float64),
                         "flexps": flex_scores}.items():
        rates = {r: rate.rate(frame[f"priority_{r}"].to_numpy(), scores, method="qini")
                 for r in c1.SENS_RANKERS}
        for pid, learner in c1.SENS_FAMILY:
            got = res["arms"][name]["delta_exp"][pid]["estimate"]
            assert got == pytest.approx(rates[learner] - rates["exposure"], rel=1e-9, abs=1e-12)
            assert res["arms"][name]["rate_qini"][learner] == pytest.approx(rates[learner])


def test_the_two_propensities_are_paired_on_the_same_resamples(frame, e_flex):
    res = c1.sens_propensity_summary(frame, e_flex, B=4, seed=SEED)
    for pid, _learner in c1.SENS_FAMILY:
        flex = res["arms"]["flexps"]["delta_exp"][pid]["estimate"]
        log = res["arms"]["logistic"]["delta_exp"][pid]["estimate"]
        assert res["flexps_minus_logistic"][pid]["estimate"] == pytest.approx(flex - log)
        assert res["flexps_minus_logistic"][pid]["se"] > 0


def test_a_bootstrap_needs_at_least_two_resamples(frame, e_flex):
    with pytest.raises(ValueError):
        c1.sens_propensity_summary(frame, e_flex, B=1, seed=SEED)


def test_no_per_row_value_is_in_the_output_json(frame, e_flex):
    res = c1.sens_propensity_summary(frame, e_flex, B=3, seed=SEED)
    text = json.dumps(res)  # raises on numpy scalars or arrays

    def walk(node, where=""):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k, v, f"{where}.{k}"
                yield from walk(v, f"{where}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                yield None, v, f"{where}[{i}]"
                yield from walk(v, f"{where}[{i}]")

    assert len(frame) > 20, "the per-row check needs more rows than any legitimate list"
    for key, value, where in walk(res):
        assert key not in ("fhash", "cluster", "hh_id", "row"), f"identifier at {where}"
        if isinstance(value, list):
            assert len(value) <= 4, f"a per-row vector leaked at {where} ({len(value)} items)"
    assert "priority_" not in text


# --------------------------------------------------------------------------------------
# the command: gate first, paths, logging
# --------------------------------------------------------------------------------------

def test_sens_propensity_calls_the_gate_before_it_reads_anything(tmp_path, monkeypatch):
    def shut(root="."):
        raise gate.GateClosed("shut")

    monkeypatch.setattr(gate, "require_preregistered", shut)
    monkeypatch.setattr(c1, "_load_sens_frame",
                        lambda *a, **k: pytest.fail("read the scores with the gate shut"))
    monkeypatch.setattr(c1, "load_criteo",
                        lambda cols: pytest.fail("read Criteo with the gate shut"))
    with pytest.raises(gate.GateClosed):
        c1.sens_propensity(B=5, out=tmp_path / "x.json", limit=10)


def test_a_limit_run_refuses_an_out_path_outside_data_processed(world, monkeypatch):
    monkeypatch.setattr(c1, "_load_sens_frame",
                        lambda *a, **k: pytest.fail("read the scores before checking --out"))
    with pytest.raises(ValueError):
        c1.sens_propensity(B=5, out=world["results"] / "sens_propensity.json", limit=10)


def test_a_limit_run_writes_its_json_and_logs_nothing(world):
    out = world["processed"] / "c1_flexps_smoke.json"
    res = c1.sens_propensity(B=3, out=out, limit=400)

    assert out.exists()
    assert res["n_rows"] == 400
    assert res["limit"] == 400
    assert world["gate_calls"], "the gate was never called"
    assert not (world["tmp"] / "experiments.csv").exists(), "a limit run must log nothing"


def test_a_full_run_logs_every_fx_metric(world):
    out = world["results"] / "sens_propensity.json"
    res = c1.sens_propensity(B=3, out=out)

    assert out.exists()
    assert res["limit"] is None
    logged = pd.read_csv(world["tmp"] / "experiments.csv")
    assert set(res["metrics"]) <= set(logged["metric"])
    assert all(m.startswith("fx_") for m in res["metrics"]), "post hoc rows are fx_ rows"


def test_the_metric_names_are_the_ones_the_interface_fixes(world):
    res = c1.sens_propensity(B=3, out=world["processed"] / "smoke.json", limit=400)
    expected = {
        "fx_c1_flexps_auc",
        "fx_c1_flexps_top_decile_treated_share",
        "fx_c1_flexps_rest_treated_share",
        "fx_c1_flexps_e_min",
        "fx_c1_flexps_e_max",
        "fx_c1_flexps_ipw_ate",
        "fx_c1_flexps_aipw_ate",
    }
    for pid in ("p1", "p2", "p3"):
        expected |= {f"fx_c1_flexps_{pid}_delta_exp", f"fx_c1_flexps_{pid}_delta_exp_se"}
    assert expected <= set(res["metrics"])


def test_the_cli_parses_limit_and_B(monkeypatch):
    seen = {}

    def fake(B, out, limit=None, seed=c1.SEED, repo_root="."):
        seen.update({"B": B, "out": str(out), "limit": limit})
        return {"n_rows": 1, "n_clusters": 1, "limit": limit, "arms": {}, "metrics": {},
                "propensity": {}, "estimators": {}, "flexps_minus_logistic": {},
                "raw_difference": {"estimate": 0.0, "se": 1.0}}

    monkeypatch.setattr(c1, "sens_propensity", fake)
    assert c1.main(["sens-propensity", "--limit", "200000", "--B", "5",
                    "--out", "data/processed/c1_flexps_smoke.json"]) == 0
    assert seen == {"B": 5, "out": "data/processed/c1_flexps_smoke.json", "limit": 200000}
