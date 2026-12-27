"""Seeded refits and the centred forest (`upl.c1 refit`).

Two post hoc checks, one command.

* **Centred forest**: the pre-registered "grf" learner is econml's raw `CausalForest`, which
  does not residualise Y and T the way R's grf does. An earlier one-off centred check moved
  Delta_exp from -0.001068 to -0.00099, i.e. local centering narrows the gap to the exposure
  ranker by about 7% and does not close it. `refit --variant centred` reproduces that check in
  the repo with `CausalForestDML` (LightGBM nuisances, 5-fold, discrete treatment).
* **Seeded refits**: every pre-registered CI conditions on ONE fitted model per learner. One
  extra refit moved Delta_exp by about 2.4 bootstrap SEs and the two forests' rankings agreed
  only at Spearman 0.25. `refit --variant plain` refits on five fresh seeded 1M-row training
  samples and reports the spread.

Both are POST HOC: the fixed test-half AIPW scores are never recomputed, no pre-registered
number is touched, and everything new is logged under `fx_` names.

Every test here runs on synthetic data: no Criteo column, no gated half, no real propensity
model. The real runs take hours and are not part of the test suite.

Not part of the acceptance suite.
"""
import json
import weakref

import numpy as np
import pandas as pd
import pytest

from upl import aipw, c1, experiments, gate, rate

SEED = 11
N_TRAIN = 500
N_TEST = 300
N_ALL = N_TRAIN + N_TEST
N_FEATURES = 12
GROUP_SIZE = 2  # two rows per feature-hash cluster, so the bootstrap has real clusters


# --------------------------------------------------------------------------------------
# fixtures: a tiny stand-in for the whole Criteo world
# --------------------------------------------------------------------------------------

def _full_frame(seed=SEED) -> pd.DataFrame:
    """A `criteo-uplift-v2.1.parquet`-shaped frame: f0..f11 plus the three fit columns."""
    rng = np.random.default_rng(seed)
    data = {f"f{i}": rng.standard_normal(N_ALL) for i in range(N_FEATURES)}
    t = (rng.random(N_ALL) < 0.85).astype(np.int8)
    data["treatment"] = t
    data["exposure"] = (t * (rng.random(N_ALL) < 0.3)).astype(np.int8)
    data["visit"] = (rng.random(N_ALL) < 0.04 + 0.02 * t).astype(np.int8)
    return pd.DataFrame(data)


def _split_frame() -> pd.DataFrame:
    """row / fhash / is_test, in the shape `upl.split criteo` writes."""
    return pd.DataFrame({
        "row": np.arange(N_ALL, dtype=np.int64),
        "fhash": (np.arange(N_ALL, dtype=np.uint64) // GROUP_SIZE),
        "is_test": np.arange(N_ALL) >= N_TRAIN,
    })


def _scores_frame(full: pd.DataFrame, seed=SEED) -> pd.DataFrame:
    """A `c1_scores.parquet`-shaped frame for the test half only."""
    rng = np.random.default_rng(seed + 1)
    rows = np.arange(N_TRAIN, N_ALL, dtype=np.int64)
    t = full["treatment"].to_numpy()[rows]
    y = full["visit"].to_numpy()[rows]
    mu0 = rng.uniform(0.02, 0.05, N_TEST)
    mu1 = rng.uniform(0.03, 0.07, N_TEST)
    e = np.full(N_TEST, 0.85)

    frame = pd.DataFrame({
        "row": rows,
        "fhash": (rows.astype(np.uint64) // GROUP_SIZE),
        "treatment": t,
        "visit": y,
        "mu0": mu0.astype(np.float32),
        "mu1": mu1.astype(np.float32),
        "e_hat_logistic": e.astype(np.float32),
        "aipw_logistic": aipw.aipw_scores(y, t, mu0, mu1, e),
    })
    for name in c1.RANKER_NAMES:
        frame[f"priority_{name}"] = rng.random(N_TEST).astype(np.float32)
    return frame


@pytest.fixture
def frame():
    return c1._load_refit_frame(_scores_frame(_full_frame()))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Everything `refit` reaches for, pointed at a synthetic tmp-only world."""
    full = _full_frame()
    processed = tmp_path / "processed"
    results = tmp_path / "results"
    processed.mkdir()
    split_path = processed / "criteo_split.parquet"
    scores_path = processed / "c1_scores.parquet"
    _split_frame().to_parquet(split_path, index=False)
    _scores_frame(full).to_parquet(scores_path, index=False)

    monkeypatch.setattr(c1, "load_criteo", lambda cols: full[list(cols)])
    monkeypatch.setattr(c1, "SPLIT_PATH", split_path)
    monkeypatch.setattr(c1, "PROCESSED_DIR", processed)
    monkeypatch.setattr(c1, "RESULTS_DIR", results)
    monkeypatch.setattr(c1, "SCORES_PATH", scores_path)
    # the pre-registered propensity is a pickled sklearn model on E:; the refit only needs a
    # per-row e in (0, 1) for the class-transformation weights
    monkeypatch.setattr(c1, "propensity_ehat", lambda X: np.full(len(X), 0.85))
    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "experiments.csv")

    calls = []
    monkeypatch.setattr(gate, "require_preregistered", lambda root=".": calls.append(root))
    return {"tmp": tmp_path, "processed": processed, "results": results,
            "full": full, "gate_calls": calls}


def _fake_ranker_classes(priorities: dict, born: list):
    """Ranker classes whose priorities are fixed per (name, seed), so a RATE is predictable."""
    classes = {}
    for name in c1.REFIT_RANKERS:
        def make(_name=name):
            class _Fake:
                def __init__(self, seed):
                    self.seed = int(seed)
                    self.name = _name
                    born.append(weakref.ref(self))

                def fit(self, X, t, y, **kw):
                    self.n_train = len(X)
                    return self

                def predict(self, X):
                    got = priorities[(_name, self.seed)]
                    assert len(got) == len(X), "the fake ranker was given an unexpected chunk"
                    return got
            return _Fake
        classes[name] = make()
    return classes


def _priorities(seeds, n=N_TEST, seed=SEED):
    rng = np.random.default_rng(seed + 2)
    return {(name, s): rng.random(n) for s in seeds for name in c1.REFIT_RANKERS}


# --------------------------------------------------------------------------------------
# the constants fixed in advance
# --------------------------------------------------------------------------------------

def test_the_refit_constants_are_the_ones_the_work_order_fixes():
    assert c1.REFIT_SEED_BASE == 20261301       # "seeds 20261301-20261305"
    assert c1.REFIT_SEEDS == 5                  # five refits, not ten
    assert c1.REFIT_N == 1_000_000              # section 7: sample_training_rows(1_000_000, seed)
    assert c1.REFIT_B == 200                    # section 7: the centred variant's bootstrap
    assert c1.REFIT_VARIANTS == ("plain", "centred")
    # the four FITTED rankers of the Delta_exp family; `random` has nothing to refit and
    # `response` is not in P1-P3
    assert c1.REFIT_RANKERS == ("causal_forest", "t_learner", "class_transform", "exposure")
    assert "random" not in c1.REFIT_RANKERS


def test_the_refit_seeds_are_five_consecutive_seeds_from_the_base():
    assert c1.refit_seeds(c1.REFIT_SEEDS) == [20261301, 20261302, 20261303, 20261304, 20261305]
    assert c1.refit_seeds(1) == [20261301]


# --------------------------------------------------------------------------------------
# each seed draws a different training sample
# --------------------------------------------------------------------------------------

def test_sample_training_rows_moves_with_the_seed_and_is_reproducible():
    split = _split_frame()
    treatment = _full_frame()["treatment"].to_numpy()[:N_TRAIN]

    a = c1.sample_training_rows(100, 20261301, split=split, treatment=treatment)
    again = c1.sample_training_rows(100, 20261301, split=split, treatment=treatment)
    b = c1.sample_training_rows(100, 20261302, split=split, treatment=treatment)

    assert np.array_equal(a, again), "the same seed must give the same sample"
    assert not np.array_equal(a, b), "a different seed must give a different sample"
    assert set(a.tolist()) <= set(range(N_TRAIN)), "the sample came from the training half only"


def test_each_seed_draws_a_different_training_sample(world, monkeypatch):
    seen = {}
    real = c1.sample_training_rows

    def spy(n, seed=c1.SEED, split=None, treatment=None):
        rows = real(n, seed, split, treatment)
        seen[int(seed)] = np.asarray(rows).copy()
        return rows

    monkeypatch.setattr(c1, "sample_training_rows", spy)
    c1.refit("plain", n=200, seeds=2, out=world["processed"] / "smoke.json", limit=N_TEST)

    assert sorted(seen) == [20261301, 20261302], "the refit seeds are not the fixed ones"
    assert not np.array_equal(seen[20261301], seen[20261302])


def test_the_centred_variant_refits_on_the_original_pre_registered_sample(world, monkeypatch):
    seen = []
    real = c1.sample_training_rows

    def spy(n, seed=c1.SEED, split=None, treatment=None):
        seen.append(int(seed))
        return real(n, seed, split, treatment)

    monkeypatch.setattr(c1, "sample_training_rows", spy)
    c1.refit("centred", n=200, B=5, out=world["processed"] / "centred.json", limit=N_TEST)

    assert seen == [c1.SEED], "the centred forest must use the ORIGINAL 1M sample (seed 20261222)"


# --------------------------------------------------------------------------------------
# RATE against the FIXED AIPW scores
# --------------------------------------------------------------------------------------

def test_rate_is_computed_against_the_fixed_aipw_scores(frame, monkeypatch):
    born = []
    priorities = _priorities([20261301])
    monkeypatch.setattr(c1, "REFIT_RANKER_CLASSES", _fake_ranker_classes(priorities, born))

    sample = {"X": np.zeros((10, N_FEATURES)), "treatment": np.ones(10, dtype=np.int8),
              "visit": np.zeros(10, dtype=np.int8), "exposure": np.zeros(10, dtype=np.int8),
              "e_hat": np.full(10, 0.85)}
    X_test = np.zeros((N_TEST, N_FEATURES))
    scores = frame["scores"]
    row = c1.refit_once(sample, X_test, scores, frame["priority_cf"], 20261301)

    for name in c1.REFIT_RANKERS:
        expected = rate.rate(priorities[(name, 20261301)], scores, method="qini")
        assert row["rate_qini"][name] == pytest.approx(expected, rel=1e-9, abs=1e-15), name


def test_the_delta_exp_points_are_rate_minus_the_refit_exposure_ranker(frame, monkeypatch):
    born = []
    priorities = _priorities([20261301])
    monkeypatch.setattr(c1, "REFIT_RANKER_CLASSES", _fake_ranker_classes(priorities, born))

    sample = {"X": np.zeros((10, N_FEATURES)), "treatment": np.ones(10, dtype=np.int8),
              "visit": np.zeros(10, dtype=np.int8), "exposure": np.zeros(10, dtype=np.int8),
              "e_hat": np.full(10, 0.85)}
    row = c1.refit_once(sample, np.zeros((N_TEST, N_FEATURES)), frame["scores"],
                        frame["priority_cf"], 20261301)

    for pid, learner in c1.REFIT_FAMILY:
        assert row[pid] == pytest.approx(row["rate_qini"][learner]
                                         - row["rate_qini"]["exposure"])
    assert row["seed"] == 20261301
    assert -1.0 <= row["rho_cf"] <= 1.0


def test_the_spearman_correlation_is_against_the_original_forest(frame):
    cf = frame["priority_cf"]
    assert c1.spearman_rho(cf, cf) == pytest.approx(1.0)
    assert c1.spearman_rho(cf, -cf) == pytest.approx(-1.0)
    # ranks only, so a monotone transform leaves it alone
    assert c1.spearman_rho(cf, np.exp(cf)) == pytest.approx(1.0)


def test_each_fitted_model_is_freed_before_the_next_one(frame, monkeypatch):
    born = []
    priorities = _priorities([20261301])
    monkeypatch.setattr(c1, "REFIT_RANKER_CLASSES", _fake_ranker_classes(priorities, born))

    sample = {"X": np.zeros((10, N_FEATURES)), "treatment": np.ones(10, dtype=np.int8),
              "visit": np.zeros(10, dtype=np.int8), "exposure": np.zeros(10, dtype=np.int8),
              "e_hat": np.full(10, 0.85)}
    c1.refit_once(sample, np.zeros((N_TEST, N_FEATURES)), frame["scores"],
                  frame["priority_cf"], 20261301)

    assert len(born) == len(c1.REFIT_RANKERS), "not every ranker was fitted"
    assert all(ref() is None for ref in born), "a fitted model outlived its seed"


# --------------------------------------------------------------------------------------
# the summary statistics
# --------------------------------------------------------------------------------------

def test_the_spread_matches_numpy():
    rows = [
        {"seed": 1, "p1": -0.0011, "p2": -0.0008, "p3": -0.0009, "rho_cf": 0.25,
         "rate_qini": {"causal_forest": 0.0020, "t_learner": 0.0023,
                       "class_transform": 0.0021, "exposure": 0.0031}},
        {"seed": 2, "p1": -0.0013, "p2": -0.0007, "p3": -0.0010, "rho_cf": 0.31,
         "rate_qini": {"causal_forest": 0.0018, "t_learner": 0.0024,
                       "class_transform": 0.0022, "exposure": 0.0031}},
        {"seed": 3, "p1": -0.0009, "p2": -0.0009, "p3": -0.0008, "rho_cf": 0.19,
         "rate_qini": {"causal_forest": 0.0022, "t_learner": 0.0022,
                       "class_transform": 0.0020, "exposure": 0.0031}},
    ]
    spread = c1.refit_spread(rows)

    for key in ("p1", "p2", "p3", "rho_cf"):
        values = np.array([r[key] for r in rows], dtype=float)
        assert spread[key]["mean"] == pytest.approx(float(values.mean()))
        assert spread[key]["sd"] == pytest.approx(float(np.std(values, ddof=1)))
        assert spread[key]["min"] == pytest.approx(float(values.min()))
        assert spread[key]["max"] == pytest.approx(float(values.max()))
    for name in c1.REFIT_RANKERS:
        values = np.array([r["rate_qini"][name] for r in rows], dtype=float)
        assert spread["rate_qini"][name]["mean"] == pytest.approx(float(values.mean()))
        assert spread["rate_qini"][name]["sd"] == pytest.approx(float(np.std(values, ddof=1)))


def test_one_seed_has_no_standard_deviation():
    rows = [{"seed": 1, "p1": -0.0011, "p2": -0.0008, "p3": -0.0009, "rho_cf": 0.25,
             "rate_qini": {name: 0.002 for name in c1.REFIT_RANKERS}}]
    spread = c1.refit_spread(rows)

    assert spread["p1"]["mean"] == pytest.approx(-0.0011)
    assert spread["p1"]["sd"] is None, "an SD over one seed is not a number"
    assert spread["p1"]["min"] == spread["p1"]["max"]


# --------------------------------------------------------------------------------------
# the centred variant's learner
# --------------------------------------------------------------------------------------

def test_the_centred_learner_is_causalforestdml_with_centering():
    from econml.dml import CausalForestDML

    rng = np.random.default_rng(SEED)
    n = 600
    X = rng.standard_normal((n, 4))
    t = (rng.random(n) < 0.5).astype(np.int8)
    y = (rng.random(n) < 0.2 + 0.1 * t * (X[:, 0] > 0)).astype(np.int8)

    learner = c1.CentredCausalForest(seed=SEED)
    learner.fit(X, t, y)

    assert isinstance(learner.model_, CausalForestDML)
    assert learner.model_.discrete_treatment is True, "without this there is no local centering"
    assert learner.model_.cv == c1.CENTRED_CV == 5
    assert learner.model_.n_estimators == c1.CENTRED_N_ESTIMATORS == 100
    assert learner.model_.n_jobs == 4, "four projects share this laptop (P9)"

    pred = learner.predict(X)
    assert pred.shape == (n,)
    assert np.isfinite(pred).all()


def test_the_centred_learner_residualises_with_lightgbm_nuisances():
    from lightgbm import LGBMClassifier, LGBMRegressor

    learner = c1.CentredCausalForest(seed=SEED)
    model = learner.build()
    assert isinstance(model.model_y, LGBMRegressor), "Y is residualised by a regressor"
    assert isinstance(model.model_t, LGBMClassifier), "T is residualised by a classifier"
    assert model.model_y.n_jobs == 4 and model.model_t.n_jobs == 4


# --------------------------------------------------------------------------------------
# the centred summary
# --------------------------------------------------------------------------------------

def test_the_centred_summary_pairs_the_centred_forest_against_the_pre_registered_one(frame):
    rng = np.random.default_rng(SEED + 3)
    centred = rng.random(N_TEST)
    res = c1.centred_summary(frame, centred, B=5, seed=SEED)

    scores = frame["scores"]
    r_centred = rate.rate(centred, scores, method="qini")
    r_prereg = rate.rate(frame["priority_cf"], scores, method="qini")
    r_exposure = rate.rate(frame["priority_exposure"], scores, method="qini")

    assert res["rate_qini"]["centred"] == pytest.approx(r_centred, rel=1e-9, abs=1e-15)
    assert res["rate_qini"]["prereg"] == pytest.approx(r_prereg, rel=1e-9, abs=1e-15)
    assert res["rate_qini"]["exposure"] == pytest.approx(r_exposure, rel=1e-9, abs=1e-15)
    assert res["delta_exp"]["p1"]["estimate"] == pytest.approx(r_centred - r_exposure,
                                                               rel=1e-9, abs=1e-15)
    assert res["prereg_delta_exp"]["p1"]["estimate"] == pytest.approx(r_prereg - r_exposure,
                                                                      rel=1e-9, abs=1e-15)
    assert res["centred_minus_prereg"]["p1"]["estimate"] == pytest.approx(r_centred - r_prereg,
                                                                          rel=1e-9, abs=1e-14)
    assert res["centred_minus_prereg"]["p1"]["se"] > 0, "the paired difference has a bootstrap SE"
    assert res["label"] == c1.POST_HOC
    assert res["learner"] == c1.CENTRED_LABEL


def test_the_centred_summary_needs_at_least_two_resamples(frame):
    with pytest.raises(ValueError):
        c1.centred_summary(frame, np.zeros(N_TEST), B=1, seed=SEED)


def test_the_summaries_are_json_serialisable_and_carry_no_identifying_key(frame):
    rng = np.random.default_rng(SEED + 4)
    res = c1.centred_summary(frame, rng.random(N_TEST), B=5, seed=SEED)
    text = json.dumps(res)  # raises on numpy scalars or arrays

    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for v in node:
                yield from keys(v)

    assert not ({"fhash", "cluster", "hh_id", "row", "n"} & set(keys(res)))
    assert "priority_" not in text


# --------------------------------------------------------------------------------------
# the command: gate first, paths, logging
# --------------------------------------------------------------------------------------

def test_refit_calls_the_gate_before_it_reads_anything(tmp_path, monkeypatch):
    def shut(root="."):
        raise gate.GateClosed("shut")

    monkeypatch.setattr(gate, "require_preregistered", shut)
    monkeypatch.setattr(c1, "_load_sens_frame",
                        lambda *a, **k: pytest.fail("read the scores with the gate shut"))
    monkeypatch.setattr(c1, "load_criteo",
                        lambda cols: pytest.fail("read Criteo with the gate shut"))
    with pytest.raises(gate.GateClosed):
        c1.refit("plain", n=200, seeds=1, out=tmp_path / "x.json", limit=10)


def test_a_limit_run_refuses_an_out_path_outside_data_processed(world, monkeypatch):
    monkeypatch.setattr(c1, "_load_sens_frame",
                        lambda *a, **k: pytest.fail("read the scores before checking --out"))
    with pytest.raises(ValueError):
        c1.refit("plain", n=c1.REFIT_N, seeds=1, out=world["results"] / "refit_c1.json",
                 limit=N_TEST)


def test_a_small_n_run_refuses_an_out_path_outside_data_processed(world, monkeypatch):
    """A 20k-row refit is a smoke, not a result: it may not be written under results/."""
    monkeypatch.setattr(c1, "_load_sens_frame",
                        lambda *a, **k: pytest.fail("read the scores before checking --out"))
    with pytest.raises(ValueError):
        c1.refit("plain", n=200, seeds=1, out=world["results"] / "refit_c1.json")


def test_an_unknown_variant_is_refused(world):
    with pytest.raises(ValueError):
        c1.refit("centered", n=200, out=world["processed"] / "x.json", limit=N_TEST)


def test_a_smoke_run_writes_its_json_and_logs_nothing(world):
    out = world["processed"] / "c1_refit_smoke.json"
    res = c1.refit("plain", n=200, seeds=1, out=out, limit=N_TEST)

    assert out.exists()
    assert res["variant"] == "plain"
    assert res["n_seeds"] == 1
    assert res["n_rows"] == N_TEST
    assert world["gate_calls"], "the gate was never called"
    assert not (world["tmp"] / "experiments.csv").exists(), "a smoke run must log nothing"
    assert json.loads(out.read_text(encoding="utf-8"))["variant"] == "plain"


def test_no_model_is_written_anywhere(world):
    c1.refit("plain", n=200, seeds=1, out=world["processed"] / "smoke.json", limit=N_TEST)
    c1.refit("centred", n=200, B=5, out=world["processed"] / "centred.json", limit=N_TEST)

    written = [p.name for p in world["tmp"].rglob("*") if p.is_file()]
    assert not [p for p in written if p.endswith(".pkl")], "a refit must not pickle a model"


def test_a_full_plain_run_logs_every_fx_metric(world, monkeypatch):
    monkeypatch.setattr(c1, "REFIT_N", 200)  # the synthetic training half has 500 rows
    out = world["results"] / "refit_c1.json"
    res = c1.refit("plain", n=200, seeds=2, out=out)

    assert out.exists()
    assert res["limit"] is None
    logged = pd.read_csv(world["tmp"] / "experiments.csv")
    assert set(res["metrics"]) <= set(logged["metric"])
    assert all(m.startswith("fx_") for m in res["metrics"]), "post hoc rows are fx_ rows"


def test_a_full_centred_run_logs_every_fx_metric(world, monkeypatch):
    monkeypatch.setattr(c1, "REFIT_N", 200)
    out = world["results"] / "refit_c1_centred.json"
    res = c1.refit("centred", n=200, B=5, out=out)

    assert out.exists()
    logged = pd.read_csv(world["tmp"] / "experiments.csv")
    assert set(res["metrics"]) <= set(logged["metric"])
    assert all(m.startswith("fx_") for m in res["metrics"])


def test_the_metric_names_are_the_ones_the_interface_fixes(world):
    plain = c1.refit("plain", n=200, seeds=2, out=world["processed"] / "p.json", limit=N_TEST)
    expected = {"fx_c1_refit_n_seeds", "fx_c1_refit_rho_cf_mean"}
    for pid in ("p1", "p2", "p3"):
        expected |= {f"fx_c1_refit_{pid}_{stat}" for stat in ("mean", "sd", "min", "max")}
    assert expected <= set(plain["metrics"])

    centred = c1.refit("centred", n=200, B=5, out=world["processed"] / "c.json", limit=N_TEST)
    assert {"fx_c1_centred_rate_cf", "fx_c1_centred_p1_delta_exp",
            "fx_c1_centred_p1_se"} <= set(centred["metrics"])


def test_the_cli_parses_the_variant_seeds_n_limit_and_B(monkeypatch):
    seen = {}

    def fake(variant, n=c1.REFIT_N, seeds=c1.REFIT_SEEDS, B=c1.REFIT_B, out=None, limit=None,
             seed=c1.SEED, repo_root="."):
        seen.update({"variant": variant, "n": n, "seeds": seeds, "B": B,
                     "out": str(out), "limit": limit})
        return {"variant": variant, "n_rows": 1, "metrics": {}, "spread": {},
                "rate_qini": {}, "delta_exp": {}}

    monkeypatch.setattr(c1, "refit", fake)
    assert c1.main(["refit", "--variant", "plain", "--seeds", "1", "--n", "20000",
                    "--limit", "100000", "--out", "data/processed/c1_refit_smoke.json"]) == 0
    assert seen == {"variant": "plain", "n": 20000, "seeds": 1, "B": c1.REFIT_B,
                    "out": "data/processed/c1_refit_smoke.json", "limit": 100000}

    assert c1.main(["refit", "--variant", "centred", "--n", "20000", "--limit", "100000",
                    "--B", "5", "--out", "data/processed/c1_centred_smoke.json"]) == 0
    assert seen["variant"] == "centred" and seen["B"] == 5


def test_the_default_variant_is_plain_and_the_defaults_are_the_fixed_ones(monkeypatch):
    seen = {}

    def fake(variant, n=c1.REFIT_N, seeds=c1.REFIT_SEEDS, B=c1.REFIT_B, out=None, limit=None,
             seed=c1.SEED, repo_root="."):
        seen.update({"variant": variant, "n": n, "seeds": seeds, "B": B, "limit": limit})
        return {"variant": variant, "n_rows": 1, "metrics": {}, "spread": {},
                "rate_qini": {}, "delta_exp": {}}

    monkeypatch.setattr(c1, "refit", fake)
    assert c1.main(["refit", "--out", "results/refit_c1.json"]) == 0
    assert seen == {"variant": "plain", "n": 1_000_000, "seeds": 5, "B": 200, "limit": None}
