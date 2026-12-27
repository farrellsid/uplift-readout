"""C1 checks: the matched sample, the gate, the dedup key, chunked prediction and one
end-to-end fit+score on synthetic data.

None of these touch the real Criteo parquet: every loader is monkeypatched onto a small
in-memory frame, so the suite stays fast and stays off the gated half. The end-to-end test is
the one that matters -- it is the only thing that proves `fit` and `score` compose, since the
real pair runs for hours and is not part of the test suite.

Not part of the acceptance suite (there is no tests/acceptance/test_c1.py).
"""
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from upl import aipw, c1, experiments, gate

SEED = 11
N_TOTAL = 800
N_FEATURES = 12


def _full_frame(n=N_TOTAL, seed=SEED):
    """A Criteo-shaped frame: 85/15 treatment, rare visits, one-sided exposure, duplicates."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, N_FEATURES))
    # force exact duplicate feature vectors so the dedup arm has something to collapse
    X[1::10] = X[0::10][: len(X[1::10])]
    t = (rng.random(n) < 0.85).astype(np.int64)
    y = (rng.random(n) < 0.05 + 0.1 * t * (X[:, 0] > 0)).astype(np.int64)
    frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(N_FEATURES)])
    frame["treatment"] = t
    frame["visit"] = y
    frame["conversion"] = (y & (rng.random(n) < 0.3)).astype(np.int64)
    frame["exposure"] = ((rng.random(n) < 0.3) & (t == 1)).astype(np.int64)
    return frame


def _split(full, seed=SEED):
    """Half train / half test, with a feature hash that collides on the duplicated vectors."""
    fhash = pd.util.hash_pandas_object(
        full[[f"f{i}" for i in range(N_FEATURES)]].astype(np.float64), index=False
    ).to_numpy()
    is_test = np.zeros(len(full), dtype=bool)
    is_test[len(full) // 2:] = True
    return pd.DataFrame({"row": np.arange(len(full), dtype=np.int64),
                         "fhash": fhash, "is_test": is_test})


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Patch every path and loader c1 reaches for onto a synthetic, tmp-only world."""
    full = _full_frame()
    split = _split(full)

    monkeypatch.setattr(c1, "load_criteo", lambda cols: full[list(cols)])
    monkeypatch.setattr(c1, "_split_frame", lambda: split.copy())

    # a real pickled propensity model, so the clip and the chunked predict are exercised
    model = LogisticRegression(max_iter=200).fit(
        full[[f"f{i}" for i in range(N_FEATURES)]].to_numpy(np.float32),
        full["treatment"].to_numpy(),
    )
    with open(tmp_path / "prop.pkl", "wb") as fh:
        pickle.dump(model, fh)
    (tmp_path / "prop.json").write_text(
        json.dumps({"clip_lo": 0.84, "clip_hi": 0.87}), encoding="utf-8")
    monkeypatch.setattr(c1, "PROPENSITY_MODEL_PATH", tmp_path / "prop.pkl")
    monkeypatch.setattr(c1, "PROPENSITY_JSON", tmp_path / "prop.json")

    monkeypatch.setattr(c1, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(c1, "SCORES_PATH", tmp_path / "c1_scores.parquet")
    monkeypatch.setattr(c1, "DEDUP_SCORES_PATH", tmp_path / "c1_scores_dedup.parquet")
    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "experiments.csv")

    calls = []
    monkeypatch.setattr(gate, "require_preregistered", lambda root=".": calls.append(root))
    return {"full": full, "split": split, "tmp": tmp_path, "gate_calls": calls}


# --------------------------------------------------------------------------------------
# the matched sample
# --------------------------------------------------------------------------------------

def test_sample_is_inside_the_training_half_and_keeps_the_arm_shares(world):
    rows = c1.sample_training_rows(100, seed=SEED)
    split = world["split"]
    assert len(rows) == 100
    assert len(set(rows)) == 100
    assert not split.loc[rows, "is_test"].any(), "a sampled row must never be a test row"

    t = world["full"].loc[rows, "treatment"].to_numpy()
    train_share = world["full"].loc[~split["is_test"], "treatment"].mean()
    assert int(t.sum()) == int(round(100 * train_share)), "stratified, not merely random"


def test_the_sample_is_the_same_rows_for_every_learner_but_moves_with_the_seed(world):
    a = c1.sample_training_rows(60, seed=SEED)
    b = c1.sample_training_rows(60, seed=SEED)
    c = c1.sample_training_rows(60, seed=SEED + 1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.all(np.diff(a) > 0), "sorted, so the column gather reads the parquet in order"


def test_sampling_more_rows_than_the_training_half_is_an_error(world):
    with pytest.raises(ValueError):
        c1.sample_training_rows(N_TOTAL, seed=SEED)


# --------------------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------------------

def test_load_test_half_calls_the_gate_before_it_reads_anything(tmp_path, monkeypatch):
    def shut(root="."):
        raise gate.GateClosed("shut")

    monkeypatch.setattr(gate, "require_preregistered", shut)
    monkeypatch.setattr(c1, "_split_frame", lambda: pytest.fail("read the split with the gate shut"))
    monkeypatch.setattr(c1, "load_criteo", lambda cols: pytest.fail("read Criteo with the gate shut"))
    with pytest.raises(gate.GateClosed):
        c1.load_test_half()


def test_score_refuses_to_write_anything_when_the_gate_is_shut(world, monkeypatch):
    c1.fit(120, world["tmp"] / "models", seed=SEED)

    def shut(root="."):
        raise gate.GateClosed("shut")

    monkeypatch.setattr(gate, "require_preregistered", shut)
    with pytest.raises(gate.GateClosed):
        c1.score(world["tmp"] / "models", seed=SEED)
    assert not c1.SCORES_PATH.exists()
    assert not c1.DEDUP_SCORES_PATH.exists()


# --------------------------------------------------------------------------------------
# dedup key, propensity, chunking, write destination
# --------------------------------------------------------------------------------------

def test_dedup_key_is_vector_treatment_and_both_outcomes():
    assert c1.DEDUP_KEY == ("fhash", "treatment", "visit", "conversion")
    assert "exposure" not in c1.DEDUP_KEY, "exposure is post-treatment: it may not split rows"


def test_dedup_mask_keeps_one_row_per_vector_treatment_and_outcome():
    frame = pd.DataFrame({
        "fhash": [1, 1, 1, 1, 2],
        "treatment": [1, 1, 0, 1, 1],
        "visit": [1, 1, 1, 0, 1],
        "conversion": [0, 0, 0, 0, 0],
    })
    mask = c1.dedup_first_mask(frame)
    # row 1 is an exact copy of row 0; rows 2 (control), 3 (no visit) and 4 (other vector) stay
    assert mask.tolist() == [True, False, True, True, True]


def test_dedup_mask_needs_the_key_columns():
    with pytest.raises(ValueError):
        c1.dedup_first_mask(pd.DataFrame({"fhash": [1], "treatment": [1]}))


def test_propensity_ehat_is_clipped_to_the_recorded_bounds(world):
    X = world["full"][[f"f{i}" for i in range(N_FEATURES)]].to_numpy(np.float32)
    e = c1.propensity_ehat(X)
    assert e.min() >= 0.84 - 1e-12 and e.max() <= 0.87 + 1e-12
    assert np.ptp(e) > 0, "a constant e-hat would mean the model or the clip collapsed"


def test_propensity_ehat_chunking_does_not_change_the_answer(world, monkeypatch):
    X = world["full"][[f"f{i}" for i in range(N_FEATURES)]].to_numpy(np.float32)
    whole = c1.propensity_ehat(X)
    monkeypatch.setattr(c1, "PREDICT_CHUNK", 37)
    assert np.allclose(whole, c1.propensity_ehat(X))


def test_chunked_prediction_matches_one_call_for_a_model_ranker(world):
    from upl import learners

    full = world["full"]
    X = full[[f"f{i}" for i in range(N_FEATURES)]].to_numpy(np.float32)
    ranker = learners.ResponseRanker(seed=SEED).fit(
        X, full["treatment"].to_numpy(), full["visit"].to_numpy())
    assert np.allclose(c1._predict(ranker, X, chunk=None), c1._predict(ranker, X, chunk=97))


def test_the_random_ranker_must_not_be_chunked(world):
    """Why `score` passes chunk=None for `random`: its draw depends on length alone, so a
    chunked call repeats the same numbers in every chunk."""
    from upl import learners

    X = world["full"][[f"f{i}" for i in range(N_FEATURES)]].to_numpy(np.float32)
    ranker = learners.RandomRanker(seed=SEED)
    chunked = c1._predict(ranker, X, chunk=100)
    whole = c1._predict(ranker, X, chunk=None)
    assert np.array_equal(chunked[:100], chunked[100:200]), "documents the hazard"
    assert len(np.unique(whole)) == len(whole)


def test_models_and_scores_never_leave_data_processed():
    assert c1.PROCESSED_DIR in c1.SCORES_PATH.parents
    assert c1.PROCESSED_DIR in c1.DEDUP_SCORES_PATH.parents
    with pytest.raises(ValueError):
        c1._require_under_data_processed("results/c1_models")
    with pytest.raises(ValueError):
        c1._require_under_data_processed("docs/models")


# --------------------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------------------

def test_fit_then_score_produces_both_parquets_with_the_pre_registered_columns(world):
    models = world["tmp"] / "models"
    meta = c1.fit(140, models, seed=SEED)

    assert meta["n"] == 140
    assert sorted(p.name for p in models.glob("ranker_*.pkl")) == \
        sorted(f"ranker_{n}.pkl" for n in c1.RANKER_NAMES)
    assert (models / c1.SAMPLE_NAME).exists() and (models / c1.META_NAME).exists()
    assert len(pd.read_parquet(models / c1.SAMPLE_NAME)) == 140

    result = c1.score(models, seed=SEED)
    assert world["gate_calls"], "score must call the gate"

    scores = pd.read_parquet(c1.SCORES_PATH)
    assert len(scores) == N_TOTAL // 2 == result["n_rows"]
    for name in c1.RANKER_NAMES:
        assert f"priority_{name}" in scores.columns
        assert np.all(np.isfinite(scores[f"priority_{name}"]))
    for col in ("row", "fhash", "treatment", "visit", "conversion", "mu0", "mu1",
                "e_hat_logistic", "aipw_logistic", "aipw_const"):
        assert col in scores.columns

    # the stored scores are the AIPW formula applied to the stored ingredients
    recomputed = aipw.aipw_scores(scores["visit"], scores["treatment"], scores["mu0"],
                                 scores["mu1"], scores["e_hat_logistic"])
    assert np.allclose(scores["aipw_logistic"], recomputed, atol=1e-4)
    const = aipw.aipw_scores(scores["visit"], scores["treatment"], scores["mu0"],
                             scores["mu1"], c1.CONST_E)
    assert np.allclose(scores["aipw_const"], const, atol=1e-4)
    assert not np.allclose(scores["aipw_logistic"], scores["aipw_const"]), \
        "P10's two propensity versions must give different scores"

    dedup = pd.read_parquet(c1.DEDUP_SCORES_PATH)
    expected = int(c1.dedup_first_mask(scores).sum())
    assert len(dedup) == expected == result["n_dedup_rows"] < len(scores)
    assert list(dedup.columns) == list(scores.columns)
    # the dedup arm is re-cross-fitted, so its mu columns are its own, not a reslice
    merged = dedup.merge(scores[["row", "mu1"]], on="row", suffixes=("", "_keepall"))
    assert not np.allclose(merged["mu1"], merged["mu1_keepall"])


def test_test_rows_only_are_scored(world):
    models = world["tmp"] / "models"
    c1.fit(140, models, seed=SEED)
    c1.score(models, seed=SEED)
    scored_rows = pd.read_parquet(c1.SCORES_PATH)["row"].to_numpy()
    assert set(scored_rows) == set(world["split"].loc[world["split"]["is_test"], "row"])


def test_fit_logs_the_sample_facts(world):
    c1.fit(140, world["tmp"] / "models", seed=SEED)
    logged = pd.read_csv(experiments.LOG_PATH)
    assert set(logged["metric"]) >= {"c1_fit_n_rows", "c1_fit_treat_share", "c1_fit_seconds_total"}
    assert logged.loc[logged["metric"] == "c1_fit_n_rows", "value"].iloc[-1] == 140
    assert (logged["arm"] == c1.ARM).all()
