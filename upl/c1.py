"""C1 (the Criteo analysis): fit the pre-registered rankers on a matched training sample, then
score the held-out half (plan §2 "Fixed for every comparison" and the P1-P12 table).

Three commands, split because the gated ones must not run until the pre-registration is
committed and because each takes far longer than a few minutes::

    python -m upl.c1 fit   --n 1000000 --out data/processed/c1_models
    python -m upl.c1 score --models data/processed/c1_models
    python -m upl.c1 eval  --B 500 --out results/c1_eval.json
    python -m upl.c1 sens-crossfit --B 200 --out results/sens_crossfit.json
    python -m upl.c1 sens-propensity --B 200 --out results/sens_propensity.json
    python -m upl.c1 refit --variant plain --seeds 5 --out results/refit_c1.json
    python -m upl.c1 refit --variant centred --B 200 --out results/refit_c1_centred.json

The last four commands are **post hoc** sensitivities added after the results were known, not part of P1-P12.
`sens-crossfit` re-cross-fits the nuisance models with the folds grouped by feature hash and
reports both fold schemes side by side; `sens-propensity` cross-fits a flexible LightGBM
propensity (2 folds, grouped by feature hash, clipped to [0.01, 0.99]) and reports it beside the
pre-registered logistic e-hat; `refit --variant plain` refits the four fitted rankers on five
fresh seeded 1M-row samples and reports the spread of P1-P3 (how much the pre-registered CIs,
which condition on one fitted model, leave out); `refit --variant centred` fits econml's
`CausalForestDML` on the original sample, which is the same forest with grf-style local
centering in front of it. None of them changes anything about the three above.

``fit`` draws ONE seeded, treatment-stratified 1M-row sample of the *training* half and fits
every ranker on exactly those rows ("learners are trained on a matched 1M-row sample",
plan §2), then pickles each fitted ranker under ``data/processed/``. Nothing it touches is
gated: the training half is not pre-registered.

``score`` calls ``upl.gate.require_preregistered('.')`` before it reads anything, then loads
the test half (``load_test_half``, the name the acceptance test's static scan looks for), predicts every
ranker, cross-fits mu0/mu1 inside the test half (5 folds, LightGBM defaults) and writes the
per-row AIPW scores under **both** pre-registered propensity versions -- the clipped logistic
e-hat from A0 (`upl.propensity`) and the constant e = 0.85 that P10's pooling diagnostic compares it
against. The result is ``data/processed/c1_scores.parquet`` plus the P12 dedup variant,
``data/processed/c1_scores_dedup.parquet``; neither may ever be written under ``results/``
(per-row scores are not publishable), which ``_require_under_data_processed`` enforces.

``eval`` reads only those two parquets and produces every pre-registered number: RATE-Qini per
ranker, the shared-resample cluster bootstrap over ``fhash`` (the weighted fast path in `upl.boot`, one set
of weights per resample for every ranker so that all differences are paired), z-tests from the
bootstrap SEs, Holm over the nine-test family P1-P9, P10's logistic-vs-constant-e pooling
diagnostic by TOST, P11's uplift@10%/@30% in extra visits per 1,000, and P12's re-run of P1-P9
on the dedup rows. With ``--out`` under ``results/`` every number is also logged to
``results/experiments.csv``; under ``data/processed/`` (the ``--B 10`` smoke) nothing is logged.

Memory (several projects sharing 16 GB): the Criteo parquet is read one column at a time
and only the wanted rows are kept, features are written straight into a preallocated float32
matrix, and every model prediction runs in 500k-row chunks, so no intermediate approaches the
~2 GB frame limit even on the 7M-row test half.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from upl import boot, gate, publish
from upl import learners as learners_mod
from upl import stats as upl_stats
from upl.aipw import aipw_scores
from upl.data import CRITEO_FEATURES, load_criteo
from upl.propensity import MODEL_PATH as PROPENSITY_MODEL_PATH
from upl.propensity import RESULT_PATH as PROPENSITY_JSON
from upl.sim import crossfit_nuisance as _crossfit_kfold
from upl.split import OUT_PATH as SPLIT_PATH

SEED = 20261222
N_FOLDS = 5  # plan §2: "Nuisance models are cross-fitted (5 folds) inside the test half"
CONST_E = 0.85  # P10's constant-propensity arm: "constant e = 0.85", exactly, not the observed 0.8500385
PREDICT_CHUNK = 500_000

# The three uplift learners and the two fitted comparators (plan §2 P1-P9). `random` is in
# RANKER_NAMES but not in FIT_RANKERS: it has nothing to learn, yet P4-P6 need its column.
FIT_RANKERS = ("causal_forest", "t_learner", "class_transform", "exposure", "response")
RANKER_NAMES = FIT_RANKERS + ("random",)

# P12 "one per vector, T and outcomes". `fhash` is the feature-vector hash the split and the
# bootstrap already cluster on; both outcome columns count, exposure does not (it is
# post-treatment and banned from every comparison, so it may not decide which rows are distinct).
DEDUP_KEY = ("fhash", "treatment", "visit", "conversion")

SCORES_PATH = Path("data/processed/c1_scores.parquet")
DEDUP_SCORES_PATH = Path("data/processed/c1_scores_dedup.parquet")
PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
META_NAME = "meta.json"
SAMPLE_NAME = "sample_rows.parquet"
ARM = "c1:criteo"

TEST_HALF_COLUMNS = ("treatment", "visit", "conversion")
FIT_COLUMNS = ("treatment", "visit", "exposure")


# --------------------------------------------------------------------------------------
# loading (one column at a time; only the wanted rows are kept)
# --------------------------------------------------------------------------------------

def _require_under_data_processed(path) -> Path:
    """Models and per-row scores live under data/processed/ and nowhere else.

    The publishing rule ("never rows, feature vectors, per-row scores or trained models") is
    about what may leave the machine, i.e. results/ and docs/. Checking the destination here
    makes an accidental `--out results/...` a loud failure instead of a quiet leak.
    """
    path = Path(path)
    try:
        path.resolve().relative_to(PROCESSED_DIR.resolve())
    except ValueError:
        raise ValueError(f"{path} is not under {PROCESSED_DIR}: models and per-row scores "
                         f"never leave data/processed/") from None
    return path


def _split_frame() -> pd.DataFrame:
    """The Criteo split (row, fhash, is_test) written by `python -m upl.split criteo`."""
    return pd.read_parquet(SPLIT_PATH, columns=["row", "fhash", "is_test"])


def _gather_features(rows) -> np.ndarray:
    """f0..f11 for `rows`, as one preallocated float32 matrix.

    One parquet column at a time (never the whole 14M x 12 frame), written straight into the
    output so the float64 column and its float64 subset are the only transients. The hashing
    the memory rule protects happened in `upl.split` on the full-precision columns, so
    downcasting here is after the hash, as required.
    """
    rows = np.asarray(rows)
    X = np.empty((len(rows), len(CRITEO_FEATURES)), dtype=np.float32)
    for j, f in enumerate(CRITEO_FEATURES):
        full = load_criteo([f])[f].to_numpy()
        X[:, j] = full[rows]
        del full
    return X


def _gather_small(cols, rows) -> dict:
    """Integer columns (treatment, visit, conversion, exposure) for `rows`, as int8."""
    rows = np.asarray(rows)
    out = {}
    for col in cols:
        full = load_criteo([col])[col].to_numpy()
        out[col] = full[rows].astype(np.int8)
        del full
    return out


def propensity_ehat(X) -> np.ndarray:
    """Clipped logistic e-hat: A0's fitted model and A0's own recorded clip bounds.

    The model (L2-logistic + isotonic, fit on the whole training half) and the 1st/99th
    percentile clip are the pre-registration's fixed propensity (§7): clip_lo = 0.845897,
    clip_hi = 0.875354. They are read from the artefacts `upl.propensity` wrote rather than
    copied into this module, so there is one source of truth for them.
    """
    if not PROPENSITY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{PROPENSITY_MODEL_PATH} is missing: run `python -m upl.propensity fit`")
    with open(PROPENSITY_MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)
    bounds = json.loads(PROPENSITY_JSON.read_text(encoding="utf-8"))

    X = np.asarray(X, dtype=np.float32)
    e = np.empty(len(X), dtype=np.float64)
    for lo in range(0, len(X), PREDICT_CHUNK):
        hi = min(lo + PREDICT_CHUNK, len(X))
        e[lo:hi] = model.predict_proba(X[lo:hi])[:, 1]
    return np.clip(e, bounds["clip_lo"], bounds["clip_hi"])


# --------------------------------------------------------------------------------------
# fit: one matched, stratified sample of the training half
# --------------------------------------------------------------------------------------

def sample_training_rows(n: int, seed: int = SEED, split: pd.DataFrame = None,
                         treatment=None) -> np.ndarray:
    """Positions (into the full Criteo parquet) of a seeded n-row sample of the TRAINING half,
    stratified by treatment.

    Stratifying keeps the sample's arm shares at the design's 85/15 rather than letting them
    wobble by a few thousand rows: every learner then sees the same imbalance the propensity,
    the class-transformation weights and the AIPW scores are built around. The returned
    positions are sorted, so the subsequent column gather reads the parquet in order, and the
    same `n`/`seed` always give the same rows for every learner (plan §2: "a matched 1M-row
    sample ... equal for every learner").
    """
    split = _split_frame() if split is None else split
    train_rows = split.loc[~split["is_test"].to_numpy(), "row"].to_numpy()
    if treatment is None:
        treatment = _gather_small(["treatment"], train_rows)["treatment"]
    t = np.asarray(treatment).astype(np.int8)
    if len(t) != len(train_rows):
        raise ValueError("treatment must be given for the training rows only")
    if n > len(train_rows):
        raise ValueError(f"n={n} exceeds the training half ({len(train_rows)} rows)")

    treated = np.flatnonzero(t == 1)
    control = np.flatnonzero(t == 0)
    n_treated = int(round(n * len(treated) / len(t)))
    n_treated = min(n_treated, len(treated))
    n_control = n - n_treated
    if n_control > len(control):
        raise ValueError(f"not enough control rows for n={n}")

    rng = np.random.default_rng(seed)
    pick = np.concatenate([
        rng.choice(treated, size=n_treated, replace=False),
        rng.choice(control, size=n_control, replace=False),
    ])
    pick.sort()
    return train_rows[pick]


def fit(n: int, out, seed: int = SEED) -> dict:
    """Fit every ranker on one matched sample of the training half; pickle them under `out`."""
    out = _require_under_data_processed(out)
    out.mkdir(parents=True, exist_ok=True)

    rows = sample_training_rows(n, seed)
    small = _gather_small(FIT_COLUMNS, rows)
    t, y, s = small["treatment"], small["visit"], small["exposure"]
    X = _gather_features(rows)
    e_hat = propensity_ehat(X)

    timings, sizes = {}, {}
    for name, ranker in learners_mod.build_rankers(seed, names=RANKER_NAMES).items():
        t0 = time.perf_counter()
        ranker.fit(X, t, y, exposure=s, propensity=e_hat)
        timings[name] = round(time.perf_counter() - t0, 3)
        path = out / f"ranker_{name}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(ranker, fh)
        # recorded because the causal forest's pickle grows with n: the full run
        # at n = 1,000,000 needs to know what it is about to write to disk.
        sizes[name] = int(path.stat().st_size)
        print(f"  fitted {name} in {timings[name]:.1f}s ({sizes[name] / 1e6:.1f} MB)", flush=True)

    pd.DataFrame({"row": rows}).to_parquet(out / SAMPLE_NAME, index=False)

    meta = {
        "n": int(n),
        "seed": int(seed),
        "n_treated": int((t == 1).sum()),
        "treat_share": float((t == 1).mean()),
        "visit_rate": float(y.mean()),
        "exposure_rate_treated": float(s[t == 1].mean()) if (t == 1).any() else 0.0,
        "e_hat_mean": float(e_hat.mean()),
        "rankers": list(RANKER_NAMES),
        "fit_seconds": timings,
        "model_bytes": sizes,
        "features": list(CRITEO_FEATURES),
        "split_path": str(SPLIT_PATH),
        "propensity_model": str(PROPENSITY_MODEL_PATH),
        "class_transform_propensity": "clipped logistic e-hat (A0), per row",
    }
    (out / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    from upl import experiments

    note = f"seed {seed}; stratified sample of the training half; models in {out}"
    experiments.log_run(ARM, "c1_fit_n_rows", int(n), "baseline", notes=note)
    experiments.log_run(ARM, "c1_fit_treat_share", meta["treat_share"], "baseline", notes=note)
    experiments.log_run(ARM, "c1_fit_seconds_total", round(sum(timings.values()), 3),
                        "baseline", notes=note)
    return meta


# --------------------------------------------------------------------------------------
# score: the gated half
# --------------------------------------------------------------------------------------

def load_test_half(columns=TEST_HALF_COLUMNS, repo_root=".") -> dict:
    """The held-out half of the Criteo split. **Gated**.

    `upl.gate.require_preregistered` is called before a single row is read, so importing this
    function and calling it directly cannot get round the pre-registration either; `score`
    calls the gate again first, as its task requires. Gates are never bypassed.

    Returns a dict rather than a DataFrame on purpose: the features come back as one float32
    matrix (336 MB over 7M rows) instead of twelve float64 DataFrame columns (672 MB plus the
    frame's own copy), which is the difference between comfortably inside the P9 memory budget
    and not.
    """
    gate.require_preregistered(repo_root)

    split = _split_frame()
    mask = split["is_test"].to_numpy()
    rows = split.loc[mask, "row"].to_numpy()
    fhash = split.loc[mask, "fhash"].to_numpy()
    del split

    out = {"row": rows, "fhash": fhash}
    out.update(_gather_small(columns, rows))
    out["X"] = _gather_features(rows)
    return out


def _predict(ranker, X, chunk: int = PREDICT_CHUNK) -> np.ndarray:
    """Predict in row chunks, so no float64 copy of a 7M x 12 matrix is ever materialised.

    `chunk=None` predicts in one call: the random ranker draws its priority from
    `default_rng(seed)` by length alone, so chunking it would repeat the same draws per chunk.
    """
    X = np.asarray(X)
    if chunk is None or len(X) <= chunk:
        return np.asarray(ranker.predict(X), dtype=np.float64)
    out = np.empty(len(X), dtype=np.float64)
    for lo in range(0, len(X), chunk):
        hi = min(lo + chunk, len(X))
        out[lo:hi] = np.asarray(ranker.predict(X[lo:hi]), dtype=np.float64)
    return out


def dedup_first_mask(frame: pd.DataFrame) -> np.ndarray:
    """P12: True on the first row of each (feature vector, treatment, visit, conversion) group."""
    missing = [c for c in DEDUP_KEY if c not in frame.columns]
    if missing:
        raise ValueError(f"dedup key column(s) missing: {missing}")
    return (~frame.duplicated(subset=list(DEDUP_KEY), keep="first")).to_numpy()


def grouped_folds(groups, folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold index of every row under `GroupKFold`, so no group is ever split (post hoc).

    `shuffle=True, random_state=seed` mirrors the pre-registered `KFold(shuffle=True,
    random_state=seed)` of `crossfit_nuisance` exactly: the ONLY difference between the two
    fold schemes is then the grouping, which is what the sensitivity is measuring. (The
    unshuffled default would instead assign groups largest-first to the lightest fold, a
    different and size-dependent scheme, and would loop in Python over every one of the test
    half's ~6.2M feature-hash groups.)
    """
    groups = np.asarray(groups)
    gkf = GroupKFold(n_splits=int(folds), shuffle=True,
                     random_state=int(seed) % (2 ** 31))
    fold_of = np.full(len(groups), -1, dtype=np.int16)
    # X is only measured for its length by sklearn's splitter, so an empty-column array
    # keeps a 7M-row call from allocating a second feature matrix.
    blank = np.empty((len(groups), 0), dtype=np.int8)
    for f, (_fit_idx, out_idx) in enumerate(gkf.split(blank, groups=groups)):
        fold_of[out_idx] = f
    if (fold_of < 0).any():  # pragma: no cover - GroupKFold covers every row by construction
        raise ValueError("GroupKFold left rows unassigned")
    return fold_of


def crossfit_nuisance(X, t, y, folds: int = N_FOLDS, seed: int = SEED, groups=None):
    """Out-of-fold mu0/mu1, ungrouped (the pre-registered path) or grouped by `groups`.

    `groups=None` delegates to `upl.sim.crossfit_nuisance` untouched, so the pre-registered
    cross-fit stays byte-for-byte what it was. Passing `groups` (the feature hash) swaps the
    fold scheme for `GroupKFold`, keeping every duplicate feature vector out of the fold its
    twin's outcome model was fitted on; the LightGBM settings are the same `fit_classifier`
    call in both cases. Used only by the post hoc `sens-crossfit` sensitivity.
    """
    if groups is None:
        return _crossfit_kfold(X, t, y, folds=folds, seed=seed)

    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(t).astype(int)
    y = np.asarray(y).astype(int)
    if len(groups) != len(X):
        raise ValueError(f"groups has {len(groups)} entries for {len(X)} rows")

    mu0 = np.zeros(len(X))
    mu1 = np.zeros(len(X))
    fold_of = grouped_folds(groups, folds=folds, seed=seed)
    for f in range(int(folds)):
        out_mask = fold_of == f
        fit_idx = np.flatnonzero(~out_mask)
        out_idx = np.flatnonzero(out_mask)
        Xf, tf, yf = X[fit_idx], t[fit_idx], y[fit_idx]
        m1 = learners_mod.fit_classifier(Xf[tf == 1], yf[tf == 1], seed)
        m0 = learners_mod.fit_classifier(Xf[tf == 0], yf[tf == 0], seed)
        del Xf, tf, yf
        mu1[out_idx] = m1.proba1(X[out_idx])
        mu0[out_idx] = m0.proba1(X[out_idx])
        del m1, m0
    return mu0, mu1


def _score_frame(base: pd.DataFrame, X, t, y, seed: int) -> pd.DataFrame:
    """Attach cross-fitted mu0/mu1 and the AIPW scores under both propensity versions."""
    mu0, mu1 = crossfit_nuisance(X, t, y, folds=N_FOLDS, seed=seed)
    e_log = propensity_ehat(X)

    out = base.copy()
    out["mu0"] = mu0.astype(np.float32)
    out["mu1"] = mu1.astype(np.float32)
    out["e_hat_logistic"] = e_log.astype(np.float32)
    # float64 for the scores themselves: they are what every pre-registered number averages.
    out["aipw_logistic"] = aipw_scores(y, t, mu0, mu1, e_log)
    out["aipw_const"] = aipw_scores(y, t, mu0, mu1, CONST_E)
    return out


def score(models_dir, seed: int = SEED, repo_root: str = ".") -> dict:
    """Score the test half with every fitted ranker and write the two per-row parquets."""
    gate.require_preregistered(repo_root)  # FIRST: before the models, before any row

    models_dir = Path(models_dir)
    meta = json.loads((models_dir / META_NAME).read_text(encoding="utf-8"))
    rankers = {}
    for name in RANKER_NAMES:
        with open(models_dir / f"ranker_{name}.pkl", "rb") as fh:
            rankers[name] = pickle.load(fh)

    data = load_test_half(repo_root=repo_root)
    X = data["X"]
    t, y = data["treatment"], data["visit"]

    base = pd.DataFrame({
        "row": data["row"],
        "fhash": data["fhash"],
        "treatment": t,
        "visit": y,
        "conversion": data["conversion"],
    })
    for name, ranker in rankers.items():
        chunk = None if name == "random" else PREDICT_CHUNK
        t0 = time.perf_counter()
        base[f"priority_{name}"] = _predict(ranker, X, chunk=chunk).astype(np.float32)
        print(f"  scored {name} in {time.perf_counter() - t0:.1f}s", flush=True)
    del rankers  # ~1 GB of causal forest at n = 1,000,000; the nuisance cross-fit needs that room

    keep_all = _score_frame(base, X, t, y, seed)
    _require_under_data_processed(SCORES_PATH)
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    keep_all.to_parquet(SCORES_PATH, index=False)
    print(f"wrote {SCORES_PATH}: {len(keep_all)} rows", flush=True)

    n_rows = int(len(keep_all))
    ate_logistic = float(keep_all["aipw_logistic"].mean())
    ate_const = float(keep_all["aipw_const"].mean())
    del keep_all  # the dedup cross-fit needs the room more than this frame needs to stay alive

    # P12's dedup arm gets its OWN cross-fit, not a subset of the keep-all nuisance: the
    # 5-fold KFold the pre-registration fixes does not group by feature hash, so a duplicated
    # row can sit in the fold its twin's mu was fitted on. Re-cross-fitting on unique rows is
    # what makes the dedup arm an independent check of that rather than a reslice of it.
    first = dedup_first_mask(base)
    dedup = _score_frame(base[first].reset_index(drop=True), X[first], t[first], y[first], seed)
    _require_under_data_processed(DEDUP_SCORES_PATH)
    dedup.to_parquet(DEDUP_SCORES_PATH, index=False)
    print(f"wrote {DEDUP_SCORES_PATH}: {len(dedup)} rows", flush=True)

    result = {
        "n_rows": n_rows,
        "n_dedup_rows": int(len(dedup)),
        "dedup_dropped_share": float(1.0 - len(dedup) / n_rows),
        "ate_aipw_logistic": ate_logistic,
        "ate_aipw_const": ate_const,
        "ate_aipw_logistic_dedup": float(dedup["aipw_logistic"].mean()),
        "fit_n": int(meta.get("n", 0)),
    }

    from upl import experiments

    note = f"test half, gate open; models from {models_dir} (fit n={result['fit_n']})"
    logged = {
        "c1_score_n_rows": result["n_rows"],
        "c1_score_n_dedup_rows": result["n_dedup_rows"],
        "c1_score_dedup_dropped_share": result["dedup_dropped_share"],
        "c1_ate_aipw_logistic": result["ate_aipw_logistic"],
        "c1_ate_aipw_const": result["ate_aipw_const"],
        "c1_ate_aipw_logistic_dedup": result["ate_aipw_logistic_dedup"],
    }
    for metric, value in logged.items():
        experiments.log_run(ARM, metric, value, "baseline", notes=note)
    return result


# --------------------------------------------------------------------------------------
# eval: the pre-registered comparisons P1-P12
# --------------------------------------------------------------------------------------

RATE_METHOD = "qini"  # plan §2 / pre-reg §4: "RATE-Qini on AIPW scores"
PRIMARY_SCORE = "aipw_logistic"  # the pre-registered propensity (§7); const is P10's diagnostic
CONST_SCORE = "aipw_const"
ALPHA = 0.05  # pre-reg §4: "Holm-Bonferroni at alpha = 0.05 over the 9-test family P1-P9"
PREREG_B = 500  # pre-reg §4: "cluster bootstrap over the feature hash, B = 500"
UPLIFT_FRACS = (0.10, 0.30)  # P11: "uplift@10% and @30%"
PER_1000 = 1000.0  # P11 is reported in extra visits per 1,000 users targeted
TOST_MARGIN_FRAC = 0.25  # P10: "within +/-25% of the smallest Holm-family point difference"
CI_LEVEL = 0.95
TOST_LEVEL = 0.90  # P10 is an equivalence test on a 90% CI (two one-sided tests)

# Short names used in P11's metric names (p11_uplift10_cf, p11_uplift10_exposure).
P11_SHORT = {"causal_forest": "cf", "exposure": "exposure"}
P11_RANKERS = tuple(P11_SHORT)

# The Holm family, in the pre-registration's own order (§5). `comparator = None` means the
# comparator is *random targeting*, which RATE already encodes as zero: TOC subtracts the
# overall mean, i.e. exactly the expected score of a randomly chosen top-k, so "RATE != 0"
# IS the test against random targeting. That is also how the committed pre-registration
# operationalised the identical wording for the S1-null check (§6: "z-test of RATE-Qini
# against 0"). `priority_random`'s own RATE is reported beside it as the diagnostic that
# shows this zero is the right null.
HOLM_FAMILY = (
    ("p1", "causal_forest", "exposure", "delta_exp"),
    ("p2", "t_learner", "exposure", "delta_exp"),
    ("p3", "class_transform", "exposure", "delta_exp"),
    ("p4", "causal_forest", None, "delta_random"),
    ("p5", "t_learner", None, "delta_random"),
    ("p6", "class_transform", None, "delta_random"),
    ("p7", "causal_forest", "response", "delta_response"),
    ("p8", "t_learner", "response", "delta_response"),
    ("p9", "class_transform", "response", "delta_response"),
)

# Which rankers each arm needs. The primary arm carries all six (random included, as the
# diagnostic above); P10's constant-e arm and P12's dedup arm only ever appear inside the
# P1-P9 differences, which never rank by `random`, so they skip it and its bootstrap cost.
PRIMARY_RANKERS = RANKER_NAMES
SECONDARY_RANKERS = FIT_RANKERS

CRITEO_LABEL = "subsampled data, not real incrementality"
CRITEO_CITATION = ("Diemert, Betlei, Renaudin & Amini (2018), 'A Large Scale Benchmark for "
                   "Uplift Modeling', AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0")
STANDING_SENTENCES = (
    "Grouping prevents leakage between identical rows but does not identify users, so CIs may "
    "be too narrow if users recur with different vectors.",
    "With an e-hat this flat, AIPW is effectively regression adjustment.",
)
# Pre-registration §8 rule 5: restated wherever Delta_exp is reported as positive.
S6B_LIMITATION = (
    "Pre-registration §6a: S6b failed at both simulated sizes, so the positive direction of "
    "this estimand was never validated in simulation at n = 20,000-200,000 (only at the oracle "
    "level). A positive Delta_exp is reported with this limitation attached."
)


def _under(path, directory) -> bool:
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
    except ValueError:
        return False
    return True


def _load_eval_frame(path, rankers, label: str) -> dict:
    """The per-row scores written by `score`, as numpy arrays plus one sort order per ranker.

    The DataFrame is dropped as soon as the arrays are out: holding 7M rows x 9 columns and
    six 7M-element sort orders at once is the whole memory budget of this step. Sort
    orders are int32 (7M rows is far inside int32) because all six stay resident for the
    whole bootstrap.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `python -m upl.c1 score --models data/processed/c1_models` "
            f"before evaluating")
    columns = ["fhash", PRIMARY_SCORE, CONST_SCORE] + [f"priority_{n}" for n in rankers]
    frame = pd.read_parquet(path, columns=columns)

    data = {
        "label": label,
        "path": str(path),
        "fhash": frame["fhash"].to_numpy(),
        "logistic": frame[PRIMARY_SCORE].to_numpy(dtype=np.float64),
        "const": frame[CONST_SCORE].to_numpy(dtype=np.float64),
        "orders": {},
    }
    for name in rankers:
        priority = frame[f"priority_{name}"].to_numpy()
        data["orders"][name] = np.argsort(-priority, kind="stable").astype(np.int32)
        del priority
    del frame

    data["n_rows"] = int(len(data["fhash"]))
    data["n_clusters"] = int(pd.unique(data["fhash"]).size)
    return data


def _ranked_scores(data: dict, logistic_rankers, const_rankers) -> dict:
    """Each arm's AIPW scores, pre-sorted into each ranker's fixed rank order.

    Paid once per ranker-arm instead of once per resample. Gathering 7M float64s through a
    random permutation is cache-hostile and costs about as much as the rest of a
    `weighted_rate` call, so pre-sorting roughly halves a B = 500 run (measured: 19.3s per
    resample before, 10.4s after). The price is about 56 MB per ranker-arm -- roughly 620 MB
    for the primary arm's eleven -- which is why the keep-all arrays are dropped before the
    dedup arm is loaded.
    """
    ranked = {"logistic": {}, "const": {}}
    for name in logistic_rankers:
        ranked["logistic"][name] = data["logistic"][data["orders"][name]]
    for name in const_rankers:
        ranked["const"][name] = data["const"][data["orders"][name]]
    return ranked


def _rate_points(ranked_arm: dict, n_rows: int) -> dict:
    """RATE-Qini per ranker on the observed data (every row weight 1).

    Computed through `boot.weighted_rate` rather than `rate.rate` so the point estimate and
    the B bootstrap estimates come out of the same expression; at unit weights the two are
    algebraically identical (pinned by tests/unit/test_c1_eval.py).
    """
    ones = np.ones(n_rows, dtype=np.float64)
    return {name: float(boot.weighted_rate(None, s_o, ones, weight=RATE_METHOD))
            for name, s_o in ranked_arm.items()}


def _uplift_points(ranked_arm: dict, n_rows: int, rankers, fracs) -> dict:
    ones = np.ones(n_rows, dtype=np.float64)
    return {name: boot.weighted_uplift_at(None, ranked_arm[name], ones, fracs)
            for name in rankers}


def bootstrap_arms(data: dict, ranked: dict, B: int, seed: int, uplift_rankers=(),
                   fracs=UPLIFT_FRACS, progress_every: int = 25) -> dict:
    """The shared-resample cluster bootstrap over `fhash` (plan §2 "Uncertainty", P8).

    One weight array per resample serves every ranker and both propensity arms, so every
    difference this function feeds is paired: the population noise cancels and only the
    ranking (or the propensity version) differs. `boot.boot_weights` yields per-cluster draw
    counts instead of index arrays, which is what makes B = 500 over ~7M rows and ~6M
    clusters affordable on a shared laptop. Each ranker's weights are put into rank order
    once per resample and reused by both propensity arms and by uplift@k.
    """
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    logistic_rankers = tuple(ranked["logistic"])
    const_rankers = tuple(ranked["const"])
    out = {
        "logistic": {n: np.empty(B, dtype=float) for n in logistic_rankers},
        "const": {n: np.empty(B, dtype=float) for n in const_rankers},
        "uplift": {n: np.empty((B, len(fracs)), dtype=float) for n in uplift_rankers},
    }
    t0 = time.perf_counter()
    for b, w in enumerate(boot.boot_weights(data["fhash"], B, seed)):
        for name in logistic_rankers:
            w_o = w[data["orders"][name]]
            out["logistic"][name][b] = boot.weighted_rate(
                None, ranked["logistic"][name], w_o, weight=RATE_METHOD)
            if name in const_rankers:
                out["const"][name][b] = boot.weighted_rate(
                    None, ranked["const"][name], w_o, weight=RATE_METHOD)
            if name in uplift_rankers:
                out["uplift"][name][b] = boot.weighted_uplift_at(
                    None, ranked["logistic"][name], w_o, fracs)
        if b == 0 or (b + 1) % progress_every == 0 or b + 1 == B:
            print(f"  [{data['label']}] resample {b + 1}/{B} "
                  f"({time.perf_counter() - t0:.1f}s elapsed)", flush=True)
    return out


def _differences(points: dict, draws: dict) -> dict:
    """{comparison id: (point difference, per-resample differences)} for the P1-P9 family."""
    out = {}
    for pid, learner, comparator, _kind in HOLM_FAMILY:
        if comparator is None:  # vs random targeting, which RATE encodes as zero
            out[pid] = (points[learner], draws[learner])
        else:
            out[pid] = (points[learner] - points[comparator],
                        draws[learner] - draws[comparator])
    return out


def _se(draws) -> float:
    return float(np.std(np.asarray(draws, dtype=float), ddof=1))


def _test_row(pid: str, learner: str, comparator, kind: str, estimate: float, se: float) -> dict:
    # se == 0 can only happen on degenerate inputs (a constant score, or clusters that never
    # vary). Calling that "no evidence against the null" is the conservative reading; it is
    # never reached on the real test half, where every resample moves the estimate.
    p_raw = float(upl_stats.z_pvalue(estimate, se)) if se > 0 else 1.0
    # the z statistic is carried because p_raw underflows to exactly 0.0 past |z| ~ 38, which
    # is not a number anyone may print: the readout says "p < 1e-300" from z instead.
    z = float(estimate / se) if se > 0 else 0.0
    lo, hi = upl_stats.normal_ci(estimate, se, CI_LEVEL)
    return {
        "id": pid,
        "learner": learner,
        "comparator": comparator if comparator is not None else "random targeting (RATE = 0)",
        "metric": f"{pid}_{kind}",
        "estimate": float(estimate),
        "se": float(se),
        "z": z,
        "p_raw": p_raw,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def holm_family(points: dict, draws: dict) -> tuple:
    """The nine pre-registered tests with raw and Holm-adjusted p-values, in P1-P9 order."""
    diffs = _differences(points, draws)
    rows = []
    for pid, learner, comparator, kind in HOLM_FAMILY:
        estimate, dd = diffs[pid]
        rows.append(_test_row(pid, learner, comparator, kind, estimate, _se(dd)))

    adjusted = upl_stats.holm([r["p_raw"] for r in rows])
    for row, p in zip(rows, adjusted):
        row["p_holm"] = float(p)
        row["significant_holm"] = bool(p < ALPHA)
        row["family_size"] = len(HOLM_FAMILY)
    return rows, diffs


def pooling_diagnostic(primary_rows: list, primary_diffs: dict, const_diffs: dict) -> dict:
    """P10: is the logistic-vs-constant-e shift immaterial for P1-P9?

    The margin is 25% of the *smallest* Holm-family point difference in absolute value: a
    signed minimum would be negative whenever any difference is, which is not a margin, and
    the smallest difference is the one a shift could most easily overturn.
    """
    smallest = min(abs(r["estimate"]) for r in primary_rows)
    margin = TOST_MARGIN_FRAC * smallest

    shifts = []
    for row in primary_rows:
        pid = row["id"]
        shift = primary_diffs[pid][0] - const_diffs[pid][0]
        se = _se(primary_diffs[pid][1] - const_diffs[pid][1])
        lo, hi = upl_stats.normal_ci(shift, se, TOST_LEVEL)
        shifts.append({
            "id": pid,
            "shift": float(shift),
            "se": se,
            "ci_lo": lo,
            "ci_hi": hi,
            "immaterial": bool(upl_stats.tost(shift, se, margin)),
        })

    immaterial = all(s["immaterial"] for s in shifts)
    return {
        "margin": float(margin),
        "margin_source": (f"{TOST_MARGIN_FRAC:.0%} of the smallest Holm-family point "
                          f"difference (|{smallest:.8f}|)"),
        "ci_level": TOST_LEVEL,
        "shifts": shifts,
        "immaterial": immaterial,
        "verdict": "immaterial" if immaterial else "not shown immaterial",
    }


def uplift_section(points: dict, draws: dict, fracs=UPLIFT_FRACS) -> dict:
    """P11: uplift@10% and @30% in extra visits per 1,000, causal forest vs exposure ranker.

    The per-ranker value is the AIPW mean inside the targeted top-k, i.e. the extra visits a
    buyer would get per 1,000 users targeted at that budget -- the quantity plan §5 bullet 1
    is written around. The paired difference is reported beside it with its own CI.
    """
    out = {}
    for i, frac in enumerate(fracs):
        tag = f"uplift{int(round(frac * 100))}"
        values = {}
        for name in P11_RANKERS:
            est = float(points[name][i]) * PER_1000
            se = _se(draws[name][:, i] * PER_1000)
            lo, hi = upl_stats.normal_ci(est, se, CI_LEVEL)
            values[P11_SHORT[name]] = {"ranker": name, "per_1000": est, "se": se,
                                       "ci_lo": lo, "ci_hi": hi}
        diff = values["cf"]["per_1000"] - values["exposure"]["per_1000"]
        diff_se = _se((draws["causal_forest"][:, i] - draws["exposure"][:, i]) * PER_1000)
        lo, hi = upl_stats.normal_ci(diff, diff_se, CI_LEVEL)
        values["diff"] = {"ranker": "causal_forest - exposure", "per_1000": diff,
                          "se": diff_se, "ci_lo": lo, "ci_hi": hi}
        out[tag] = {"frac": float(frac), "unit": "extra visits per 1,000 targeted",
                    "values": values}
    return out


def _rate_block(points: dict, draws: dict) -> dict:
    block = {}
    for name, value in points.items():
        se = _se(draws[name])
        lo, hi = upl_stats.normal_ci(value, se, CI_LEVEL)
        block[name] = {"rate_qini": float(value), "se": se, "ci_lo": lo, "ci_hi": hi}
    return block


def _arm_result(data: dict, B: int, seed: int, primary: bool) -> dict:
    """RATE per ranker, the nine tests, and (primary arm only) the P10 and P11 sections."""
    logistic_rankers = PRIMARY_RANKERS if primary else SECONDARY_RANKERS
    const_rankers = SECONDARY_RANKERS if primary else ()
    uplift_rankers = P11_RANKERS if primary else ()

    ranked = _ranked_scores(data, logistic_rankers, const_rankers)
    points = _rate_points(ranked["logistic"], data["n_rows"])
    const_points = _rate_points(ranked["const"], data["n_rows"])
    uplift_points = _uplift_points(ranked["logistic"], data["n_rows"], uplift_rankers,
                                   UPLIFT_FRACS)

    draws = bootstrap_arms(data, ranked, B, seed, uplift_rankers, UPLIFT_FRACS)

    rows, diffs = holm_family(points, draws["logistic"])
    out = {
        "n_rows": data["n_rows"],
        "n_clusters": data["n_clusters"],
        "scores_path": data["path"],
        "ate_logistic": float(np.mean(data["logistic"])),
        "rate_qini": _rate_block(points, draws["logistic"]),
        "holm_family": rows,
    }
    if primary:
        const_rows, const_diffs = holm_family(const_points, draws["const"])
        out["ate_const"] = float(np.mean(data["const"]))
        out["rate_qini_const"] = {n: float(v) for n, v in const_points.items()}
        out["p10"] = pooling_diagnostic(rows, diffs, const_diffs)
        out["p11"] = uplift_section(uplift_points, draws["uplift"])
        out["_const_holm_family"] = const_rows  # kept out of the JSON: see _strip_private
    return out


def _flat_metrics(result: dict) -> dict:
    """Every number in the result, flattened to one metric name per number.

    The ledger rule is one row per number, read back by metric name, so
    this dict is both what gets logged and the JSON's own index of its numbers -- they cannot
    drift apart. Booleans are logged as 1/0 so that a check can read them.
    """
    m = {
        "c1_eval_B": result["B"],
        "c1_eval_n_rows": result["n_rows"],
        "c1_eval_n_clusters": result["n_clusters"],
        "c1_eval_ate_logistic": result["ate_logistic"],
        "c1_eval_ate_const": result["ate_const"],
    }
    for name, block in result["rate_qini"].items():
        m[f"rate_qini_{name}"] = block["rate_qini"]
        m[f"rate_qini_se_{name}"] = block["se"]
        m[f"rate_qini_ci_lo_{name}"] = block["ci_lo"]
        m[f"rate_qini_ci_hi_{name}"] = block["ci_hi"]
    for name, value in result["rate_qini_const"].items():
        m[f"rate_qini_const_{name}"] = value
    for row in result["holm_family"]:
        m[row["metric"]] = row["estimate"]
        m[f"{row['id']}_se"] = row["se"]
        m[f"{row['id']}_z"] = row["z"]
        m[f"{row['id']}_p_raw"] = row["p_raw"]
        m[f"{row['id']}_p_holm"] = row["p_holm"]
        m[f"{row['id']}_ci_lo"] = row["ci_lo"]
        m[f"{row['id']}_ci_hi"] = row["ci_hi"]

    p10 = result["p10"]
    m["p10_margin"] = p10["margin"]
    m["p10_immaterial"] = 1.0 if p10["immaterial"] else 0.0
    for shift in p10["shifts"]:
        m[f"p10_shift_{shift['id']}"] = shift["shift"]
        m[f"p10_shift_se_{shift['id']}"] = shift["se"]
        m[f"p10_shift_ci_lo_{shift['id']}"] = shift["ci_lo"]
        m[f"p10_shift_ci_hi_{shift['id']}"] = shift["ci_hi"]
        m[f"p10_immaterial_{shift['id']}"] = 1.0 if shift["immaterial"] else 0.0

    for tag, section in result["p11"].items():
        for short, entry in section["values"].items():
            m[f"p11_{tag}_{short}"] = entry["per_1000"]
            m[f"p11_{tag}_{short}_se"] = entry["se"]
            m[f"p11_{tag}_{short}_ci_lo"] = entry["ci_lo"]
            m[f"p11_{tag}_{short}_ci_hi"] = entry["ci_hi"]

    dedup = result["p12_dedup"]
    m["dedup_n_rows"] = dedup["n_rows"]
    m["dedup_n_clusters"] = dedup["n_clusters"]
    m["dedup_ate_logistic"] = dedup["ate_logistic"]
    for name, block in dedup["rate_qini"].items():
        m[f"dedup_rate_qini_{name}"] = block["rate_qini"]
        m[f"dedup_rate_qini_se_{name}"] = block["se"]
    for row in dedup["holm_family"]:
        m[f"dedup_{row['metric']}"] = row["estimate"]
        m[f"dedup_{row['id']}_se"] = row["se"]
        m[f"dedup_{row['id']}_z"] = row["z"]
        m[f"dedup_{row['id']}_p_raw"] = row["p_raw"]
        m[f"dedup_{row['id']}_p_holm"] = row["p_holm"]
        m[f"dedup_{row['id']}_ci_lo"] = row["ci_lo"]
        m[f"dedup_{row['id']}_ci_hi"] = row["ci_hi"]
    return m


def _summary_table(result: dict) -> pd.DataFrame:
    """The P1-P9 table, as it would be published, for `upl.publish.check_table` to vet."""
    return pd.DataFrame([{
        "comparison": row["id"],
        "learner": row["learner"],
        "comparator": row["comparator"],
        "estimate": row["estimate"],
        "se": row["se"],
        "p_raw": row["p_raw"],
        "p_holm": row["p_holm"],
    } for row in result["holm_family"]])


def _strip_private(obj):
    """Drop keys beginning with '_' (intermediate arrays and working rows) before writing."""
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def evaluate(B: int, out, seed: int = SEED, repo_root: str = ".") -> dict:
    """P1-P12 on the scored test half: RATE, cluster bootstrap, Holm, TOST, uplift@k, dedup.

    Reads only the two parquets `score` wrote. They are derived from the gated test half, so
    the gate is checked first here too -- gates are never bypassed, and nothing about this
    step may run against a pre-registration that has been edited since the scores were made.
    """
    gate.require_preregistered(repo_root)
    out = Path(out)
    # checked before the 500 MB load, not inside the bootstrap: the full run is a compute
    # task and a bad --B should fail in the first second, not after the parquet is read.
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    t_start = time.perf_counter()
    data = _load_eval_frame(SCORES_PATH, PRIMARY_RANKERS, "keep-all")
    print(f"loaded {data['n_rows']} rows / {data['n_clusters']} clusters from "
          f"{data['path']} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    result = _arm_result(data, B, seed, primary=True)
    del data  # the dedup arm needs the room: its own 6M rows and five sort orders

    dedup = _load_eval_frame(DEDUP_SCORES_PATH, SECONDARY_RANKERS, "dedup")
    print(f"loaded {dedup['n_rows']} dedup rows / {dedup['n_clusters']} clusters from "
          f"{dedup['path']}", flush=True)
    result["p12_dedup"] = _arm_result(dedup, B, seed, primary=False)
    result["p12_dedup"]["note"] = (
        "P12: P1-P9 re-run on one row per (feature vector, treatment, visit, conversion), with "
        "its own 5-fold cross-fit. Co-reported always; keep-all is primary.")
    del dedup

    result.update({
        "B": int(B),
        "seed": int(seed),
        "rate_method": RATE_METHOD,
        "alpha": ALPHA,
        "holm_family_size": len(HOLM_FAMILY),
        "primary_propensity": PRIMARY_SCORE,
        "const_propensity": {"column": CONST_SCORE, "e": CONST_E},
        "label": CRITEO_LABEL,
        "citation": CRITEO_CITATION,
        "standing_sentences": list(STANDING_SENTENCES),
        "seconds": round(time.perf_counter() - t_start, 1),
    })

    # Pre-registration §8 rule 5: the S6b limitation travels with a positive headline.
    p1 = next(r for r in result["holm_family"] if r["id"] == "p1")
    result["s6b_limitation_applies"] = bool(p1["estimate"] > 0)
    result["s6b_limitation"] = S6B_LIMITATION if p1["estimate"] > 0 else ""

    result["metrics"] = _flat_metrics(result)

    publish.check_table(_summary_table(result))  # no ids, no cell under 100, before writing
    payload = _strip_private(result)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}: {len(result['metrics'])} numbers", flush=True)

    if _under(out, RESULTS_DIR):
        from upl import experiments

        if B != PREREG_B:
            # not blocked: a sensitivity run at another B is legitimate. But the ledger must
            # not quietly carry non-pre-registered standard errors as if they were the ones
            # §4 fixes, so it is said out loud and B travels in every row's notes.
            print(f"WARNING: the pre-registration fixes B = {PREREG_B}; logging a B = {B} run "
                  f"to {out} is a departure and must be reported as one", flush=True)
        note = (f"B={B} shared cluster bootstrap over fhash, seed {seed}; "
                f"scores from {SCORES_PATH}; {CRITEO_LABEL}")
        for metric, value in result["metrics"].items():
            experiments.log_run(ARM, metric, value, "baseline", notes=note)
        print(f"logged {len(result['metrics'])} rows to results/experiments.csv", flush=True)
    else:
        print(f"{out} is not under {RESULTS_DIR}/: smoke run, nothing logged", flush=True)
    return result


# --------------------------------------------------------------------------------------
# sens-crossfit: the GroupKFold-by-feature-hash nuisance sensitivity (post hoc). The finding:
# the AIPW ATE is 0.007496 against a raw
# test-half difference in visit rates of 0.010430, about 14 standard errors apart, and the
# cross-fitted mu1 averages 0.0485 on treated rows but 0.0444 on control rows. Either duplicate
# feature vectors leak their own arm's outcome through the pre-registered UNGROUPED 5-fold
# KFold, or the arms really are imbalanced on outcome-predictive features. Grouping the folds by
# the feature hash removes the first cause and leaves the second, so the two schemes side by
# side separate them. POST HOC: the pre-registered numbers are not touched by any of it.
# --------------------------------------------------------------------------------------

POST_HOC = "post hoc"
SENS_B = 200  # fixed before the run: `sens-crossfit --B 200`
SENS_GKF_SCORES_PATH = Path("data/processed/c1_scores_gkf.parquet")
SENS_GKF_COLUMNS = ("row", "fhash", "treatment", "visit", "mu0", "mu1", "e_hat_logistic",
                    "aipw_logistic")
# P1-P3 only (the Delta_exp family): the three uplift learners against the exposure ranker.
SENS_RANKERS = ("causal_forest", "t_learner", "class_transform", "exposure")
SENS_FAMILY = (("p1", "causal_forest"), ("p2", "t_learner"), ("p3", "class_transform"))
SENS_SCHEMES = {
    "kf": "KFold(5, shuffle=True) -- the pre-registered scheme, not grouped",
    "gkf": "GroupKFold(5, shuffle=True) grouped by the feature-vector hash",
}
SENS_NOTE = (
    "Both schemes use the same LightGBM nuisance settings, the same five folds' worth of fits "
    "and the same clipped logistic e-hat; only the fold membership differs. The raw difference "
    "in visit rates is a property of the data, so it is shared by both.")


def _load_sens_frame(path, limit=None, seed: int = SEED, columns=None) -> pd.DataFrame:
    """The pre-registered per-row scores, optionally cut to a seeded `limit`-row subsample.

    The rankers are never refitted here: their priorities come straight out of the parquet
    `score` wrote, so this sensitivity moves exactly one thing, the nuisance fold scheme.
    `columns=None` reads what the two nuisance sensitivities need; `refit` passes a shorter
    list, because on the 7M-row half every unread column is about 30-60 MB not held.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `python -m upl.c1 score --models data/processed/c1_models` "
            f"before the cross-fit sensitivity")
    if columns is None:
        columns = (["row", "fhash", "treatment", "visit", "mu0", "mu1", "e_hat_logistic",
                    PRIMARY_SCORE] + [f"priority_{n}" for n in SENS_RANKERS])
    columns = list(columns)
    frame = pd.read_parquet(path, columns=columns)

    if limit is not None:
        limit = int(limit)
        if limit < 2:
            raise ValueError(f"--limit must be at least 2 rows, got {limit}")
        if limit > len(frame):
            raise ValueError(f"--limit {limit} exceeds the scored half ({len(frame)} rows)")
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(frame), size=limit, replace=False)
        pick.sort()  # keep the parquet's row order, so the feature gather reads in order
        frame = frame.iloc[pick].reset_index(drop=True)
    return frame


def _arm_block(t_mask, mu0, mu1, scores, raw_diff: float, raw_se: float) -> dict:
    """One fold scheme's nuisance report: the AIPW ATE and the per-arm mu means."""
    ate = float(np.mean(scores))
    gap = raw_diff - ate
    return {
        "ate_aipw": ate,
        "mu1_treated": float(mu1[t_mask].mean()),
        "mu1_control": float(mu1[~t_mask].mean()),
        "mu0_treated": float(mu0[t_mask].mean()),
        "mu0_control": float(mu0[~t_mask].mean()),
        "raw_minus_ate": float(gap),
        "raw_minus_ate_in_se": float(gap / raw_se) if raw_se > 0 else 0.0,
    }


def _sens_delta(estimate: float, draws) -> dict:
    """A post hoc Delta_exp line: point, bootstrap SE, z and a normal 95% interval.

    No p-value and no Holm adjustment: P1-P3 were tested once, in the pre-registered run.
    This is the same estimand computed under a different nuisance fold scheme, reported as a
    sensitivity beside it, and a second family of p-values would invite reading it as a
    second test.
    """
    se = _se(draws)
    lo, hi = upl_stats.normal_ci(estimate, se, CI_LEVEL)
    return {
        "estimate": float(estimate),
        "se": se,
        "z": float(estimate / se) if se > 0 else 0.0,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def sens_summary(frame: pd.DataFrame, mu0_gkf, mu1_gkf, aipw_gkf, B: int, seed: int,
                 progress_every: int = 25) -> dict:
    """The two fold schemes side by side, paired on one shared feature-hash bootstrap.

    Pure: it takes the pre-registered per-row frame plus the grouped cross-fit's three arrays
    and returns the whole report, so every number in it is checkable on synthetic data
    (tests/unit/test_c1_sens_crossfit.py). One set of cluster weights per resample serves both
    schemes and all four rankers, which is what makes "did P1-P3 move?" a paired question
    rather than two noisy numbers subtracted.
    """
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    t_mask = frame["treatment"].to_numpy() == 1
    y = frame["visit"].to_numpy(dtype=np.float64)
    fhash = frame["fhash"].to_numpy()
    n_rows = int(len(frame))

    arms_in = {
        "kf": (frame["mu0"].to_numpy(dtype=np.float64),
               frame["mu1"].to_numpy(dtype=np.float64),
               frame[PRIMARY_SCORE].to_numpy(dtype=np.float64)),
        "gkf": (np.asarray(mu0_gkf, dtype=np.float64),
                np.asarray(mu1_gkf, dtype=np.float64),
                np.asarray(aipw_gkf, dtype=np.float64)),
    }

    # the raw difference in observed visit rates: the quantity the AIPW ATE is checked against
    idx_t = np.flatnonzero(t_mask)
    idx_c = np.flatnonzero(~t_mask)
    if len(idx_t) == 0 or len(idx_c) == 0:
        raise ValueError("the raw difference needs rows in both arms")
    y_t, y_c = y[idx_t], y[idx_c]
    raw_diff = float(y_t.mean() - y_c.mean())
    raw_se = float(np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c)))

    orders = {}
    ranked = {"kf": {}, "gkf": {}}
    for name in SENS_RANKERS:
        priority = frame[f"priority_{name}"].to_numpy()
        orders[name] = np.argsort(-priority, kind="stable").astype(np.int32)
        del priority
        for arm, (_m0, _m1, scores) in arms_in.items():
            ranked[arm][name] = scores[orders[name]]

    ones = np.ones(n_rows, dtype=np.float64)
    points = {arm: {name: float(boot.weighted_rate(None, ranked[arm][name], ones,
                                                   weight=RATE_METHOD))
                    for name in SENS_RANKERS}
              for arm in arms_in}

    draws = {arm: {name: np.empty(B, dtype=float) for name in SENS_RANKERS} for arm in arms_in}
    raw_draws = np.empty(B, dtype=float)
    t0 = time.perf_counter()
    for b, w in enumerate(boot.boot_weights(fhash, B, seed)):
        for name in SENS_RANKERS:
            w_o = w[orders[name]]
            for arm in arms_in:
                draws[arm][name][b] = boot.weighted_rate(
                    None, ranked[arm][name], w_o, weight=RATE_METHOD)
        w_t, w_c = w[idx_t], w[idx_c]
        raw_draws[b] = (float(np.dot(w_t, y_t)) / float(w_t.sum())
                        - float(np.dot(w_c, y_c)) / float(w_c.sum()))
        if b == 0 or (b + 1) % progress_every == 0 or b + 1 == B:
            print(f"  [sens-crossfit] resample {b + 1}/{B} "
                  f"({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

    arms = {}
    for arm, (mu0, mu1, scores) in arms_in.items():
        block = _arm_block(t_mask, mu0, mu1, scores, raw_diff, raw_se)
        block["fold_scheme"] = SENS_SCHEMES[arm]
        block["rate_qini"] = {name: points[arm][name] for name in SENS_RANKERS}
        block["delta_exp"] = {
            pid: _sens_delta(points[arm][learner] - points[arm]["exposure"],
                             draws[arm][learner] - draws[arm]["exposure"])
            for pid, learner in SENS_FAMILY}
        arms[arm] = block

    gkf_minus_kf = {}
    for pid, learner in SENS_FAMILY:
        point = ((points["gkf"][learner] - points["gkf"]["exposure"])
                 - (points["kf"][learner] - points["kf"]["exposure"]))
        dd = ((draws["gkf"][learner] - draws["gkf"]["exposure"])
              - (draws["kf"][learner] - draws["kf"]["exposure"]))
        gkf_minus_kf[pid] = _sens_delta(point, dd)

    result = {
        "label": POST_HOC,
        "finding": "AIPW 0.007496 vs raw 0.010430 on the test half",
        "note": SENS_NOTE,
        "B": int(B),
        "seed": int(seed),
        "folds": int(N_FOLDS),
        "rate_method": RATE_METHOD,
        "n_rows": n_rows,
        "n_clusters": int(pd.unique(fhash).size),
        "n_treated": int(len(idx_t)),
        "n_control": int(len(idx_c)),
        "raw_difference": {
            "estimate": raw_diff,
            "se": raw_se,
            "se_kind": "independent-rows SE of a difference in two means",
            "se_cluster": _se(raw_draws),
            "visit_rate_treated": float(y_t.mean()),
            "visit_rate_control": float(y_c.mean()),
        },
        "arms": arms,
        "gkf_minus_kf": gkf_minus_kf,
        "criteo_label": CRITEO_LABEL,
        "citation": CRITEO_CITATION,
    }
    result["metrics"] = _sens_metrics(result)
    return result


def _sens_metrics(result: dict) -> dict:
    """Every number in the report, under its `fx_` metric name."""
    m = {
        "fx_c1_sens_n_rows": result["n_rows"],
        "fx_c1_sens_n_clusters": result["n_clusters"],
        "fx_c1_sens_B": result["B"],
        "fx_c1_raw_diff": result["raw_difference"]["estimate"],
        "fx_c1_raw_diff_se": result["raw_difference"]["se"],
        "fx_c1_raw_diff_se_cluster": result["raw_difference"]["se_cluster"],
    }
    for arm, block in result["arms"].items():
        m[f"fx_c1_{arm}_ate_aipw"] = block["ate_aipw"]
        for key in ("mu1_treated", "mu1_control", "mu0_treated", "mu0_control"):
            m[f"fx_c1_{arm}_{key}"] = block[key]
        m[f"fx_c1_{arm}_raw_minus_ate"] = block["raw_minus_ate"]
        m[f"fx_c1_{arm}_raw_minus_ate_in_se"] = block["raw_minus_ate_in_se"]
        for name, value in block["rate_qini"].items():
            m[f"fx_c1_{arm}_rate_qini_{name}"] = value
        for pid, entry in block["delta_exp"].items():
            m[f"fx_c1_{arm}_{pid}_delta_exp"] = entry["estimate"]
            m[f"fx_c1_{arm}_{pid}_delta_exp_se"] = entry["se"]
            m[f"fx_c1_{arm}_{pid}_delta_exp_ci_lo"] = entry["ci_lo"]
            m[f"fx_c1_{arm}_{pid}_delta_exp_ci_hi"] = entry["ci_hi"]
    for pid, entry in result["gkf_minus_kf"].items():
        m[f"fx_c1_gkf_minus_kf_{pid}_delta_exp"] = entry["estimate"]
        m[f"fx_c1_gkf_minus_kf_{pid}_delta_exp_se"] = entry["se"]
    return m


def _sens_table(result: dict) -> pd.DataFrame:
    """The side-by-side table as it would be published, for `upl.publish.check_table` to vet."""
    rows = []
    for arm, block in result["arms"].items():
        row = {"scheme": arm, "fold_scheme": block["fold_scheme"],
               "ate_aipw": block["ate_aipw"]}
        row.update({key: block[key] for key in
                    ("mu1_treated", "mu1_control", "mu0_treated", "mu0_control")})
        for pid, entry in block["delta_exp"].items():
            row[f"{pid}_delta_exp"] = entry["estimate"]
            row[f"{pid}_se"] = entry["se"]
        rows.append(row)
    return pd.DataFrame(rows)


def sens_crossfit(B: int = SENS_B, out=None, limit=None, seed: int = SEED,
                  repo_root: str = ".") -> dict:
    """Re-cross-fit mu0/mu1 with folds grouped by the feature hash and report both schemes.

    Gate first, then the pre-registered per-row scores (never a refitted ranker), then one
    grouped cross-fit, then one shared bootstrap over both schemes. `--limit` makes it a smoke
    run: output stays under data/processed/, the real `c1_scores_gkf.parquet` is left alone and
    nothing is logged.
    """
    gate.require_preregistered(repo_root)  # FIRST: before the scores, before any feature
    if out is None:
        raise ValueError("sens-crossfit needs an --out path")
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    out = Path(out)
    if limit is not None:
        # a smoke run must not be mistakable for a result: its JSON stays off results/ too
        _require_under_data_processed(out)
        gkf_path = out.with_name(f"{out.stem}_scores.parquet")
    else:
        gkf_path = SENS_GKF_SCORES_PATH
    _require_under_data_processed(gkf_path)

    t_start = time.perf_counter()
    frame = _load_sens_frame(SCORES_PATH, limit, seed)
    print(f"loaded {len(frame)} rows from {SCORES_PATH}"
          f"{f' (seeded --limit {limit} subsample)' if limit is not None else ''} "
          f"({time.perf_counter() - t_start:.1f}s)", flush=True)

    t = frame["treatment"].to_numpy()
    y = frame["visit"].to_numpy()
    X = _gather_features(frame["row"].to_numpy())
    t0 = time.perf_counter()
    mu0, mu1 = crossfit_nuisance(X, t, y, folds=N_FOLDS, seed=seed,
                                 groups=frame["fhash"].to_numpy())
    print(f"  grouped cross-fit done in {time.perf_counter() - t0:.1f}s", flush=True)
    del X  # 672 MB of float64 features on the real half; the bootstrap needs the room

    e_hat = frame["e_hat_logistic"].to_numpy(dtype=np.float64)
    scores = aipw_scores(y, t, mu0, mu1, e_hat)

    gkf_frame = pd.DataFrame({
        "row": frame["row"].to_numpy(),
        "fhash": frame["fhash"].to_numpy(),
        "treatment": t,
        "visit": y,
        "mu0": mu0.astype(np.float32),
        "mu1": mu1.astype(np.float32),
        "e_hat_logistic": e_hat.astype(np.float32),
        "aipw_logistic": scores,
    })[list(SENS_GKF_COLUMNS)]
    gkf_path.parent.mkdir(parents=True, exist_ok=True)
    gkf_frame.to_parquet(gkf_path, index=False)
    print(f"wrote {gkf_path}: {len(gkf_frame)} rows", flush=True)
    del gkf_frame

    result = sens_summary(frame, mu0, mu1, scores, B, seed)
    result["limit"] = int(limit) if limit is not None else None
    result["scores_path"] = str(SCORES_PATH)
    result["gkf_scores_path"] = str(gkf_path)
    result["seconds"] = round(time.perf_counter() - t_start, 1)

    publish.check_table(_sens_table(result))  # no ids, before anything is written
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}: {len(result['metrics'])} numbers", flush=True)

    _log_sens(result, out, limit)
    return result


def _log_sens(result: dict, out: Path, limit) -> None:
    """Log only a full run written under results/."""
    if limit is not None:
        print(f"--limit {limit} is a smoke run: nothing logged", flush=True)
        return
    if not _under(out, RESULTS_DIR):
        print(f"{out} is not under {RESULTS_DIR}/: nothing logged", flush=True)
        return

    from upl import experiments

    if result["B"] != SENS_B:
        print(f"WARNING: B = {SENS_B} was fixed in advance for this sensitivity; "
              f"logging a B = {result['B']} run is a departure from it", flush=True)
    note = (f"{POST_HOC}; GroupKFold({result['folds']}) by feature hash vs the pre-registered "
            f"KFold, B={result['B']} shared cluster bootstrap over the feature hash, "
            f"seed {result['seed']}; scores from {result['scores_path']}; {CRITEO_LABEL}")
    for metric, value in result["metrics"].items():
        experiments.log_run(ARM, metric, value, "baseline", notes=note)
    print(f"logged {len(result['metrics'])} rows to results/experiments.csv", flush=True)


# --------------------------------------------------------------------------------------
# sens-propensity: the flexible-propensity sensitivity (post hoc). The finding: the
# pre-registered propensity is an L2-logistic model whose clipped
# e-hat spans only 0.845897-0.875354, so P10 compared two nearly identical FLAT propensities and
# cannot show that the headline is independent of the propensity version. A flexible LightGBM
# classifier of treatment on the features has AUC 0.510, a top-decile treated share of 0.869
# against about 0.846 elsewhere, and an upper tail near 0.99: assignment is more uneven than the
# logistic model can express. This command cross-fits that flexible propensity and reports the
# diagnostics, IPW with no outcome model, AIPW against the primary mu0/mu1, and P1-P3 Delta_exp
# beside the pre-registered version. POST HOC: no pre-registered number is touched by any of it.
# --------------------------------------------------------------------------------------

FLEXPS_B = 200  # fixed before the run: `sens-propensity --B 200`
FLEXPS_FOLDS = 2  # ... "2-fold cross-fit with folds grouped by fhash"
FLEXPS_CLIP = (0.01, 0.99)  # ... "clipped [0.01, 0.99]"
FLEXPS_TOP_FRAC = 0.10  # "treated share in the top decile and in the other nine"
FLEXPS_VERSIONS = {
    "logistic": ("L2-logistic + isotonic (A0), clipped to the pre-registered 1st/99th "
                 "percentiles -- the pre-registered propensity"),
    "flexps": (f"LightGBM at library defaults, {FLEXPS_FOLDS}-fold cross-fit with folds grouped "
               f"by the feature-vector hash, clipped to {list(FLEXPS_CLIP)}"),
}
FLEXPS_NOTE = (
    "Both versions are scored on the same rows with the same primary outcome models and the "
    "same ranker priorities; only e changes. The raw difference in visit rates uses no "
    "propensity at all, so it is shared by both. IPW is the Horvitz-Thompson difference of "
    "inverse-probability-weighted means, with no outcome model; the self-normalised (Hajek) "
    "variant is reported beside it because clipping at 0.01 gives a single row a weight of 100.")


def crossfit_propensity(X, t, groups, folds: int = FLEXPS_FOLDS, seed: int = SEED) -> np.ndarray:
    """Out-of-fold P(T = 1 | X) from LightGBM, with the folds grouped by `groups`.

    Returned UNCLIPPED: the raw range is the diagnostic the finding is about (the logistic
    e-hat's 0.846-0.875 against this model's tails), and clipping it here would hide exactly
    that. Callers clip to `FLEXPS_CLIP` before dividing by it.

    Grouping matters more here than for the outcome models: twins share a feature vector, so an
    ungrouped fold would let the model memorise its twin's realised arm and return a propensity
    that is partly the answer. `learners.fit_classifier` is the same LightGBM call the nuisance
    cross-fit uses (num_threads 4, fixed random_state, library defaults otherwise), so "flexible"
    means the model class, not a tuned model. X is left float32: `fit_classifier` makes its own
    float64 copy of the fold it fits on, which on the real half is half the memory of converting
    all 7M rows up front.
    """
    X = np.asarray(X)
    t = np.asarray(t).astype(int)
    if len(groups) != len(X):
        raise ValueError(f"groups has {len(groups)} entries for {len(X)} rows")

    e = np.zeros(len(X), dtype=np.float64)
    fold_of = grouped_folds(groups, folds=folds, seed=seed)
    for f in range(int(folds)):
        out_mask = fold_of == f
        fit_idx = np.flatnonzero(~out_mask)
        out_idx = np.flatnonzero(out_mask)
        model = learners_mod.fit_classifier(X[fit_idx], t[fit_idx], seed)
        e[out_idx] = model.proba1(X[out_idx])
        del model
        print(f"  propensity fold {f + 1}/{int(folds)} done", flush=True)
    return e


def _propensity_block(e_raw, t_mask, top_frac: float = FLEXPS_TOP_FRAC) -> dict:
    """One propensity version's diagnostics: AUC, range, and the decile split of treated share.

    Everything here is computed on the cross-fitted e BEFORE clipping, because clipping is a
    monotone transform: it cannot change the AUC's ranking or which rows are in the top decile,
    but it would replace the reported range by the clip bounds themselves.
    """
    e_raw = np.asarray(e_raw, dtype=np.float64)
    t = np.asarray(t_mask).astype(float)
    n = len(e_raw)
    n_top = int(n * top_frac)
    if n_top < 1 or n_top >= n:
        raise ValueError(f"a top-decile split needs at least 10 rows, got {n}")

    order = np.argsort(-e_raw, kind="stable")
    top, rest = order[:n_top], order[n_top:]
    top_share = float(t[top].mean())
    rest_share = float(t[rest].mean())

    e_clipped = np.clip(e_raw, *FLEXPS_CLIP)
    return {
        "auc": float(roc_auc_score(t, e_raw)),
        "e_min": float(e_raw.min()),
        "e_max": float(e_raw.max()),
        "e_mean": float(e_raw.mean()),
        "e_sd": float(e_raw.std(ddof=1)),
        "e_clipped_min": float(e_clipped.min()),
        "e_clipped_max": float(e_clipped.max()),
        "clipped_share": float(np.mean((e_raw < FLEXPS_CLIP[0]) | (e_raw > FLEXPS_CLIP[1]))),
        "top_decile_rows": int(n_top),
        "top_decile_treated_share": top_share,
        "rest_treated_share": rest_share,
        "top_decile_minus_rest": top_share - rest_share,
    }


def _estimator_block(y, t, mu0, mu1, e_clipped, prereg_scores=None) -> dict:
    """IPW with no outcome model, its self-normalised variant, and AIPW with the primary mu."""
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e_clipped, dtype=np.float64)
    w_t, w_c = t / e, (1.0 - t) / (1.0 - e)
    aipw_ate = (float(np.mean(prereg_scores)) if prereg_scores is not None
                else float(np.mean(aipw_scores(y, t, mu0, mu1, e))))
    return {
        "ipw_ate": float(np.mean(w_t * y) - np.mean(w_c * y)),
        "ipw_ate_hajek": float(np.dot(w_t, y) / w_t.sum() - np.dot(w_c, y) / w_c.sum()),
        "aipw_ate": aipw_ate,
    }


def sens_propensity_summary(frame: pd.DataFrame, e_flex, B: int, seed: int,
                            progress_every: int = 25) -> dict:
    """The two propensity versions side by side, paired on one shared feature-hash bootstrap.

    Pure: it takes the pre-registered per-row frame plus the cross-fitted flexible propensity
    and returns the whole report, so every number in it is checkable on synthetic data with a
    planted propensity (tests/unit/test_c1_sens_propensity.py). One set of cluster weights per
    resample serves both versions and all four rankers, which is what makes "did P1-P3 move?"
    a paired question rather than two noisy numbers subtracted.
    """
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    t_mask = frame["treatment"].to_numpy() == 1
    t = t_mask.astype(np.float64)
    y = frame["visit"].to_numpy(dtype=np.float64)
    mu0 = frame["mu0"].to_numpy(dtype=np.float64)
    mu1 = frame["mu1"].to_numpy(dtype=np.float64)
    fhash = frame["fhash"].to_numpy()
    n_rows = int(len(frame))

    e_raw = {
        "logistic": frame["e_hat_logistic"].to_numpy(dtype=np.float64),
        "flexps": np.asarray(e_flex, dtype=np.float64),
    }
    if len(e_raw["flexps"]) != n_rows:
        raise ValueError(f"e_flex has {len(e_raw['flexps'])} entries for {n_rows} rows")

    idx_t = np.flatnonzero(t_mask)
    idx_c = np.flatnonzero(~t_mask)
    if len(idx_t) == 0 or len(idx_c) == 0:
        raise ValueError("the raw difference and the AUC need rows in both arms")
    y_t, y_c = y[idx_t], y[idx_c]
    raw_diff = float(y_t.mean() - y_c.mean())
    raw_se = float(np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c)))

    # the flexible AIPW scores: the primary mu0/mu1 reused unchanged, only e swapped
    e_clipped = {k: np.clip(v, *FLEXPS_CLIP) for k, v in e_raw.items()}
    scores = {
        "logistic": frame[PRIMARY_SCORE].to_numpy(dtype=np.float64),
        "flexps": aipw_scores(y, t, mu0, mu1, e_clipped["flexps"]),
    }
    propensity = {k: _propensity_block(e_raw[k], t_mask) for k in e_raw}
    for name, block in propensity.items():
        block["model"] = FLEXPS_VERSIONS[name]
    estimators = {
        name: _estimator_block(y, t, mu0, mu1, e_clipped[name],
                               prereg_scores=scores[name] if name == "logistic" else None)
        for name in e_raw}

    orders = {}
    ranked = {name: {} for name in e_raw}
    for ranker in SENS_RANKERS:
        priority = frame[f"priority_{ranker}"].to_numpy()
        orders[ranker] = np.argsort(-priority, kind="stable").astype(np.int32)
        del priority
        for name in e_raw:
            ranked[name][ranker] = scores[name][orders[ranker]]

    ones = np.ones(n_rows, dtype=np.float64)
    points = {name: {ranker: float(boot.weighted_rate(None, ranked[name][ranker], ones,
                                                      weight=RATE_METHOD))
                     for ranker in SENS_RANKERS}
              for name in e_raw}

    draws = {name: {ranker: np.empty(B, dtype=float) for ranker in SENS_RANKERS}
             for name in e_raw}
    t0 = time.perf_counter()
    for b, w in enumerate(boot.boot_weights(fhash, B, seed)):
        for ranker in SENS_RANKERS:
            w_o = w[orders[ranker]]
            for name in e_raw:
                draws[name][ranker][b] = boot.weighted_rate(
                    None, ranked[name][ranker], w_o, weight=RATE_METHOD)
        if b == 0 or (b + 1) % progress_every == 0 or b + 1 == B:
            print(f"  [sens-propensity] resample {b + 1}/{B} "
                  f"({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

    arms = {}
    for name in e_raw:
        arms[name] = {
            "propensity_version": FLEXPS_VERSIONS[name],
            "rate_qini": {ranker: points[name][ranker] for ranker in SENS_RANKERS},
            "delta_exp": {
                pid: _sens_delta(points[name][learner] - points[name]["exposure"],
                                 draws[name][learner] - draws[name]["exposure"])
                for pid, learner in SENS_FAMILY},
        }

    flexps_minus_logistic = {}
    for pid, learner in SENS_FAMILY:
        point = ((points["flexps"][learner] - points["flexps"]["exposure"])
                 - (points["logistic"][learner] - points["logistic"]["exposure"]))
        dd = ((draws["flexps"][learner] - draws["flexps"]["exposure"])
              - (draws["logistic"][learner] - draws["logistic"]["exposure"]))
        flexps_minus_logistic[pid] = _sens_delta(point, dd)

    result = {
        "label": POST_HOC,
        "finding": ("the pre-registered logistic e-hat spans 0.845897-0.875354, "
                    "so P10 compared two nearly identical flat propensities"),
        "note": FLEXPS_NOTE,
        "B": int(B),
        "seed": int(seed),
        "folds": int(FLEXPS_FOLDS),
        "clip": list(FLEXPS_CLIP),
        "top_frac": FLEXPS_TOP_FRAC,
        "rate_method": RATE_METHOD,
        "n_rows": n_rows,
        "n_clusters": int(pd.unique(fhash).size),
        "n_treated": int(len(idx_t)),
        "n_control": int(len(idx_c)),
        "treated_share": float(t.mean()),
        "raw_difference": {
            "estimate": raw_diff,
            "se": raw_se,
            "se_kind": "independent-rows SE of a difference in two means",
            "visit_rate_treated": float(y_t.mean()),
            "visit_rate_control": float(y_c.mean()),
        },
        "propensity": propensity,
        "estimators": estimators,
        "arms": arms,
        "flexps_minus_logistic": flexps_minus_logistic,
        "criteo_label": CRITEO_LABEL,
        "citation": CRITEO_CITATION,
    }
    result["metrics"] = _flexps_metrics(result)
    return result


def _flexps_metrics(result: dict) -> dict:
    """Every number in the report, under its `fx_` metric name."""
    m = {
        "fx_c1_flexps_n_rows": result["n_rows"],
        "fx_c1_flexps_n_clusters": result["n_clusters"],
        "fx_c1_flexps_B": result["B"],
        "fx_c1_flexps_raw_diff": result["raw_difference"]["estimate"],
        "fx_c1_flexps_raw_diff_se": result["raw_difference"]["se"],
    }
    for name, block in result["propensity"].items():
        for key in ("auc", "e_min", "e_max", "e_mean", "e_sd", "clipped_share",
                    "top_decile_treated_share", "rest_treated_share", "top_decile_minus_rest"):
            m[f"fx_c1_{name}_{key}"] = block[key]
    for name, block in result["estimators"].items():
        for key in ("ipw_ate", "ipw_ate_hajek", "aipw_ate"):
            m[f"fx_c1_{name}_{key}"] = block[key]
    for name, block in result["arms"].items():
        for ranker, value in block["rate_qini"].items():
            m[f"fx_c1_{name}_rate_qini_{ranker}"] = value
        for pid, entry in block["delta_exp"].items():
            m[f"fx_c1_{name}_{pid}_delta_exp"] = entry["estimate"]
            m[f"fx_c1_{name}_{pid}_delta_exp_se"] = entry["se"]
            m[f"fx_c1_{name}_{pid}_delta_exp_ci_lo"] = entry["ci_lo"]
            m[f"fx_c1_{name}_{pid}_delta_exp_ci_hi"] = entry["ci_hi"]
    for pid, entry in result["flexps_minus_logistic"].items():
        m[f"fx_c1_flexps_minus_logistic_{pid}_delta_exp"] = entry["estimate"]
        m[f"fx_c1_flexps_minus_logistic_{pid}_delta_exp_se"] = entry["se"]
    return m


def _flexps_table(result: dict) -> pd.DataFrame:
    """The side-by-side table as it would be published, for `upl.publish.check_table` to vet."""
    rows = []
    for name, block in result["propensity"].items():
        row = {"propensity": name, "model": block["model"]}
        row.update({key: block[key] for key in
                    ("auc", "e_min", "e_max", "top_decile_treated_share", "rest_treated_share")})
        row.update({key: result["estimators"][name][key]
                    for key in ("ipw_ate", "ipw_ate_hajek", "aipw_ate")})
        for pid, entry in result["arms"][name]["delta_exp"].items():
            row[f"{pid}_delta_exp"] = entry["estimate"]
            row[f"{pid}_se"] = entry["se"]
        rows.append(row)
    return pd.DataFrame(rows)


def sens_propensity(B: int = FLEXPS_B, out=None, limit=None, seed: int = SEED,
                    repo_root: str = ".") -> dict:
    """Cross-fit a flexible propensity and report it beside the pre-registered logistic one.

    Gate first, then the pre-registered per-row scores (never a refitted ranker and never a
    refitted outcome model), then one grouped 2-fold propensity cross-fit, then one shared
    bootstrap over both versions. `--limit` makes it a smoke run: output stays under
    data/processed/ and nothing is logged.
    """
    gate.require_preregistered(repo_root)  # FIRST: before the scores, before any feature
    if out is None:
        raise ValueError("sens-propensity needs an --out path")
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    out = Path(out)
    if limit is not None:
        # a smoke run must not be mistakable for a result: its JSON stays off results/ too
        _require_under_data_processed(out)

    t_start = time.perf_counter()
    frame = _load_sens_frame(SCORES_PATH, limit, seed)
    print(f"loaded {len(frame)} rows from {SCORES_PATH}"
          f"{f' (seeded --limit {limit} subsample)' if limit is not None else ''} "
          f"({time.perf_counter() - t_start:.1f}s)", flush=True)

    X = _gather_features(frame["row"].to_numpy())
    t0 = time.perf_counter()
    e_flex = crossfit_propensity(X, frame["treatment"].to_numpy(), frame["fhash"].to_numpy(),
                                 folds=FLEXPS_FOLDS, seed=seed)
    print(f"  grouped propensity cross-fit done in {time.perf_counter() - t0:.1f}s", flush=True)
    del X  # 336 MB of float32 features on the real half; the bootstrap needs the room

    result = sens_propensity_summary(frame, e_flex, B, seed)
    result["limit"] = int(limit) if limit is not None else None
    result["scores_path"] = str(SCORES_PATH)
    result["seconds"] = round(time.perf_counter() - t_start, 1)

    publish.check_table(_flexps_table(result))  # no ids, before anything is written
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}: {len(result['metrics'])} numbers", flush=True)

    _log_flexps(result, out, limit)
    return result


def _log_flexps(result: dict, out: Path, limit) -> None:
    """Log only a full run written under results/."""
    if limit is not None:
        print(f"--limit {limit} is a smoke run: nothing logged", flush=True)
        return
    if not _under(out, RESULTS_DIR):
        print(f"{out} is not under {RESULTS_DIR}/: nothing logged", flush=True)
        return

    from upl import experiments

    if result["B"] != FLEXPS_B:
        print(f"WARNING: B = {FLEXPS_B} was fixed in advance for this sensitivity; "
              f"logging a B = {result['B']} run is a departure from it", flush=True)
    note = (f"{POST_HOC}; LightGBM propensity, {result['folds']}-fold cross-fit grouped by the "
            f"feature hash, clipped to {result['clip']}, against the pre-registered logistic "
            f"e-hat; B={result['B']} shared cluster bootstrap over the feature hash, "
            f"seed {result['seed']}; scores from {result['scores_path']}; {CRITEO_LABEL}")
    for metric, value in result["metrics"].items():
        experiments.log_run(ARM, metric, value, "baseline", notes=note)
    print(f"logged {len(result['metrics'])} rows to results/experiments.csv", flush=True)


# --------------------------------------------------------------------------------------
# refit: seeded refits and the centred forest (both post hoc).
#
# Seeded refits: every pre-registered CI conditions on ONE fitted model per learner. The bootstrap
# resamples rows with the priorities and the AIPW scores held fixed, so it covers test-half
# sampling and nothing about the fit. One earlier refit of the forest on a fresh sample
# moved Delta_exp by 0.00017, about 2.4 of the reported bootstrap SEs, with the two forests'
# rankings agreeing only at Spearman 0.25. `--variant plain` measures that directly: five fresh
# seeded 1M-row training samples, the same fixed test-half AIPW scores, the spread of P1-P3.
#
# Centred forest: the pre-registered learner is econml's raw `CausalForest`, which does not residualise Y
# and T the way R's grf does. `--variant centred` fits `CausalForestDML` (the same forest with
# grf-style local centering in front of it) on the ORIGINAL 1M sample and reports RATE-Qini and
# P1 Delta_exp beside the pre-registered forest's, paired on one bootstrap.
#
# POST HOC both: the fixed scores are read from the parquet, never recomputed, and no
# pre-registered number is touched.
# --------------------------------------------------------------------------------------

REFIT_N = 1_000_000  # a fresh sample_training_rows(1_000_000, seed)
REFIT_SEEDS = 5  # fixed in advance: 5 fresh seeded 1M training samples, not 10
REFIT_SEED_BASE = 20261301  # seeds 20261301-20261305
REFIT_B = 200  # the centred variant's bootstrap, fixed in advance
REFIT_VARIANTS = ("plain", "centred")
# The four FITTED rankers of the Delta_exp family. `random` has nothing to refit (its RATE is a
# property of the fixed scores alone) and `response` is not in P1-P3.
REFIT_RANKERS = ("causal_forest", "t_learner", "class_transform", "exposure")
REFIT_FAMILY = SENS_FAMILY  # p1 = causal_forest, p2 = t_learner, p3 = class_transform
REFIT_RANKER_CLASSES = {name: learners_mod.RANKERS[name] for name in REFIT_RANKERS}
# Only what a refit needs: the fixed scores, the cluster id, and the two pre-registered
# priorities it is read against (the forest for the Spearman, exposure for the reference).
REFIT_COLUMNS = ("row", "fhash", PRIMARY_SCORE, "priority_causal_forest", "priority_exposure")

CENTRED_CV = 5  # fixed in advance: cv = 5
CENTRED_N_ESTIMATORS = 100  # n_estimators 100, which is also CausalForest's default
CENTRED_LABEL = ("econml CausalForestDML: grf-style local centering (LightGBM nuisances, "
                 "5-fold, discrete treatment) in front of the same honest causal forest")
PREREG_FOREST_LABEL = ("econml CausalForest at library defaults, without grf's local centering "
                       "-- the pre-registered learner")
REFIT_NOTE = (
    "The test-half AIPW scores, the cross-fitted nuisance behind them and the exposure "
    "comparator's definition are all unchanged; what varies across seeds is only the training "
    "sample and the fitted model. The spread is therefore the fit-to-fit variation the "
    "pre-registered bootstrap SE does not cover, not a second estimate of it.")
CENTRED_NOTE = (
    "The centred forest is fitted on the SAME 1M-row training sample as the pre-registered "
    "one (seed 20261222) and scored against the SAME fixed test-half AIPW scores and the same "
    "exposure ranking, so the difference between the two is the local centering and nothing "
    "else. Both Delta_exp lines are recomputed here with B = 200 resamples: they are a paired "
    "sensitivity, not a replacement for the pre-registered B = 500 rows.")


def spearman_rho(a, b) -> float:
    """Spearman correlation of two priority vectors (ties averaged).

    Written out as Pearson-on-ranks rather than through `scipy.stats.spearmanr` so that only
    two rank arrays are allocated: on the 7M-row test half `spearmanr` would also build its own
    copies for a p-value nothing here uses.
    """
    ra = rankdata(np.asarray(a, dtype=np.float64))
    rb = rankdata(np.asarray(b, dtype=np.float64))
    return float(np.corrcoef(ra, rb)[0, 1])


class CentredCausalForest:
    """econml `CausalForestDML`: the centred variant of the pre-registered forest.

    R's grf residualises Y and T on X (local centering) before it grows the forest; econml's
    raw `CausalForest`, which the pre-registration names, does not. `CausalForestDML` wraps the
    *same* `econml.grf.CausalForest` (identical defaults: n_estimators 100, honest, max_samples
    0.45, min_samples_leaf 5, ...) behind that residualisation, so the only thing this variant
    changes is the centering. It deliberately does not join `upl.learners.RANKERS`: that dict is
    the pre-registered learner set, and a post hoc variant has no business in it.
    """

    name = "causal_forest_centred"

    def __init__(self, seed: int = SEED):
        self.seed = int(seed)

    def build(self):
        """The configured, unfitted estimator (separate so a test can inspect it cheaply)."""
        from econml.dml import CausalForestDML

        return CausalForestDML(
            model_y=LGBMRegressor(n_jobs=learners_mod.N_JOBS, random_state=self.seed,
                                  verbose=-1),
            model_t=LGBMClassifier(n_jobs=learners_mod.N_JOBS, random_state=self.seed,
                                   verbose=-1),
            discrete_treatment=True,
            cv=CENTRED_CV,
            n_estimators=CENTRED_N_ESTIMATORS,
            n_jobs=learners_mod.N_JOBS,
            random_state=self.seed,
        )

    def fit(self, X, t, y, **kw):
        self.model_ = self.build()
        self.model_.fit(
            np.asarray(y, dtype=np.float64),
            np.asarray(t).astype(int),
            X=np.asarray(X, dtype=np.float64),
        )
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        pred = np.asarray(self.model_.effect(X), dtype=float)
        return pred.reshape(len(X), -1)[:, 0]


def refit_seeds(seeds: int = REFIT_SEEDS) -> list:
    """The seeded-refit seeds: 20261301, 20261302, ..."""
    return [REFIT_SEED_BASE + i for i in range(int(seeds))]


def _refit_sample(n: int, seed: int) -> dict:
    """One fresh seeded training sample: features, the three fit columns, and the e-hat.

    The same `sample_training_rows` the pre-registered fit used, with a different seed, so a
    refit differs from the original in exactly the two ways the refit check is about: which rows it saw and
    which random_state the learners got.
    """
    rows = sample_training_rows(n, seed)
    small = _gather_small(FIT_COLUMNS, rows)
    X = _gather_features(rows)
    return {
        "X": X,
        "treatment": small["treatment"],
        "visit": small["visit"],
        "exposure": small["exposure"],
        "e_hat": propensity_ehat(X),
        "sample_rows": int(len(rows)),
    }


def refit_once(sample: dict, X_test, scores, base_priority, seed: int,
               chunk: int = PREDICT_CHUNK) -> dict:
    """One seeded refit of the four fitted rankers, scored against the FIXED AIPW `scores`.

    Points only, no bootstrap: the bootstrap already measures resampling noise around one fit;
    this measures how much the fit itself would have differed. Each model is dropped as soon as
    its priorities are out (a 1M-row causal forest is about 0.9 GB), so only one is ever
    resident.
    """
    scores = np.asarray(scores, dtype=np.float64)
    ones = np.ones(len(scores), dtype=np.float64)

    rates, rho = {}, None
    for name in REFIT_RANKERS:
        t0 = time.perf_counter()
        ranker = REFIT_RANKER_CLASSES[name](seed=seed)
        ranker.fit(sample["X"], sample["treatment"], sample["visit"],
                   exposure=sample["exposure"], propensity=sample["e_hat"])
        priority = _predict(ranker, X_test, chunk=chunk)
        del ranker  # freed before the next one is built
        order = np.argsort(-priority, kind="stable")
        rates[name] = float(boot.weighted_rate(None, scores[order], ones, weight=RATE_METHOD))
        del order
        if name == "causal_forest" and base_priority is not None:
            rho = spearman_rho(priority, base_priority)
        del priority
        print(f"    refit {name} (seed {seed}) in {time.perf_counter() - t0:.1f}s", flush=True)

    row = {"seed": int(seed), "rate_qini": rates, "rho_cf": rho}
    row.update({pid: rates[learner] - rates["exposure"] for pid, learner in REFIT_FAMILY})
    return row


def _spread(values) -> dict:
    """mean / sd / min / max of a per-seed series. One seed has no SD, so it is None."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        raise ValueError("a spread needs at least one value")
    return {
        "mean": float(v.mean()),
        "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
        "min": float(v.min()),
        "max": float(v.max()),
    }


def refit_spread(rows) -> dict:
    """The spread of P1-P3, the forest Spearman and each ranker's RATE-Qini over the seeds."""
    rows = list(rows)
    if not rows:
        raise ValueError("refit_spread needs at least one seed")
    spread = {pid: _spread([r[pid] for r in rows]) for pid, _learner in REFIT_FAMILY}
    spread["rho_cf"] = _spread([r["rho_cf"] for r in rows])
    spread["rate_qini"] = {name: _spread([r["rate_qini"][name] for r in rows])
                           for name in REFIT_RANKERS}
    return spread


def _load_refit_frame(frame: pd.DataFrame) -> dict:
    """The per-row parquet as the arrays a refit needs, with the DataFrame dropped.

    Holding the frame as well as the arrays would double the biggest allocation of the step on
    the real half, and nothing downstream wants a DataFrame.
    """
    data = {
        "rows": frame["row"].to_numpy(),
        "fhash": frame["fhash"].to_numpy(),
        "scores": frame[PRIMARY_SCORE].to_numpy(dtype=np.float64),
        "priority_cf": frame["priority_causal_forest"].to_numpy(dtype=np.float64),
        "priority_exposure": frame["priority_exposure"].to_numpy(dtype=np.float64),
    }
    data["n_rows"] = int(len(data["scores"]))
    data["n_clusters"] = int(pd.unique(data["fhash"]).size)
    return data


def _reference_block(data: dict) -> dict:
    """The pre-registered forest and exposure ranker on the same fixed scores, at unit weights.

    Recomputed here rather than read from the ledger so that the spread is read against a
    number produced by the same expression on the same rows (at the full half with no --limit
    it reproduces the pre-registered RATE-Qini and Delta_exp exactly).
    """
    ones = np.ones(data["n_rows"], dtype=np.float64)
    rates = {}
    for key, column in (("prereg", "priority_cf"), ("exposure", "priority_exposure")):
        order = np.argsort(-data[column], kind="stable")
        rates[key] = float(boot.weighted_rate(None, data["scores"][order], ones,
                                              weight=RATE_METHOD))
    return {
        "rate_qini": rates,
        "p1": rates["prereg"] - rates["exposure"],
        "learner": PREREG_FOREST_LABEL,
    }


def _refit_metrics(result: dict) -> dict:
    """Every number in the plain report, under the `fx_` names section 7 fixes.

    An SD over a single seed is None (not a number), so it is left out rather than logged as 0.
    """
    m = {
        "fx_c1_refit_n_seeds": float(result["n_seeds"]),
        "fx_c1_refit_sample_rows": float(result["sample_rows"]),
        "fx_c1_refit_rows_scored": float(result["n_rows"]),
        "fx_c1_refit_prereg_p1_delta_exp": result["reference"]["p1"],
        "fx_c1_refit_prereg_rate_cf": result["reference"]["rate_qini"]["prereg"],
        "fx_c1_refit_prereg_rate_exposure": result["reference"]["rate_qini"]["exposure"],
    }
    for pid, _learner in REFIT_FAMILY:
        for stat, value in result["spread"][pid].items():
            m[f"fx_c1_refit_{pid}_{stat}"] = value
    for stat, value in result["spread"]["rho_cf"].items():
        m[f"fx_c1_refit_rho_cf_{stat}"] = value
    for name, block in result["spread"]["rate_qini"].items():
        for stat, value in block.items():
            m[f"fx_c1_refit_rate_qini_{name}_{stat}"] = value
    return {k: v for k, v in m.items() if v is not None}


def _centred_metrics(result: dict) -> dict:
    """Every number in the centred report, under the `fx_` names section 7 fixes."""
    m = {
        "fx_c1_centred_rows_scored": float(result["n_rows"]),
        "fx_c1_centred_sample_rows": float(result["sample_rows"]),
        "fx_c1_centred_B": float(result["B"]),
        "fx_c1_centred_rate_cf": result["rate_qini"]["centred"],
        "fx_c1_centred_rate_cf_prereg": result["rate_qini"]["prereg"],
        "fx_c1_centred_rate_exposure": result["rate_qini"]["exposure"],
        "fx_c1_centred_rho_cf": result["rho_vs_prereg"],
    }
    for pid, entry in result["delta_exp"].items():
        m[f"fx_c1_centred_{pid}_delta_exp"] = entry["estimate"]
        m[f"fx_c1_centred_{pid}_se"] = entry["se"]
        m[f"fx_c1_centred_{pid}_ci_lo"] = entry["ci_lo"]
        m[f"fx_c1_centred_{pid}_ci_hi"] = entry["ci_hi"]
    for pid, entry in result["prereg_delta_exp"].items():
        m[f"fx_c1_centred_prereg_{pid}_delta_exp"] = entry["estimate"]
        m[f"fx_c1_centred_prereg_{pid}_se"] = entry["se"]
    for pid, entry in result["centred_minus_prereg"].items():
        m[f"fx_c1_centred_minus_prereg_{pid}_delta_exp"] = entry["estimate"]
        m[f"fx_c1_centred_minus_prereg_{pid}_se"] = entry["se"]
    return {k: v for k, v in m.items() if v is not None}


def centred_summary(data: dict, priority_centred, B: int, seed: int,
                    progress_every: int = 25) -> dict:
    """The centred forest beside the pre-registered one, paired on one feature-hash bootstrap.

    Pure: it takes the loaded per-row arrays plus the centred forest's test-half priorities and
    returns the whole report, so every number in it is checkable on synthetic data
    (tests/unit/test_c1_refit.py). One set of cluster weights per resample serves all three
    rankings, which is what makes "did local centering move P1?" a paired question.
    """
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    scores = data["scores"]
    n_rows = data["n_rows"]
    priority = {
        "centred": np.asarray(priority_centred, dtype=np.float64),
        "prereg": data["priority_cf"],
        "exposure": data["priority_exposure"],
    }
    if len(priority["centred"]) != n_rows:
        raise ValueError(f"the centred priorities have {len(priority['centred'])} entries "
                         f"for {n_rows} rows")

    orders, ranked = {}, {}
    for name, values in priority.items():
        orders[name] = np.argsort(-values, kind="stable").astype(np.int32)
        ranked[name] = scores[orders[name]]

    ones = np.ones(n_rows, dtype=np.float64)
    points = {name: float(boot.weighted_rate(None, ranked[name], ones, weight=RATE_METHOD))
              for name in priority}

    draws = {name: np.empty(B, dtype=float) for name in priority}
    t0 = time.perf_counter()
    for b, w in enumerate(boot.boot_weights(data["fhash"], B, seed)):
        for name in priority:
            draws[name][b] = boot.weighted_rate(None, ranked[name], w[orders[name]],
                                                weight=RATE_METHOD)
        if b == 0 or (b + 1) % progress_every == 0 or b + 1 == B:
            print(f"  [refit centred] resample {b + 1}/{B} "
                  f"({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

    pid = REFIT_FAMILY[0][0]  # P1: the causal forest against the exposure ranker
    result = {
        "variant": "centred",
        "label": POST_HOC,
        "finding": ("the pre-registered 'grf' forest is econml CausalForest "
                    "without grf's local centering"),
        "note": CENTRED_NOTE,
        "learner": CENTRED_LABEL,
        "prereg_learner": PREREG_FOREST_LABEL,
        "B": int(B),
        "seed": int(seed),
        "cv": CENTRED_CV,
        "n_estimators": CENTRED_N_ESTIMATORS,
        "rate_method": RATE_METHOD,
        "n_rows": n_rows,
        "n_clusters": data["n_clusters"],
        "rate_qini": points,
        "delta_exp": {pid: _sens_delta(points["centred"] - points["exposure"],
                                       draws["centred"] - draws["exposure"])},
        "prereg_delta_exp": {pid: _sens_delta(points["prereg"] - points["exposure"],
                                              draws["prereg"] - draws["exposure"])},
        "centred_minus_prereg": {pid: _sens_delta(points["centred"] - points["prereg"],
                                                  draws["centred"] - draws["prereg"])},
        "rho_vs_prereg": spearman_rho(priority["centred"], priority["prereg"]),
        "criteo_label": CRITEO_LABEL,
        "citation": CRITEO_CITATION,
    }
    return result


def _refit_table(result: dict) -> pd.DataFrame:
    """The published table, for `upl.publish.check_table` to vet before anything is written."""
    if result["variant"] == "plain":
        rows = []
        for r in result["per_seed"]:
            row = {"seed": r["seed"], "rho_cf": r["rho_cf"]}
            row.update({pid: r[pid] for pid, _learner in REFIT_FAMILY})
            row.update({f"rate_qini_{k}": v for k, v in r["rate_qini"].items()})
            rows.append(row)
        return pd.DataFrame(rows)

    rows = []
    for name, value in result["rate_qini"].items():
        row = {"forest": name, "rate_qini": value}
        block = {"centred": result["delta_exp"],
                 "prereg": result["prereg_delta_exp"]}.get(name)
        if block is not None:
            for pid, entry in block.items():
                row[f"{pid}_delta_exp"] = entry["estimate"]
                row[f"{pid}_se"] = entry["se"]
        rows.append(row)
    return pd.DataFrame(rows)


def refit(variant: str = "plain", n: int = REFIT_N, seeds: int = REFIT_SEEDS, B: int = REFIT_B,
          out=None, limit=None, seed: int = SEED, repo_root: str = ".") -> dict:
    """Seeded refits (`plain`) and the centred forest (`centred`), both against the FIXED test-half AIPW scores.

    Gate first, then the per-row parquet (never a recomputed nuisance), then the refits. A run
    with `--limit`, or with `n` below the pre-registered 1,000,000, is a smoke: its output must
    stay under data/processed/ and nothing is logged, so a 20k-row forest can never be mistaken
    for a result. No model is pickled by either variant.
    """
    gate.require_preregistered(repo_root)  # FIRST: before the scores, before any feature
    if variant not in REFIT_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}: expected one of {list(REFIT_VARIANTS)}")
    if out is None:
        raise ValueError("refit needs an --out path")
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")
    if seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")

    out = Path(out)
    smoke = limit is not None or int(n) != REFIT_N
    if smoke:
        # a smoke run must not be mistakable for a result: its JSON stays off results/ too
        _require_under_data_processed(out)

    t_start = time.perf_counter()
    frame = _load_sens_frame(SCORES_PATH, limit, seed, columns=REFIT_COLUMNS)
    data = _load_refit_frame(frame)
    del frame
    print(f"loaded {data['n_rows']} rows from {SCORES_PATH}"
          f"{f' (seeded --limit {limit} subsample)' if limit is not None else ''} "
          f"({time.perf_counter() - t_start:.1f}s)", flush=True)

    X_test = _gather_features(data["rows"])
    if variant == "plain":
        result = _refit_plain(data, X_test, n, seeds)
    else:
        result = _refit_centred(data, X_test, n, B, seed)
    del X_test

    result["limit"] = int(limit) if limit is not None else None
    result["smoke"] = bool(smoke)
    result["scores_path"] = str(SCORES_PATH)
    result["seconds"] = round(time.perf_counter() - t_start, 1)
    result["metrics"] = (_refit_metrics(result) if variant == "plain"
                         else _centred_metrics(result))

    publish.check_table(_refit_table(result))  # no ids, before anything is written
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out}: {len(result['metrics'])} numbers", flush=True)

    _log_refit(result, out, smoke)
    return result


def _refit_plain(data: dict, X_test, n: int, seeds: int) -> dict:
    """`seeds` fresh seeded training samples, scored against the one fixed score set."""
    reference = _reference_block(data)
    print(f"  pre-registered forest RATE-Qini {reference['rate_qini']['prereg']:+.6f}, "
          f"P1 Delta_exp {reference['p1']:+.6f} (the point the spread conditions on)", flush=True)

    rows, sample_rows = [], 0
    for i, s in enumerate(refit_seeds(seeds)):
        t0 = time.perf_counter()
        sample = _refit_sample(n, s)
        sample_rows = sample["sample_rows"]
        rows.append(refit_once(sample, X_test, data["scores"], data["priority_cf"], s))
        del sample  # the features and the e-hat go before the next sample is gathered
        print(f"  seed {s} ({i + 1}/{seeds}) in {time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "variant": "plain",
        "label": POST_HOC,
        "finding": ("the pre-registered CIs condition on one fitted model per "
                    "learner (one refit moved Delta_exp by about 2.4 SE)"),
        "note": REFIT_NOTE,
        "learner": PREREG_FOREST_LABEL,
        "n_seeds": int(seeds),
        "seeds": refit_seeds(seeds),
        "seed_base": REFIT_SEED_BASE,
        "sample_rows": int(sample_rows),
        "rankers": list(REFIT_RANKERS),
        "rate_method": RATE_METHOD,
        "n_rows": data["n_rows"],
        "n_clusters": data["n_clusters"],
        "reference": reference,
        "per_seed": rows,
        "spread": refit_spread(rows),
        "criteo_label": CRITEO_LABEL,
        "citation": CRITEO_CITATION,
    }


def _refit_centred(data: dict, X_test, n: int, B: int, seed: int) -> dict:
    """One centred forest on the ORIGINAL sample (seed 20261222), scored the same way."""
    sample = _refit_sample(n, seed)
    t0 = time.perf_counter()
    learner = CentredCausalForest(seed=seed).fit(
        sample["X"], sample["treatment"], sample["visit"])
    print(f"  centred forest fitted on {sample['sample_rows']} rows in "
          f"{time.perf_counter() - t0:.1f}s", flush=True)
    sample_rows = sample["sample_rows"]
    del sample  # the training features go before the test half is predicted

    priority = _predict(learner, X_test, chunk=PREDICT_CHUNK)
    del learner  # freed before the bootstrap

    result = centred_summary(data, priority, B, seed)
    result["sample_rows"] = int(sample_rows)
    return result


def _log_refit(result: dict, out: Path, smoke: bool) -> None:
    """Log only a full run written under results/."""
    if smoke:
        print(f"a smoke run (limit={result['limit']}, sample {result['sample_rows']} rows): "
              f"nothing logged", flush=True)
        return
    if not _under(out, RESULTS_DIR):
        print(f"{out} is not under {RESULTS_DIR}/: nothing logged", flush=True)
        return

    from upl import experiments

    if result["variant"] == "plain":
        if result["n_seeds"] != REFIT_SEEDS:
            print(f"WARNING: {REFIT_SEEDS} seeded refits were fixed in advance; logging "
                  f"a {result['n_seeds']}-seed run is a departure from it", flush=True)
        note = (f"{POST_HOC}; {result['n_seeds']} seeded refits (seeds {result['seed_base']}.."
                f"{result['seed_base'] + result['n_seeds'] - 1}) of "
                f"{', '.join(result['rankers'])} on fresh {result['sample_rows']}-row training "
                f"samples, scored against the fixed test-half AIPW scores from "
                f"{result['scores_path']}; {CRITEO_LABEL}")
    else:
        if result["B"] != REFIT_B:
            print(f"WARNING: B = {REFIT_B} was fixed in advance for the centred "
                  f"variant; logging a B = {result['B']} run is a departure from it", flush=True)
        note = (f"{POST_HOC}; {CENTRED_LABEL}, cv={result['cv']}, "
                f"n_estimators={result['n_estimators']}, on the original "
                f"{result['sample_rows']}-row sample (seed {result['seed']}); B={result['B']} "
                f"cluster bootstrap over the feature hash; scores from "
                f"{result['scores_path']}; {CRITEO_LABEL}")
    for metric, value in result["metrics"].items():
        experiments.log_run(ARM, metric, value, "baseline", notes=note)
    print(f"logged {len(result['metrics'])} rows to results/experiments.csv", flush=True)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv) -> int:
    parser = argparse.ArgumentParser(prog="python -m upl.c1")
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit", help="fit every ranker on a matched sample of the training half")
    f.add_argument("--n", type=int, default=1_000_000)
    f.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score the test half (gated) and write the AIPW scores")
    s.add_argument("--models", required=True)
    e = sub.add_parser("eval", help="P1-P12: RATE, cluster bootstrap, Holm, TOST, uplift@k, dedup")
    e.add_argument("--B", type=int, default=PREREG_B,
                   help=f"bootstrap resamples (pre-registered: {PREREG_B})")
    e.add_argument("--out", required=True,
                   help="result JSON; under results/ it is also logged to experiments.csv")
    sc = sub.add_parser("sens-crossfit",
                        help="post hoc: GroupKFold-by-feature-hash nuisance sensitivity")
    sc.add_argument("--B", type=int, default=SENS_B,
                    help=f"bootstrap resamples (fixed in advance: {SENS_B})")
    sc.add_argument("--limit", type=int, default=None,
                    help="smoke run on a seeded N-row subsample; writes under data/processed/ "
                         "only and logs nothing")
    sc.add_argument("--out", required=True,
                    help="result JSON; logged only for a full run under results/")
    sp = sub.add_parser("sens-propensity",
                        help="post hoc: flexible-propensity (LightGBM T ~ X) sensitivity")
    sp.add_argument("--B", type=int, default=FLEXPS_B,
                    help=f"bootstrap resamples (fixed in advance: {FLEXPS_B})")
    sp.add_argument("--limit", type=int, default=None,
                    help="smoke run on a seeded N-row subsample; writes under data/processed/ "
                         "only and logs nothing")
    sp.add_argument("--out", required=True,
                    help="result JSON; logged only for a full run under results/")
    rf = sub.add_parser("refit", help="post hoc: seeded refits (plain) or the centred "
                                      "CausalForestDML variant")
    rf.add_argument("--variant", choices=list(REFIT_VARIANTS), default="plain")
    rf.add_argument("--n", type=int, default=REFIT_N,
                    help=f"training rows per refit (pre-registered sample size: {REFIT_N})")
    rf.add_argument("--seeds", type=int, default=REFIT_SEEDS,
                    help=f"seeded refits from {REFIT_SEED_BASE} (plain only; fixed in advance: {REFIT_SEEDS})")
    rf.add_argument("--B", type=int, default=REFIT_B,
                    help=f"bootstrap resamples, centred variant only (fixed in advance: {REFIT_B})")
    rf.add_argument("--limit", type=int, default=None,
                    help="smoke run on a seeded N-row subsample of the scored half; writes "
                         "under data/processed/ only and logs nothing")
    rf.add_argument("--out", required=True,
                    help="result JSON; logged only for a full run under results/")
    args = parser.parse_args(argv)

    if args.command == "fit":
        print(f"c1 fit: n={args.n} -> {args.out}", flush=True)
        meta = fit(args.n, args.out)
        print(f"wrote {args.out}: {len(meta['rankers'])} rankers, "
              f"treat_share={meta['treat_share']:.4f}, "
              f"total {sum(meta['fit_seconds'].values()):.1f}s")
        return 0

    if args.command == "score":
        print(f"c1 score: models={args.models}", flush=True)
        result = score(args.models)
        for k, v in result.items():
            print(f"  {k} = {v}")
        return 0

    if args.command == "sens-crossfit":
        print(f"c1 sens-crossfit: B={args.B} limit={args.limit} -> {args.out}", flush=True)
        result = sens_crossfit(args.B, args.out, limit=args.limit)
        raw = result["raw_difference"]
        print(f"  raw difference in visit rates {raw['estimate']:+.6f} "
              f"(se {raw['se']:.6f}) [{POST_HOC}]")
        for arm, block in result["arms"].items():
            print(f"  {arm}: AIPW ATE {block['ate_aipw']:+.6f} "
                  f"({block['raw_minus_ate_in_se']:+.1f} SE from the raw difference); "
                  f"mu1 {block['mu1_treated']:.6f} treated / {block['mu1_control']:.6f} control; "
                  f"mu0 {block['mu0_treated']:.6f} treated / {block['mu0_control']:.6f} control")
            for pid, entry in block["delta_exp"].items():
                print(f"    {pid} delta_exp {entry['estimate']:+.6f} (se {entry['se']:.6f}, "
                      f"CI [{entry['ci_lo']:+.6f}, {entry['ci_hi']:+.6f}])")
        for pid, entry in result["gkf_minus_kf"].items():
            print(f"  {pid} grouped minus ungrouped: {entry['estimate']:+.6f} "
                  f"(se {entry['se']:.6f})")
        return 0

    if args.command == "sens-propensity":
        print(f"c1 sens-propensity: B={args.B} limit={args.limit} -> {args.out}", flush=True)
        result = sens_propensity(args.B, args.out, limit=args.limit)
        raw = result["raw_difference"]
        print(f"  raw difference in visit rates {raw['estimate']:+.6f} "
              f"(se {raw['se']:.6f}) [{POST_HOC}]")
        for name, block in result["propensity"].items():
            est = result["estimators"][name]
            print(f"  {name}: AUC {block['auc']:.4f}; e from {block['e_min']:.4f} to "
                  f"{block['e_max']:.4f} (mean {block['e_mean']:.4f}, "
                  f"{block['clipped_share'] * 100:.2f}% clipped); treated share "
                  f"{block['top_decile_treated_share']:.4f} in the top decile vs "
                  f"{block['rest_treated_share']:.4f} in the other nine")
            print(f"    IPW {est['ipw_ate']:+.6f} (Hajek {est['ipw_ate_hajek']:+.6f}), "
                  f"AIPW {est['aipw_ate']:+.6f}")
            for pid, entry in result["arms"][name]["delta_exp"].items():
                print(f"    {pid} delta_exp {entry['estimate']:+.6f} (se {entry['se']:.6f}, "
                      f"CI [{entry['ci_lo']:+.6f}, {entry['ci_hi']:+.6f}])")
        for pid, entry in result["flexps_minus_logistic"].items():
            print(f"  {pid} flexible minus logistic: {entry['estimate']:+.6f} "
                  f"(se {entry['se']:.6f})")
        return 0

    if args.command == "refit":
        print(f"c1 refit: variant={args.variant} n={args.n} seeds={args.seeds} B={args.B} "
              f"limit={args.limit} -> {args.out}", flush=True)
        result = refit(args.variant, n=args.n, seeds=args.seeds, B=args.B, out=args.out,
                       limit=args.limit)
        if result["variant"] == "plain":
            for pid, learner in REFIT_FAMILY:
                block = result["spread"].get(pid)
                if block:
                    sd = "n/a" if block["sd"] is None else f"{block['sd']:.6f}"
                    print(f"  {pid} ({learner}) delta_exp mean {block['mean']:+.6f} "
                          f"(sd {sd}, min {block['min']:+.6f}, max {block['max']:+.6f}) "
                          f"[{POST_HOC}]")
            rho = result["spread"].get("rho_cf")
            if rho:
                print(f"  Spearman of each refit forest with the pre-registered one: "
                      f"mean {rho['mean']:.4f} (min {rho['min']:.4f}, max {rho['max']:.4f})")
        else:
            for name, value in result["rate_qini"].items():
                print(f"  RATE-Qini {name}: {value:+.6f} [{POST_HOC}]")
            for pid, entry in result["delta_exp"].items():
                print(f"  {pid} centred delta_exp {entry['estimate']:+.6f} "
                      f"(se {entry['se']:.6f}, CI [{entry['ci_lo']:+.6f}, "
                      f"{entry['ci_hi']:+.6f}])")
            for pid, entry in result.get("centred_minus_prereg", {}).items():
                print(f"  {pid} centred minus pre-registered: {entry['estimate']:+.6f} "
                      f"(se {entry['se']:.6f})")
        return 0

    print(f"c1 eval: B={args.B} -> {args.out}", flush=True)
    result = evaluate(args.B, args.out)
    for row in result["holm_family"]:
        print(f"  {row['id']} {row['learner']} vs {row['comparator']}: "
              f"{row['estimate']:+.6f} (se {row['se']:.6f}, z {row['z']:+.1f}) "
              f"p={row['p_raw']:.4g} p_holm={row['p_holm']:.4g}")
    print(f"  P10 {result['p10']['verdict']} (margin {result['p10']['margin']:.6f})")
    for tag, section in result["p11"].items():
        v = section["values"]
        print(f"  P11 {tag}: causal forest {v['cf']['per_1000']:.3f} vs exposure "
              f"{v['exposure']['per_1000']:.3f} extra visits per 1,000 "
              f"(diff {v['diff']['per_1000']:+.3f}, CI "
              f"[{v['diff']['ci_lo']:.3f}, {v['diff']['ci_hi']:.3f}])")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
