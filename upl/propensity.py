"""Propensity model (plan §2 "Fixed choices"): L2-logistic + isotonic calibration on f0..f11,
fit on the training half of the Criteo split only. Never touches the pre-registered test half
(no gate call needed here; see upl.gate / tests/acceptance/test_gate.py's static scan).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as _stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from upl.data import CRITEO_FEATURES, load_criteo
from upl.split import OUT_PATH as SPLIT_PATH

SEED = 20261222
MODEL_PATH = Path("data/processed/propensity_model.pkl")
RESULT_PATH = Path("results/propensity.json")


def _max_abs_smd(X: pd.DataFrame, treated: np.ndarray) -> float:
    t = X.loc[treated]
    c = X.loc[~treated]
    mean_diff = t.mean() - c.mean()
    pooled_sd = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2.0)
    smd = (mean_diff / pooled_sd).abs()
    return float(smd.max())


def _load_training_half() -> pd.DataFrame:
    split = pd.read_parquet(SPLIT_PATH, columns=["row", "fhash", "is_test"])
    train = split.loc[~split["is_test"]]

    full = load_criteo(list(CRITEO_FEATURES) + ["treatment"])
    df = full.iloc[train["row"].to_numpy()].reset_index(drop=True)
    del full
    return df


def fit() -> dict:
    df = _load_training_half()

    X = df[list(CRITEO_FEATURES)].to_numpy(dtype=np.float32)
    t = df["treatment"].to_numpy(dtype=np.int64)
    treated = t == 1

    base = LogisticRegression(max_iter=1000, random_state=SEED)  # penalty="l2" is sklearn's default
    model = CalibratedClassifierCV(base, method="isotonic", cv=5)
    model.fit(X, t)

    e_hat = model.predict_proba(X)[:, 1]
    clip_lo = float(np.percentile(e_hat, 1))
    clip_hi = float(np.percentile(e_hat, 99))
    treat_auc = float(roc_auc_score(t, e_hat))

    # No paper/readme in data/raw states the design treatment share, so the observed share
    # stands in for it: srm_pvalue is then a sanity check only (observed vs itself -> p == 1),
    # not an independent check against a pre-registered design ratio.
    observed_share = float(t.mean())
    design_share = observed_share
    n = len(t)
    n_treated = int(treated.sum())
    expected = np.array([n * design_share, n * (1 - design_share)])
    observed = np.array([n_treated, n - n_treated])
    _, srm_pvalue = _stats.chisquare(observed, f_exp=expected)
    srm_pvalue = float(srm_pvalue)

    X_df = pd.DataFrame(X, columns=list(CRITEO_FEATURES))
    max_abs_smd = _max_abs_smd(X_df, treated)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(model, fh)

    result = {"clip_lo": clip_lo, "clip_hi": clip_hi, "method": "l2-logistic+isotonic"}
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    from upl import experiments

    experiments.log_run("propensity:criteo", "clip_lo", clip_lo, "baseline")
    experiments.log_run("propensity:criteo", "clip_hi", clip_hi, "baseline")
    experiments.log_run("propensity:criteo", "treat_auc", treat_auc, "baseline")
    experiments.log_run("propensity:criteo", "srm_pvalue", srm_pvalue, "baseline")
    experiments.log_run("propensity:criteo", "max_abs_smd", max_abs_smd, "baseline")

    return {
        "clip_lo": clip_lo,
        "clip_hi": clip_hi,
        "treat_auc": treat_auc,
        "srm_pvalue": srm_pvalue,
        "max_abs_smd": max_abs_smd,
        "design_share": design_share,
        "observed_share": observed_share,
    }


def main(argv) -> int:
    if len(argv) != 1 or argv[0] != "fit":
        print("usage: python -m upl.propensity fit")
        return 2
    result = fit()
    print(f"wrote {MODEL_PATH} and {RESULT_PATH}")
    for k, v in result.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
