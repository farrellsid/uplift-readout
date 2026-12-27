"""Sample-size costs of Criteo's design (plan E4 + §5 bullet 2): 85/15 split inflation, the
MDE for `visit` at the real test-half arm sizes, and exposure dilution (users needed under ITT
vs an idealised triggered design).

Dilution uses `exposure` and `treatment` from the TRAINING half only (never the pre-registered
test half: no gate call is needed here, consistent with upl.propensity's precedent), via the
`fhash` column already written by upl.split, so no feature columns are re-hashed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from upl import boot, design, experiments
from upl.data import load_criteo
from upl.split import OUT_PATH as SPLIT_PATH

SEED = 20261222
B = 500


def _load_training_half() -> tuple[pd.DataFrame, np.ndarray]:
    split = pd.read_parquet(SPLIT_PATH, columns=["row", "fhash", "is_test"])
    train = split.loc[~split["is_test"]]

    full = load_criteo(["treatment", "exposure"])
    df = full.iloc[train["row"].to_numpy()].reset_index(drop=True)
    del full
    return df, train["fhash"].to_numpy()


def _exposure_rate(treated: np.ndarray, exposure: np.ndarray, weight=None) -> float:
    """Fraction of treated rows exposed, i.e. P(exposure=1 | treatment=1); weighted by a
    per-row bootstrap weight if given (unweighted = plain cluster membership).
    """
    if weight is None:
        weight = np.ones(len(treated))
    num = float(np.sum(weight[treated] * exposure[treated]))
    den = float(np.sum(weight[treated]))
    return num / den


def dilution_factor(exposure_rate: float) -> float:
    """Users needed under an ITT design vs an idealised design that only enrols users who
    would be exposed (triggered design), to hold the same power for the same complier effect.

    One-sided noncompliance / complier-mean logic (Bloom 1984): the ITT effect equals
    exposure_rate * (effect on the exposed), so an ITT test must detect an effect
    `exposure_rate` times smaller than the triggered design would need to detect directly.
    Required n for a fixed MDE scales as 1 / effect^2, so the ratio of required sample sizes is
    1 / exposure_rate^2. This is a model-based approximation (m6), not a sampling estimate, and
    rests on two assumptions Criteo's data cannot test directly, stated rather than verified:
    (1) a lost auction (never exposed) does not itself change the user's behaviour, i.e. there
    is no effect on non-compliers -- the standard one-sided noncompliance assumption; (2) the
    per-user outcome variance is the same in the triggered population and the ITT population.
    A bootstrap CI over this function's input (the exposure rate) captures only sampling error
    in that rate, not the uncertainty in either assumption, so it is not published alongside the
    headline figure (reported rounded, e.g. "about 770x", rather than to four significant figures).
    """
    return 1.0 / exposure_rate ** 2


def run() -> dict:
    treat_share = experiments.latest_value("treat_share", "profile:criteo")
    visit_rate_t = experiments.latest_value("visit_rate_t", "profile:criteo")
    visit_rate_c = experiments.latest_value("visit_rate_c", "profile:criteo")
    n_test_rows = experiments.latest_value("n_test_rows", "split:criteo")
    overall_visit_rate = treat_share * visit_rate_t + (1.0 - treat_share) * visit_rate_c

    split_infl = design.split_inflation(treat_share)

    n1 = n_test_rows * treat_share
    n2 = n_test_rows * (1.0 - treat_share)
    mde_visit = design.mde(n1, n2, overall_visit_rate)

    df, fhash = _load_training_half()
    treated = df["treatment"].to_numpy() == 1
    exposure = df["exposure"].to_numpy(dtype=np.float64)

    point_exposure_rate = _exposure_rate(treated, exposure)
    point_dilution = dilution_factor(point_exposure_rate)

    boot_dilution = np.empty(B)
    for i, w in enumerate(boot.boot_weights(fhash, B, SEED)):
        er = _exposure_rate(treated, exposure, weight=w)
        boot_dilution[i] = dilution_factor(er)
    ci_lo, ci_hi = (float(x) for x in np.percentile(boot_dilution, [2.5, 97.5]))

    experiments.log_run("costs:criteo", "split_inflation", split_infl, "baseline")
    experiments.log_run("costs:criteo", "mde_visit", mde_visit, "baseline")
    experiments.log_run("costs:criteo", "dilution_factor", point_dilution, "baseline",
                         notes=f"95% bootstrap CI [{ci_lo:.1f}, {ci_hi:.1f}], B={B} over training half")
    experiments.log_run("costs:criteo", "dilution_factor_ci_lo", ci_lo, "baseline")
    experiments.log_run("costs:criteo", "dilution_factor_ci_hi", ci_hi, "baseline")

    return {
        "treat_share": treat_share,
        "overall_visit_rate": overall_visit_rate,
        "n_test_rows": n_test_rows,
        "n1": n1,
        "n2": n2,
        "split_inflation": split_infl,
        "mde_visit": mde_visit,
        "point_exposure_rate": point_exposure_rate,
        "dilution_factor": point_dilution,
        "dilution_factor_ci": (ci_lo, ci_hi),
    }


def main(argv) -> int:
    if len(argv) != 0:
        print("usage: python -m upl.costs")
        return 2
    result = run()
    for k, v in result.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
