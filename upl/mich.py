"""M1-M3 on the Michigan 2006 voter-mailer trial: rankers, the budget curve, who got picked.

    python -m upl.mich run --B 1000 --out results/michigan

One command, because every number in the Michigan pre-registration addendum
(`plans/prereg-michigan.md`, committed; binding) comes from one pass over one held-out half:
there is no expensive intermediate worth caching the way Criteo's 7M-row scores were.

What it does, in order:

1. ``upl.gate.require_michigan_preregistered('.')`` -- FIRST, before a row is read. The loader
   of the held-out half is named ``load_test_half``, which is what the static scan in
   ``tests/acceptance/test_gate.py`` looks for. Gates are never bypassed.
2. Fits the four pre-registered rankers (addendum §4) on the **training** half of the
   Neighbors + Control population: causal forest (econml's grf port), T-learner,
   "likely voters" = P(voted | x, Control) on Control training rows, and random.
3. Scores the **test** half: AIPW on the known assignment share (addendum §3: constant
   e = 38,201/229,444 = 0.166494, the realised Neighbors share -- households were randomised,
   so the design probability is known and is not estimated) with 5-fold cross-fitted outcome
   models inside the test half, exactly as the Criteo machinery is fixed.
4. RATE-Qini per ranker; **M1-M3 with Holm** at alpha = 0.05 over the three-test family
   (addendum §5); a shared-resample **household bootstrap** for the standard errors.
5. The **budget curve** (addendum §6a): k = 5%..50% in steps of 5%, three lists, extra votes
   per 1,000 people targeted, 95% percentile CIs from the same household resamples, plus a
   **block-clustered sensitivity SE** (`cluster`, the 10,000 geographic blocks, reported as
   a sensitivity only, never as the headline interval).
6. **"Who got picked"** (addendum §6b): marginal shares at k = 20% for each list and for
   the whole test half, one table per trait (vote-history count, age band, household size),
   never a cross of them. Every table goes through ``upl.publish.check_table``.
7. The two pre-registered sensitivities: the block-level realised Neighbors share in place of
   the constant propensity (§3), and the block-clustered SE. Both are reported beside the
   primary numbers, never instead of them.

Publishing: aggregates only. No per-row score, feature vector, model or id is ever written,
under ``results/`` or anywhere else. Every Michigan number carries the standing label
"A re-analysis of Gerber, Green & Larimer (2008); heterogeneity in this trial was first shown
by Kunzel et al. (2019)." and the six publishing rules (addendum §8), both of which travel in
the result JSON so the page and the readout quote them rather than compose them.

With ``--out`` under ``results/`` every number is also appended to ``results/experiments.csv``;
under ``data/processed/`` (the ``--B 20`` smoke) nothing is logged.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from upl import boot, gate, publish
from upl import learners as learners_mod
from upl import stats as upl_stats
from upl.aipw import aipw_scores
from upl.data import HISTORY, load_michigan
from upl.michigan import MICHIGAN_LICENCE_NOTE, MICHIGAN_RULES_NOTE, SPLIT_OUT_PATH
from upl.sim import crossfit_nuisance

SEED = 20261222
N_FOLDS = 5  # addendum §"This is an addendum": the Criteo machinery applies unchanged
ALPHA = 0.05  # addendum §5: Holm-Bonferroni at alpha = 0.05 over the three-test family M1-M3
PREREG_B = 1000  # addendum §3: "B = 1,000, resamples shared across rankers"
RATE_METHOD = "qini"  # addendum §5: "RATE-Qini on AIPW scores"
CI_LEVEL = 0.95
PER_1000 = 1000.0  # addendum §3: headline units are extra votes per 1,000 people targeted

# addendum §4: the eight features, fixed. g2004 (constant "yes"), hh_id and cluster are excluded.
FEATURES = ("female", "age_2006", "hh_size", "g2000", "g2002", "p2000", "p2002", "p2004")
TREATED_ARM = "Neighbors"
CONTROL_ARM = "Control"
ANALYSIS_ARMS = (TREATED_ARM, CONTROL_ARM)
OUTCOME = "voted"

# addendum §3: constant e = 0.166494 = 38,201 / 229,444. The value is recomputed from the file
# and checked against the committed figure rather than copied in, so a changed population is a
# loud failure instead of a silent mismatch with the pre-registration.
E_PREREG = 0.166494
E_PREREG_TOL = 5e-7

# addendum §6a: every k is reported; none is chosen after seeing the curve.
BUDGETS = tuple(round(0.05 * i, 2) for i in range(1, 11))
K_PICKED = 0.20  # addendum §6b: the single budget the "who got picked" bars are drawn at

RANKER_NAMES = ("causal_forest", "t_learner", "likely_voter", "random")
BUDGET_LISTS = ("causal_forest", "likely_voter", "random")  # addendum §6a: the three lists
SHORT = {"causal_forest": "cf", "t_learner": "tl", "likely_voter": "likely", "random": "random"}

# addendum §5, in the document's own order. `comparator = None` means the comparator is random
# targeting, which RATE already encodes as zero: TOC subtracts the overall mean, i.e. exactly
# the expected score of a randomly chosen top-k, so "RATE != 0" IS the test against random
# targeting. Identical to how the Criteo pre-registration's P4-P6 were operationalised.
# `priority_random`'s own RATE is reported beside it as the diagnostic that this zero is right.
HOLM_FAMILY = (
    ("m1", "causal_forest", "likely_voter", "delta"),
    ("m2", "causal_forest", None, "rate_cf"),
    ("m3", "t_learner", "likely_voter", "delta"),
)

ARM = "mich:michigan"
RESULTS_DIR = Path("results")
JSON_NAME = "michigan_eval.json"
TABLE_NAMES = {
    "m1_m3": "m1_m3.csv",
    "budget_curve": "budget_curve.csv",
    "vote_history": "who_picked_vote_history.csv",
    "age_band": "who_picked_age_band.csv",
    "hh_size": "who_picked_hh_size.csv",
}

# addendum §7, written before the test half was read so the one that applies is quoted.
OUTCOME_WORDINGS = {
    "positive": (
        "In this trial, the uplift model picks people who gain more from the letter than the "
        "likely-voter list does, by [X +/- Y] extra votes per 1,000 at a 20% budget."),
    "null": (
        "The likely-voter list is as good. Targeting on predicted uplift did no better than "
        "the list a campaign would build anyway, ruling out gains above [U] extra votes per "
        "1,000. The \"who got picked\" bars still show the two lists pick visibly different "
        "people, which is itself the finding."),
    "negative": (
        "The likely-voter list targets better here, and the uplift model adds noise. Reported "
        "in the same words as Criteo's negative case."),
    "near_uniform": (
        "This letter works on nearly everyone, so targeting buys little -- which is still a "
        "decision, and a cheaper one: mail broadly or not at all."),
}
NEVER_CLAIMED = (
    "that any model here should be used to decide who receives political mail",
    "that the results transfer to another election, jurisdiction or mailer",
    "that individual people were identified or could be",
    "that the trial measured backlash",
)
# addendum §9 rule 4: M1 is the same kind of paired contrast as Criteo's Delta_exp, so S6b's
# failure applies to it; the limitation is restated beside a POSITIVE M1 only (S1-null and S6a,
# which passed, support the null and negative readings).
S6B_LIMITATION = (
    "Criteo pre-registration §6a, carried onto M1 by addendum §9 rule 4: S6b failed at both "
    "simulated sizes, so the positive direction of a Delta-between-rankers estimand was never "
    "validated in simulation at n = 20,000-200,000. A positive M1 is reported with this "
    "limitation attached.")
CAVEATS = (
    "The 5-fold cross-fit inside the test half uses sklearn KFold(shuffle=True), the machinery "
    "the Criteo pre-registration fixes and this addendum adopts unchanged; it does not group by "
    "household, so a housemate can sit in the fold their household-mate's outcome model was "
    "fitted on. Grouping the folds would be a departure from a committed pre-registration and "
    "was not taken. The household bootstrap, which is what the standard errors come from, does "
    "group by household.",
    "The split, the bootstrap and the ranking are all per person. Ranking households and "
    "reporting per 1,000 letters is allowed by the addendum as a labelled secondary, if cheap; "
    "it is not computed here.",
    "The trial did not measure backlash, annoyance or any other harm, and no number here "
    "speaks to it.",
)


# --------------------------------------------------------------------------------------
# loading: the two halves of the Neighbors + Control population
# --------------------------------------------------------------------------------------

def _frame_and_split(frame=None, split=None):
    """The cleaned Michigan file and the household split written by `upl.michigan split`."""
    if frame is None:
        frame = load_michigan()
    if split is None:
        if not SPLIT_OUT_PATH.exists():
            raise FileNotFoundError(
                f"{SPLIT_OUT_PATH} is missing: run `python -m upl.michigan split`")
        split = pd.read_parquet(SPLIT_OUT_PATH, columns=["row", "is_test"])
    return frame, split


def _half(frame: pd.DataFrame, split: pd.DataFrame, want_test: bool) -> pd.DataFrame:
    """One side of the split, as a fresh 0..n-1 indexed frame.

    `row` indexes the FULL cleaned frame (the profile step's convention), so the arm filter never has to be
    rebuilt here: the split file already contains Neighbors + Control rows and nothing else.
    """
    mask = split["is_test"].to_numpy(dtype=bool) == bool(want_test)
    rows = split.loc[mask, "row"].to_numpy()
    out = frame.iloc[rows].reset_index(drop=True)
    unexpected = sorted(set(out["treatment"]) - set(ANALYSIS_ARMS))
    if unexpected:
        raise ValueError(f"split contains non-analysis arm(s): {unexpected}")
    return out


def load_test_half(repo_root=".", frame=None, split=None) -> pd.DataFrame:
    """The held-out half of the Michigan analysis population. **Gated**.

    `upl.gate.require_michigan_preregistered` is called before a single row is read, so
    importing this function and calling it directly cannot get round the pre-registration
    either. `run` calls the gate again first.
    """
    gate.require_michigan_preregistered(repo_root)
    frame, split = _frame_and_split(frame, split)
    return _half(frame, split, True)


def load_training_half(frame=None, split=None) -> pd.DataFrame:
    """The training half. Not gated: the pre-registration only protects the held-out half."""
    frame, split = _frame_and_split(frame, split)
    return _half(frame, split, False)


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """The eight pre-registered features, in their fixed order, as float64."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature column(s): {missing}")
    return df[list(FEATURES)].to_numpy(dtype=np.float64)


def treated(df: pd.DataFrame) -> np.ndarray:
    """1 for the Neighbors mailer, 0 for Control."""
    return (df["treatment"].to_numpy() == TREATED_ARM).astype(np.int8)


def outcome(df: pd.DataFrame) -> np.ndarray:
    return df[OUTCOME].to_numpy().astype(np.int8)


# --------------------------------------------------------------------------------------
# the four pre-registered rankers (addendum §4)
# --------------------------------------------------------------------------------------

class LikelyVoterRanker(learners_mod.Ranker):
    """"Likely voters": P(voted | x, Control), fit on **Control training rows** only.

    What a campaign does without a trial -- mail the people most likely to vote -- and the
    honest comparator for Michigan, exactly as the exposure ranker is for Criteo.

    It lives here rather than in `upl.learners` because it is specific to this trial: Criteo's
    comparator of the same shape (`ResponseRanker`, P(visit | x, treated)) is fit on TREATED
    rows, which is a different quantity -- "who responds when nudged" rather than "who acts
    anyway without the nudge". Adding a fourth control-side variant to the fixed Criteo
    ranker registry would change what `upl.learners.RANKERS` means for the C1 analysis that
    is already run and logged.
    """

    name = "likely_voter"

    def fit(self, X, t, y, **kw):
        X = np.asarray(X, dtype=np.float64)
        control = np.asarray(t).astype(int) == 0
        y = np.asarray(y)
        self.model_ = learners_mod.fit_classifier(X[control], y[control], self.seed)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.proba1(np.asarray(X, dtype=np.float64))


RANKER_CLASSES = {
    "causal_forest": learners_mod.CausalForestLearner,
    "t_learner": learners_mod.TLearner,
    "likely_voter": LikelyVoterRanker,
    "random": learners_mod.RandomRanker,
}


def build_rankers(seed: int = SEED) -> dict:
    return {name: RANKER_CLASSES[name](seed=seed) for name in RANKER_NAMES}


def fit_rankers(train: pd.DataFrame, seed: int = SEED, verbose: bool = True) -> dict:
    """Fit all four rankers on the training half. Library defaults, equal budget."""
    X, t, y = feature_matrix(train), treated(train), outcome(train)
    fitted, seconds = {}, {}
    for name, ranker in build_rankers(seed).items():
        t0 = time.perf_counter()
        fitted[name] = ranker.fit(X, t, y)
        seconds[name] = round(time.perf_counter() - t0, 3)
        if verbose:
            print(f"  fitted {name} on {len(X)} training rows in {seconds[name]:.1f}s",
                  flush=True)
    return fitted, seconds


# --------------------------------------------------------------------------------------
# propensity: the known design share, and the block-level sensitivity (addendum §3)
# --------------------------------------------------------------------------------------

def design_propensity(analysis: pd.DataFrame) -> float:
    """The realised Neighbors share of the whole analysis population (addendum §3).

    Checked against the committed 0.166494 so that a changed population cannot quietly
    re-define the pre-registered propensity.
    """
    e = float((analysis["treatment"].to_numpy() == TREATED_ARM).mean())
    if abs(round(e, 6) - E_PREREG) > E_PREREG_TOL:
        raise ValueError(
            f"realised Neighbors share {e:.8f} does not match the pre-registered "
            f"{E_PREREG} (addendum §3); the analysis population has changed")
    return e


def block_propensity(analysis: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Addendum §3's sensitivity: the realised Neighbors share within each geographic block.

    Computed over the WHOLE analysis population (both halves), because the quantity it stands
    in for is a property of the randomisation, not of the half that happens to be held out;
    the split was drawn without reference to the arm, so neither half's share is biased and
    the pooled one is the less noisy estimate. No outcome is read to build it.

    Blocks are not degenerate in this file: the realised share runs from 0.065 to 0.360 across
    all 10,000 blocks (smallest block 13 people), so no clipping, shrinkage or fallback to the
    constant is needed and none is applied.
    """
    share = (analysis.assign(_t=(analysis["treatment"].to_numpy() == TREATED_ARM).astype(float))
             .groupby("cluster")["_t"].mean())
    e = share.reindex(rows["cluster"].to_numpy()).to_numpy(dtype=np.float64)
    if np.isnan(e).any():
        raise ValueError("a block in the scored rows is absent from the analysis population")
    if np.any(e <= 0) or np.any(e >= 1):
        raise ValueError(
            "a block's realised Neighbors share is 0 or 1, so the block-level propensity is "
            "degenerate there; the pre-registration's sensitivity cannot be run as written")
    return e


# --------------------------------------------------------------------------------------
# scoring the test half
# --------------------------------------------------------------------------------------

def score_test_half(test: pd.DataFrame, rankers: dict, e_const: float, e_block: np.ndarray,
                    seed: int = SEED) -> dict:
    """Priorities, cross-fitted mu0/mu1 and the AIPW scores under both propensity versions.

    Nothing here is written to disk: the per-row scores are an intermediate, and the
    publishing rules forbid rows and per-row scores leaving the machine at all.
    """
    X, t, y = feature_matrix(test), treated(test), outcome(test)
    mu0, mu1 = crossfit_nuisance(X, t, y, folds=N_FOLDS, seed=seed)

    priorities = {name: np.asarray(r.predict(X), dtype=np.float64) for name, r in rankers.items()}
    orders = {name: np.argsort(-p, kind="stable") for name, p in priorities.items()}

    return {
        "n_rows": int(len(test)),
        "priorities": priorities,
        "orders": orders,
        "scores": {
            "primary": aipw_scores(y, t, mu0, mu1, e_const),
            "pblock": aipw_scores(y, t, mu0, mu1, e_block),
        },
        "mu0_mean": float(mu0.mean()),
        "mu1_mean": float(mu1.mean()),
        "turnout": float(y.mean()),
        "treated_share": float(t.mean()),
    }


# --------------------------------------------------------------------------------------
# the shared-resample bootstrap (addendum §3; the weighted fast path in `upl.boot`)
# --------------------------------------------------------------------------------------

def _ranked(scores: dict, orders: dict, arms: dict) -> dict:
    """Each arm's scores pre-sorted into each ranker's fixed rank order (the weighted fast path)."""
    return {arm: {name: scores[arm][orders[name]] for name in names}
            for arm, names in arms.items()}


def _rate_points(ranked_arm: dict, n_rows: int) -> dict:
    """RATE-Qini per ranker on the observed data (every row weight 1).

    Through `boot.weighted_rate` rather than `rate.rate` so that the point estimate and the B
    bootstrap estimates come out of one expression; at unit weights the two are algebraically
    identical (pinned by tests/unit/test_mich.py).
    """
    ones = np.ones(n_rows, dtype=np.float64)
    return {name: float(boot.weighted_rate(None, s_o, ones, weight=RATE_METHOD))
            for name, s_o in ranked_arm.items()}


def _uplift_points(ranked_arm: dict, n_rows: int, names, fracs) -> dict:
    ones = np.ones(n_rows, dtype=np.float64)
    return {name: boot.weighted_uplift_at(None, ranked_arm[name], ones, fracs) for name in names}


def bootstrap_arms(cluster_ids, orders: dict, ranked: dict, B: int, seed: int,
                   uplift_rankers=(), fracs=BUDGETS, label: str = "",
                   progress_every: int = 100) -> dict:
    """B resamples of whole clusters, shared across rankers, arms and budgets.

    One weight array per resample serves every ranker, both propensity arms and all ten
    budgets, so every difference this feeds is paired: the population noise cancels and only
    the ranking (or the propensity version) differs. That is what addendum §3's "resamples
    shared across rankers" and §6a's "shared across the three lists" require.
    """
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    out = {arm: {name: np.empty(B, dtype=float) for name in names}
           for arm, names in ranked.items()}
    out["uplift"] = {name: np.empty((B, len(fracs)), dtype=float) for name in uplift_rankers}

    t0 = time.perf_counter()
    for b, w in enumerate(boot.boot_weights(cluster_ids, B, seed)):
        for name, order in orders.items():
            w_o = w[order]
            for arm, names in ranked.items():
                if name in names:
                    out[arm][name][b] = boot.weighted_rate(
                        None, ranked[arm][name], w_o, weight=RATE_METHOD)
            if name in out["uplift"]:
                out["uplift"][name][b] = boot.weighted_uplift_at(
                    None, ranked["primary"][name], w_o, fracs)
        if b == 0 or (b + 1) % progress_every == 0 or b + 1 == B:
            print(f"  [{label}] resample {b + 1}/{B} "
                  f"({time.perf_counter() - t0:.1f}s elapsed)", flush=True)
    return out


def _se(draws) -> float:
    return float(np.std(np.asarray(draws, dtype=float), ddof=1))


# --------------------------------------------------------------------------------------
# M1-M3 (addendum §5)
# --------------------------------------------------------------------------------------

def _differences(points: dict, draws: dict) -> dict:
    """{comparison id: (point estimate, per-resample estimates)} for the M1-M3 family."""
    out = {}
    for mid, learner, comparator, _kind in HOLM_FAMILY:
        if comparator is None:  # vs random targeting, which RATE encodes as zero
            out[mid] = (points[learner], draws[learner])
        else:
            out[mid] = (points[learner] - points[comparator],
                        draws[learner] - draws[comparator])
    return out


def _test_row(mid: str, learner: str, comparator, kind: str, estimate: float, se: float) -> dict:
    # se == 0 can only happen on degenerate input (a constant score, or clusters that never
    # vary); calling that "no evidence against the null" is the conservative reading.
    p_raw = float(upl_stats.z_pvalue(estimate, se)) if se > 0 else 1.0
    z = float(estimate / se) if se > 0 else 0.0
    lo, hi = upl_stats.normal_ci(estimate, se, CI_LEVEL)
    return {
        "id": mid,
        "learner": learner,
        "comparator": comparator if comparator is not None else "random targeting (RATE = 0)",
        "metric": f"{mid}_{kind}",
        "estimate": float(estimate),
        "se": float(se),
        "z": z,
        "p_raw": p_raw,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def holm_family(points: dict, draws: dict) -> tuple:
    """M1-M3 with raw and Holm-adjusted p-values, in the addendum's own order."""
    diffs = _differences(points, draws)
    rows = []
    for mid, learner, comparator, kind in HOLM_FAMILY:
        estimate, dd = diffs[mid]
        rows.append(_test_row(mid, learner, comparator, kind, estimate, _se(dd)))

    for row, p in zip(rows, upl_stats.holm([r["p_raw"] for r in rows])):
        row["p_holm"] = float(p)
        row["significant_holm"] = bool(p < ALPHA)
        row["family_size"] = len(HOLM_FAMILY)
    return rows, diffs


def sensitivity_rows(rows: list, points: dict, draws: dict, kind_label: str) -> list:
    """M1-M3 recomputed on a sensitivity arm, beside the primary rows it is compared with."""
    sens_rows, _ = holm_family(points, draws)
    out = []
    for primary, sens in zip(rows, sens_rows):
        out.append({
            "id": sens["id"],
            "arm": kind_label,
            "estimate": sens["estimate"],
            "se": sens["se"],
            "z": sens["z"],
            "p_raw": sens["p_raw"],
            "p_holm": sens["p_holm"],
            "significant_holm": sens["significant_holm"],
            "sign_differs": bool(np.sign(sens["estimate"]) != np.sign(primary["estimate"])),
            "significance_differs": bool(
                sens["significant_holm"] != primary["significant_holm"]),
        })
    return out


# --------------------------------------------------------------------------------------
# the budget curve (addendum §6a)
# --------------------------------------------------------------------------------------

def budget_curve(points: dict, hh_draws: dict, block_draws: dict, fracs=BUDGETS) -> list:
    """Extra votes per 1,000 people targeted at each k, with percentile CIs and the block SE.

    The interval is the 95% **percentile** interval of the household resamples, which is what
    addendum §6a fixes (M1-M3's intervals are normal, from the bootstrap SE, which is what §5
    fixes -- the two differ on purpose, and each follows its own section).
    """
    out = []
    for i, frac in enumerate(fracs):
        for name in BUDGET_LISTS:
            draws = hh_draws[name][:, i] * PER_1000
            lo, hi = np.percentile(draws, [100 * (1 - CI_LEVEL) / 2,
                                           100 * (1 + CI_LEVEL) / 2])
            out.append({
                "k": float(frac),
                "k_pct": int(round(frac * 100)),
                "list": name,
                "short": SHORT[name],
                "per_1000": float(points[name][i] * PER_1000),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "se": _se(draws),
                "sensitivity_se_blocks": _se(block_draws[name][:, i] * PER_1000),
            })
    return out


# --------------------------------------------------------------------------------------
# "who got picked" (addendum §6b)
# --------------------------------------------------------------------------------------

AGE_BANDS = ("18-29", "30-44", "45-64", "65+")
AGE_EDGES = (-np.inf, 29, 44, 64, np.inf)
HH_BANDS = ("1", "2", "3+")
HISTORY_BANDS = tuple(str(i) for i in range(6))
TRAITS = ("vote_history", "age_band", "hh_size")
# every trait's fixed, complete band set -- used by the post hoc complementary suppression
# to tell "this list is missing exactly one band" apart from "missing several"
TRAIT_FULL_BANDS = {"vote_history": HISTORY_BANDS, "age_band": AGE_BANDS, "hh_size": HH_BANDS}


def trait_bands(df: pd.DataFrame) -> dict:
    """The three publishable traits as ordered categorical bands (addendum §6b).

    Marginal only: each trait is banded on its own and the three are never crossed.
    """
    history = sum(df[c].to_numpy().astype(int) for c in HISTORY)
    size = df["hh_size"].to_numpy().astype(int)
    return {
        "vote_history": pd.Categorical(
            pd.Series(history).astype(str), categories=HISTORY_BANDS, ordered=True),
        "age_band": pd.cut(df["age_2006"].to_numpy(), bins=AGE_EDGES, labels=list(AGE_BANDS),
                           ordered=True),
        "hh_size": pd.Categorical(
            np.where(size <= 1, "1", np.where(size == 2, "2", "3+")),
            categories=HH_BANDS, ordered=True),
    }


def _slug(value: str) -> str:
    return (str(value).lower().replace("-", "_").replace("+", "plus")
            .replace(" ", "_").replace(".", "_"))


def _records(df: pd.DataFrame) -> list:
    """DataFrame rows as plain-Python dicts (numpy scalars are not JSON-serialisable)."""
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
            for rec in df.to_dict(orient="records")]


def _suppress_table(table: pd.DataFrame, min_cell: int, complementary: bool) -> tuple:
    """Drop every cell under `min_cell`; with `complementary=True` also drop a list's current
    smallest remaining cell whenever EXACTLY one of its cells fell under the floor:
    otherwise that one missing cell is recoverable as (published total -
    published cells), since every list's total (`k_n`, or `n_rows` for the whole population)
    is itself published. `table` must still carry every band for every list (including a
    literal 0 for a band nobody in that list's top-k happens to have): that is what makes
    "exactly one cell under the floor" and "the smallest remaining cell" well defined per list.
    Returns (kept_table, number of cells suppressed in this call).
    """
    keep = table["n"] >= min_cell
    suppressed = int((~keep).sum())
    kept = table.loc[keep].reset_index(drop=True)
    if complementary:
        below_per_list = table.groupby("list")["n"].apply(lambda s: int((s < min_cell).sum()))
        extra_idx = []
        for list_name, count_below in below_per_list.items():
            if count_below == 1:
                sub = kept.loc[kept["list"] == list_name]
                if len(sub):
                    extra_idx.append(sub["n"].idxmin())
        if extra_idx:
            suppressed += len(extra_idx)
            kept = kept.drop(index=extra_idx).reset_index(drop=True)
    return kept, suppressed


def who_got_picked(test: pd.DataFrame, orders: dict, k: float = K_PICKED,
                   min_cell: int = publish.MIN_CELL, complementary: bool = True) -> dict:
    """Marginal composition of each list's top-k, beside the whole test half (addendum §6b).

    One long table per trait with columns (trait, band, list, n, share). Long rather than one
    column per list because `upl.publish.check_table` enforces the minimum on a column named
    `n`, so every published count is checked, not just the first.

    **Suppression.** A band whose count falls under the 100-person minimum is dropped, not
    rounded or merged: the bands themselves are fixed by the addendum, so merging them would
    be a departure, and the addendum's own rationale for rejecting the full cross is that
    small cells "would be suppressed". With `complementary=True` (the default), a list
    with exactly one cell under the floor also has its smallest remaining cell suppressed, so
    no suppressed value is recoverable as (published total - published cells). The number
    suppressed, and the share of each list the published bands still cover, are reported so
    suppression is never invisible.
    """
    bands = trait_bands(test)
    n_rows = len(test)
    k_n = max(1, min(n_rows, int(round(k * n_rows))))

    picks = {"population": np.arange(n_rows)}
    for name in BUDGET_LISTS:
        picks[name] = orders[name][:k_n]

    tables, suppressed = {}, 0
    for trait in TRAITS:
        rows = []
        for list_name, idx in picks.items():
            counts = pd.Series(bands[trait]).iloc[idx].value_counts().reindex(
                pd.Series(bands[trait]).cat.categories, fill_value=0)
            total = int(counts.sum())
            for band, n in counts.items():
                rows.append({
                    "trait": trait,
                    "band": str(band),
                    "list": list_name,
                    "n": int(n),
                    "share": float(n) / total if total else 0.0,
                })
        raw_table = pd.DataFrame(rows)
        table, trait_suppressed = _suppress_table(raw_table, min_cell, complementary)
        suppressed += trait_suppressed
        tables[trait] = publish.check_table(table, min_cell=min_cell)

    coverage = {}
    for trait, table in tables.items():
        for list_name in picks:
            sub = table.loc[table["list"] == list_name, "share"]
            coverage[f"{trait}:{list_name}"] = float(sub.sum())

    return {
        "k": float(k),
        "k_n": int(k_n),
        "n_rows": int(n_rows),
        "tables": {t: _records(df) for t, df in tables.items()},
        "frames": tables,
        "suppressed_cells": int(suppressed),
        "min_cell": int(min_cell),
        "suppression": "complementary" if complementary else "min_cell",
        "published_share_covered": coverage,
    }


# --------------------------------------------------------------------------------------
# result assembly, publishing checks and the ledger
# --------------------------------------------------------------------------------------

def _m1_m3_table(rows: list) -> pd.DataFrame:
    return pd.DataFrame([{
        "comparison": r["id"],
        "learner": r["learner"],
        "comparator": r["comparator"],
        "estimate": r["estimate"],
        "se": r["se"],
        "p_raw": r["p_raw"],
        "p_holm": r["p_holm"],
        "significant_holm": r["significant_holm"],
    } for r in rows])


def _budget_table(curve: list) -> pd.DataFrame:
    return pd.DataFrame(curve)[["k_pct", "list", "per_1000", "ci_lo", "ci_hi", "se",
                                "sensitivity_se_blocks"]]


def flat_metrics(result: dict) -> dict:
    """Every number in the result, flattened to one metric name per number.

    The ledger rule is one row per number, read back by metric name, so
    this dict is both what gets logged and the JSON's own index of its numbers: they cannot
    drift apart. Booleans are logged as 1/0 so a check can read them.
    """
    m = {
        "mich_B": result["B"],
        "mich_n_test_rows": result["n_test_rows"],
        "mich_n_train_rows": result["n_train_rows"],
        "mich_n_households": result["n_households"],
        "mich_n_blocks": result["n_blocks"],
        "mich_e_design": result["e_design"],
        "mich_turnout_test": result["turnout_test"],
        "mich_treated_share_test": result["treated_share_test"],
        "mich_ate_aipw": result["ate_aipw"],
        "mich_ate_aipw_pblock": result["ate_aipw_pblock"],
    }
    for name, block in result["rate_qini"].items():
        short = SHORT[name]
        m[f"mich_rate_qini_{short}"] = block["rate_qini"]
        m[f"mich_rate_qini_se_{short}"] = block["se"]
        m[f"mich_rate_qini_ci_lo_{short}"] = block["ci_lo"]
        m[f"mich_rate_qini_ci_hi_{short}"] = block["ci_hi"]

    for row in result["holm_family"]:
        m[row["metric"]] = row["estimate"]
        m[f"{row['id']}_se"] = row["se"]
        m[f"{row['id']}_z"] = row["z"]
        m[f"{row['id']}_p_raw"] = row["p_raw"]
        m[f"{row['id']}_p_holm"] = row["p_holm"]
        m[f"{row['id']}_ci_lo"] = row["ci_lo"]
        m[f"{row['id']}_ci_hi"] = row["ci_hi"]
        m[f"{row['id']}_significant_holm"] = 1.0 if row["significant_holm"] else 0.0

    for row in result["sensitivity_pblock"]:
        m[f"pblock_{row['id']}_estimate"] = row["estimate"]
        m[f"pblock_{row['id']}_se"] = row["se"]
        m[f"pblock_{row['id']}_p_holm"] = row["p_holm"]
        m[f"pblock_{row['id']}_differs"] = (
            1.0 if (row["sign_differs"] or row["significance_differs"]) else 0.0)
    for row in result["sensitivity_blocks"]:
        m[f"blocks_{row['id']}_se"] = row["se"]
        m[f"blocks_{row['id']}_p_holm"] = row["p_holm"]
        m[f"blocks_{row['id']}_differs"] = (
            1.0 if (row["sign_differs"] or row["significance_differs"]) else 0.0)

    for point in result["budget_curve"]:
        tag = f"uplift{point['k_pct']}_{point['short']}"
        m[tag] = point["per_1000"]
        m[f"{tag}_ci_lo"] = point["ci_lo"]
        m[f"{tag}_ci_hi"] = point["ci_hi"]
        m[f"{tag}_se"] = point["se"]
        m[f"{tag}_se_blocks"] = point["sensitivity_se_blocks"]

    picked = result["who_got_picked"]
    m["mich_picked_k_n"] = picked["k_n"]
    m["mich_picked_suppressed_cells"] = picked["suppressed_cells"]
    for trait, records in picked["tables"].items():
        for rec in records:
            tag = f"picked_{trait}_{_slug(rec['band'])}_{_slug(rec['list'])}"
            m[f"{tag}_share"] = rec["share"]
            m[f"{tag}_n"] = rec["n"]

    m["mich_s6b_limitation_applies"] = 1.0 if result["s6b_limitation_applies"] else 0.0
    return m


def _write_tables(out_dir: Path, tables: dict) -> None:
    """Every table through `upl.publish.check_table` before it is written (addendum §6b)."""
    for key, frame in tables.items():
        publish.check_table(frame)
        frame.to_csv(out_dir / TABLE_NAMES[key], index=False)


def analyse(train: pd.DataFrame, test: pd.DataFrame, B: int, seed: int = SEED,
            e_design: float = None) -> tuple:
    """Everything from the two halves to the finished numbers. Returns (result, tables).

    Split out of `run` so the whole chain -- fit, score, bootstrap, Holm, budget curve, who
    got picked -- can be exercised end to end on a synthetic fixture in the unit tests, where
    the real file's propensity check does not apply. `e_design=None` (the only value `run`
    ever passes) means "take it from the data and check it against the committed 0.166494".

    A thin wrapper over `analyse_with_draws`, which is the same computation and also hands
    back the household resamples the post hoc step needs. Keeping this two-value signature means
    no caller and no number changes (the post hoc additions add to the analysis, never alter it).
    """
    result, tables, _draws = analyse_with_draws(train, test, B, seed, e_design)
    return result, tables


def analyse_with_draws(train: pd.DataFrame, test: pd.DataFrame, B: int, seed: int = SEED,
                       e_design: float = None) -> tuple:
    """`analyse`, plus the per-resample draws it computed. Returns (result, tables, draws).

    The post hoc paired budget difference and expected-random line have to be
    computed on the SAME household resamples as the pre-registered per-list intervals, or the
    difference is not paired and the population noise does not cancel. Rather than re-running
    the bootstrap beside the analysis (two sets of resamples, and a second chance to diverge),
    the analysis hands its own draws back and the post hoc step works from them. `draws` holds
    per-row AIPW scores and sort orders, so it never leaves the process: nothing in it is
    written, logged or returned by `run`.
    """
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    t_start = time.perf_counter()
    analysis = pd.concat([train, test], ignore_index=True)
    print(f"michigan: {len(train)} training rows, {len(test)} test rows "
          f"({test['hh_id'].nunique()} households, {test['cluster'].nunique()} blocks)",
          flush=True)

    e_const = design_propensity(analysis) if e_design is None else float(e_design)
    e_block = block_propensity(analysis, test)
    print(f"  design propensity e = {e_const:.6f}; block shares "
          f"{e_block.min():.4f}..{e_block.max():.4f}", flush=True)

    rankers, fit_seconds = fit_rankers(train, seed)
    scored = score_test_half(test, rankers, e_const, e_block, seed)
    del rankers  # the fitted causal forest is not needed past this point, and is never written

    arms = {"primary": RANKER_NAMES, "pblock": tuple(n for n in RANKER_NAMES if n != "random")}
    ranked = _ranked(scored["scores"], scored["orders"], arms)
    n_rows = scored["n_rows"]

    points = _rate_points(ranked["primary"], n_rows)
    pblock_points = _rate_points(ranked["pblock"], n_rows)
    uplift_points = _uplift_points(ranked["primary"], n_rows, BUDGET_LISTS, BUDGETS)

    hh = bootstrap_arms(test["hh_id"].to_numpy(), scored["orders"], ranked, B, seed,
                        uplift_rankers=BUDGET_LISTS, label="households")
    # The block sensitivity: the same statistics re-bootstrapped over the 10,000 geographic blocks.
    # Reported as a second standard error only; blocks were used in assignment but are not the
    # unit, and over-clustering widens the intervals without a design reason.
    blocks = bootstrap_arms(test["cluster"].to_numpy(), scored["orders"],
                            {"primary": ranked["primary"]}, B, seed,
                            uplift_rankers=BUDGET_LISTS, label="blocks")

    rows, _diffs = holm_family(points, hh["primary"])
    rate_block = {}
    for name, value in points.items():
        se = _se(hh["primary"][name])
        lo, hi = upl_stats.normal_ci(value, se, CI_LEVEL)
        rate_block[name] = {"rate_qini": float(value), "se": se, "ci_lo": lo, "ci_hi": hi}

    curve = budget_curve(uplift_points, hh["uplift"], blocks["uplift"])
    picked = who_got_picked(test, scored["orders"])

    result = {
        "B": int(B),
        "seed": int(seed),
        "rate_method": RATE_METHOD,
        "alpha": ALPHA,
        "holm_family_size": len(HOLM_FAMILY),
        "n_train_rows": int(len(train)),
        "n_test_rows": int(n_rows),
        "n_households": int(test["hh_id"].nunique()),
        "n_blocks": int(test["cluster"].nunique()),
        "features": list(FEATURES),
        "rankers": list(RANKER_NAMES),
        "fit_seconds": fit_seconds,
        "e_design": float(e_const),
        # addendum §3's block-level sensitivity still runs (block_propensity above); its min
        # and max are printed to the console only, never written here: they
        # encode blocks by how few people were mailed in them (as few as 2 of 31), which is a
        # count under the Michigan publishing floor on a forbidden identifier dimension.
        "turnout_test": scored["turnout"],
        "treated_share_test": scored["treated_share"],
        "mu0_mean": scored["mu0_mean"],
        "mu1_mean": scored["mu1_mean"],
        "ate_aipw": float(scored["scores"]["primary"].mean()),
        "ate_aipw_pblock": float(scored["scores"]["pblock"].mean()),
        "rate_qini": rate_block,
        "holm_family": rows,
        "sensitivity_pblock": sensitivity_rows(
            rows, pblock_points, hh["pblock"], "block-level realised Neighbors share"),
        "sensitivity_blocks": sensitivity_rows(
            rows, points, blocks["primary"], "bootstrap clustered on geographic blocks"),
        "budget_curve": curve,
        "who_got_picked": {k: v for k, v in picked.items() if k != "frames"},
        "label": MICHIGAN_LICENCE_NOTE,
        "publishing_rules": MICHIGAN_RULES_NOTE,
        "outcome_wordings": OUTCOME_WORDINGS,
        "never_claimed": list(NEVER_CLAIMED),
        "caveats": list(CAVEATS),
    }

    m1 = next(r for r in rows if r["id"] == "m1")
    m2 = next(r for r in rows if r["id"] == "m2")
    result["s6b_limitation_applies"] = bool(m1["estimate"] > 0)
    result["s6b_limitation"] = S6B_LIMITATION if m1["estimate"] > 0 else ""
    # The facts addendum §7 keys its four wordings on, laid out so that choosing between them
    # is mechanical for whoever writes the page. The choice itself is not made here: this module
    # is the analysis code, and §7's "near-uniform" row needs a judgement about what counts as
    # a tight CI that the addendum does not settle.
    result["outcome_inputs"] = {
        "m1_estimate": m1["estimate"],
        "m1_significant_holm": m1["significant_holm"],
        "m1_ci_lo": m1["ci_lo"],
        "m1_ci_hi": m1["ci_hi"],
        "m2_estimate": m2["estimate"],
        "m2_significant_holm": m2["significant_holm"],
        "m2_ci_lo": m2["ci_lo"],
        "m2_ci_hi": m2["ci_hi"],
        "rate_qini_random": rate_block["random"]["rate_qini"],
        "rate_qini_random_ci": [rate_block["random"]["ci_lo"], rate_block["random"]["ci_hi"]],
    }
    result["seconds"] = round(time.perf_counter() - t_start, 1)
    result["metrics"] = flat_metrics(result)

    tables = {"m1_m3": _m1_m3_table(rows), "budget_curve": _budget_table(curve)}
    tables.update({trait: picked["frames"][trait] for trait in TRAITS})

    draws = {
        "B": int(B),
        "seed": int(seed),
        "fracs": tuple(BUDGETS),
        "hh_rate": hh["primary"],
        "hh_uplift": hh["uplift"],
        "rate_points": points,
        "uplift_points": uplift_points,
        "scores": scored["scores"]["primary"],
        "orders": scored["orders"],
        "hh_ids": test["hh_id"].to_numpy(),
    }
    return result, tables, draws


def run(B: int, out, seed: int = SEED, repo_root: str = ".") -> dict:
    """The whole Michigan analysis: rankers, M1-M3, the budget curve, who got picked."""
    gate.require_michigan_preregistered(repo_root)  # FIRST: before any row is read
    # checked before the load, not inside the bootstrap: the full run is long, and a
    # bad --B should fail in the first second, not after the file is read and the forest fitted.
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame, split = _frame_and_split()
    train = load_training_half(frame, split)
    test = load_test_half(repo_root, frame, split)

    result, tables = analyse(train, test, B, seed)
    _write_tables(out_dir, tables)

    json_path = out_dir / JSON_NAME
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {json_path}: {len(result['metrics'])} numbers, "
          f"{len(tables)} tables", flush=True)

    _log(result, out_dir)
    return result


def _log(result: dict, out_dir: Path) -> None:
    try:
        out_dir.resolve().relative_to(RESULTS_DIR.resolve())
    except ValueError:
        print(f"{out_dir} is not under {RESULTS_DIR}/: smoke run, nothing logged", flush=True)
        return

    from upl import experiments

    if result["B"] != PREREG_B:
        # Not blocked: a sensitivity run at another B is legitimate. But the ledger must not
        # quietly carry non-pre-registered standard errors as if they were the ones §3 fixes,
        # so it is said out loud and B travels in every row's notes.
        print(f"WARNING: the pre-registration fixes B = {PREREG_B}; logging a "
              f"B = {result['B']} run to {out_dir} is a departure and must be reported as one",
              flush=True)
    note = (f"B={result['B']} shared household bootstrap, seed {result['seed']}; "
            f"Michigan test half ({result['n_test_rows']} people); {MICHIGAN_LICENCE_NOTE}")
    for metric, value in result["metrics"].items():
        experiments.log_run(ARM, metric, value, "baseline", notes=note)
    print(f"logged {len(result['metrics'])} rows to results/experiments.csv", flush=True)


# --------------------------------------------------------------------------------------
# fixpass: three POST HOC additions to the Michigan analysis. Nothing
# here changes a pre-registered number: the reproduction check exists to prove that.
#
# Paired budget difference: the pre-registered null wording's [U] slot was filled from
# `m1_ci_hi x 1,000`, which is RATE-Qini x 1,000 -- an area over every budget from 0 to 100% --
# and not "extra votes per 1,000 at a 20% budget", which is the unit the addendum's own wording
# fixes. The paired causal-forest-minus-likely-voter difference at each pre-registered budget,
# on the same household resamples, is the quantity in that unit. It was never computed.
#
# Expected-random line: the pre-registered random ranker is one random ordering. Its RATE-Qini
# came out at -0.0021 with a CI excluding zero, so the Michigan random check fails, and its
# budget curve sits well below the value random targeting actually has in expectation. That
# expectation is known exactly -- a random top-k has the population's mean score at every k, so
# the expected-random line is the AIPW ATE in extra votes per 1,000, flat in k. The single draw
# is kept (it is a pre-registered output); where it sits among fresh random orderings is
# reported beside it.
# --------------------------------------------------------------------------------------

FIXPASS_JSON_NAME = "fixpass.json"
FIXPASS_TABLE_NAME = "budget_paired.csv"
FIXPASS_RANDOM_DRAWS = 500  # fixed before the run: `fixpass --random-draws 500`
REPRO_TOL = 1e-9  # fixed before the run: must match to 1e-9, else exit 1 and log nothing
PAIRED_COMPARISON = "causal_forest_minus_likely_voter"
POST_HOC = "post hoc"
REFERENCE_JSON = RESULTS_DIR / "michigan" / JSON_NAME
PAIRING_CHECK_RESAMPLES = 2

FIXPASS_LABELS = {
    "paired": (
        f"{POST_HOC}: causal forest minus likely voters, extra votes per 1,000 people "
        "targeted, at each pre-registered budget, paired on the same household resamples and "
        "seed as the pre-registered run; 95% percentile interval (the interval type addendum "
        "§6a fixes for budget quantities). Computed after the test half was read."),
    "random_expected": (
        f"{POST_HOC}: the expected value of random targeting, which is the AIPW ATE in extra "
        "votes per 1,000 and is the same at every budget, with a household-bootstrap 95% "
        "percentile interval. A randomly chosen top-k has the population's mean score for any "
        "k, so this line is flat; it is not an average over drawn orderings."),
    "random_draws": (
        f"{POST_HOC}: RATE-Qini of fresh random orderings over the same AIPW scores, and the "
        "percentile the single pre-registered random ordering sits at among them."),
}
PREREG_RANDOM_LABEL = "one random ordering (pre-registered); unlucky draw"
PERCENTILE_DEFINITION = (
    "the percentage of the fresh random orderings whose RATE-Qini is strictly below the "
    "pre-registered ordering's")


class ReproductionFailure(ValueError):
    """The refit did not reproduce the committed pre-registered numbers."""


def reproduction_check(result: dict, reference: dict, tol: float = REPRO_TOL) -> list:
    """Compare a fresh result's pre-registered numbers with the committed ones.

    Compared: the M1-M3 point estimates and every budget-curve `per_1000` point. These are
    computed at unit weights and do not depend on B, so a B = 20 smoke reproduces them exactly
    if and only if the refit is deterministic -- which is the whole point of the check.

    Not compared: standard errors, p-values and interval limits. They come from the B
    resamples, so they move with B by design and a mismatch would say nothing.

    Returns a list of problem strings (empty when everything reproduces).
    """
    problems = []

    ref_rows = {row.get("id"): row for row in reference.get("holm_family", [])}
    for row in result.get("holm_family", []):
        ref = ref_rows.get(row["id"])
        if ref is None:
            problems.append(f"{row['id']}: missing from the reference")
            continue
        got, want = float(row["estimate"]), float(ref["estimate"])
        if abs(got - want) > tol:
            problems.append(
                f"{row['id']} estimate {got!r} does not reproduce the reference {want!r} "
                f"(difference {got - want:.3e} > {tol:g})")

    ref_curve = {(int(p["k_pct"]), str(p["list"])): p for p in reference.get("budget_curve", [])}
    for point in result.get("budget_curve", []):
        key = (int(point["k_pct"]), str(point["list"]))
        ref = ref_curve.get(key)
        if ref is None:
            problems.append(f"budget k={key[0]}% {key[1]}: missing from the reference")
            continue
        got, want = float(point["per_1000"]), float(ref["per_1000"])
        if abs(got - want) > tol:
            problems.append(
                f"budget k={key[0]}% {key[1]} per_1000 {got!r} does not reproduce the "
                f"reference {want!r} (difference {got - want:.3e} > {tol:g})")
    return problems


def require_reproduction(result: dict, reference: dict, tol: float = REPRO_TOL) -> None:
    """`reproduction_check`, raising `ReproductionFailure` listing every problem."""
    problems = reproduction_check(result, reference, tol)
    if problems:
        raise ReproductionFailure(
            "the refit does not reproduce the committed pre-registered numbers:\n  "
            + "\n  ".join(problems))


def _percentile_ci(draws: np.ndarray) -> tuple:
    lo, hi = np.percentile(np.asarray(draws, dtype=float),
                           [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2])
    return float(lo), float(hi)


def paired_budget_differences(uplift_points: dict, hh_uplift: dict, fracs=BUDGETS) -> tuple:
    """Causal forest minus likely voters at each budget, in extra votes per 1,000.

    Paired: the difference is taken inside each resample, so the population draw cancels and
    only the ranking differs -- the same pairing addendum §6a requires of the per-list curves,
    which is why the draws come from the analysis rather than from a second bootstrap.

    Returns (rows, diff_draws), where `diff_draws` is (B, len(fracs)) in per-1,000 units.
    """
    cf, likely = BUDGET_LISTS[0], BUDGET_LISTS[1]
    if (cf, likely) != ("causal_forest", "likely_voter"):  # pragma: no cover - guard
        raise ValueError(f"unexpected budget lists: {BUDGET_LISTS}")

    diff_draws = (np.asarray(hh_uplift[cf], dtype=float)
                  - np.asarray(hh_uplift[likely], dtype=float)) * PER_1000
    rows = []
    for i, frac in enumerate(fracs):
        column = diff_draws[:, i]
        lo, hi = _percentile_ci(column)
        rows.append({
            "k": float(frac),
            "k_pct": int(round(frac * 100)),
            "comparison": PAIRED_COMPARISON,
            "per_1000": float((uplift_points[cf][i] - uplift_points[likely][i]) * PER_1000),
            "ci_lo": lo,
            "ci_hi": hi,
            "se": _se(column),
        })
    return rows, diff_draws


def random_expected_line(scores, cluster_ids, B: int, seed: int = SEED, fracs=BUDGETS) -> dict:
    """Random targeting at its expectation: the ATE in extra votes per 1,000, flat in k.

    A uniformly drawn top-k has the population's mean score in expectation, whatever k is, so
    there is nothing to average over draws: the line is the AIPW ATE. The interval is the
    household bootstrap's 95% percentile interval of that mean, on the same resamples (same
    cluster ids, B and seed) the rest of the analysis used.
    """
    scores = np.asarray(scores, dtype=float)
    point = float(scores.mean()) * PER_1000

    draws = np.empty(B, dtype=float)
    for b, w in enumerate(boot.boot_weights(cluster_ids, B, seed)):
        total = float(w.sum())
        if total <= 0:  # pragma: no cover - a resample with no cluster drawn cannot happen
            raise ValueError("random_expected_line: total weight is zero")
        draws[b] = float((w * scores).sum() / total) * PER_1000
    lo, hi = _percentile_ci(draws)

    return {
        "per_1000": point,
        "ci_lo": lo,
        "ci_hi": hi,
        "se": _se(draws),
        "flat_in_k": True,
        "by_budget": [{"k": float(f), "k_pct": int(round(f * 100)), "per_1000": point,
                       "ci_lo": lo, "ci_hi": hi} for f in fracs],
    }


def random_draw_rates(scores, R: int, seed: int = SEED) -> np.ndarray:
    """RATE-Qini of R fresh random orderings over the same AIPW scores.

    Ordering i uses `default_rng(seed + i).permutation(n)` for i = 1..R, i.e. the run seed
    offset by the draw number, so the set is reproducible and disjoint from the
    pre-registered ranker's own draw (which used the seed itself).
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        raise ValueError("random_draw_rates: empty scores")
    if R < 2:
        raise ValueError(f"R must be at least 2 to describe the spread of draws, got {R}")

    ones = np.ones(n, dtype=np.float64)
    out = np.empty(R, dtype=float)
    for i in range(1, R + 1):
        order = np.random.default_rng(seed + i).permutation(n)
        out[i - 1] = boot.weighted_rate(None, scores[order], ones, weight=RATE_METHOD)
    return out


def draw_percentile(draws, value: float) -> float:
    """Where `value` sits among `draws`, as a percentage strictly below it.

    "Strictly below" rather than "at or below" so that the pre-registered draw is not counted
    against itself if it were ever included in the comparison set; it is not.
    """
    d = np.asarray(draws, dtype=float)
    if len(d) == 0:
        raise ValueError("draw_percentile: no draws")
    return float(100.0 * np.mean(d < float(value)))


def _check_paired_resamples(draws: dict, n_check: int = PAIRING_CHECK_RESAMPLES) -> None:
    """Confirm that re-iterating `boot.boot_weights` reproduces the analysis's own resamples.

    The expected-random line re-iterates the bootstrap to get each resample's ATE. `upl.boot`
    guarantees that the same (cluster ids, B, seed) redraws identically; everything paired in
    this section rests on that, so it is checked rather than assumed.
    """
    order = draws["orders"][BUDGET_LISTS[0]]
    expected = draws["hh_uplift"][BUDGET_LISTS[0]]
    want = min(int(n_check), int(draws["B"]))
    for b, w in enumerate(boot.boot_weights(draws["hh_ids"], want, draws["seed"])):
        got = boot.weighted_uplift_at(order, draws["scores"], w, draws["fracs"])
        if not np.allclose(got, expected[b], rtol=0, atol=1e-12):
            raise ValueError(
                f"re-iterated household resample {b} does not match the analysis's own "
                "draws: the post hoc differences would not be paired")


def fixpass_metrics(fx: dict) -> dict:
    """The post hoc numbers under their `fx_` ledger names."""
    m = {"fx_mich_reproduced": 1.0 if fx["reproduced"] else 0.0}
    for row in fx["paired"]:
        tag = f"fx_mich_diff{row['k_pct']}_cf_likely"
        m[tag] = row["per_1000"]
        m[f"{tag}_lo"] = row["ci_lo"]
        m[f"{tag}_hi"] = row["ci_hi"]
        m[f"{tag}_se"] = row["se"]
    line = fx["random_expected"]
    m["fx_mich_random_expected"] = line["per_1000"]
    m["fx_mich_random_expected_lo"] = line["ci_lo"]
    m["fx_mich_random_expected_hi"] = line["ci_hi"]
    block = fx["random_draws"]
    m["fx_mich_random_draw_pctile"] = block["percentile"]
    m["fx_mich_random_draws_mean"] = block["mean"]
    m["fx_mich_random_draws_sd"] = block["sd"]
    return m


def _paired_table(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)[["k_pct", "comparison", "per_1000", "ci_lo", "ci_hi", "se"]]


def fixpass_result(result: dict, draws: dict, random_draws: int, reference: dict) -> tuple:
    """Assemble the three post hoc blocks. Returns (fx, table).

    `reference` is the committed pre-registered result: the reproduction check runs FIRST, so
    a `fixpass.json` can only exist for a refit that reproduced. Pure arithmetic over `result`
    and `draws`, with no IO and no gate, so the whole thing is exercised on a synthetic
    fixture in `tests/unit/test_mich_fixpass.py`.
    """
    require_reproduction(result, reference)
    _check_paired_resamples(draws)

    paired, _diff_draws = paired_budget_differences(
        draws["uplift_points"], draws["hh_uplift"], draws["fracs"])
    line = random_expected_line(draws["scores"], draws["hh_ids"], draws["B"], draws["seed"],
                                draws["fracs"])
    rates = random_draw_rates(draws["scores"], random_draws, draws["seed"])
    prereg = result["rate_qini"]["random"]

    fx = {
        "B": int(draws["B"]),
        "seed": int(draws["seed"]),
        "reproduced": True,
        "reproduction_tolerance": float(REPRO_TOL),
        "reproduction_compared": ["M1-M3 point estimates",
                                  "every budget-curve per_1000 point"],
        "rate_method": RATE_METHOD,
        "ci_level": CI_LEVEL,
        "labels": dict(FIXPASS_LABELS),
        "paired": paired,
        "random_expected": line,
        "random_draws": {
            "n_orderings": int(random_draws),
            "mean": float(np.mean(rates)),
            "sd": float(np.std(rates, ddof=1)),
            "preregistered_rate_qini": float(prereg["rate_qini"]),
            "percentile": draw_percentile(rates, prereg["rate_qini"]),
            "percentile_definition": PERCENTILE_DEFINITION,
        },
        "preregistered_random_draw": {
            "rate_qini": float(prereg["rate_qini"]),
            "ci_lo": float(prereg["ci_lo"]),
            "ci_hi": float(prereg["ci_hi"]),
            "label": PREREG_RANDOM_LABEL,
        },
        "label": MICHIGAN_LICENCE_NOTE,
    }
    fx["metrics"] = fixpass_metrics(fx)
    return fx, _paired_table(paired)


def fixpass(B: int = PREREG_B, random_draws: int = FIXPASS_RANDOM_DRAWS, out=None,
            seed: int = SEED, repo_root: str = ".", reference=None) -> dict:
    """Refit, reproduce, then add the paired budget differences and the random lines.

    Gate first, then the same refit the pre-registered run made (same seed), then the
    reproduction check against the committed `results/michigan/michigan_eval.json`. On a
    mismatch nothing is written and nothing is logged: a Michigan refit that is not
    deterministic is a reason to stop and investigate, not something to paper over.
    """
    gate.require_michigan_preregistered(repo_root)  # FIRST: before any row is read
    if B < 2:
        raise ValueError(f"B must be at least 2 for a bootstrap SE, got {B}")
    if out is None:
        raise ValueError("fixpass needs an --out directory")

    out_dir = Path(out)
    reference_path = Path(reference) if reference is not None else REFERENCE_JSON
    if not reference_path.exists():
        raise FileNotFoundError(
            f"{reference_path} is missing: the reproduction check has nothing to check "
            "against (run `python -m upl.mich run --B 1000 --out results/michigan` first)")
    committed = json.loads(reference_path.read_text(encoding="utf-8"))

    frame, split = _frame_and_split()
    train = load_training_half(frame, split)
    test = load_test_half(repo_root, frame, split)

    result, _tables, draws = analyse_with_draws(train, test, B, seed)
    print(f"  reproduction check against {reference_path} (tolerance {REPRO_TOL:g})", flush=True)
    fx, table = fixpass_result(result, draws, random_draws, committed)
    print("  reproduction check passed: M1-M3 and every budget point match", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    publish.check_table(table)
    table.to_csv(out_dir / FIXPASS_TABLE_NAME, index=False)
    json_path = out_dir / FIXPASS_JSON_NAME
    json_path.write_text(json.dumps(fx, indent=2), encoding="utf-8")
    print(f"wrote {json_path}: {len(fx['metrics'])} numbers, 1 table", flush=True)

    _log_fixpass(fx, out_dir)
    return fx


def _log_fixpass(fx: dict, out_dir: Path) -> None:
    try:
        out_dir.resolve().relative_to(RESULTS_DIR.resolve())
    except ValueError:
        print(f"{out_dir} is not under {RESULTS_DIR}/: smoke run, nothing logged", flush=True)
        return

    from upl import experiments

    if fx["B"] != PREREG_B:
        print(f"WARNING: the pre-registration fixes B = {PREREG_B}; logging a "
              f"B = {fx['B']} run to {out_dir} is a departure and must be reported as one",
              flush=True)
    note = (f"{POST_HOC}; B={fx['B']} shared household bootstrap, seed {fx['seed']}, "
            f"{fx['random_draws']['n_orderings']} fresh random orderings; reproduction check "
            f"passed at {REPRO_TOL:g}; {MICHIGAN_LICENCE_NOTE}")
    for metric, value in fx["metrics"].items():
        experiments.log_run(ARM, metric, value, "baseline", notes=note)
    print(f"logged {len(fx['metrics'])} rows to results/experiments.csv", flush=True)


# --------------------------------------------------------------------------------------
# refit: the spread of M1, M2 and the 20% paired difference over seeded refits (post hoc,
# because the CIs condition on one fitted model). Points only, no bootstrap -- the
# bootstrap already measures resampling noise around ONE fit; this measures how much the fit
# itself would have differed under a different forest/classifier seed. The fixed test-half
# AIPW scores (the cross-fitted nuisance mu0/mu1 at the pre-registered design propensity) are
# computed ONCE, outside the seed loop, and reused for every refit: what varies across seeds
# is only the fitted ranker, which is exactly what this measures.
# --------------------------------------------------------------------------------------

REFIT_SEED_BASE = 20261401  # Michigan refit seeds 20261401, 20261402, ...
REFIT_RANKERS = ("causal_forest", "t_learner", "likely_voter")  # the three FITTED rankers;
# "random" has nothing to refit -- its RATE is a property of the fixed scores alone.
REFIT_K = K_PICKED  # addendum §6b's 20% budget
REFIT_JSON_NAME = "refit.json"


def refit_once(train: pd.DataFrame, test_X: np.ndarray, scores: np.ndarray, seed: int) -> dict:
    """One seeded refit of the three fitted rankers, scored against the FIXED AIPW `scores`.

    Points only, no bootstrap: {seed, m1, m2, diff20}, where m1/m2 are RATE-Qini differences in
    the addendum §5 sense and diff20 is the 20% budget-curve paired difference (in extra
    votes per 1,000) -- the three quantities whose spread the refit check reports.
    """
    X_train, t_train, y_train = feature_matrix(train), treated(train), outcome(train)
    ones = np.ones(len(scores), dtype=np.float64)

    rate, uplift20 = {}, {}
    for name in REFIT_RANKERS:
        ranker = RANKER_CLASSES[name](seed=seed).fit(X_train, t_train, y_train)
        priority = np.asarray(ranker.predict(test_X), dtype=np.float64)
        order = np.argsort(-priority, kind="stable")
        s_o = scores[order]
        rate[name] = float(boot.weighted_rate(None, s_o, ones, weight=RATE_METHOD))
        uplift20[name] = float(boot.weighted_uplift_at(None, s_o, ones, (REFIT_K,))[0])
        del ranker

    return {
        "seed": int(seed),
        "m1": rate["causal_forest"] - rate["likely_voter"],
        "m2": rate["causal_forest"],
        "diff20": (uplift20["causal_forest"] - uplift20["likely_voter"]) * PER_1000,
    }


def _spread(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(np.std(v, ddof=1)),
            "min": float(v.min()), "max": float(v.max())}


def refit_metrics(fx: dict) -> dict:
    """The refit-spread numbers under their `fx_` ledger names."""
    m = {"fx_mich_refit_n_seeds": float(fx["n_seeds"])}
    for key in ("m1", "m2", "diff20"):
        for stat, value in fx["spread"][key].items():
            m[f"fx_mich_refit_{key}_{stat}"] = value
    return m


def refit(seeds: int = 10, out=None, seed: int = SEED, repo_root: str = ".",
          e_design: float = None) -> dict:
    """`seeds` seeded refits of causal_forest/t_learner/likely_voter, scored against ONE
    fixed set of test-half AIPW scores, reporting the spread (mean/sd/min/max) of M1, M2 and
    the 20% paired difference. Gate first; points only, no bootstrap.

    `e_design=None` (the only value the CLI ever passes) means "take it from the data and
    check it against the committed 0.166494", exactly as `analyse_with_draws` does; the unit
    tests pass a value directly so a synthetic fixture need not match the real trial's share.
    """
    gate.require_michigan_preregistered(repo_root)  # FIRST: before any row is read
    if seeds < 2:
        raise ValueError(f"seeds must be at least 2 to describe a spread, got {seeds}")
    if out is None:
        raise ValueError("refit needs an --out directory")

    out_dir = Path(out)
    frame, split = _frame_and_split()
    train = load_training_half(frame, split)
    test = load_test_half(repo_root, frame, split)

    X_test, t_test, y_test = feature_matrix(test), treated(test), outcome(test)
    mu0, mu1 = crossfit_nuisance(X_test, t_test, y_test, folds=N_FOLDS, seed=seed)
    e_const = (design_propensity(pd.concat([train, test], ignore_index=True))
              if e_design is None else float(e_design))
    scores = aipw_scores(y_test, t_test, mu0, mu1, e_const)
    print(f"refit: {len(train)} training rows, {len(test)} test rows; AIPW scores fixed "
          f"(e={e_const:.6f}); refitting {seeds} seeds from {REFIT_SEED_BASE}", flush=True)

    seeds_list = [REFIT_SEED_BASE + i for i in range(seeds)]
    rows = []
    for i, s in enumerate(seeds_list):
        t0 = time.perf_counter()
        rows.append(refit_once(train, X_test, scores, s))
        print(f"  seed {s} ({i + 1}/{seeds}) in {time.perf_counter() - t0:.1f}s", flush=True)

    fx = {
        "n_seeds": int(seeds),
        "seeds": seeds_list,
        "seed_base": REFIT_SEED_BASE,
        "rankers": list(REFIT_RANKERS),
        "k_pct": int(round(REFIT_K * 100)),
        "rate_method": RATE_METHOD,
        "per_seed": rows,
        "spread": {key: _spread([r[key] for r in rows]) for key in ("m1", "m2", "diff20")},
        "label": MICHIGAN_LICENCE_NOTE,
    }
    fx["metrics"] = refit_metrics(fx)

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / REFIT_JSON_NAME
    json_path.write_text(json.dumps(fx, indent=2), encoding="utf-8")
    print(f"wrote {json_path}: {seeds} seeds, {len(fx['metrics'])} numbers", flush=True)

    _log_refit(fx, out_dir)
    return fx


def _log_refit(fx: dict, out_dir: Path) -> None:
    try:
        out_dir.resolve().relative_to(RESULTS_DIR.resolve())
    except ValueError:
        print(f"{out_dir} is not under {RESULTS_DIR}/: smoke run, nothing logged", flush=True)
        return

    from upl import experiments

    note = (f"{POST_HOC}: {fx['n_seeds']} seeded refits (seeds {fx['seed_base']}.."
            f"{fx['seed_base'] + fx['n_seeds'] - 1}) of {', '.join(fx['rankers'])}, scored "
            f"against one fixed set of test-half AIPW scores; {MICHIGAN_LICENCE_NOTE}")
    for metric, value in fx["metrics"].items():
        experiments.log_run(ARM, metric, value, "baseline", notes=note)
    print(f"logged {len(fx['metrics'])} rows to results/experiments.csv", flush=True)


# --------------------------------------------------------------------------------------
# redact: a post-hoc fix for already-committed Michigan outputs. No gate: it reads
# and rewrites only result files under `--in`, never the data or the test half.
# --------------------------------------------------------------------------------------

def _complementary_suppress_published(table: pd.DataFrame, full_bands: tuple) -> tuple:
    """The post-hoc version of `_suppress_table`'s complementary step, for a table that has
    ALREADY had its under-floor cells omitted entirely (not shown with a real small `n`): a
    list is missing exactly one of `full_bands` only if that single band fell under the floor
    -- the only suppression the original (pre-fix) `who_got_picked` applied -- so the smallest
    cell it still shows is additionally dropped now. Returns (kept_table, dropped_rows),
    both index-reset.
    """
    if table.empty:
        return table.reset_index(drop=True), table.iloc[0:0].reset_index(drop=True)
    drop_idx = []
    for list_name, group in table.groupby("list"):
        missing = len(full_bands) - len(group)
        if missing == 1:
            drop_idx.append(group["n"].idxmin())
    dropped = table.loc[drop_idx].reset_index(drop=True)
    kept = table.drop(index=drop_idx).reset_index(drop=True)
    return kept, dropped


def redact(in_dir) -> dict:
    """Fix already-committed Michigan outputs in place, with no gate and no refit: drop the
    `e_block_min`/`e_block_max` keys, apply complementary suppression to
    `who_got_picked`'s tables and the three `who_picked_*.csv` files, remove the
    matching `picked_*` entries from the JSON's `metrics` dict, and update `suppressed_cells`.
    Idempotent: a second run finds every list missing either 0 or 2+ bands (never exactly 1)
    and changes nothing. Returns a summary (for printing and for tests) naming only the band
    and list of anything newly suppressed, never a value.
    """
    in_dir = Path(in_dir)
    json_path = in_dir / JSON_NAME
    result = json.loads(json_path.read_text(encoding="utf-8"))

    removed_keys = [key for key in ("e_block_min", "e_block_max") if key in result]
    for key in removed_keys:
        del result[key]

    picked = result.get("who_got_picked", {})
    newly_suppressed = []

    for trait in TRAITS:
        records = picked.get("tables", {}).get(trait)
        if not records:
            continue
        table = pd.DataFrame(records)
        kept, dropped = _complementary_suppress_published(table, TRAIT_FULL_BANDS[trait])
        if dropped.empty:
            continue

        picked["tables"][trait] = _records(kept)
        coverage = picked.get("published_share_covered", {})
        for _, row in dropped.iterrows():
            newly_suppressed.append({"trait": trait, "band": str(row["band"]),
                                     "list": str(row["list"])})
            for suffix in ("share", "n"):
                result.get("metrics", {}).pop(
                    f"picked_{trait}_{_slug(row['band'])}_{_slug(row['list'])}_{suffix}", None)
            cov_key = f"{trait}:{row['list']}"
            if cov_key in coverage:
                coverage[cov_key] = float(coverage[cov_key]) - float(row["share"])

        csv_path = in_dir / TABLE_NAMES[trait]
        if csv_path.exists():
            csv_table = pd.read_csv(csv_path)
            kept_csv, _ = _complementary_suppress_published(csv_table, TRAIT_FULL_BANDS[trait])
            kept_csv.to_csv(csv_path, index=False)

    if newly_suppressed:
        picked["suppressed_cells"] = int(picked.get("suppressed_cells", 0)) + len(newly_suppressed)
        picked["suppression"] = "complementary"
        if "mich_picked_suppressed_cells" in result.get("metrics", {}):
            result["metrics"]["mich_picked_suppressed_cells"] = picked["suppressed_cells"]

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    summary = {
        "removed_e_block_keys": removed_keys,
        "newly_suppressed": newly_suppressed,
        "suppressed_cells": picked.get("suppressed_cells"),
    }
    if removed_keys or newly_suppressed:
        print(f"mich redact {in_dir}: removed {removed_keys}; newly suppressed (band, list) "
              f"{[(s['trait'], s['band'], s['list']) for s in newly_suppressed]}", flush=True)
    else:
        print(f"mich redact {in_dir}: already redacted, nothing changed", flush=True)
    return summary


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv) -> int:
    parser = argparse.ArgumentParser(prog="python -m upl.mich")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="M1-M3, the budget curve and who got picked (gated)")
    r.add_argument("--B", type=int, default=PREREG_B,
                   help=f"bootstrap resamples (pre-registered: {PREREG_B})")
    r.add_argument("--out", required=True,
                   help="output directory; under results/ it is also logged to experiments.csv")
    rd = sub.add_parser("redact", help="post-hoc fix: drop e_block keys, complementary "
                                       "suppression (no gate, reads no data)")
    rd.add_argument("--in", dest="in_dir", required=True, help="e.g. results/michigan")
    fp = sub.add_parser("fixpass", help="post hoc: reproduction check, paired "
                                        "budget differences, expected-random line, random-draw "
                                        "percentile (gated)")
    fp.add_argument("--B", type=int, default=PREREG_B,
                    help=f"bootstrap resamples (pre-registered: {PREREG_B})")
    fp.add_argument("--random-draws", dest="random_draws", type=int,
                    default=FIXPASS_RANDOM_DRAWS, help="fresh random orderings to compare with")
    fp.add_argument("--out", required=True,
                    help="output directory; under results/ it is also logged to experiments.csv")
    fp.add_argument("--reference", default=None,
                    help=f"committed result to reproduce (default {REFERENCE_JSON})")
    rf = sub.add_parser("refit", help="post hoc: spread of M1, M2 and the 20% "
                                      "paired difference over seeded refits (gated)")
    rf.add_argument("--seeds", type=int, default=10,
                    help=f"number of seeded refits from {REFIT_SEED_BASE} (fixed in advance: 10)")
    rf.add_argument("--out", required=True,
                    help="output directory; under results/ it is also logged to experiments.csv")
    args = parser.parse_args(argv)

    if args.command == "redact":
        redact(args.in_dir)
        return 0

    if args.command == "fixpass":
        print(f"mich fixpass: B={args.B}, {args.random_draws} random orderings -> {args.out}",
              flush=True)
        try:
            fx = fixpass(B=args.B, random_draws=args.random_draws, out=args.out,
                         reference=args.reference)
        except ReproductionFailure as exc:
            # A stop point fixed before the run: exit 1, log nothing, and say exactly which
            # number moved, so the cause is investigated before anything else runs.
            print(f"REPRODUCTION FAILED: {exc}", flush=True)
            return 1
        for row in fx["paired"]:
            if row["k_pct"] in (5, 10, 20, 30, 50):
                print(f"  k={row['k_pct']:>2}% causal forest minus likely voters "
                      f"{row['per_1000']:+.2f} per 1,000 "
                      f"[{row['ci_lo']:+.2f}, {row['ci_hi']:+.2f}]  ({POST_HOC})")
        line = fx["random_expected"]
        print(f"  random targeting (expected) {line['per_1000']:+.2f} per 1,000 "
              f"[{line['ci_lo']:+.2f}, {line['ci_hi']:+.2f}], flat in k  ({POST_HOC})")
        block = fx["random_draws"]
        print(f"  the pre-registered random ordering sits at the {block['percentile']:.1f}th "
              f"percentile of {block['n_orderings']} fresh orderings "
              f"(mean {block['mean']:+.6f}, sd {block['sd']:.6f})  ({POST_HOC})")
        return 0

    if args.command == "refit":
        print(f"mich refit: {args.seeds} seeds from {REFIT_SEED_BASE} -> {args.out}", flush=True)
        fx = refit(seeds=args.seeds, out=args.out)
        for key in ("m1", "m2", "diff20"):
            s = fx["spread"][key]
            print(f"  {key}: mean {s['mean']:+.6f} sd {s['sd']:.6f} "
                  f"min {s['min']:+.6f} max {s['max']:+.6f}  ({POST_HOC})")
        return 0

    print(f"mich run: B={args.B} -> {args.out}", flush=True)
    result = run(args.B, args.out)
    for row in result["holm_family"]:
        print(f"  {row['id']} {row['learner']} vs {row['comparator']}: "
              f"{row['estimate']:+.6f} (se {row['se']:.6f}, z {row['z']:+.2f}) "
              f"p={row['p_raw']:.4g} p_holm={row['p_holm']:.4g}"
              f"{' *' if row['significant_holm'] else ''}")
    for point in result["budget_curve"]:
        if point["k_pct"] in (10, 20, 30):
            print(f"  k={point['k_pct']:>2}% {point['list']:<13} "
                  f"{point['per_1000']:+.2f} per 1,000 "
                  f"[{point['ci_lo']:+.2f}, {point['ci_hi']:+.2f}]")
    picked = result["who_got_picked"]
    print(f"  who got picked at k={picked['k']:.0%}: {picked['k_n']} people per list, "
          f"{picked['suppressed_cells']} cells suppressed under {picked['min_cell']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
