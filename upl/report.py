"""Readout reports: the Criteo readout.

`python -m upl.report criteo` reads `results/c1_eval.json` (the B = 500 pre-registered run) and
writes `results/criteo_readout.md`: the pre-registered outcome category, the wording that category
licenses, all of P1-P12 in the pre-registered order, and the readout sentences plan §6 requires.

The re-render adds the four post hoc result files beside those pre-registered numbers
(`results/sens_crossfit.json`, `sens_propensity.json`, `refit_c1.json`, `refit_c1_centred.json`).
They are rendered as labelled sensitivities, never as replacements: no pre-registered estimate,
sign, wording or verdict on this page comes from them. A missing file degrades to "not run".

Nothing here computes a new statistic beyond arithmetic on numbers already logged (a percentage of
a margin, a quadrature combination of two SEs, both labelled where they are printed). Every number
is read from a result JSON's flat `metrics` index and cited with the run id under which it was
logged to `results/experiments.csv`. The one new ledger row is `criteo_outcome_category`, the code
for the category the pre-registered rule selects.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

from upl import experiments, publish

EVAL_IN = Path("results/c1_eval.json")
REPORT_OUT = Path("results/criteo_readout.md")
ARM = "report:criteo"

# The post hoc result files, read beside the pre-registered evaluation.
FX_DIR = Path("results")
FX_FILES = {
    "crossfit": "sens_crossfit.json",
    "propensity": "sens_propensity.json",
    "refit": "refit_c1.json",
    "centred": "refit_c1_centred.json",
}
POST_HOC = "post hoc"

# Every post hoc metric this page cites, so a run-id check can be pointed at the list.
FX_CITED_METRICS = (
    # the grouped cross-fit sensitivity
    "fx_c1_raw_diff", "fx_c1_raw_diff_se", "fx_c1_raw_diff_se_cluster",
    "fx_c1_kf_ate_aipw", "fx_c1_gkf_ate_aipw",
    "fx_c1_kf_raw_minus_ate", "fx_c1_kf_raw_minus_ate_in_se",
    "fx_c1_kf_mu1_treated", "fx_c1_kf_mu1_control",
    "fx_c1_kf_mu0_treated", "fx_c1_kf_mu0_control",
    "fx_c1_gkf_mu1_treated", "fx_c1_gkf_mu1_control",
    "fx_c1_gkf_mu0_treated", "fx_c1_gkf_mu0_control",
    "fx_c1_gkf_minus_kf_p1_delta_exp", "fx_c1_gkf_minus_kf_p1_delta_exp_se",
    # the flexible propensity
    "fx_c1_logistic_auc", "fx_c1_flexps_auc",
    "fx_c1_logistic_e_min", "fx_c1_flexps_e_min",
    "fx_c1_logistic_e_max", "fx_c1_flexps_e_max",
    "fx_c1_logistic_top_decile_treated_share", "fx_c1_flexps_top_decile_treated_share",
    "fx_c1_logistic_rest_treated_share", "fx_c1_flexps_rest_treated_share",
    "fx_c1_logistic_ipw_ate", "fx_c1_flexps_ipw_ate",
    "fx_c1_logistic_ipw_ate_hajek", "fx_c1_flexps_ipw_ate_hajek",
    "fx_c1_logistic_aipw_ate", "fx_c1_flexps_aipw_ate",
    "fx_c1_logistic_p1_delta_exp", "fx_c1_flexps_p1_delta_exp",
    "fx_c1_flexps_p1_delta_exp_ci_lo", "fx_c1_flexps_p1_delta_exp_ci_hi",
    "fx_c1_flexps_minus_logistic_p1_delta_exp",
    "fx_c1_flexps_minus_logistic_p1_delta_exp_se",
    # the seeded refits
    "fx_c1_refit_n_seeds", "fx_c1_refit_sample_rows",
    "fx_c1_refit_p1_mean", "fx_c1_refit_p1_sd", "fx_c1_refit_p1_min", "fx_c1_refit_p1_max",
    "fx_c1_refit_rho_cf_mean", "fx_c1_refit_rho_cf_sd",
    "fx_c1_refit_rho_cf_min", "fx_c1_refit_rho_cf_max",
    "fx_c1_refit_rate_qini_causal_forest_mean", "fx_c1_refit_rate_qini_causal_forest_sd",
    "fx_c1_refit_rate_qini_causal_forest_min", "fx_c1_refit_rate_qini_causal_forest_max",
    "fx_c1_refit_rate_qini_t_learner_mean", "fx_c1_refit_rate_qini_t_learner_sd",
    "fx_c1_refit_rate_qini_t_learner_min", "fx_c1_refit_rate_qini_t_learner_max",
    "fx_c1_refit_rate_qini_class_transform_mean", "fx_c1_refit_rate_qini_class_transform_sd",
    "fx_c1_refit_rate_qini_class_transform_min", "fx_c1_refit_rate_qini_class_transform_max",
    "fx_c1_refit_rate_qini_exposure_mean", "fx_c1_refit_rate_qini_exposure_sd",
    "fx_c1_refit_rate_qini_exposure_min", "fx_c1_refit_rate_qini_exposure_max",
    # the centred forest
    "fx_c1_centred_rate_cf", "fx_c1_centred_rate_cf_prereg",
    "fx_c1_centred_p1_delta_exp", "fx_c1_centred_p1_se",
    "fx_c1_centred_p1_ci_lo", "fx_c1_centred_p1_ci_hi",
    "fx_c1_centred_prereg_p1_delta_exp", "fx_c1_centred_prereg_p1_se",
    "fx_c1_centred_minus_prereg_p1_delta_exp", "fx_c1_centred_minus_prereg_p1_se",
    "fx_c1_centred_rho_cf",
)

# plan §1 / pre-registration §2: the four outcome categories, as codes for the ledger.
CATEGORY_CODES = {"positive": 1, "null": 0, "negative": -1, "mixed": 2}

LABEL = "subsampled data, not real incrementality"
CITATION = ("Diemert, Betlei, Renaudin & Amini (2018), \"A Large Scale Benchmark for Uplift "
            "Modeling\", AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0")

# What the pre-registered learner actually is. econml's `CausalForest` is fitted directly on
# (X, T, Y); R's grf residualises both first, which this configuration does not do.
FOREST_LABEL = ("econml CausalForest at library defaults, without grf's local centering")
CENTRED_LABEL = ("econml CausalForestDML: grf-style local centering (LightGBM nuisances, 5-fold, "
                 "discrete treatment) in front of the same honest causal forest")

# The claim this result does license, stated beside the pre-registered wording it corrects.
LICENSED_CLAIM = (
    "With library defaults and 1M training rows, these fitted uplift learners rank worse than an "
    "exposure classifier. Our own simulation shows that, at the sizes we could afford "
    "(20k-200k), this negative result also appears 95% of the time when the effect does vary "
    "beyond exposure (S6b), so it cannot tell us whether such variation exists."
)

# The sentence in the committed pre-registration that this page corrects. The sentence itself
# is never edited: it is part of the pre-registration, the proof of what was fixed in advance.
PREREG_6A_SENTENCE = ("A negative or null Δ_exp is unaffected, because S6a validated the "
                      "negative direction.")

CI_CAVEAT = "conditional on one fitted model"

# Pre-registration §2, copied verbatim so the readout publishes the committed wording and not a
# paraphrase of it.
CATEGORY_WORDING = {
    "positive": ("In this subsampled dataset, the ad's effect varies across users in ways beyond "
                 "who gets to see it."),
    "null": ("The targeting gain is reproducible by predicting exposure. The CI rules out gains "
             "above [U] extra visits per 1,000."),
    "negative": ("The exposure ranker is the better targeting signal here, and the uplift models "
                 "add noise. This is the result simulation S6a predicts when exposure drives all "
                 "the variation."),
    "mixed": ("Reported as is. Pooling is then \"not shown immaterial\"."),
}

UPLIFT_LEARNERS = ("causal_forest", "t_learner", "class_transform")
RANKER_ORDER = ("causal_forest", "t_learner", "class_transform", "exposure", "response", "random")
P_IDS = tuple(f"p{i}" for i in range(1, 10))
P_METRIC = {  # the estimate's metric name per comparison id
    **{f"p{i}": f"p{i}_delta_exp" for i in (1, 2, 3)},
    **{f"p{i}": f"p{i}_delta_random" for i in (4, 5, 6)},
    **{f"p{i}": f"p{i}_delta_response" for i in (7, 8, 9)},
}
P_LABEL = {
    "p1": "**P1 (headline)** causal forest − exposure",
    "p2": "P2 T-learner − exposure",
    "p3": "P3 class transformation − exposure",
    "p4": "P4 causal forest, RATE ≠ 0",
    "p5": "P5 T-learner, RATE ≠ 0",
    "p6": "P6 class transformation, RATE ≠ 0",
    "p7": "P7 causal forest − response",
    "p8": "P8 T-learner − response",
    "p9": "P9 class transformation − response",
}


# --------------------------------------------------------------------------------------
# the pre-registered outcome rule
# --------------------------------------------------------------------------------------

def criteo_category(res: dict) -> dict:
    """Apply pre-registration §2's rule to an evaluation result; return the category it selects.

    The four categories are keyed on the headline estimand Δ_exp (P1), which §1 names as *the*
    headline, plus one overlay:

      1. The result depends on the propensity version (P10 is "not shown immaterial") -> mixed.
         This is the second disjunct of §2's mixed row, and it is the one §2 attaches a
         consequence to ("Pooling is then 'not shown immaterial'").
      2. Otherwise, if P1's 95% CI covers 0 (equivalently, P1 is not significant after Holm):
         the headline is indecisive. If the uplift learners nevertheless beat random (P4-P6),
         that is §2's first mixed disjunct, "learners beat random but not exposure" -> mixed;
         if they do not, nothing is distinguishable from zero -> null.
      3. Otherwise Δ_exp > 0 -> positive; Δ_exp < 0 -> negative.

    Step 2 is where "learners beat random but not exposure" is read as a *mixed* signal rather
    than as a description of a decisive negative result: §2's negative row points at simulation
    S6a, and in S6a the uplift learners do beat random (true RATE-Qini 0.00017-0.00027) while
    losing to exposure (0.00122). That pattern is therefore what a negative result looks like,
    not what separates mixed from negative.
    """
    family = {row["id"]: row for row in res["holm_family"]}
    p1 = family["p1"]
    delta = float(p1["estimate"])
    covers_zero = p1["ci_lo"] <= 0.0 <= p1["ci_hi"]
    decisive = bool(p1["significant_holm"]) and not covers_zero
    p10_verdict = res.get("p10", {}).get("verdict", "immaterial")
    beats_random = [
        pid for pid in ("p4", "p5", "p6")
        if family[pid]["estimate"] > 0 and family[pid]["significant_holm"]
    ]
    loses_to_exposure = [
        pid for pid in ("p1", "p2", "p3")
        if family[pid]["estimate"] < 0 and family[pid]["significant_holm"]
    ]

    if p10_verdict != "immaterial":
        label = "mixed"
        reason = (f"P10 is \"{p10_verdict}\": the estimate depends on the propensity version, "
                  "which is §2's second mixed condition.")
    elif not decisive:
        if beats_random:
            label = "mixed"
            reason = ("P1's 95% CI covers 0, so the headline is indecisive, while "
                      f"{len(beats_random)} of 3 uplift learners beat random after Holm — §2's "
                      "first mixed condition, \"learners beat random but not exposure\".")
        else:
            label = "null"
            reason = ("P1's 95% CI covers 0 and no uplift learner's RATE is distinguishable "
                      "from zero.")
    elif delta > 0:
        label = "positive"
        reason = f"Δ_exp = {delta:+.6f} > 0 and significant after Holm (family of 9)."
    else:
        label = "negative"
        reason = f"Δ_exp = {delta:+.6f} < 0 and significant after Holm (family of 9)."

    return {
        "label": label,
        "code": CATEGORY_CODES[label],
        "reason": reason,
        "delta_exp": delta,
        "ci": (float(p1["ci_lo"]), float(p1["ci_hi"])),
        "p_holm": float(p1["p_holm"]),
        "z": float(p1["z"]),
        "decisive": decisive,
        "p10_verdict": p10_verdict,
        "beats_random": beats_random,
        "loses_to_exposure": loses_to_exposure,
        "wording": CATEGORY_WORDING[label],
    }


# --------------------------------------------------------------------------------------
# run-id lookup: every number in the readout cites the row the evaluation logged it under
# --------------------------------------------------------------------------------------

def run_ids(path: Path = experiments.LOG_PATH) -> dict:
    """metric name -> the run_id of its most recent row in results/experiments.csv."""
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["metric"]] = row["run_id"]
    return out


def id_span(ids: dict, metrics) -> str:
    """Cite a group of metrics as 'r309-r315' when their run ids are contiguous, else as a list."""
    found = [ids[m] for m in metrics if m in ids]
    if not found:
        return "not logged"
    nums = sorted(int(r[1:]) for r in found)
    if len(nums) > 1 and nums[-1] - nums[0] == len(nums) - 1:
        return f"r{nums[0]:03d}-r{nums[-1]:03d}"
    return ", ".join(f"r{n:03d}" for n in nums)


# --------------------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------------------

def _f(v, nd=6) -> str:
    return f"{v:+.{nd}f}"


def _p(v) -> str:
    """A p-value a reader can trust: never '0', which is what underflow prints."""
    v = float(v)
    if v <= 0.0:
        return "< 1e-300 (underflow; see z)"
    return f"{v:.2e}"


def _k(v) -> str:
    return f"{int(round(v)):,}"


def _e(v, nd=2) -> str:
    return f"{v:.{nd}e}"


# --------------------------------------------------------------------------------------
# the post hoc result files
# --------------------------------------------------------------------------------------

def load_fx(base: Path = FX_DIR) -> dict:
    """Read the four post hoc result files. A file that is absent maps to None, and its section
    renders as "not run" rather than raising: the pre-registered readout must still render on a
    clone where the sensitivities were never computed."""
    out = {}
    for key, name in FX_FILES.items():
        path = Path(base) / name
        out[key] = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else None)
    return out


def _not_run(key: str, what: str) -> list:
    return [
        f"_**Not run** in this rendering: `results/{FX_FILES[key]}` is absent, so {what} is "
        f"reported as not run. Nothing above or below depends on it: it is a {POST_HOC} "
        "sensitivity, and no pre-registered number comes from it._",
        "",
    ]


# --------------------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------------------

def _counts_table(res: dict, ids: dict) -> pd.DataFrame:
    """The one table with a count column, so publish.check_table's cell minimum bites."""
    dd = res["p12_dedup"]
    return pd.DataFrame([
        {"arm": "keep-all (primary)", "n": int(res["n_rows"]),
         "n_clusters": int(res["n_clusters"]),
         "run_ids": id_span(ids, ["c1_eval_n_rows", "c1_eval_n_clusters"])},
        {"arm": "dedup (P12)", "n": int(dd["n_rows"]), "n_clusters": int(dd["n_clusters"]),
         "run_ids": id_span(ids, ["dedup_n_rows", "dedup_n_clusters"])},
    ])


def _md_table(df: pd.DataFrame) -> list:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return [head, rule] + rows


def _section_crossfit(fx: dict, ids: dict, res: dict) -> list:
    """The AIPW ATE does not match the raw difference in visit rates."""
    lines = [f"## 5. The AIPW ATE against the raw difference in visit rates ({POST_HOC})", ""]
    data = fx.get("crossfit")
    if data is None:
        return lines + _not_run(
            "crossfit", "the grouped cross-fit sensitivity (GroupKFold(5) by the feature hash)")

    raw = data["raw_difference"]
    kf, gkf = data["arms"]["kf"], data["arms"]["gkf"]
    gap = kf["raw_minus_ate"]
    lines += [
        "The pre-registered sanity check set the AIPW ATE beside the raw difference in visit "
        "rates. On the test half the two do not match, and an earlier version of this page "
        "described them as a passed check. The raw difference is "
        f"**{_f(raw['estimate'])}** (independent-rows SE {_e(raw['se'])}; "
        f"{id_span(ids, ['fx_c1_raw_diff', 'fx_c1_raw_diff_se'])}) against an AIPW ATE of "
        f"**{_f(kf['ate_aipw'])}** ({ids.get('fx_c1_kf_ate_aipw', 'not logged')}): the AIPW "
        f"estimate is {gap / raw['estimate']:.0%} lower, a gap of {_f(gap)}, about "
        f"{kf['raw_minus_ate_in_se']:.1f} of those SEs "
        f"({id_span(ids, ['fx_c1_kf_raw_minus_ate', 'fx_c1_kf_raw_minus_ate_in_se'])}). "
        "That is a real adjustment, and it is the most important identification fact on this "
        f"page. Two {POST_HOC} runs were made to find out what it is doing. Neither moves the "
        "headline: Δ_exp stays negative, with the same Holm verdict, under both.",
        "",
    ]
    ate_rows = [
        {"estimator": "raw difference in visit rates (no model)",
         "ATE on `visit`": _f(raw["estimate"]),
         "run ids": id_span(ids, ["fx_c1_raw_diff"])},
        {"estimator": "AIPW, pre-registered `KFold(5, shuffle=True)` cross-fit (primary)",
         "ATE on `visit`": _f(kf["ate_aipw"]),
         "run ids": id_span(ids, ["fx_c1_kf_ate_aipw"])},
        {"estimator": "AIPW, `GroupKFold(5)` grouped by the feature hash",
         "ATE on `visit`": _f(gkf["ate_aipw"]),
         "run ids": id_span(ids, ["fx_c1_gkf_ate_aipw"])},
        {"estimator": "AIPW, dedup arm (P12, its own cross-fit)",
         "ATE on `visit`": _f(res["p12_dedup"]["ate_logistic"]),
         "run ids": id_span(ids, ["c1_ate_aipw_logistic_dedup"])},
    ]
    lines += _md_table(publish.check_table(pd.DataFrame(ate_rows)))
    lines += [
        "",
        "Grouping the cross-fit folds by the feature hash is the test of whether a duplicated "
        "row leaks its own outcome into the nuisance model its twin was scored by. It moves the "
        f"ATE by {_f(gkf['ate_aipw'] - kf['ate_aipw'])} and the headline Δ_exp by "
        f"{_f(data['gkf_minus_kf']['p1']['estimate'], 8)} (paired, SE "
        f"{_e(data['gkf_minus_kf']['p1']['se'])}; "
        f"{id_span(ids, ['fx_c1_gkf_minus_kf_p1_delta_exp', 'fx_c1_gkf_minus_kf_p1_delta_exp_se'])}"
        "), which is nothing. Fold leakage is not the explanation.",
        "",
        "What is left is imbalance in the outcome-predictive features between the arms. The "
        "nuisance models are calibrated within each arm and disagree across them:",
        "",
    ]
    mu_rows = []
    for tag, arm, scheme in (("kf", kf, "pre-registered `KFold(5)`"),
                             ("gkf", gkf, "`GroupKFold(5)` by the feature hash")):
        mu_rows.append({
            "fold scheme": scheme,
            "mean mu1, treated rows": f"{arm['mu1_treated']:.6f}",
            "mean mu1, control rows": f"{arm['mu1_control']:.6f}",
            "mean mu0, treated rows": f"{arm['mu0_treated']:.6f}",
            "mean mu0, control rows": f"{arm['mu0_control']:.6f}",
            "run ids": id_span(ids, [f"fx_c1_{tag}_mu1_treated", f"fx_c1_{tag}_mu1_control",
                                     f"fx_c1_{tag}_mu0_treated", f"fx_c1_{tag}_mu0_control"]),
        })
    lines += _md_table(publish.check_table(pd.DataFrame(mu_rows)))
    lines += [
        "",
        "mu1 models the treated outcome and averages about 0.0485 on treated rows against about "
        "0.0444 on control rows; mu0 averages about 0.0381 on control rows against about 0.0408 "
        "on treated rows. Randomisation on its own would not produce that, and the pre-registered "
        "balance check already measured a maximum standardised mean difference of 0.047740 "
        f"({ids.get('max_abs_smd', 'not logged')}). §6 shows the same thing from the assignment "
        "side.",
        "",
        "One possible cause is that the released file pools several campaigns or tests with "
        "different treatment ratios. Nothing in this repository, and nothing in the dataset's own "
        "documentation that was available here, checks that. It is recorded as a possible cause, "
        "**not verified**.",
        "",
    ]
    return lines


def _section_propensity(fx: dict, ids: dict, prereg_p1: float) -> list:
    """The pre-registered propensity is almost flat, so P10 cannot show that
    the result is independent of the propensity version."""
    lines = [f"## 6. The propensity, with some spread in it ({POST_HOC})", ""]
    data = fx.get("propensity")
    if data is None:
        return lines + _not_run(
            "propensity", "the flexible LightGBM propensity sensitivity")

    log, flex = data["propensity"]["logistic"], data["propensity"]["flexps"]
    est = data["estimators"]
    flex_p1 = data["arms"]["flexps"]["delta_exp"]["p1"]
    diff = data["flexps_minus_logistic"]["p1"]
    lines += [
        "The pre-registered propensity is an L2-logistic model with isotonic calibration, and on "
        f"this half it spans {log['e_min']:.6f} to {log['e_max']:.6f} — almost a constant. That "
        "is why §7's P10 test cannot carry the weight an earlier version of this page put on it: "
        "P10 compares that model with a flat e = 0.85, so it compares two versions of nearly the "
        "same number. This run is the version of the check that has some spread in it: a LightGBM "
        "classifier of treatment on the features, 2-fold cross-fitted with folds grouped by the "
        f"feature hash and clipped to [{data['clip'][0]}, {data['clip'][1]}].",
        "",
    ]
    rows = [
        ("AUC of treatment on the features", log["auc"], flex["auc"], "{:.4f}",
         ["fx_c1_logistic_auc", "fx_c1_flexps_auc"]),
        ("smallest e", log["e_min"], flex["e_min"], "{:.4f}",
         ["fx_c1_logistic_e_min", "fx_c1_flexps_e_min"]),
        ("largest e", log["e_max"], flex["e_max"], "{:.4f}",
         ["fx_c1_logistic_e_max", "fx_c1_flexps_e_max"]),
        ("treated share, top decile of e", log["top_decile_treated_share"],
         flex["top_decile_treated_share"], "{:.4f}",
         ["fx_c1_logistic_top_decile_treated_share", "fx_c1_flexps_top_decile_treated_share"]),
        ("treated share, the other nine deciles", log["rest_treated_share"],
         flex["rest_treated_share"], "{:.4f}",
         ["fx_c1_logistic_rest_treated_share", "fx_c1_flexps_rest_treated_share"]),
        ("IPW ATE, no outcome model", est["logistic"]["ipw_ate"],
         est["flexps"]["ipw_ate"], "{:+.6f}",
         ["fx_c1_logistic_ipw_ate", "fx_c1_flexps_ipw_ate"]),
        ("IPW ATE, self-normalised (Hajek)", est["logistic"]["ipw_ate_hajek"],
         est["flexps"]["ipw_ate_hajek"], "{:+.6f}",
         ["fx_c1_logistic_ipw_ate_hajek", "fx_c1_flexps_ipw_ate_hajek"]),
        ("AIPW ATE, primary outcome models", est["logistic"]["aipw_ate"],
         est["flexps"]["aipw_ate"], "{:+.6f}",
         ["fx_c1_logistic_aipw_ate", "fx_c1_flexps_aipw_ate"]),
        ("Δ_exp (P1), causal forest − exposure", prereg_p1, flex_p1["estimate"], "{:+.6f}",
         ["fx_c1_logistic_p1_delta_exp", "fx_c1_flexps_p1_delta_exp"]),
    ]
    table = [{
        "quantity": name,
        "pre-registered logistic e-hat": fmt.format(a),
        "flexible LightGBM e-hat": fmt.format(b),
        "run ids": id_span(ids, metrics),
    } for name, a, b, fmt, metrics in rows]
    lines += _md_table(publish.check_table(pd.DataFrame(table)))
    lines += [
        "",
        f"The headline under the flexible propensity is {_f(flex_p1['estimate'])}, 95% CI "
        f"[{_f(flex_p1['ci_lo'])}, {_f(flex_p1['ci_hi'])}] ({CI_CAVEAT}; "
        f"{id_span(ids, ['fx_c1_flexps_p1_delta_exp', 'fx_c1_flexps_p1_delta_exp_ci_lo', 'fx_c1_flexps_p1_delta_exp_ci_hi'])}"
        f"). The paired difference against the pre-registered propensity is "
        f"{_f(diff['estimate'], 8)} (SE {_e(diff['se'])}; "
        f"{id_span(ids, ['fx_c1_flexps_minus_logistic_p1_delta_exp', 'fx_c1_flexps_minus_logistic_p1_delta_exp_se'])}"
        "), well inside P10's pre-registered margin. So the conclusion does not depend on the "
        "propensity version — and it is this run, not P10, that shows it.",
        "",
        "Reweighting by the flexible propensity with no outcome model at all gives an IPW ATE of "
        f"{_f(est['flexps']['ipw_ate'])} ({ids.get('fx_c1_flexps_ipw_ate', 'not logged')}), close "
        "to the AIPW figure and well below the raw difference. The adjustment is therefore coming "
        "from the assignment side, and the outcome model agrees with it. Its top decile of e is "
        f"{flex['top_decile_treated_share']:.1%} treated against "
        f"{flex['rest_treated_share']:.1%} in the other nine deciles, which is the imbalance of "
        "§5 seen from the other direction.",
        "",
    ]
    return lines


def _section_refit(fx: dict, ids: dict, res: dict, family: dict) -> list:
    """What the pre-registered CIs cover, and what refitting moves."""
    n_seeds = (fx.get("refit") or {}).get("n_seeds", 5)
    lines = [f"## 10. What the CIs cover: {n_seeds} seeded refits ({POST_HOC})", "",
             "Every confidence interval on this page is "
             f"**{CI_CAVEAT}** per learner. The cluster bootstrap resamples the test half with "
             "the fitted rankings and the cross-fitted scores held fixed, so it covers test-half "
             "sampling and not the variation from refitting a learner on a fresh training "
             "sample. The pre-registered design fits each learner exactly once (§4, §7), so that "
             "is what its CIs were always going to cover; this section measures the part they "
             "leave out.",
             ""]
    data = fx.get("refit")
    if data is None:
        return lines + _not_run("refit", "the seeded refits of the four fitted rankers")

    spread = data["spread"]
    seeds = data["seeds"]
    p1 = spread["p1"]
    prereg_p1 = data["reference"]["p1"]
    boot_se = float(family["p1"]["se"])
    combined = (boot_se ** 2 + p1["sd"] ** 2) ** 0.5
    lines += [
        f"{data['n_seeds']} fresh {_k(data['sample_rows'])}-row samples of the training half "
        f"(seeds {seeds[0]} to {seeds[-1]}; "
        f"{id_span(ids, ['fx_c1_refit_n_seeds', 'fx_c1_refit_sample_rows'])}) were drawn, the "
        "learners refitted on each at the same library defaults, and each refit scored against "
        "the same fixed test-half AIPW scores and the same exposure ranking. The spread below is "
        "fit-to-fit variation, not a second estimate of the bootstrap SE.",
        "",
    ]
    refit_rows = [{
        "quantity": "Δ_exp (P1), causal forest − exposure",
        "pre-registered": _f(prereg_p1),
        "refit mean": _f(p1["mean"]),
        "SD": _e(p1["sd"]),
        "min": _f(p1["min"]),
        "max": _f(p1["max"]),
        "run ids": id_span(ids, ["fx_c1_refit_p1_mean", "fx_c1_refit_p1_sd",
                                 "fx_c1_refit_p1_min", "fx_c1_refit_p1_max"]),
    }]
    for name in ("causal_forest", "t_learner", "class_transform", "exposure"):
        s = spread["rate_qini"][name]
        refit_rows.append({
            "quantity": f"RATE-Qini, {name}",
            "pre-registered": _f(res["rate_qini"][name]["rate_qini"]),
            "refit mean": _f(s["mean"]),
            "SD": _e(s["sd"]),
            "min": _f(s["min"]),
            "max": _f(s["max"]),
            "run ids": id_span(ids, [f"fx_c1_refit_rate_qini_{name}_mean",
                                     f"fx_c1_refit_rate_qini_{name}_sd",
                                     f"fx_c1_refit_rate_qini_{name}_min",
                                     f"fx_c1_refit_rate_qini_{name}_max"]),
        })
    rho = spread["rho_cf"]
    refit_rows.append({
        "quantity": "Spearman ρ of a refit forest with the pre-registered one",
        "pre-registered": "1 (itself)",
        "refit mean": f"{rho['mean']:.4f}",
        "SD": _e(rho["sd"]),
        "min": f"{rho['min']:.4f}",
        "max": f"{rho['max']:.4f}",
        "run ids": id_span(ids, ["fx_c1_refit_rho_cf_mean", "fx_c1_refit_rho_cf_sd",
                                 "fx_c1_refit_rho_cf_min", "fx_c1_refit_rho_cf_max"]),
    })
    lines += _md_table(publish.check_table(pd.DataFrame(refit_rows)))
    lines += [
        "",
        f"Every refit stays negative; the least negative is {_f(p1['max'])} "
        f"({ids.get('fx_c1_refit_p1_max', 'not logged')}), still about "
        f"{abs(p1['max']) / boot_se:.0f} bootstrap SEs below zero. The fit-to-fit SD of Δ_exp is "
        f"{_e(p1['sd'])} ({ids.get('fx_c1_refit_p1_sd', 'not logged')}), about "
        f"{p1['sd'] / boot_se:.2f} of the pre-registered bootstrap SE ({_e(boot_se)}). Adding the "
        f"two in quadrature — a rough combination, not a pre-registered interval — gives about "
        f"{_e(combined)}, i.e. |z| about {abs(prereg_p1) / combined:.0f} instead of "
        f"{abs(float(family['p1']['z'])):.0f}. The sign and the Holm verdict survive that; the "
        "printed precision is nonetheless better than the method comparison deserves.",
        "",
        "What the refits do expose is that the fitted model is unstable. A refit forest's "
        f"priorities correlate with the pre-registered forest's at Spearman {rho['mean']:.4f} on "
        f"average ({ids.get('fx_c1_refit_rho_cf_mean', 'not logged')}): it is close to a "
        "different ranking every time it is fitted, while its value against the exposure ranker "
        "barely moves. Every claim on this page is therefore about *these fitted learners, at "
        f"library defaults, on a {_k(data['sample_rows'])}-row sample* — not about causal forests "
        "or T-learners as methods.",
        "",
    ]
    return lines


def _section_centred(fx: dict, ids: dict, cat: dict) -> list:
    """The pre-registered forest has no local centering; one centred variant beside it."""
    lines = [f"## 11. The same forest with grf's local centering ({POST_HOC})", "",
             f"The pre-registered learner is **{FOREST_LABEL}**. R's grf residualises the "
             "outcome and the treatment on the features before it splits; econml's "
             "`CausalForest`, fitted directly on (X, T, Y), does not. The pre-registration's "
             "phrase \"causal forest (econml's grf implementation)\" names the right family but "
             "suggests the centring, so the label above is the one used wherever this page names "
             "the learner.",
             ""]
    data = fx.get("centred")
    if data is None:
        return lines + _not_run(
            "centred", "the centred variant (econml CausalForestDML on the same training sample)")

    rq = data["rate_qini"]
    p1 = data["delta_exp"]["p1"]
    pre = data["prereg_delta_exp"]["p1"] if "prereg_delta_exp" in data else None
    diff = data["centred_minus_prereg"]["p1"]
    lines += [
        f"One centred variant was fitted {POST_HOC} on the **same** "
        f"{_k(data['sample_rows'])}-row training sample (seed {data['seed']}) and scored against "
        "the **same** fixed test-half AIPW scores and the same exposure ranking: "
        f"{CENTRED_LABEL}, cv = {data['cv']}, {data['n_estimators']} trees. The difference "
        "between the two rows below is the local centering and nothing else.",
        "",
    ]
    rows = [
        {"variant": f"pre-registered: {FOREST_LABEL}",
         "RATE-Qini": _f(rq["prereg"]),
         "Δ_exp vs exposure": _f(cat["delta_exp"]),
         "95% CI on Δ_exp": f"[{_f(cat['ci'][0])}, {_f(cat['ci'][1])}]",
         "run ids": id_span(ids, ["fx_c1_centred_rate_cf_prereg",
                                  "fx_c1_centred_prereg_p1_delta_exp",
                                  "fx_c1_centred_prereg_p1_se"])},
        {"variant": "centred: econml CausalForestDML",
         "RATE-Qini": _f(rq["centred"]),
         "Δ_exp vs exposure": _f(p1["estimate"]),
         "95% CI on Δ_exp": f"[{_f(p1['ci_lo'])}, {_f(p1['ci_hi'])}]",
         "run ids": id_span(ids, ["fx_c1_centred_rate_cf", "fx_c1_centred_p1_delta_exp",
                                  "fx_c1_centred_p1_se", "fx_c1_centred_p1_ci_lo",
                                  "fx_c1_centred_p1_ci_hi"])},
        {"variant": "centred − pre-registered (paired)",
         "RATE-Qini": _f(rq["centred"] - rq["prereg"]),
         "Δ_exp vs exposure": _f(diff["estimate"]),
         "95% CI on Δ_exp": f"[{_f(diff['ci_lo'])}, {_f(diff['ci_hi'])}]",
         "run ids": id_span(ids, ["fx_c1_centred_minus_prereg_p1_delta_exp",
                                  "fx_c1_centred_minus_prereg_p1_se"])},
    ]
    lines += _md_table(publish.check_table(pd.DataFrame(rows)))
    closed = abs(diff["estimate"]) / abs(cat["delta_exp"])
    lines += [
        "",
        f"Local centering helps, and by more than its own paired SE ({_f(diff['estimate'], 8)}, "
        f"SE {_e(diff['se'])}, z = {diff['z']:.2f}; "
        f"{id_span(ids, ['fx_c1_centred_minus_prereg_p1_delta_exp', 'fx_c1_centred_minus_prereg_p1_se'])}"
        "). Because the exposure term is common to both, that improvement in Δ_exp is exactly the "
        f"improvement in RATE-Qini. But it closes only about {closed:.0%} of the gap to the "
        f"exposure ranker, and the centred forest still loses to exposure by "
        f"{_f(p1['estimate'])}, 95% CI [{_f(p1['ci_lo'])}, {_f(p1['ci_hi'])}] ({CI_CAVEAT}; "
        f"{id_span(ids, ['fx_c1_centred_p1_delta_exp', 'fx_c1_centred_p1_ci_lo', 'fx_c1_centred_p1_ci_hi'])}"
        f"). The two forests' priorities correlate at Spearman {data['rho_vs_prereg']:.4f} "
        f"({ids.get('fx_c1_centred_rho_cf', 'not logged')}). So the missing local centering is a "
        "labelling and quality point about the pre-registered configuration; it is not the "
        "explanation of the headline.",
        "",
    ]
    lines += [
        f"Both Δ_exp lines in that table are recomputed with B = {data['B']} resamples so that "
        "the paired difference between them is computed on shared resamples. They are a "
        "sensitivity, not a replacement for the pre-registered rows cited in §1 and §3; where the "
        f"two disagree in the last digits, the pre-registered rows stand"
        + (f" (the recomputed pre-registered Δ_exp is {_f(pre['estimate'])}, SE {_e(pre['se'])})"
           if pre is not None else "") + ".",
        "",
    ]
    return lines


def write_report(res: dict, cat: dict, ids: dict, category_run_id: str,
                 out: Path = REPORT_OUT, fx: dict | None = None) -> str:
    family = {row["id"]: row for row in res["holm_family"]}
    dedup = {row["id"]: row for row in res["p12_dedup"]["holm_family"]}
    p10 = res["p10"]
    u10 = res["p11"]["uplift10"]["values"]
    u30 = res["p11"]["uplift30"]["values"]
    counts = publish.check_table(_counts_table(res, ids))

    # The null wording's [U]: pre-registration §2 says it "is whatever the pre-registered P11
    # upper limit comes out to be", and P11's unit is extra visits per 1,000.
    u_bound_10 = u10["diff"]["ci_hi"]
    u_bound_30 = u30["diff"]["ci_hi"]

    fx = load_fx() if fx is None else fx
    largest_endpoint = max(max(abs(s["ci_lo"]), abs(s["ci_hi"])) for s in p10["shifts"])
    largest_shift = max(abs(s["shift"]) for s in p10["shifts"])

    cf10, ex10 = u10["cf"], u10["exposure"]
    lines = [
        "# Criteo readout: which pre-registered outcome happened",
        "",
        f"_Criteo panel: {LABEL}; features are anonymous. There is no user ID. Data: {CITATION}._",
        "",
        f"**Outcome category: {cat['label'].upper()}** — `criteo_outcome_category = "
        f"{cat['code']}` ({category_run_id}).",
        "",
        "This category is selected by the rule written into `plans/preregistration.md` §2 before "
        "any model or comparison used either test half, and is reported whatever its sign (§8 "
        "reporting rule 1). The pre-registered numbers below are read from "
        f"`results/c1_eval.json` (B = 500 cluster bootstrap, seed {res['seed']}, "
        f"{res['seconds'] / 3600:.1f} h). Sections marked \"{POST_HOC}\" were computed after the "
        "result was known, to answer questions the pre-registered runs could not: they are "
        "labelled wherever they appear, listed under Departures, and change no pre-registered "
        "estimate, sign or wording. Every number cites the run id under which it was logged to "
        "`results/experiments.csv`.",
        "",
        "## 1. The headline (P1) and how the category was decided",
        "",
        f"Δ_exp = RATE-Qini(causal forest) − RATE-Qini(exposure ranker) = "
        f"**{_f(cat['delta_exp'])}** on AIPW `visit` scores, 95% CI "
        f"[{_f(cat['ci'][0])}, {_f(cat['ci'][1])}], z = {cat['z']:.2f}, "
        f"raw p = {_p(family['p1']['p_raw'])}, Holm-adjusted p = {_p(cat['p_holm'])} over the "
        f"family of {res['holm_family_size']} ({id_span(ids, ['p1_delta_exp', 'p1_se', 'p1_z', 'p1_p_raw', 'p1_p_holm', 'p1_ci_lo', 'p1_ci_hi'])}). "
        f"The causal forest here is {FOREST_LABEL} (§11), and that CI is {CI_CAVEAT} per learner "
        "(§10).",
        "",
        "Applying §2's four rows in order:",
        "",
        "| §2 category | Condition | Holds here? |",
        "|---|---|---|",
        f"| Positive | Δ_exp > 0 after Holm | No — Δ_exp is negative |",
        f"| Null | the CI covers 0 | No — the 95% CI lies entirely below 0 |",
        f"| **Negative** | **Δ_exp < 0** | **Yes — {_f(cat['delta_exp'])}, Holm-significant, "
        f"CI entirely below 0** |",
        f"| Mixed | learners beat random but not exposure, **or** the result depends on the "
        f"propensity version | The propensity condition does **not** hold (P10 = "
        f"\"{p10['verdict']}\", §7 below; §6 is the stronger check and agrees). **The first "
        "clause does hold:** the learners beat random (P4-P6) and lose to exposure (P1-P3). The "
        "overlap is resolved in favour of Negative below, and that resolution is listed under "
        "Departures |",
        "",
        f"**Decision: {cat['label']}.** {cat['reason']}",
        "",
        "**Why not \"mixed\", given that all three learners do beat random "
        f"({len(cat['beats_random'])} of 3, P4-P6) and all three do lose to exposure "
        f"({len(cat['loses_to_exposure'])} of 3, P1-P3)?** Three reasons, none of them a "
        "preference:",
        "",
        "1. §2's negative row names its own reference case: *\"this is the result simulation S6a "
        "predicts when exposure drives all the variation\"*. In S6a the uplift learners also beat "
        "random (true RATE-Qini 0.00017 for the causal forest, 0.00027 for the T-learner) while "
        "losing to exposure (0.00122) — see `results/sim_report.md` §4. So \"beats random, loses "
        "to exposure\" is what the negative category looks like; it cannot be the thing that "
        "distinguishes mixed from negative.",
        "2. §2's mixed row attaches a consequence that this result contradicts: *\"Pooling is "
        "then 'not shown immaterial'\"*. The pre-registered equivalence test came out "
        f"**{p10['verdict']}** (§7). Calling the result mixed would publish a sentence the "
        "pre-registered test refutes.",
        "3. The categories are keyed on the headline. §1 fixes Δ_exp as *the* headline estimand, "
        "and positive / null / negative exhaust its three possible realisations. Mixed is the "
        "residual for a result the headline cannot summarise — an indecisive Δ_exp, or one that "
        "moves with the propensity version. Here the headline is decisive and stable: the same "
        "sign, Holm-significant, in the keep-all arm (P1), the dedup arm (P12, §9), the "
        "constant-propensity arm (P10, §7), the flexible-propensity arm (§6) and both P11 "
        "budgets (§8).",
        "",
        "**This precedence was written after the numbers existed, and is listed under Departures.**",
        "",
        "## 2. What this category lets us claim",
        "",
        "**The pre-registered wording for this category, quoted verbatim** from "
        "`plans/preregistration.md` §2. It is published as committed, because §8 reporting rule 1 "
        "fixes the wording in advance and a negative result is published in the words written for "
        "it before the result was known:",
        "",
        f"> {cat['wording']}",
        "",
        "**Its second sentence does not follow from this number, and here is the correction.** A "
        "negative Δ_exp is about equally likely whether or not the effect varies beyond exposure, "
        "at the sizes this project's simulation could reach, so it cannot support \"exposure "
        f"drives all the variation\" (§12 has the numbers: {id_span(ids, ['sim_s6a_delta_exp_share_below_0_n200k', 'sim_s6b_delta_exp_share_above_0_n200k'])}). "
        f"What the result does license, stated {POST_HOC}:",
        "",
        f"> {LICENSED_CLAIM}",
        "",
        "\"Add noise\" in the quoted wording means only that the fitted learners rank worse than "
        "the exposure classifier on the same scores. It is not evidence that there is no "
        "variation for a better-fitted model to find.",
        "",
        "Never claimed (pre-registration §3):",
        "",
        "- **Real-world lift**, because Criteo subsampled the data to hide it.",
        "- **Anything at the user level**, because there is no user ID.",
        "- **Feature meanings**, because the features are random projections.",
        "",
        "## 3. P1-P9: the Holm family (primary arm, keep-all, logistic e-hat)",
        "",
    ]

    fam_rows = []
    for pid in P_IDS:
        row = family[pid]
        metrics = [P_METRIC[pid], f"{pid}_se", f"{pid}_z", f"{pid}_p_raw", f"{pid}_p_holm",
                   f"{pid}_ci_lo", f"{pid}_ci_hi"]
        fam_rows.append({
            "comparison": P_LABEL[pid],
            "estimate": _f(row["estimate"]),
            "SE": f"{row['se']:.2e}",
            "z": f"{row['z']:.2f}",
            "p (raw)": _p(row["p_raw"]),
            "p (Holm, 9)": _p(row["p_holm"]),
            "95% CI": f"[{_f(row['ci_lo'])}, {_f(row['ci_hi'])}]",
            "Holm α=0.05": "significant" if row["significant_holm"] else "not significant",
            "run ids": id_span(ids, metrics),
        })
    fam_table = publish.check_table(pd.DataFrame(fam_rows))
    lines += _md_table(fam_table)
    lines += [
        "",
        f"All nine are significant after Holm at α = 0.05 over the family of "
        f"{res['holm_family_size']}; raw and adjusted p-values sit side by side as §8 reporting "
        "rule 3 requires. Holm changes no verdict here, because every raw p is far below the "
        "smallest step's threshold: it is reported because it was pre-registered, not because it "
        f"is doing work. Each CI is {CI_CAVEAT} (§10).",
        "",
        "The pattern is uniform: **the three uplift learners beat random targeting decisively "
        "(P4-P6, all positive) and lose decisively to both the exposure ranker (P1-P3) and the "
        "response ranker (P7-P9)**.",
        "",
        "P4-P6 test RATE-Qini against 0, which is the value random targeting takes by "
        "construction (TOC_k is the top-k mean minus the overall mean). The fitted random "
        f"ranker's own RATE-Qini is {_f(res['rate_qini']['random']['rate_qini'])} with a 95% CI "
        f"[{_f(res['rate_qini']['random']['ci_lo'])}, "
        f"{_f(res['rate_qini']['random']['ci_hi'])}] "
        f"({id_span(ids, ['rate_qini_random', 'rate_qini_se_random', 'rate_qini_ci_lo_random', 'rate_qini_ci_hi_random'])})"
        " — it covers zero, which is the diagnostic that this null is the right one.",
        "",
        "## 4. RATE-Qini by ranker (primary arm)",
        "",
    ]

    rate_rows = []
    for name in RANKER_ORDER:
        r = res["rate_qini"][name]
        rate_rows.append({
            "ranker": name,
            "RATE-Qini": _f(r["rate_qini"]),
            "SE": f"{r['se']:.2e}",
            "95% CI": f"[{_f(r['ci_lo'])}, {_f(r['ci_hi'])}]",
            "run ids": id_span(ids, [f"rate_qini_{name}", f"rate_qini_se_{name}",
                                     f"rate_qini_ci_lo_{name}", f"rate_qini_ci_hi_{name}"]),
        })
    rate_table = publish.check_table(pd.DataFrame(rate_rows))
    lines += _md_table(rate_table)
    lines += [
        "",
        "Order: exposure > response > T-learner > class transformation > causal forest ≫ random. "
        "The two rankers a buyer could build without any trial at all — who is likely to see the "
        f"ad, and who is likely to visit — top the table. Every CI here is {CI_CAVEAT}; §10 "
        "measures what refitting moves.",
        "",
        f"Row counts, both arms ({LABEL}):",
        "",
    ]
    # check_table runs on the numeric frame (so its cell minimum bites); only the display copy
    # carries thousands separators.
    display_counts = counts.assign(n=counts["n"].map("{:,}".format),
                                   n_clusters=counts["n_clusters"].map("{:,}".format))
    lines += _md_table(display_counts)
    lines += [
        "",
        f"AIPW ATE on `visit`: {_f(res['ate_logistic'])} under the logistic e-hat "
        f"({ids.get('c1_eval_ate_logistic', 'not logged')}) and {_f(res['ate_const'])} under "
        f"e = 0.85 ({ids.get('c1_eval_ate_const', 'not logged')}). The A0 difference in raw visit "
        "rates is +0.010254 on the whole file (r014, r015), and on this test half it is "
        f"+0.010430 ({POST_HOC}; {ids.get('fx_c1_raw_diff', 'not logged')}), so the AIPW estimate "
        "sits about 28% below it. An earlier version of this page read those three numbers as a "
        "passed sanity check. They are not one, and §5 reports what the difference is.",
        "",
    ]
    lines += _section_crossfit(fx, ids, res)
    lines += _section_propensity(fx, ids, float(family["p1"]["estimate"]))
    lines += [
        "## 7. P10: pooling diagnostic (logistic e-hat vs constant e = 0.85)",
        "",
        f"**Verdict: the shift is \"{p10['verdict']}\".** Equivalence test (TOST, "
        f"{int(p10['ci_level'] * 100)}% CI) on the shift = estimate under the logistic e-hat "
        "minus the estimate under a constant e = 0.85, for each of P1-P9. The pre-registered "
        f"margin is ±{p10['margin']:.6f} ({p10['margin_source']}; "
        f"{ids.get('p10_margin', 'not logged')}).",
        "",
    ]
    p10_rows = []
    for shift in p10["shifts"]:
        pid = shift["id"]
        p10_rows.append({
            "comparison": pid.upper(),
            "shift": f"{shift['shift']:+.2e}",
            "90% CI": f"[{shift['ci_lo']:+.2e}, {shift['ci_hi']:+.2e}]",
            "inside ±margin": "yes" if shift["immaterial"] else "no",
            "run ids": id_span(ids, [f"p10_shift_{pid}", f"p10_shift_se_{pid}",
                                     f"p10_shift_ci_lo_{pid}", f"p10_shift_ci_hi_{pid}",
                                     f"p10_immaterial_{pid}"]),
        })
    lines += _md_table(publish.check_table(pd.DataFrame(p10_rows)))
    lines += [
        "",
        "Every one of the nine shifts' 90% CIs lies inside the margin. The **largest CI endpoint "
        f"is {_e(largest_endpoint, 1)}, about {largest_endpoint / p10['margin']:.0%} of the "
        f"margin** (the largest point shift is {_e(largest_shift, 1)}), so the wording the "
        f"pre-registration fixes for this case applies: the pooling shift is **{p10['verdict']}** "
        f"({ids.get('p10_immaterial', 'not logged')}), and pooling is therefore *not* "
        "\"not shown immaterial\".",
        "",
        "What P10 does **not** show is that the result is independent of the propensity version "
        "in general. Both of its arms are nearly flat — treatment AUC 0.5088 (r019) and an e-hat "
        "spanning only 0.845897-0.875354 (r017, r018) against a constant 0.85 — so it compares "
        "two versions of almost the same number, and with an e-hat this flat AIPW is effectively "
        "regression adjustment. §6 is the version of that check with real spread in it, and it "
        "agrees.",
        "",
        "## 8. P11: uplift@10% and @30%, and the [U] bound",
        "",
        "Secondary, outside the Holm family; extra visits per 1,000 targeted, causal forest vs "
        f"exposure ranker ({LABEL}). Every CI below is {CI_CAVEAT}.",
        "",
    ]
    p11_rows = []
    for frac, vals in (("10%", u10), ("30%", u30)):
        tag = "uplift10" if frac == "10%" else "uplift30"
        for key, name in (("cf", "causal forest"), ("exposure", "exposure ranker"),
                          ("diff", "causal forest − exposure")):
            v = vals[key]
            p11_rows.append({
                "budget k": frac,
                "list": name,
                "extra visits per 1,000": f"{v['per_1000']:+.1f}",
                "95% CI": f"[{v['ci_lo']:+.1f}, {v['ci_hi']:+.1f}]",
                "run ids": id_span(ids, [f"p11_{tag}_{key}", f"p11_{tag}_{key}_se",
                                          f"p11_{tag}_{key}_ci_lo", f"p11_{tag}_{key}_ci_hi"]),
            })
    lines += _md_table(publish.check_table(pd.DataFrame(p11_rows)))
    lines += [
        "",
        "**The [U] bound.** Pre-registration §2 fills `[U]` in the null wording from \"whatever "
        "the pre-registered P11 upper limit comes out to be\". The realised upper limits of the "
        f"causal-forest-minus-exposure CI are **{u_bound_10:+.2f}** extra visits per 1,000 at "
        f"k = 10% ({ids.get('p11_uplift10_diff_ci_hi', 'not logged')}) and "
        f"**{u_bound_30:+.2f}** at k = 30% "
        f"({ids.get('p11_uplift30_diff_ci_hi', 'not logged')}). The null wording is **not used** "
        "here, because the CI does not cover 0 — but the bound is stated anyway, as §8 reporting "
        "rule 1 requires all of P1-P12 to be reported: had the null wording applied it would "
        f"have read \"ruling out gains above {u_bound_10:+.2f} per 1,000\", a bound that is "
        "itself below zero. At this budget the uplift model does not merely fail to beat the "
        f"exposure list, it loses to it by {abs(u10['diff']['per_1000']):.1f} extra visits per "
        f"1,000 (95% CI [{abs(u10['diff']['ci_hi']):.1f}, {abs(u10['diff']['ci_lo']):.1f}] "
        "behind).",
        "",
        "## 9. P12: duplicates, co-reported (keep-all stays primary)",
        "",
        "P1-P9 re-run on one row per (feature vector, treatment, visit, conversion), with its "
        f"own 5-fold cross-fit: {_k(res['p12_dedup']['n_rows'])} rows "
        f"({ids.get('dedup_n_rows', 'not logged')}), "
        f"{res['p12_dedup']['n_rows'] / res['n_rows'] - 1:+.2%} against keep-all. Every CI below "
        f"is {CI_CAVEAT}.",
        "",
    ]
    dd_rows = []
    for pid in P_IDS:
        row = dedup[pid]
        keep = family[pid]
        dd_rows.append({
            "comparison": P_LABEL[pid].replace("**", ""),
            "keep-all (primary)": _f(keep["estimate"]),
            "dedup": _f(row["estimate"]),
            "dedup 95% CI": f"[{_f(row['ci_lo'])}, {_f(row['ci_hi'])}]",
            "dedup p (Holm, 9)": _p(row["p_holm"]),
            "same verdict": "yes" if row["significant_holm"] == keep["significant_holm"]
            and (row["estimate"] > 0) == (keep["estimate"] > 0) else "no",
            "run ids": id_span(ids, [f"dedup_{P_METRIC[pid]}", f"dedup_{pid}_se",
                                     f"dedup_{pid}_z", f"dedup_{pid}_p_raw",
                                     f"dedup_{pid}_p_holm", f"dedup_{pid}_ci_lo",
                                     f"dedup_{pid}_ci_hi"]),
        })
    lines += _md_table(publish.check_table(pd.DataFrame(dd_rows)))
    lines += [
        "",
        "Every comparison keeps its sign and its Holm verdict, and the headline moves from "
        f"{_f(family['p1']['estimate'])} to {_f(dedup['p1']['estimate'])} — slightly *more* "
        "negative, not less. Dropping the 9.05% of rows that are copies "
        "(`c1_score_dedup_dropped_share`, r271) does not change the outcome category, so the "
        "duplicate contamination described under Departures is not what produced it.",
        "",
    ]
    lines += _section_refit(fx, ids, res, family)
    lines += _section_centred(fx, ids, cat)
    lines += [
        "## 12. What the simulation licenses, and the §6a sentence that was wrong",
        "",
        "Pre-registration §8 reporting rule 5 restates §6a's limitation **wherever Δ_exp is "
        "reported as positive**, and §6a gives the reason a negative result would need no such "
        "restatement:",
        "",
        f"> \"{PREREG_6A_SENTENCE}\"",
        "",
        "**That sentence is wrong, and this page corrects it.** The project's own simulation "
        "measures both worlds at n = 200,000 with 20 seeds each. In S6a, where exposure drives "
        "all the variation, 100% of seeds give a negative Δ_exp "
        f"({ids.get('sim_s6a_delta_exp_share_below_0_n200k', 'not logged')}). In S6b, where the "
        "effect **does** vary beyond exposure, 95% of seeds still give a negative Δ_exp (5% land "
        f"above zero; {ids.get('sim_s6b_delta_exp_share_above_0_n200k', 'not logged')}). A "
        "negative Δ_exp is therefore about as likely in the world §6a wanted to rule out as in "
        "the world it wanted to confirm, so it cannot tell them apart. §6a confuses \"the test "
        "can come out negative when exposure drives everything\" with \"a negative result shows "
        "that exposure drives everything\".",
        "",
        "The committed `plans/preregistration.md` is **not** edited. It is the pre-registration, "
        "and the record of what was fixed in advance is worth more than a tidy document; the "
        "correction lives here and under Departures.",
        "",
        "What the simulation did and did not establish (`results/sim_report.md`, run ids "
        "r189-r197, r240-r250):",
        "",
        "- **S1-null PASS** (2 of 20 seeds, bar ≤ 2, r189): the method does not manufacture "
        "heterogeneity where there is none, so P4-P6's wins are not an artefact of the estimator.",
        "- **S6a PASS** at both sizes (mean Δ_exp −0.00076 at n = 20,000, **−0.00155 at "
        "n = 200,000 with 100% of seeds below 0**; r190, r191, r194, r195): the estimand does "
        "come out negative when exposure drives all the variation. That establishes the sign is "
        "*reachable* in that world, which is weaker than it reads.",
        "- **S6b FAIL** at both sizes (mean Δ_exp −0.00024 at 20,000, −0.00105 at 200,000; r192, "
        "r193, r196, r197), with no bug found in a bounded check "
        "(`sim_s6b_bugcheck_verdict = 0`, r240): at the sizes a laptop-bound simulation can "
        "afford, the fitted forest cannot beat ranking by exposure even when the effect also "
        "varies beyond exposure, although the oracle ranking can. Both signs of Δ_exp therefore "
        "carry this caveat, not only a positive one.",
        "",
        "So this analysis cannot distinguish \"the ad's effect genuinely does not vary beyond "
        "exposure\" from \"a causal forest at this signal level, fitted at library defaults, "
        "cannot find the variation that is there\". §10's refit spread and §11's centred variant "
        "both point the same way: the fitted model, not the estimand, is the weak part.",
        "",
        f"The evaluation JSON carries `s6b_limitation_applies = "
        f"{str(res['s6b_limitation_applies']).lower()}`. That field records §8 rule 5's "
        "mechanical condition (Δ_exp is not positive) and nothing more. It is a record of the "
        "rule, not a finding about the limitation, which applies here.",
        "",
        f"The learner wording that follows from all of this is in §2, labelled {POST_HOC}; it is "
        "not a pre-registered sentence and is not offered as one.",
        "",
        "## 13. Departures from the pre-registration",
        "",
        "Every fixed value in `plans/preregistration.md` was used as committed: "
        f"B = {res['B']} (§4; {ids.get('c1_eval_B', 'not logged')}), the "
        f"{_k(res['n_rows'])}-row test half of the seed-20261222 grouped split (§4; r001, r002), "
        "learners fitted on a matched 1,000,000-row sample of the training half at library "
        "defaults (§4, §7; r266-r268, realised treated share 0.850039), RATE-Qini on AIPW scores "
        "with 5-fold cross-fitted nuisance models inside the test half (§4), the cluster "
        "bootstrap over the feature hash with resamples shared across rankers (§4), two-sided "
        f"z-tests, Holm at α = {res['alpha']} over the family of {res['holm_family_size']} (§4), "
        "the L2-logistic + isotonic propensity clipped at 0.845897/0.875354 (§7; r017, r018), "
        "P10's constant arm at e = 0.85 exactly (§7), `visit` as the primary outcome under ITT "
        "(§4), and no tuning (§7).",
        "",
        "**These are departures, or decisions taken after the data were seen. They are listed "
        "here rather than argued for somewhere else on the page:**",
        "",
        "1. **Negative over Mixed: a precedence decided after unblinding.** §2 gives no precedence "
        "between its four categories, and Mixed's first clause — \"learners beat random but not "
        f"exposure\" — is literally satisfied here: {len(cat['beats_random'])} of 3 uplift "
        f"learners beat random (P4-P6) and {len(cat['loses_to_exposure'])} of 3 lose to exposure "
        "(P1-P3). The rule that resolves the overlap in favour of Negative was written after the "
        "numbers existed, for the three reasons in §1. The argument stands, but the resolution is "
        "a judgement, not a pre-registered rule. Had Mixed been chosen, its wording would have "
        "added \"Pooling is then 'not shown immaterial'\", which the pre-registered P10 test "
        "contradicts (§7).",
        f"2. **Every number labelled \"{POST_HOC}\" was computed after the result was known** and "
        "is a sensitivity, not a pre-registered result: the grouped cross-fit (§5), the flexible "
        "propensity (§6), the seeded refits (§10) and the centred forest (§11). None of them "
        "changes a pre-registered estimate, sign, CI or verdict. They exist because the earlier "
        "write-up made four claims the pre-registered runs do not support, listed in §5, §6, §10 "
        "and §11.",
        "3. **The pre-registration's §6a sentence on negative results was wrong** (§12). The "
        "sentence stands unedited in the committed file; the correction is on this page, and the wording in §2 is "
        f"labelled {POST_HOC} rather than offered as pre-registered.",
        "4. **\"Before the test half was read\" is restated.** The pre-registrations were "
        "committed before any model or comparison used either test half, which is what the gate "
        "and its acceptance test enforce. They were not committed before any number from the files "
        "had been seen: the A0 profile (r004-r016) and the propensity diagnostics (r017-r021) are "
        "training-half facts, and the companion trial's arm-level turnout replication was "
        "computed on its whole public file. The proof is about models and comparisons, not about "
        "never having looked.",
        "5. **The grouped cross-fit exists and was deliberately not used for the headline.** §7 "
        "of the pre-registration fixes `sklearn.KFold(shuffle=True)` for the in-test-half "
        "cross-fit, so the primary arm keeps it even though it does not group feature-vector "
        "twins. §5 reports `GroupKFold(5)` as a labelled sensitivity (it moves nothing). "
        "Switching the primary arm would have been a departure from a committed document.",
        "",
        "Departures specific to the companion voter-mailer trial are listed with that trial's "
        "results.",
        "",
        "Three things that could be mistaken for departures, and are not:",
        "",
        "1. **\"grf\" is econml's `CausalForest`, not R's grf.** Named in advance in §1 and in "
        "a decision recorded before either test half was used. What that "
        "configuration does and does not do is §11.",
        "2. **P4-P6 test RATE against 0 rather than against the fitted random ranker's realised "
        "RATE.** §5 of the pre-registration says \"RATE ≠ 0\" and names random targeting as the "
        "comparator, because RATE already encodes random targeting as zero; its §6 operationalised "
        "the identical wording for S1-null the same way. The fitted random ranker is still "
        "reported, with its CI, in §3.",
        "3. **A2 (evaluating mega-clusters separately) was not run.** §4 fixes "
        "`mega_excluded_share = 0.0` (r003): no feature vector in Criteo v2.1 exceeds 1,000 "
        "rows, so the trigger (\"if it exceeds 1%\") was never met and the item is moot.",
        "",
        "## 14. Standing sentences and data facts (plan §6)",
        "",
        "Printed wherever these numbers are, as §3 requires:",
        "",
        "- **No user ID.** \"Grouping prevents leakage between identical rows but does not "
        "identify users, so CIs may be too narrow if users recur with different vectors.\" The "
        "clusters in this bootstrap are feature vectors, not people; nothing here is a statement "
        "about a user.",
        "- **The cluster bootstrap is close to an iid row bootstrap.** Those feature-vector "
        "clusters are tiny: 79.9% of training-half rows sit in a singleton cluster, 20.1% in "
        "clusters of 2 to 10 rows, 0.004% in clusters of 11 to 100, and none in a cluster above "
        "100 (r007-r011). Because the 50/50 split groups by the feature hash, a cluster lies "
        f"wholly inside one half, so the same bound holds here. {POST_HOC.capitalize()}, the "
        "feature-hash-clustered SE of the raw difference in visit rates is 2.23e-04 against an "
        f"independent-rows SE of 2.07e-04, about 8% wider "
        f"({id_span(ids, ['fx_c1_raw_diff_se', 'fx_c1_raw_diff_se_cluster'])}). So the clustering "
        "buys very little and the caveat above is the whole of it; at |z| ≈ 15 the headline would "
        "need more than a fivefold inflation of its SE to change sign.",
        "- **Flat propensity.** \"With an e-hat this flat, AIPW is effectively regression "
        "adjustment.\" Treatment AUC 0.5088 (r019) and an e-hat spanning 0.845897-0.875354 "
        "(r017, r018) leave almost nothing for the inverse-propensity term to do, which is also "
        "why P10 came out immaterial — and why P10 is a weak check (§6, §7).",
        "- **Exposure is post-treatment.** The exposure ranker predicts P(exposed | x, T = 1) "
        "from *training-half* rows and is used only as a list a buyer could build without a "
        "trial. No exposed-vs-unexposed comparison of treated users is made anywhere; that "
        "comparison is banned by §5.",
        "- **ITT with 3.6% one-sided exposure** (`exposure_rate_t = 0.036002`, r016): the "
        "headline is an intention-to-treat contrast on bid-on users, 96.4% of whom never saw the "
        "ad. What that costs a design: about 770x more users must be screened than in an "
        "idealised triggered design (r163). That figure is a model-based approximation, roughly "
        "1/p² with p = 3.6%, and no confidence interval is given for it, because it is a "
        "modelling approximation rather than a sampling estimate; it assumes equal outcome "
        "variance in the triggered and ITT populations, and that losing an auction does not "
        "itself change behaviour. See `results/design_costs.md`.",
        "- **Duplicates.** 1,259,545 exact duplicate rows, 9.0% of the file (r005); keep-all is "
        "primary and dedup is co-reported (§9).",
        "- **No timestamp**, so CUPED proper is simulation-only (r166).",
        f"- **Licence and label.** {CITATION}. Every number on this page is "
        f"\"{LABEL}\"; published aggregates carry CC BY-NC-SA in `data/LICENSE`, code is MIT, and "
        "no rows, feature vectors, per-row scores or trained models leave `data/processed/`.",
        "",
        "## 15. In one line (plan §5's wording, filled from the result)",
        "",
        "The negative wording is the one that applies; §8 reporting rule 2 says it is filled from "
        "the result, not chosen.",
        "",
        "> \"Built a known-truth simulation (6 scenarios, including no-difference and "
        "exposure-only cases) to check 3 uplift models before trusting them. Then tested them on "
        f"{_k(res['n_rows'])} held-out rows of Criteo's public, subsampled ad trial. The top-10% "
        f"targeting from the causal forest gave {cf10['per_1000']:.1f} extra visits per 1,000 "
        f"users (95% CI {cf10['ci_lo']:.1f} to {cf10['ci_hi']:.1f}), against "
        f"{ex10['per_1000']:.1f} (95% CI {ex10['ci_lo']:.1f} to {ex10['ci_hi']:.1f}) from simply "
        "targeting users most likely to see the ad: exposure likelihood alone targeted better. "
        "The same project's simulation shows this design could not have told that apart from a "
        "world where the effect does vary beyond exposure.\"",
        "",
        "Supporting numbers: "
        f"{id_span(ids, ['p11_uplift10_cf', 'p11_uplift10_cf_ci_lo', 'p11_uplift10_cf_ci_hi'])} "
        "(causal forest @10%), "
        f"{id_span(ids, ['p11_uplift10_exposure', 'p11_uplift10_exposure_ci_lo', 'p11_uplift10_exposure_ci_hi'])} "
        "(exposure @10%), "
        f"{ids.get('p1_delta_exp', 'not logged')} (Δ_exp), r189-r197 (the simulation). The "
        f"interval is {CI_CAVEAT} (§10).",
        "",
        "## 16. Provenance",
        "",
        f"- Evaluation JSON: `results/c1_eval.json` (B = {res['B']}, seed "
        f"{res['seed']}, rate method `{res['rate_method']}`, {res['seconds'] / 3600:.2f} h).",
        f"- Post hoc result files: {', '.join('`results/' + n + '`' for n in FX_FILES.values())} "
        f"— each labelled \"{POST_HOC}\", each listed under Departures.",
        f"- Scores: `{res['scores_path']}` and `{res['p12_dedup']['scores_path']}` — per-row "
        "artefacts that stay under `data/processed/` and are never published.",
        "- Pre-registration: `plans/preregistration.md`, committed before any model or comparison "
        "used either test half; `upl.gate.require_preregistered` guards every module that reads "
        "it. Its §6a sentence on negative results is corrected in §12; the sentence is not edited.",
        f"- This category: `criteo_outcome_category = {cat['code']}` "
        f"({cat['label']}), {category_run_id}.",
        f"- Ledger rows for every number above: {id_span(ids, ['c1_eval_B'])} onward, arm "
        "`c1:criteo`, in `results/experiments.csv`.",
        "",
        f"_{LABEL}. {CITATION}._",
        "",
    ]

    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def criteo(eval_path: Path = EVAL_IN, out: Path = REPORT_OUT, log: bool = True,
           run_id: str | None = None) -> dict:
    """Write the Criteo readout. `run_id` cites an already-logged criteo_outcome_category row
    instead of appending a second one, so the report can be re-rendered without duplicating the
    ledger entry (the ledger is append-only)."""
    res = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    cat = criteo_category(res)
    ids = run_ids()

    category_run_id = run_id or "not logged"
    if run_id is None and log:
        category_run_id = experiments.log_run(
            ARM, "criteo_outcome_category", cat["code"], "baseline",
            notes=(f"{cat['label']}: {cat['reason']} pre-registration §2 rule; "
                   f"P10={cat['p10_verdict']}; keep-all primary, B={res['B']}; "
                   f"{LABEL}"),
        )
    write_report(res, cat, ids, category_run_id, out=Path(out))
    return {"category": cat, "run_id": category_run_id, "out": str(out)}


def _print(line: str) -> None:
    """Print a line that may contain Δ or § on a console that cannot encode them. The report
    file itself is always written as UTF-8; only this progress line degrades."""
    try:
        print(line)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "ascii"
        print(line.encode(enc, errors="replace").decode(enc, errors="replace"))


def main(argv) -> int:
    parser = argparse.ArgumentParser(prog="python -m upl.report")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("criteo", help="write results/criteo_readout.md from results/c1_eval.json")
    c.add_argument("--in", dest="in_path", default=str(EVAL_IN))
    c.add_argument("--out", dest="out_path", default=str(REPORT_OUT))
    c.add_argument("--no-log", action="store_true",
                   help="write the report without appending criteo_outcome_category to the ledger")
    c.add_argument("--run-id", default=None,
                   help="cite this already-logged criteo_outcome_category run id instead of "
                        "appending a new ledger row (for re-rendering the report)")
    args = parser.parse_args(argv)

    if args.cmd == "criteo":
        got = criteo(Path(args.in_path), Path(args.out_path), log=not args.no_log,
                     run_id=args.run_id)
        cat = got["category"]
        _print(f"criteo_outcome_category = {cat['code']} ({cat['label']}) [{got['run_id']}]")
        _print(f"  {cat['reason']}")
        _print(f"wrote {got['out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
