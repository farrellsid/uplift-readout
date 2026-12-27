"""The demo page: "Who gets the letter? Two trials, two answers".

    python -m upl.demo build     # results/ aggregates -> docs/assets/*.json (+ bundle.js)
    python -m upl.demo check     # re-validate everything the page publishes

`docs/index.html` is a hand-authored static page (plain HTML/CSS/JS, no build step, no CDN,
works from `file://` with no server). It reads `window.DEMO_DATA`, which `build` writes to
`docs/assets/bundle.js`; the same payload is also written one-file-per-section as
`docs/assets/*.json`, which is the artefact a reviewer reads and the one `check` validates.
(The payload used to live in the gitignored `docs/data/`, which a clone never received; an
old copy of that directory may still be on disk, untracked.)

**Everything on the page is read from `results/`.** Nothing here fits a model, reads a row of
either trial, or recomputes a statistic: the Michigan numbers come from
`results/michigan/michigan_eval.json` (B = 1,000) and `results/michigan/fixpass.json`
(the post hoc paired budget differences and the random-draw check), the Criteo verdict
from `results/c1_eval.json` + `results/criteo_readout.md` (via the same
`upl.report.criteo_category` rule the readout used), and the stop-the-test game's measured
false-positive rates from `results/experiments.csv` + `results/design_costs.md`.

`check` exits 1 if any of the following is true, which is the whole point of the subcommand:

* a published table fails `upl.publish.check_table` (a cell under 100, or an identifying column);
* a forbidden word ("shaming", "shame", ...) appears anywhere outside a region explicitly
  marked `data-direct-quote` -- publishing rule 4: the Neighbors mailer is described and
  quoted, never characterised in my own voice;
* a required honesty label, licence, citation or publishing rule is missing from the page;
* the Canada Learning Bond is named before the Michigan trial is (rule 6);
* a `data-val` binding in the page points at a value the data bundle does not have, or
  `bundle.js` has drifted from the `*.json` files;
* an internal reference (a decision id, a pipeline task, a private path) reaches the page in
  text taken from a `results/` file -- a check of the page in a browser on 2026-08-03 found
  two.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from upl import experiments, publish, report

# ---------------------------------------------------------------------------------------
# inputs (all under results/) and outputs (all under docs/)
# ---------------------------------------------------------------------------------------

MICH_EVAL = Path("results/michigan/michigan_eval.json")
MICH_FIXPASS = Path("results/michigan/fixpass.json")
CRITEO_EVAL = Path("results/c1_eval.json")
CRITEO_READOUT = Path("results/criteo_readout.md")
DESIGN_COSTS = Path("results/design_costs.md")

DOCS_DIR = Path("docs")
ASSETS_DIR = DOCS_DIR / "assets"
INDEX = DOCS_DIR / "index.html"
BUNDLE = "bundle.js"
SECTIONS = ("labels", "michigan", "budget_curve", "who_picked", "criteo", "design")

# ---------------------------------------------------------------------------------------
# the one judgement the page build has to make
# ---------------------------------------------------------------------------------------

# `plans/prereg-michigan.md` §7 writes four outcome wordings in advance; which one applies is
# a reading of the realised numbers, and the plan does not settle "null" against
# "near-uniform". M1 (the headline) is -0.0022 with a 95% CI of [-0.0050, +0.0006] that covers
# zero and is not significant after Holm, so §7's **null** row -- "the CI covers 0" -- is the
# one whose condition is literally met, and the page quotes its wording verbatim. M2's own
# reading (targeting buys little against an 8.4 pp letter) is shown beside it as the practical
# consequence, not as a second verdict. One constant, so overruling it is a one-line change.
MICHIGAN_OUTCOME = "null"

# §7's null wording carries a "[U]" to be filled from the result. A post hoc correction
# replaced the original fill -- M1's own CI upper limit, 0.65, which is RATE-Qini units
# x 1,000 averaged over every budget from 0 to 100%, not the page's "extra votes per 1,000 at a
# 20% budget" unit -- with a post hoc paired comparison computed on the addendum's own budget
# unit: causal forest minus likely voters, at a 20% budget, on the same household resamples and
# seed as the pre-registered run (`results/michigan/fixpass.json`).
U_UNIT_NOTE = ("the 95% upper limit of a post hoc paired comparison -- causal forest "
               "minus likely voters, on the same household resamples and seed as the "
               "pre-registered run -- in extra votes per 1,000 people at a 20% budget")

# ---------------------------------------------------------------------------------------
# labels, citations and the six rules (quoted, not composed)
# ---------------------------------------------------------------------------------------

MICHIGAN_LABEL = ("A re-analysis of Gerber, Green & Larimer (2008); heterogeneity in this "
                  "trial was first shown by Künzel et al. (2019).")
MICHIGAN_ELECTION = "One primary election, Michigan, August 2006."
MICHIGAN_AGGREGATES = "Aggregates only; no individual records are shown or re-hosted."
CRITEO_LABEL = ("Criteo panel: subsampled data, not real incrementality; features are "
                "anonymous.")
CRITEO_CITATION = ("Diemert, Betlei, Renaudin & Amini (2018), \"A Large Scale Benchmark for "
                   "Uplift Modeling\", AdKDD & TargetAd workshop, KDD 2018. Licence: "
                   "CC BY-NC-SA 4.0.")
MICHIGAN_CITATION = ("Gerber, Green & Larimer (2008), \"Social Pressure and Voter Turnout: "
                     "Evidence from a Large-Scale Field Experiment\", American Political "
                     "Science Review 102(1). Data: Yale Dataverse, doi:10.60600/YU/CGMWNW. "
                     "Licence: CC0 1.0.")
CODE_LICENCE = "Code: MIT. Published aggregates from the Criteo panel: CC BY-NC-SA 4.0."

# The six publishing rules (addendum §8), in plain words, for the page footer.
# These strings are pasted verbatim into docs/index.html and `check` verifies that, so the
# page and this module cannot drift apart. Plain ASCII punctuation, no inline markup, so a
# whitespace-normalised substring match is exact.
RULES_PLAIN = [
    "The voter file is never re-hosted. It is downloaded from Dataverse by DOI "
    "(doi:10.60600/YU/CGMWNW) and checked against a SHA-256 hash before any run; no individual "
    "record is committed, shown or republished anywhere on this page.",
    "Aggregates only. Every published group holds at least 100 people, and nothing is keyed to "
    "a household id, a geographic block, a year of birth or any other identifier. A group that "
    "would have fallen under 100 is suppressed and counted, not shrunk to fit.",
    "No linkage and no re-identification. Nothing here was joined to a voter file or to any "
    "other dataset, and no attempt of any kind was made to identify a person.",
    "Non-partisan wording. The Neighbors mailer is described and quoted exactly as it was sent, "
    "and is not characterised here. This trial did not measure backlash, annoyance or any other "
    "harm, so no number on this page speaks to it.",
    "This is not a campaign targeting tool. The page evaluates a randomised trial published in "
    "2008 and run in 2006. It is not offered as, and must not be used as, a way of deciding who "
    "receives political mail.",
    "Canada is named in one line and one line only, after the Michigan trial has been named "
    "and never as an opening. The same question of who should be written to exists at home, "
    "but the Michigan trial is American and neither trial is evidence about Canada.",
]

# The Neighbors mailer, quoted from the trial's own mailing (data/raw/michigan/
# treatment_mailings.pdf, "Neighbors mailing"). The chart of neighbours' names printed below
# this text is described, never reproduced.
MAILER_QUOTE = (
    "WHAT IF YOUR NEIGHBORS KNEW WHETHER YOU VOTED?\n\n"
    "Why do so many people fail to vote? We've been talking about the problem for years, but "
    "it only seems to get worse. This year, we're taking a new approach. We're sending this "
    "mailing to you and your neighbors to publicize who does and does not vote.\n\n"
    "The chart shows the names of some of your neighbors, showing which have voted in the "
    "past. After the August 8 election, we intend to mail an updated chart. You and your "
    "neighbors will all know who voted and who did not.\n\n"
    "DO YOUR CIVIC DUTY — VOTE!"
)
MAILER_DESCRIPTION = (
    "The letter was followed by a chart of the recipient's own household and nearby "
    "households, listing each registered voter's name and whether they had voted in the "
    "August 2004 and November 2004 elections, with an empty column for August 2006. That "
    "chart is described here and never reproduced."
)

LIST_LABELS = {
    "causal_forest": "Uplift model",
    "t_learner": "Uplift model (T-learner)",
    "likely_voter": "Likely voters",
    # This is one fixed random ordering, drawn before the test half was read.
    # It is not the same thing as random targeting's expectation (see "random_expected" below).
    "random": "One random ordering (pre-registered)",
    "random_expected": "Random targeting (expected)",
    "population": "Everyone in the trial",
}
LIST_ORDER = ("causal_forest", "likely_voter", "random")
TRAIT_LABELS = {
    "vote_history": "Elections voted in, of the five before 2006",
    "age_band": "Age in 2006",
    "hh_size": "People in the household",
}

# ---------------------------------------------------------------------------------------
# public text carries no internal reference
# ---------------------------------------------------------------------------------------

# The Michigan result file's caveats are written for this repository's own record, and two of
# them point at the pipeline that produced them: a decision id, "(P5)", and "(see this task's
# decisions)". Both were shown on the page under "Caveats carried forward". The page is public
# text, so the build strips them rather than quoting the file blind.
#
# The strip is an explicit list, not a general regex, for one reason: "P5" and "M1" are also
# the public names of pre-registered tests, so a rule broad enough to catch a decision id by
# shape would also eat a test label. `INTERNAL_REF_RE` below therefore matches only forms that
# can never be a result label, and `check` fails on those anywhere in the payload or the page,
# which is the backstop for a leak this list does not yet know about.
INTERNAL_REF_REWRITES = (
    (" (P5)", ""),
    (" (see this task's decisions)", ""),
)
INTERNAL_REF_RE = re.compile(
    r"\bthis task\b|\btask T\d+\b|\bplanner decision\b|\bFarrell\b|"
    r"factory/|career-projects/", re.IGNORECASE)
# ...and inside the Michigan file's own free text, where no pre-registered label is ever
# "P<n>" (Michigan's are M1-M3), a bare decision id in brackets is a leak too.
MICHIGAN_DECISION_REF_RE = re.compile(r"\(\s*P\d+\s*\)")


def scrub_internal_refs(text: str) -> str:
    """Drop the known internal references from a line of text destined for the page."""
    for old, new in INTERNAL_REF_REWRITES:
        text = text.replace(old, new)
    return text


# ---------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------


class BuildError(Exception):
    """A results/ input the page needs is missing or does not say what it must."""


def _read_json(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise BuildError(f"missing input: {path} (run the step that writes it first)")
    return json.loads(path.read_text(encoding="utf-8"))


def _obf_bounds_from_results(path: Path = DESIGN_COSTS) -> list:
    """The published O'Brien-Fleming boundary (results/design_costs.md §1).

    Parsed from the results file rather than recomputed, so the page cannot quietly disagree
    with the number the design-costs step published and logged.
    """
    path = Path(path)
    if not path.exists():
        raise BuildError(f"missing input: {path} (run `python -m upl.peeking` first)")
    text = path.read_text(encoding="utf-8")
    m = re.search(r"O'Brien-Fleming boundary at K=(\d+)[^\n:]*:\s*\n"
                  r"((?:\d+\.\d+\s*,\s*)+\d+\.\d+)", text)
    if not m:
        raise BuildError(f"{path} has no 'O'Brien-Fleming boundary at K=...' line to read")
    k = int(m.group(1))
    bounds = [float(v) for v in m.group(2).replace("\n", " ").split(",") if v.strip()]
    if len(bounds) != k:
        raise BuildError(f"{path}: boundary has {len(bounds)} values, expected {k}")
    return bounds


# ---------------------------------------------------------------------------------------
# payloads
# ---------------------------------------------------------------------------------------


def labels_payload() -> dict:
    return {
        "michigan_label": MICHIGAN_LABEL,
        "michigan_election": MICHIGAN_ELECTION,
        "michigan_aggregates": MICHIGAN_AGGREGATES,
        "michigan_citation": MICHIGAN_CITATION,
        "criteo_label": CRITEO_LABEL,
        "criteo_citation": CRITEO_CITATION,
        "code_licence": CODE_LICENCE,
        "rules": RULES_PLAIN,
        "mailer_quote": MAILER_QUOTE,
        "mailer_description": MAILER_DESCRIPTION,
    }


def michigan_counts_rows(mich: dict) -> list:
    """The page's count table -- the one with an `n` column, so the cell minimum bites.

    Rows are built as plain dicts (not via `DataFrame.to_dict`) so the payload holds native
    Python ints and floats and `json.dumps` cannot trip over a numpy scalar.
    """
    picked = mich["who_got_picked"]
    return [
        {"group": "People in the held-out half (Neighbors letter or no letter)",
         "n": int(mich["n_test_rows"])},
        {"group": "People in the training half the models were fitted on",
         "n": int(mich["n_train_rows"])},
        {"group": "Households in the held-out half", "n": int(mich["n_households"])},
        {"group": "Geographic blocks in the held-out half", "n": int(mich["n_blocks"])},
        {"group": f"People mailed at a {int(round(float(picked['k']) * 100))}% budget",
         "n": int(picked["k_n"])},
    ]


def _paired_u_bound(fixpass: dict, k_pct: int = 20) -> float:
    """The post hoc [U]: the 95% upper limit of the paired causal-forest-minus-likely-voter
    difference at a 20% budget, already in extra-votes-per-1,000 units --
    no further x1,000 scaling, unlike M1's own CI (RATE-Qini units)."""
    for row in fixpass["paired"]:
        if int(row["k_pct"]) == k_pct:
            return float(row["ci_hi"])
    raise BuildError(f"{MICH_FIXPASS}: no paired row for k_pct={k_pct}")


def michigan_payload(mich: dict, fixpass: dict) -> dict:
    """Headline Michigan facts, the three pre-registered tests, and the chosen §7 wording."""
    fam = {row["id"]: row for row in mich["holm_family"]}
    m1 = fam["m1"]
    wordings = mich["outcome_wordings"]
    if MICHIGAN_OUTCOME not in wordings:
        raise BuildError(f"{MICHIGAN_OUTCOME!r} is not one of the pre-registered wordings "
                         f"{sorted(wordings)}")

    # §7's null row carries "[U]", filled from the result (addendum §9 rule 1: the wording is
    # quoted, the bracket is filled, neither is composed).
    u_bound = _paired_u_bound(fixpass)
    wording = wordings[MICHIGAN_OUTCOME].replace(
        "[U]", f"{u_bound:.2f} ({U_UNIT_NOTE})")

    turnout_control = experiments.latest_value("turnout_control", "profile:michigan")
    turnout_neighbors = experiments.latest_value("turnout_neighbors", "profile:michigan")

    tests = []
    for tid, name, comparator in (
        ("m1", "M1 (headline)", "uplift model (causal forest) minus likely voters"),
        ("m2", "M2", "uplift model (causal forest) against random targeting (RATE = 0)"),
        ("m3", "M3", "uplift model (T-learner) minus likely voters"),
    ):
        row = fam[tid]
        tests.append({
            "id": tid, "name": name, "comparator": comparator,
            "estimate": float(row["estimate"]), "se": float(row["se"]),
            "z": float(row["z"]), "p_raw": float(row["p_raw"]),
            "p_holm": float(row["p_holm"]),
            "ci_lo": float(row["ci_lo"]), "ci_hi": float(row["ci_hi"]),
            "significant": bool(row["significant_holm"]),
            "per_1000": float(row["estimate"]) * 1000.0,
            "per_1000_ci_lo": float(row["ci_lo"]) * 1000.0,
            "per_1000_ci_hi": float(row["ci_hi"]) * 1000.0,
        })

    return {
        "B": int(mich["B"]),
        "n_test": int(mich["n_test_rows"]),
        "n_train": int(mich["n_train_rows"]),
        "n_households": int(mich["n_households"]),
        "n_blocks": int(mich["n_blocks"]),
        "features": list(mich["features"]),
        "turnout_test_pct": float(mich["turnout_test"]) * 100.0,
        "mailed_share_pct": float(mich["treated_share_test"]) * 100.0,
        "ate_pp": float(mich["ate_aipw"]) * 100.0,
        "ate_per_1000": float(mich["ate_aipw"]) * 1000.0,
        "turnout_control_pct": turnout_control * 100.0,
        "turnout_neighbors_pct": turnout_neighbors * 100.0,
        "published_diff_pp": (turnout_neighbors - turnout_control) * 100.0,
        "rate_qini": {k: {kk: float(vv) for kk, vv in v.items()}
                      for k, v in mich["rate_qini"].items()},
        "tests": tests,
        "outcome": MICHIGAN_OUTCOME,
        "outcome_wording": wording,
        "outcome_wordings": wordings,
        "u_bound_per_1000": u_bound,
        "u_bound_note": U_UNIT_NOTE,
        # Where the single pre-registered random draw sits among fresh random orderings, and
        # the flat expectation random targeting is drawn at. No key here composes a
        # targeting-gain number into prose: that is a page-copy decision, not a payload one.
        "random_check": {
            "preregistered_rate_qini": float(fixpass["random_draws"]["preregistered_rate_qini"]),
            "percentile": float(fixpass["random_draws"]["percentile"]),
            "percentile_definition": fixpass["random_draws"]["percentile_definition"],
            "n_orderings": int(fixpass["random_draws"]["n_orderings"]),
            "mean": float(fixpass["random_draws"]["mean"]),
            "sd": float(fixpass["random_draws"]["sd"]),
            "label": fixpass["preregistered_random_draw"]["label"],
        },
        "never_claimed": [scrub_internal_refs(s) for s in mich["never_claimed"]],
        "caveats": [scrub_internal_refs(s) for s in mich["caveats"]],
        "label": MICHIGAN_LABEL,
        "s6b_limitation_applies": bool(mich["s6b_limitation_applies"]),
        "counts": michigan_counts_rows(mich),
        "budget_k_pct": sorted({int(r["k_pct"]) for r in mich["budget_curve"]}),
        "picked_k_pct": int(round(float(mich["who_got_picked"]["k"]) * 100)),
        "picked_n": int(mich["who_got_picked"]["k_n"]),
        "suppressed_cells": int(mich["who_got_picked"]["suppressed_cells"]),
        "min_cell": int(mich["who_got_picked"]["min_cell"]),
    }


def budget_curve_rows(mich: dict) -> list:
    rows = []
    for r in mich["budget_curve"]:
        rows.append({
            "k_pct": int(r["k_pct"]),
            "list": r["list"],
            "label": LIST_LABELS[r["list"]],
            "per_1000": float(r["per_1000"]),
            "ci_lo": float(r["ci_lo"]),
            "ci_hi": float(r["ci_hi"]),
            "se": float(r["se"]),
        })
    return rows


def who_picked_rows(mich: dict) -> list:
    rows = []
    for trait, recs in mich["who_got_picked"]["tables"].items():
        for r in recs:
            rows.append({
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "band": str(r["band"]),
                "list": r["list"],
                "label": LIST_LABELS[r["list"]],
                "n": int(r["n"]),
                "share": float(r["share"]),
            })
    return rows


def criteo_payload(cri: dict) -> dict:
    """The Criteo verdict, decided by the same rule `results/criteo_readout.md` used."""
    if not CRITEO_READOUT.exists():
        raise BuildError(f"missing input: {CRITEO_READOUT} (run `python -m upl.report criteo`)")
    cat = report.criteo_category(cri)
    # The page shows the readout's verdict, so it must be the readout's verdict: the category
    # is re-derived with the readout's own rule and then checked against the words it published.
    published = re.search(r"\*\*Outcome category: ([A-Za-z]+)\*\*",
                          CRITEO_READOUT.read_text(encoding="utf-8"))
    if not published:
        raise BuildError(f"{CRITEO_READOUT} has no '**Outcome category: ...**' line")
    if published.group(1).lower() != cat["label"]:
        raise BuildError(f"{CRITEO_READOUT} says the category is {published.group(1)!r} but "
                         f"the rule applied to {CRITEO_EVAL} gives {cat['label']!r}")
    u10 = cri["p11"]["uplift10"]["values"]
    fam = {row["id"]: row for row in cri["holm_family"]}
    beats_random = sum(1 for pid in ("p4", "p5", "p6")
                       if fam[pid]["estimate"] > 0 and fam[pid]["significant_holm"])
    return {
        "category": cat["label"],
        "code": int(cat["code"]),
        "wording": cat["wording"],
        "reason": cat["reason"],
        "delta_exp": float(cat["delta_exp"]),
        "ci_lo": float(cat["ci"][0]),
        "ci_hi": float(cat["ci"][1]),
        "p_holm": float(cat["p_holm"]),
        "z": float(cat["z"]),
        "n_test": int(cri["n_rows"]),
        "beats_random_of_3": int(beats_random),
        "rate_qini": {k: float(v["rate_qini"]) for k, v in cri["rate_qini"].items()},
        "uplift10_cf": float(u10["cf"]["per_1000"]),
        "uplift10_cf_ci_lo": float(u10["cf"]["ci_lo"]),
        "uplift10_cf_ci_hi": float(u10["cf"]["ci_hi"]),
        "uplift10_exposure": float(u10["exposure"]["per_1000"]),
        "uplift10_diff": float(u10["diff"]["per_1000"]),
        "uplift10_diff_ci_lo": float(u10["diff"]["ci_lo"]),
        "uplift10_diff_ci_hi": float(u10["diff"]["ci_hi"]),
        "exposure_rate_pct": experiments.latest_value("exposure_rate_t", "profile:criteo") * 100.0,
        "dup_share_pct": (experiments.latest_value("criteo_dup_rows", "profile:criteo")
                          / experiments.latest_value("criteo_rows", "profile:criteo")) * 100.0,
        "treat_auc": experiments.latest_value("treat_auc", "propensity:criteo"),
        "label": CRITEO_LABEL,
        "readout": str(CRITEO_READOUT).replace("\\", "/"),
    }


def design_payload() -> dict:
    """The stop-the-test game's numbers: all measured by the design-costs step, none recomputed here."""
    treat_share = experiments.latest_value("treat_share", "profile:criteo")
    visit_t = experiments.latest_value("visit_rate_t", "profile:criteo")
    visit_c = experiments.latest_value("visit_rate_c", "profile:criteo")
    # The same 85/15-weighted marginal rate the binary peeking simulation used
    # (results/design_costs.md §1, "about 4.7%"); the game draws both arms from it.
    overall_visit = treat_share * visit_t + (1.0 - treat_share) * visit_c
    bounds = _obf_bounds_from_results()
    return {
        "looks": len(bounds),
        "obf_bounds": bounds,
        "naive_bound": 1.959963984540054,
        "fpr_naive": experiments.latest_value("peeking_fpr_naive_k10", "peeking"),
        "fpr_obf": experiments.latest_value("peeking_fpr_obf_k10", "peeking"),
        "fpr_naive_criteo": experiments.latest_value("peeking_fpr_naive_k10_criteo", "peeking"),
        "fpr_obf_criteo": experiments.latest_value("peeking_fpr_obf_k10_criteo", "peeking"),
        "fpr_target": 0.05,
        "visit_rate": overall_visit,
        "visit_rate_pct": overall_visit * 100.0,
        "users_per_arm_per_day": 2000,
        "split_inflation": experiments.latest_value("split_inflation", "costs"),
        "mde_pp": experiments.latest_value("mde_visit", "costs") * 100.0,
        "dilution_factor": experiments.latest_value("dilution_factor", "costs"),
        "dilution_ci_lo": experiments.latest_value("dilution_factor_ci_lo", "costs"),
        "dilution_ci_hi": experiments.latest_value("dilution_factor_ci_hi", "costs"),
    }


# ---------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------


def build_payload(mich_path: Path = MICH_EVAL, criteo_path: Path = CRITEO_EVAL,
                   fixpass_path: Path = MICH_FIXPASS) -> tuple:
    """Return (payload, tables): the page's data and the frames `check_table` must clear."""
    mich = _read_json(mich_path)
    cri = _read_json(criteo_path)
    fixpass = _read_json(fixpass_path)

    rows = {
        "michigan_counts": michigan_counts_rows(mich),
        "budget_curve": budget_curve_rows(mich),
        "who_picked": who_picked_rows(mich),
    }
    tables = {name: pd.DataFrame(recs) for name, recs in rows.items()}
    for df in tables.values():
        publish.check_table(df)
    # `check_table`'s universal 100-cell floor already implies
    # `complementary_ok`'s narrower "exactly one recoverable cell" condition can never fire here
    # (both read the same `n` column against the same floor) -- `who_got_picked`
    # drops suppressed bands outright rather than publishing them small, so there is nothing left
    # for `complementary_ok` to catch at this point. It is still the check that proves that, run
    # directly against `who_picked_rows(mich)` in `tests/unit/test_demo_fixpass.py`.

    payload = {
        "labels": labels_payload(),
        "michigan": michigan_payload(mich, fixpass),
        "budget_curve": {
            "unit": "extra votes per 1,000 people targeted",
            "ci": "95%% percentile interval from a B = %d household bootstrap" % int(mich["B"]),
            "lists": list(LIST_ORDER),
            "list_labels": {k: LIST_LABELS[k] for k in LIST_ORDER},
            "rows": rows["budget_curve"],
            # Random targeting's expectation, flat across budgets (the ATE in extra votes
            # per 1,000, with its household-bootstrap CI) -- distinct from the "random" list
            # above, which is one fixed pre-registered ordering.
            "random_expected": {
                "label": LIST_LABELS["random_expected"],
                "per_1000": float(fixpass["random_expected"]["per_1000"]),
                "ci_lo": float(fixpass["random_expected"]["ci_lo"]),
                "ci_hi": float(fixpass["random_expected"]["ci_hi"]),
                "se": float(fixpass["random_expected"]["se"]),
                "flat_in_k": bool(fixpass["random_expected"]["flat_in_k"]),
                "by_budget": [
                    {"k_pct": int(r["k_pct"]), "per_1000": float(r["per_1000"]),
                     "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"])}
                    for r in fixpass["random_expected"]["by_budget"]
                ],
            },
            "preregistered_random_draw": {
                "rate_qini": float(fixpass["preregistered_random_draw"]["rate_qini"]),
                "ci_lo": float(fixpass["preregistered_random_draw"]["ci_lo"]),
                "ci_hi": float(fixpass["preregistered_random_draw"]["ci_hi"]),
                "label": fixpass["preregistered_random_draw"]["label"],
            },
            "paired": [
                {"k_pct": int(r["k_pct"]), "per_1000": float(r["per_1000"]),
                 "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]), "se": float(r["se"])}
                for r in fixpass["paired"]
            ],
        },
        "who_picked": {
            "k_pct": int(round(float(mich["who_got_picked"]["k"]) * 100)),
            "traits": [{"key": k, "label": TRAIT_LABELS[k]} for k in TRAIT_LABELS],
            "lists": ["population"] + list(LIST_ORDER),
            "list_labels": {k: LIST_LABELS[k] for k in ["population", *LIST_ORDER]},
            "suppressed_cells": int(mich["who_got_picked"]["suppressed_cells"]),
            "min_cell": int(mich["who_got_picked"]["min_cell"]),
            "rows": rows["who_picked"],
        },
        "criteo": criteo_payload(cri),
        "design": design_payload(),
    }
    return payload, tables


def build(out_dir: Path = ASSETS_DIR, mich_path: Path = MICH_EVAL,
          criteo_path: Path = CRITEO_EVAL, fixpass_path: Path = MICH_FIXPASS) -> dict:
    payload, _ = build_payload(mich_path, criteo_path, fixpass_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for section in SECTIONS:
        p = out_dir / f"{section}.json"
        p.write_text(json.dumps(payload[section], indent=2, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        written.append(str(p).replace("\\", "/"))
    bundle = out_dir / BUNDLE
    bundle.write_text(
        "/* Generated by `python -m upl.demo build` from results/ aggregates. Do not edit.\n"
        "   Same payload as the *.json files beside it; a <script> tag so the page works\n"
        "   from file:// with no server (fetch() of a local file is blocked by browsers). */\n"
        "window.DEMO_DATA = "
        + json.dumps(payload, indent=2, ensure_ascii=False)
        + ";\n", encoding="utf-8")
    written.append(str(bundle).replace("\\", "/"))
    return {"payload": payload, "written": written}


# ---------------------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------------------

# Rule 4: never in my own voice. Allowed only inside a region marked
# `data-direct-quote`, i.e. a verbatim quotation of the mailer itself.
FORBIDDEN_WORD_RE = re.compile(r"\bsham(e|es|ed|ing|eful|efully)\b", re.IGNORECASE)
QUOTE_REGION_RE = re.compile(r"<(blockquote|p|span)[^>]*data-direct-quote[^>]*>.*?</\1>",
                             re.IGNORECASE | re.DOTALL)

# Every one of these must appear in docs/index.html. Regexes, so a spelling variant of a name
# (Kunzel / Kunzel with the umlaut) cannot silently drop a required label.
REQUIRED_LABELS = [
    ("Michigan standing label",
     r"A re-analysis of Gerber, Green &(amp;)? Larimer \(2008\); heterogeneity in this trial "
     r"was first shown by K(ü|u)nzel et al\. \(2019\)\."),
    ("Michigan election label", r"One primary election, Michigan, August 2006\."),
    ("Michigan aggregates label",
     r"Aggregates only; no individual records are shown or re-hosted\."),
    ("Criteo label", r"subsampled data, not real incrementality"),
    ("Criteo anonymous-features label", r"features are anonymous"),
    ("Criteo citation", r"Diemert, Betlei, Renaudin &(amp;)? Amini \(2018\)"),
    ("Criteo licence", r"CC BY-NC-SA 4\.0"),
    ("Michigan citation", r"Gerber, Green &(amp;)? Larimer \(2008\)"),
    ("Michigan data licence", r"CC0"),
    ("Michigan DOI", r"doi:10\.60600/YU/CGMWNW"),
    ("code licence", r"Code: MIT"),
    ("backlash statement", r"did not measure backlash"),
    ("no-linkage statement", r"[Nn]o linkage and no re-identification"),
    ("not-a-targeting-tool statement", r"not a campaign targeting tool|not offered as, and must "
                                       r"not be used as, a way of deciding who"),
    ("publishing rules heading", r"six publishing rules|Six publishing rules"),
]

# Rule 6: the Canada Learning Bond is one line, and only after Michigan has been named.
CANADA_RE = re.compile(r"Canada Learning Bond")
MICHIGAN_RE = re.compile(r"Michigan")


def _strip_direct_quotes(html: str) -> str:
    return QUOTE_REGION_RE.sub(" [direct quote removed for the word check] ", html)


def _norm(text: str) -> str:
    """Collapse whitespace, so a label split across source lines still matches."""
    return re.sub(r"\s+", " ", text).strip()


def _resolve(payload: dict, path: str):
    node = payload
    for part in path.split("."):
        if isinstance(node, list):
            try:
                node = node[int(part)]
            except (ValueError, IndexError):
                raise KeyError(path)
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise KeyError(path)
    return node


def check(data_dir: Path = ASSETS_DIR, index: Path = INDEX,
          mich_path: Path = MICH_EVAL, criteo_path: Path = CRITEO_EVAL,
          fixpass_path: Path = MICH_FIXPASS) -> list:
    """Return a list of problems; empty means the page is safe to publish."""
    problems = []
    data_dir, index = Path(data_dir), Path(index)

    # 1. the files exist and parse
    sections = {}
    for section in SECTIONS:
        p = data_dir / f"{section}.json"
        if not p.exists():
            problems.append(f"missing {p} (run `python -m upl.demo build`)")
            continue
        try:
            sections[section] = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"{p} is not valid JSON: {exc}")
    if not index.exists():
        problems.append(f"missing {index}")
    if problems:
        return problems

    # 2. every published table still passes the publishing guard, read back from docs/
    tables = {
        "budget_curve": pd.DataFrame(sections["budget_curve"]["rows"]),
        "who_picked": pd.DataFrame(sections["who_picked"]["rows"]),
        "michigan_counts": pd.DataFrame(sections["michigan"]["counts"]),
    }
    for name, df in tables.items():
        try:
            publish.check_table(df)
        except publish.PublishError as exc:
            problems.append(f"docs/assets table {name!r} fails check_table: {exc}")

    # 3. the bundle the page actually reads has not drifted from the JSON files
    bundle_path = data_dir / BUNDLE
    if not bundle_path.exists():
        problems.append(f"missing {bundle_path}")
    else:
        text = bundle_path.read_text(encoding="utf-8")
        m = re.search(r"window\.DEMO_DATA\s*=\s*(\{.*\});\s*$", text, re.DOTALL)
        if not m:
            problems.append(f"{bundle_path} does not assign window.DEMO_DATA")
        else:
            try:
                bundled = json.loads(m.group(1))
            except json.JSONDecodeError as exc:
                problems.append(f"{bundle_path} payload is not valid JSON: {exc}")
                bundled = None
            if bundled is not None:
                for section in SECTIONS:
                    if bundled.get(section) != sections[section]:
                        problems.append(
                            f"{bundle_path} section {section!r} differs from "
                            f"{section}.json (re-run `python -m upl.demo build`)")

    # 4. the page still matches the results it was built from
    try:
        fresh, _ = build_payload(mich_path, criteo_path, fixpass_path)
    except BuildError as exc:
        problems.append(f"cannot rebuild from results/: {exc}")
        fresh = None
    if fresh is not None:
        for section in SECTIONS:
            if fresh[section] != sections[section]:
                problems.append(f"docs/data/{section}.json is stale against results/ "
                                "(re-run `python -m upl.demo build`)")

    html = index.read_text(encoding="utf-8")

    # 5. forbidden words, outside a marked direct quote of the mailer (rule 4)
    scanned = _strip_direct_quotes(html)
    for match in FORBIDDEN_WORD_RE.finditer(scanned):
        line = scanned[:match.start()].count("\n") + 1
        problems.append(f"{index}:{line}: forbidden word {match.group(0)!r} outside a "
                        "data-direct-quote region (publishing rule 4)")
    for section, blob in sections.items():
        for match in FORBIDDEN_WORD_RE.finditer(json.dumps(blob, ensure_ascii=False)):
            problems.append(f"docs/data/{section}.json: forbidden word {match.group(0)!r}")

    # 6. required labels, licences and citations (whitespace-normalised, so source wrapping
    #    cannot hide a missing label or fake a present one)
    norm_html = _norm(html)
    for name, pattern in REQUIRED_LABELS:
        if not re.search(pattern, norm_html):
            problems.append(f"{index}: required label missing: {name}")

    # 7. the six rules are on the page, in the words this module fixes
    for i, rule in enumerate(sections["labels"]["rules"], start=1):
        if _norm(rule) not in norm_html:
            problems.append(f"{index}: publishing rule {i} is not on the page verbatim "
                            f"(starts {rule[:40]!r})")

    # 8. rule 6: the Canada Learning Bond comes after Michigan is named, and only once.
    #    Run on the normalised text: in the source the phrase can straddle a line break, and a
    #    check that silently misses it is worse than no check.
    canada = [m.start() for m in CANADA_RE.finditer(norm_html)]
    michigan = [m.start() for m in MICHIGAN_RE.finditer(norm_html)]
    if canada:
        if not michigan or canada[0] < michigan[0]:
            problems.append(f"{index}: the Canada Learning Bond is named before Michigan is "
                            "(publishing rule 6)")
        if len(canada) > 1:
            problems.append(f"{index}: the Canada Learning Bond appears {len(canada)} times; "
                            "publishing rule 6 allows one line")

    # 9. every data-val binding in the page resolves against the data the page loads
    for match in re.finditer(r'data-val="([^"]+)"', html):
        try:
            _resolve(sections, match.group(1))
        except (KeyError, TypeError):
            problems.append(f"{index}: data-val=\"{match.group(1)}\" is not in the data bundle")

    # 10. no internal reference anywhere the reader can see it. The browser check of
    #     2026-08-03 found two in text the payload had carried through from a results/ file;
    #     `scrub_internal_refs` removes those, and this is what catches the next one.
    for section, blob in sections.items():
        for match in INTERNAL_REF_RE.finditer(json.dumps(blob, ensure_ascii=False)):
            problems.append(f"docs/assets/{section}.json: internal reference "
                            f"{match.group(0)!r} in public text")
    for field in ("caveats", "never_claimed"):
        for line in sections.get("michigan", {}).get(field, []):
            for match in MICHIGAN_DECISION_REF_RE.finditer(line):
                problems.append(f"docs/assets/michigan.json: internal reference "
                                f"{match.group(0)!r} in {field}")
    for match in INTERNAL_REF_RE.finditer(html):
        line = html[:match.start()].count("\n") + 1
        problems.append(f"{index}:{line}: internal reference {match.group(0)!r} in public text")

    return problems


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def main(argv) -> int:
    parser = argparse.ArgumentParser(prog="python -m upl.demo")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write docs/assets/*.json from results/ aggregates")
    b.add_argument("--out", default=str(ASSETS_DIR))
    c = sub.add_parser("check", help="validate docs/ against the publishing rules")
    c.add_argument("--data", default=str(ASSETS_DIR))
    c.add_argument("--index", default=str(INDEX))
    args = parser.parse_args(argv)

    if args.cmd == "build":
        got = build(Path(args.out))
        for path in got["written"]:
            print(f"wrote {path}")
        mich = got["payload"]["michigan"]
        cri = got["payload"]["criteo"]
        print(f"michigan outcome = {mich['outcome']} "
              f"(M1 {mich['tests'][0]['estimate']:+.6f}, "
              f"CI [{mich['tests'][0]['ci_lo']:+.6f}, {mich['tests'][0]['ci_hi']:+.6f}])")
        print(f"criteo outcome   = {cri['category']} (code {cri['code']})")
        return 0

    problems = check(Path(args.data), Path(args.index))
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("OK: docs/assets tables pass check_table, no forbidden wording, all labels present")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
