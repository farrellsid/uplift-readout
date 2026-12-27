"""Tests for the post hoc changes to upl.demo.

Four things that changed about the demo payload after review, each with its own reason:

1. The build moves from the gitignored `docs/data/` to the tracked
   `docs/assets/`, so a clone actually receives the page's data.
2. [U] in the Michigan null wording now comes from a post
   hoc paired budget comparison (causal forest minus likely voters, at a 20% budget) instead of
   M1's own CI, which was in the wrong unit. The old `near_uniform_note` key, which composed a
   targeting-gain number into prose, is gone.
3. Random targeting is now shown two ways: a flat expectation (the ATE,
   with a household-bootstrap CI) and the one pre-registered random ordering, explicitly labelled
   as a single draw.
4. `who_got_picked`'s complementary suppression means no list may have
   exactly one cell recoverable by subtraction from a published total; `build_payload` now
   enforces this with `upl.publish.complementary_ok` on the way out, not just on the way in.

Everything here runs on synthetic fixtures written to `tmp_path`; the real `results/` files are
used only where `upl.demo`'s own constants point at them (skipped if absent, matching the
pattern `tests/unit/test_demo.py` already uses).
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from upl import demo, publish

MICH_EVAL = Path("results/michigan/michigan_eval.json")
MICH_FIXPASS = Path("results/michigan/fixpass.json")
CRITEO_EVAL = Path("results/c1_eval.json")

real_michigan = pytest.mark.skipif(not MICH_EVAL.exists(), reason="needs the Michigan evaluation results")
real_fixpass = pytest.mark.skipif(not MICH_FIXPASS.exists(), reason="needs the Michigan post hoc results")
real_criteo = pytest.mark.skipif(not CRITEO_EVAL.exists(), reason="needs the Criteo evaluation results")


# --------------------------------------------------------------------------------------
# synthetic fixtures
# --------------------------------------------------------------------------------------

def _mich():
    def picked(trait, bands):
        out = []
        for lst in ("population", "causal_forest", "likely_voter", "random"):
            for band in bands:
                out.append({"trait": trait, "band": band, "list": lst, "n": 500,
                            "share": 0.25})
        return out

    def test_row(tid, estimate):
        se = 0.0014
        return {"id": tid, "estimate": estimate, "se": se, "z": estimate / se,
                "p_raw": 0.13, "p_holm": 0.26, "ci_lo": estimate - 1.96 * se,
                "ci_hi": estimate + 1.96 * se, "significant_holm": False, "family_size": 3}

    curve = []
    for k in range(5, 55, 5):
        for name in ("causal_forest", "likely_voter", "random"):
            curve.append({"k": k / 100, "k_pct": k, "list": name,
                          "per_1000": 100.0, "ci_lo": 80.0, "ci_hi": 120.0, "se": 10.0})

    def rq(v):
        return {"rate_qini": v, "se": 0.001, "ci_lo": v - 0.002, "ci_hi": v + 0.002}

    return {
        "B": 1000, "seed": 20261222, "n_test_rows": 114725, "n_train_rows": 114719,
        "n_households": 59959, "n_blocks": 9999,
        "features": ["female", "age_2006"],
        "turnout_test": 0.31, "treated_share_test": 0.165, "ate_aipw": 0.0844,
        "rate_qini": {"causal_forest": rq(0.0025), "t_learner": rq(0.0058),
                      "likely_voter": rq(0.0047), "random": rq(-0.0021)},
        "holm_family": [test_row("m1", -0.00219), test_row("m2", 0.00252),
                        test_row("m3", 0.00115)],
        "budget_curve": curve,
        "who_got_picked": {
            "k": 0.2, "k_n": 2000, "n_rows": 114725,
            "tables": {
                "vote_history": picked("vote_history", ["0", "1", "2"]),
                "age_band": picked("age_band", ["18-29", "30-44"]),
                "hh_size": picked("hh_size", ["1", "2"]),
            },
            "suppressed_cells": 0, "min_cell": 500,
        },
        "outcome_wordings": {
            "positive": "positive wording [X +/- Y].",
            "null": "The likely-voter list is as good, ruling out gains above [U] extra votes "
                    "per 1,000.",
            "negative": "negative wording.",
            "near_uniform": "This letter works on nearly everyone.",
        },
        "never_claimed": ["nothing about another election"],
        "caveats": ["the cross-fit does not group by household"],
        "s6b_limitation_applies": False,
    }


def _criteo():
    def row(pid, estimate):
        se = 7e-5
        return {"id": pid, "estimate": estimate, "se": se, "z": estimate / se,
                "p_raw": 1e-40, "p_holm": 1e-39, "ci_lo": estimate - 1.96 * se,
                "ci_hi": estimate + 1.96 * se, "significant_holm": True, "family_size": 9}

    def val(v):
        return {"per_1000": v, "se": 1.0, "ci_lo": v - 2, "ci_hi": v + 2}

    return {
        "n_rows": 6989796,
        "rate_qini": {"causal_forest": {"rate_qini": 0.002}, "exposure": {"rate_qini": 0.003},
                      "random": {"rate_qini": 0.00007}},
        "holm_family": [row("p1", -0.001068), row("p2", -0.00078), row("p3", -0.00096),
                        row("p4", 0.00203), row("p5", 0.00232), row("p6", 0.00214),
                        row("p7", -0.001), row("p8", -0.0007), row("p9", -0.00089)],
        "p10": {"verdict": "immaterial"},
        "p11": {"uplift10": {"values": {"cf": val(46.1), "exposure": val(55.2),
                                        "diff": val(-9.06)}}},
    }


def _fixpass(u20_ci_hi=11.28):
    paired = []
    for k in range(5, 55, 5):
        hi = u20_ci_hi if k == 20 else 20.0
        paired.append({"k": k / 100, "k_pct": k, "comparison": "causal_forest_minus_likely_voter",
                       "per_1000": -8.0, "ci_lo": -29.4, "ci_hi": hi, "se": 10.4})
    by_budget = [{"k": k / 100, "k_pct": k, "per_1000": 84.45, "ci_lo": 74.87, "ci_hi": 92.86}
                 for k in range(5, 55, 5)]
    return {
        "paired": paired,
        "random_expected": {"per_1000": 84.45, "ci_lo": 74.87, "ci_hi": 92.86, "se": 4.70,
                            "flat_in_k": True, "by_budget": by_budget},
        "random_draws": {"n_orderings": 20, "mean": 0.00012, "sd": 0.00104,
                         "preregistered_rate_qini": -0.00213, "percentile": 2.2,
                         "percentile_definition": "the percentage of fresh random orderings "
                                                  "whose RATE-Qini is strictly below the "
                                                  "pre-registered ordering's"},
        "preregistered_random_draw": {"rate_qini": -0.00213, "ci_lo": -0.00415, "ci_hi": -0.00012,
                                      "label": "one random ordering (pre-registered); unlucky "
                                               "draw"},
    }


@pytest.fixture
def fixtures(tmp_path):
    mich = tmp_path / "michigan_eval.json"
    cri = tmp_path / "c1_eval.json"
    fixpass = tmp_path / "fixpass.json"
    mich.write_text(json.dumps(_mich()), encoding="utf-8")
    cri.write_text(json.dumps(_criteo()), encoding="utf-8")
    fixpass.write_text(json.dumps(_fixpass()), encoding="utf-8")
    return mich, cri, fixpass


# --------------------------------------------------------------------------------------
# 1. the build moves to docs/assets/
# --------------------------------------------------------------------------------------

def test_assets_dir_is_docs_assets_not_docs_data():
    assert demo.ASSETS_DIR == Path("docs/assets")
    assert not hasattr(demo, "DATA_DIR")


@real_criteo
def test_build_writes_the_bundle_and_jsons_under_the_given_assets_dir(tmp_path, fixtures):
    mich_path, cri_path, fixpass_path = fixtures
    out = tmp_path / "assets"
    got = demo.build(out, mich_path, cri_path, fixpass_path)
    assert (out / demo.BUNDLE).exists()
    for section in demo.SECTIONS:
        assert (out / f"{section}.json").exists()
    assert str(out / demo.BUNDLE).replace("\\", "/") in got["written"]


def test_the_script_tag_points_at_assets_not_data():
    html = Path("docs/index.html").read_text(encoding="utf-8")
    assert 'src="assets/bundle.js"' in html
    assert 'src="data/bundle.js"' not in html


# --------------------------------------------------------------------------------------
# 2. [U] from the paired 20% upper limit; no near_uniform_note
# --------------------------------------------------------------------------------------

@real_criteo
def test_u_bound_comes_from_the_paired_20_percent_upper_limit(fixtures):
    mich_path, cri_path, fixpass_path = fixtures
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    mich = payload["michigan"]
    assert mich["u_bound_per_1000"] == pytest.approx(11.28)
    # not the old, wrongly-unitted source (M1's own CI upper limit x 1,000)
    assert mich["u_bound_per_1000"] != pytest.approx(mich["tests"][0]["ci_hi"] * 1000)
    assert f"{11.28:.2f}" in mich["outcome_wording"]


@real_criteo
def test_u_bound_tracks_the_fixpass_file_not_a_fixed_constant(fixtures):
    """A different paired run must change [U]: it is read, not hard-coded."""
    mich_path, cri_path, fixpass_path = fixtures
    fixpass_path.write_text(json.dumps(_fixpass(u20_ci_hi=40.0)), encoding="utf-8")
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    assert payload["michigan"]["u_bound_per_1000"] == pytest.approx(40.0)


def test_the_unit_note_says_extra_votes_per_1000_at_a_20_percent_budget():
    assert "extra votes per 1,000 people at a 20% budget" in demo.U_UNIT_NOTE


@real_criteo
def test_no_near_uniform_note_key_carrying_a_targeting_gain_number(fixtures):
    mich_path, cri_path, fixpass_path = fixtures
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    assert "near_uniform_note" not in payload["michigan"]
    # the raw pre-registered wordings (including "near_uniform") are still carried, unmodified
    assert "near_uniform" in payload["michigan"]["outcome_wordings"]


# --------------------------------------------------------------------------------------
# 3. a flat random_expected series, and the single draw labelled as one
# --------------------------------------------------------------------------------------

@real_criteo
def test_budget_payload_has_a_flat_random_expected_series(fixtures):
    mich_path, cri_path, fixpass_path = fixtures
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    re_ = payload["budget_curve"]["random_expected"]
    values = {r["per_1000"] for r in re_["by_budget"]}
    assert len(values) == 1, "random targeting's expectation must be flat across budgets"
    assert re_["flat_in_k"] is True
    assert re_["per_1000"] == pytest.approx(84.45)


@real_criteo
def test_the_single_random_draw_is_labelled_pre_registered(fixtures):
    mich_path, cri_path, fixpass_path = fixtures
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    draw_label = payload["budget_curve"]["preregistered_random_draw"]["label"]
    assert "one random ordering (pre-registered)" in draw_label.lower()
    # the existing "random" list in the chart data is the same single draw, relabelled too
    assert "one random ordering (pre-registered)" in demo.LIST_LABELS["random"].lower()


# --------------------------------------------------------------------------------------
# 4. no list with exactly one suppressed cell, on the way out too
# --------------------------------------------------------------------------------------

@real_michigan
def test_the_real_who_picked_table_has_no_single_suppressed_cell():
    """`who_got_picked` drops suppressed bands outright rather than publishing them
    small, so the published table must clear `complementary_ok` directly, not just
    `check_table`'s wider (and here, subsuming) 100-cell floor."""
    mich = json.loads(MICH_EVAL.read_text(encoding="utf-8"))
    df = pd.DataFrame(demo.who_picked_rows(mich))
    totals = {name: int(mich["who_got_picked"]["k_n"]) for name in demo.LIST_ORDER}
    assert publish.complementary_ok(df, totals) == []


def test_complementary_ok_would_catch_a_visible_small_cell():
    """Sanity check on the helper itself: if a band were published small instead of dropped,
    with its list's total also published, `complementary_ok` flags it (the original bug
    this guards against)."""
    df = pd.DataFrame([
        {"list": "likely_voter", "n": 50}, {"list": "likely_voter", "n": 500},
        {"list": "causal_forest", "n": 400}, {"list": "causal_forest", "n": 300},
    ])
    totals = {"likely_voter": 2000, "causal_forest": 2000}
    problems = publish.complementary_ok(df, totals)
    assert any("likely_voter" in p for p in problems)
    assert not any("causal_forest" in p for p in problems)


# --------------------------------------------------------------------------------------
# 5. rule 6 names Michigan as American, not "the trial on this page"
# --------------------------------------------------------------------------------------

def test_rule_six_says_michigan_is_american_not_the_trial_on_this_page():
    rules = demo.labels_payload()["rules"]
    assert any("the Michigan trial is American and neither trial is evidence about Canada"
               in r for r in rules)
    assert not any("the trial on this page is American" in r for r in rules)


# --------------------------------------------------------------------------------------
# 6. the page's copy and layout
#
# These read `docs/index.html` as source text. A Python test cannot run the page's
# JavaScript, so what it can pin is exactly the class of problem a review of the page found: a
# sentence that claims more than the numbers support, a number in the wrong unit, a verdict
# that reads as an error, and a first screen with no answer on it. Anything that depends on
# the rendering needs a check in a real browser, not this file.
# --------------------------------------------------------------------------------------

INDEX = Path("docs/index.html")
real_page = pytest.mark.skipif(not INDEX.exists(), reason="needs docs/index.html")


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


@real_page
def test_the_three_line_verdict_sits_above_the_slider():
    """The answer is on the first screen, before the control that produces it."""
    html = demo._norm(_page())
    verdict = html.index("In two public randomised trials, a targeting model did not beat the "
                         "simple list.")
    assert "Ad trial: the simple rule won." in html
    assert "Voter letter: no clear winner." in html
    assert verdict < html.index('<input type="range"')


@real_page
def test_the_verdict_tags_are_plain_words_with_the_pre_registered_outcome_beside_them():
    """"NULL." reads as an error to a non-technical reader. The pre-registered category is kept,
    in brackets, beside a plain-English tag."""
    html = demo._norm(_page())
    assert "No clear winner" in html
    assert "(pre-registered outcome: null)" in html
    assert "Simple rule won" in html
    assert "(pre-registered outcome: negative)" in html
    # and the tag text is derived from the data, not only written in the markup, so a
    # different outcome cannot leave a stale plain word behind
    assert "PLAIN_OUTCOME" in html


@real_page
def test_the_near_uniform_paragraph_is_gone():
    """"targeting gain worth at most 4.7" set a RATE-Qini area beside
    an ATE, and printed a pre-registered wording the readout rejects."""
    html = _page()
    assert "near_uniform_note" not in html
    assert 'id="near-uniform"' not in html
    assert "rate_qini.causal_forest.ci_hi" not in html
    assert "at most" not in html


@real_page
def test_the_button_labels_are_the_plain_ones():
    html = demo._norm(_page())
    assert "Model's pick" in html
    assert "Usual list (likely voters)" in html
    assert ">Uplift model<" not in html
    assert ">Likely voters<" not in html


@real_page
def test_random_targeting_is_drawn_at_its_expectation_and_the_draw_is_in_a_details_block():
    """One unlucky draw flattered both real lists. The page's random
    series is now the expectation; the pre-registered draw is kept, below the fold."""
    html = _page()
    assert "random_expected" in html
    assert "Random targeting (expected)" in demo.LIST_LABELS["random_expected"]
    assert 'id="random-draw-table"' in html
    before = html.index('id="random-draw-table"')
    opened = html.rfind("<details", 0, before)
    assert opened != -1 and html.rfind("</details>", 0, before) < opened


@real_page
def test_the_opposite_answer_claim_is_gone():
    """Both trials point the same way; Criteo's answer is sharper, not opposite."""
    html = demo._norm(_page())
    assert "opposite answer" not in html
    assert "a sharper version of the same answer" in html


@real_page
def test_the_every_number_claim_is_narrowed_to_trial_results_and_the_exceptions_are_named():
    """The page also shows simulations, a training-half rate and post hoc lines."""
    html = demo._norm(_page())
    assert "Every number on this page comes from a pre-registered analysis" not in html
    assert "Every trial result on this page" in html
    for exception in ("design-cost", "post hoc", "game"):
        assert exception in html


@real_page
def test_mailing_is_not_described_as_receipt():
    """The trial is intention-to-treat on mailing; receipt was never measured."""
    html = demo._norm(_page())
    assert "Everyone mailed in Michigan received the letter" not in html
    assert "receipt was not measured" in html


@real_page
def test_only_the_michigan_trial_is_called_american():
    """Criteo is a French company and the panel's geography is not stated."""
    html = demo._norm(_page())
    assert "the trials on this page are American" not in html
    assert "the Michigan trial is American and neither trial is evidence about Canada" in html


@real_page
def test_who_got_picked_describes_shares_with_no_causal_clause():
    """"the ones a letter has the most room to move" is the claim M1 tested and
    M1 is a null."""
    html = demo._norm(_page())
    assert "most room to move" not in html
    assert "genuinely uncertain" not in html


@real_page
def test_no_s6a_prediction_claim_in_the_page_copy():
    """"what simulation S6a predicted" appears only inside the quoted
    pre-registered wording, which the page injects from the data, never in its own copy."""
    assert "S6a" not in _page()


@real_page
def test_the_licensed_claim_is_quoted_verbatim():
    """The correction beside the quoted wording is the agreed sentence, not a paraphrase."""
    from upl import report
    assert demo._norm(report.LICENSED_CLAIM) in demo._norm(_page())


@real_page
def test_the_dilution_figure_carries_no_interval_and_says_what_it_assumes():
    """A bootstrap CI on roughly 1/p^2 makes arithmetic look measured."""
    html = demo._norm(_page())
    assert "dilution_ci_lo" not in html
    assert "dilution_ci_hi" not in html
    assert "about 770" in html
    assert "1 over the exposure rate squared" in html


@real_page
def test_peeking_is_presented_as_a_known_result_reproduced_as_a_check():
    """Textbook identities are not presented as findings."""
    html = demo._norm(_page())
    assert "known result" in html
    assert "This is not a parable, it is a measured number." not in html


@real_page
def test_the_technical_tables_and_the_rules_sit_in_details_blocks():
    """Kept on the page (the privacy rigour is the point) but off the first scroll."""
    html = _page()
    for marker in ('id="tests-table"', 'id="rules"', 'id="never-claimed"'):
        before = html.index(marker)
        opened = html.rfind("<details", 0, before)
        assert opened != -1, marker
        assert html.rfind("</details>", 0, before) < opened, marker


@real_page
def test_the_page_has_no_em_dashes():
    """House style for the page text: no em dashes."""
    html = _page()
    assert "&mdash;" not in html
    assert "—" not in html


# --------------------------------------------------------------------------------------
# 7. the two bugs a check of the page in a browser found (2026-08-03)
#
# The page was opened in Chromium for the first time on 2026-08-03 and every control was
# exercised. Two things were wrong, and neither was the kind of thing a static read finds:
# a counter that disagreed with the sentence beside it, and public text carrying an internal
# reference that had travelled all the way from a results/ file into the page.
# --------------------------------------------------------------------------------------

def test_the_game_tally_counts_called_winners_not_every_early_stop():
    """Browser bug 1: after stopping early at p = 0.917 the reveal said "You stopped on
    day 2 without calling a winner. Good." while the tally above it said "called a winner in
    2". The tally incremented on `stoppedEarly`; it must increment on `called`, which is the
    quantity the sentence names (and, since every game here is an A/A test, is also the number
    of false winners)."""
    html = demo._norm(_page())
    assert "if (called) tally.called += 1;" in html
    assert "if (stoppedEarly) tally.called += 1;" not in html
    # one counter for one printed quantity: the old second counter is gone, so the two cannot
    # drift apart again
    assert "falseWins" not in html


def test_scrub_internal_refs_removes_a_decision_id_and_an_internal_pointer():
    """Browser bug 2, at the unit: the two forms that actually leaked."""
    assert demo.scrub_internal_refs(
        "all per person (P5). Ranking households is allowed, if cheap; it is not computed "
        "here (see this task's decisions).") == (
        "all per person. Ranking households is allowed, if cheap; it is not computed here.")


def test_scrub_internal_refs_leaves_ordinary_text_alone():
    """It must not eat a pre-registered test label: Criteo's own tests are named P1 to P12 and
    Michigan's M1 to M3, and those are public names, not internal references."""
    for text in ("P5 beats random targeting decisively.",
                 "M1 is the headline test.",
                 "The letter was mailed, not received."):
        assert demo.scrub_internal_refs(text) == text


@real_criteo
def test_internal_references_never_reach_the_michigan_payload(fixtures):
    """Browser bug 2: `(P5)` is an internal decision id and `this task` is pipeline
    wording; both came from the caveat text in `results/michigan/michigan_eval.json` and were
    shown on the page under "Caveats carried forward"."""
    mich_path, cri_path, fixpass_path = fixtures
    dirty = _mich()
    dirty["caveats"] = [
        "The split, the bootstrap and the ranking are all per person (P5). Ranking households "
        "is allowed by the addendum as a labelled secondary, if cheap; it is not computed here "
        "(see this task's decisions).",
        "The cross-fit does not group by household.",
    ]
    dirty["never_claimed"] = ["that the trial measured backlash (P5)"]
    mich_path.write_text(json.dumps(dirty), encoding="utf-8")
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)

    assert payload["michigan"]["caveats"] == [
        "The split, the bootstrap and the ranking are all per person. Ranking households is "
        "allowed by the addendum as a labelled secondary, if cheap; it is not computed here.",
        "The cross-fit does not group by household.",
    ]
    assert payload["michigan"]["never_claimed"] == ["that the trial measured backlash"]


@real_criteo
def test_check_fails_on_an_internal_reference_in_a_published_section(tmp_path, fixtures):
    """The scrub handles the two known forms; this is the backstop for a third. A results/
    file that grows a new internal reference must fail `upl.demo check` rather than reach the
    page, which is how this bug would be caught next time without a browser."""
    mich_path, cri_path, fixpass_path = fixtures
    dirty = _mich()
    dirty["caveats"] = ["The household secondary is written up in task T14's decisions."]
    mich_path.write_text(json.dumps(dirty), encoding="utf-8")
    assets = tmp_path / "assets"
    demo.build(assets, mich_path, cri_path, fixpass_path)

    problems = demo.check(assets, Path("docs/index.html"), mich_path, cri_path, fixpass_path)
    assert any("internal reference" in p and "task T14" in p for p in problems)


@real_michigan
def test_the_built_michigan_payload_on_disk_carries_no_internal_reference():
    """The regression the browser actually showed, on the file the page loads."""
    built = Path("docs/assets/michigan.json")
    if not built.exists():
        pytest.skip("needs `python -m upl.demo build`")
    text = built.read_text(encoding="utf-8")
    assert "(P5)" not in text
    assert "this task" not in text
