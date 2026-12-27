"""Tests for upl.demo (the demo page).

Two things are worth testing here, and they are not the chart drawing.

1. **The publishing guard still bites on the way out.** The page is the one artefact that is
   meant to leave the machine, so a table with a cell under 100 or an identifying column must
   fail the build, not merely fail a review.
2. **`check` actually fails.** A checker that passes on a broken page is worse than no checker,
   so every branch of it is given something broken to find: a forbidden word in my own voice,
   a missing honesty label, the Canada line hoisted above Michigan, a `data-val` binding that
   points nowhere, a stale `docs/assets` file and a drifted `bundle.js`.

The real `results/` files are used where they exist (so the published page is pinned by a test);
everything else runs on synthetic fixtures.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from upl import demo, publish

MICH_EVAL = Path("results/michigan/michigan_eval.json")
CRITEO_EVAL = Path("results/c1_eval.json")
INDEX = Path("docs/index.html")

real_michigan = pytest.mark.skipif(not MICH_EVAL.exists(), reason="needs the Michigan evaluation results")
real_criteo = pytest.mark.skipif(not CRITEO_EVAL.exists(), reason="needs the Criteo evaluation results")
real_page = pytest.mark.skipif(not INDEX.exists(), reason="needs docs/index.html")


# --------------------------------------------------------------------------------------
# synthetic fixtures, shaped like upl.mich / upl.c1 output
# --------------------------------------------------------------------------------------

def _mich(n=500, share=0.25):
    def picked(trait, bands):
        out = []
        for lst in ("population", "causal_forest", "likely_voter", "random"):
            for band in bands:
                out.append({"trait": trait, "band": band, "list": lst, "n": n,
                            "share": share})
        return out

    def test_row(tid, estimate, significant=False):
        se = 0.0014
        return {"id": tid, "estimate": estimate, "se": se, "z": estimate / se,
                "p_raw": 0.13, "p_holm": 0.26, "ci_lo": estimate - 1.96 * se,
                "ci_hi": estimate + 1.96 * se, "significant_holm": significant,
                "family_size": 3}

    curve = []
    for k in range(5, 55, 5):
        for name, short in (("causal_forest", "cf"), ("likely_voter", "likely"),
                            ("random", "random")):
            curve.append({"k": k / 100, "k_pct": k, "list": name, "short": short,
                          "per_1000": 100.0, "ci_lo": 80.0, "ci_hi": 120.0, "se": 10.0,
                          "sensitivity_se_blocks": 10.0})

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
            "k": 0.2, "k_n": 22945, "n_rows": 114725,
            "tables": {
                "vote_history": picked("vote_history", ["0", "1", "2", "3", "4", "5"]),
                "age_band": picked("age_band", ["18-29", "30-44", "45-64", "65+"]),
                "hh_size": picked("hh_size", ["1", "2", "3+"]),
            },
            "suppressed_cells": 1, "min_cell": 100,
            "published_share_covered": {},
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
    def row(pid, estimate, significant=True):
        se = 7e-5
        return {"id": pid, "estimate": estimate, "se": se, "z": estimate / se,
                "p_raw": 1e-40, "p_holm": 1e-39 if significant else 1.0,
                "ci_lo": estimate - 1.96 * se, "ci_hi": estimate + 1.96 * se,
                "significant_holm": significant, "family_size": 9}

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


def _fixpass():
    paired = []
    for k in range(5, 55, 5):
        paired.append({"k": k / 100, "k_pct": k, "comparison": "causal_forest_minus_likely_voter",
                       "per_1000": -8.0, "ci_lo": -29.4, "ci_hi": 11.28, "se": 10.4})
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
# 1. the publishing guard
# --------------------------------------------------------------------------------------

@real_criteo
def test_build_payload_rejects_a_cell_under_the_minimum(tmp_path, fixtures):
    """A 'who got picked' band with 99 people must stop the build, not reach docs/."""
    mich_path, cri_path, fixpass_path = fixtures
    bad = _mich()
    bad["who_got_picked"]["tables"]["hh_size"][0]["n"] = 99
    mich_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(publish.PublishError):
        demo.build_payload(mich_path, cri_path, fixpass_path)


@real_criteo
def test_build_payload_rejects_an_identifying_column(tmp_path, fixtures, monkeypatch):
    """If a future table carried hh_id, check_table must refuse it."""
    mich_path, cri_path, fixpass_path = fixtures
    real_rows = demo.who_picked_rows

    def with_hh_id(mich):
        rows = real_rows(mich)
        for r in rows:
            r["hh_id"] = 1
        return rows

    monkeypatch.setattr(demo, "who_picked_rows", with_hh_id)
    with pytest.raises(publish.PublishError):
        demo.build_payload(mich_path, cri_path, fixpass_path)


@real_criteo
def test_payload_is_plain_json_types(fixtures):
    """json.dumps must not meet a numpy scalar: everything is built as native Python."""
    mich_path, cri_path, fixpass_path = fixtures
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    json.dumps(payload)  # raises TypeError on a numpy type


@real_criteo
def test_the_u_bound_is_filled_from_the_result(fixtures):
    """§7's wording is quoted; only the bracket is filled, from the post hoc paired 20% upper
    limit, not from M1's own CI (the earlier source, in the wrong unit)."""
    mich_path, cri_path, fixpass_path = fixtures
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    mich = payload["michigan"]
    assert "[U]" not in mich["outcome_wording"]
    assert mich["outcome"] == "null"
    expected = next(r["ci_hi"] for r in _fixpass()["paired"] if r["k_pct"] == 20)
    assert mich["u_bound_per_1000"] == pytest.approx(expected)
    assert mich["u_bound_per_1000"] != pytest.approx(mich["tests"][0]["ci_hi"] * 1000)
    assert f"{expected:.2f}" in mich["outcome_wording"]


@real_criteo
def test_budget_curve_keeps_every_pre_registered_budget(fixtures):
    """Addendum §9 rule 2: the whole curve is reported, not the best k."""
    mich_path, cri_path, fixpass_path = fixtures
    payload, _ = demo.build_payload(mich_path, cri_path, fixpass_path)
    ks = sorted({r["k_pct"] for r in payload["budget_curve"]["rows"]})
    assert ks == list(range(5, 55, 5))
    lists = {r["list"] for r in payload["budget_curve"]["rows"]}
    assert lists == {"causal_forest", "likely_voter", "random"}


# --------------------------------------------------------------------------------------
# 2. check() has to fail
# --------------------------------------------------------------------------------------

@pytest.fixture
def built(tmp_path):
    """The real page's data, built into a temporary directory."""
    if not (MICH_EVAL.exists() and CRITEO_EVAL.exists() and INDEX.exists()):
        pytest.skip("needs the real results/ files and docs/index.html")
    out = tmp_path / "data"
    demo.build(out)
    return out


@real_michigan
@real_criteo
@real_page
def test_the_published_page_passes(built):
    assert demo.check(built, INDEX) == []


@real_michigan
@real_criteo
@real_page
def test_a_forbidden_word_in_my_own_voice_fails(built, tmp_path):
    page = tmp_path / "index.html"
    page.write_text(INDEX.read_text(encoding="utf-8").replace(
        "</footer>", "<p>The letter was a shaming exercise.</p></footer>"), encoding="utf-8")
    problems = demo.check(built, page)
    assert any("forbidden word" in p for p in problems), problems


@real_michigan
@real_criteo
@real_page
def test_the_same_word_inside_a_direct_quote_is_allowed(built, tmp_path):
    page = tmp_path / "index.html"
    page.write_text(INDEX.read_text(encoding="utf-8").replace(
        "</footer>",
        "<blockquote data-direct-quote=\"x\">...shame...</blockquote></footer>"),
        encoding="utf-8")
    assert demo.check(built, page) == []


@real_michigan
@real_criteo
@real_page
def test_a_missing_label_fails(built, tmp_path):
    page = tmp_path / "index.html"
    page.write_text(INDEX.read_text(encoding="utf-8").replace(
        "One primary election, Michigan, August 2006.", ""), encoding="utf-8")
    problems = demo.check(built, page)
    assert any("Michigan election label" in p for p in problems), problems


@real_michigan
@real_criteo
@real_page
def test_a_missing_publishing_rule_fails(built, tmp_path):
    page = tmp_path / "index.html"
    html = INDEX.read_text(encoding="utf-8")
    html = html.replace("No linkage and no re-identification. Nothing here was joined", "x")
    page.write_text(html, encoding="utf-8")
    problems = demo.check(built, page)
    assert any("publishing rule 3" in p for p in problems), problems


@real_michigan
@real_criteo
@real_page
def test_canada_before_michigan_fails(built, tmp_path):
    page = tmp_path / "index.html"
    page.write_text("<p>Canada Learning Bond</p>" + INDEX.read_text(encoding="utf-8"),
                    encoding="utf-8")
    problems = demo.check(built, page)
    assert any("Canada Learning Bond is named before Michigan" in p for p in problems), problems


@real_michigan
@real_criteo
@real_page
def test_a_binding_that_points_nowhere_fails(built, tmp_path):
    page = tmp_path / "index.html"
    page.write_text(INDEX.read_text(encoding="utf-8").replace(
        "</footer>", "<span data-val=\"michigan.not_a_field\"></span></footer>"),
        encoding="utf-8")
    problems = demo.check(built, page)
    assert any("not in the data bundle" in p for p in problems), problems


@real_michigan
@real_criteo
@real_page
def test_stale_data_fails(built):
    path = built / "michigan.json"
    blob = json.loads(path.read_text(encoding="utf-8"))
    blob["ate_pp"] = 99.0
    path.write_text(json.dumps(blob), encoding="utf-8")
    problems = demo.check(built, INDEX)
    assert any("stale against results/" in p for p in problems), problems


@real_michigan
@real_criteo
@real_page
def test_a_drifted_bundle_fails(built):
    bundle = built / demo.BUNDLE
    text = bundle.read_text(encoding="utf-8").replace("\"n_test\": 114725",
                                                      "\"n_test\": 999999")
    bundle.write_text(text, encoding="utf-8")
    problems = demo.check(built, INDEX)
    assert any("differs from" in p for p in problems), problems


@real_michigan
@real_criteo
@real_page
def test_missing_files_are_reported_not_raised(tmp_path):
    problems = demo.check(tmp_path, INDEX)
    assert problems and all("missing" in p for p in problems)


# --------------------------------------------------------------------------------------
# 3. the page itself
# --------------------------------------------------------------------------------------

@real_page
def test_every_element_the_script_addresses_exists():
    """The one class of page bug a Python test can catch: a typo'd element id."""
    html = INDEX.read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    wanted = set(re.findall(r'getElementById\("([^"]+)"\)', html))
    wanted |= {m for m in re.findall(r'querySelector\("#([A-Za-z0-9_-]+)', html)}
    assert wanted <= ids, sorted(wanted - ids)


@real_page
def test_the_page_loads_its_data_with_a_script_tag_not_a_fetch():
    """file:// pages cannot fetch a local JSON file; the page must not try."""
    html = INDEX.read_text(encoding="utf-8")
    assert 'src="assets/bundle.js"' in html
    assert "fetch(" not in html
    assert "http://" not in html and "https://" not in html.replace(
        "http://www.w3.org", "")  # no external CDN, no network at all


@real_page
def test_canada_is_named_exactly_once_and_after_michigan():
    """Publishing rule 6, checked on the page as written: the phrase is allowed to straddle a
    source line break, which is exactly how a positional check can be fooled."""
    html = demo._norm(INDEX.read_text(encoding="utf-8"))
    canada = [m.start() for m in demo.CANADA_RE.finditer(html)]
    assert len(canada) == 1, canada
    assert canada[0] > html.index("Michigan")


@real_page
def test_the_rules_on_the_page_are_the_rules_in_the_module():
    html = demo._norm(INDEX.read_text(encoding="utf-8"))
    for rule in demo.RULES_PLAIN:
        assert demo._norm(rule) in html


@real_michigan
def test_the_mailer_is_quoted_not_characterised():
    """Publishing rule 4: the quote is the mailer's own words, and the page marks it as one."""
    html = INDEX.read_text(encoding="utf-8")
    assert 'data-direct-quote="neighbors-mailer"' in html
    assert "WHAT IF YOUR NEIGHBORS KNEW WHETHER YOU VOTED?" in demo.MAILER_QUOTE
    assert not demo.FORBIDDEN_WORD_RE.search(demo.MAILER_QUOTE)


@real_michigan
@real_criteo
def test_who_picked_rows_are_a_publishable_table():
    mich = json.loads(MICH_EVAL.read_text(encoding="utf-8"))
    df = pd.DataFrame(demo.who_picked_rows(mich))
    publish.check_table(df)
    assert df["n"].min() >= publish.MIN_CELL
    assert not {"hh_id", "cluster", "yob", "id"} & set(df.columns)


def test_obf_bounds_are_read_from_the_published_file(tmp_path):
    good = tmp_path / "design_costs.md"
    good.write_text("O'Brien-Fleming boundary at K=3 (Z-scale):\n3.47, 2.45, 2.00.\n",
                    encoding="utf-8")
    assert demo._obf_bounds_from_results(good) == [3.47, 2.45, 2.0]

    short = tmp_path / "short.md"
    short.write_text("O'Brien-Fleming boundary at K=5 (Z-scale):\n3.47, 2.45.\n",
                     encoding="utf-8")
    with pytest.raises(demo.BuildError):
        demo._obf_bounds_from_results(short)

    with pytest.raises(demo.BuildError):
        demo._obf_bounds_from_results(tmp_path / "nope.md")
