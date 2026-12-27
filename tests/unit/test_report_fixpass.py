"""Tests for the post hoc re-render of the Criteo readout (upl.report).

These pin the things the re-render changed, all on synthetic inputs under tmp_path so nothing
here depends on a live run:

* the pre-registered NEGATIVE wording is published verbatim, inside a block that says it is the
  pre-registered wording, and is followed by the licensed claim that corrects it;
* the four sentences the review showed were unsupported are gone;
* the causal forest carries its real label;
* Departures lists real departures, not "None";
* every post hoc number sits in a section marked "post hoc" and carries a ledger run id;
* a missing post hoc result file degrades to "not run" instead of raising.
"""
import json
import re
from pathlib import Path

import pytest

from upl import report

FORBIDDEN_PHRASES = (
    "the three agree",
    "the direction the simulation validated",
    "is not triggered",
)


# --------------------------------------------------------------------------------------
# synthetic inputs
# --------------------------------------------------------------------------------------

def _row(pid, estimate, se=1e-4, significant=True):
    half = 1.96 * se
    return {
        "id": pid, "metric": report.P_METRIC[pid], "estimate": estimate, "se": se,
        "z": estimate / se, "p_raw": 1e-20 if significant else 0.5,
        "p_holm": 1e-19 if significant else 1.0,
        "ci_lo": estimate - half, "ci_hi": estimate + half,
        "significant_holm": significant, "family_size": 9,
    }


def _rate(value, se=7e-5):
    return {"rate_qini": value, "se": se, "ci_lo": value - 1.96 * se,
            "ci_hi": value + 1.96 * se}


def _p11_block(cf, exposure, se=1.0):
    def v(name, value):
        return {"ranker": name, "per_1000": value, "se": se,
                "ci_lo": value - 1.96 * se, "ci_hi": value + 1.96 * se}
    return {"frac": 0.1, "unit": "extra visits per 1,000 targeted",
            "values": {"cf": v("causal_forest", cf), "exposure": v("exposure", exposure),
                       "diff": v("causal_forest - exposure", cf - exposure)}}


def _eval_res():
    """A full evaluation result shaped like upl.c1.evaluate's output, with a decisive
    negative headline (the real Criteo case)."""
    family = [_row(f"p{i}", -0.001) for i in (1, 2, 3)]
    family += [_row(f"p{i}", +0.002) for i in (4, 5, 6)]
    family += [_row(f"p{i}", -0.001) for i in (7, 8, 9)]
    rate = {"causal_forest": _rate(0.0020), "t_learner": _rate(0.0023),
            "class_transform": _rate(0.0021), "exposure": _rate(0.0031),
            "response": _rate(0.0030), "random": _rate(0.00007)}
    shifts = [{"id": f"p{i}", "shift": 3.0e-06, "se": 2.5e-06, "ci_lo": -7.0e-06,
               "ci_hi": 9.4e-06, "immaterial": True} for i in range(1, 10)]
    return {
        "n_rows": 200000, "n_clusters": 180000,
        "scores_path": "data/processed/c1_scores.parquet",
        "ate_logistic": 0.0075, "ate_const": 0.0074,
        "rate_qini": rate,
        "holm_family": family,
        "p10": {"margin": 1.77e-04, "margin_source": "25% of the smallest point difference",
                "ci_level": 0.9, "shifts": shifts, "immaterial": True,
                "verdict": "immaterial"},
        # the real P11 numbers, so the "46.1 (95% CI 43.9 to 48.3)" line is pinned literally
        "p11": {"uplift10": _p11_block(46.13543303679072, 55.19670512853838,
                                       se=1.1291450050391605),
                "uplift30": _p11_block(19.755993059118982, 23.56738039230086, se=0.45436683)},
        "p12_dedup": {
            "n_rows": 180000, "n_clusters": 180000,
            "scores_path": "data/processed/c1_scores_dedup.parquet",
            "ate_logistic": 0.0084,
            "holm_family": [dict(r) for r in family],
        },
        "B": 500, "seed": 20261222, "rate_method": "qini", "alpha": 0.05,
        "holm_family_size": 9, "seconds": 3600.0,
        "s6b_limitation_applies": False,
    }


def _fx_payloads():
    """Synthetic stand-ins for the four post hoc result files."""
    def delta(estimate, se):
        return {"estimate": estimate, "se": se, "z": estimate / se,
                "ci_lo": estimate - 1.96 * se, "ci_hi": estimate + 1.96 * se}

    crossfit = {
        "label": "post hoc", "B": 200,
        "raw_difference": {"estimate": 0.0104, "se": 2.07e-04, "se_cluster": 2.23e-04},
        "arms": {
            scheme: {
                "ate_aipw": ate, "mu1_treated": 0.0485, "mu1_control": 0.0444,
                "mu0_treated": 0.0408, "mu0_control": 0.0381,
                "raw_minus_ate": 0.0029, "raw_minus_ate_in_se": 14.2,
            }
            for scheme, ate in (("kf", 0.0075), ("gkf", 0.0075))
        },
        "gkf_minus_kf": {"p1": delta(-7.2e-07, 4.2e-06)},
    }
    propensity = {
        "label": "post hoc", "B": 200, "folds": 2, "clip": [0.01, 0.99],
        "propensity": {
            "logistic": {"auc": 0.509, "e_min": 0.8459, "e_max": 0.8754,
                         "top_decile_treated_share": 0.8669, "rest_treated_share": 0.8481},
            "flexps": {"auc": 0.5101, "e_min": 0.4787, "e_max": 0.9935,
                       "top_decile_treated_share": 0.8689, "rest_treated_share": 0.8479},
        },
        "estimators": {
            "logistic": {"ipw_ate": 0.0090, "ipw_ate_hajek": 0.0088, "aipw_ate": 0.0075},
            "flexps": {"ipw_ate": 0.0075, "ipw_ate_hajek": 0.0075, "aipw_ate": 0.0076},
        },
        "arms": {"flexps": {"delta_exp": {"p1": delta(-0.00108, 7.3e-05)}}},
        "flexps_minus_logistic": {"p1": delta(-9.9e-06, 7.0e-06)},
    }
    refit = {
        "label": "post hoc", "n_seeds": 5, "sample_rows": 1000000,
        "seeds": [20261301, 20261302, 20261303, 20261304, 20261305],
        "reference": {"p1": -0.001068},
        "spread": {
            "p1": {"mean": -0.00105, "sd": 5.3e-05, "min": -0.00114, "max": -0.00101},
            "rho_cf": {"mean": 0.265, "sd": 0.004, "min": 0.259, "max": 0.269},
            "rate_qini": {
                name: {"mean": m, "sd": 5e-05, "min": m - 1e-04, "max": m + 1e-04}
                for name, m in (("causal_forest", 0.00204), ("t_learner", 0.00232),
                                ("class_transform", 0.00210), ("exposure", 0.00309))
            },
        },
    }
    centred = {
        "label": "post hoc", "B": 200, "cv": 5, "n_estimators": 100,
        "sample_rows": 1000000, "seed": 20261222,
        "rate_qini": {"centred": 0.002203, "prereg": 0.002028, "exposure": 0.003096},
        "delta_exp": {"p1": delta(-0.000892, 7.1e-05)},
        "centred_minus_prereg": {"p1": delta(0.000176, 6.8e-05)},
        "rho_vs_prereg": 0.612,
    }
    return {"crossfit": crossfit, "propensity": propensity, "refit": refit,
            "centred": centred}


def _write_fx(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    for key, payload in _fx_payloads().items():
        (base / report.FX_FILES[key]).write_text(json.dumps(payload), encoding="utf-8")
    return base


class _Ledger(dict):
    """A stand-in for results/experiments.csv that hands out a run id for any metric and
    remembers which metrics the report asked for."""

    def __missing__(self, key):
        value = f"r{200 + len(self)}"
        self[key] = value
        return value

    def get(self, key, default=None):
        return self[key]

    def __contains__(self, key):
        return True


def _render(tmp_path, fx_base=None, res=None, ids=None):
    res = res or _eval_res()
    cat = report.criteo_category(res)
    fx = report.load_fx(fx_base if fx_base is not None else _write_fx(tmp_path / "results"))
    return report.write_report(res, cat, ids if ids is not None else _Ledger(), "rTEST",
                               out=tmp_path / "criteo_readout.md", fx=fx)


# --------------------------------------------------------------------------------------
# the pre-registered wording, and the correction that follows it
# --------------------------------------------------------------------------------------

def test_the_negative_wording_is_published_verbatim_inside_a_marked_block(tmp_path):
    text = _render(tmp_path)
    wording = report.CATEGORY_WORDING["negative"]
    assert wording in text

    # the quote is a markdown block quote, and the lines just above it say it is the
    # pre-registered wording
    lines = text.splitlines()
    quoted = [i for i, line in enumerate(lines) if line.startswith("> ") and wording in line]
    assert quoted, "the wording must be published as a block quote, not paraphrased"
    i = quoted[0]
    preamble = "\n".join(lines[max(0, i - 4):i]).lower()
    assert "pre-registered wording" in preamble
    assert "verbatim" in preamble


def test_the_licensed_claim_follows_the_quoted_wording(tmp_path):
    text = _render(tmp_path)
    wording = report.CATEGORY_WORDING["negative"]
    assert report.LICENSED_CLAIM in text
    assert text.index(report.LICENSED_CLAIM) > text.index(wording)
    # and it is the post hoc claim, not another restatement of S6a
    assert "cannot tell us whether such variation exists" in report.LICENSED_CLAIM


def test_the_unsupported_sentences_are_gone(tmp_path):
    text = _render(tmp_path).lower()
    for phrase in FORBIDDEN_PHRASES:
        assert phrase not in text, f"{phrase!r} must not appear anywhere in the readout"


def test_the_pre_registration_section_6a_sentence_is_named_as_wrong(tmp_path):
    text = _render(tmp_path)
    assert "A negative or null Δ_exp is unaffected" in text
    after = text.split("A negative or null Δ_exp is unaffected", 1)[1][:600].lower()
    assert "wrong" in after


# --------------------------------------------------------------------------------------
# the forest's real label
# --------------------------------------------------------------------------------------

def test_the_forest_is_labelled_without_grfs_local_centering(tmp_path):
    text = _render(tmp_path)
    assert report.FOREST_LABEL == ("econml CausalForest at library defaults, without grf's "
                                   "local centering")
    assert report.FOREST_LABEL in text


def test_the_centred_variant_is_reported_beside_it(tmp_path):
    text = _render(tmp_path)
    assert "CausalForestDML" in text
    assert "+0.002203" in text or "0.002203" in text


# --------------------------------------------------------------------------------------
# what the CI covers
# --------------------------------------------------------------------------------------

def test_every_confidence_interval_section_says_it_conditions_on_one_fitted_model(tmp_path):
    text = _render(tmp_path)
    assert text.count("conditional on one fitted model") >= 4


def test_the_refit_spread_is_reported(tmp_path):
    text = _render(tmp_path)
    assert "5 fresh" in text or "five fresh" in text.lower()
    assert "20261301" in text


# --------------------------------------------------------------------------------------
# the ATE gap, with both sensitivities and the dedup arm
# --------------------------------------------------------------------------------------

def test_the_aipw_versus_raw_gap_is_reported_with_both_sensitivities(tmp_path):
    text = _render(tmp_path)
    assert "+0.010430" in text or "0.0104" in text
    assert "GroupKFold" in text
    assert "LightGBM" in text  # the flexible propensity
    assert "+0.008380" in text or "0.0084" in text  # the dedup ATE


def test_the_pooling_cause_is_only_offered_as_unverified(tmp_path):
    text = _render(tmp_path)
    low = text.lower()
    assert "pooling" in low
    window_start = low.index("different treatment ratios")
    window = low[window_start - 400:window_start + 400]
    assert "not verified" in window or "unverified" in window


# --------------------------------------------------------------------------------------
# the P10 margin sentence
# --------------------------------------------------------------------------------------

def test_the_p10_margin_sentence_uses_the_largest_ci_endpoint(tmp_path):
    text = _render(tmp_path)
    assert "9.4e-06" in text
    assert "about 5% of the margin" in text
    assert "8e-06 against a margin" not in text


# --------------------------------------------------------------------------------------
# Departures
# --------------------------------------------------------------------------------------

def test_departures_lists_the_fix_pass_items_and_not_none(tmp_path):
    text = _render(tmp_path)
    heading = re.search(r"^## \d+\. Departures from the pre-registration$", text,
                        flags=re.MULTILINE)
    assert heading, "the Departures section must keep its pre-registered heading"
    head = text[heading.end():][:4000]
    assert "**None.**" not in head
    low = head.lower()
    for needle in ("precedence", "post hoc", "§6a", "after unblinding"):
        assert needle.lower() in low, needle


# --------------------------------------------------------------------------------------
# labelling and citation of every post hoc number
# --------------------------------------------------------------------------------------

def _fx_sections(text):
    """The report's post hoc sections, split on '## ' headings."""
    chunks = re.split(r"\n(?=## )", text)
    return [c for c in chunks if "post hoc" in c.split("\n", 1)[0]]


def test_every_post_hoc_section_is_labelled_and_every_row_cites_a_run_id(tmp_path):
    text = _render(tmp_path)
    sections = _fx_sections(text)
    assert len(sections) >= 4, "one labelled section per post hoc run"
    for section in sections:
        assert "post hoc" in section
        for line in section.splitlines():
            if not line.startswith("|") or set(line) <= set("|- "):
                continue
            if line.lstrip("| ").startswith(("variant", "estimator", "fold scheme",
                                             "comparison", "quantity", "ranker")):
                continue  # header row
            assert re.search(r"\br\d{3,4}\b", line), line


def test_no_cited_number_is_left_unresolved(tmp_path):
    text = _render(tmp_path)
    assert "not logged" not in text


def test_fx_cited_metrics_lists_exactly_the_post_hoc_metrics_the_report_cites(tmp_path):
    """The constant lists the post hoc metrics a run-id check reads, so it must match
    what the renderer actually looks up."""
    ledger = _Ledger()
    _render(tmp_path, ids=ledger)
    asked = {m for m in ledger if m.startswith("fx_")}
    assert asked == set(report.FX_CITED_METRICS)


# --------------------------------------------------------------------------------------
# a missing post hoc file
# --------------------------------------------------------------------------------------

def test_a_missing_post_hoc_file_renders_as_not_run(tmp_path):
    base = _write_fx(tmp_path / "results")
    (base / report.FX_FILES["centred"]).unlink()
    text = _render(tmp_path, fx_base=base)
    assert "not run" in text
    assert "CausalForestDML" in text  # the section still explains what was not run


def test_all_post_hoc_files_missing_still_renders(tmp_path):
    empty = tmp_path / "nothing"
    empty.mkdir()
    text = _render(tmp_path, fx_base=empty)
    assert text.count("not run") >= 4
    assert report.CATEGORY_WORDING["negative"] in text


def test_load_fx_returns_none_for_each_absent_file(tmp_path):
    got = report.load_fx(tmp_path)
    assert set(got) == set(report.FX_FILES)
    assert all(v is None for v in got.values())


# --------------------------------------------------------------------------------------
# HM: the "46.1 ± 2.2" bullet
# --------------------------------------------------------------------------------------

def test_the_headline_bullet_prints_a_confidence_interval_not_plus_minus(tmp_path):
    text = _render(tmp_path)
    assert " ± " not in text
    assert "95% CI 43.9 to 48.3" in text


# --------------------------------------------------------------------------------------
# the two minor disclosures
# --------------------------------------------------------------------------------------

def test_the_cluster_bootstrap_is_disclosed_as_effectively_iid(tmp_path):
    text = _render(tmp_path)
    low = text.lower()
    assert "singleton" in low
    assert "2.23e-04" in text or "clustered" in low


def test_the_holm_paragraph_is_short(tmp_path):
    """Holm is pre-registered and stays, but it no longer takes a page."""
    text = _render(tmp_path)
    body = text.split("## 3. P1-P9", 1)[1].split("## 4.", 1)[0]
    holm_lines = [ln for ln in body.splitlines()
                  if "holm" in ln.lower() and not ln.startswith("|")]
    assert holm_lines, "Holm is pre-registered and must still be reported"
    assert sum(len(ln) for ln in holm_lines) < 700


# --------------------------------------------------------------------------------------
# the publishing guard still passes on the rendered text
# --------------------------------------------------------------------------------------

def test_the_rendered_readout_passes_the_publish_scan(tmp_path):
    from upl import publish

    out = tmp_path / "criteo_readout.md"
    _render(tmp_path)
    assert publish.scan_text(out.read_text(encoding="utf-8"), str(out)) == []


@pytest.mark.parametrize("missing", sorted(_fx_payloads()))
def test_each_post_hoc_file_can_be_absent_on_its_own(tmp_path, missing):
    base = _write_fx(tmp_path / "results")
    (base / report.FX_FILES[missing]).unlink()
    text = _render(tmp_path, fx_base=base)
    assert "not run" in text
