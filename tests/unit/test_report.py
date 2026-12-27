"""Tests for upl.report (the Criteo readout).

The point of these is the outcome rule: pre-registration §2's four categories must be selected
mechanically from the numbers, so that the readout cannot be written to taste. Every branch is
exercised on a synthetic result, and the rule is then run against the real
`results/c1_eval.json` so the published category is pinned by a test too.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from upl import report

EVAL_JSON = Path("results/c1_eval.json")


def _test_row(pid, estimate, se=1e-4, significant=True):
    half = 1.96 * se
    return {
        "id": pid, "metric": report.P_METRIC[pid], "estimate": estimate, "se": se,
        "z": estimate / se, "p_raw": 1e-20 if significant else 0.5,
        "p_holm": 1e-19 if significant else 1.0,
        "ci_lo": estimate - half, "ci_hi": estimate + half,
        "significant_holm": significant, "family_size": 9,
    }


def _res(delta_exp=-0.001, significant=True, beats_random=True, p10_verdict="immaterial"):
    """A minimal evaluation result shaped like upl.c1.evaluate's output."""
    family = [
        _test_row("p1", delta_exp, significant=significant),
        _test_row("p2", delta_exp, significant=significant),
        _test_row("p3", delta_exp, significant=significant),
        _test_row("p4", 0.002 if beats_random else 0.0, significant=beats_random),
        _test_row("p5", 0.002 if beats_random else 0.0, significant=beats_random),
        _test_row("p6", 0.002 if beats_random else 0.0, significant=beats_random),
        _test_row("p7", -0.001),
        _test_row("p8", -0.001),
        _test_row("p9", -0.001),
    ]
    return {"holm_family": family, "p10": {"verdict": p10_verdict}}


# --------------------------------------------------------------------------------------
# the pre-registered rule, branch by branch
# --------------------------------------------------------------------------------------

def test_a_decisive_negative_delta_exp_is_negative_not_mixed():
    """The headline decides. 'Learners beat random but not exposure' is also true here, and is
    deliberately NOT enough for 'mixed': §2's negative row points at simulation S6a, where the
    learners beat random too."""
    cat = report.criteo_category(_res(delta_exp=-0.001, beats_random=True))
    assert cat["label"] == "negative"
    assert cat["code"] == -1
    assert cat["beats_random"] == ["p4", "p5", "p6"]
    assert "simulation S6a" in cat["wording"]


def test_a_decisive_positive_delta_exp_is_positive():
    cat = report.criteo_category(_res(delta_exp=+0.001))
    assert cat["label"] == "positive"
    assert cat["code"] == 1


def test_an_indecisive_headline_with_no_learner_signal_is_null():
    cat = report.criteo_category(_res(delta_exp=0.00001, significant=False, beats_random=False))
    assert cat["label"] == "null"
    assert cat["code"] == 0
    assert "[U]" in cat["wording"]


def test_an_indecisive_headline_with_learners_beating_random_is_mixed():
    """§2's first mixed condition: the learners do something, but the headline cannot say
    whether it is more or less than predicting exposure."""
    cat = report.criteo_category(_res(delta_exp=0.00001, significant=False, beats_random=True))
    assert cat["label"] == "mixed"
    assert cat["code"] == 2


def test_a_propensity_dependent_result_is_mixed_even_when_the_headline_is_decisive():
    """§2's second mixed condition overrides the headline: if P10 is 'not shown immaterial' the
    estimate moved with the propensity version, which is the mixed case by definition."""
    cat = report.criteo_category(
        _res(delta_exp=-0.001, p10_verdict="not shown immaterial"))
    assert cat["label"] == "mixed"
    assert "propensity version" in cat["reason"]


def test_a_significant_flag_cannot_override_a_ci_that_covers_zero():
    """Belt and braces: if a future arm ever reports significant_holm=True with a CI straddling
    zero, the category must still read as indecisive rather than as a decisive sign."""
    res = _res(delta_exp=0.00001, significant=True, beats_random=False)
    for row in res["holm_family"]:
        if row["id"] == "p1":
            row["ci_lo"], row["ci_hi"] = -0.002, 0.002
    cat = report.criteo_category(res)
    assert cat["label"] == "null"
    assert cat["decisive"] is False


# --------------------------------------------------------------------------------------
# run-id citation
# --------------------------------------------------------------------------------------

def test_id_span_collapses_contiguous_run_ids_and_lists_gaps():
    ids = {"a": "r010", "b": "r011", "c": "r012", "d": "r020"}
    assert report.id_span(ids, ["a", "b", "c"]) == "r010-r012"
    assert report.id_span(ids, ["a", "d"]) == "r010, r020"
    assert report.id_span(ids, ["missing"]) == "not logged"


def test_run_ids_keeps_the_latest_row_for_a_repeated_metric(tmp_path):
    path = tmp_path / "experiments.csv"
    path.write_text(
        "run_id,date,commit,arm,metric,value,baseline_run_id,outcome,notes\n"
        "r001,2026-07-21,abc,c1:criteo,m,1,,baseline,\n"
        "r002,2026-07-21,abc,c1:criteo,m,2,,baseline,\n",
        encoding="utf-8",
    )
    assert report.run_ids(path)["m"] == "r002"


# --------------------------------------------------------------------------------------
# the real result
# --------------------------------------------------------------------------------------

@pytest.mark.skipif(not EVAL_JSON.exists(), reason="results/c1_eval.json not present")
def test_the_real_criteo_result_is_the_negative_category():
    res = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    cat = report.criteo_category(res)
    assert cat["label"] == "negative"
    assert cat["code"] == -1
    assert cat["delta_exp"] < 0
    assert cat["ci"][1] < 0  # the whole CI below zero
    assert cat["p10_verdict"] == "immaterial"


@pytest.mark.skipif(not EVAL_JSON.exists(), reason="results/c1_eval.json not present")
def test_write_report_publishes_the_pre_registered_wording_and_cites_every_number(tmp_path):
    res = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    cat = report.criteo_category(res)
    text = report.write_report(res, cat, report.run_ids(), "rTEST",
                               out=tmp_path / "criteo_readout.md")

    # the committed §2 wording, verbatim
    assert report.CATEGORY_WORDING["negative"] in text
    # the mandatory label and citation
    assert report.LABEL in text
    assert "Diemert" in text
    # plan §6's two standing sentences
    assert ("Grouping prevents leakage between identical rows but does not identify users"
            in text)
    assert "AIPW is effectively regression adjustment" in text
    # the [U] bound, the P10 verdict wording, the P12 co-report, the departures heading
    assert "[U] bound" in text
    assert "immaterial" in text
    assert "P12: duplicates, co-reported" in text
    assert "Departures from the pre-registration" in text
    # every cited number resolved to a real ledger row
    assert "not logged" not in text
    # a p-value is never printed as zero
    assert "p = 0" not in text
    assert "rTEST" in text


@pytest.mark.skipif(not EVAL_JSON.exists(), reason="results/c1_eval.json not present")
def test_criteo_with_log_disabled_writes_the_report_and_touches_no_ledger_row(tmp_path, monkeypatch):
    from upl import experiments

    sentinel = tmp_path / "experiments.csv"
    monkeypatch.setattr(experiments, "LOG_PATH", sentinel)
    out = tmp_path / "criteo_readout.md"
    got = report.criteo(EVAL_JSON, out, log=False)
    assert got["category"]["code"] == -1
    assert out.exists()
    assert not sentinel.exists()


@pytest.mark.skipif(not EVAL_JSON.exists(), reason="results/c1_eval.json not present")
def test_passing_an_existing_run_id_re_renders_without_a_second_ledger_row(tmp_path, monkeypatch):
    """The ledger is append-only, so re-rendering the report must be able to cite the row the
    first run wrote instead of appending a duplicate criteo_outcome_category."""
    from upl import experiments

    sentinel = tmp_path / "experiments.csv"
    monkeypatch.setattr(experiments, "LOG_PATH", sentinel)
    out = tmp_path / "criteo_readout.md"
    got = report.criteo(EVAL_JSON, out, log=True, run_id="r519")
    assert got["run_id"] == "r519"
    assert not sentinel.exists()
    assert "r519" in out.read_text(encoding="utf-8")


def test_the_counts_table_passes_the_publishing_guard():
    res = {"n_rows": 6989796, "n_clusters": 6177567,
           "p12_dedup": {"n_rows": 6357373, "n_clusters": 6177567}}
    table = report._counts_table(res, {})
    from upl import publish

    assert publish.check_table(table) is table
    assert "cluster" not in table.columns  # the forbidden identifier column name


def test_md_table_renders_a_header_rule_and_one_row_per_record():
    df = pd.DataFrame([{"a": 1, "b": 2}, {"a": 3, "b": 4}])
    lines = report._md_table(df)
    assert lines[0] == "| a | b |"
    assert lines[1] == "|---|---|"
    assert lines[2:] == ["| 1 | 2 |", "| 3 | 4 |"]
