"""Unit tests for upl.publish's post hoc additions: mask_count, scan_json/csv/text,
complementary_ok, and the `scan` CLI. Fixtures only -- never the live repo."""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest

publish = pytest.importorskip("upl.publish")


# ---------------------------------------------------------------------------
# mask_count
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n, expected",
    [
        (0, "<10"),
        (9, "<10"),
        (10, "10"),
        (22945, "22,945"),
    ],
)
def test_mask_count(n, expected):
    assert publish.mask_count(n) == expected


# ---------------------------------------------------------------------------
# scan_json
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "key",
    ["e_block_min", "e_block_max", "hh_id", "cluster", "cluster_id", "fhash", "feature_hash", "yob"],
)
def test_scan_json_flags_forbidden_keys_at_any_depth(key):
    obj = {"outer": {"inner": [{key: 2}]}}
    problems = publish.scan_json(obj, "results/michigan/michigan_eval.json")
    assert problems
    assert any(key in p for p in problems)


def test_scan_json_allows_bare_id():
    obj = {"labels": [{"id": "m1", "n": 100}]}
    assert publish.scan_json(obj, "results/michigan/michigan_eval.json") == []


def test_scan_json_flags_michigan_count_under_100():
    problems = publish.scan_json({"n": 99}, "results/michigan/michigan_eval.json")
    assert problems


def test_scan_json_flags_who_picked_count_under_100():
    problems = publish.scan_json({"n": 99}, "docs/assets/who_picked.json")
    assert problems


def test_scan_json_flags_other_count_under_10():
    problems = publish.scan_json({"n": 9}, "results/c1_eval.json")
    assert problems


def test_scan_json_passes_count_at_100():
    assert publish.scan_json({"n": 100}, "results/michigan/michigan_eval.json") == []


def test_scan_json_passes_n_blocks_field():
    assert publish.scan_json({"n_blocks": 10000}, "results/michigan/michigan_eval.json") == []


def test_scan_json_passes_small_non_michigan_count_field_that_is_not_a_count_key():
    # "n_blocks" is not "n"/"*_n"/"count", so its value is never checked, even far under 10.
    assert publish.scan_json({"n_blocks": 3}, "results/c1_eval.json") == []


# ---------------------------------------------------------------------------
# complementary_ok
# ---------------------------------------------------------------------------

def test_complementary_ok_flags_single_suppressed_cell_with_published_total():
    table = pd.DataFrame(
        {
            "list": ["vote_history"] * 4,
            "band": ["0", "1", "2", "3"],
            "n": [22945, 95, 30000, 15000],
        }
    )
    totals = {"vote_history": 68040}
    problems = publish.complementary_ok(table, totals)
    assert problems


def test_complementary_ok_passes_two_suppressed_cells():
    table = pd.DataFrame(
        {
            "list": ["vote_history"] * 4,
            "band": ["0", "1", "2", "3"],
            "n": [95, 90, 30000, 15000],
        }
    )
    totals = {"vote_history": 68040}
    problems = publish.complementary_ok(table, totals)
    assert problems == []


# ---------------------------------------------------------------------------
# scan_text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "line",
    [
        "The cell is fewer than 100 overall, but the subtraction gives 0 (suppressed) exactly.",
        "There were 7 people in that cell.",
        "Only 3 users clicked through.",
        "42 voters were contacted.",
    ],
)
def test_scan_text_flags(line):
    assert publish.scan_text(line, "results/readout.md")


@pytest.mark.parametrize(
    "line",
    [
        "1,000 people were mailed the letter.",
        "The study enrolled per 1,000 voters in each block.",
        "We ran 20 seeds for the refit.",
        "The design uses 10 looks at the data.",
    ],
)
def test_scan_text_passes(line):
    assert publish.scan_text(line, "results/readout.md") == []


def test_scan_text_opt_out_marker_suppresses_flag():
    line = "Only 3 users clicked through. <!-- count-ok: this is a seed count, not a person count -->"
    assert publish.scan_text(line, "results/readout.md") == []


# ---------------------------------------------------------------------------
# check_table stays unchanged (sanity: the acceptance test still covers it)
# ---------------------------------------------------------------------------

def test_check_table_still_exported():
    assert hasattr(publish, "check_table")
    assert hasattr(publish, "FORBIDDEN_COLUMNS")


# ---------------------------------------------------------------------------
# scan CLI
# ---------------------------------------------------------------------------

def _run_cli(*paths):
    return subprocess.run(
        [sys.executable, "-m", "upl.publish", "scan", *[str(p) for p in paths]],
        capture_output=True,
        text=True,
    )


def test_cli_exits_1_on_bad_fixture_dir(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text("Only 3 users clicked through.\n", encoding="utf-8")
    result = _run_cli(tmp_path)
    assert result.returncode == 1
    assert result.stdout.strip() != ""


def test_cli_exits_0_on_clean_fixture_dir(tmp_path):
    clean = tmp_path / "clean.md"
    clean.write_text("1,000 people were mailed the letter.\n", encoding="utf-8")
    result = _run_cli(tmp_path)
    assert result.returncode == 0


def test_cli_parses_bundle_js_after_first_equals(tmp_path):
    bundle = tmp_path / "bundle.js"
    payload = json.dumps({"michigan": {"hh_id": 1}})
    bundle.write_text(f"window.BUNDLE = {payload};\n", encoding="utf-8")
    result = _run_cli(tmp_path)
    assert result.returncode == 1
    assert "hh_id" in result.stdout


def test_cli_experiments_csv_only_checks_fx_rows(tmp_path):
    csv_path = tmp_path / "experiments.csv"
    csv_path.write_text(
        "run_id,date,commit,arm,metric,value,baseline_run_id,outcome,notes\n"
        "r001,2026-07-16,abc,split:criteo,n_train_rows,5,,baseline,\n"
        "r002,2026-07-16,abc,fixpass:mich,fx_mich_count,5,,baseline,\n",
        encoding="utf-8",
    )
    result = _run_cli(csv_path)
    assert result.returncode == 1
    assert "fx_mich_count" in result.stdout
    assert "n_train_rows" not in result.stdout
