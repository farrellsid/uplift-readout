import csv
import re

import pytest

from upl import experiments


def test_current_commit_is_a_git_sha():
    commit = experiments.current_commit(".")
    assert re.fullmatch(r"[0-9a-f]{40}", commit)


def test_log_run_rejects_bad_outcome(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        experiments.log_run("arm", "metric", 1, "not-a-real-outcome")


def test_log_run_appends_unique_sequential_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experiments, "current_commit", lambda repo_root=".": "deadbeef" * 5)
    r1 = experiments.log_run("armA", "metricA", 1.0, "baseline")
    r2 = experiments.log_run("armB", "metricB", 2.0, "kept", baseline_run_id=r1, notes="n")
    assert r1 == "r001" and r2 == "r002"

    with open(experiments.LOG_PATH, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["run_id"] for r in rows] == ["r001", "r002"]
    assert rows[1]["baseline_run_id"] == "r001"
    assert rows[1]["notes"] == "n"
    assert len({r["run_id"] for r in rows}) == len(rows)
