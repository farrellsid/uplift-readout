import re
import subprocess
from pathlib import Path

import pytest

gate = pytest.importorskip("upl.gate")
ROOT = Path(__file__).resolve().parents[2]


def _repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "plans").mkdir()
    return tmp_path


def _commit(repo):
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], cwd=repo, check=True)


def test_missing_uncommitted_dirty(tmp_path):
    r = _repo(tmp_path)
    with pytest.raises(gate.GateClosed):
        gate.require_preregistered(r)
    (r / gate.PREREG).write_text("plan")
    with pytest.raises(gate.GateClosed):
        gate.require_preregistered(r)
    _commit(r)
    gate.require_preregistered(r)
    (r / gate.PREREG).write_text("changed")
    with pytest.raises(gate.GateClosed):
        gate.require_preregistered(r)


def test_michigan_gate_separate(tmp_path):
    r = _repo(tmp_path)
    (r / gate.PREREG).write_text("plan")
    _commit(r)
    with pytest.raises(gate.GateClosed):
        gate.require_michigan_preregistered(r)


def test_every_test_half_reader_calls_gate():
    """Any upl module that touches the held-out half must call the gate."""
    for f in (ROOT / "upl").glob("*.py"):
        src = f.read_text(encoding="utf-8")
        if re.search(r"\bload_test_half\b|\bis_test\b.*==\s*True|test_half", src) and f.name != "gate.py":
            assert "require_preregistered" in src or "require_michigan_preregistered" in src, f.name
