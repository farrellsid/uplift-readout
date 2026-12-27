"""Append-only experiment log: every number goes to results/experiments.csv via log_run."""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

FIELDS = ["run_id", "date", "commit", "arm", "metric", "value", "baseline_run_id", "outcome", "notes"]
OUTCOMES = ("baseline", "kept", "dead-end")
LOG_PATH = Path("results/experiments.csv")


def _commit_from_gitdir(gitdir: Path) -> str:
    head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref:"):
        return head
    ref = head.split(" ", 1)[1].strip()

    base = gitdir
    common_file = gitdir / "commondir"
    if common_file.exists():
        base = (gitdir / common_file.read_text(encoding="utf-8").strip()).resolve()

    ref_path = base / ref
    if ref_path.exists():
        return ref_path.read_text(encoding="utf-8").strip()

    packed = base / "packed-refs"
    if packed.exists():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line.endswith(f" {ref}"):
                return line.split()[0]
    raise FileNotFoundError(f"could not resolve {ref} under {base}")


def current_commit(repo_root=".") -> str:
    """Read the current commit hash from .git/HEAD (and the ref it points to) without git.

    Handles both a plain repo (.git is a directory) and a git worktree (.git is a file
    pointing at a separate gitdir, whose refs live in the common dir via `commondir`).
    """
    repo_root = Path(repo_root)
    dotgit = repo_root / ".git"
    if dotgit.is_file():
        content = dotgit.read_text(encoding="utf-8").strip()
        gitdir = Path(content.split(":", 1)[1].strip())
        if not gitdir.is_absolute():
            gitdir = (repo_root / gitdir).resolve()
    else:
        gitdir = dotgit
    return _commit_from_gitdir(gitdir)


def _next_run_id(path: Path) -> str:
    if not path.exists():
        return "r001"
    with open(path, newline="", encoding="utf-8") as fh:
        n = sum(1 for _ in csv.DictReader(fh))
    return f"r{n + 1:03d}"


def latest_value(metric: str, arm_contains: str = "") -> float:
    """Latest logged value for `metric` (optionally filtered to arms containing `arm_contains`).

    Lets a later step reuse an earlier step's logged numbers (e.g. the design costs reusing the
    profile's treat_share) by reading the audit trail itself, instead of re-deriving or hardcoding a copy of the value.
    """
    with open(LOG_PATH, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["metric"] == metric and arm_contains in r["arm"]]
    if not rows:
        raise KeyError(f"no logged value for metric={metric!r} arm_contains={arm_contains!r}")
    return float(rows[-1]["value"])


def log_run(arm: str, metric: str, value, outcome: str, baseline_run_id=None, notes: str = "") -> str:
    """Append one row to results/experiments.csv in the HQ format. Returns the new run_id."""
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    run_id = _next_run_id(LOG_PATH)
    row = {
        "run_id": run_id,
        "date": date.today().isoformat(),
        "commit": current_commit(),
        "arm": arm,
        "metric": metric,
        "value": value,
        "baseline_run_id": baseline_run_id or "",
        "outcome": outcome,
        "notes": notes,
    }
    write_header = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return run_id
