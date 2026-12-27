"""Pre-registration gates: nothing may read a trial's held-out half until its plan file is
committed and clean. Never bypassed.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

PREREG = "plans/preregistration.md"
PREREG_MICHIGAN = "plans/prereg-michigan.md"


class GateClosed(Exception):
    """Raised when a pre-registration file is missing, uncommitted, or dirty."""


def _check_committed_clean(repo_root, relpath: str) -> None:
    repo_root = Path(repo_root)
    path = repo_root / relpath
    if not path.exists():
        raise GateClosed(f"{relpath} does not exist in {repo_root}")

    status = subprocess.run(
        ["git", "status", "--porcelain", "--", relpath],
        cwd=repo_root, capture_output=True, text=True,
    )
    if status.returncode != 0:
        raise GateClosed(f"git status failed for {relpath}: {status.stderr.strip()}")
    if status.stdout.strip():
        raise GateClosed(f"{relpath} is not committed and clean: {status.stdout.strip()}")

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", relpath],
        cwd=repo_root, capture_output=True, text=True,
    )
    if tracked.returncode != 0:
        raise GateClosed(f"{relpath} is not tracked by git")


def require_preregistered(repo_root=".") -> None:
    """Raise GateClosed unless the Criteo pre-registration is committed and clean."""
    _check_committed_clean(repo_root, PREREG)


def require_michigan_preregistered(repo_root=".") -> None:
    """Raise GateClosed unless the Michigan pre-registration addendum is committed and clean."""
    _check_committed_clean(repo_root, PREREG_MICHIGAN)
