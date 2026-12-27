import pytest

from upl.gate import GateClosed, require_michigan_preregistered, require_preregistered


def test_gates_are_open_on_this_repo():
    """State guard. Before the pre-registrations were committed this asserted the opposite
    (that both gates were still shut). Both plans/preregistration.md and
    plans/prereg-michigan.md are now committed, so on this repo both gates must open. This fails if either pre-registration is later deleted, untracked, or
    edited without being re-committed -- the same invariant the earlier version protected, read
    from the other side.
    """
    require_preregistered(".")
    require_michigan_preregistered(".")


def test_gates_still_close_where_the_plans_are_absent(tmp_path):
    """The gate itself is unchanged and is never bypassed: a tree without the plan files is
    still shut. tests/acceptance/test_gate.py covers the uncommitted/dirty/untracked cases.
    """
    with pytest.raises(GateClosed):
        require_preregistered(tmp_path)
    with pytest.raises(GateClosed):
        require_michigan_preregistered(tmp_path)
