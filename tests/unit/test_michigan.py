import numpy as np
import pandas as pd
import pytest

michigan = pytest.importorskip("upl.michigan")


def _synthetic_df():
    # all 5 arms (compute_turnout assumes every arm is present, true for the real file),
    # some shared households, sized so arm means are easy to hand-check.
    return pd.DataFrame({
        "treatment": ["Control", "Control", "Neighbors", "Neighbors", "Civic Duty", "Civic Duty",
                      "Hawthorne", "Self"],
        "voted": [0, 1, 1, 1, 0, 0, 1, 0],
        "g2000": [1, 0, 1, 1, 0, 1, 1, 0],
        "g2002": [1, 1, 1, 0, 0, 0, 1, 0],
        "p2000": [0, 0, 1, 1, 0, 0, 1, 0],
        "p2002": [0, 1, 1, 0, 1, 0, 1, 0],
        "p2004": [1, 1, 0, 0, 0, 1, 1, 0],
        "age_2006": [30, 40, 50, 60, 70, 80, 45, 55],
        "hh_size": [1, 2, 1, 2, 1, 2, 1, 2],
        "female": [0, 1, 0, 1, 0, 1, 0, 1],
        "hh_id": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    })


def test_compute_turnout_matches_hand_means():
    df = _synthetic_df()
    turnout = michigan.compute_turnout(df)
    assert turnout["turnout_control"] == pytest.approx(0.5)
    assert turnout["turnout_neighbors"] == pytest.approx(1.0)
    assert turnout["turnout_civic"] == pytest.approx(0.0)


def test_turnout_diffs_pp_sign_and_scale():
    diffs = michigan.turnout_diffs_pp({
        "turnout_control": michigan.PUBLISHED_TURNOUT["control"] + 0.001,
        "turnout_civic": michigan.PUBLISHED_TURNOUT["civic"],
        "turnout_hawthorne": michigan.PUBLISHED_TURNOUT["hawthorne"],
        "turnout_self": michigan.PUBLISHED_TURNOUT["self"],
        "turnout_neighbors": michigan.PUBLISHED_TURNOUT["neighbors"],
    })
    assert diffs["turnout_diff_pp_control"] == pytest.approx(0.1)
    assert diffs["turnout_diff_pp_civic"] == pytest.approx(0.0)


def test_compute_balance_means_and_n():
    df = _synthetic_df()
    balance = michigan.compute_balance(df)
    control_row = balance[balance["arm"] == "Control"].iloc[0]
    assert control_row["n"] == 2
    assert control_row["age_2006"] == pytest.approx(35.0)
    assert control_row["female"] == pytest.approx(0.5)
    # g2004 is excluded from HISTORY (constant, carries no information) so it must
    # not appear as a balance column even though it would exist on the real cleaned frame.
    assert "g2004" not in balance.columns


def test_split_keeps_only_neighbors_and_control_and_no_household_straddles():
    df = _synthetic_df()
    out = michigan.build_michigan_split(df)

    kept_arms = df.loc[out["row"], "treatment"].unique()
    assert set(kept_arms) <= {"Neighbors", "Control"}
    assert len(out) == (df["treatment"].isin(("Neighbors", "Control"))).sum()

    hh_id = df.loc[out["row"], "hh_id"].to_numpy()
    for hid in np.unique(hh_id):
        group_mask = hh_id == hid
        assert out.loc[group_mask, "is_test"].nunique() == 1


def test_split_is_seed_reproducible():
    df = _synthetic_df()
    a = michigan.build_michigan_split(df)
    b = michigan.build_michigan_split(df)
    assert (a["row"] == b["row"]).all()
    assert (a["is_test"] == b["is_test"]).all()
