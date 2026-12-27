"""Sanity checks against the real raw files (not synthetic fixtures, unlike the acceptance tests)."""
from upl.data import HISTORY, MICHIGAN_ARMS, load_criteo, load_michigan


def test_load_michigan_shape_and_arms():
    m = load_michigan()
    assert m.shape[0] == 344084
    assert set(m["treatment"].unique()) <= set(MICHIGAN_ARMS)
    assert m["age_2006"].between(18, 120).all()
    assert set(m["female"].unique()) <= {0, 1}
    for col in HISTORY:
        assert set(m[col].unique()) <= {0, 1}


def test_load_criteo_single_column_is_cheap_and_right_length():
    treatment = load_criteo(["treatment"])
    assert len(treatment) == 13979592
    assert set(treatment["treatment"].unique()) == {0, 1}
