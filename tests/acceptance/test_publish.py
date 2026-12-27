import pandas as pd
import pytest

publish = pytest.importorskip("upl.publish")


def test_small_cells_rejected():
    with pytest.raises(publish.PublishError):
        publish.check_table(pd.DataFrame({"band": ["a", "b"], "n": [150, 99]}))


@pytest.mark.parametrize("col", ["hh_id", "cluster", "id", "yob"])
def test_forbidden_columns_rejected(col):
    with pytest.raises(publish.PublishError):
        publish.check_table(pd.DataFrame({col: [1], "n": [500]}))


def test_ok_table_passes():
    df = pd.DataFrame({"band": ["a"], "n": [100]})
    assert publish.check_table(df) is df
