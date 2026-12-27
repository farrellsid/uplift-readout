import numpy as np
import pandas as pd
import pytest

data = pytest.importorskip("upl.data")


def test_verify_rejects_wrong_hash(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    with pytest.raises(data.HashMismatch):
        data.verify(p, "0" * 64)
    data.verify(p, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_criteo_hash_is_the_plan_hash():
    assert data.CRITEO_SHA256 == "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"


def test_feature_hash_equal_rows_equal_hash():
    df = pd.DataFrame({"a": [1.0, 1.0, 2.0], "b": [3.0, 3.0, 3.0], "y": [0, 1, 0]})
    h = data.feature_hash(df, ["a", "b"])
    assert h[0] == h[1] and h[0] != h[2]


def _raw():
    return pd.DataFrame({
        "sex": ["male", "female"], "yob": [1950, 1980],
        "g2000": ["yes", "no"], "g2002": ["yes", "yes"], "g2004": ["yes", "yes"],
        "p2000": ["no", "no"], "p2002": ["yes", "no"], "p2004": ["No", "Yes"],
        "treatment": [" Control", " Neighbors"], "cluster": [1, 2],
        "voted": ["No", "Yes"], "hh_id": [10, 20], "hh_size": [2, 1],
    })


def test_clean_michigan_labels_and_codes():
    m = data.clean_michigan(_raw())
    assert list(m["treatment"]) == ["Control", "Neighbors"]
    assert list(m["voted"]) == [0, 1]
    assert list(m["p2004"]) == [0, 1]
    assert list(m["g2000"]) == [1, 0]
    assert list(m["age_2006"]) == [56, 26]
    assert list(m["female"]) == [0, 1]


def test_clean_michigan_rejects_unknown_arm():
    r = _raw()
    r.loc[0, "treatment"] = "Shame"
    with pytest.raises(ValueError):
        data.clean_michigan(r)
