"""C1-C3 evaluation checks: the weighted uplift@k fast path, the nine-test family,
P10's TOST margin, P11's per-1,000 units, P12's dedup arm, and one end-to-end `eval` run.

Nothing here reads the real scored parquets (500 MB, written by the full `score` run): the
two paths are monkeypatched onto small synthetic frames with the same columns, so the suite
stays fast and stays off the gated half. The two equivalence tests are the ones that matter
numerically -- they pin the fast paths the bootstrap depends on against the hand-
checked implementations in `upl.rate`.

Not part of the acceptance suite (there is no tests/acceptance/test_c1.py).
"""
import json

import numpy as np
import pandas as pd
import pytest

from upl import boot, c1, experiments, gate, rate, stats

SEED = 5
N_ROWS = 600


# --------------------------------------------------------------------------------------
# the fast paths: weighted == expanded, for the point estimate and for uplift@k
# --------------------------------------------------------------------------------------

def test_unit_weights_reproduce_rate_rate_exactly():
    """`_rate_points` computes the point estimate through `weighted_rate` with weight 1 so
    that the point and the B bootstrap estimates come from one expression. That is only
    legitimate if it equals the reference `rate.rate`."""
    rng = np.random.default_rng(0)
    priority = rng.random(500)
    scores = rng.normal(0, 1, 500)
    order = np.argsort(-priority, kind="stable")
    ones = np.ones(500)

    for method in ("qini", "autoc"):
        assert np.isclose(boot.weighted_rate(order, scores, ones, weight=method),
                          rate.rate(priority, scores, method), atol=1e-12)


def test_weighted_uplift_at_matches_the_index_path_for_the_same_seed():
    rng = np.random.default_rng(3)
    cluster_ids = np.repeat(np.arange(30), 3)
    n = len(cluster_ids)
    priority = rng.random(n)
    scores = rng.normal(0, 1, n)
    order = np.argsort(-priority, kind="stable")
    fracs = (0.1, 0.3, 0.5)

    B, seed = 12, 9
    idx_resamples = boot.cluster_bootstrap(cluster_ids, B, seed=seed)
    weight_resamples = list(boot.boot_weights(cluster_ids, B, seed=seed))

    for idx, w in zip(idx_resamples, weight_resamples):
        got = boot.weighted_uplift_at(order, scores, w, fracs)
        for i, frac in enumerate(fracs):
            expected = rate.uplift_at(priority[idx], scores[idx], frac)
            assert np.isclose(got[i], expected, atol=1e-9), (frac, got[i], expected)


def test_weighted_uplift_at_with_duplicate_cluster_draws():
    """Exercises the straddling-row arithmetic: with few, large clusters a resample draws
    some clusters 2-3 times, so the boundary of the top-k lands inside a repeated row."""
    cluster_ids = np.repeat(np.arange(4), 6)
    n = len(cluster_ids)
    priority = np.arange(n, dtype=float)[::-1]
    rng = np.random.default_rng(1)
    scores = rng.normal(0, 1, n)
    order = np.argsort(-priority, kind="stable")

    weight_resamples = list(boot.boot_weights(cluster_ids, 10, seed=42))
    idx_resamples = boot.cluster_bootstrap(cluster_ids, 10, seed=42)
    assert any(w.max() >= 2 for w in weight_resamples), "setup should draw a cluster twice"

    for idx, w in zip(idx_resamples, weight_resamples):
        got = boot.weighted_uplift_at(order, scores, w, (0.1, 0.25))
        assert np.isclose(got[0], rate.uplift_at(priority[idx], scores[idx], 0.1), atol=1e-9)
        assert np.isclose(got[1], rate.uplift_at(priority[idx], scores[idx], 0.25), atol=1e-9)


def test_the_presorted_path_equals_the_gathering_path():
    """`eval` pre-sorts each ranker's scores once and then passes `order=None` for all B
    resamples (it halves the run). That shortcut must be arithmetically identical."""
    rng = np.random.default_rng(8)
    cluster_ids = np.repeat(np.arange(40), 2)
    n = len(cluster_ids)
    priority = rng.random(n)
    scores = rng.normal(0, 1, n)
    order = np.argsort(-priority, kind="stable")

    for w in boot.boot_weights(cluster_ids, 5, seed=11):
        for method in ("qini", "autoc"):
            assert np.isclose(boot.weighted_rate(order, scores, w, weight=method),
                              boot.weighted_rate(None, scores[order], w[order], weight=method),
                              rtol=0, atol=1e-15)
        assert np.allclose(boot.weighted_uplift_at(order, scores, w, (0.1, 0.4)),
                           boot.weighted_uplift_at(None, scores[order], w[order], (0.1, 0.4)),
                           rtol=0, atol=1e-15)


def test_weighted_uplift_at_refuses_an_all_zero_resample():
    with pytest.raises(ValueError):
        boot.weighted_uplift_at(np.arange(4), np.ones(4), np.zeros(4), (0.5,))


def test_normal_ci_at_90_is_the_interval_tost_decides_on():
    lo, hi = stats.normal_ci(0.4, 0.1, 0.90)
    assert stats.tost(0.4, 0.1, margin=abs(hi) + 1e-9)
    assert not stats.tost(0.4, 0.1, margin=abs(hi) - 1e-3)
    assert np.isclose(lo, 0.4 - (hi - 0.4))


# --------------------------------------------------------------------------------------
# the pre-registered family
# --------------------------------------------------------------------------------------

def test_the_holm_family_is_the_nine_pre_registered_comparisons():
    ids = [row[0] for row in c1.HOLM_FAMILY]
    assert ids == [f"p{i}" for i in range(1, 10)]

    learners = [row[1] for row in c1.HOLM_FAMILY]
    comparators = [row[2] for row in c1.HOLM_FAMILY]
    assert learners == ["causal_forest", "t_learner", "class_transform"] * 3
    # P1-P3 vs exposure, P4-P6 vs random targeting (RATE = 0), P7-P9 vs the response ranker
    assert comparators == ["exposure"] * 3 + [None] * 3 + ["response"] * 3
    assert c1.ALPHA == 0.05 and len(c1.HOLM_FAMILY) == 9


def test_p4_to_p6_test_the_learner_rate_against_zero_and_p1_is_a_paired_difference():
    points = {"causal_forest": 0.03, "t_learner": 0.02, "class_transform": 0.01,
              "exposure": 0.025, "response": 0.015, "random": 0.0}
    rng = np.random.default_rng(2)
    draws = {k: v + rng.normal(0, 0.004, 40) for k, v in points.items()}

    rows, diffs = c1.holm_family(points, draws)
    by_id = {r["id"]: r for r in rows}
    assert np.isclose(by_id["p1"]["estimate"], 0.03 - 0.025)
    assert np.isclose(by_id["p4"]["estimate"], 0.03), "P4 is RATE(cf) against zero"
    assert np.isclose(by_id["p7"]["estimate"], 0.03 - 0.015)
    # the paired series, not the two marginal series, is what the SE comes from
    assert np.allclose(diffs["p1"][1], draws["causal_forest"] - draws["exposure"])
    assert np.allclose(diffs["p4"][1], draws["causal_forest"])
    assert all(np.isclose(r["z"], r["estimate"] / r["se"]) for r in rows)


def test_holm_adjusted_p_values_are_never_below_the_raw_ones():
    points = {"causal_forest": 0.03, "t_learner": 0.02, "class_transform": 0.001,
              "exposure": 0.025, "response": 0.015, "random": 0.0}
    rng = np.random.default_rng(4)
    draws = {k: v + rng.normal(0, 0.003, 50) for k, v in points.items()}
    rows, _ = c1.holm_family(points, draws)
    assert all(r["p_holm"] >= r["p_raw"] - 1e-12 for r in rows)
    assert all(r["family_size"] == 9 for r in rows)
    assert np.allclose([r["p_holm"] for r in rows],
                       stats.holm([r["p_raw"] for r in rows]))


def test_a_zero_standard_error_reports_no_evidence_rather_than_dividing_by_zero():
    row = c1._test_row("p4", "causal_forest", None, "delta_random", 0.01, 0.0)
    assert row["p_raw"] == 1.0, "a degenerate bootstrap is no evidence, not infinite evidence"
    assert row["ci_lo"] == row["ci_hi"] == 0.01 and row["z"] == 0.0

    points = {n: 0.0 for n in c1.RANKER_NAMES}
    draws = {n: np.zeros(10) for n in c1.RANKER_NAMES}
    rows, _ = c1.holm_family(points, draws)
    assert all(r["se"] == 0.0 and r["p_raw"] == 1.0 for r in rows)


def test_p10_margin_is_a_quarter_of_the_smallest_absolute_point_difference():
    rows = [{"id": f"p{i}", "estimate": est}
            for i, est in enumerate([0.05, -0.004, 0.02, 0.03, 0.01, 0.06, 0.07, 0.08, 0.09], 1)]
    diffs = {r["id"]: (r["estimate"], np.full(20, r["estimate"])) for r in rows}
    const = {r["id"]: (r["estimate"] - 0.0001, np.full(20, r["estimate"] - 0.0001))
             for r in rows}

    p10 = c1.pooling_diagnostic(rows, diffs, const)
    assert np.isclose(p10["margin"], 0.25 * 0.004), "smallest in absolute value, sign ignored"
    assert all(np.isclose(s["shift"], 0.0001) for s in p10["shifts"])
    assert p10["immaterial"] is True and p10["verdict"] == "immaterial"


def test_p10_reports_not_shown_immaterial_when_a_shift_is_too_big():
    rows = [{"id": f"p{i}", "estimate": 0.01} for i in range(1, 10)]
    diffs = {r["id"]: (0.01, np.full(20, 0.01)) for r in rows}
    const = {r["id"]: (0.0, np.zeros(20)) for r in rows}  # shift 0.01 vs margin 0.0025
    p10 = c1.pooling_diagnostic(rows, diffs, const)
    assert p10["immaterial"] is False and p10["verdict"] == "not shown immaterial"


def test_p11_is_reported_per_1000_and_the_difference_is_paired():
    points = {"causal_forest": np.array([0.004, 0.002]),
              "exposure": np.array([0.003, 0.0018])}
    rng = np.random.default_rng(6)
    draws = {n: points[n] + rng.normal(0, 0.0002, (30, 2)) for n in points}

    section = c1.uplift_section(points, draws)
    assert set(section) == {"uplift10", "uplift30"}
    v = section["uplift10"]["values"]
    assert np.isclose(v["cf"]["per_1000"], 4.0), "0.004 per user is 4 extra visits per 1,000"
    assert np.isclose(v["exposure"]["per_1000"], 3.0)
    assert np.isclose(v["diff"]["per_1000"], 1.0)
    paired = (draws["causal_forest"][:, 0] - draws["exposure"][:, 0]) * 1000.0
    assert np.isclose(v["diff"]["se"], float(np.std(paired, ddof=1)))
    assert v["diff"]["ci_lo"] < v["diff"]["per_1000"] < v["diff"]["ci_hi"]


# --------------------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------------------

def _scores_frame(n=N_ROWS, seed=SEED, clusters=None):
    """A frame shaped exactly like data/processed/c1_scores.parquet."""
    rng = np.random.default_rng(seed)
    clusters = n // 3 if clusters is None else clusters
    tau = rng.normal(0, 1, n)
    frame = pd.DataFrame({
        "row": np.arange(n, dtype=np.int64),
        "fhash": rng.integers(0, clusters, n).astype(np.uint64),
        "treatment": (rng.random(n) < 0.85).astype(np.int8),
        "visit": (rng.random(n) < 0.05).astype(np.int8),
        "conversion": np.zeros(n, dtype=np.int8),
        "aipw_logistic": tau * 0.01 + rng.normal(0, 0.05, n),
    })
    frame["aipw_const"] = frame["aipw_logistic"] + rng.normal(0, 1e-4, n)
    for name in c1.RANKER_NAMES:
        signal = {"causal_forest": 0.8, "t_learner": 0.6, "class_transform": 0.4,
                  "exposure": 0.5, "response": 0.3, "random": 0.0}[name]
        frame[f"priority_{name}"] = (signal * tau + rng.normal(0, 1, n)).astype(np.float32)
    return frame


@pytest.fixture
def scored(tmp_path, monkeypatch):
    frame = _scores_frame()
    keep_all = tmp_path / "c1_scores.parquet"
    dedup = tmp_path / "c1_scores_dedup.parquet"
    frame.to_parquet(keep_all, index=False)
    frame.iloc[::2].reset_index(drop=True).to_parquet(dedup, index=False)

    monkeypatch.setattr(c1, "SCORES_PATH", keep_all)
    monkeypatch.setattr(c1, "DEDUP_SCORES_PATH", dedup)
    monkeypatch.setattr(c1, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "experiments.csv")
    calls = []
    monkeypatch.setattr(gate, "require_preregistered", lambda root=".": calls.append(root))
    return {"frame": frame, "tmp": tmp_path, "gate_calls": calls}


def test_eval_calls_the_gate_before_it_reads_a_single_score(tmp_path, monkeypatch):
    def shut(root="."):
        raise gate.GateClosed("shut")

    monkeypatch.setattr(gate, "require_preregistered", shut)
    monkeypatch.setattr(c1, "_load_eval_frame",
                        lambda *a, **k: pytest.fail("read the scores with the gate shut"))
    with pytest.raises(gate.GateClosed):
        c1.evaluate(10, tmp_path / "eval.json")
    assert not (tmp_path / "eval.json").exists()


def test_eval_writes_every_pre_registered_section_and_number(scored):
    out = scored["tmp"] / "c1_eval_smoke.json"
    result = c1.evaluate(8, out, seed=SEED)
    assert scored["gate_calls"], "eval must call the gate"

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["B"] == 8 and payload["rate_method"] == "qini"
    assert payload["label"] == c1.CRITEO_LABEL and "Diemert" in payload["citation"]
    assert len(payload["standing_sentences"]) == 2
    assert [r["id"] for r in payload["holm_family"]] == [f"p{i}" for i in range(1, 10)]
    assert set(payload["p11"]) == {"uplift10", "uplift30"}
    assert len(payload["p12_dedup"]["holm_family"]) == 9
    assert payload["p12_dedup"]["n_rows"] == N_ROWS // 2 < payload["n_rows"]
    assert "_const_holm_family" not in json.dumps(payload), "working rows are not published"

    metrics = payload["metrics"]
    required = {
        "p1_delta_exp", "p1_p_holm", "p1_se", "p1_z", "p1_ci_lo", "p1_ci_hi", "p1_p_raw",
        "p4_delta_random", "p7_delta_response", "p9_p_holm",
        "p10_margin", "p10_immaterial", "p10_shift_p1", "p10_immaterial_p9",
        "p11_uplift10_cf", "p11_uplift10_exposure", "p11_uplift30_cf",
        "p11_uplift30_exposure", "p11_uplift10_diff", "p11_uplift10_diff_ci_hi",
        "dedup_p1_delta_exp", "dedup_p1_p_holm", "dedup_p9_delta_response",
        "rate_qini_causal_forest", "rate_qini_random", "rate_qini_const_causal_forest",
        "c1_eval_B", "c1_eval_n_rows", "c1_eval_n_clusters",
    }
    assert required <= set(metrics), sorted(required - set(metrics))
    assert all(isinstance(v, (int, float)) for v in metrics.values()), "metrics are numbers"
    assert metrics["p10_immaterial"] in (0.0, 1.0)
    assert metrics["c1_eval_n_rows"] == N_ROWS


def test_eval_under_data_processed_logs_nothing_and_under_results_logs_everything(scored):
    smoke = scored["tmp"] / "c1_eval_smoke.json"
    result = c1.evaluate(6, smoke, seed=SEED)
    assert not experiments.LOG_PATH.exists(), "a smoke run must not touch the ledger"

    published = scored["tmp"] / "results" / "c1_eval.json"
    c1.evaluate(6, published, seed=SEED)
    logged = pd.read_csv(experiments.LOG_PATH)
    assert "B=6" in logged["notes"].iloc[0], "B travels with every logged row"
    assert len(logged) == len(result["metrics"])
    assert set(logged["metric"]) == set(result["metrics"])
    assert (logged["arm"] == c1.ARM).all() and (logged["outcome"] == "baseline").all()
    assert "not real incrementality" in logged["notes"].iloc[0]


def test_eval_is_reproducible_and_the_resamples_are_shared_across_rankers(scored):
    a = c1.evaluate(8, scored["tmp"] / "a.json", seed=SEED)
    b = c1.evaluate(8, scored["tmp"] / "b.json", seed=SEED)
    assert a["metrics"] == b["metrics"], "same seed, same numbers"

    # shared weights make the differences paired: an unpaired SE would be the quadrature sum
    # of the two marginal SEs, which is strictly larger whenever the rankers are correlated.
    rates = a["rate_qini"]
    p1 = next(r for r in a["holm_family"] if r["id"] == "p1")
    unpaired = np.hypot(rates["causal_forest"]["se"], rates["exposure"]["se"])
    assert p1["se"] < unpaired


def test_eval_point_estimates_match_the_locked_rate_implementation(scored):
    result = c1.evaluate(4, scored["tmp"] / "eval.json", seed=SEED)
    frame = scored["frame"]
    for name in c1.RANKER_NAMES:
        expected = rate.rate(frame[f"priority_{name}"].to_numpy(),
                             frame["aipw_logistic"].to_numpy(), "qini")
        assert np.isclose(result["rate_qini"][name]["rate_qini"], expected, atol=1e-12), name

    cf = result["p11"]["uplift10"]["values"]["cf"]["per_1000"]
    expected_cf = rate.uplift_at(frame["priority_causal_forest"].to_numpy(),
                                 frame["aipw_logistic"].to_numpy(), 0.10) * 1000.0
    assert np.isclose(cf, expected_cf, atol=1e-9)


def test_eval_refuses_a_bootstrap_too_small_for_a_standard_error(scored):
    with pytest.raises(ValueError):
        c1.evaluate(1, scored["tmp"] / "eval.json", seed=SEED)


def test_eval_names_the_missing_scores_parquet(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "require_preregistered", lambda root=".": None)
    monkeypatch.setattr(c1, "SCORES_PATH", tmp_path / "absent.parquet")
    with pytest.raises(FileNotFoundError, match="upl.c1 score"):
        c1.evaluate(4, tmp_path / "eval.json")


def test_the_s6b_limitation_travels_with_a_positive_headline(scored):
    result = c1.evaluate(4, scored["tmp"] / "eval.json", seed=SEED)
    p1 = next(r for r in result["holm_family"] if r["id"] == "p1")
    if p1["estimate"] > 0:
        assert result["s6b_limitation_applies"] and "§6a" in result["s6b_limitation"]
    else:
        assert not result["s6b_limitation_applies"] and result["s6b_limitation"] == ""
