import pandas as pd

from upl import simreport


def test_load_does_not_treat_the_null_scenario_name_as_a_missing_value(tmp_path):
    """Regression: pandas' default na_values list includes the literal string "null", which
    is one of this project's scenario names. Without keep_default_na=False, every null-scenario
    row's `scenario` column silently becomes NaN and every downstream filter on it sees nothing."""
    path = tmp_path / "s1.csv"
    path.write_text("scenario,seed,ranker,rate_qini\nnull,1,causal_forest,0.0\n", encoding="utf-8")
    df = simreport.load(path)
    assert df["scenario"].tolist() == ["null"]
    assert df["scenario"].notna().all()


def _row(scenario, seed, ranker, rate_qini=0.0, rate_qini_se=1.0, rate_qini_true=0.0, delta_exp=0.0):
    return {
        "scenario": scenario, "seed": seed, "ranker": ranker,
        "rate_qini": rate_qini, "rate_qini_se": rate_qini_se, "rate_qini_true": rate_qini_true,
        "delta_exp": delta_exp,
    }


def test_null_beats_random_counts_a_seed_once_if_any_uplift_learner_is_significant():
    rows = [
        # seed 1: causal_forest is way out from 0 -> significant -> this seed "beats random"
        _row("null", 1, "causal_forest", rate_qini=10.0, rate_qini_se=0.1),
        _row("null", 1, "t_learner", rate_qini=0.0, rate_qini_se=1.0),
        _row("null", 1, "class_transform", rate_qini=0.0, rate_qini_se=1.0),
        # seed 2: all three uplift learners indistinguishable from 0
        _row("null", 2, "causal_forest", rate_qini=0.0, rate_qini_se=1.0),
        _row("null", 2, "t_learner", rate_qini=0.0, rate_qini_se=1.0),
        _row("null", 2, "class_transform", rate_qini=0.0, rate_qini_se=1.0),
        # a non-uplift ranker being significant must not count
        _row("null", 2, "exposure", rate_qini=10.0, rate_qini_se=0.1),
    ]
    out = simreport.null_beats_random(pd.DataFrame(rows), alpha=0.05)
    assert out["n_seeds"] == 2
    assert out["count"] == 1
    assert out["detail"].set_index("seed")["beats_random"].to_dict() == {1: True, 2: False}


def test_delta_exp_summary_reads_the_per_seed_value_once():
    rows = [
        _row("exposure_only", 1, "causal_forest", delta_exp=-0.002),
        _row("exposure_only", 1, "exposure", delta_exp=-0.002),  # same seed, repeated group value
        _row("exposure_only", 2, "causal_forest", delta_exp=0.001),
    ]
    out = simreport.delta_exp_summary(pd.DataFrame(rows), "exposure_only")
    assert out["n_seeds"] == 2
    assert out["mean"] == (-0.002 + 0.001) / 2
    assert out["share_below_0"] == 0.5
    assert out["share_above_0"] == 0.5


def test_bias_table_is_estimated_minus_true_per_scenario_and_ranker():
    rows = [
        _row("constant", 1, "causal_forest", rate_qini=0.002, rate_qini_true=0.0015),
        _row("constant", 2, "causal_forest", rate_qini=0.004, rate_qini_true=0.0025),
    ]
    out = simreport.bias_table(pd.DataFrame(rows))
    assert len(out) == 1
    row = out.iloc[0]
    assert row["rate_qini_est_mean"] == 0.003
    assert row["rate_qini_true_mean"] == 0.002
    assert abs(row["bias"] - 0.001) < 1e-12


def _null_fail():
    # a null summary whose count is over the bar, so it never masks the S6 verdicts below
    detail = pd.DataFrame([{"seed": 1, "beats_random": False}])
    return {"count": 0, "n_seeds": 1, "bar": 2, "passes": True, "detail": detail}


def _delta_summary(mean, n_seeds=20):
    per_seed = pd.DataFrame({"delta_exp": [mean] * n_seeds})
    return {
        "mean": mean, "n_seeds": n_seeds,
        "share_below_0": float(mean < 0), "share_above_0": float(mean > 0),
        "per_seed": per_seed,
    }


def test_write_report_judges_s6b_on_n200k_when_provided(tmp_path):
    """Once n=200k S6a/S6b summaries are available, they (not the n=20k ones) decide
    the verdict -- n=200k is the deciding size."""
    null = _null_fail()
    s6a_20k = _delta_summary(-0.0008)
    s6b_20k = _delta_summary(-0.0002)  # fails at 20k, as the real run did
    s6b_200k = _delta_summary(0.0003)  # passes at 200k
    s6a_200k = _delta_summary(-0.0004)
    bias = pd.DataFrame(columns=["scenario", "ranker", "rate_qini_est_mean", "rate_qini_true_mean", "bias"])

    text_without_200k = simreport.write_report(
        null, s6a_20k, s6b_20k, bias, ["r1"],
        out=tmp_path / "a.md", chart_dir=tmp_path,
    )
    assert "FAIL on S6b, recorded as a known limitation" in text_without_200k

    text_with_200k = simreport.write_report(
        null, s6a_20k, s6b_20k, bias, ["r1"],
        out=tmp_path / "b.md", chart_dir=tmp_path,
        s6a_200k=s6a_200k, s6b_200k=s6b_200k,
    )
    assert "PASS -- all three S1 expectations hold" in text_with_200k
    assert "200,000" in text_with_200k


def test_log_writes_n200k_metrics_only_when_provided(tmp_path, monkeypatch):
    from upl import experiments

    monkeypatch.setattr(experiments, "LOG_PATH", tmp_path / "experiments.csv")
    null = _null_fail()
    s6a = _delta_summary(-0.0008)
    s6b = _delta_summary(-0.0002)
    bias = pd.DataFrame(columns=["scenario", "ranker", "rate_qini_est_mean", "rate_qini_true_mean", "bias"])

    run_ids_without = simreport._log(null, s6a, s6b, bias)
    logged = pd.read_csv(experiments.LOG_PATH)
    assert "sim_s6a_delta_exp_mean_n200k" not in logged["metric"].tolist()

    s6a_200k = _delta_summary(-0.0004)
    s6b_200k = _delta_summary(0.0003)
    run_ids_with = simreport._log(null, s6a, s6b, bias, s6a_200k, s6b_200k)
    logged = pd.read_csv(experiments.LOG_PATH)
    metrics = logged["metric"].tolist()
    assert "sim_s6a_delta_exp_mean_n200k" in metrics
    assert "sim_s6b_delta_exp_mean_n200k" in metrics
    assert len(run_ids_with) == len(run_ids_without) + 4
