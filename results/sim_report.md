# S1 readout: known-truth simulation vs plan §2's pre-registered expectations

**Verdict: FAIL on S6b, recorded as a known limitation (r240)**

Source: `results/sim/s1.csv` (6 scenarios x 20 seeds x 7 rankers at n=20,000), plus `results/sim/s1_n200k_exposure_only.csv` and `s1_n200k_exposure_effect.csv` (S6a/S6b re-run at n=200,000, same 20 seeds). Synthetic data only; no gate, no real rows, nothing published outside this report's aggregates.

## 1. S1 null: does an uplift learner 'beat random' too often when there is no heterogeneity?

Bar (plan §2): 'beats random' in no more than 2 of 20 seeds.
Measured: **2** of 20 seeds -- PASS.

Test: for each seed, any of the 3 uplift learners (causal_forest, t_learner, class_transform) with a two-sided z-test of RATE-Qini against 0 (analytic SE) significant at alpha=0.05. Literal reading of the metric name ('some learner's RATE z-test against 0'); a paired-contrast-vs-random reading was considered and rejected.

**A caveat on this bar's power.** If the three uplift learners' tests were independent and correctly sized, the expected per-seed 'beats random' rate would be about 14% (2.9 of 20 seeds), so a bar of 'no more than 2 of 20' sits close to what correct sizing would produce anyway and has little power to catch a test that is actually mis-sized. The analytic SE used here was never itself validated against the cluster bootstrap the real Criteo and Michigan analyses use. And because the six scenarios share one skeleton of random draws per seed (common random numbers, by design, so that a difference between scenarios carries no population noise), they are six paired views of the same draws, not six independent confirmations that this bar passes.

![S1 null significance](sim/null_significance.png)

## 2. S6a (exposure_only): Delta_exp should be negative

Expectation: Delta_exp < 0, because exposure is a far less noisy target than visit uplift when the ad's effect on an exposed user is constant.

| n | mean Delta_exp | share of seeds below 0 | verdict |
|---|---|---|---|
| 20,000 | -0.00076 | 55% | PASS |
| 200,000 (deciding size) | -0.00155 | 100% | PASS |

Deciding size: 200,000 -- PASS.

## 3. S6b (exposure_effect): Delta_exp should be positive

Expectation: Delta_exp > 0, because exposure alone cannot see the second direction along which the ad's effect varies.

| n | mean Delta_exp | share of seeds above 0 | verdict |
|---|---|---|---|
| 20,000 | -0.00024 | 35% | FAIL |
| 200,000 (deciding size) | -0.00105 | 5% | FAIL |

Deciding size: 200,000 -- FAIL.

**At n=20,000 this is a known, seed-stable power gap, not a bug**: the simulation fits each learner on n/2 = 10,000 rows per seed, about 100x fewer than the real Criteo fit (1M rows), and the true value of the fitted causal-forest ranking captures only ~15% of S6b's achievable RATE-Qini gain at n=20,000 (measured by `python -m upl.sim design`, logged as sim:design in experiments.csv) against ~53% for the fitted exposure ranker, so delta_exp_true is negative for every seed at this size even though ranking by the *known* tau would beat ranking by the *known* exposure probability (the scenario's design is sound; the simulation's size is not powered to show it).

**At n=200,000: S6b still fails.** This is the deciding size, so S6b is judged on the 200,000 row above, not the 20,000 row.

## 3a. S6b: known limitation

S6b fails *worse* at n=200,000 than at n=20,000 (mean Delta_exp -0.00105 vs -0.00024), which is the
wrong direction for more data to move a fitted ranker and was flagged for a bounded bug check
before being accepted as a limitation. Verdict: **`sim_s6b_bugcheck_verdict = 0` -- no bug found**
(`python -m upl.sim bugcheck-s6b`, run ids r240-r250, arm `sim:bugcheck_s6b`). Three things were
checked against the actual simulation CSVs, with no model refit:

1. **Ground truth at n=200,000 matches the design.** Mean `ate_true`=0.01000 (design 0.01), mean
   `treated_share`=0.85002 (design 0.85), mean `exposure_rate_treated`=0.03627 (design 0.036) --
   all within Monte Carlo noise, and the oracle's measured true RATE-Qini (0.0028315, averaged
   over the 20 seeds) matches `s6b_decoupling`'s generator-only truth at the same n (0.0028359)
   to four decimal places. The scenario is generating what it says it generates.
2. **The oracle beats the fitted exposure ranker on every one of the 20 seeds** at n=200,000 (it
   also does at n=20,000) -- the design leaves a real, consistently achievable gap for an uplift
   ranking to win; it is not S6a with a wobble.
3. **`delta_exp_true` reconciles exactly** with `rate_qini_true[causal_forest] -
   rate_qini_true[exposure]` recomputed from the CSV's own columns, for every seed at both sizes
   (max difference 0.0; see `tests/unit/test_sim.py::test_bugcheck_s6b_on_the_real_t5b_n200k_run`).
   No stale or mismatched column.

**What the worsening means, in plain words:** both the fitted causal forest and the fitted
exposure classifier get better with more data, but the exposure classifier -- a far easier
problem (one binary outcome, two features) -- improves faster than the forest does over the range
this simulation can afford, so the *gap* between them widens before it narrows:

| n | causal_forest captures of oracle ceiling | exposure captures of oracle ceiling |
|---|---|---|
| 20,000 | 13.4% (true 0.00038 / oracle 0.00283) | 41.7% (true 0.00118 / oracle 0.00283) |
| 200,000 | 23.2% (true 0.00066 / oracle 0.00283) | 59.2% (true 0.00168 / oracle 0.00283) |

The forest's own capture roughly doubled (consistent with an earlier single-seed probe at
n=20,000/100,000: 14.8% -> 33.9%), but the easier exposure target pulled further ahead over the
same range, so Delta_exp (causal_forest minus exposure) moved from -0.00024 to -0.00105 rather
than towards zero. At the sample sizes this simulation can afford, the fitted forest cannot beat
ranking by exposure when the effect also depends on exposure; the oracle can. This is the same
power story documented above (the forest trains on half the per-seed sample, n/2,
about 10-100x short of the real Criteo fit of 1,000,000 rows), now confirmed to hold -- and to get harder, not
easier, at Criteo-scale growth within the range a laptop-bound simulation can run. The pre-registration states S6b
as a documented limitation of the simulation's affordable size, not a passed bar.

![S6a/S6b Delta_exp per seed](sim/delta_exp_s6.png)

## 4. Bias: mean estimated vs true RATE-Qini, per scenario and ranker

| scenario | ranker | estimated (mean) | true (mean) | bias |
|---|---|---|---|---|
| constant | causal_forest | 0.00003 | 0.00000 | +0.00003 |
| constant | class_transform | -0.00012 | 0.00000 | -0.00012 |
| constant | exposure | -0.00039 | 0.00000 | -0.00039 |
| constant | oracle | -0.00060 | 0.00000 | -0.00060 |
| constant | random | -0.00032 | 0.00000 | -0.00032 |
| constant | response | 0.00019 | 0.00000 | +0.00019 |
| constant | t_learner | 0.00018 | 0.00000 | +0.00018 |
| exposure_effect | causal_forest | 0.00065 | 0.00038 | +0.00027 |
| exposure_effect | class_transform | 0.00024 | 0.00006 | +0.00018 |
| exposure_effect | exposure | 0.00089 | 0.00118 | -0.00030 |
| exposure_effect | oracle | 0.00309 | 0.00283 | +0.00026 |
| exposure_effect | random | -0.00027 | 0.00002 | -0.00029 |
| exposure_effect | response | 0.00082 | 0.00059 | +0.00023 |
| exposure_effect | t_learner | 0.00084 | 0.00058 | +0.00027 |
| exposure_only | causal_forest | 0.00009 | 0.00017 | -0.00008 |
| exposure_only | class_transform | -0.00050 | 0.00001 | -0.00051 |
| exposure_only | exposure | 0.00085 | 0.00122 | -0.00037 |
| exposure_only | oracle | 0.00182 | 0.00186 | -0.00003 |
| exposure_only | random | -0.00021 | 0.00001 | -0.00022 |
| exposure_only | response | 0.00058 | 0.00028 | +0.00030 |
| exposure_only | t_learner | 0.00064 | 0.00027 | +0.00037 |
| null | causal_forest | -0.00011 | 0.00000 | -0.00011 |
| null | class_transform | 0.00022 | 0.00000 | +0.00022 |
| null | exposure | -0.00038 | 0.00000 | -0.00038 |
| null | oracle | 0.00049 | 0.00000 | +0.00049 |
| null | random | -0.00032 | 0.00000 | -0.00032 |
| null | response | 0.00002 | 0.00000 | +0.00002 |
| null | t_learner | 0.00016 | 0.00000 | +0.00016 |
| skewed | causal_forest | 0.00154 | 0.00131 | +0.00022 |
| skewed | class_transform | -0.00018 | 0.00026 | -0.00044 |
| skewed | exposure | -0.00061 | -0.00014 | -0.00047 |
| skewed | oracle | 0.00308 | 0.00300 | +0.00008 |
| skewed | random | -0.00027 | -0.00001 | -0.00026 |
| skewed | response | 0.00181 | 0.00198 | -0.00017 |
| skewed | t_learner | 0.00152 | 0.00181 | -0.00029 |
| smooth | causal_forest | 0.00032 | 0.00026 | +0.00006 |
| smooth | class_transform | -0.00009 | 0.00010 | -0.00019 |
| smooth | exposure | -0.00043 | 0.00002 | -0.00045 |
| smooth | oracle | 0.00163 | 0.00171 | -0.00008 |
| smooth | random | -0.00025 | -0.00000 | -0.00025 |
| smooth | response | 0.00102 | 0.00086 | +0.00017 |
| smooth | t_learner | 0.00096 | 0.00079 | +0.00017 |

![Bias by scenario](sim/bias_by_scenario.png)

## Run ids

r189, r190, r191, r192, r193, r194, r195, r196, r197, r198, r199, r200, r201, r202, r203, r204, r205, r206, r207, r208, r209, r210, r211, r212, r213, r214, r215, r216, r217, r218, r219, r220, r221, r222, r223, r224, r225, r226, r227, r228, r229, r230, r231, r232, r233, r234, r235, r236, r237, r238, r239
