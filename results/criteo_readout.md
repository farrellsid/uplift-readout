# Criteo readout: which pre-registered outcome happened

_Criteo panel: subsampled data, not real incrementality; features are anonymous. There is no user ID. Data: Diemert, Betlei, Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0._

**Outcome category: NEGATIVE** — `criteo_outcome_category = -1` (r519).

This category is selected by the rule written into `plans/preregistration.md` §2 before any model or comparison used either test half, and is reported whatever its sign (§8 reporting rule 1). The pre-registered numbers below are read from `results/c1_eval.json` (B = 500 cluster bootstrap, seed 20261222, 3.0 h). Sections marked "post hoc" were computed after the result was known, to answer questions the pre-registered runs could not: they are labelled wherever they appear, listed under Departures, and change no pre-registered estimate, sign or wording. Every number cites the run id under which it was logged to `results/experiments.csv`.

## 1. The headline (P1) and how the category was decided

Δ_exp = RATE-Qini(causal forest) − RATE-Qini(exposure ranker) = **-0.001068** on AIPW `visit` scores, 95% CI [-0.001207, -0.000929], z = -15.05, raw p = 3.25e-51, Holm-adjusted p = 1.63e-50 over the family of 9 (r309-r315). The causal forest here is econml CausalForest at library defaults, without grf's local centering (§11), and that CI is conditional on one fitted model per learner (§10).

Applying §2's four rows in order:

| §2 category | Condition | Holds here? |
|---|---|---|
| Positive | Δ_exp > 0 after Holm | No — Δ_exp is negative |
| Null | the CI covers 0 | No — the 95% CI lies entirely below 0 |
| **Negative** | **Δ_exp < 0** | **Yes — -0.001068, Holm-significant, CI entirely below 0** |
| Mixed | learners beat random but not exposure, **or** the result depends on the propensity version | The propensity condition does **not** hold (P10 = "immaterial", §7 below; §6 is the stronger check and agrees). **The first clause does hold:** the learners beat random (P4-P6) and lose to exposure (P1-P3). The overlap is resolved in favour of Negative below, and that resolution is listed under Departures |

**Decision: negative.** Δ_exp = -0.001068 < 0 and significant after Holm (family of 9).

**Why not "mixed", given that all three learners do beat random (3 of 3, P4-P6) and all three do lose to exposure (3 of 3, P1-P3)?** Three reasons, none of them a preference:

1. §2's negative row names its own reference case: *"this is the result simulation S6a predicts when exposure drives all the variation"*. In S6a the uplift learners also beat random (true RATE-Qini 0.00017 for the causal forest, 0.00027 for the T-learner) while losing to exposure (0.00122) — see `results/sim_report.md` §4. So "beats random, loses to exposure" is what the negative category looks like; it cannot be the thing that distinguishes mixed from negative.
2. §2's mixed row attaches a consequence that this result contradicts: *"Pooling is then 'not shown immaterial'"*. The pre-registered equivalence test came out **immaterial** (§7). Calling the result mixed would publish a sentence the pre-registered test refutes.
3. The categories are keyed on the headline. §1 fixes Δ_exp as *the* headline estimand, and positive / null / negative exhaust its three possible realisations. Mixed is the residual for a result the headline cannot summarise — an indecisive Δ_exp, or one that moves with the propensity version. Here the headline is decisive and stable: the same sign, Holm-significant, in the keep-all arm (P1), the dedup arm (P12, §9), the constant-propensity arm (P10, §7), the flexible-propensity arm (§6) and both P11 budgets (§8).

**This precedence was written after the numbers existed, and is listed under Departures.**

## 2. What this category lets us claim

**The pre-registered wording for this category, quoted verbatim** from `plans/preregistration.md` §2. It is published as committed, because §8 reporting rule 1 fixes the wording in advance and a negative result is published in the words written for it before the result was known:

> The exposure ranker is the better targeting signal here, and the uplift models add noise. This is the result simulation S6a predicts when exposure drives all the variation.

**Its second sentence does not follow from this number, and here is the correction.** A negative Δ_exp is about equally likely whether or not the effect varies beyond exposure, at the sizes this project's simulation could reach, so it cannot support "exposure drives all the variation" (§12 has the numbers: r195, r197). What the result does license, stated post hoc:

> With library defaults and 1M training rows, these fitted uplift learners rank worse than an exposure classifier. Our own simulation shows that, at the sizes we could afford (20k-200k), this negative result also appears 95% of the time when the effect does vary beyond exposure (S6b), so it cannot tell us whether such variation exists.

"Add noise" in the quoted wording means only that the fitted learners rank worse than the exposure classifier on the same scores. It is not evidence that there is no variation for a better-fitted model to find.

Never claimed (pre-registration §3):

- **Real-world lift**, because Criteo subsampled the data to hide it.
- **Anything at the user level**, because there is no user ID.
- **Feature meanings**, because the features are random projections.

## 3. P1-P9: the Holm family (primary arm, keep-all, logistic e-hat)

| comparison | estimate | SE | z | p (raw) | p (Holm, 9) | 95% CI | Holm α=0.05 | run ids |
|---|---|---|---|---|---|---|---|---|
| **P1 (headline)** causal forest − exposure | -0.001068 | 7.10e-05 | -15.05 | 3.25e-51 | 1.63e-50 | [-0.001207, -0.000929] | significant | r309-r315 |
| P2 T-learner − exposure | -0.000781 | 7.60e-05 | -10.28 | 8.72e-25 | 1.74e-24 | [-0.000930, -0.000632] | significant | r316-r322 |
| P3 class transformation − exposure | -0.000958 | 5.69e-05 | -16.84 | 1.25e-63 | 7.52e-63 | [-0.001069, -0.000846] | significant | r323-r329 |
| P4 causal forest, RATE ≠ 0 | +0.002028 | 6.98e-05 | 29.05 | 1.38e-185 | 9.64e-185 | [+0.001891, +0.002164] | significant | r330-r336 |
| P5 T-learner, RATE ≠ 0 | +0.002315 | 7.56e-05 | 30.63 | 5.02e-206 | 4.02e-205 | [+0.002166, +0.002463] | significant | r337-r343 |
| P6 class transformation, RATE ≠ 0 | +0.002138 | 6.03e-05 | 35.45 | 3.38e-275 | 3.04e-274 | [+0.002020, +0.002256] | significant | r344-r350 |
| P7 causal forest − response | -0.000995 | 8.06e-05 | -12.34 | 5.23e-35 | 1.57e-34 | [-0.001153, -0.000837] | significant | r351-r357 |
| P8 T-learner − response | -0.000708 | 8.56e-05 | -8.27 | 1.30e-16 | 1.30e-16 | [-0.000876, -0.000541] | significant | r358-r364 |
| P9 class transformation − response | -0.000885 | 6.66e-05 | -13.28 | 3.02e-40 | 1.21e-39 | [-0.001016, -0.000754] | significant | r365-r371 |

All nine are significant after Holm at α = 0.05 over the family of 9; raw and adjusted p-values sit side by side as §8 reporting rule 3 requires. Holm changes no verdict here, because every raw p is far below the smallest step's threshold: it is reported because it was pre-registered, not because it is doing work. Each CI is conditional on one fitted model (§10).

The pattern is uniform: **the three uplift learners beat random targeting decisively (P4-P6, all positive) and lose decisively to both the exposure ranker (P1-P3) and the response ranker (P7-P9)**.

P4-P6 test RATE-Qini against 0, which is the value random targeting takes by construction (TOC_k is the top-k mean minus the overall mean). The fitted random ranker's own RATE-Qini is +0.000070 with a 95% CI [-0.000025, +0.000164] (r300-r303) — it covers zero, which is the diagnostic that this null is the right one.

## 4. RATE-Qini by ranker (primary arm)

| ranker | RATE-Qini | SE | 95% CI | run ids |
|---|---|---|---|---|
| causal_forest | +0.002028 | 6.98e-05 | [+0.001891, +0.002164] | r280-r283 |
| t_learner | +0.002315 | 7.56e-05 | [+0.002166, +0.002463] | r284-r287 |
| class_transform | +0.002138 | 6.03e-05 | [+0.002020, +0.002256] | r288-r291 |
| exposure | +0.003096 | 5.95e-05 | [+0.002979, +0.003212] | r292-r295 |
| response | +0.003023 | 7.11e-05 | [+0.002883, +0.003162] | r296-r299 |
| random | +0.000070 | 4.84e-05 | [-0.000025, +0.000164] | r300-r303 |

Order: exposure > response > T-learner > class transformation > causal forest ≫ random. The two rankers a buyer could build without any trial at all — who is likely to see the ad, and who is likely to visit — top the table. Every CI here is conditional on one fitted model; §10 measures what refitting moves.

Row counts, both arms (subsampled data, not real incrementality):

| arm | n | n_clusters | run_ids |
|---|---|---|---|
| keep-all (primary) | 6,989,796 | 6,177,567 | r276-r277 |
| dedup (P12) | 6,357,373 | 6,177,567 | r443-r444 |

AIPW ATE on `visit`: +0.007496 under the logistic e-hat (r278) and +0.007489 under e = 0.85 (r279). The A0 difference in raw visit rates is +0.010254 on the whole file (r014, r015), and on this test half it is +0.010430 (post hoc; r909), so the AIPW estimate sits about 28% below it. An earlier version of this page read those three numbers as a passed sanity check. They are not one, and §5 reports what the difference is.

## 5. The AIPW ATE against the raw difference in visit rates (post hoc)

The pre-registered sanity check set the AIPW ATE beside the raw difference in visit rates. On the test half the two do not match, and an earlier version of this page described them as a passed check. The raw difference is **+0.010430** (independent-rows SE 2.07e-04; r909-r910) against an AIPW ATE of **+0.007496** (r912): the AIPW estimate is 28% lower, a gap of +0.002934, about 14.2 of those SEs (r917-r918). That is a real adjustment, and it is the most important identification fact on this page. Two post hoc runs were made to find out what it is doing. Neither moves the headline: Δ_exp stays negative, with the same Holm verdict, under both.

| estimator | ATE on `visit` | run ids |
|---|---|---|
| raw difference in visit rates (no model) | +0.010430 | r909 |
| AIPW, pre-registered `KFold(5, shuffle=True)` cross-fit (primary) | +0.007496 | r912 |
| AIPW, `GroupKFold(5)` grouped by the feature hash | +0.007501 | r935 |
| AIPW, dedup arm (P12, its own cross-fit) | +0.008380 | r274 |

Grouping the cross-fit folds by the feature hash is the test of whether a duplicated row leaks its own outcome into the nuisance model its twin was scored by. It moves the ATE by +0.000005 and the headline Δ_exp by -0.00000072 (paired, SE 4.23e-06; r958-r959), which is nothing. Fold leakage is not the explanation.

What is left is imbalance in the outcome-predictive features between the arms. The nuisance models are calibrated within each arm and disagree across them:

| fold scheme | mean mu1, treated rows | mean mu1, control rows | mean mu0, treated rows | mean mu0, control rows | run ids |
|---|---|---|---|---|---|
| pre-registered `KFold(5)` | 0.048508 | 0.044404 | 0.040823 | 0.038087 | r913-r916 |
| `GroupKFold(5)` by the feature hash | 0.048510 | 0.044404 | 0.040822 | 0.038092 | r936-r939 |

mu1 models the treated outcome and averages about 0.0485 on treated rows against about 0.0444 on control rows; mu0 averages about 0.0381 on control rows against about 0.0408 on treated rows. Randomisation on its own would not produce that, and the pre-registered balance check already measured a maximum standardised mean difference of 0.047740 (r021). §6 shows the same thing from the assignment side.

One possible cause is that the released file pools several campaigns or tests with different treatment ratios. Nothing in this repository, and nothing in the dataset's own documentation that was available here, checks that. It is recorded as a possible cause, **not verified**.

## 6. The propensity, with some spread in it (post hoc)

The pre-registered propensity is an L2-logistic model with isotonic calibration, and on this half it spans 0.845897 to 0.875354 — almost a constant. That is why §7's P10 test cannot carry the weight an earlier version of this page put on it: P10 compares that model with a flat e = 0.85, so it compares two versions of nearly the same number. This run is the version of the check that has some spread in it: a LightGBM classifier of treatment on the features, 2-fold cross-fitted with folds grouped by the feature hash and clipped to [0.01, 0.99].

| quantity | pre-registered logistic e-hat | flexible LightGBM e-hat | run ids |
|---|---|---|---|
| AUC of treatment on the features | 0.5090 | 0.5101 | r969, r978 |
| smallest e | 0.8459 | 0.4787 | r970, r979 |
| largest e | 0.8754 | 0.9935 | r971, r980 |
| treated share, top decile of e | 0.8669 | 0.8689 | r975, r984 |
| treated share, the other nine deciles | 0.8481 | 0.8479 | r976, r985 |
| IPW ATE, no outcome model | +0.008984 | +0.007461 | r987, r990 |
| IPW ATE, self-normalised (Hajek) | +0.008790 | +0.007466 | r988, r991 |
| AIPW ATE, primary outcome models | +0.007496 | +0.007554 | r989, r992 |
| Δ_exp (P1), causal forest − exposure | -0.001068 | -0.001078 | r997, r1013 |

The headline under the flexible propensity is -0.001078, 95% CI [-0.001221, -0.000935] (conditional on one fitted model; r1013, r1015, r1016). The paired difference against the pre-registered propensity is -0.00000992 (SE 6.96e-06; r1025-r1026), well inside P10's pre-registered margin. So the conclusion does not depend on the propensity version — and it is this run, not P10, that shows it.

Reweighting by the flexible propensity with no outcome model at all gives an IPW ATE of +0.007461 (r990), close to the AIPW figure and well below the raw difference. The adjustment is therefore coming from the assignment side, and the outcome model agrees with it. Its top decile of e is 86.9% treated against 84.8% in the other nine deciles, which is the imbalance of §5 seen from the other direction.

## 7. P10: pooling diagnostic (logistic e-hat vs constant e = 0.85)

**Verdict: the shift is "immaterial".** Equivalence test (TOST, 90% CI) on the shift = estimate under the logistic e-hat minus the estimate under a constant e = 0.85, for each of P1-P9. The pre-registered margin is ±0.000177 (25% of the smallest Holm-family point difference (|0.00070834|); r372).

| comparison | shift | 90% CI | inside ±margin | run ids |
|---|---|---|---|---|
| P1 | -3.37e-06 | [-7.50e-06, +7.62e-07] | yes | r374-r378 |
| P2 | -3.09e-06 | [-7.94e-06, +1.76e-06] | yes | r379-r383 |
| P3 | -1.09e-06 | [-5.42e-06, +3.24e-06] | yes | r384-r388 |
| P4 | -6.81e-08 | [-7.12e-06, +6.98e-06] | yes | r389-r393 |
| P5 | +2.08e-07 | [-6.94e-06, +7.36e-06] | yes | r394-r398 |
| P6 | +2.21e-06 | [-5.02e-06, +9.44e-06] | yes | r399-r403 |
| P7 | -3.28e-06 | [-7.50e-06, +9.44e-07] | yes | r404-r408 |
| P8 | -3.00e-06 | [-7.96e-06, +1.96e-06] | yes | r409-r413 |
| P9 | -1.00e-06 | [-5.33e-06, +3.33e-06] | yes | r414-r418 |

Every one of the nine shifts' 90% CIs lies inside the margin. The **largest CI endpoint is 9.4e-06, about 5% of the margin** (the largest point shift is 3.4e-06), so the wording the pre-registration fixes for this case applies: the pooling shift is **immaterial** (r373), and pooling is therefore *not* "not shown immaterial".

What P10 does **not** show is that the result is independent of the propensity version in general. Both of its arms are nearly flat — treatment AUC 0.5088 (r019) and an e-hat spanning only 0.845897-0.875354 (r017, r018) against a constant 0.85 — so it compares two versions of almost the same number, and with an e-hat this flat AIPW is effectively regression adjustment. §6 is the version of that check with real spread in it, and it agrees.

## 8. P11: uplift@10% and @30%, and the [U] bound

Secondary, outside the Holm family; extra visits per 1,000 targeted, causal forest vs exposure ranker (subsampled data, not real incrementality). Every CI below is conditional on one fitted model.

| budget k | list | extra visits per 1,000 | 95% CI | run ids |
|---|---|---|---|---|
| 10% | causal forest | +46.1 | [+43.9, +48.3] | r419-r422 |
| 10% | exposure ranker | +55.2 | [+53.1, +57.3] | r423-r426 |
| 10% | causal forest − exposure | -9.1 | [-11.0, -7.2] | r427-r430 |
| 30% | causal forest | +19.8 | [+18.9, +20.6] | r431-r434 |
| 30% | exposure ranker | +23.6 | [+22.5, +24.6] | r435-r438 |
| 30% | causal forest − exposure | -3.8 | [-4.5, -3.2] | r439-r442 |

**The [U] bound.** Pre-registration §2 fills `[U]` in the null wording from "whatever the pre-registered P11 upper limit comes out to be". The realised upper limits of the causal-forest-minus-exposure CI are **-7.16** extra visits per 1,000 at k = 10% (r430) and **-3.15** at k = 30% (r442). The null wording is **not used** here, because the CI does not cover 0 — but the bound is stated anyway, as §8 reporting rule 1 requires all of P1-P12 to be reported: had the null wording applied it would have read "ruling out gains above -7.16 per 1,000", a bound that is itself below zero. At this budget the uplift model does not merely fail to beat the exposure list, it loses to it by 9.1 extra visits per 1,000 (95% CI [7.2, 11.0] behind).

## 9. P12: duplicates, co-reported (keep-all stays primary)

P1-P9 re-run on one row per (feature vector, treatment, visit, conversion), with its own 5-fold cross-fit: 6,357,373 rows (r443), -9.05% against keep-all. Every CI below is conditional on one fitted model.

| comparison | keep-all (primary) | dedup | dedup 95% CI | dedup p (Holm, 9) | same verdict | run ids |
|---|---|---|---|---|---|---|
| P1 (headline) causal forest − exposure | -0.001068 | -0.001141 | [-0.001291, -0.000991] | 1.18e-49 | yes | r456-r462 |
| P2 T-learner − exposure | -0.000781 | -0.000826 | [-0.000987, -0.000665] | 1.87e-23 | yes | r463-r469 |
| P3 class transformation − exposure | -0.000958 | -0.001041 | [-0.001164, -0.000919] | 1.17e-61 | yes | r470-r476 |
| P4 causal forest, RATE ≠ 0 | +0.002028 | +0.002183 | [+0.002035, +0.002331] | 1.85e-183 | yes | r477-r483 |
| P5 T-learner, RATE ≠ 0 | +0.002315 | +0.002498 | [+0.002338, +0.002659] | 7.17e-203 | yes | r484-r490 |
| P6 class transformation, RATE ≠ 0 | +0.002138 | +0.002283 | [+0.002154, +0.002412] | 3.79e-264 | yes | r491-r497 |
| P7 causal forest − response | -0.000995 | -0.001063 | [-0.001235, -0.000891] | 2.80e-33 | yes | r498-r504 |
| P8 T-learner − response | -0.000708 | -0.000747 | [-0.000930, -0.000564] | 1.16e-15 | yes | r505-r511 |
| P9 class transformation − response | -0.000885 | -0.000963 | [-0.001108, -0.000818] | 4.61e-38 | yes | r512-r518 |

Every comparison keeps its sign and its Holm verdict, and the headline moves from -0.001068 to -0.001141 — slightly *more* negative, not less. Dropping the 9.05% of rows that are copies (`c1_score_dedup_dropped_share`, r271) does not change the outcome category, so the duplicate contamination described under Departures is not what produced it.

## 10. What the CIs cover: 5 seeded refits (post hoc)

Every confidence interval on this page is **conditional on one fitted model** per learner. The cluster bootstrap resamples the test half with the fitted rankings and the cross-fitted scores held fixed, so it covers test-half sampling and not the variation from refitting a learner on a fresh training sample. The pre-registered design fits each learner exactly once (§4, §7), so that is what its CIs were always going to cover; this section measures the part they leave out.

5 fresh 1,000,000-row samples of the training half (seeds 20261301 to 20261305; r1031-r1032) were drawn, the learners refitted on each at the same library defaults, and each refit scored against the same fixed test-half AIPW scores and the same exposure ranking. The spread below is fit-to-fit variation, not a second estimate of the bootstrap SE.

| quantity | pre-registered | refit mean | SD | min | max | run ids |
|---|---|---|---|---|---|---|
| Δ_exp (P1), causal forest − exposure | -0.001068 | -0.001051 | 5.29e-05 | -0.001136 | -0.001010 | r1037-r1040 |
| RATE-Qini, causal_forest | +0.002028 | +0.002039 | 5.04e-05 | +0.001961 | +0.002080 | r1053-r1056 |
| RATE-Qini, t_learner | +0.002315 | +0.002324 | 1.09e-04 | +0.002175 | +0.002421 | r1057-r1060 |
| RATE-Qini, class_transform | +0.002138 | +0.002102 | 4.77e-05 | +0.002051 | +0.002157 | r1061-r1064 |
| RATE-Qini, exposure | +0.003096 | +0.003090 | 5.11e-06 | +0.003084 | +0.003097 | r1065-r1068 |
| Spearman ρ of a refit forest with the pre-registered one | 1 (itself) | 0.2647 | 4.12e-03 | 0.2586 | 0.2688 | r1049-r1052 |

Every refit stays negative; the least negative is -0.001010 (r1040), still about 14 bootstrap SEs below zero. The fit-to-fit SD of Δ_exp is 5.29e-05 (r1038), about 0.75 of the pre-registered bootstrap SE (7.10e-05). Adding the two in quadrature — a rough combination, not a pre-registered interval — gives about 8.85e-05, i.e. |z| about 12 instead of 15. The sign and the Holm verdict survive that; the printed precision is nonetheless better than the method comparison deserves.

What the refits do expose is that the fitted model is unstable. A refit forest's priorities correlate with the pre-registered forest's at Spearman 0.2647 on average (r1049): it is close to a different ranking every time it is fitted, while its value against the exposure ranker barely moves. Every claim on this page is therefore about *these fitted learners, at library defaults, on a 1,000,000-row sample* — not about causal forests or T-learners as methods.

## 11. The same forest with grf's local centering (post hoc)

The pre-registered learner is **econml CausalForest at library defaults, without grf's local centering**. R's grf residualises the outcome and the treatment on the features before it splits; econml's `CausalForest`, fitted directly on (X, T, Y), does not. The pre-registration's phrase "causal forest (econml's grf implementation)" names the right family but suggests the centring, so the label above is the one used wherever this page names the learner.

One centred variant was fitted post hoc on the **same** 1,000,000-row training sample (seed 20261222) and scored against the **same** fixed test-half AIPW scores and the same exposure ranking: econml CausalForestDML: grf-style local centering (LightGBM nuisances, 5-fold, discrete treatment) in front of the same honest causal forest, cv = 5, 100 trees. The difference between the two rows below is the local centering and nothing else.

| variant | RATE-Qini | Δ_exp vs exposure | 95% CI on Δ_exp | run ids |
|---|---|---|---|---|
| pre-registered: econml CausalForest at library defaults, without grf's local centering | +0.002028 | -0.001068 | [-0.001207, -0.000929] | r1073, r1080, r1081 |
| centred: econml CausalForestDML | +0.002203 | -0.000892 | [-0.001032, -0.000753] | r1072, r1076, r1077, r1078, r1079 |
| centred − pre-registered (paired) | +0.000176 | +0.000176 | [+0.000042, +0.000310] | r1082-r1083 |

Local centering helps, and by more than its own paired SE (+0.00017575, SE 6.84e-05, z = 2.57; r1082-r1083). Because the exposure term is common to both, that improvement in Δ_exp is exactly the improvement in RATE-Qini. But it closes only about 16% of the gap to the exposure ranker, and the centred forest still loses to exposure by -0.000892, 95% CI [-0.001032, -0.000753] (conditional on one fitted model; r1076, r1078, r1079). The two forests' priorities correlate at Spearman 0.6124 (r1075). So the missing local centering is a labelling and quality point about the pre-registered configuration; it is not the explanation of the headline.

Both Δ_exp lines in that table are recomputed with B = 200 resamples so that the paired difference between them is computed on shared resamples. They are a sensitivity, not a replacement for the pre-registered rows cited in §1 and §3; where the two disagree in the last digits, the pre-registered rows stand (the recomputed pre-registered Δ_exp is -0.001068, SE 7.25e-05).

## 12. What the simulation licenses, and the §6a sentence that was wrong

Pre-registration §8 reporting rule 5 restates §6a's limitation **wherever Δ_exp is reported as positive**, and §6a gives the reason a negative result would need no such restatement:

> "A negative or null Δ_exp is unaffected, because S6a validated the negative direction."

**That sentence is wrong, and this page corrects it.** The project's own simulation measures both worlds at n = 200,000 with 20 seeds each. In S6a, where exposure drives all the variation, 100% of seeds give a negative Δ_exp (r195). In S6b, where the effect **does** vary beyond exposure, 95% of seeds still give a negative Δ_exp (5% land above zero; r197). A negative Δ_exp is therefore about as likely in the world §6a wanted to rule out as in the world it wanted to confirm, so it cannot tell them apart. §6a confuses "the test can come out negative when exposure drives everything" with "a negative result shows that exposure drives everything".

The committed `plans/preregistration.md` is **not** edited. It is the pre-registration, and the record of what was fixed in advance is worth more than a tidy document; the correction lives here and under Departures.

What the simulation did and did not establish (`results/sim_report.md`, run ids r189-r197, r240-r250):

- **S1-null PASS** (2 of 20 seeds, bar ≤ 2, r189): the method does not manufacture heterogeneity where there is none, so P4-P6's wins are not an artefact of the estimator.
- **S6a PASS** at both sizes (mean Δ_exp −0.00076 at n = 20,000, **−0.00155 at n = 200,000 with 100% of seeds below 0**; r190, r191, r194, r195): the estimand does come out negative when exposure drives all the variation. That establishes the sign is *reachable* in that world, which is weaker than it reads.
- **S6b FAIL** at both sizes (mean Δ_exp −0.00024 at 20,000, −0.00105 at 200,000; r192, r193, r196, r197), with no bug found in a bounded check (`sim_s6b_bugcheck_verdict = 0`, r240): at the sizes a laptop-bound simulation can afford, the fitted forest cannot beat ranking by exposure even when the effect also varies beyond exposure, although the oracle ranking can. Both signs of Δ_exp therefore carry this caveat, not only a positive one.

So this analysis cannot distinguish "the ad's effect genuinely does not vary beyond exposure" from "a causal forest at this signal level, fitted at library defaults, cannot find the variation that is there". §10's refit spread and §11's centred variant both point the same way: the fitted model, not the estimand, is the weak part.

The evaluation JSON carries `s6b_limitation_applies = false`. That field records §8 rule 5's mechanical condition (Δ_exp is not positive) and nothing more. It is a record of the rule, not a finding about the limitation, which applies here.

The learner wording that follows from all of this is in §2, labelled post hoc; it is not a pre-registered sentence and is not offered as one.

## 13. Departures from the pre-registration

Every fixed value in `plans/preregistration.md` was used as committed: B = 500 (§4; r275), the 6,989,796-row test half of the seed-20261222 grouped split (§4; r001, r002), learners fitted on a matched 1,000,000-row sample of the training half at library defaults (§4, §7; r266-r268, realised treated share 0.850039), RATE-Qini on AIPW scores with 5-fold cross-fitted nuisance models inside the test half (§4), the cluster bootstrap over the feature hash with resamples shared across rankers (§4), two-sided z-tests, Holm at α = 0.05 over the family of 9 (§4), the L2-logistic + isotonic propensity clipped at 0.845897/0.875354 (§7; r017, r018), P10's constant arm at e = 0.85 exactly (§7), `visit` as the primary outcome under ITT (§4), and no tuning (§7).

**These are departures, or decisions taken after the data were seen. They are listed here rather than argued for somewhere else on the page:**

1. **Negative over Mixed: a precedence decided after unblinding.** §2 gives no precedence between its four categories, and Mixed's first clause — "learners beat random but not exposure" — is literally satisfied here: 3 of 3 uplift learners beat random (P4-P6) and 3 of 3 lose to exposure (P1-P3). The rule that resolves the overlap in favour of Negative was written after the numbers existed, for the three reasons in §1. The argument stands, but the resolution is a judgement, not a pre-registered rule. Had Mixed been chosen, its wording would have added "Pooling is then 'not shown immaterial'", which the pre-registered P10 test contradicts (§7).
2. **Every number labelled "post hoc" was computed after the result was known** and is a sensitivity, not a pre-registered result: the grouped cross-fit (§5), the flexible propensity (§6), the seeded refits (§10) and the centred forest (§11). None of them changes a pre-registered estimate, sign, CI or verdict. They exist because the earlier write-up made four claims the pre-registered runs do not support, listed in §5, §6, §10 and §11.
3. **The pre-registration's §6a sentence on negative results was wrong** (§12). The sentence stands unedited in the committed file; the correction is on this page, and the wording in §2 is labelled post hoc rather than offered as pre-registered.
4. **"Before the test half was read" is restated.** The pre-registrations were committed before any model or comparison used either test half, which is what the gate and its acceptance test enforce. They were not committed before any number from the files had been seen: the A0 profile (r004-r016) and the propensity diagnostics (r017-r021) are training-half facts, and the companion trial's arm-level turnout replication was computed on its whole public file. The proof is about models and comparisons, not about never having looked.
5. **The grouped cross-fit exists and was deliberately not used for the headline.** §7 of the pre-registration fixes `sklearn.KFold(shuffle=True)` for the in-test-half cross-fit, so the primary arm keeps it even though it does not group feature-vector twins. §5 reports `GroupKFold(5)` as a labelled sensitivity (it moves nothing). Switching the primary arm would have been a departure from a committed document.

Departures specific to the companion voter-mailer trial are listed with that trial's results.

Three things that could be mistaken for departures, and are not:

1. **"grf" is econml's `CausalForest`, not R's grf.** Named in advance in §1 and in a decision recorded before either test half was used. What that configuration does and does not do is §11.
2. **P4-P6 test RATE against 0 rather than against the fitted random ranker's realised RATE.** §5 of the pre-registration says "RATE ≠ 0" and names random targeting as the comparator, because RATE already encodes random targeting as zero; its §6 operationalised the identical wording for S1-null the same way. The fitted random ranker is still reported, with its CI, in §3.
3. **A2 (evaluating mega-clusters separately) was not run.** §4 fixes `mega_excluded_share = 0.0` (r003): no feature vector in Criteo v2.1 exceeds 1,000 rows, so the trigger ("if it exceeds 1%") was never met and the item is moot.

## 14. Standing sentences and data facts (plan §6)

Printed wherever these numbers are, as §3 requires:

- **No user ID.** "Grouping prevents leakage between identical rows but does not identify users, so CIs may be too narrow if users recur with different vectors." The clusters in this bootstrap are feature vectors, not people; nothing here is a statement about a user.
- **The cluster bootstrap is close to an iid row bootstrap.** Those feature-vector clusters are tiny: 79.9% of training-half rows sit in a singleton cluster, 20.1% in clusters of 2 to 10 rows, 0.004% in clusters of 11 to 100, and none in a cluster above 100 (r007-r011). Because the 50/50 split groups by the feature hash, a cluster lies wholly inside one half, so the same bound holds here. Post hoc, the feature-hash-clustered SE of the raw difference in visit rates is 2.23e-04 against an independent-rows SE of 2.07e-04, about 8% wider (r910-r911). So the clustering buys very little and the caveat above is the whole of it; at |z| ≈ 15 the headline would need more than a fivefold inflation of its SE to change sign.
- **Flat propensity.** "With an e-hat this flat, AIPW is effectively regression adjustment." Treatment AUC 0.5088 (r019) and an e-hat spanning 0.845897-0.875354 (r017, r018) leave almost nothing for the inverse-propensity term to do, which is also why P10 came out immaterial — and why P10 is a weak check (§6, §7).
- **Exposure is post-treatment.** The exposure ranker predicts P(exposed | x, T = 1) from *training-half* rows and is used only as a list a buyer could build without a trial. No exposed-vs-unexposed comparison of treated users is made anywhere; that comparison is banned by §5.
- **ITT with 3.6% one-sided exposure** (`exposure_rate_t = 0.036002`, r016): the headline is an intention-to-treat contrast on bid-on users, 96.4% of whom never saw the ad. What that costs a design: about 770x more users must be screened than in an idealised triggered design (r163). That figure is a model-based approximation, roughly 1/p² with p = 3.6%, and no confidence interval is given for it, because it is a modelling approximation rather than a sampling estimate; it assumes equal outcome variance in the triggered and ITT populations, and that losing an auction does not itself change behaviour. See `results/design_costs.md`.
- **Duplicates.** 1,259,545 exact duplicate rows, 9.0% of the file (r005); keep-all is primary and dedup is co-reported (§9).
- **No timestamp**, so CUPED proper is simulation-only (r166).
- **Licence and label.** Diemert, Betlei, Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0. Every number on this page is "subsampled data, not real incrementality"; published aggregates carry CC BY-NC-SA in `data/LICENSE`, code is MIT, and no rows, feature vectors, per-row scores or trained models leave `data/processed/`.

## 15. In one line (plan §5's wording, filled from the result)

The negative wording is the one that applies; §8 reporting rule 2 says it is filled from the result, not chosen.

> "Built a known-truth simulation (6 scenarios, including no-difference and exposure-only cases) to check 3 uplift models before trusting them. Then tested them on 6,989,796 held-out rows of Criteo's public, subsampled ad trial. The top-10% targeting from the causal forest gave 46.1 extra visits per 1,000 users (95% CI 43.9 to 48.3), against 55.2 (95% CI 53.1 to 57.3) from simply targeting users most likely to see the ad: exposure likelihood alone targeted better. The same project's simulation shows this design could not have told that apart from a world where the effect does vary beyond exposure."

Supporting numbers: r419, r421, r422 (causal forest @10%), r423, r425, r426 (exposure @10%), r309 (Δ_exp), r189-r197 (the simulation). The interval is conditional on one fitted model (§10).

## 16. Provenance

- Evaluation JSON: `results/c1_eval.json` (B = 500, seed 20261222, rate method `qini`, 2.98 h).
- Post hoc result files: `results/sens_crossfit.json`, `results/sens_propensity.json`, `results/refit_c1.json`, `results/refit_c1_centred.json` — each labelled "post hoc", each listed under Departures.
- Scores: `data\processed\c1_scores.parquet` and `data\processed\c1_scores_dedup.parquet` — per-row artefacts that stay under `data/processed/` and are never published.
- Pre-registration: `plans/preregistration.md`, committed before any model or comparison used either test half; `upl.gate.require_preregistered` guards every module that reads it. Its §6a sentence on negative results is corrected in §12; the sentence is not edited.
- This category: `criteo_outcome_category = -1` (negative), r519.
- Ledger rows for every number above: r275 onward, arm `c1:criteo`, in `results/experiments.csv`.

_subsampled data, not real incrementality. Diemert, Betlei, Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0._
