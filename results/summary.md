# Summary: uplift / causal readout (one page)

_Criteo: subsampled data, not real incrementality; features are anonymous (Diemert, Betlei,
Renaudin & Amini 2018, AdKDD, CC BY-NC-SA 4.0 — see `results/LICENSE-criteo-aggregates.md`).
Michigan: a re-analysis of Gerber, Green & Larimer (2008); heterogeneity in this trial was first
shown by Künzel et al. (2019); aggregates only, individual file never re-hosted._ Full narrative:
`results/readout.md`. Everything below is a pointer, not a new number. Rows marked "post hoc"
were computed after the pre-registered results were known and change no pre-registered estimate,
sign, interval or verdict; they are logged under `fx_` metric names.

## Criteo — outcome: NEGATIVE (`criteo_outcome_category = -1`, run r519)

| number | value | run id |
|---|---|---|
| Δ_exp (headline, causal forest − exposure) | -0.001068, 95% CI [-0.001207, -0.000929] | r309 |
| causal forest RATE-Qini | +0.002028 | r280 |
| exposure ranker RATE-Qini | +0.003096 | r292 |
| response ranker RATE-Qini | +0.003023 | r296 |
| random RATE-Qini (CI covers 0) | +0.000070 | r300 |
| uplift@10%, causal forest vs exposure | +46.1 vs +55.2 per 1,000 | r419, r423 |
| P10 pooling shift (immaterial) | largest CI endpoint 9.4e-06, about 5% of the 1.8e-04 margin | r372, r399-r403 |
| P12 dedup headline (same sign, same verdict) | -0.001141 | r456 |
| AIPW ATE vs raw visit-rate difference (post hoc) | +0.007496 vs +0.010430 — a 28% gap, about 14.2 SE, traced to covariate imbalance, not fold leakage | r909, r912, r917, r918 |
| 5 seeded refits, Δ_exp spread (post hoc) | SD 5.29e-05, every refit stays negative | r1038 |
| centred forest, grf-style local centering, Δ_exp (post hoc) | -0.000892, a +0.000176 paired improvement | r1072, r1076 |
| test half size | 6,989,796 rows | r002 |

The causal forest here is `econml`'s `CausalForest` at library defaults, without grf's local
centering; every CI above is conditional on that one fitted model per learner.

## Michigan — outcome: NULL (only row of the pre-registered four that is literally satisfied)

| number | value | run id |
|---|---|---|
| M1 (headline, causal forest − likely voters) | -0.002188, 95% CI [-0.005023, +0.000647], Holm p = 0.261 | r546 |
| M2 (causal forest, RATE ≠ 0) | +0.002519, 95% CI [+0.000328, +0.004710], Holm p = 0.073 | r554 |
| M3 (T-learner − likely voters) | +0.001148, Holm p = 0.415 | r562 |
| [U] bound (null wording), post hoc paired difference @20% budget | about +11 extra votes per 1,000 (point -8.48, CI [-29.45, +11.28]) | r859-r861 |
| budget @20%, causal forest vs likely voters vs random targeting (expected, post hoc) | 97.0 / 105.4 / 84.5 per 1,000 | r636, r641, r887 |
| random check (post hoc): the single pre-registered draw's percentile among 500 fresh orderings | 2.2nd percentile — an unlucky draw, not a property of random targeting | r890 |
| ATE (AIPW, Neighbors − Control) | +0.0845 (8.45 pp; Gerber et al. report +8.1 pp) | r528 |
| likely-voter list, two lowest vote-history bands | fewer than 100 (suppressed), or too few to publish separately | — |
| 10 seeded refits, M1 spread (post hoc) | SD 2.89e-04, every refit stays negative | r895 |
| test half size | 114,725 people, 59,959 households | r521, r523 |

The two lowest vote-history bands are suppressed together (complementary suppression), so neither
value is recoverable by subtracting the published cells from the published list size.

## Design costs

| number | value | run id |
|---|---|---|
| peeking, 10 looks, no correction vs O'Brien-Fleming | 19.3% → 5.2% false positives | r157, r158 |
| 85/15 split inflation vs 50/50 | 1.96x | r161 |
| exposure dilution (3.6% exposed) | about 770x more users under ITT, a model-based approximation (roughly 1/p² with p = 3.6%), no CI | r163 |
| CUPED variance reduction (simulated ρ=0.5) | 24.9% (theory 25.0%) | r166 |

## Simulation validation

| expectation | verdict | run id |
|---|---|---|
| S1-null (no learner over-claims when there is no effect) | PASS (2 of 20 seeds) | r189 |
| S6a (Δ_exp < 0 when only exposure varies) | PASS at n=200k (100% of seeds below 0) | r194 |
| S6b (Δ_exp > 0 when effect also varies) | FAIL at n=200k (power limit, no bug: r240) | r196 |

## What this page leaves out

A plain-language summary of both results lives in `results/readout.md` ("In three lines"); this
page is a technical reference, not a pitch. A handful of
leftover smoke-test outputs under `data/processed/` (gitignored, a few hundred MB) are not listed
here because none of them affects a published number.

_No new numbers were computed for this page; every value above already exists in
`results/experiments.csv`, `results/c1_eval.json`, `results/michigan/michigan_eval.json`,
`results/criteo_readout.md`, `results/readout.md`, `results/design_costs.md`,
`results/sim_report.md`, or the post hoc files they link to._
