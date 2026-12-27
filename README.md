# Who gets the letter? Two trials, two answers

Companies spend money on letters, coupons and ads that go to people who would have bought or
acted anyway. A better list would send the message only to the people it actually changes. This
project tests whether a prediction model (an "uplift model") can build that list, using two
public randomised trials in which people were mailed a letter or shown an ad at random: an
online ad trial (14 million subsampled rows, anonymised features) and a 2006 voter-turnout letter
(about 230,000 people). The test was pre-registered. I wrote down the comparisons and the exact
wording of every outcome and committed them to this repository before reading either trial's
held-out half, and I checked the method first on simulations where the answer is known.

![First screen of the local demo page: the heading "Who gets the letter?", the standing labels
for both trials, and a section headed "The answer" reading "In two public randomised trials, a
targeting model did not beat the simple list. Ad trial: the simple rule won. Voter letter: no
clear winner.", above two verdict cards tagged "NO CLEAR WINNER (pre-registered outcome: null)"
for Michigan and "SIMPLE RULE WON (pre-registered outcome: negative)" for
Criteo.](docs/img/demo-first-screen.png)

**In both trials, the simple list an organisation would build anyway did as well as the model or
better.** On the ad trial, a list of "who is likely to see the ad anyway" beat every uplift model
tested, by a wide margin. On the Michigan letter trial, the model and a campaign's own "likely voters"
list were statistically indistinguishable. Neither trial shows the fancier model ahead. For a
marketing team, the practical point is to check a targeting model against the list you already
have before paying for it. Sometimes the message works on nearly everyone, and then the right move
is to mail broadly.

- Criteo's online ad trial (14M subsampled rows, anonymised features): does an uplift model
  pick users who gain more from being shown the ad than simply targeting the users most likely
  to see it anyway?
- The 2006 Michigan "Neighbors" voter-mailer trial (Gerber, Green & Larimer, 2008; CC0):
  does the same kind of model pick people who gain more from the letter than a campaign's own
  "likely voters" list?

Full narrative: [`results/readout.md`](results/readout.md). One-page version with every number
and its run id: [`results/summary.md`](results/summary.md). Technical walkthrough of the method:
[`docs/HOW-IT-WORKS.md`](docs/HOW-IT-WORKS.md). Demo page: https://farrellsid.github.io/uplift-readout/ (source: `docs/index.html`, with its data in
`docs/assets/`).

Everything below between the two HTML comments is checked by `tools/check_readme.py`: every
line with a number cites the run id in `results/experiments.csv` it came from.

<!-- results:start -->

## Results

### Criteo outcome: **negative** [run:r519]

The exposure ranker (who's likely to see the ad) out-targets every uplift model tested. The
uplift models do beat random, but they lose to the comparator that matters. Every CI below is
conditional on one fitted model per learner; `results/readout.md` measures the fit-to-fit
spread from five fresh refits and a centred-forest sensitivity.

| number | value | run |
|---|---|---|
| headline Δ_exp (causal forest − exposure ranker) | -0.001068, 95% CI [-0.001207, -0.000929] | [run:r309] |
| causal forest RATE-Qini | +0.002028 | [run:r280] |
| exposure ranker RATE-Qini | +0.003096 | [run:r292] |
| random ranker RATE-Qini (CI covers 0) | +0.000070 | [run:r300] |
| uplift@10%, causal forest vs exposure ranker | +46.1 vs +55.2 extra visits per 1,000 | [run:r419] [run:r423] |
| test half | 6,989,796 rows | [run:r002] |
| AIPW ATE vs raw visit-rate difference (post hoc) | +0.007496 vs +0.010430: a 28% gap, about 14.2 SE, traced to covariate imbalance between arms, not fold leakage | [run:r909] [run:r912] [run:r917] [run:r918] |

### Michigan outcome: **null** (the likely-voter list is as good)

The causal forest does not out-target a campaign's own "likely voters" list, although the two
lists pick visibly different people. Every CI below is conditional on one fitted model; ten fresh
refits in `results/readout.md` keep the headline negative every time.

| number | value | run |
|---|---|---|
| headline M1 (causal forest − likely voters) | -0.002188, 95% CI [-0.005023, +0.000647] | [run:r546] |
| M2 (causal forest, RATE vs 0) | +0.002519, 95% CI [+0.000328, +0.004710] | [run:r554] |
| budget@20%: causal forest / likely voters / random targeting (expected, post hoc) | 97.0 / 105.4 / 84.5 extra votes per 1,000 | [run:r636] [run:r641] [run:r887] |
| causal forest minus likely voters @20% (post hoc paired difference) | -8.48, 95% CI [-29.45, +11.28]: this is what rules out a gain above about 11 per 1,000 at this budget | [run:r859] [run:r860] [run:r861] |
| ATE (AIPW, Neighbors − Control) | +8.45 pp (Gerber et al. report +8.1 pp) | [run:r528] |
| test half | 114,725 people, 59,959 households | [run:r521] [run:r523] |

The single pre-registered random ordering scored 72.7 per 1,000 [run:r646], but that draw sits at
only the 2.2nd percentile of 500 fresh random orderings [run:r890]. It was an unlucky draw and
says little about random targeting itself, so the table above shows the expectation instead.

### Design costs

| number | value | run |
|---|---|---|
| 10 interim looks, no correction vs O'Brien-Fleming | 19.3% vs 5.2% false positives | [run:r157] [run:r158] |
| 85/15 split needs vs a 50/50 split, same power | 1.96x the users | [run:r161] |
| exposure dilution (only 3.6% of "treated" users exposed) | about 770x more users under ITT, a model-based approximation (roughly 1/p² with p = 3.6%), no CI | [run:r163] |

### Simulation checks (run before either real test half was read)

| check | verdict | run |
|---|---|---|
| S1-null: an uplift learner doesn't over-claim with no real effect | PASS, 2 of 20 seeds | [run:r189] |
| S6a: Δ_exp negative when only exposure varies | PASS, 100% of seeds at n=200,000 | [run:r194] |
| S6b: Δ_exp positive when the effect also varies | FAIL, a documented power limit, not a bug ([run:r240]) | [run:r196] |

<!-- results:end -->

## Pre-registration

Both pre-registrations were written before any model or comparison used either test half, and
are kept exactly as they were committed:

- `plans/preregistration.md` (Criteo): SHA-256
  `97b501aa3ae3b7651e75909a5ba072ca6e9e40415857f4dfb624865b0ad68cd6`
- `plans/prereg-michigan.md` (Michigan): SHA-256
  `4a631bbaa7a84b4cf8f9af123a3a3a3406b8d44c69d05bb6e9b14815159854f1`

The full development history, with timestamps, is kept privately and is available on request.

## How to reproduce

No data is committed to this repository (`data/` is gitignored). Both sources are public and
pinned by hash:

**Criteo v2.1.** Pulled from Hugging Face `criteo/criteo-uplift`, revision `2424920019e4`. The
loader verifies SHA-256 before any run:
- `criteo-research-uplift-v2.1.csv.gz`: sha256 `2716e1bf…`
- `criteo-uplift-v2.1.parquet`: sha256 `d88944c9…`

Full hashes are in `data/raw/SHA256SUMS.txt`. The official `ailab.criteo.com` link redirects to a
dead host; use the Hugging Face revision above. Place both files under `data/raw/`.

**Michigan 2006 social-pressure trial.** Yale Dataverse, doi:`10.60600/YU/CGMWNW`. Dataverse's own
file is named `GerberGreenLarimer_APSR_2008_social_pressure.dta`; this repository's loader
expects it renamed locally to `social_pressure.dta` after download (CC0). SHA-256 in
`data/raw/michigan/sha256.txt`. The individual file is never re-hosted or committed by this
repository. Download it yourself from the DOI above and verify the hash before placing it,
renamed, under `data/raw/michigan/`.

**Environment.** Python 3.11, dependencies: numpy, pandas, pyarrow, scipy, scikit-learn,
LightGBM, econml 0.17.1, matplotlib, pytest (all MIT/BSD-licensed; the project uses no paid
APIs).

**Running the pipeline**, in order (each is `python -m upl.<module> <subcommand>`; see
`docs/HOW-IT-WORKS.md` §10 for the module map):

1. `upl.data verify`: hash-check the raw files.
2. `upl.split criteo` / `upl.michigan split`: build the 50/50 grouped splits.
3. `upl.profile criteo` / `upl.michigan profile`: descriptive checks, propensity model.
4. `upl.sim run`: the known-truth simulation (no real data; run before committing anything).
5. Commit `plans/preregistration.md` and `plans/prereg-michigan.md`: nothing past this point
   runs without them (`upl.gate`).
6. `upl.c1 fit` / `upl.c1 score` / `upl.c1 eval`: Criteo headline result.
7. `upl.mich run`: Michigan headline result.
8. `upl.report criteo`: the Criteo outcome-category decision.
9. `upl.demo build`: the local demo page, from already-committed results only.

The acceptance suite (`tests/acceptance/`, hand-computed values, independent of this
implementation) and unit tests run with `pytest -q`.

## What I would do next

- Re-run S6b at the real 1,000,000-row fit size. The simulation that checks whether a
  negative Δ_exp can tell the two worlds apart currently fits a learner on a hundredth or less of
  the real training size. Running it at the real size would sharpen today's reading without
  changing it. It takes hours of compute on a shared laptop, which is why I didn't do it in this
  pass.
- Turn "extra per 1,000" into money. Nothing here attaches a cost per letter or ad, or a
  value per extra visit or vote. A real budget decision needs both, and the budget curves in
  `results/readout.md` are the raw material for it.
- Group the cross-fit folds by cluster. The 5-fold nuisance cross-fit inside each test half
  is not grouped by the feature hash (Criteo) or by household (Michigan), so a duplicated row or
  a housemate can land in a fold whose nuisance model was fitted on its twin. A grouped-fold
  sensitivity run post hoc on Criteo moved nothing (`results/readout.md` §2). The cleaner fix is
  to build the grouping into the design next time, Michigan included.
- Build the Michigan household-level secondary ranking. The addendum allowed a
  household-level ranking, reported per 1,000 letters, "if cheap". It needed its own bootstrap,
  so I skipped it this time. It is the most direct way to get a second read on the same trial.
- Pre-register the centred forest next time. The causal forest here is `econml`'s
  `CausalForest` at library defaults, which leaves out grf's local centering step. A
  centred `CausalForestDML` variant, checked post hoc, ranked slightly better on Criteo. Making
  it one of the pre-registered learners next time, instead of a sensitivity added afterward,
  would settle whether that gap is real.

## How this was built

Built with AI coding assistance (Claude). I chose the questions, made the design calls and
checked the results.

## Licences

- **Code**: MIT (`LICENSE`).
- **Criteo results**: subsampled data, not real incrementality; features are anonymous. Cite
  Diemert, Betlei, Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD
  & TargetAd workshop, KDD 2018. Data and published aggregates: CC BY-NC-SA 4.0
  ([`results/LICENSE-criteo-aggregates.md`](results/LICENSE-criteo-aggregates.md)).
- **Michigan results**: a re-analysis of Gerber, Green & Larimer (2008); heterogeneity in this
  trial was first shown by Künzel et al. (2019). Source data: Yale Dataverse, CC0. Published
  aggregates only: no cell under 100, never `hh_id`/`cluster`/`yob`/any id, no individual file
  re-hosted, non-partisan wording throughout, not presented as a campaign targeting tool, and the
  trial's backlash was not measured (stated on every page that touches it).

Treating this portfolio use as non-commercial for the Criteo licence is a judgement call, not
legal advice.
