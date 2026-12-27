# Design costs (peeking, O'Brien-Fleming, 85/15, MDE, exposure dilution, CUPED)

_Criteo panel: subsampled data, not real incrementality; features are anonymous. Diemert, Betlei,
Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD & TargetAd workshop,
KDD 2018; CC BY-NC-SA 4.0._

Everything below is a property of the trial's **design** (allocation ratio, number of interim
looks, arm sizes, compliance rate) or a pure simulation. The exposure-dilution bootstrap uses
`exposure`/`treatment` from the training half of the 50/50 grouped split only (seed 20261222);
nothing here reads the pre-registered test half, so no gate call was needed (`upl.design`,
`upl.peeking`, `upl.costs`, `upl.cuped` are all absent from `tests/acceptance/test_gate.py`'s
static scan). Aggregates only; no rows, feature vectors, or per-row scores.

## 1. Peeking inflation (plan E1)

**This is a known result reproduced here as a check on this project's own simulation code, not
a new finding about Criteo's design:** repeated significance testing inflates false positives,
and a group-sequential boundary controls them, are textbook facts (O'Brien & Fleming 1979). The
numbers below confirm this codebase's Monte Carlo and boundary-calibration code reproduces them,
at Criteo-like arm sizes.

K = 10 equally spaced interim looks, two-sided z-test, under the null of no effect. "Naive" is
a fixed z = 1.96 critical value checked at every look (no correction); "OBF" is an
O'Brien-Fleming boundary, calibrated by Monte Carlo (200,000 draws, seed 20261222) so its
family-wise two-sided false-positive rate is 5% (see `upl.design.obf_bounds` and the "OBF
calibrated by simulation, not the exact alpha-spending integral" decision below).

| metric | value | run id |
|---|---|---|
| peeking_fpr_naive_k10 (Gaussian) | 0.19307 (19.3%) | r157 |
| peeking_fpr_obf_k10 (Gaussian) | 0.05196 (5.2%) | r158 |
| peeking_fpr_naive_k10_criteo (binary, Criteo rates) | 0.19246 (19.2%) | r159 |
| peeking_fpr_obf_k10_criteo (binary, Criteo rates) | 0.05083 (5.1%) | r160 |

The binary simulation uses the real test-half n (6,989,796 rows, r002), the observed 85/15
split (treat_share 0.8500385, r013) and the overall marginal visit rate implied by the
observed per-arm rates (0.85 x 0.048579 + 0.15 x 0.038325 = 0.04704, i.e. "about 4.7%"), applied
equally to both arms since the simulation is run under the null. The Gaussian (abstract
Brownian-motion) and binary (two-proportion, Criteo's real arm sizes) forms agree to within
0.1pp at both K=10 naive and K=10 OBF, confirming the normal approximation is accurate at these
arm sizes.

O'Brien-Fleming boundary at K=10 (Z-scale, decreasing with each look):
6.582, 4.654, 3.800, 3.291, 2.943, 2.687, 2.488, 2.327, 2.194, 2.081.

**Calibration vs. evaluation draws (m7).** `upl.design.obf_bounds` calibrates this boundary
against its own fixed internal Monte Carlo draw (200,000 draws, seed 20261222, independent of
any caller-supplied seed, so it cannot be tuned per call). `upl.peeking.run` then measures the
calibrated boundary's false-positive rate with a *different* draw (100,000 draws, seed 20261223
for the Gaussian row above): calibration and evaluation do **not** share draws. The calibration
targets exactly 5%; the evaluation measures 5.2%, a 0.2 percentage-point gap. At 100,000-200,000
draws the Monte Carlo SE on a proportion near 5% is about 0.05pp, so the gap is about 4 Monte
Carlo SE -- larger than a fresh independent draw would usually give. This is left unexplained
here; no re-run was done to chase it.

![Peeking inflation: naive vs O'Brien-Fleming](peeking_fpr_curve.png)

**In one sentence:** "...checking results at 10 interim looks raised
false positives from 5% to **19.2%**, and an O'Brien-Fleming boundary held them at **5.1%**"
(binary simulation at Criteo's own rates, r159-r160; the abstract Gaussian form above gives
19.3%/5.2%, r157-r158).

## 2. Sample-size costs (plan E4)

| metric | value | run id |
|---|---|---|
| split_inflation (at observed treat_share = 0.8500385) | 1.9612x | r161 |
| mde_visit (at the real test-half arm sizes) | 0.0628 pp (0.0006284 abs) | r162 |
| dilution_factor (point estimate, 1/p^2 approximation) | about 770x | r163 |

**85/15 split inflation.** At Criteo's observed 85/15 allocation, the same MDE needs
`split_inflation(0.8500385)` = **1.9612x** the total users a balanced 50/50 design would need
(0.25 / (p(1-p)), minimised at p=0.5). Matches the plan's stated "1.96x" almost exactly; the
small difference is because the plan's headline number uses the design value 0.85 while this
run uses the slightly different observed training-half share (0.8500385).

**MDE for visit.** At the real test-half arm sizes (n1 = 5,941,596 treated, n2 = 1,048,200
control, from n_test_rows = 6,989,796 and the observed 85/15 split) and the overall visit rate
(4.70%) as the common-variance assumption under H0, two-sided alpha = 0.05, power = 0.80, the
smallest detectable difference in visit rate is **0.0628 percentage points** (absolute 0.0006284).
This is far below the actual observed gap (visit_rate_t - visit_rate_c = 4.858% - 3.832% =
1.03pp, r014-r015), i.e. Criteo's real trial is comfortably powered for an effect of this size;
the number quantifies how small an effect this design *could* have detected, not whether it did.

**Exposure dilution (m6).** Only `exposure_rate_t` = 3.600% of treated users were actually
exposed (saw the ad; r016, training half). Under one-sided-noncompliance / complier-mean logic
(the ITT effect equals exposure_rate times the effect on the exposed, so an ITT test must
detect an effect `exposure_rate` times smaller than a design that only enrolled exposed users
would need to), the users needed under ITT scale as `1 / exposure_rate^2` relative to an
idealised "triggered" design that only randomises users who would be exposed. At the observed
exposure rate this is **about 770x, a model-based approximation (roughly 1/p^2 with
p = 3.6%)**, not a sampling estimate, so **no confidence interval is given** for it here (a
bootstrap CI over the training half's feature-hash clusters, B=500, is logged at r163-r165 in
`results/experiments.csv`, but it only captures sampling error in the exposure rate, not the
uncertainty in the two assumptions below, and would overstate this figure's precision if
published beside it). The approximation rests on two assumptions neither of which Criteo's data can test
directly, so both are stated rather than verified: (1) **a lost auction does not itself change
the user's behaviour** (the standard one-sided noncompliance assumption: non-compliers have no
treatment effect); (2) **equal outcome variance in the triggered and the ITT populations** (the
1/p^2 derivation assumes the per-user outcome variance used for the triggered design's power
calculation is the same as the ITT population's).

**In one sentence:** "Its 85/15 split needs **1.96x** the users of a
50/50 split. Because only **3.6%** of 'treated' users saw the ad, about **770x** more users must
be screened than in an idealised triggered design -- a model-based approximation (roughly 1/p^2
with p = 3.6%), assuming equal outcome variance between the triggered and ITT populations and
that a lost auction does not affect the user. No CI: the figure is a modelling approximation,
not a sampling estimate."

## 3. CUPED variance reduction (plan E3)

**This is a known result reproduced here as a check on this project's own simulation code, not
a new finding:** CUPED's variance reduction equals rho^2 in the population is a textbook
identity (Deng et al. 2013). The number below confirms this codebase's implementation of it
agrees with the closed form, on simulated data; it says nothing new about Criteo.

Criteo has no timestamp, so there is no real pre-period covariate; CUPED is demonstrated on
simulated pre-period data only (plan §6, "Other constants"). A standard-normal pre-period
covariate X and post-period outcome Y are simulated with a stated population correlation rho,
and the CUPED-adjusted outcome Y' = Y - theta(X - mean(X)), theta = Cov(X,Y)/Var(X), is compared
to the unadjusted Y.

| metric | value | run id |
|---|---|---|
| cuped_var_reduction (at stated rho = 0.5, n = 200,000) | 0.2488 (24.9%) | r166 |

Theory: the variance reduction equals rho^2 exactly in the population (0.25 at rho = 0.5); the
simulated value (0.2488) matches to within Monte Carlo noise at n = 200,000. The curve below
shows the simulated reduction against the theoretical rho^2 line across rho = 0.0 to 0.9.

![CUPED variance reduction vs pre/post correlation](cuped_var_reduction.png)

**In one sentence (an extension, not claimed here because it is out of this project's scope):**
"a simulated pre-period covariate correlated at rho = 0.5 with the outcome would cut variance by
24.9%" -- stated as a simulation result, not a claim about Criteo's real (nonexistent)
pre-period data.

## Decisions (see result JSON for the full list with rejected alternatives)

- OBF boundaries calibrated by Monte Carlo against a fixed, high-precision null simulation
  rather than the exact alpha-spending recursive integral (no group-sequential-design package
  is an approved dependency, and the module's whole job is Monte Carlo peeking simulation).
- `mde`'s common-variance proportion `p` and the binary peeking simulation's null rate both use
  the *overall* (85/15-weighted) visit rate, not the control rate alone, for consistency between
  the two Criteo-rate computations on this page.
- Exposure dilution and the MDE's real arm sizes both use training-half-derived rates
  (consistent with upl.propensity/upl.profile's precedent of never touching the test half) with
  the test half's row *count* only (already logged, not an outcome) for sample size.
- Dilution's bootstrap reuses `upl.boot.boot_weights`'s existing cluster-bootstrap machinery
  rather than a new resampling implementation.
