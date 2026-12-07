# R37 pre-registered campaigns: particle filters for long sequences, session-paired (roadmap R14/P1)

**Status:** registered before any campaign run. This file, `scripts/hybrid_campaigns.py`,
`src/atomic_information_lab/hybrid.py`, `src/atomic_information_lab/paired.py` and their tests
are committed together; the results file `docs/HYBRID_RESULTS.json` is produced afterwards by the
unchanged runner. Changes after the run go under *Deviations* below, never into the rules.

Roadmap R14/P1 asks for two things: "RBPF/SMC for long sequences" (criteria: stable effective
sample size, an independent short-sequence reference, performance) and a "session-paired
preregistration" (several test campaigns, sessions outside the model, model falsification,
statistical intervals). The three campaigns below cover both.

## Model, filters, scores

The switching linear-Gaussian model of `hybrid.py` at its defaults (`k01 = 0.07`, `k10 = 0.045`,
`prior_one = 0.5`, `bias_prior_var = 0.25`, `bias_drift_var = 0.01`, `bias_ar = 1`, actions
fast / precise / reference of the Gaussian line). Filters: `bootstrap`, `optimal` (systematic
resampling below half the particles) and `discrete` (Fearnhead-Clifford resampling), written
`kind-N` for `N` particles. A *session* is one simulated run of a plan with its own seed;
sessions are the independent units of every interval, readings inside a session never are.

* "MSE" of a filter is the squared difference between its probability and a reference
  probability: the exact filter in campaign A, the filter `discrete-1024` in campaign B (a
  high-accuracy reference, not an exact one).
* "Brier" is the squared difference between a probability and the simulated truth (0 or 1).
  The paired Brier difference of two filters on the same sessions estimates the difference of
  their MSE against the exact posterior without computing it (`paired.py`).
* Paired differences use `paired_difference` (normal approximation, 95 % interval, two-sided
  p-value). "Holm" means Holm's step-down procedure at family-wise level 0.05 over the tests
  named in that prediction. A prediction of a positive difference is confirmed only if the
  difference is positive **and** rejected by Holm (or, for a single test, has p < 0.05).

## Setting

| quantity | value |
|---|---|
| base seed | 20261207 |
| sessions campaign A | 2000 |
| sessions campaign B | 500 |
| sessions campaign C | 400 |
| readings short plan | 10 |
| readings long plan | 200 |
| fixed lag | 16 |
| level of the predictive check | 0.05 |

Short plan (campaign A): `fast, fast, precise, reference, fast, fast, precise, reference, fast,
fast` (the exact filter needs 512 components). Long plan (campaigns B and C): the cycle
`fast, fast, precise, reference` fifty times. Every random stream is `stream_seed(base seed,
campaign, ...)`; sessions and filters use separate streams. One run; no session is added,
dropped or re-drawn after looking at a result.

## What was seen before registration

All exploration used base seeds 900001 to 900005, which the registered run does not use.

* Short plan, 300 sessions (seed 900001): MSE of the current bit against the exact filter at
  N = 16 / 64 / 256: bootstrap 4.3e-2 / 3.0e-3 / 3.9e-4, optimal 5.4e-3 / 6.9e-4 / 1.6e-4,
  discrete 6.1e-7 / 1.2e-12 / 0.
* Long plan, 150 sessions (seed 900002), against `discrete-1024`: MSE of the current bit at the
  last reading for N = 64: bootstrap 1.9e-3, optimal 8.8e-4, discrete 4.2e-6. Written bit,
  estimate after 200 readings versus frozen after 16 readings, N = 64: bootstrap 7.2e-2 vs
  1.6e-2, optimal 2.8e-2 vs 2.4e-3, discrete 4.0e-4 vs 6.8e-7; share of sessions whose estimate
  of the written bit is exactly 0 or 1: 0.91, 0.61, 0.01. Mean effective sample size in the
  first and last quarter differed by less than 3 % (N = 64 and 256). The reference's own
  probability of the written bit changed by 0.00035 on average after reading 16.
* Long plan, 120 sessions per scenario (seed 900003), predictive check at level 0.05 with
  `discrete-64`: rejection rate 0.02 (model), 0.31 (bit rates x 3), 1.00 (offset drift x 10),
  1.00 (noise variance x 2), 0.04 / 0.44 / 0.91 (offset jump of 0.5 / 1.0 / 1.5 before reading
  101). The sampled filters at N = 256 gave the same rates within 0.02. Brier loss of the
  model's filter against a filter that knows the generating parameters (last 50 readings):
  +0.0043 (bit rates x 3), +0.039 (offset drift x 10), +0.011 (noise x 2).
* Dry run of this runner at 8 % of the session counts (seed 900004; 160 / 40 / 32 sessions). It
  printed a verdict for every prediction, so **no prediction below is blind**; what is
  registered is that the same holds in a run twelve times larger with other random numbers.
  Seen there: H2 to H5, H7, H8 and H10 to H16 as predicted (H5 ratios 0.98 to 1.00 including
  N = 16; H7 differences +0.019 and +0.0041; H12 rate 0.03; H13 rates 1.00, 0.97, 0.94; H14
  rates 0.22 and 0.09; H16 +0.026, p = 0.002). Three rules did not hold at that scale and two
  of them were changed before registration:
  - H1 in its first form predicted "optimal better than bootstrap at every N"; the two did not
    differ measurably at N = 256 on the short plan (-1.2e-5 +- 4.7e-5). H1 now predicts the
    proposal effect at N = 16 only; N = 64 and 256 are reported without a prediction.
  - H6 in its first form covered all nine cells; with N = 16 the interval is too wide for a
    margin of 0.01 (standard error 0.009 with 40 sessions). H6 now covers N >= 64; the N = 16
    cells are reported without a prediction.
  - H9 was not significant with 40 sessions (bootstrap +0.067 +- 0.043, optimal +0.003 +- 0.010);
    it is registered unchanged.

  After these two changes the runner was dry-run once more at 5 % (same seed 900004, a subset of
  the sessions above) to check the changed code path; the verdicts were the same as before.
* Likelihood ratios in that dry run were up to 2.4 standard errors above 1 in three of nine
  cells (160 sessions). A separate check with 6000 sessions (seed 900005) gave 0.9947 +- 0.0045,
  0.9990 +- 0.0023, 1.0014 +- 0.0022 and 1.0000 for bootstrap-64, bootstrap-256, optimal-64,
  discrete-64.
* Two changes of the code under test came out of the exploration and are part of what is
  registered: the predictive check got its extreme-value component (one practically impossible
  reading was not rejected by the three averages), and `discrete` became the default kind.

Not seen before registration: any number computed with the registered base seed.

## Campaigns

**A -- short sequences, exact reference.** 2000 sessions of the short plan; the exact filter and
the nine filters bootstrap / optimal / discrete x N = 16, 64, 256. Per session and filter: the
squared error of `P(x = 1 | all readings)` against the exact filter, the ratio of the likelihood
estimate to the exact likelihood, and the identity gap `(x - q)^2 - (x - p)^2 - (p - q)^2`
(`x` truth, `p` exact, `q` filter), whose mean is zero if pairing by session measures what it
claims.

**B -- long sequences.** 500 sessions of the long plan; the nine filters bootstrap / optimal /
discrete x N = 16, 64, 256 and the reference `discrete-1024`. "Quarter k" are readings
50(k-1)+1 to 50k. The written bit is scored twice: with the filter's estimate after reading 200
("ancestry") and with the estimate frozen after reading 16 ("fixed lag").

**C -- falsification from the readings alone, sessions outside the model.** 400 sessions of the
long plan per scenario. The filter always assumes the default model. Scenarios: the model
itself; bit rates x 3 (`more_dynamics`); offset drift variance x 10 (`more_drift`); noise
variance x 2 for every action (`noise_x2`); an offset jump of 0.5 or 1.5 added to all readings
from reading 101 on (`jump_0.5`, `jump_1.5`, applied to the sessions of the model scenario, so
each jumped session has its unjumped twin). Filter: `discrete-64`; under the model also
`optimal-256` and `bootstrap-256`. A session is rejected if `predictive_check` rejects at
level 0.05.

## Predictions and decision rules

| ID | Prediction | Rule |
|---|---|---|
| H1 | A: the discrete filter is more accurate than the optimal proposal at every N, and the optimal proposal is more accurate than the bootstrap proposal at N = 16 | paired differences of squared errors optimal - discrete (N = 16, 64, 256) and bootstrap - optimal (N = 16): all four positive, Holm |
| H2 | A: the sampled filters converge at least at the Monte Carlo rate | MSE(N) / MSE(4N) >= 2.5 for bootstrap and optimal, N = 16 and 64 (four factors; the rate predicts 4) |
| H3 | A: the likelihood estimate is unbiased for every filter and N | mean ratio within 3.5 standard errors of 1 in all nine cells |
| H4 | A: the Brier difference measures the MSE against the exact posterior | mean identity gap within 3.5 standard errors of 0 in all nine cells (a gap that is identically zero passes) |
| H5 | B: the effective sample size of the sampled filters does not decay along the sequence | mean ESS of quarter 4 divided by mean ESS of quarter 1 in [0.8, 1.25] for bootstrap and optimal at N = 16, 64, 256 |
| H6 | B: no filter with N >= 64 gets worse along the sequence | per-session mean Brier of the current bit, quarter 4 minus quarter 2: upper end of the 95 % interval below 0.01 in all six cells |
| H7 | B: pairing by session ranks the filters at N = 16 without any reference | per-session mean Brier of the current bit over all 200 readings: bootstrap-16 minus optimal-16 and optimal-16 minus discrete-16 both positive, Holm |
| H8 | B: on long sequences the Brier differences of H7 equal the MSE differences against the reference | per-session gap between the two (Brier difference minus difference of mean squared errors against `discrete-1024`): mean within 3.5 standard errors of 0 for both pairs |
| H9 | B: the ancestry estimate of the written bit degenerates in the sampled filters, and a fixed lag repairs it | Brier of the written bit, ancestry minus fixed lag, for bootstrap-64 and optimal-64: both positive, Holm |
| H10 | B: the discrete filter does not need that repair | the same difference for discrete-64: 95 % interval inside (-0.005, 0.005) |
| H11 | B: readings after the lag say almost nothing about the written bit | mean absolute change of the reference's `P(x0 = 1)` between reading 16 and reading 200 below 0.002 |
| H12 | C: under the model the predictive check keeps its level, with every filter | rejection rate at most 0.05 + 3 * sqrt(0.05 * 0.95 / 400) = 0.0827 for discrete-64, optimal-256 and bootstrap-256 |
| H13 | C: the check has power against more drift, more noise and a large jump | rejection rate at least 0.8 for `more_drift`, `noise_x2` and `jump_1.5` |
| H14 | C: the check has blind spots: faster bit dynamics and a small jump | rejection rate below 0.6 for `more_dynamics` and below 0.2 for `jump_0.5` |
| H15 | C: pairing by session shows the loss from a wrong model, including where the check is blind | per-session mean Brier of the current bit over readings 101 to 200, filter with the default model minus the same filter with the generating model: positive for `more_dynamics`, `more_drift`, `noise_x2`, Holm |
| H16 | C: a jump the check does not see still costs accuracy | per-session mean Brier of the current bit over readings 101 to 120, jumped minus unjumped twin (`jump_0.5`): positive with p < 0.05 |

Every prediction is reported as CONFIRMED or REFUTED; a refuted prediction is a result, not a
reason to change a campaign. H14 predicts weaknesses of the method on purpose: if the check
turns out stronger than predicted, H14 is refuted and reported as such.

Reported without a prediction: MSE per cell and quarter, the proposal effect at N = 64 and 256
in campaign A, the share of sessions with a collapsed written-bit estimate, resampling counts,
error and spread of the log-likelihood, calibration of the reference, the cost of the large
jump, and the run time per session of every filter (machine-dependent).

## Limits stated before the run

* Monte Carlo error is part of every figure; the intervals quantify it for the sessions drawn,
  under the model that generated them. Model error is not quantified.
* The reference of campaign B is itself a particle filter. H8 can fail because of the
  reference, not only because of the identity.
* A predictive check that does not reject confirms nothing (H14).
* All sessions are synthetic. Nothing here is a statement about an instrument.

## Deviations

(none yet)

## Outcome (appended after the run; rules above unchanged)

Run at `ba24cec` on a clean tree: a descendant of the registration commit `4d37fd3` in which the
protocol, the runner, `hybrid.py`, `paired.py` and their tests are byte-identical (the commit in
between adds the CLI, exports and mutants). Results in `docs/HYBRID_RESULTS.json`. One run; no
session added, dropped or re-drawn. The same runner re-run at `4d37fd3` itself gives the same
number in every field except the run times (`docs/HYBRID_RESULTS_AT_REGISTRATION.json`).

All sixteen predictions CONFIRMED. As stated under "What was seen before registration", none of
them was blind.

* A: H1 (optimal - discrete +4.0e-3, +1.3e-3, +4.1e-4 at N = 16, 64, 256; bootstrap - optimal
  +2.7e-2 at N = 16; largest p-value 0.022, all rejected by Holm); H2 (factors 11.5, 5.8, 3.1,
  3.2); H3 (largest |z| 1.19); H4 (largest |z| 1.75).
* B: H5 (ratios 0.986 to 1.007); H6 (upper interval ends 0.0051 to 0.0065); H7 (+0.0187,
  +0.0035); H8 (z = -2.16 and +0.42); H9 (+0.070, +0.025); H10 (+0.0008, interval -0.0005 to
  +0.0020); H11 (0.00033).
* C: H12 (0.030, 0.035, 0.0325; limit 0.0827); H13 (1.00, 0.985, 0.9075); H14 (0.365, 0.0525);
  H15 (+0.0044, +0.043, +0.0084); H16 (+0.0150, p = 5e-17).

Seen in the figures reported without a prediction and not covered by any rule above: the error
of the discrete filter against the reference grows from the first to the last quarter (N = 64:
1.1e-7 to 2.3e-6), far below the margin of H6; against the reference the fixed-lag estimate of
the written bit is closer for the discrete filter too (N = 64: 4.9e-4 against 4.1e-7), which the
margin of H10 does not resolve; the log-likelihood of bootstrap-16 lies 18.4 below the reference
on average. An exploratory run on 2000 readings follows these up (`scripts/hybrid_long_run.py`,
not registered). Findings N-54 to N-61 in `docs/FINDINGS.md`, section 11.
