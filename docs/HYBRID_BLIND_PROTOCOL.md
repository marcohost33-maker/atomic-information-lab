# R38 pre-registered campaigns: a blind follow-up of the hybrid line (R37)

**Status:** registered before any filter was run on the twelve settings below. This file,
`scripts/hybrid_blind.py`, `src/atomic_information_lab/paired.py` (one added function,
`ratio_of_means`) and their tests are committed together; the results file
`docs/HYBRID_BLIND_RESULTS.json` is produced afterwards by the unchanged runner. Changes after
the run go under *Deviations* below, never into the rules.

## Why this run

R37 (`docs/HYBRID_PROTOCOL.md`) confirmed sixteen predictions about the particle filters of
`hybrid.py`. Its own review holds three things against that result:

1. none of the sixteen predictions was blind (each had been seen in a dry run);
2. everything was measured on one parameter set and one plan per campaign;
3. two rules were too coarse to fail (H6, H10), and two questions stayed open on the default
   setting: whether the error of the discrete filter keeps growing with the length of the
   sequence, and why the error of the optimal proposal fell by 3.1 to 3.2 per fourfold number
   of particles where the Monte Carlo rate predicts 4.

Undisclosed freedom in what is run and reported makes confirmations cheap (Simmons, Nelson &
Simonsohn 2011, doi:10.1177/0956797611417632). This run removes that freedom for point 1 and 2:
parameter sets and plans are drawn by a fixed rule from a seed, and the decision rules are fixed
before any figure on those settings exists (campaigns D, E, F). For point 3 it puts sharper
rules on the default setting (campaigns G1, G2); those two are **not** blind.

## What was seen before registration, and what was not

Not seen: any output of any filter on any of the twelve settings below. No pilot, no dry run and
no test touches them.

Seen:

* The registered results of R37 and its exploratory long run (`docs/HYBRID_RESULTS.json`,
  `docs/HYBRID_LONG_RUN.json`), all on the default setting. Relevant to G1: in the long run
  (40 sessions of 2000 readings) the error of `discrete-64` against `discrete-1024` in readings
  1001 to 2000 exceeded that of readings 201 to 1000 by 9.5e-7 +- 6.5e-7 (a ratio of about 1.7,
  not significant). Relevant to G2: the factors 3.07 (N = 16 to 64) and 3.17 (N = 64 to 256) of
  the optimal proposal in campaign A, without an interval.
* The parameter values of the twelve settings (the table below). Order of events: the sampling
  rule, the seed and every decision rule were written first (runner and its tests); then the
  drawn values were printed with `--settings`, which runs no filter, to list them here; nothing
  in the rule, the seed or the decision rules was changed after that. The stated probabilities
  in the table of predictions were written after the values were printed.
* Plumbing checks that show no figure of the new settings:
  - `python scripts/hybrid_blind.py --replay-r37`: the per-session functions of this runner, fed
    with the random streams of R37, reproduced 29 stored figures of R37 bit for bit (campaign A:
    error, likelihood ratio and identity gap of the three cells with 16 particles; campaign B:
    eight figures each of `discrete-16` and `discrete-64`, the reference's Brier score, H10 and
    H11).
  - the decision rules were tested on fabricated aggregates (`tests/test_r38_runner.py`): figures
    far inside every rule confirm all thirteen predictions, and crossing one rule refutes
    exactly that prediction.
  - the whole pipeline was run on *pilot* settings (seed 900038, which draws other settings):
    in the test suite with shortened plans, and once with `--structure-only` at 5 % of the
    session counts and the full plan lengths. Both report only whether the output is complete
    and finite; no figure and no verdict of these runs was printed or looked at. The
    `--structure-only` run finished with every prediction carrying a verdict and no non-finite
    number.

What git cannot show is stated in `scripts/verify_preregistration.py`: a commit proves content
and ancestry, not that nothing was computed before it. The push of the registration commit to
GitHub is the external time anchor.

## Model, filters, scores

The switching linear-Gaussian model, the filters `bootstrap`, `optimal`, `discrete` (written
`kind-N` for `N` particles) and the scores are those of R37. A *session* is one simulated run of
a plan with its own seed; sessions are the independent units of every interval.

* "MSE against the exact filter" (campaigns D, G2): squared difference between a filter's
  probability and the exact one at the last reading of a short plan.
* "MSE against the reference" (campaigns E, G1): squared difference to `discrete-1024`, averaged
  over the readings of a session. The reference is the same algorithm as one of the candidates.
  That does not bias a *difference* between two candidates A and B: with `p` the exact
  probability and `r` the reference, `(q_A - r)^2 - (q_B - r)^2` has expectation
  `E(q_A - p)^2 - E(q_B - p)^2 + 2 E[(q_B - q_A)(r - p)]`, and because the reference uses its own
  random stream the last term is a product of conditional biases given the readings, not of
  errors. H22 repeats the comparison without any reference, H23 checks the reference against the
  other filter family.
* "Brier" is the squared difference between a probability and the simulated truth. Paired
  differences use `paired_difference` (normal approximation, 95 % interval, two-sided p-value);
  "Holm" is Holm's procedure at family-wise level 0.05 over the tests named in the rule.
* "Pooled z" over a set of settings: the sum of the per-setting differences divided by the
  standard error of that sum (`sqrt` of the sum of the squared standard errors; the settings use
  independent sessions).
* A factor between two mean squared errors is `ratio_of_means` (delta-method interval on the
  logarithm, sessions as units, 95 %).

## Settings: twelve parameter sets with plans, drawn by rule

Setting `i` uses the stream `stream_seed(base seed, 0, i)` and draws, in this order:

| parameter | range (centred on the R37 default) | scale |
|---|---|---|
| `k01` | 0.07 / 3 to 0.07 * 3 | logarithmic |
| `k10` | 0.045 / 3 to 0.045 * 3 | logarithmic |
| `prior_one` | 0.2 to 0.8 | linear |
| `bias_prior_var` | 0.25 / 4 to 0.25 * 4 | logarithmic |
| `bias_drift_var` | 0.01 / 10 to 0.01 * 10 | logarithmic |
| `bias_ar` | 1 with probability one half, else uniform on 0.9 to 1 | linear |
| noise factor (multiplies the noise variance of every action) | 1 / 4 to 4 | logarithmic |

Every value is rounded to four significant digits. Then a short plan of ten readings and a
cycle of four readings are drawn, action by action. Settings 0 to 7 ("with reference readings"):
fast / precise / reference with probabilities 0.4 / 0.3 / 0.3, drawn again until the plan has at
least five (cycle: two) target readings and at least one reference reading. Settings 8 to 11
("without reference readings"): fast / precise with probabilities 0.6 / 0.4; the offset is then
never read on its own, a regime R37 did not touch. The long plan is the cycle fifty times
(200 readings), the very long plan the cycle five hundred times (2000 readings).

The fixed lag of a setting is `min(100, ceil(3 / ((k01 + k10) * mean backaction of the
cycle)))`: the number of readings after which `exp(-3)`, about 5 %, of the correlation between
the current bit and the written bit is left. For the default model and the R37 cycle the rule
gives 18 (R37 used 16).

The drawn settings (f = fast, p = precise, r = reference):

| i | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | noise factor | short plan | cycle | lag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | yes | 0.02887 | 0.1105 | 0.6923 | 0.5265 | 0.0133 | 0.9874 | 3.963 | p p p p p r r p p p | p f r p | 11 |
| 1 | yes | 0.02999 | 0.03622 | 0.376 | 0.8947 | 0.07382 | 0.9971 | 1.962 | f f r f p r p f f r | r f p f | 30 |
| 2 | yes | 0.1819 | 0.01592 | 0.735 | 0.7656 | 0.002753 | 1.0 | 1.796 | p p p r r f f r r r | f f p r | 11 |
| 3 | yes | 0.09286 | 0.02931 | 0.236 | 0.5289 | 0.03185 | 1.0 | 1.331 | r p r p p f f f r p | f r p r | 18 |
| 4 | yes | 0.051 | 0.01856 | 0.6187 | 0.08854 | 0.003515 | 1.0 | 3.418 | p f f f f r r r f f | r p f r | 31 |
| 5 | yes | 0.06218 | 0.02326 | 0.4676 | 0.311 | 0.003971 | 0.9485 | 0.7072 | r r p p f f r p p p | f r r f | 46 |
| 6 | yes | 0.08439 | 0.0404 | 0.5107 | 0.3314 | 0.001336 | 1.0 | 0.6912 | p r r p p p f f r p | f p r f | 16 |
| 7 | yes | 0.1452 | 0.01942 | 0.5211 | 0.2478 | 0.01747 | 0.9423 | 1.408 | r f r f f f r r r f | r f r p | 14 |
| 8 | no | 0.0876 | 0.113 | 0.3945 | 0.1081 | 0.09562 | 0.926 | 1.61 | f f f p f f f p p f | p p p f | 6 |
| 9 | no | 0.03469 | 0.02211 | 0.7042 | 0.4012 | 0.003132 | 0.9195 | 0.5891 | f p f p f p f p p p | f p f p | 24 |
| 10 | no | 0.03913 | 0.04399 | 0.4848 | 0.9966 | 0.01979 | 1.0 | 2.737 | f f f p f f f f f p | f f p p | 17 |
| 11 | no | 0.1459 | 0.06201 | 0.7624 | 0.08311 | 0.001097 | 0.9267 | 0.5338 | p f f p f p f p f f | p p p f | 6 |

## Setting

| quantity | value |
|---|---|
| base seed | 3820261207 |
| settings | 12 |
| settings with reference readings | 8 |
| sessions campaign D, per setting | 2000 |
| sessions campaign E, per setting | 400 |
| sessions campaign E with the two large filters, per setting | 40 |
| sessions campaign F, per setting | 500 |
| sessions campaign G1 | 400 |
| sessions campaign G2 | 8000 |
| readings short plan | 10 |
| readings long plan | 200 |
| readings very long plan | 2000 |
| settings digest | 3f34875a983ee964cbf987f164fd543a29be5908c2459dac5e0382160a9641dd |

The digest is the SHA-256 of the drawn settings as the runner records them (JSON, sorted keys,
no spaces). Every random stream is `stream_seed(base seed, campaign, ...)`; sessions and filters
use separate streams. One run; no session and no setting is added, dropped or re-drawn after
looking at a result.

## Campaigns

**D -- short plan, exact reference, all twelve settings.** 2000 sessions of the setting's short
plan; the exact filter and the six filters bootstrap / optimal / discrete x N = 16, 64. Per
session and filter, at the last reading: squared error of `P(x = 1)` and of `P(x0 = 1)` against
the exact filter, ratio of the likelihood estimate to the exact likelihood, and the identity gap
`(X - q)^2 - (X - p)^2 - (p - q)^2` (`X` truth, `p` exact, `q` filter) for the current and for
the written bit.

**E -- long plan, all twelve settings.** 400 sessions of 200 readings; `discrete-16`,
`discrete-64`, `optimal-256`, `bootstrap-256` and the reference `discrete-1024`. On the first 40
sessions of every setting also `optimal-4096` and `discrete-4096`.

**F -- very long plan, the eight settings with reference readings.** 500 sessions of 2000
readings; `discrete-16` and `discrete-64`; the written bit scored with the estimate after
reading 2000 ("ancestry") and with the estimate frozen at the setting's lag ("fixed lag"). No
reference filter.

**G1 -- default setting, not blind.** 400 sessions of 2000 readings of the R37 cycle;
`discrete-64` against `discrete-1024`; the squared error per block of 200 readings. "Early" is
the mean over readings 201 to 1000, "late" over readings 1001 to 2000.

**G2 -- default setting, not blind.** 8000 sessions of the R37 short plan; the exact filter and
optimal / bootstrap x N = 64, 256, 1024.

## Predictions and decision rules

"Stated probability" is the registrant's probability, fixed here, that the prediction will be
confirmed. The Brier score of these thirteen forecasts is reported with the outcome (a constant
0.5 scores 0.25).

| ID | Prediction | Rule | Stated probability |
|---|---|---|---|
| H17 | D: the discrete filter is more accurate than the optimal proposal at N = 16 across the settings | paired difference of squared errors optimal-16 minus discrete-16 (current bit, against the exact filter) per setting, Holm over the twelve tests: positive and rejected in at least ten settings, negative and rejected in none | 0.85 |
| H18 | D: that advantage is at least an order of magnitude in most of the region | MSE(optimal-16) / MSE(discrete-16) at least 10 in at least nine of the twelve settings (a setting in which the discrete filter is exact counts) | 0.45 |
| H19 | D: the likelihood estimate is unbiased for every filter, N and setting | mean ratio within 3.8101 standard errors of 1 in all 72 cells (two-sided Bonferroni limit for 72 tests at family-wise level 0.01) | 0.80 |
| H20 | D: the Brier difference measures the MSE against the exact posterior, for the current and for the written bit | mean identity gap within 3.9782 standard errors of 0 in all 144 cases (limit for 144 tests at family-wise level 0.01; a gap that is identically zero passes) | 0.93 |
| H21 | E: `discrete-64` is more accurate than the sampled filters with four times the particles | paired difference of the MSE against the reference, optimal-256 minus discrete-64 and bootstrap-256 minus discrete-64, per setting; Holm over the 24 tests: each pair positive and rejected in at least ten settings, none of the 24 negative and rejected | 0.50 |
| H22 | E: the same without any reference | pooled z over the twelve settings of the Brier differences (current bit, all 200 readings) optimal-256 minus discrete-64 and bootstrap-256 minus discrete-64: at least 3 for both pairs | 0.55 |
| H23 | E: the two filter families converge to the same answer on long sequences | settings with reference readings, first 40 sessions: 6 * MSE(optimal-4096 against the reference) is at most MSE(optimal-256 against the reference) in all eight (the Monte Carlo rate predicts a factor of 16) | 0.60 |
| H24 | E: the log-likelihood of `discrete-64` is usable where the offset is read | settings with reference readings: log-likelihood of discrete-64 minus that of the reference after 200 readings has a mean below 0.1 in absolute value and a standard deviation over sessions below 0.5 in all eight | 0.50 |
| H25 | E: the lag rule is long enough where the offset is read | settings with reference readings: mean absolute change of the reference's `P(x0 = 1)` between the setting's lag and reading 200 below 0.01 in all eight | 0.60 |
| H26 | E: under the model the predictive check keeps its level in every setting | rejection rate of `predictive_check` at level 0.05 with discrete-64 at most 0.05 + 3 * sqrt(0.05 * 0.95 / 400) = 0.0827 in all twelve | 0.85 |
| H27 | F: on very long sequences the discrete filter needs the fixed lag as well | Brier of the written bit, ancestry minus fixed lag, per setting with reference readings; for discrete-16 and for discrete-64: pooled z over the eight settings at least 3, and no setting negative and rejected (Holm over the eight tests of that filter) | 0.80 |
| H28 | G1: the error of `discrete-64` does not double late in a long sequence | upper end of the 95 % interval of the factor late / early below 2 | 0.55 |
| H29 | G2: at N = 256 to 1024 the optimal proposal converges at the Monte Carlo rate | the 95 % interval of MSE(optimal-256) / MSE(optimal-1024) contains 4 | 0.60 |

Every prediction is reported as CONFIRMED or REFUTED; a refuted prediction is a result, not a
reason to change a campaign. H28 is refuted both by a factor above 2 and by an interval too wide
to exclude 2; the outcome says which. The thresholds (10, 6, 0.1, 0.5, 0.01, pooled z of 3, ten
or nine of twelve) are the registrant's choices, made without data from these settings; they
are part of what is tested.

Reported without a prediction: every per-setting figure of D, E and F (MSE per cell for both
bits, MSE of the first and last quarter, log-likelihood error of every cell, rejection rates of
every cell, share of collapsed written-bit estimates, ancestry against fixed lag after 200
readings, calibration and expected Brier score of the reference, `discrete-4096` against the
reference, run time per session); H23, H24 and H25 for the four settings without reference
readings; the bootstrap-against-optimal difference at N = 16; G1 per block and its last block
against its second; G2 for the bootstrap proposal and for N = 64 to 256.

## If the run stops with an error

The results file is written only at the end, so an aborted run leaves no figure. The cause is
fixed in a new commit that is listed under *Deviations*, and the whole run is repeated with the
same seed and the same rules.

## Limits stated before the run

* Twelve settings are a sample of the declared region, not the region. "In no setting
  significantly reversed" does not exclude a small reversal that 400 or 2000 sessions cannot see.
* Monte Carlo error is part of every figure; model error is not quantified. All sessions are
  synthetic; nothing here is a statement about an instrument.
* Squared errors of a particle filter have heavy right tails. The normal approximation behind
  the z-limits of H19 and the delta-method intervals of H28 and H29 can be too narrow; a
  refutation of one of these three is to be read together with the spread reported next to it.
* The reference of E and G1 is a particle filter. H23 tests it on 40 sessions per setting only.
* G1 and G2 are not blind (see above).

## Deviations

None. The run completed at its first attempt; no fix, no repetition.

## Outcome (appended after the run; rules above unchanged)

Run in a clean worktree at the registration commit `2c4d883` itself (`git_head` and `dirty` in
the results file; 52 minutes on four cores). Results in `docs/HYBRID_BLIND_RESULTS.json`,
committed alone in `ae4312c`. One run; no session and no setting added, dropped or re-drawn.

**Nine of thirteen predictions CONFIRMED, four REFUTED** (H17, H21, H22, H25). The stated
probabilities expected 8.6 confirmations; their Brier score is 0.217 (a constant 0.5 scores 0.25;
a forecaster whose probabilities were exactly right would expect 0.200).

| ID | Stated probability | Verdict | Figures |
|---|---|---|---|
| H17 | 0.85 | REFUTED | positive in all twelve settings, rejected by Holm in nine (ten required), negative and rejected in none; not rejected: settings 6, 9, 11 (p = 0.19, 0.042, 0.017) |
| H18 | 0.45 | CONFIRMED | factor at least 10 in twelve of twelve settings (smallest 31, largest 1.1e9) |
| H19 | 0.80 | CONFIRMED | largest \|z\| 2.07 of 72 (limit 3.8101) |
| H20 | 0.93 | CONFIRMED | largest \|z\| 2.98 of 144 (limit 3.9782) |
| H21 | 0.50 | REFUTED | positive and rejected in ten (optimal-256) and eleven (bootstrap-256) settings, but negative and rejected in two tests: in setting 8 `discrete-64` (1.13e-3) is less accurate than `optimal-256` (7.7e-4, p = 6e-27) and `bootstrap-256` (8.9e-4, p = 4e-13) |
| H22 | 0.55 | REFUTED | pooled z 2.87 (optimal-256 minus discrete-64; 3 required) and 6.48 (bootstrap-256 minus discrete-64) |
| H23 | 0.60 | CONFIRMED | MSE(optimal-256) / MSE(optimal-4096) between 13.1 and 19.3 in the eight settings (6 required; the Monte Carlo rate predicts 16) |
| H24 | 0.50 | CONFIRMED | largest \|mean\| 0.058, largest standard deviation 0.354 (limits 0.1 and 0.5) |
| H25 | 0.60 | REFUTED | setting 0: 0.0193 (limit 0.01); the other seven between 0.000005 and 0.0099 |
| H26 | 0.85 | CONFIRMED | rejection rates 0.030 to 0.0725 (12 to 29 of 400 sessions; limit 0.0827) |
| H27 | 0.80 | CONFIRMED | pooled z 16.9 (discrete-16) and 11.2 (discrete-64); positive and rejected in eight and five settings, negative and rejected in none |
| H28 | 0.55 | CONFIRMED | late / early = 0.90, interval 0.63 to 1.27 |
| H29 | 0.60 | CONFIRMED | 4.45, interval 3.71 to 5.33 |

Reported without a prediction, and needed to read the verdicts:

* The four settings without reference readings would have passed H23 (factors 13.5 to 24.8) and
  H24 (largest |mean| 0.078, largest standard deviation 0.443); two of them would have failed
  H25 (0.022 in setting 8, 0.062 in setting 10).
* MSE(optimal-256) / MSE(discrete-64) against the reference on 200 readings ranges from 0.68
  (setting 8) over 1.06 and 1.13 (settings 10 and 0) to 2.8e6 (setting 11).
* Bootstrap minus optimal at N = 16 on the short plan is positive in all twelve settings
  (largest p = 6e-7). G2: the factor of the optimal proposal from 64 to 256 particles is 4.19
  (3.13 to 5.61); bootstrap 9.09 (7.16 to 11.56) and 4.11 (3.54 to 4.76).
* Setting 7, `discrete-64`, short plan: the mixture of that plan has 64 components, so the filter
  is the exact filter there (every likelihood ratio is exactly 1, z = 0 by the rule for a zero
  standard error).

What the refutations mean, what a look at them after the run added (`scripts/hybrid_blind_posthoc.py`,
exploratory, not registered -- in particular that the measure of H25 depends on the number of
particles of the reference), and the self-critique: `docs/FINDINGS.md`, section 12, findings
N-62 to N-68.
