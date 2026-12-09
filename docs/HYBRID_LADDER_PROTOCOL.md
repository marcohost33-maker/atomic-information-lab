# R39 pre-registered campaigns: a noise ladder for the hybrid line (follow-up of R38)

**Status:** registered before any filter was run on the eight base settings below. This file,
`scripts/hybrid_ladder.py` with its tests, and the output of the exploration on the settings of
R38 (`docs/HYBRID_LADDER_EXPLORATION.json`) are committed together. An earlier commit
(`621532f`) held `sign_test` and `spearman` in `src/atomic_information_lab/paired.py`, the
exploration script (`scripts/hybrid_ladder_explore.py`) and a draft of the runner; that commit
was not a registration (no protocol, rules not final) and what changed since is listed below.
The results file `docs/HYBRID_LADDER_RESULTS.json` is produced afterwards by the unchanged
runner. Changes after the run go under *Deviations* below, never into the rules.

## Why this run

R38 (`docs/HYBRID_BLIND_PROTOCOL.md`, `docs/FINDINGS.md` section 12) left three things open:

1. **Where the advantage ends.** At comparable cost the discrete filter was between 2.8e6 times
   more accurate and 1.5 times less accurate than the optimal proposal with four times the
   particles (N-64). In one of twelve settings the order was reversed. After the run the ratio
   was seen to order the settings almost by their noise factor (rank correlation -0.86 on twelve
   points) -- a hypothesis found by looking, with the noise factor confounded with every other
   drawn parameter.
2. **Whether a user can tell.** The reversal was found with a reference filter of 1024
   components. Someone who runs `discrete-64` alone has no such reference.
3. **A rule that could not certify an obvious difference.** H17 was refuted although the
   discrete filter was ahead by a factor of 31 to 1.1e9 in every setting: it tested a mean of
   which a single session of 2000 carried up to 76 % (N-63).

This run answers them with one design. The measurement noise is varied alone, on five fixed
levels, in eight parameter sets that have never been filtered (1). Every discrete filter
records its own effective number of components -- the figure `1 / sum(w_i^2)` of Kong, Liu &
Wong (1994, doi:10.1080/01621459.1994.10476469), taken over both successors of every component
before the set is cut back -- and the rules below predict from that figure alone on which side
of the reversal a cell lies (2). The comparison of H17 is repeated with a sign test over
sessions, which needs no moments (Dixon & Mood 1946, doi:10.1080/01621459.1946.10501898) (3).

The effective sample size is used here as an empirical predictor of which filter is more
accurate, and is tested as such. It is not taken as an estimate of the filter's efficiency: as
an approximation of the variance ratio between importance sampling and exact sampling it rests
on assumptions that often fail (Elvira, Martino & Robert 2022, doi:10.1111/insr.12500). The
discrete filter is the one of Fearnhead & Clifford (2003, doi:10.1111/1467-9868.00421); used
inside particle Markov chain Monte Carlo for switching state-space models it is the "discrete
particle filter" of Whiteley, Andrieu & Doucet (2010, arXiv:1011.2437).

## What was seen before registration, and what was not

Not seen: any output of any filter on any of the eight base settings below, at any noise level.
No pilot, no dry run, no exploration and no test touches them.

Seen:

1. **R38 and its post hoc description** (`docs/HYBRID_BLIND_RESULTS.json`,
   `docs/HYBRID_BLIND_POSTHOC.json`, `docs/FINDINGS.md` section 12): twelve settings with drawn
   noise factors, the reversal in one of them, the rank correlation named above.
2. **Scratch runs on settings of R38** (2026-12-08, 17:21 to 17:30 UTC; seeds 900139, 900239,
   900339, 900439). Their scripts and outputs are not in the repository, so this paragraph is
   the whole record. Long plans: settings 0, 1, 3, 8, 9, 10 at the five levels with 24 sessions
   (`discrete-64`, `optimal-64`, `optimal-256` against `discrete-1024`); with `discrete-16`
   added, settings 0, 8, 9, 10 at levels 2, 4, 8 with 48 sessions and settings 0, 1, 8, 9, 10
   at levels 0.5, 1 with 24 sessions; settings 0 and 8 at level 8 with 12 sessions and the two
   filters of 4096 particles (MSE(`optimal-256`) / MSE(`optimal-4096`) was 8.9 and 4.6). Short
   plans: all twelve settings at their drawn noise factor with 600 sessions, and settings 0, 4,
   8, 10 at the factors 4 and 8 with 500 sessions. The design comes from these runs: the five
   levels, the two pairs, the effective number of components as a predictor, the sign test for
   the short plans, and the first value of every threshold.
3. **A smoke run of the runner** on settings 0 and 8 of R38 (seed 900001; 30 sessions of L, 60
   of S), to see that it runs and what it costs.
4. **The exploration on all twelve settings of R38**, committed with this protocol
   (`docs/HYBRID_LADDER_EXPLORATION.json`; seed 900539; 96 sessions of L, 12 of them with the
   large filters, 600 sessions of S; run on a clean tree at `621532f`). The rules below, applied
   to it by `scripts/hybrid_ladder_explore.py --rules` with every share taken of 12 base
   settings and 60 cells, give:

   | ID | on the twelve settings of R38, 96 sessions |
   |---|---|
   | H30 | holds in 12 of 12 |
   | H31 | not met: negative and rejected at level 8 in 5 of 12, 8 required; `R64` at level 8 is below 1 in 9 of 12 |
   | H32 | 24 of 24, 23 required |
   | H33 | positive and rejected in 57 of 60, 51 required; negative and rejected in none |
   | H34 | rank correlation -0.973 |
   | H35 | right in 55 of 60, 54 required |
   | H36 | right in 55 of 60, 51 required |
   | H37 | met with the ratio 2: the zone of N = 64 holds 32 cells with `R64` at least 2.96, the zone of N = 16 holds 20 cells with `R16` at least 7.99 (12 cells required in each) |
   | H38 | pooled z -13.4 at level 8 and +7.0 at level 0.5 |
   | H39 | smallest factor 4.90 (12 sessions per base setting), the other eleven between 7.4 and 13.7 |
   | H40 | 60 of 60; the smallest share of sessions with `discrete-16` closer is 0.768 |
   | H41 | no contradiction |

   A threshold of 2/5, 1/2, 9/16, 3/5 and 7/10 of N classifies 52, 55, 55, 56 and 54 of the 60
   cells correctly for N = 64, and 50, 56, 55, 56 and 51 for N = 16. The effective number of
   components of the reference reaches 1111 at level 8.
5. **The parameter values of the eight base settings** -- the table under *Design*. No filter
   was run on them. Times in UTC on 2026-12-08: at 17:45 the values of base setting 0 were
   printed while the output of `--settings` was checked; at 17:47:37 `621532f` was committed,
   with the draft runner holding the form of every rule and a value for every threshold; from
   17:47:44 to 18:04:48 the exploration ran; at 17:53 the values of all eight base settings
   were printed for the table. Git therefore shows the draft rules to be older than the
   printing of seven of the eight base settings. For the first one it cannot: that the rules
   were in the file before 17:45 is stated here and is not on record.
6. **Plumbing checks that touch no base setting of this run:** `--replay-r38` recomputes four
   stored figures of R38 with this runner's per-session function and reproduces them bit for
   bit; the rules are tested on fabricated aggregates; the test suite runs the whole pipeline
   on two base settings of the pilot seed 900391 with shortened plans and asserts structure
   only; one run `--structure-only` with that pilot seed at a tenth of the sessions, of which
   only the report of completeness (keys, counts, finiteness) was looked at.

**What changed in the runner between `621532f` and this registration**, all of it after the
exploration and none of it by use of a parameter value of the new base settings:

* H37 asks for a ratio of at least 2 where the draft asked for 3. With 3 the rule fails on the
  settings of R38 in one cell of 32 (`s02/x2`: `E_64` = 11.3, `R64` = 2.96).
* The stated probabilities, draft to registered: H30 0.80 to 0.90, H31 0.80 to 0.65, H32 0.85
  to 0.90, H33 0.75 to 0.80, H34 0.85 to 0.70, H35 0.75 to 0.70, H36 0.65 to 0.85, H37 0.85
  (unchanged, for the changed rule), H38 0.70 to 0.90, H39 0.60 to 0.75, H40 0.93 to 0.95, H41
  0.90 to 0.85.
* In H34 a discrete filter without any error (an infinite ratio) now takes the highest rank;
  the draft would have stopped with an error. No rule changes by this.

Design, levels, numbers of sessions, random streams, filters, pairs, shares and every other
limit are those of `621532f`. The thresholds are thus fitted to the twelve settings of R38:
that H30 and H32 to H41 hold there says little, and H31 does not hold there at 96 sessions.
The registered run has 300 sessions per cell, which is why H31 is kept with a probability
below the draft's rather than with a smaller share.

## Model, filters, scores

The switching linear-Gaussian model, the filters `optimal` and `discrete` (written `kind-N` for
`N` particles), sessions as the independent units, "MSE against the exact filter", "MSE against
the reference" (`discrete-1024`), "Brier", "Holm" (family-wise level 0.05) and "pooled z" are
those of R38 (`docs/HYBRID_BLIND_PROTOCOL.md`, section *Model, filters, scores*). In addition:

* **Effective number of components** `E_N` of `discrete-N` in a cell: after each reading the
  filter holds both successors of each of its components (at most `2 N` after merging), with
  normalised weights `w_i`; `1 / sum(w_i^2)` is averaged over the 200 readings of a session and
  then over the sessions of the cell. It lies between 1 and `2 N`. The filter computes it from
  its own weights; neither the truth nor the reference enters.
* **Ratio** `R64` = MSE(`optimal-256`) / MSE(`discrete-64`) and `R16` = MSE(`optimal-64`) /
  MSE(`discrete-16`), both against the reference, means over all sessions of a cell. These are
  the two pairs "at comparable cost": the sampled filter has four times the particles. Ratios
  are compared by cross-multiplication, so a discrete filter without any error counts as an
  infinite ratio. "The discrete filter is ahead" in a cell means that the mean difference
  (sampled minus discrete) is positive, whether or not a test rejects.
* **Sign test** over sessions (`sign_test`): in how many sessions is one filter's squared error
  larger than the other's; exact two-sided binomial p-value, ties dropped. It is a statement
  about the median of the differences, not about their mean.
* **Rank correlation**: Spearman's coefficient with average ranks (`spearman`). The cells of a
  designed grid are not a random sample, so it is compared with a fixed limit and carries no
  p-value.
* A **share of cells** in a rule is always rounded up to a whole number of cells; the table of
  predictions states the resulting count for the registered design.

The reference is the same algorithm as two of the candidates. As in R38 this does not bias a
*difference* between two candidates beyond a product of conditional biases, but it does pull
every *ratio* towards 1, the more the larger the reference's own error is. Rules about the side
of 1 (H31, H32, H35, H36) are therefore not affected to first order; H37 is made harder to
confirm; H38 repeats the central comparison without any reference; H39 checks the reference
against the other filter family where it is weakest.

## Design: eight base settings by the rule of R38, five noise levels

A base setting is drawn exactly as a setting of R38 (`docs/HYBRID_BLIND_PROTOCOL.md`, section
*Settings*; stream `stream_seed(base seed, 0, i)`; the same ranges, rounding and plan rules),
with the new base seed and for the indices `i` = 0, 1, 2, 3 ("with reference readings") and
8, 9, 10, 11 ("without reference readings"), which are the indices at which the R38 rule
produces the two kinds of plan. The noise factor and the lag that the R38 rule also draws are
not used; the draw of the noise factor is kept so that the plans are those the R38 rule gives.

Each base setting is run at the noise factors 0.5, 1, 2, 4 and 8 (the factor multiplies the
noise variance of every action; R38 drew it between 1/4 and 4). A *cell* is a base setting at
one level, written `sNN/xF`; there are 40 cells. The levels were fixed before the base settings
were drawn and are the same for all of them.

The drawn base settings (f = fast, p = precise, r = reference):

| i | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | short plan | cycle |
|---|---|---|---|---|---|---|---|---|---|
| 0 | yes | 0.203 | 0.04425 | 0.6581 | 0.7654 | 0.02457 | 0.9621 | p p p r r f f f f f | p p r p |
| 1 | yes | 0.09238 | 0.1013 | 0.7191 | 0.2114 | 0.05679 | 1.0 | f p r p r f p f p f | f p p r |
| 2 | yes | 0.03656 | 0.1326 | 0.2586 | 0.2732 | 0.009926 | 1.0 | r f r f r r f f f p | p r p r |
| 3 | yes | 0.025 | 0.07766 | 0.6624 | 0.2788 | 0.007631 | 1.0 | p f r f f r r f f p | f r f f |
| 8 | no | 0.05549 | 0.03994 | 0.6542 | 0.1138 | 0.02144 | 1.0 | f p p p f f p f f f | p f p f |
| 9 | no | 0.1213 | 0.04995 | 0.2806 | 0.162 | 0.03472 | 1.0 | f f f f p f p p p f | p f f f |
| 10 | no | 0.029 | 0.1315 | 0.7798 | 0.2405 | 0.02333 | 1.0 | p f p f f f p f p p | f p p f |
| 11 | no | 0.07485 | 0.0313 | 0.5712 | 0.2456 | 0.001285 | 1.0 | f f p f f p p p p f | p f p f |

## Setting

| quantity | value |
|---|---|
| base seed | 3920261208 |
| base settings | 8 |
| base settings with reference readings | 4 |
| noise levels | 0.5, 1, 2, 4, 8 |
| sessions campaign L, per cell | 300 |
| sessions campaign L with the two large filters, per cell of the highest level | 40 |
| sessions campaign S, per cell | 1000 |
| readings short plan | 10 |
| readings long plan | 200 |
| design digest | 02d27e1c30f0a552375f20b9090142f1b605c11ddf0f726606b0c395f65c4282 |

The digest is the SHA-256 of the levels and the drawn base settings as the runner records them
(JSON, sorted keys, no spaces). Every random stream is `stream_seed(base seed, campaign, base
setting, level, ...)`; sessions, filters and the reference use separate streams, and so do the
five levels of a base setting. One run; no session, no base setting and no level is added,
dropped or re-drawn after looking at a result.

## Campaigns

**L -- long plan, all 40 cells.** 300 sessions of 200 readings (the cycle fifty times);
`discrete-16`, `discrete-64`, `optimal-64`, `optimal-256` and the reference `discrete-1024`.
Per session and filter: the squared difference of `P(x = 1)` to the reference and to the
simulated bit, each averaged over the 200 readings, and the filter's effective number of
components averaged over the readings. On the first 40 sessions of every cell of the highest
level also `optimal-4096` and `discrete-4096` against the reference.

**S -- short plan, all 40 cells.** 1000 sessions of the base setting's short plan (ten
readings); the exact filter, `discrete-16` and `optimal-16`. Per session and filter, at the
last reading: the squared error of `P(x = 1)` against the exact filter (the per-session
function is that of campaign D of R38, unchanged).

## Predictions and decision rules

"Stated probability" is the registrant's probability, fixed here, that the prediction will be
confirmed. The Brier score of these twelve forecasts is reported with the outcome (a constant
0.5 scores 0.25). "Level 8" is the highest noise level, "levels 0.5 and 1" the two lowest.

| ID | Prediction | Rule | Stated probability |
|---|---|---|---|
| H30 | L: the advantage of `discrete-64` falls along the ladder | in every base setting `R64` at level 0.5 is above `R64` at level 1, that is above `R64` at level 2, and `R64` at level 4 and at level 8 are both below `R64` at level 2 (levels 4 and 8 are not compared with each other) | 0.90 |
| H31 | L: at the highest level the order is reversed in most base settings | paired difference of the MSE against the reference, optimal-256 minus discrete-64, per cell; Holm over the 40 cells: negative and rejected at level 8 in at least five of the eight base settings | 0.65 |
| H32 | L: at the two lowest levels `discrete-64` is ahead | in at least 15 of the 16 cells of levels 0.5 and 1 the mean difference optimal-256 minus discrete-64 is positive and the sign test over sessions (Holm over the 40 cells) rejects with `discrete-64` closer to the reference in more sessions | 0.90 |
| H33 | L: with the same number of components the discrete filter is not the less accurate one | paired difference of the MSE against the reference, optimal-64 minus discrete-64, per cell; Holm over the 40 cells: negative and rejected in none, positive and rejected in at least 34 of the 40 | 0.80 |
| H34 | L: the filter's own effective number of components orders the cells | rank correlation between `E_64` and `R64` over the 40 cells at most -0.95 | 0.70 |
| H35 | L: it tells the side of the reversal, N = 64 | the statement "discrete-64 is ahead of optimal-256 exactly if `E_64` is below 36" (that is 9 N / 16) is right in at least 36 of the 40 cells | 0.70 |
| H36 | L: the same share of N carries over to N = 16 | the statement "discrete-16 is ahead of optimal-64 exactly if `E_16` is below 9" is right in at least 34 of the 40 cells | 0.85 |
| H37 | L: there is a safe zone | every cell with `E_64` at most 16 has `R64` at least 2, every cell with `E_16` at most 4 has `R16` at least 2, and each of the two zones holds at least eight cells | 0.85 |
| H38 | L: reversal and advantage show without any reference | pooled z over the eight base settings of the Brier differences (current bit, all 200 readings) optimal-64 minus discrete-16: at most -4 at level 8 and at least 3 at level 0.5 | 0.90 |
| H39 | L: the reference holds at the highest level | level 8, first 40 sessions: 4 * MSE(optimal-4096 against the reference) is at most MSE(optimal-256 against the reference) in all eight base settings (for an exact reference the Monte Carlo rate predicts a factor of 16) | 0.75 |
| H40 | S: on ten readings `discrete-16` is closer to the exact filter than `optimal-16` in most sessions, in every cell | sign test over sessions on the squared errors at the last reading, per cell; Holm over the 40 cells: `discrete-16` closer in more sessions and rejected in all 40 | 0.95 |
| H41 | L: the test on the mean and the sign test do not contradict each other | optimal-256 against discrete-64: in no cell do the paired test on the mean and the sign test (each with Holm over the 40 cells) reject in opposite directions | 0.85 |

Every prediction is reported as CONFIRMED or REFUTED; a refuted prediction is a result, not a
reason to change a campaign.

Reported without a prediction: every per-cell figure of L and S (MSE, median squared error,
Brier score and effective number of components of every filter; the three pairs with paired
difference, ratio with interval, sign test and Brier difference; the reference's Brier score and
its own effective number of components; `discrete-4096` against the reference at level 8; run
time per session); the z-test on the mean for the short plans next to the sign test of H40.

## If the run stops with an error

The results file is written only at the end, so an aborted run leaves no figure. The cause is
fixed in a new commit that is listed under *Deviations*, and the whole run is repeated with the
same seed and the same rules.

## Limits stated before the run

* Eight base settings are a sample of the region declared in R38, and five levels are a grid.
  The 40 cells are not independent draws: the five cells of a base setting share every
  parameter but one. Counts of cells and the rank correlation therefore have no sampling theory
  behind them; they are compared with limits fixed here, and those limits were chosen on the
  twelve settings of R38 (see above). Whether rules fitted there hold on settings never seen is
  what this run can show; that they hold outside the declared region, for other numbers of
  particles than 16 and 64 or for other plan lengths, it cannot.
* The threshold `9 N / 16` and the zone `N / 4` are empirical. Nothing here derives them.
* The reference of campaign L is a particle filter, and its own error grows with the noise: in
  the exploration its effective number of components at level 8 reaches the order of its 1024
  components, where its cut is no longer nearly lossless. Differences between two candidates
  are not biased by that to first order, ratios are pulled towards 1. H39 tests the reference
  against the other filter family on 40 sessions per base setting only, and a refuted H39 would
  weaken the ratios at level 8, not the signs.
* "Comparable cost" means four times the particles for the sampled filter. Run times are
  reported and depend on the machine; no comparison at equal run time is made.
* The sign test (H32, H40, H41) is about the median of the per-session differences. H40 does not
  say that the mean squared error of `discrete-16` is smaller on short plans; the factor between
  the means is reported next to it, as in R38 (H18).
* Squared errors of a sampled filter have heavy right tails at low noise (R38, N-63). The z-tests
  on means in H31 and H33 can therefore lack power exactly where the difference is largest; H33
  allows six cells without a rejection for that reason, and its count is to be read together
  with the ratios.
* Monte Carlo error is part of every figure; model error is not quantified. All sessions are
  synthetic; nothing here is a statement about an instrument.
* The stated probabilities were written after the parameter values of the base settings had
  been printed (see above), so they may use what those values suggest; the rules may not. In
  the end they do not either: set next to the outcomes at level 8 on the settings of R38, the
  parameter values showed no pattern to go by.

## Deviations

None in the run: one run at the registration commit, with the registered runner, seed and
rules; nothing was added, dropped or repeated.

One in the wording of the report, found by a reading of protocol against runner while the run
was computing and before any result was seen (`docs/FINDINGS.md` section 13):

1. The sentence "Reported without a prediction: every per-cell figure of L and S (MSE, median
   squared error, Brier score and effective number of components of every filter; ...; run time
   per session)" lists the figures of campaign L. Campaign S reports, per cell, the MSE and the
   median squared error of both filters, the factor between the means, the z-test on the mean,
   the sign test and the mean number of components of the exact filter. It has no Brier score,
   no effective number of components and no run time: its per-session function is that of R38,
   as the section *Campaigns* says, and records none of them. The two filters of 4096 particles
   have no run time either. No rule uses any of these figures, and the runner was not changed.

## Outcome (appended after the run; rules above unchanged)

Run in a clean worktree at the registration commit `1a5b211` itself (`git_head` and `dirty` in
the results file; 35 minutes on four cores, 139 CPU-minutes). Results in
`docs/HYBRID_LADDER_RESULTS.json`, committed alone in `b671815`. One run, first attempt; no
session, no base setting and no level added, dropped or re-drawn.

**Twelve of twelve predictions CONFIRMED.** The stated probabilities expected 9.8 confirmations;
their Brier score is 0.042 (a constant 0.5 scores 0.25; a forecaster whose probabilities were
exactly right would expect 0.141). Every outcome fell on the side the forecasts leaned to;
twelve forecasts whose outcomes depend on each other cannot show that they were too low.

| ID | Stated probability | Verdict | Figures |
|---|---|---|---|
| H30 | 0.90 | CONFIRMED | holds in eight of eight base settings; `R64` falls from level to level in all of them, also from level 4 to level 8, which the rule did not ask |
| H31 | 0.65 | CONFIRMED | negative and rejected at level 8 in six base settings (five required); not rejected: `s03/x8` (`R64` = 1.06, p = 0.16) and `s11/x8` (0.99, p = 0.79) |
| H32 | 0.90 | CONFIRMED | 16 of 16 cells (15 required); `discrete-64` closer in at least 286 of 300 sessions in every one of them |
| H33 | 0.80 | CONFIRMED | positive and rejected in 39 of 40 cells (34 required), negative and rejected in none; not rejected: `s01/x8` (ratio 1.04, p = 0.41) |
| H34 | 0.70 | CONFIRMED | rank correlation -0.983 (limit -0.95) |
| H35 | 0.70 | CONFIRMED | right in 40 of 40 cells (36 required); `discrete-64` is ahead in 27 cells, all with `E_64` at most 35.6, and behind in 13, all with `E_64` at least 41.0 |
| H36 | 0.85 | CONFIRMED | right in 40 of 40 cells (34 required); `discrete-16` is ahead in 20 cells, all with `E_16` at most 8.67, and behind in 20, all with `E_16` at least 9.11 |
| H37 | 0.85 | CONFIRMED | zone of N = 64: 18 cells, smallest `R64` 6.07; zone of N = 16: 10 cells, smallest `R16` 18.5 (ratio 2 and eight cells required) |
| H38 | 0.90 | CONFIRMED | pooled z -22.9 at level 8 (limit -4) and +7.23 at level 0.5 (limit 3) |
| H39 | 0.75 | CONFIRMED | MSE(optimal-256) / MSE(optimal-4096) between 5.95 and 10.4 in the eight base settings (4 required; the Monte Carlo rate predicts 16 for an exact reference) |
| H40 | 0.95 | CONFIRMED | 40 of 40 cells; `discrete-16` closer in 83.3 % to 100 % of the sessions |
| H41 | 0.85 | CONFIRMED | no cell with opposite rejections |

Reported without a prediction, and needed to read the verdicts. The ranges, counts and bands
below are summaries made after the run from the per-cell figures the protocol lists:

* `R64` per level, smallest to largest over the eight base settings: 42 to 7.2e16 (level 0.5),
  2.8 to 3.4e6 (level 1), 0.73 to 108 (level 2), 0.47 to 2.4 (level 4), 0.29 to 1.06 (level 8).
  It is below 1 in 0, 0, 1, 5 and 7 of the eight cells of a level. `R16`: 5.7 to 1.7e10, 1.03
  to 7.8e3, 0.40 to 16, 0.21 to 0.85, 0.14 to 0.78; below 1 in 0, 0, 4, 8 and 8 cells.
* With the same number of components the ratio MSE(optimal-64) / MSE(discrete-64) is above 1 in
  all 40 cells; at level 8 it lies between 1.04 and 4.1.
* H35 and H36 are right in all 40 cells, but the sign of the mean difference is not settled in
  every one of them: by the Holm test over the 40 cells the difference is not significant in
  two cells for N = 64 (`s03/x8`, `s11/x8`) and in eight for N = 16 (`s01/x2`, `s02/x4`,
  `s03/x2`, `s03/x4`, `s09/x1`, `s10/x2`, `s11/x2`, `s11/x4`). Any threshold between 0.557 N
  and 0.640 N classifies the 40 cells for N = 64, any between 0.542 N and 0.569 N for N = 16;
  the registered 0.5625 N lies in both bands, the common band is 0.0125 N wide and both its
  edges are set by cells without a significant difference. On the 70 cases with a significant
  difference any threshold between 0.553 N and 0.629 N separates them. The noise level alone
  classifies 35 (N = 64) and 36 (N = 16) of the 40 cells.
* Pooled z of the Brier differences for the pair with 64 and 256 particles (optimal-256 minus
  discrete-64), levels 0.5 to 8: +4.7, +6.0, +0.8, -2.7, -5.4. For the pair of H38 at the three
  levels it did not use: +6.1 (level 1), -2.8 (level 2), -13.2 (level 4).
* The reference at level 8: `discrete-4096` differs from it by 2.7e-5 to 1.4e-4, which is 4 %
  to 14 % of the smaller of the two candidate errors of that cell; the effective number of
  components of the reference reaches 898.
* Short plans: the exact filter holds 128 to 2048 components at the last reading; the factor
  MSE(optimal-16) / MSE(discrete-16) lies between 13 and 2.6e7, and the z-test on the mean
  rejects in all 40 cells as well (Holm).
* Run time per session, one machine, one run: `optimal-256` takes 1.21 to 1.47 times as long
  as `discrete-64`, `optimal-64` 1.08 to 1.30 times as long as `discrete-16`.

What the confirmations are worth, what a reading of the figures after the run added (labelled
as such), the reading of protocol against runner and the self-critique: `docs/FINDINGS.md`,
section 13, findings N-69 to N-74.

## Cross-family review of the outcome (appended 2026-12-09; rules above unchanged)

An independent review by another model family (007acc2, R39 cross-family answer of 2026-12-09,
reviewed head `978da03`) found one point that restricts the section *Model, filters, scores*
above. It does not change a verdict of this run; it changes what the verdicts may be generalised
to. The registered text is left as it stands (check C3 of `scripts/verify_preregistration.py`);
the restriction is recorded here.

**NR-01: a shared reference does not preserve the sign of a difference in general.** Let `T` be
the exact posterior probability, `A` and `B` two candidates and `R` the reference. With
`D_T = E[(B-T)^2 - (A-T)^2]` and `D_R = E[(B-R)^2 - (A-R)^2]`,

    D_R = D_T - 2 E[(B - A)(R - T)].

The second term vanishes only under conditions, for example when the reference error `R - T` is
conditionally uncorrelated with the candidate difference `B - A`, or small against it. It is not
a property of a shared reference as such. Counterexample: `T = 0.5`, `A = 0.6`, `B = 0.7`,
`R = 0.8` gives `D_T = 0.03` and `D_R = -0.03`; the order of the two candidates flips. The
sentence above that rules about the side of 1 (H31, H32, H35, H36) "are not affected to first
order" therefore holds only under such conditions; ratios need not shrink towards 1 in general
either. By Cauchy-Schwarz,

    |D_R - D_T| <= 2 sqrt(E[(B - A)^2] E[(R - T)^2]),

so a sign measured against the reference is certified against `T` only where `|D_R|` exceeds
this bound with an independently validated upper limit on `E[(R - T)^2]`. This run has no such
limit: `T` is not available in campaign L, and the distance of the reference from
`discrete-4096` (4 % to 14 % of the smaller candidate error at level 8, *Outcome* above) is a
difference between two approximations, not a bound on the error of either. No numerical bound is
claimed here.

What stays: the verdicts of H31, H32, H35 and H36 are verdicts against the registered reference,
as their rules state. H38 compares one pair against the simulated bit value and is not exposed to
`R - T`, but it covers `optimal-64` against `discrete-16` only. The same review (NR-02, NR-03)
asks for both pairs against the simulated bit value with a paired proper-score difference, for
several independent references of both families, and for clusters of base settings rather than
cells as the unit of uncertainty; these belong to a separately registered next run, not to this
one.
