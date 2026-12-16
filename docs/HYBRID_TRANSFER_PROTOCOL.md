# R40 pre-registered campaigns: does the self-diagnosis rule transfer? (follow-up of R39)

**Status:** registered before any filter was run on the twenty base settings below. This file,
`scripts/hybrid_transfer.py` with its tests (`tests/test_r40_runner.py`) and the output of the
exploration on pilot base settings (`docs/HYBRID_TRANSFER_EXPLORATION.json`) are committed
together. The rules, thresholds, base settings, campaigns and session counts were fixed in a
draft (`c70889e`, not a registration) that held this protocol, the runner and the exploration
script, before the exploration ran; the exploration ran at that commit on a clean tree. A commit
after the draft (`a53fe1f`) added tests and the verifier's parser and touched neither the runner
nor this protocol. What changed since the draft is listed under *Changes since the draft*; no
rule is among it. The results file `docs/HYBRID_TRANSFER_RESULTS.json` is produced afterwards
by the unchanged runner. Changes after the run go under *Deviations* below, never into the
rules.

## Why this run

R39 (`docs/HYBRID_LADDER_PROTOCOL.md`, `docs/FINDINGS.md` section 13) found that the discrete
filter's own effective number of components `E_N` tells on which side of the reversal a cell
lies: "`discrete-N` is ahead of `optimal-4N` exactly if `E_N` is below `9 N / 16`" was right
in 40 of 40 cells for `N` = 64 and for `N` = 16. The partial cross-family review of R39 (NR-01
to NR-03, appended to that protocol) and the design notes that followed it
(`docs/R40_DESIGN_NOTES.md`) named three weaknesses of that evidence:

1. **A reference of the same family** (NR-01). The sides were judged against `discrete-1024`. A
   difference against a reference `R` is the difference against the exact posterior `T` minus
   `2 E[(B - A)(R - T)]`, and that term can flip a sign.
2. **Cells counted as if independent** (NR-03). The 40 cells share eight base settings and one
   model; "40 of 40" is a count of correlated cells, not of independent confirmations.
3. **Thresholds fitted next door** (NR-03). `9 N / 16` was fitted on R38 and confirmed on R39,
   with the same parameter region and the same plan lengths.

This run keeps the rule exactly as it was and changes everything around it: scores against the
simulated bit, so that no reference filter enters (1); the base setting as the unit, with one
value per base setting and an exact test over twenty of them (2); twenty new base settings, half
of them outside the region in which the rule was found, a new noise grid, new plan lengths and
two numbers of particles the rule has never been checked at (3).

## Scoring against the simulated bit

Let `x_t` be the simulated current bit at reading `t`, `T_t` the exact posterior probability
`P(x_t = 1 | y_1..y_t)`, and `A_t`, `B_t` the probabilities two filters report. Both filters see
the same readings and use their own random streams. Given the readings and the streams, `x_t`
is a Bernoulli draw with probability `T_t` (the readings were simulated by the model the
filters assume), so

    E[(A_t - x_t)^2 - (B_t - x_t)^2 | readings, streams] = (A_t - T_t)^2 - (B_t - T_t)^2,

because `E[(q - x_t)^2 | ...] = (q - T_t)^2 + T_t (1 - T_t)` for any `q` that does not depend on
`x_t`, and the second term cancels. The mean over the readings of a session and over the
sessions of a cell therefore estimates the difference of the mean squared errors against the
exact filter without bias, and without any reference filter. This is the strict propriety of
the Brier score (Gneiting & Raftery 2007, doi:10.1198/016214506000001437); the
cancellation in a paired difference is already used in `src/atomic_information_lab/paired.py`.
The price is variance: the simulated bit adds noise that the exact filter would not. Campaign S
measures that price where the exact filter runs, and checks the identity itself.

## Model, filters, scores

The switching linear-Gaussian model and the filters `optimal` and `discrete` (written `kind-N`
for `N` components) are those of R37 to R39. In addition:

* **Brier score** of a filter in a session: the mean over the readings of `(P(x_t = 1) - x_t)^2`
  with the simulated current bit `x_t`.
* **Pair**: `32` = `optimal-128` against `discrete-32`; `128` = `optimal-512` against
  `discrete-128` (four times the particles: the rule's pairs, "comparable cost" as in R38 and
  R39); `eq32` = `optimal-32` against `discrete-32`; `eq128` = `optimal-128` against
  `discrete-128` (equal number of components: both evaluate `2 N` reading densities per
  reading; what else they do -- the cut, or drawing and resampling -- is measured as run time).
* **Difference** of a pair in a cell: the paired difference over sessions of the Brier scores,
  sampled filter minus discrete filter (positive: the discrete filter is ahead), with its
  standard error; `z` = difference / standard error (0 if the standard error is 0).
* **Decided side** of a pair in a cell: Holm over the 120 cells of that pair (family-wise level
  0.05, two-sided normal p-values); +1 if rejected with a positive difference, -1 if rejected
  with a negative difference, 0 if not rejected.
* **Effective number of components** `E_N` of `discrete-N` in a cell: `1 / sum(w_i^2)` over
  both successors of every component after a reading and before the cut, averaged over the
  readings of a session and then over the sessions of the cell (as in R39).
* **Rule side** (frozen, R38 and R39): +1 ("discrete-N ahead") if `E_N < 9 N / 16`, else -1.
  For `N` = 32 the threshold is 18, for `N` = 128 it is 72.
* **Safe zone** (frozen, R39): `E_N <= N / 4` (8 for `N` = 32, 32 for `N` = 128).
* **Noise baseline** (frozen here): +1 if the noise factor is below `sqrt(N / 8)`, else -1 --
  the reversal point of R39 read off its outcomes by the noise level alone (between factors 2
  and 4 for `N` = 64, near 2 for `N` = 16; `sqrt(N / 8)` gives 2.83 and 1.41). For `N` = 32
  it says "ahead" at the factors 0.35, 0.7 and 1.4; for `N` = 128 also at 2.8. It is the
  competitor the rule has to beat: a user who knows the noise level but not the filter's weights.

## Design: twenty base settings, six noise levels

Base setting `i` (0 to 19) is drawn from the stream `stream_seed(base seed, 0, i)`:

* **inside** (`i` = 0 to 9): `k01`, `k10` between a third and three times their defaults
  (0.07, 0.045; logarithmic), `prior_one` between 0.2 and 0.8, `bias_prior_var` between a
  quarter and four times 0.25, `bias_drift_var` between a tenth and ten times 0.01
  (logarithmic), and with probability one half an autoregression of the offset between 0.9 and
  1 (else the random walk): the ranges of R38, rounded to four significant digits as there.
* **outside** (`i` = 10 to 19): the same five values from a wider box -- rates between a ninth
  and nine times, `prior_one` between 0.05 and 0.95, `bias_prior_var` between a sixteenth and
  sixteen times, `bias_drift_var` between a thirtieth and thirty times, autoregression between
  0.8 and 1 -- drawn again (whole draw) until at least two of the five values lie outside the
  ranges of R38.
* Even indices have reference readings, odd indices none. The short plan (12 readings, at least
  six of them on the target) and the cycle of the long plan (5 readings, at least two on the
  target) are drawn by the plan rule of R38 from the same stream; the long plan is the cycle
  twenty times (100 readings).

Each base setting is run at the noise factors 0.35, 0.7, 1.4, 2.8, 5.6 and 11.2 (the factor
multiplies the noise variance of every action). A *cell* is a base setting at one level,
written `sNN/xF`; there are 120. The levels were fixed before the base settings were drawn.

The drawn base settings (f = fast, p = precise, r = reference; "outside" = how many of the five
values lie outside the ranges of R38):

| i | stratum | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | outside | short plan | cycle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | inside | yes | 0.06297 | 0.1073 | 0.4716 | 0.1267 | 0.001161 | 1.0 | 0 | r p f f f f r f f p p r | f f p p r |
| 1 | inside | no | 0.03949 | 0.0573 | 0.4131 | 0.1468 | 0.002429 | 0.9667 | 0 | f f f p f f p p p f p f | p p p f p |
| 2 | inside | yes | 0.1107 | 0.1335 | 0.7451 | 0.3944 | 0.04415 | 1.0 | 0 | r r p f f p p p r p p f | f f f r f |
| 3 | inside | no | 0.07101 | 0.04056 | 0.745 | 0.2161 | 0.07646 | 0.9031 | 0 | f f f p f f f f p p f f | f p p p f |
| 4 | inside | yes | 0.07364 | 0.02 | 0.5616 | 0.3291 | 0.01617 | 1.0 | 0 | f r p r r p f p r f r p | f p p r r |
| 5 | inside | no | 0.1645 | 0.02582 | 0.4549 | 0.07391 | 0.08133 | 1.0 | 0 | p p p f f p f p p f f f | p f p p f |
| 6 | inside | yes | 0.06738 | 0.01644 | 0.712 | 0.16 | 0.02847 | 0.9243 | 0 | r r r p p p p r p r r f | r p r f f |
| 7 | inside | no | 0.02592 | 0.1148 | 0.4967 | 0.1289 | 0.08706 | 0.9549 | 0 | f f p f p f p f p p f f | f p f p p |
| 8 | inside | yes | 0.04442 | 0.02157 | 0.555 | 0.09554 | 0.05883 | 0.9744 | 0 | f r p r f r r f p p p r | f p p r p |
| 9 | inside | no | 0.1653 | 0.08126 | 0.6833 | 0.2433 | 0.005338 | 0.9384 | 0 | f f p f f f f f f f f f | f p p f f |
| 10 | outside | yes | 0.01359 | 0.01341 | 0.4645 | 1.381 | 0.0005993 | 1.0 | 4 | p p f f f p p r f f r f | f r f f p |
| 11 | outside | no | 0.0155 | 0.3668 | 0.1378 | 0.2662 | 0.262 | 1.0 | 4 | p p f p p f f f f f p p | p f f f f |
| 12 | outside | yes | 0.2768 | 0.07497 | 0.3647 | 0.09843 | 0.0004297 | 1.0 | 2 | p p f r r p f f r p r r | f f p r p |
| 13 | outside | no | 0.1694 | 0.01316 | 0.5673 | 0.03718 | 0.155 | 1.0 | 3 | p p f f f f p f f f f f | p f f p p |
| 14 | outside | yes | 0.3567 | 0.14 | 0.7004 | 0.2953 | 0.002344 | 1.0 | 2 | p f p p p r r f f f r f | r r p f f |
| 15 | outside | no | 0.02056 | 0.01693 | 0.4012 | 0.3994 | 0.1093 | 1.0 | 2 | f f p f p p f f p p p f | f f f p f |
| 16 | outside | yes | 0.2686 | 0.0454 | 0.7753 | 0.3218 | 0.0004645 | 0.8097 | 2 | p f p p p p r r r p p r | r f f f f |
| 17 | outside | no | 0.01455 | 0.1898 | 0.191 | 0.03139 | 0.07939 | 0.9346 | 4 | p p f p f p p p f f p f | p p f f f |
| 18 | outside | yes | 0.01166 | 0.2154 | 0.5012 | 0.1846 | 0.002921 | 1.0 | 2 | p f f r f p f f f p r r | r r f f r |
| 19 | outside | no | 0.01996 | 0.04368 | 0.1679 | 0.3393 | 0.2559 | 1.0 | 3 | p f p f f f p p p f f p | f p f f f |

## Setting

| quantity | value |
|---|---|
| base seed | 4020261215 |
| base settings | 20 |
| base settings inside the region of R38 | 10 |
| base settings with reference readings | 10 |
| noise levels | 0.35, 0.7, 1.4, 2.8, 5.6, 11.2 |
| sessions campaign L, per cell | 1000 |
| sessions campaign S, per cell | 500 |
| readings short plan | 12 |
| readings long plan | 100 |
| design digest | 8fb67352be32bfac4e3eb47ec5fb783d878f7cb5e1eb7f96de557e766f91ee7a |

The digest is the SHA-256 of the levels and the drawn base settings as the runner records them
(JSON, sorted keys, no spaces). Every random stream is `stream_seed(base seed, campaign, base
setting, level, ...)`; the session and each of the five filters use separate streams. One run;
no session, base setting or level is added, dropped or re-drawn after looking at a result.

## Campaigns

**L -- long plan, all 120 cells.** Sessions of 100 readings; `discrete-32`, `optimal-32`,
`optimal-128`, `discrete-128` and `optimal-512`, no reference filter. Per session and filter:
the Brier score, the effective number of components averaged over the readings, the run time.

**S -- short plan, all 120 cells: positive control of the scoring.** Sessions of the base
setting's short plan (12 readings); the exact filter and the same five filters. Per session and
pair: the mean over the readings of the Brier difference against the simulated bit (`y`) and of
the same difference with the exact filter's probability in place of the bit (`t`).

## The positive control

By the identity above, `y - t` has mean zero in every cell. Per base setting and pair, the six
cells are pooled (mean of the cell means, standard error from the cell standard errors); per
pair, all 120 cells are pooled. These 84 two-sided z-tests form one Holm family at family-wise
level 0.01. The control **passes** if none is rejected. If it fails, every verdict below is
**VOID** (the verdict the rule would have given is still reported, marked as such): a scoring
that is not unbiased where it can be checked is not trusted where it cannot.

## Cluster values

For base setting `c`, with the `z` of the pairs in its six cells:

* `ahead_c`: the mean of `z` over all (cell, N) of `c` with rule side +1, the pair of `N`
  being `32` or `128` (up to twelve values); undefined if there is none.
* `behind_c`: the same over the (cell, N) with rule side -1.
* `equal_c`: the mean of `z` of `eq32` and `eq128` over the six cells (twelve values).
* `delta_c`: the mean over the twelve (cell, N) of `(rule side - baseline side) / 2 * z`: zero
  where rule and baseline agree, `+z` where only the rule says "ahead", `-z` where only the
  rule says "behind". Positive when the rule is right more often, or by more, where the two
  disagree. Undefined if they agree in all twelve.

A base setting *contributes* to a test if its value is defined.

**Cluster test**: `sign_flip_test` (`src/atomic_information_lab/paired.py`) on the defined
values: the exact two-sided p-value over all `2^k` sign patterns (Fisher 1935, *The Design of
Experiments*, section 21). It assumes only that under the null hypothesis each base setting's
value is symmetric about zero and that base settings are independent (they are drawn
independently and share no random stream). The t-test on the same values with `k - 1` degrees of
freedom (`cluster_t_test`; Ibragimov & Mueller 2010, doi:10.1198/jbes.2009.08046) is reported
with its own Holm correction and decides nothing.

## Predictions and decision rules

"Stated probability" is the registrant's probability, fixed at registration, that the
prediction will be confirmed. The Brier score of these six forecasts is reported with the
outcome (a constant 0.5 scores 0.25). H42 to H45 form one Holm family at family-wise level 0.05 (the
four sign-flip p-values). A cluster prediction is **confirmed** if its test is rejected by Holm,
the sum of the values has the predicted sign, and at least eight base settings contribute.

| ID | Prediction | Rule | Stated probability |
|---|---|---|---|
| H42 | L: where the rule says "ahead", the discrete filter is ahead | cluster test on `ahead_c`: rejected by Holm, sum positive, at least 8 contributing base settings | 0.95 |
| H43 | L: where the rule says "behind", the sampled filter with four times the particles is ahead | cluster test on `behind_c`: rejected by Holm, sum negative, at least 8 contributing base settings | 0.80 |
| H44 | L: with the same number of components the discrete filter is ahead | cluster test on `equal_c`: rejected by Holm, sum positive, at least 8 contributing base settings | 0.95 |
| H45 | L: the rule beats the noise baseline where they disagree | cluster test on `delta_c`: rejected by Holm, sum positive, at least 8 contributing base settings | 0.85 |
| H46 | L: the rule is right in the cells that are decided | for `N` = 32 and for `N` = 128 separately, among the cells whose pair is decided: at least three decided on each side, and the balanced accuracy of the rule side (mean of the share right among the cells decided "ahead" and the share right among those decided "behind") at least 0.9 | 0.10 |
| H47 | L: there is a safe zone | no (cell, N) with `E_N <= N / 4` is decided "behind", and at least 24 of the 240 (cell, N) are in the zone | 0.85 |

Every prediction is reported as CONFIRMED, REFUTED or (control failed) VOID; a refuted
prediction is a result, not a reason to change a campaign. H46 and H47 count cells; they are
registered statements about this grid, not tests with a sampling theory (the cells of a base
setting are not independent).

Reported without a prediction: every per-cell figure of L (Brier score, effective number of
components and run time of every filter; the four pairs with difference, standard error, `z`,
p-value and decided side) and of S (`y`, `t` and `y - t` per pair with mean, standard error and
`z`; the exact filter's number of components); the cluster values of every base setting; the
cluster tests per number of particles (`ahead` and `behind` for `N` = 32 and for `N` = 128) and
per stratum (the four cluster values, inside and outside), each with its sign-flip and t-test
p-values; the rule's and the baseline's accuracy per `N` and per stratum; Spearman's rank
correlation between `E_N / N` and `z` over the 120 cells per `N`; the run time per session of
every filter; the forecast score of the six stated probabilities.

## Relation to the design notes

`docs/R40_DESIGN_NOTES.md` (not binding) is followed with these choices: rule 1 (score against
the simulated bit) and rule 2 (the bit never enters a filter) as above; rule 3 (log score) is not
used -- only the Brier score is computed, so no clip is needed; rule 4 (base setting as the unit)
with one change: the exact sign-flip test decides and the t-test is reported, because the
sign-flip test needs only symmetry and independence, while the t-test's validity for unequal
variances (Bakirov & Szekely 2006, doi:10.1007/s10958-006-0366-5) needs normal cluster values; rule
5 (comparisons limited by clusters): with twenty base settings the smallest attainable p-value is
`2 / 2^20`, and a test with `k` contributors cannot reach Holm's first threshold of 0.0125
unless `k >= 8` -- hence the eight contributors required; rule 6 (`R` only as a diagnostic): no
reference filter is run at all; rule 7 (measure where `T` is exact): campaign S; rule 8 (cost
matching): equal number of components (`eq32`, `eq128`, H44) is the arm at equal deterministic
cost, the rule's pairs (four times the particles) are kept as in R38 and R39 and their run times
are reported.

## What was seen before registration, and what was not

Not seen: any output of any filter on any of the twenty base settings above. No pilot, dry run,
exploration or test touches them; they were printed (parameters and plans only) to write the
table above.

Seen:

1. **R38 and R39** with their outcomes, post hoc descriptions and the review of R39.
2. **A scan of the diagnostic alone** (2026-12-15, scratch script, not in the repository; this
   paragraph is its record). On the twelve pilot base settings of an earlier layout of this draft
   (seed 900040, indices 0 to 5 inside and 6 to 11 outside, stream seed 900240 for the sessions)
   `E_N / N` of `discrete-16` to `discrete-128` was computed on 16 sessions at the noise
   factors 0.35 to 44.8; no Brier score and no other filter was computed. `E_N / N` rises with
   the noise and levels off; in settings with a small drift of the offset it stays far below
   `9 / 16` at every level (for `N` = 128 the largest value of one such setting was 0.04 at
   factor 44.8). Within factors up to 11.2 only five of the twelve reached `9 / 16` for
   `N` = 128 and eight for `N` = 32. A test with five contributors can never be rejected
   (smallest p-value `2 / 2^5`). The draft was therefore changed before it was committed: twenty
   base settings instead of twelve, and "ahead" and "behind" pooled over both `N` instead of
   four tests per `N` (which are now reported without a verdict).
3. **Plumbing runs of this draft on the pilot base settings** (seed 900040, the layout above): a
   structure-only run (30 sessions per cell), and two smoke runs of the exploration script with
   30 sessions per cell. Of these only completeness, finiteness, run times and the number of
   contributing base settings per cluster test (which depends on `E_N` alone) were looked at;
   no difference, `z`, p-value or verdict was printed. On the twenty pilot base settings 20,
   10, 20 and 18 base settings contribute to H42 to H45.
4. **`--replay-r39`**: the per-session function of this runner, fed with the random streams of
   R39, reproduces the stored Brier scores of all four filters of R39 in cells `s00/x0.5` and
   `s08/x0.5` bit for bit (eight figures, already public).
5. **The exploration** (`docs/HYBRID_TRANSFER_EXPLORATION.json`, run at `c70889e`): the draft
   runner on the twenty pilot base settings (seed 900040, the layout above) with 250 sessions
   per cell in L and 125 in S. Its figures are summarised in the next section. They were the
   first figures of this design that were looked at, and they set the stated probabilities.

## What the exploration showed (pilot base settings, not the registered ones)

* **Control**: passed; the largest of the 84 `|z|` is 2.49.
* **H42 to H45**: all four confirmed. H42 and H44: 20 contributing base settings, all values
  positive, sign-flip p-value `2 / 2^20`. H43: 11 contributing, sum -18.75, p-value 0.00195
  (ten of the eleven values negative). H45: 18 contributing, sum +5.87, p-value 0.000137. The
  t-test rejects in all four as well.
* **H46**: refuted. Against the simulated bit few cells are decided one by one: for `N` = 32,
  17 of 120 (12 "ahead", 5 "behind", the rule right in all 17); for `N` = 128 one cell.
* **H47**: confirmed; 165 of the 240 (cell, N) lie in the zone, none is decided "behind", the
  smallest `z` there is -1.21.
* **The price of the bit**: on the short plans of S, over the cells in which the difference
  against the exact filter has `|z| > 2`, the median ratio of `|z|` against the bit to `|z|`
  against the exact filter is 0.114 (pair `32`), 0.078 (`128`), 0.163 (`eq32`) and 0.113
  (`eq128`). Scoring against the bit costs a factor of about 6 to 13 in `z`; this is why the
  cells are combined per base setting before anything is decided.
* **Run time per session** (100 readings, this machine): `discrete-32` 0.0079 s, `optimal-128`
  0.0104 s, `discrete-128` 0.0271 s, `optimal-512` 0.0397 s, `optimal-32` 0.0031 s. At equal
  `N` the discrete filter takes about 2.5 times as long in this implementation; the rule's pairs
  (four times the particles) take about as long as each other (ratios 1.3 and 1.5).
* **The projection** to 1000 sessions confirms H42 to H45 in 100, 99.4, 100 and 99.9 % of 1000
  redrawn grids, H46 in 4.4 % and H47 in 2.8 %. For H46 and H47, which count single cells,
  the projection is not a guide: it centres each cell on its pilot estimate and adds the
  predictive variance, so for a cell without a true difference the projected `z` has a spread
  of 3 instead of 1, and among 165 zone cells some are then always decided "behind". This was
  seen only after the run of the exploration script; the script is kept as it ran.

**Stated probabilities.** H42 and H44 0.95: decided at the smallest attainable p-value already
with a quarter of the sessions; what is left is that the registered base settings differ. H43
0.80: on the pilot settings 11 of 20 base settings reach the rule's "behind" side; if the
registered ones behave alike, eight or more do with a probability of about 0.94, and the test
then rejects with high probability; the sign held in ten of eleven. H45 0.85: 18 contributors
and a small p-value, but the margin per base setting is small (the values lie between -0.04
and 1.25) and comes mostly from base settings with a small drift, where the baseline says "behind"
and the rule "ahead". H46 0.10: it needs three cells decided "behind" for `N` = 128; on the
pilot settings one of the 16 "behind" cells of `N` = 128 has a `z` that would double to beyond
the Holm limit (about 3.5) with four times the sessions. H47 0.85: no zone cell is near the
limit on the pilot settings; with true differences that are not negative, a zone cell is decided
"behind" by chance with a probability of at most about 0.05 over both pairs.

## Changes since the draft

1. The stated probabilities (runner: `FORECAST`, all 0.5 in the draft; protocol: "set after the
   exploration").
2. The status paragraph, the heading and item 5 of *What was seen*, the section *What the
   exploration showed*, and the sentence on the Brier score of the forecasts.
3. Nothing else: no rule, threshold, base setting, level, session count or campaign; the runner
   differs from the draft in `FORECAST` only (tested).

## If the run stops with an error

The results file is written only at the end, so an aborted run leaves no figure. The cause is
fixed in a new commit that is listed under *Deviations*, and the whole run is repeated with the
same seed and the same rules.

## Limits stated before the run

* Twenty base settings are a sample of two declared regions, and six levels are a grid. The
  cluster tests treat the base settings as independent draws, which they are by construction;
  they do not treat the cells as independent. H46 and H47 count cells and carry no sampling
  theory.
* The thresholds `9 N / 16` and `N / 4` and the noise baseline `sqrt(N / 8)` are empirical,
  carried over unchanged. Nothing here derives them, and `N` = 32 and 128 are new for all three.
* Scoring against the simulated bit is unbiased only if the bit is drawn from the model the
  filters assume; here it is by construction, and campaign S checks it where the exact filter
  runs (12 readings). On 100 readings it cannot be checked directly.
* The sign-flip test needs each cluster value to be symmetric about zero under the null
  hypothesis; a cluster value is a mean of `z`-values of 1000 sessions each, so its distribution
  is close to normal, but this is an approximation.
* Cells near the rule's threshold have small true differences; they make `ahead_c` and
  `behind_c` noisier without biasing them. A refuted H43 can mean that the rule is wrong or that
  the reversals are too small to be seen against the simulated bit; the per-cell figures and
  campaign S's power comparison tell which.
* `E_N` is estimated from the same sessions as the Brier differences; with 1000 sessions per cell
  its sampling error is small against most distances to the threshold, and the (cell, N) whose
  `E_N` lies within 5 % of `9 N / 16` are reported.
* Run times depend on the machine and are reported only. All sessions are synthetic; nothing here
  is a statement about an instrument.

## Deviations

None in the run: one run at the registration commit `73b049b` in a clean worktree, with the
registered seed, base settings, levels and session counts; it ended without error, and no
session, cell or campaign was added, dropped or repeated.

In the reporting, three points, found by an independent reading of the runner against this
protocol while the run was computing (before any figure of it existed):

1. The runner scores the forecasts only over predictions that are not VOID; had the control
   failed, the Brier score of the six forecasts promised above would have been missing. The
   control passed and the score is stored.
2. "The rule's and the baseline's accuracy per `N` and per stratum": for the baseline the runner
   stores only the number of cells whose point estimate lies on the baseline's side, not the
   counts among decided cells. Those are computed in the outcome below from the stored per-cell
   table (arithmetic on stored figures, no new session) and labelled.
3. Campaign S's power comparison is stored as the lists of `z` against the bit and against the
   exact filter; the median ratio quoted below is computed from them, as for the exploration.

## Outcome (appended after the run; rules above unchanged)

**Run.** 2026-12-15, 22:54:18Z to 23:42:35Z, four cores, 193 CPU-minutes by the runner's count
(L 175, S 18). The results file `docs/HYBRID_TRANSFER_RESULTS.json` was committed alone in
`7a0dbc3`, the direct child of the registration (`verify_preregistration.py --chain r40`: C1 to
C5 pass, nothing else differs between the two commits). External anchor (GitHub activity log of the branch, not
commit dates): the registration was pushed at 22:54:12Z, the results at 23:42:49Z.

**Positive control: passed.** None of the 84 tests is rejected at family-wise level 0.01; the
largest `|z|` is 2.40 (`s03/128`, p = 0.016). Pooled over all 120 cells, `y - t` has
`z` = +0.93, -0.63, +0.20 and +0.85 for the pairs `32`, `128`, `eq32` and `eq128`.

| ID | Verdict | Figures |
|---|---|---|
| H42 | CONFIRMED | 20 base settings contribute, all values positive; sum +56.06; sign-flip p = 2 / 2^20 = 1.9e-6; t = 11.3 (df 19), p = 6.7e-10 |
| H43 | CONFIRMED | 11 contribute, ten negative (`s01`: +1.17); sum -36.62; p = 6 / 2^11 = 0.0029; t = -4.05 (df 10), p = 0.0023 |
| H44 | CONFIRMED | 20 contribute, all positive; sum +136.29; p = 1.9e-6; t = 17.1 (df 19), p = 5.6e-13 |
| H45 | CONFIRMED | 14 contribute (in the other six, rule and baseline agree in all twelve (cell, N)), ten positive, four negative (`s05` -0.06, `s15` -0.10, `s16` -0.25, `s19` -0.30); sum +5.98; p = 0.0161, the largest of the four and below its Holm limit of 0.05; t = 2.65 (df 13), p = 0.020 |
| H46 | CONFIRMED | `N` = 32: 72 of 120 cells decided, 54 "ahead" (53 as the rule says), 18 "behind" (17), balanced accuracy 0.963; `N` = 128: 20 decided, 17 "ahead" (17), 3 "behind" (3), balanced accuracy 1.0 -- three "behind" is the registered minimum |
| H47 | CONFIRMED | 148 of the 240 (cell, N) lie in the zone (63 for `N` = 32, 85 for `N` = 128); none is decided "behind", 64 are decided "ahead"; the smallest `z` in the zone is +0.31 (`N` = 32) and -1.06 (`N` = 128) |

The t-tests on the same cluster values reject in all four as well (their own Holm family).
**Forecasts**: six of six confirmed where the stated probabilities expected 4.5; Brier score
0.150 (a constant 0.5 scores 0.25; exactly right probabilities would expect 0.100). Of the
0.150, 0.135 come from H46, stated at 0.10.

**Reported without a prediction.**

* Decided cells per level, "ahead" / "behind" / not decided of 20, from noise factor 0.35 to
  11.2: pair `32` 17/0/3, 15/0/5, 12/0/8, 7/1/12, 3/7/10, 0/10/10; pair `128` 4/0/16, 5/0/15,
  6/0/14, 2/0/18, 0/0/20, 0/3/17; `eq32` 111 "ahead", one "behind" (`s16/x11.2`, z = -2.86),
  eight not decided; `eq128` 108 "ahead", none "behind", twelve not decided.
* The two decided cells against the rule, both for `N` = 32 and both in base settings of the
  outside stratum: `s12/x2.8` (`E_32 / 32` = 0.586, rule "behind", decided "ahead" with
  z = +4.18; within 5 % of the threshold) and `s17/x11.2` (0.428, rule "ahead", decided
  "behind" with z = -3.34). For `N` = 128 no decided cell is against the rule.
* By stratum, among decided cells: `N` = 32 inside 36 decided, all as the rule says (24
  "ahead", 12 "behind"); outside 36, of which 34 (29 of 30 "ahead", 5 of 6 "behind", balanced
  accuracy 0.9); `N` = 128 inside 10 (9 and 1), outside 10 (8 and 2), all as the rule says.
* Point estimate on the named side, all 120 cells: the rule 104 (`N` = 32) and 108 (`N` =
  128), the baseline 95 and 93; inside / outside: rule 53 / 51 and 51 / 57, baseline 52 / 43
  and 46 / 47.
* Cluster tests per `N`: `ahead-32` 20 contribute, p = 1.9e-6; `behind-32` 11, sum -45.16,
  p = 0.0029; `ahead-128` 20, p = 1.9e-6; `behind-128` 9, sum -13.82, p = 0.023. Per stratum
  (ten base settings each, smallest attainable p-value 2 / 2^10 = 0.002 with ten contributors):
  inside `ahead` 10 contribute, p = 0.002; `behind` 8, p = 0.023; `equal` 10, p = 0.002;
  rule over baseline 6, p = 0.063; outside `ahead` 10, p = 0.002; `behind` 3, p = 0.25;
  `equal` 10, p = 0.002; rule over baseline 8, p = 0.20.
* Spearman's rank correlation between `E_N / N` and `z` over the 120 cells: -0.764 (`N` = 32)
  and -0.615 (`N` = 128).
* `E_N` within 5 % of `9 N / 16`: `s04/x11.2`, `s05/x2.8`, `s07/x2.8`, `s12/x2.8`, `s16/x5.6`
  (`N` = 32); `s00/x5.6`, `s02/x2.8`, `s07/x5.6` (`N` = 128).
* Run time per session of 100 readings (this machine): `discrete-32` 0.0078 s, `optimal-32`
  0.0030 s, `optimal-128` 0.0103 s, `discrete-128` 0.0268 s, `optimal-512` 0.0392 s; the rule's
  pairs differ by factors of 1.32 (`optimal-128` / `discrete-32`) and 1.46 (`optimal-512` /
  `discrete-128`).
* Campaign S: over the cells whose difference against the exact filter has `|z| > 2` (119,
  120, 120 and 119), the median ratio of `|z|` against the bit to `|z|` against the exact
  filter is 0.085 (`32`), 0.050 (`128`), 0.173 (`eq32`) and 0.082 (`eq128`). Against the
  exact filter the difference favours the discrete filter in all 120 cells for all four pairs on
  these 12-reading plans (point estimates; `|z|` from 1.9 to 34). The exact filter carries 128
  to 8192 components at the last reading (cell means).

**Post hoc** (computed from the results file after the run; no session added):

1. The baseline among decided cells (deviation 2): `N` = 32, right in 44 of the 54 "ahead" and in 18
   of the 18 "behind", balanced accuracy 0.907 (inside 19 of 24 and 12 of 12, 0.896; outside 25 of
   30 and 6 of 6, 0.917, above the rule's 0.900 there, though by count 31 of 36 against the rule's
   34 of 36); `N` = 128, 17 of 17 and 3 of 3, 1.0, in both strata. The noise baseline would have met
   the limit of H46 as well. H46 does not separate the rule from the baseline, and neither does H42:
   the same cluster value taken on the baseline's "ahead" side is positive in 20 of 20 base settings
   (sum +66.97, p = 2 / 2^20). H43 and H45 do: on the baseline's "behind" side it is negative in
   only 11 of 20 (sum -14.14, p = 0.27), where the rule's is negative in ten of eleven (H43); H45 is
   the registered comparison of the two.
2. Where rule and baseline disagree, the rule always says "ahead" and the baseline "behind" (the
   higher levels at which `E_N` stays small). `N` = 32: 33 such cells, 21 with the point
   estimate on the rule's side, ten decided, nine of them as the rule says (not `s17/x11.2`);
   `N` = 128: 25 such cells, 20 on the rule's side, none decided. Cell by cell, H45 rests on
   ten decided cells of `N` = 32.
3. Thresholds on the decided cells: for `N` = 32 none classifies all 72 (decided "ahead" up to 0.586
   `N`, "behind" from 0.4277 `N`); the best, any threshold above 0.4247 `N` up to 0.4277 `N`, gets
   71; 0.5 `N`, the registered 9/16 `N` and 0.6 `N` get 70. For `N` = 128 any threshold between
   0.257 `N` and 0.653 `N` classifies all 20.
4. Size: per level, the mean over the twenty base settings of the Brier difference of pair `32` is
   +6.0e-4, +5.5e-4, +4.8e-4, +1.1e-4, -7.5e-4 and -1.75e-3, that is +1.25 %, +0.99 %, +0.71 %,
   +0.13 %, -0.71 % and -1.39 % of the mean Brier score of `discrete-32`; for pair `128` between
   +0.32 % and -0.12 %; at equal `N` from +4.65 % to +1.96 % (`eq32`) and from +1.26 % to +0.76 %
   (`eq128`). The differences of the rule's pairs are thus at most about 1.4 % (`N` = 32) and 0.3 %
   (`N` = 128) of the score. The score against the bit contains the variance of the bit itself,
   which no filter removes; these shares are not a measure of practical size.
5. The forecast of H46. On the pilot base settings at a quarter of the sessions 17 and 1 cells
   were decided (`N` = 32 and 128); here 72 and 20. The probability of 0.10 was argued from the
   one pilot cell of `N` = 128 that might cross the Holm limit and did not allow for how many
   more cells four times the sessions decide; the projection that also pointed low was known to
   be no guide for counts of cells (see the exploration above). One outcome cannot show that a
   probability was wrong; this one cost most of the Brier score.
