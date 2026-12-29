# R42 pre-registered campaign: merging against sampling, and the rest of the self-diagnosis rule

**Status:** registered before any filter was run on the 64 base settings below. This file,
`scripts/hybrid_merge_campaign.py` with its tests (`tests/test_r42_runner.py`) and the output of the exploration on pilot
base settings (`docs/HYBRID_MERGE_EXPLORATION.json`) are committed together. A first draft (`dd8f6bc`) was explored and read by
an independent reviewer of the same model family; the second one (`9b802a2`) contains what followed from both (section *Changes since the first draft*) and
was explored again at that commit on a clean tree. Since then only this paragraph, the stated probabilities and the section
*What the exploration showed* have changed. The evaluation of the results by separate code
(`tests/test_r42_results.py`) was committed before the run as well (`71a29cf`). The results file
`docs/HYBRID_MERGE_RESULTS.json` is produced afterwards by the unchanged runner. Changes after the run go under
*Deviations* below, never into the rules.

## Why this run

R37 to R41 asked which *particle* filter follows the hybrid model best over long sessions, and ended
with a rule for choosing between two of them. An audit on 2026-12-28 found that the comparison had left
out the obvious opponents. Given the path of the bit, the offset has the same variance for every
path, so the exact posterior is a set of weighted points on four lines, blurred by one common
Gaussian, and the points never spread over more than an interval of length 1
(`src/atomic_information_lab/hybrid_merge.py`). A distribution of that kind needs no random draw:

* **`merged-w1`**: `merged_filter` with `width` = 1. Points within one standard deviation of each other
  are replaced by at most two that keep mass, mean, variance and third moment. One merge changes the
  filter distribution by at most 9.1e-4 in total variation, and the error *averaged over sessions drawn from the
  model* grows at most linearly in their length (proof in the module, tested in `tests/test_r42_merge.py`). A single
  session has no such guarantee.
* **`one-gaussian`**: a textbook filter for switching models, one Gaussian for each of the four pairs
  `(x0, x)`, updated and then collapsed to weight, mean and variance (Kim 1994,
  doi:10.1016/0304-4076(94)90036-1; second-order generalised pseudo-Bayes. The interacting multiple
  model filter of Blom & Bar-Shalom 1988, doi:10.1109/9.1299, is related but mixes before the update).

If the audit is right, the question of R37 to R41 was asked about the wrong family, and the practical
advice of the README changes. The run can refute that.

The same filter with a small width gives what R40 and R41 did not have: a near-exact reference for
sessions of 100 readings. It is used to test again three points R41 left open: whether the zones of the rule
hold on new base settings (they were read off the data of R41); whether the discrete filter is ahead just below
the threshold of the rule (H51 of R41 was refuted without being decided: 18 of 30, p = 0.36); and whether, by its own
`E_N`, a single session falls on the right side more often than not. With about 30 base settings in the band the second
point can again end undecided.

## Model, filters, scoring

Model, plans and the four sampled filters are those of R41: `discrete-32`, `optimal-128`, `discrete-128`,
`optimal-512`. New are `merged-w2`, `merged-w1`, `merged-w0.5` (the number is the width) and
`one-gaussian`. The **reference** is `merged_filter` with width 1/16.

The **error** of a filter in a session is the mean over the readings of the squared difference of its
`P(x_t = 1)` to that of the reference. R40 and R41 used the Brier score against the simulated bit;
the difference of two Brier scores has the same expectation as the difference of two errors
(derivation in the R40 protocol), but carries the noise of the bit. Whether the two agree is part of
the control. The error of a filter in a base setting is its mean over sessions and levels. It is a *squared*
distance: a factor of 10^5 in the error is a factor of about 300 in the distance. For the written bit the same is
reported; for the log-likelihood the error is the absolute difference at the last reading.

`E_N` is the mean over the readings of `trace.ess` of `discrete-N`, as before. **Zones** of `E_N / N`: *low*
below 3/8, *band* from 3/8 to below 9/16, *middle* from 9/16 to below 3/4, *high* from 3/4. The
threshold 9/16 is that of R38; 3/8 and 3/4 were chosen after R41.

## Design: 64 base settings, six noise levels

Base setting `i` is drawn as in R41 (the "outside" draw of R40, stream `stream_seed(base seed, 0, 10 + i)`)
from another seed; none of them occurred before. Every base setting is run at all six levels: 384 cells.
Letters in the plans: `f` fast, `p` precise, `r` reference.

| i | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | short plan | long cycle |
|---|---|---|---|---|---|---|---|---|---|
| 0 | yes | 0.1322 | 0.01242 | 0.1267 | 1.377 | 0.03867 | 1.0 | f f p f p f p r p p p p | p f r p r |
| 1 | no | 0.07871 | 0.2763 | 0.4535 | 0.04761 | 0.003513 | 1.0 | f f f f f f p f f p f f | p f f f f |
| 2 | yes | 0.1264 | 0.01402 | 0.715 | 3.509 | 0.001826 | 0.8076 | f f f p r r p r r f p f | f r f f r |
| 3 | no | 0.01188 | 0.09131 | 0.3579 | 0.6879 | 0.1861 | 0.9885 | f f p p f f p f f f p f | p p f p f |
| 4 | yes | 0.3061 | 0.01433 | 0.2426 | 0.9589 | 0.001582 | 1.0 | f f r r f f r r p r p p | p f f r p |
| 5 | no | 0.01195 | 0.04354 | 0.4429 | 0.02739 | 0.001309 | 1.0 | p p p p p f f f f p p f | p p f p f |
| 6 | yes | 0.1978 | 0.005238 | 0.8846 | 0.2655 | 0.1645 | 0.9707 | r f p p f p f p p p f p | p f f p r |
| 7 | no | 0.5039 | 0.2286 | 0.3759 | 1.191 | 0.1955 | 1.0 | f f p f p p f f f p f f | f p p f p |
| 8 | yes | 0.06841 | 0.3001 | 0.391 | 0.03003 | 0.001619 | 0.8823 | f f f r p r p f f r r p | p f p r f |
| 9 | no | 0.009125 | 0.01231 | 0.5736 | 0.01753 | 0.02022 | 0.8308 | p f f f f p p f f f f f | p p p f p |
| 10 | yes | 0.3358 | 0.01116 | 0.4196 | 0.06215 | 0.1588 | 0.8804 | p f p f r f p p r p p r | f p p f r |
| 11 | no | 0.1537 | 0.1082 | 0.3748 | 2.491 | 0.0008747 | 1.0 | p p f p f f f f f f f f | f p f f f |
| 12 | yes | 0.02124 | 0.01438 | 0.2716 | 0.1533 | 0.005553 | 1.0 | f p p p r p r f p f r f | r f p f f |
| 13 | no | 0.009014 | 0.3387 | 0.1189 | 0.1984 | 0.004441 | 1.0 | f f p f p p f p p f p p | p f f p f |
| 14 | yes | 0.008997 | 0.007408 | 0.4005 | 1.22 | 0.08029 | 0.9383 | r r f f f r f r f p p p | f f r f f |
| 15 | no | 0.211 | 0.1604 | 0.7671 | 1.164 | 0.006326 | 1.0 | f f f f p f p f p f f p | p f p f f |
| 16 | yes | 0.01056 | 0.01187 | 0.9114 | 0.04536 | 0.1983 | 0.8391 | r p r f p r r r f r f p | r f p f p |
| 17 | no | 0.008541 | 0.242 | 0.7368 | 1.737 | 0.01838 | 0.9321 | f f f f f f f f p p f f | f p f p f |
| 18 | yes | 0.05839 | 0.00922 | 0.2129 | 1.858 | 0.0003854 | 0.9092 | r r r f r f p f f f r f | p r r f p |
| 19 | no | 0.3456 | 0.3358 | 0.6806 | 0.0209 | 0.0004865 | 1.0 | f f f f f p f f p f f f | f p p p f |
| 20 | yes | 0.1582 | 0.2056 | 0.844 | 0.6111 | 0.0004487 | 0.8779 | f p p p r f r f p f f f | r r p p f |
| 21 | no | 0.2306 | 0.08762 | 0.8792 | 0.8176 | 0.05361 | 1.0 | f p f f f p f f f f f f | p f p p p |
| 22 | yes | 0.09223 | 0.01228 | 0.3547 | 1.869 | 0.0004579 | 1.0 | r f r f f f r f r f p r | p f p p r |
| 23 | no | 0.008644 | 0.1573 | 0.7745 | 0.1594 | 0.01564 | 1.0 | p p f p p p f p f f f f | f f f p f |
| 24 | yes | 0.03051 | 0.05499 | 0.647 | 3.045 | 0.0004679 | 1.0 | p r r r f r p f p r f r | r f p p f |
| 25 | no | 0.008729 | 0.05962 | 0.1366 | 0.01622 | 0.002528 | 1.0 | p f f p p p f f f p f f | p f p f f |
| 26 | yes | 0.1232 | 0.01078 | 0.296 | 0.05442 | 0.002549 | 1.0 | f r f f f r f p r r p r | f p r p p |
| 27 | no | 0.0549 | 0.2929 | 0.9344 | 0.1064 | 0.08871 | 0.8001 | f f p f f f p f f p f p | f p p p p |
| 28 | yes | 0.009797 | 0.2705 | 0.6254 | 0.1165 | 0.03715 | 0.8193 | p r p p f r r f f f f p | f r f f r |
| 29 | no | 0.06249 | 0.02125 | 0.08595 | 0.01754 | 0.002134 | 0.9952 | p f f p f p f p f p p f | p p p f f |
| 30 | yes | 0.01353 | 0.3297 | 0.5202 | 0.3607 | 0.04101 | 0.821 | r r f f p p r p p r r p | f f r f f |
| 31 | no | 0.1736 | 0.07683 | 0.1936 | 0.2163 | 0.0008505 | 1.0 | f f f f f p p p p f p p | p p f f p |
| 32 | yes | 0.02258 | 0.1045 | 0.7862 | 2.717 | 0.004454 | 1.0 | r r f f f r f f p f p p | f p f f r |
| 33 | no | 0.17 | 0.006246 | 0.2043 | 0.09551 | 0.1069 | 0.9724 | f p f p p p p f p f f f | f p f p p |
| 34 | yes | 0.03629 | 0.3055 | 0.5578 | 0.7509 | 0.0006522 | 0.9334 | f f r f p f r p f r f f | p r p p p |
| 35 | no | 0.05262 | 0.01262 | 0.8348 | 0.5677 | 0.0783 | 1.0 | f p p f p f f p f p p f | f f f f f |
| 36 | yes | 0.02799 | 0.01467 | 0.7919 | 0.0342 | 0.03008 | 1.0 | r f r f r p f f f f p p | f r p r p |
| 37 | no | 0.02093 | 0.005608 | 0.3634 | 0.5523 | 0.002284 | 0.8536 | f f p f p p f p f f f p | f f f p f |
| 38 | yes | 0.01192 | 0.02166 | 0.5038 | 0.01917 | 0.04394 | 1.0 | f f r p p p r r p p p f | f f p r r |
| 39 | no | 0.05122 | 0.01354 | 0.4655 | 0.0274 | 0.1497 | 0.9958 | f f f p f f p p f p p p | p f f f f |
| 40 | yes | 0.5459 | 0.01455 | 0.7563 | 0.06804 | 0.2993 | 1.0 | r p f f p r p p p f p f | f p f f r |
| 41 | no | 0.02036 | 0.3641 | 0.6897 | 2.13 | 0.06539 | 0.9694 | p f p p f p f f f f f p | p f f f f |
| 42 | yes | 0.371 | 0.02258 | 0.245 | 2.854 | 0.04149 | 1.0 | f r r f r r p p p p r f | f p r f p |
| 43 | no | 0.03475 | 0.02969 | 0.6225 | 1.561 | 0.1032 | 1.0 | f f p p p p f f p f f p | f p f f p |
| 44 | yes | 0.01242 | 0.01223 | 0.7618 | 0.1057 | 0.02358 | 0.9712 | p p p p f f f p f p r f | f r p f f |
| 45 | no | 0.4476 | 0.01089 | 0.2334 | 1.435 | 0.001124 | 1.0 | f p f f f f p f p f f p | f f f f f |
| 46 | yes | 0.2011 | 0.1667 | 0.5381 | 0.7265 | 0.1436 | 1.0 | f r r p f f f f r f r f | r f p f r |
| 47 | no | 0.04676 | 0.005725 | 0.3264 | 0.166 | 0.0004895 | 0.8792 | p f p p f p f p f f f f | p p p f p |
| 48 | yes | 0.1973 | 0.01172 | 0.8595 | 0.03454 | 0.0004071 | 1.0 | p f p f f r r f p p f p | r p p f r |
| 49 | no | 0.04922 | 0.008185 | 0.1499 | 0.07972 | 0.001201 | 0.9814 | f p f f f p f f f f p f | f f f f f |
| 50 | yes | 0.1713 | 0.2215 | 0.8685 | 0.01771 | 0.002217 | 0.9341 | p r r f p r p p f f f p | r p p f f |
| 51 | no | 0.096 | 0.007009 | 0.9237 | 0.1283 | 0.04622 | 1.0 | f f f f f f p f p f f f | p f f f p |
| 52 | yes | 0.02896 | 0.3517 | 0.7728 | 0.01656 | 0.0005979 | 0.9047 | r p f f p f r p f r f f | p f r p p |
| 53 | no | 0.02069 | 0.02 | 0.9084 | 0.521 | 0.1166 | 1.0 | p f f f p p f p f p p f | f f p f f |
| 54 | yes | 0.6051 | 0.02085 | 0.6745 | 0.01936 | 0.1406 | 0.8878 | p r f f p f f r p p r f | f p f r p |
| 55 | no | 0.2695 | 0.1122 | 0.3041 | 2.008 | 0.0004963 | 1.0 | p p p f p f f p f f f f | p f f f p |
| 56 | yes | 0.04336 | 0.1992 | 0.5284 | 0.06157 | 0.2893 | 1.0 | f r p r r f r f f f p p | r f p f r |
| 57 | no | 0.5765 | 0.06653 | 0.07203 | 0.02441 | 0.08086 | 0.9731 | f p f f f f f p f p p f | f p p p p |
| 58 | yes | 0.0135 | 0.008494 | 0.3217 | 0.5053 | 0.005405 | 1.0 | f r f f p f p f p r r p | r f f p p |
| 59 | no | 0.06282 | 0.2289 | 0.8088 | 0.04632 | 0.002083 | 1.0 | f f f f p p p f f p f f | p f f p f |
| 60 | yes | 0.5632 | 0.228 | 0.8266 | 0.03413 | 0.02869 | 0.8535 | p f f r f r r r f f f p | f r p f p |
| 61 | no | 0.2899 | 0.0893 | 0.8601 | 2.343 | 0.02626 | 1.0 | p p p f f f f p p p p f | p p f f f |
| 62 | yes | 0.02323 | 0.391 | 0.3409 | 0.9274 | 0.04745 | 1.0 | f p f p p f r r r p f r | r r p r f |
| 63 | no | 0.5334 | 0.01995 | 0.7152 | 0.0289 | 0.05503 | 1.0 | p p f f f p f f f f p p | f f p f f |

## Setting

| quantity | value |
|---|---|
| base seed | 4220261228 |
| base settings | 64 |
| base settings with reference readings | 32 |
| noise levels | 0.35, 0.7, 1.4, 2.8, 5.6, 11.2 |
| sessions campaign P, per cell | 60 |
| sessions campaign L, per cell | 100 |
| sessions campaign G, per cell | 1 |
| sessions campaign X, per cell | 2 |
| readings short plan | 12 |
| readings long plan | 100 |
| width of the reference | 0.0625 |
| design digest | 511ae6297504a3455711f01304e9cc59e757849342df767173c49b98b23da522 |

The digest is the SHA-256 of the levels and the drawn base settings as the runner records them. Every
random stream is `stream_seed(base seed, campaign, base setting, level, ...)`. One run; no session,
base setting or level is added, dropped or re-drawn after looking at a result. The run keeps a journal
of finished units (`scripts/run_journal.py`), so an interruption costs the units in flight; nobody
reads the journal before the run is complete.

## Campaigns

* **P -- pilot**, all cells: `E_32` and `E_128` from sessions of their own. They alone assign the zone of a cell.
* **L -- long sessions**, all cells: all eight filters and the reference on the same readings.
* **G -- control, long sessions**, all cells: the reference against a point-mass filter that carries the
  densities on a grid and knows neither paths nor components (`tests/_hybrid_grid.py`).
* **X -- control, short plans**, all cells: the reference against the exact filter.

## The control

The control **passes** if all of this holds; otherwise every verdict is **VOID**:

1. in no session of G and X does the reference differ from the other computation by more than 1e-6
   in `P(x_t = 1)` or `P(x_0 = 1)` at any reading. The point-mass filter of G shares no code and no idea
   with the reference. The exact filter of X shares its recursion and checks the merging only;
2. none of 18 two-sided z-tests is rejected by Holm at family-wise level 0.01. Per noise level, pooled over the
   base settings: the reference is calibrated (`(T - x)^2 - T (1 - T)` has mean zero for the simulated
   bit `x`), and for each of the pairs `optimal-128` / `discrete-32` and `optimal-512` / `discrete-128` the
   difference of the Brier scores minus the difference of the errors has mean zero (a check of the scoring of R40 and
   R41 at 100 readings, which they could make at 12 only; not rejecting shows no sign of a bias, not its absence).

## Predictions and decision rules

The deciding test is the exact two-sided sign test with one value per base setting, as in R41. All 13 sign
tests form one Holm family at level 0.05. A sign test **counts** if Holm rejects it, the majority has the
stated sign, and at least 10 base settings have a non-zero value; a prediction is confirmed if all
its tests count and its other conditions hold. REFUTED therefore covers two cases, which are told apart
for every test: *decided against* (Holm rejects, at least 10 values, the other sign) and *not decided*.
The median of the values stands next to every test.

* **Value for H52 and H54**: error of the sampled filter minus error of the deterministic one, in a base setting.
* **Value for H55 to H57**: mean of "error of `optimal-4N` minus error of `discrete-N`" over the cells of the base
  setting in the zone. Positive: the discrete filter is closer to the reference.
* **Value for H58**: over all sessions of the base setting whose *own* `E_N` lies in the zone, the share in
  which `discrete-N` has the smaller error (a tie counts one half), minus one half.
* **Gain** (H52): `log10` of the ratio of the two errors, median over the base settings with its order-statistic
  interval (coverage at least 95 %). In every logarithm an error below 1e-30 (rounding) counts as 1e-30.
* **Order** (H53): the exponent `p` in "root mean squared error proportional to `width^p`" between widths 1 and
  0.5, one value per base setting, median with interval. The theory says 4.

| ID | Prediction | Confirmed if | Stated probability |
|---|---|---|---|
| H52 | `merged-w1` is closer to the reference than `discrete-128` and than `optimal-512`, by five orders of magnitude in the squared distance | both sign tests count, positive; lower limits of both median gains at least 5 | 0.72 |
| H53 | the error of merging falls with the fourth power of the width | the interval of the median order lies between 3.5 and 4.5 | 0.93 |
| H54 | even one Gaussian per pair of bits is closer than `discrete-128` and than `optimal-512` | both sign tests count, positive | 0.96 |
| H55 | low zone: `discrete-N` is closer than `optimal-4N`, for `N` = 32 and for 128 | both sign tests count, positive | 0.98 |
| H56 | high zone: `optimal-4N` is closer, for `N` = 32 and for 128 | both sign tests count, negative | 0.94 |
| H57 | band, `N` = 32: `discrete-32` is closer in the mean over the band (the question of H51 of R41) | the sign test counts, positive | 0.5 |
| H58 | single sessions: in the low zone `discrete-N` is closer more often than not, in the high zone less often, for both `N` | all four sign tests count, two positive, two negative | 0.96 |

What the outcomes would mean, written before the run. "Not decided" never counts as evidence for the opposite.

* H52 confirmed: for this model the README recommends `merged_filter`, and the particle filters stay as a tool for
  models in which the points do not lie on a line. Gain limits missed while both sign tests count: the
  recommendation is the same, with the size that was found. A sign test decided against: no recommendation.
* H53 not confirmed: the README gives the measured order instead of the theoretical one, which is one of a bound.
* H54 confirmed: for the current bit, the two best sampled filters of R37 to R41 are beaten by a method from the
  textbooks, and this is said wherever those rounds are summarised.
* H55 or H56 decided against, for either `N`: that zone of the advice in the README is withdrawn. Not decided: it stays marked
  as read off the data of R41.
* H57 confirmed: in the mean over the band from 3/8 to 9/16 the discrete filter is ahead; this does not say that 9/16 is the
  break-even point. Decided against: the threshold is too high.
* H58 confirmed: a single session tells the side more often than not; how often stands next to the test.

Reported without a prediction: every per-cell figure; mean, median and largest error per filter for the
current bit, the written bit and the log-likelihood; run times; the gains of `merged-w2`, `merged-w0.5`
and `one-gaussian`; the order between widths 2 and 1; the middle zone and the band for `N` = 128; the share
of cells in which the discrete filter is closer by slices of `E_N / N` (with the upper median of the ratio); the mean squared
distance of the reference and of the merged filters to the point-mass filter in G, which supports H52 and H53
without the reference; the Brier score of the forecasts. "Largest" means the largest over base settings.

## What was seen before the registration, and what was not

Not seen: any output of any filter on any of the 64 base settings above; they were printed
(parameters and plans only) to write the table.

Seen: R37 to R41 with all outcomes; and an informal look with a prototype on the pilot base settings (seed
900042, 20 sessions per cell). It gave the idea its shape and the rules their numbers: errors of
`merged-w1` between 10^4 and 10^7 times smaller than those of the sampled filters, order 3.94, the textbook filter
ahead of both in most base settings, and the break-even point of the rule near 9/16. The rules above are
therefore not blind to the pilot settings; they are blind to the registered ones.

## What the exploration showed (pilot base settings, not the registered ones)

The runner of the second draft on 64 pilot base settings (seed 900042) with 20 instead of 60 and 100 sessions per cell. The control
passed: largest difference to the point-mass filter 1.1e-8, to the exact filter 5.5e-10, largest `|z|` of 18 tests 2.15.

* H52: 64 of 64 base settings for both filters; median gain 6.30 (5.66 to 6.60) against `discrete-128` and 6.86 (6.12 to 7.44)
  against `optimal-512`. Stated at 0.72 and not higher because the error of `merged-w1` has a long tail: more sessions per
  cell find larger errors, and the gain falls.
* H53: order 3.93 (3.73 to 4.02); 3.88 for the pooled distance to the point-mass filter.
* H54: 57 of 64 and 64 of 64 base settings; the median gain of `one-gaussian` is 1.75 and 2.38 orders.
* H55: 62 of 62 and 64 of 64. H56: 24 of 25 and 17 of 18 for the sampled filter.
* H57: 18 of 26 (p = 0.076), not decided. With five times the sessions the values are less noisy, but the number of base settings in the
  band stays near 30, and a true share near 0.7 is confirmed in about half of all runs: stated at 0.5.
* H58: 64 of 64 in the low zone for both `N`; 34 of 35 and 23 of 24 in the high zone, there in the median
  base setting 81 % and 82 % of the sessions.

The stated probabilities expect 5.99 confirmed predictions of seven.

## Changes since the first draft

1. The reference has width 1/16 instead of 1/8. In the first exploration the control passed, but its largest difference to the
   point-mass filter was 2.2e-7 with a long tail, too close to the limit of 1e-6 for a run of the same size. The
   difference is an error of the reference (the point-mass filter agrees with its own finer grid to 2e-15) and falls to
   1.1e-8 at width 1/16. The limit is unchanged.
2. The provenance (commit, state of the tree, digests) is recorded before the first session, and the run fails if it
   differs at the end.
3. Every sign test is reported with the median of its values and with "decided against" as a case of its own. Campaign G also stores the
   distance of the merged filters to the point-mass filter.
4. Wording: what the control can and cannot show; what an outcome would mean; "squared" distance; the origin of `one-gaussian`;
   ties in H58; errors below 1e-30 in logarithms.

No base setting, session count, filter under test, zone, test, limit or level was changed.

## Limits stated before the run

* The reference belongs to the same family as `merged-w1`. The point-mass filter of campaign G is the only independent
  check of it, with one session per cell; its largest difference to the reference on the pilot settings is 1.1e-8. X
  repeats the recursion of the reference and would not see an error in it.
* The advantage rests on a one-dimensional offset with a variance that does not depend on the path. It says
  nothing about models with several continuous quantities or with noise that depends on the bit.
* `merged-w1` uses more components than `discrete-32` in some cells. Run times are reported; they belong to this
  pure-Python implementation.
* Errors at the lowest noise can be at the level of rounding for every filter; the value of a base setting
  is a mean over six levels, so such a cell carries no weight there.
* All sessions are synthetic; nothing here is a statement about an instrument.

## Deviations

No rule, seed, base setting, session count, level or line of the runner was changed.

1. **One test of the registration commit fails on other platforms.** `test_protocol_quotes_the_exploration_as_stored`
   (`tests/test_r42_runner.py`) compares p-values computed anew with the stored ones bit for bit. They contain
   `math.erfc` of the C library, whose last digit differs between glibc 2.39 (the machine of the run) and the library of the CI
   machines, so CI was red at `9106a62` (Linux and Windows, this one test). The defect lies in the test, not in the
   runner; it was seen while the run was computing and left alone until the results had been committed, because no
   file of the registration may change before that. The comparison now has a relative tolerance of 1e-12, and
   `tests/_fuzzy_libm.py` makes defects of this kind visible on every machine.
2. **The machine was not idle.** During the run short checks of other files ran on the same machine, most of them at the lowest
   priority. The run times below may be a little too high for that reason; the errors do not depend on it.

## Outcome (appended 2026-12-28, after the run; the rules above are unchanged)

Run at the registration commit `9106a62` in a clean worktree, 2026-12-28T10:36:34Z to 11:24:18Z (48 minutes on four
cores, 191 CPU-minutes); results committed alone in `1dade6b`. The control passed: largest difference
to the point-mass filter 6.6e-9, to the exact filter 6.8e-10, largest `|z|` of 18 tests 1.82.

| ID | Stated | Verdict | Test | Base settings positive / negative | p |
|---|---|---|---|---|---|
| H52 | 0.72 | CONFIRMED | `merged/discrete-128` | 64 / 0 | 1.1e-19 |
| H52 | 0.72 | CONFIRMED | `merged/optimal-512` | 64 / 0 | 1.1e-19 |
| H53 | 0.93 | CONFIRMED | order 3.99 (3.79 to 4.09) | | |
| H54 | 0.96 | CONFIRMED | `one/discrete-128` | 56 / 8 | 5.6e-10 |
| H54 | 0.96 | CONFIRMED | `one/optimal-512` | 61 / 3 | 4.7e-15 |
| H55 | 0.98 | CONFIRMED | `cells/low/32` | 63 / 0 | 2.2e-19 |
| H55 | 0.98 | CONFIRMED | `cells/low/128` | 64 / 0 | 1.1e-19 |
| H56 | 0.94 | CONFIRMED | `cells/high/32` | 0 / 19 | 3.8e-6 |
| H56 | 0.94 | CONFIRMED | `cells/high/128` | 1 / 16 | 2.7e-4 |
| H57 | 0.50 | REFUTED | `cells/band/32` | 15 / 11 | 0.56 |
| H58 | 0.96 | CONFIRMED | `sessions/low/32` | 64 / 0 | 1.1e-19 |
| H58 | 0.96 | CONFIRMED | `sessions/low/128` | 64 / 0 | 1.1e-19 |
| H58 | 0.96 | CONFIRMED | `sessions/high/32` | 6 / 32 | 2.4e-5 |
| H58 | 0.96 | CONFIRMED | `sessions/high/128` | 3 / 17 | 0.0026 |

The stated probabilities expected 5.99 confirmations of seven; there are 6. Their Brier score is 0.049 (0.096 would be
expected if they were exactly right). The refuted one, H57, is *not decided*: Holm does not reject, in either direction.

The gains of H52: 6.06 (5.36 to 6.47) orders of magnitude against `discrete-128` and 6.63 (6.35 to 7.11) against
`optimal-512`; the smallest of the 128 gains is 4.18 orders. The order of H53 does not lean on the reference: it is
order 4.02 for the pooled distance to the point-mass filter. In the cells of the coarser grid the law is not reached yet:
between widths 2 and 1 it is 3.33 (2.79 to 3.61).

Squared error against the reference, current bit (mean / median / largest over base settings), mean for the written bit and for the
log-likelihood, milliseconds per session of 100 readings:

| Filter | Current bit | Written bit | Log-likelihood | ms |
|---|---|---|---|---|
| `discrete-32` | 8.1e-4 / 2.5e-4 / 0.0063 | 0.0026 | 0.13 | 9.4 |
| `optimal-128` | 6.9e-4 / 5.2e-4 / 0.0027 | 0.003 | 0.17 | 12.1 |
| `discrete-128` | 1.2e-4 / 2.8e-5 / 0.001 | 5.3e-4 | 0.045 | 32.6 |
| `optimal-512` | 1.7e-4 / 1.3e-4 / 6.2e-4 | 7.9e-4 | 0.082 | 45.8 |
| `merged-w2` | 7.6e-8 / 1.6e-9 / 8.7e-7 | 1.1e-7 | 0.0017 | 6.7 |
| `merged-w1` | 4.2e-10 / 3.8e-11 / 4.2e-9 | 6.1e-10 | 1.5e-4 | 11.0 |
| `merged-w0.5` | 1.6e-12 / 2.4e-13 / 1.4e-11 | 2.1e-12 | 9.9e-6 | 19.2 |
| `one-gaussian` | 2.1e-5 / 9.1e-7 / 2.7e-4 | 2.2e-4 | 0.04 | 0.9 |

Share of cells in which the discrete filter is closer than the sampled one with four times the particles, by `E_N / N` of the pilot:

| `E_N / N` | `N` = 32 | `N` = 128 |
|---|---|---|
| 0 to 0.125 | 163 of 163 | 270 of 270 |
| 0.125 to 0.25 | 80 of 81 | 31 of 33 |
| 0.25 to 0.375 | 41 of 43 | 15 of 18 |
| 0.375 to 0.4375 | 6 of 10 | 9 of 10 |
| 0.4375 to 0.5 | 8 of 13 | 3 of 3 |
| 0.5 to 0.5625 | 2 of 7 | 1 of 2 |
| 0.5625 to 0.625 | 7 of 10 | 3 of 4 |
| 0.625 to 0.6875 | 3 of 5 | 1 of 5 |
| 0.6875 to 0.75 | 2 of 7 | 4 of 9 |
| 0.75 to 0.875 | 1 of 12 | 3 of 10 |
| 0.875 to 1 | 2 of 15 | 0 of 10 |
| 1 to 4 | 0 of 18 | 1 of 10 |

**Single sessions** (H58). In the median base setting the filter named by the session's own `E_N` is the closer one in
99 % and 99 % of the sessions in the low zone and 83 % and 73 % in the high zone (`N` = 32 and 128).

**Without a prediction.** Band for `N` = 128: 13 positive, 2 negative, p = 0.0074. Middle zone: 12 to 10 and 8 to 8.

**Error and run time together** (not registered; the rule was fixed on the pilot data before the results file existed, which is the
statement of the one who ran it). Number of the 64 base settings in which the filter on the left has both the smaller mean error for the current
bit and the smaller mean run time:

| | `discrete-32` | `optimal-128` | `discrete-128` | `optimal-512` |
|---|---|---|---|---|
| `one-gaussian` | 62 | 64 | 56 | 61 |
| `merged-w2` | 52 | 60 | 64 | 64 |
| `merged-w1` | 35 | 44 | 64 | 64 |
| `merged-w0.5` | 25 | 31 | 51 | 60 |

**Post hoc: where the textbook filter wins** (looked at after the verdicts were known). H54 is a statement about the mean over six noise
levels, and the noisy cells carry it. From the lowest to the highest level `one-gaussian` is closer than `discrete-128` in
11, 14, 28, 43, 59 and 62 of 64 cells. At low noise one Gaussian per pair is therefore *not* better than 128 weighted
components; `merged-w1` is closer than both in every base setting.

**Supplement, post hoc: larger particle filters** (`scripts/hybrid_merge_supplement.py`, `docs/HYBRID_MERGE_SUPPLEMENT.json`; written after the
verdicts were known, changes none of them). Under *What the outcomes would mean* this protocol calls the opponents "the two best sampled filters of
R37 to R41". That is wrong. They are the two largest of R40 and R41; R37 also ran `discrete-256`, R37 to R39 used `discrete-1024` as their
reference, and R38 and R39 checked it with 4096 particles. The same 64 base settings and six levels, one new session per cell:

| Filter | Against | Base settings closer / not | p | Gain in orders | Times faster | Cells closer per level (of 64) |
|---|---|---|---|---|---|---|
| `merged-w1` | `discrete-256` | 64 / 0 | 1.1e-19 | 5.79 (5.24 to 6.28) | 6 | 35, 56, 64, 64, 64, 64 |
| `merged-w1` | `discrete-1024` | 64 / 0 | 1.1e-19 | 4.95 (4.60 to 5.49) | 25 | 20, 35, 56, 61, 64, 64 |
| `merged-w1` | `discrete-4096` | 64 / 0 | 1.1e-19 | 3.88 (3.55 to 4.53) | 125 | 6, 20, 39, 57, 64, 64 |
| `merged-w1` | `optimal-4096` | 64 / 0 | 1.1e-19 | 6.13 (5.79 to 6.63) | 33 | 64, 64, 64, 64, 64, 64 |
| `one-gaussian` | `discrete-256` | 49 / 15 | 2.4e-5 | 1.18 (0.63 to 1.95) | 69 | 3, 10, 18, 37, 52, 62 |
| `one-gaussian` | `discrete-1024` | 39 / 25 | 0.10 | 0.36 (-0.24 to 0.78) | 299 | 0, 1, 7, 19, 40, 60 |
| `one-gaussian` | `discrete-4096` | 22 / 42 | 0.017 | -0.71 (-1.07 to -0.08) | 1525 | 0, 0, 3, 7, 21, 45 |
| `one-gaussian` | `optimal-4096` | 57 / 7 | 7.6e-11 | 1.41 (0.85 to 2.18) | 404 | 63, 57, 56, 53, 61, 64 |

The confirmation of H52 carries over to every particle filter used so far. That of H54 does not: against `discrete-1024` the textbook filter is
undecided, against `discrete-4096` it loses. At the lowest noise levels `discrete-4096` is closer than `merged-w1` in most cells
(both are then far below any use: the median error of `merged-w1` at the lowest level is 9.1e-21).
