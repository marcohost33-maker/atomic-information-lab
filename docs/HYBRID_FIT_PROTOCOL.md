# R44 pre-registered campaign: estimating the hybrid model from its readings

**Status:** registered before any estimate was made on the 64 base settings below. This file, `scripts/hybrid_fit_campaign.py` with its tests
(`tests/test_r44_runner.py`) and the output of the exploration on pilot base settings (`docs/HYBRID_FIT_EXPLORATION.json`) are committed
together. A first draft (`faccb1d`) was read by an independent reviewer of the same model family, a second one (`dfbf994`) was explored, and the third
(`1033ded`) contains what followed from both (the two sections on changes) and was explored at that commit on a clean tree. Since then only this paragraph, the stated
probabilities and the section *What was seen before the registration* have changed. The evaluation of the results by separate code
(`tests/test_r44_results.py`) was committed before the run as well (`1033ded`); it was tried on pilot cells, which showed one outdated wording in a
test, corrected with the registration. The results file `docs/HYBRID_FIT_RESULTS.json` is produced
afterwards by the unchanged runner. Changes after the run go under *Deviations* below, never into the rules.

## Why this run

R37 to R43 took the parameters of the hybrid model as known: how often the bit flips, how the offset starts, how fast it
drifts. In a laboratory they are the first thing to find out, and the roadmap names it as the next step, "with the
deterministic likelihood of `merged_filter`". `src/atomic_information_lab/hybrid_fit.py` does that. The run asks four
questions the module cannot answer by itself.

1. **Which likelihood?** Two cheaper ones compete with the one of `merged_filter`: `one-gaussian` (Kim 1994,
   doi:10.1016/0304-4076(94)90036-1), an approximation that keeps one Gaussian per value of the bit, and `linear`, a Kalman filter
   that knows the bit by its mean and variance only and needs no idea about switching at all. The literature gives no theorem on
   what the first one costs an estimate; the roadmap took for granted that the exact one is needed.
2. **Do the planning rules hold?** Two rules follow from the theory of many sessions. An estimate of `d` parameters from `N` sessions
   loses `d / (2N)` nats per session against the truth, whatever the plan. And its standard errors can be computed *before* any
   measurement (`session_information`). With 24 sessions and variances that can be estimated as zero,
   neither is a matter of course. The second rule speaks for the two rates and the drift only: about `prior_one` 24 sessions cannot give a
   standard error below 0.41, about `bias_prior_var` none below 0.29 (`start_information`). And it presupposes that the parameters assumed for
   planning are right, which nobody knows before the first session; how far a plan made from a guess is off is reported.
3. **Do the intervals cover?** For the same reason.
4. **What is a guess worth?** The share of ones and the variance of the first offset show themselves once per session. Maximum
   likelihood then often puts them at the edge of their range. A wide normal prior around the guess, on the
   logarithmic scale (`prior_sd` = 2, a factor of 7 either way within one standard deviation), is a standard remedy (for
   variances: Chung et al. 2013, doi:10.1007/s11336-013-9328-2). Whether it helps when the guess is wrong is the question. For a
   coordinate with a normal likelihood the answer is known: it helps as long as the guess is off by less than the square root of 2 times `prior_sd`,
   here 2.8 or a factor of 17, and one standard deviation off leaves at least half of the gain of a perfect guess.

## Model, estimates, scoring

Model and plans are those of R40 to R42. Free are `k01`, `k10`, `prior_one`, `bias_prior_var`, `bias_drift_var`; noise, back-action and
`bias_ar` are known. A **cell** is a base setting at a noise level. In each cell all of the following are estimated from the same
24 sessions of 100 readings. The **guess** is the default model (0.07, 0.045, 0.5, 0.25, 0.01), which is the
centre of the box the base settings are drawn from. It is the starting point of every arm but `wrong-guess`.

| arm | likelihood | what is special |
|---|---|---|
| `merged` | exact up to about 3e-3 nats per session (width 1) | |
| `one-gaussian` | one Gaussian per value of the bit | |
| `linear` | Kalman filter | |
| `few` | exact | the first 8 sessions only |
| `three` | exact | `prior_one` and `bias_prior_var` stay at the guess |
| `guess` | exact | prior around the guess, standard deviation 2 |
| `wrong-guess` | exact | the same around a guess that is off the truth by 2 (a factor of 7.4, one standard deviation of the prior) in *every* coordinate, signs at random |
| `nothing` | | the guess itself, no estimate |

`from-truth` and `from-wrong-guess` repeat `one-gaussian` from two other starting points, to see whether the search found the top.

The **loss** of an estimate is the mean over 100 fresh sessions of the log-likelihood at the truth minus the one at the
estimate, in nats per session, computed with half the usual width (0.5), which leaves an error of about 1e-4 nats. The **error of the written bit** is the mean
squared difference between `P(x_0 = 1)` after the last reading under the estimate and under the truth, over 30 of these
sessions; this is what the estimate adds to the expected Brier score. The same is reported for the current bit.

The **lasting bias** of `one-gaussian` is what no number of sessions removes. With `I` the information of one session and
`D` the expected difference of the two gradients at the truth, its estimate tends to a point `D' I^-1 D / 2` nats per session
from the truth. `D' I^-1 D` is estimated without bias as the mean of `g_i' I^-1 g_j` over all pairs of different sessions among
200 simulated at the truth, with a jackknife standard error. The bias costs as much as the statistical error at `N = d / (D' I^-1 D)`
sessions. The estimate of a single cell is noisy, so no statement rests on the largest one.

**Planned standard errors** come from the scores of the same 200 sessions at the truth, that is, from no session an estimate has
seen. What a planner computes who believes the guess, or the estimate of `few`, is reported next to them (50 simulated sessions each).

## Design: 64 base settings, three noise levels

Base setting `i` is drawn as in R41 and R42 from another seed; none of them occurred before. Every one is run at three of the six levels:
192 cells. Letters: `f` fast, `p` precise, `r` reference.

| i | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | cycle |
|---|---|---|---|---|---|---|---|---|
| 0 | yes | 0.4796 | 0.005013 | 0.4446 | 0.02997 | 0.0005328 | 0.9158 | p r p r f |
| 1 | no | 0.02856 | 0.08536 | 0.6341 | 0.01671 | 0.000886 | 0.9299 | f f f p f |
| 2 | yes | 0.2799 | 0.007512 | 0.8286 | 2.26 | 0.05809 | 1.0 | f f p p r |
| 3 | no | 0.1486 | 0.06196 | 0.2422 | 2.21 | 0.2354 | 0.8938 | p f p f f |
| 4 | yes | 0.011 | 0.02153 | 0.2842 | 0.5295 | 0.0006657 | 0.9069 | r r f f f |
| 5 | no | 0.01501 | 0.1796 | 0.1988 | 0.6563 | 0.001506 | 1.0 | f f f f f |
| 6 | yes | 0.3997 | 0.03406 | 0.4023 | 0.4319 | 0.1897 | 1.0 | f r f r r |
| 7 | no | 0.01087 | 0.06672 | 0.8781 | 1.914 | 0.01465 | 1.0 | p f f f p |
| 8 | yes | 0.01273 | 0.3827 | 0.3 | 0.5564 | 0.1434 | 1.0 | r r p f f |
| 9 | no | 0.008904 | 0.005437 | 0.5842 | 0.07273 | 0.02299 | 0.8979 | f p f p p |
| 10 | yes | 0.01435 | 0.03215 | 0.8088 | 0.1441 | 0.003919 | 0.9556 | f r f f r |
| 11 | no | 0.2892 | 0.05779 | 0.1908 | 0.4331 | 0.02675 | 1.0 | f p f f p |
| 12 | yes | 0.01367 | 0.0232 | 0.6602 | 0.04308 | 0.141 | 0.8429 | f r f f r |
| 13 | no | 0.2714 | 0.02591 | 0.66 | 0.3012 | 0.1757 | 0.937 | p f f f f |
| 14 | yes | 0.4504 | 0.213 | 0.2819 | 1.287 | 0.1679 | 0.8035 | p f r f p |
| 15 | no | 0.3286 | 0.007483 | 0.9233 | 0.1472 | 0.2483 | 1.0 | f f f p f |
| 16 | yes | 0.163 | 0.01239 | 0.8219 | 0.2648 | 0.002389 | 0.8006 | r p f p f |
| 17 | no | 0.1567 | 0.00851 | 0.3048 | 0.1686 | 0.1591 | 0.8385 | f p f f f |
| 18 | yes | 0.2528 | 0.2726 | 0.8988 | 0.5733 | 0.0009595 | 0.9806 | f p f r r |
| 19 | no | 0.1056 | 0.005629 | 0.4315 | 0.02366 | 0.004653 | 1.0 | p f f f f |
| 20 | yes | 0.02658 | 0.2203 | 0.5632 | 0.03097 | 0.147 | 1.0 | r f f r f |
| 21 | no | 0.3717 | 0.005859 | 0.8503 | 0.05485 | 0.0332 | 0.8144 | f f f f p |
| 22 | yes | 0.02311 | 0.01471 | 0.6761 | 2.069 | 0.00156 | 1.0 | r p p f f |
| 23 | no | 0.01923 | 0.2732 | 0.3582 | 0.6785 | 0.0584 | 0.8969 | f p f p p |
| 24 | yes | 0.01347 | 0.2906 | 0.5525 | 1.426 | 0.03481 | 1.0 | p p r f p |
| 25 | no | 0.03447 | 0.145 | 0.2492 | 0.01632 | 0.003858 | 1.0 | f f f p p |
| 26 | yes | 0.3624 | 0.01544 | 0.5764 | 3.175 | 0.01137 | 1.0 | f f r r f |
| 27 | no | 0.01274 | 0.006447 | 0.6949 | 0.1255 | 0.01681 | 1.0 | f f f f f |
| 28 | yes | 0.06572 | 0.2889 | 0.8548 | 0.4646 | 0.0005024 | 1.0 | p p r p p |
| 29 | no | 0.008929 | 0.07892 | 0.5226 | 0.02367 | 0.005361 | 1.0 | f p p f f |
| 30 | yes | 0.01313 | 0.01548 | 0.341 | 0.3398 | 0.1514 | 1.0 | p p p f r |
| 31 | no | 0.01796 | 0.01124 | 0.9282 | 2.306 | 0.0004397 | 1.0 | f f f f p |
| 32 | yes | 0.02867 | 0.007045 | 0.8266 | 0.2286 | 0.0008069 | 0.8855 | r f r p f |
| 33 | no | 0.3319 | 0.1157 | 0.2888 | 2.305 | 0.007681 | 0.948 | f p f f f |
| 34 | yes | 0.2473 | 0.01692 | 0.4244 | 0.0603 | 0.0006586 | 0.9636 | f f r f f |
| 35 | no | 0.008036 | 0.3813 | 0.4192 | 1.39 | 0.01239 | 1.0 | f p f f p |
| 36 | yes | 0.01246 | 0.1796 | 0.2759 | 0.2834 | 0.0425 | 0.8044 | f r f p r |
| 37 | no | 0.5625 | 0.01408 | 0.4055 | 1.409 | 0.05591 | 1.0 | p f p f f |
| 38 | yes | 0.1667 | 0.02561 | 0.9165 | 0.3797 | 0.0007522 | 0.8856 | r f p p f |
| 39 | no | 0.149 | 0.007047 | 0.5296 | 0.01666 | 0.04638 | 0.9604 | p f p f p |
| 40 | yes | 0.03866 | 0.3312 | 0.2261 | 2.844 | 0.003403 | 0.9438 | p p p p r |
| 41 | no | 0.07599 | 0.1012 | 0.6581 | 1.871 | 0.0004351 | 0.9752 | f f f p p |
| 42 | yes | 0.6282 | 0.01768 | 0.607 | 2.058 | 0.03827 | 1.0 | p r p p r |
| 43 | no | 0.0199 | 0.008084 | 0.9007 | 1.73 | 0.0003833 | 1.0 | f f p f f |
| 44 | yes | 0.1359 | 0.01096 | 0.5621 | 0.07858 | 0.1239 | 1.0 | r p p p p |
| 45 | no | 0.2799 | 0.02027 | 0.1912 | 0.02523 | 0.03236 | 0.9131 | p f f f p |
| 46 | yes | 0.01005 | 0.2091 | 0.8146 | 0.06403 | 0.001252 | 0.9377 | f r f f f |
| 47 | no | 0.2356 | 0.005471 | 0.4015 | 0.4232 | 0.2839 | 0.8494 | p p p f f |
| 48 | yes | 0.2763 | 0.1945 | 0.0528 | 0.2961 | 0.007662 | 1.0 | r r f r f |
| 49 | no | 0.02606 | 0.2311 | 0.9045 | 0.03869 | 0.0569 | 0.9675 | f f p f f |
| 50 | yes | 0.008638 | 0.01348 | 0.3153 | 1.502 | 0.0008472 | 1.0 | f p p f r |
| 51 | no | 0.4398 | 0.2584 | 0.6868 | 0.053 | 0.01707 | 0.8778 | f f p p f |
| 52 | yes | 0.03681 | 0.369 | 0.743 | 2.542 | 0.04092 | 1.0 | f r p r f |
| 53 | no | 0.01344 | 0.1912 | 0.4576 | 1.548 | 0.1279 | 0.8174 | p f p p f |
| 54 | yes | 0.06841 | 0.1895 | 0.3619 | 1.368 | 0.05482 | 1.0 | r f p f f |
| 55 | no | 0.01974 | 0.02102 | 0.8119 | 0.1348 | 0.001913 | 1.0 | f p p f f |
| 56 | yes | 0.4416 | 0.01371 | 0.6192 | 0.1179 | 0.1828 | 0.8878 | f p r f r |
| 57 | no | 0.02855 | 0.1422 | 0.9397 | 0.08209 | 0.001951 | 1.0 | p f f p f |
| 58 | yes | 0.01557 | 0.01167 | 0.7105 | 0.3095 | 0.002063 | 1.0 | p r p p f |
| 59 | no | 0.01083 | 0.01049 | 0.4324 | 0.03933 | 0.1254 | 1.0 | p p f p f |
| 60 | yes | 0.2104 | 0.04847 | 0.267 | 0.05449 | 0.03952 | 0.9375 | r p f f p |
| 61 | no | 0.009317 | 0.1666 | 0.5485 | 3.781 | 0.01064 | 0.9091 | f f f p f |
| 62 | yes | 0.008227 | 0.01375 | 0.1614 | 0.4706 | 0.002478 | 1.0 | f p f r r |
| 63 | no | 0.1637 | 0.006546 | 0.3413 | 1.14 | 0.1619 | 1.0 | f f f p f |

## Setting

| quantity | value |
|---|---|
| base seed | 4420261228 |
| base settings | 64 |
| base settings with reference readings | 32 |
| noise levels | 0.35, 1.4, 5.6 |
| readings per session | 100 |
| sessions for an estimate | 24 |
| sessions for the short estimate | 8 |
| fresh sessions for the loss | 100 |
| fresh sessions for the posterior | 30 |
| sessions for the scores at the truth | 200 |
| simulated sessions behind a plan | 50 |
| width of the judge | 0.5 |
| standard deviation of the prior | 2 |
| shift of the wrong guess | 2 |
| design digest | 2b57aa8a9bdcfc4c80c37ba8652f28ed45aa49d6f007430e14f362ff361a591d |

The digest is the SHA-256 of the six levels and the drawn base settings as `scripts/hybrid_contest.py` records them. Every random
stream is `stream_seed(base seed, purpose, base setting, level, ...)`. One run; no session, base setting or level is
added, dropped or re-drawn after looking at a result. The run keeps a journal of finished cells
(`scripts/run_journal.py`), so an interruption costs the cells in flight; nobody reads it before the run is complete.

## The control

The control **passes** if both hold; otherwise every verdict is **VOID**:

1. In every cell, for one more session, the log-likelihood that judges the estimates differs from the one of a point-mass filter on a grid
   (`tests/_hybrid_grid.py`, which shares no code and no idea with it) by at most 0.01 nats, at the truth and at the
   `merged` estimate. For a model, true or estimated, with a variance of at most 0.001 the grid would take minutes; there the
   likelihood of width 0.0625 takes its place, which is a weaker check. That concerns the truth of 12 of the 64 base settings.
2. At the truth the scores have mean zero: none of 15 two-sided z-tests (five parameters, three levels, pooled over the base
   settings, 200 sessions each) is rejected by Holm at family-wise level 0.01. This checks that simulator, likelihood
   and differentiation belong to the same model.

## Predictions and decision rules

Figures of a base setting are means over its three levels. The five sign tests (exact, two-sided, one value per base setting) form one
Holm family at level 0.05. A sign test **counts** if Holm rejects it, the majority has the stated sign, and at least
8 base settings have a non-zero value. For a test that does not count, *decided against* (Holm rejects, the other sign) and *not
decided* are told apart. **Intervals** are 95 % normal intervals for the mean over the base settings and need
at least 30 of them. The five verdicts
without a sign test (H59, H60, H62 to H64) are not part of a family; each has a chance of error of its own. REFUTED means that the rule is not
met, whatever the reason.

| ID | Prediction | Confirmed if | Stated probability |
|---|---|---|---|
| H59 | the search finds the top: no other search leads higher | in at least 95 % of the cells the search has converged, neither `from-truth` nor `from-wrong-guess` ends more than 0.1 nats above `one-gaussian`, no likelihood-ratio statistic of `merged` at a true value is below -0.2, and the search of `wrong-guess`, repeated from the truth, gains at most 0.1 nats | 0.97 |
| H60 | the one-Gaussian likelihood is enough for 24 sessions, and up to 1000 its lasting bias costs no more than the statistical error | in at least 95 % of the cells its estimate loses at most 0.25 nats of the training log-likelihood (a tenth of `d/2`); in at least 95 % `D' I^-1 D` is known and at most 0.005 | 0.9 |
| H61 | the linear likelihood is not enough: `linear` has the larger loss than `merged` | the sign test counts | 0.99 |
| H62 | the loss of `merged` is `d / (2N)` | the interval of its mean, divided by `d / (2N)`, lies between 0.8 and 1.4 | 0.94 |
| H63 | the planned standard errors of `k01`, `k10` and `bias_drift_var` occur, where they are at most 0.3 | the interval of the mean square of (estimate - truth) / planned standard error lies between 0.8 and 1.5 | 0.78 |
| H64 | likelihood-ratio intervals at 95 % cover | the interval of the coverage, mean over the five parameters, lies between 0.92 and 0.985 | 0.82 |
| H65 | a guess used as a prior lowers the loss: `merged` has the larger loss than `guess` | the sign test counts | 0.98 |
| H66 | and the error of the written bit | the sign test counts | 0.93 |
| H67 | even a wrong guess does: `merged` has the larger loss than `wrong-guess` | the sign test counts | 0.62 |
| H68 | keeping the two parameters of the start at the guess is no substitute: `three` has the larger loss than `guess` | the sign test counts | 0.99 |

What the outcomes would mean, written before the run. "Not decided" never counts as evidence for the opposite.

* H59 not confirmed: too many estimates below are those of a search that misses the top, and the README asks for several starting points.
* H60 confirmed: the assumption of the roadmap is withdrawn for a few dozen sessions; whoever has a filter with one Gaussian per bit can
  estimate with it. At 1000 sessions its bias may reach the size of the statistical error, and intervals from it would then cover less than they
  say; for hundreds of sessions the exact likelihood is recommended. `merged` stays the default because its last stage, started from the optimum
  of `one-gaussian`, costs little. Not confirmed: estimates of `one-gaussian` serve as starting points only.
* H61 confirmed: `linear` serves as a starting point only. Decided against: a Kalman filter does for estimating. Not decided: nothing is said.
* H62 and H63 confirmed: the loss to expect is `d / (2N)`, and the sessions needed can be read off `session_information` *if the parameters
  assumed for planning are right*. Not confirmed: the README gives the factor found, with the number of sessions it was found at.
* H64 not confirmed: the README gives the coverage found.
* H65 to H67 confirmed, and the mean loss of both arms with a prior below that of `merged`: with a few dozen sessions the README recommends
  `prior_sd` = 2 whenever the order of magnitude is known. A majority of base settings is not all of them; how many got worse stands next to it. If
  H67 fails: only for guesses that are better than a factor of 7 in every parameter.
* H68 decided against: with few sessions, do not estimate the start at all. Not decided: nothing is said.

Reported without a prediction: every figure of every cell; mean and median loss, both errors and run time per arm; loss in units
of `d / (2N)` per level and for `few`; how often a parameter ends at an edge; coverage per parameter, also of Wald intervals; sessions needed for a
standard error of 20 % per parameter; the lasting bias of `one-gaussian`; sessions planned from the guess and from the estimate of `few` over those
needed; six comparisons outside the family; the Brier score of the forecasts.

## What was seen before the registration, and what was not

Not seen: any estimate or likelihood on any of the 64 base settings above; they were printed (parameters and plans only) to write
the table.

Seen: R37 to R42 with all outcomes, and pilot base settings with earlier states of the module and the runner (seeds 900044 to 900046, up to 20
base settings each at the same three levels). They gave the arms, the rules, the limits and the starting points of the search their shape. The rules
are therefore not blind to the pilot settings; they are blind to the registered ones.

The runner of the third draft on 20 pilot base settings (seed 900047, 60 cells). The control passed: largest error of the judge 1.1e-04 nats, largest `|z|` of 15 tests 2.08.
With 20 base settings the verdicts of the intervals are open by rule; the figures count, not the verdicts.

* H59: 60 of 60 cells; the largest find of another search is 5e-4 nats. In the exploration of the second draft one cell was missed, before the starting points were changed.
* H60: 57 and 58 of 60 cells. The three misses of the first half (0.27 to 0.45 nats) come from two base settings. The two of the second are noise: their standard errors, 0.015 and 0.027, are far above the limit of 0.005.
* H61: 18 of 20 base settings, mean 0.4085 against 0.1139 nats per session.
* H62: 1.094 (0.916 to 1.272); 0.94 and 1.06 in the two explorations before.
* H63: 1.122 (0.828 to 1.416); 1.06 and 1.23 before. The largest value of a base setting is 3.2, and the interval of 64 will still be about 0.35 wide: stated at 0.78.
* H64: 0.957 (0.931 to 0.982); 0.950 and 0.937 before. The interval of 64 will be about 0.03 wide, and a true coverage of 0.935 fails: stated at 0.82.
* H65: 16 of 20 base settings, mean 0.1139 against 0.1004 nats per session.
* H66: 16 of 20 base settings, mean 0.0434 against 0.0192; 15 and 16 of 20 before.
* H67: 15 of 20 base settings, mean 0.1139 against 0.1056 nats per session; 12 of 20 in the exploration of the second draft. A true share of two thirds is confirmed in about six of ten runs.
* H68: 18 of 20 base settings, mean 0.6423 against 0.1004 nats per session.

The stated probabilities expect 8.92 confirmed predictions of ten.

## Changes since the first draft

All but the last follow from the review of `faccb1d`. An exploration of the first draft was stopped unread.

1. H60: the prediction promised a tenth of the statistical error for 1000 sessions, the rule admitted all of it. The rule is unchanged, the
   prediction now says what it tests. An unknown bias counts as a miss.
2. The lasting bias is the mean over all pairs of sessions instead of the product of two halves, and has a standard error. The largest value, which was
   mostly noise, is no longer reported.
3. The wrong guess is off the *truth* by a fixed amount in every parameter. Before it was shifted from the centre of the box, and by chance often nearer to
   the truth than the ordinary guess.
4. H63 is restricted to the three parameters it speaks about.
5. The control no longer divides the scores by an information estimated from the same sessions; that shifted the test statistic and raised the
   chance of a false alarm from 1 % to about 2 %.
6. H59 also uses the five searches with one value held, the only independent check of the last stage of `merged`.
7. "Not decided" no longer counts for a Kalman filter in H61. The five verdicts without a sign test are counted correctly (the draft said seven).
8. New and without a prediction: sessions planned from the guess and from 8 sessions, over those needed.

## Changes since the second draft

The exploration of the second draft (`dfbf994`, 60 cells) showed a defect of the search, not of the design: in one cell `wrong-guess` ended on a
false maximum 21 nats below the top (penalised log-likelihood) and called itself converged. H59 did not see it, because it looked at searches without a prior only. The
starting points of `fit_hybrid` were then compared on pilot settings (seed 900044, 360 cases with starting values off by 2, 3 and 4 in every
coordinate) and the choice was checked on others (seed 900045: no miss in 180 cases). It is better, not safe: with starting values off by a factor of 20 and
without a prior 2 of 60 cases of the first seed still end below the best known maximum.

1. `fit_hybrid` climbs `one-gaussian` from three starting points instead of two: the best point of a grid around the given values, the best grid point far
   from it, and the optimum of `linear` without a prior. It no longer gives up when the readings say nothing at the given values but do elsewhere.
2. H59 also repeats the search of `wrong-guess` from the truth.
3. New pilot base settings (seed 900047) for the exploration. Every other rule is that of the second draft.

## Limits stated before the run

* Estimates inside the assumed model from data of that model. A real tip with another kind of offset, or noise that is not
  Gaussian, is a different question; nothing here is a statement about an instrument.
* The guess is the centre of the box from which the truth is drawn. That favours the prior in H65 and H66 by construction; `wrong-guess` in H67 is the
  counterweight, with one size of error and signs at random. A guess that is off by more than a factor of 17 is expected to do harm; that is not tested.
* H63 uses errors planned at the truth. In the pilot settings, plans made from the guess instead asked for between a seventh and 38 times the
  sessions needed (found by the reviewer, one noise level).
* The coverage in H64 is a mean over five parameters, in which opposite errors can cancel; the coverage of each is reported.
* 24 sessions of 100 readings. With more sessions the prior matters less and the bias of `one-gaussian` more. H60
  extrapolates that bias from the derivatives at the truth; no estimate from 1000 sessions is made.
* Noise and back-action of the instruments count as known.
* H59 can only find a higher top that one of eight other searches leads to.
* `linear` is judged as an estimator of all five parameters from the same guess. With better numerics or weights it might do better.

## Deviations

One, in a test, not in a rule, the runner or the estimator. It was found by CI and written down here while the run was under way and before any
of its figures had been looked at.

* **What.** `tests/test_r44_runner.py` was registered with a defect: the fixture that runs a small campaign had its `yield` inside the block that
  shrinks the session counts, so that these also held for the tests after it. In one process
  `test_protocol_quotes_the_exploration_as_stored` then computed H62 of the exploration with 12 instead of 24 sessions, 0.547 instead of the
  1.094 quoted above, and failed. The two lines are repaired in the commit after the results.
* **Why it was not seen.** The tests had been run in four processes before the registration, which spread the two tests over different ones.
* **Effect on the run.** None: the runner is a process of its own, does not import the tests' fixtures and records its session counts, which
  C5 compares with the table above. The quoted exploration figures are right.
* **What follows.** `tests/conftest.py` now compares all module constants before and after every test. It found the same defect,
  without an effect on any test so far, in `tests/test_r42_runner.py`.

## Outcome (appended 2026-12-28, after the run; the rules above are unchanged)

Run at the registration commit `96a924e` in a clean worktree, 2026-12-28T15:46:37Z to 16:36:53Z (50 minutes on four cores,
200 CPU-minutes); results committed alone in `ee3a4ea`. The control passed: largest error of the judge 1.1e-4 nats,
largest `|z|` of 15 tests 2.72.

| ID | Stated | Verdict | Result |
|---|---|---|---|
| H59 | 0.97 | CONFIRMED | 191 of 192 cells |
| H60 | 0.90 | CONFIRMED | 188 of 192 cells; bias 188 of 192 |
| H61 | 0.99 | CONFIRMED | 55 to 9, p = 3.5e-9; mean 0.2844 against 0.1163 |
| H62 | 0.94 | CONFIRMED | 1.117 (0.987 to 1.247) |
| H63 | 0.78 | REFUTED | 2.761 (-0.815 to 6.338) |
| H64 | 0.82 | CONFIRMED | 0.956 (0.943 to 0.970) |
| H65 | 0.98 | CONFIRMED | 50 to 14, p = 7.1e-6; mean 0.1163 against 0.1018 |
| H66 | 0.93 | CONFIRMED | 47 to 17, p = 2.3e-4; mean 0.0475 against 0.0217 |
| H67 | 0.62 | REFUTED | 40 to 24, p = 0.06; mean 0.1163 against 0.1071 |
| H68 | 0.99 | CONFIRMED | 61 to 3, p = 4.7e-15; mean 0.7874 against 0.1018 |

The stated probabilities expected 8.92 confirmations of ten; there are 8. Their Brier score is 0.105 (0.083 would be
expected if they were exactly right).

Two are not confirmed. H67 is *not decided*: 40 base settings to 24, and Holm rejects in neither direction. H63 is refuted as registered: its interval is far too wide.

**Post hoc: one estimate decides H63** (looked at after the verdicts were known; changes none of them). In base setting 2 at noise level 1.4 `merged` estimated
`k01` as 525 where the truth is 0.28, and `k10` as 2.8 instead of 0.0075. Its square alone is 702 of the sum over all 450 planned quantities, the next largest is 12.
The cause is a ridge. If both rates are large the bit is drawn anew at every reading and only their ratio matters, so that the likelihood stays level
while both grow without bound. This happened in 3 of 192 cells with 24 sessions (base settings 2, 8 and 42) and in 4 of 192 with 8 sessions; with a guess as a
prior in none. The likelihood-ratio interval of `k01` is open upwards there and contains the truth, but the registered version of `fit_hybrid` called the search
converged and did not name the two rates in `at_edge`; the missing standard errors were the only hint. The module names them since this commit; no estimate changed.
Without the three cells the mean square of H63 is 0.926 (0.758 to 1.094). Over all cells 427 of 450 estimates (94.9 %) lie within 1.96 planned
standard errors of the truth. The planned standard errors are right for the bulk, and a mean of squares was the wrong measure for an estimator that can run away.

**The one cell in which another search led higher** (H59): base setting 37 at noise level 5.6, 1.39 nats. The search ended at `k10` = 0; from the truth it reaches
rates of 32 and 0.56, close to the same ridge and farther from the truth.

Machine times are upper values: tests and drafts of the next round ran at low priority on the same four cores.

Estimators on 24 sessions of 100 readings (`few`: 8 sessions): loss in nats per fresh session, mean and median over the cells; mean squared error of the
probability of the written and of the current bit against the filter with the true parameters; cells with an estimate at an edge; CPU seconds per estimate:

| Estimator | Loss | Written bit | Current bit | At an edge | Seconds |
|---|---|---|---|---|---|
| `merged` | 0.116 / 0.095 | 0.0475 | 0.0025 | 52 | 6.4 |
| `one-gaussian` | 0.118 / 0.097 | 0.0473 | 0.0024 | 52 | 4.7 |
| `linear` | 0.284 / 0.144 | 0.0664 | 0.0070 | 73 | 0.6 |
| `few` | 0.320 / 0.256 | 0.1008 | 0.0049 | 97 | 2.4 |
| `guess` | 0.102 / 0.083 | 0.0217 | 0.0020 | 0 | 5.3 |
| `wrong-guess` | 0.107 / 0.083 | 0.0296 | 0.0019 | 0 | 5.1 |
| `three` | 0.787 / 0.336 | 0.0444 | 0.0114 | 9 | 3.9 |
| `nothing` | 28.387 / 11.133 | 0.0747 | 0.0831 | | |

Parameters, estimated by `merged`: cells with the estimate at an edge, coverage of the 95 % intervals, Wald intervals that stay open, and
sessions needed for a standard error of 20 % (median and quartiles over the cells, from the information at the true parameters):

| Parameter | At an edge | Covered, likelihood ratio | Covered, Wald | Wald open | Sessions for 20 % |
|---|---|---|---|---|---|
| `k01` | 0 | 96.9 % | 96.9 % | 3 | 33 (18 to 71) |
| `k10` | 5 | 96.9 % | 97.4 % | 8 | 32 (17 to 64) |
| `prior_one` | 32 | 97.4 % | 97.4 % | 32 | 534 (239 to 1877) |
| `bias_prior_var` | 15 | 94.3 % | 96.9 % | 18 | 83 (58 to 317) |
| `bias_drift_var` | 2 | 92.7 % | 92.7 % | 5 | 5 (2 to 15) |

Planned over needed sessions, planned from the guess and from an estimate of 8 sessions: median (5 % to 95 % quantile), and cells within a factor of 2:

| Parameter | From the guess | Within 2 | From 8 sessions | Within 2 |
|---|---|---|---|---|
| `k01` | 0.30 (0.03 to 1.4) | 54 of 192 | 0.99 (0.42 to 2.8) | 159 of 188 |
| `k10` | 0.34 (0.03 to 1.5) | 64 of 192 | 1.00 (0.57 to 3.1) | 154 of 178 |
| `bias_drift_var` | 1.43 (0.10 to 5.2) | 63 of 192 | 0.99 (0.58 to 1.5) | 178 of 184 |
