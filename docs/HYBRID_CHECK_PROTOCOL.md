# R45 pre-registered campaign: does the estimated hybrid model fit its readings?

**Status:** registered before any estimate was made on the 64 base settings below. This file, `scripts/hybrid_check_campaign.py` with its tests (`tests/test_r45_runner.py`), the evaluation of the results by
separate code (`tests/test_r45_results.py`) and the output of the exploration on pilot base settings (`docs/HYBRID_CHECK_EXPLORATION.json`) are committed together. The exploration ran on a clean tree
at the second draft (`394b063`). Since then the limits of H70 and H73 to H76, the stated probabilities, one probability quoted under *The control* (3e-4, not 4e-4), the name of an interval
(Clopper-Pearson) and the section *What was seen before the registration* have changed, and nothing that computes a figure. The results file `docs/HYBRID_CHECK_RESULTS.json` is produced afterwards by the unchanged
runner. Changes after the run go under *Deviations* below, never into the rules.

## Why this run

R44 estimated the hybrid model from its readings and assumed throughout that the readings come from the model. Whether they do is a question to the
readings, and `src/atomic_information_lab/hybrid_check.py` asks it. The run measures what that check is worth.

1. **Does it leave right models alone?** The parameters were fitted to the same readings, which makes them look more regular than they are (Durbin 1973,
   doi:10.1214/aos/1176342365). The textbook remedy is a parametric bootstrap that estimates anew for every simulated data set (Genest & Remillard 2008,
   doi:10.1214/07-AIHP148). It takes `replicates` + 1 estimates. The quick way takes the known distributions of the measures and Bonferroni.
2. **Does it find what is wrong?** Four assumptions inside the family are wrong in turn, and three errors lie outside it.
3. **What does it miss, and does that matter?** An error nobody can see in 24 sessions may still spoil a prediction.

## The check

Seven measures of misfit, defined in the module: `mean`, `spread`, `serial`, `extreme`, `instrument`, `session`, made of the normal scores of the
readings, and `assumption`, the largest of the score tests of the seven parameters that are not estimated (noise and back-action of three instruments,
`bias_ar`). Each has a nominal p-value. All checks reject at 0.05.

| check | p-value |
|---|---|
| `quick` | seven times the smallest nominal p-value |
| `simulated` | rank of the smallest nominal p-value among those of 19 data sets simulated from the estimate, each with an estimate of its own |
| `without_scores` | six times the smallest nominal p-value of the first six measures |
| `scores_only` | nominal p-value of `assumption` alone |
| `knowing` | likelihood-ratio test of the one parameter that is wrong (chi-square, one degree of freedom); the parameter is estimated with the other five, starting from the truth |

`knowing` is no competitor anybody could use, because it is told where the error is. It marks what there is to be found. With 19 replicates `simulated`
rejects only if the observed value is the most extreme of 20, which costs it some power against a longer simulation; a longer one is not affordable here.

## Laboratories

| kind | what is wrong |
|---|---|
| `right` | nothing |
| `noise_common` | the noise variance of the most frequent instrument of the plan is 1.25 times the assumed one |
| `noise_rare` | the noise variance of the rarest instrument of the plan is 1.5 times the assumed one |
| `backaction` | the back-action of the most frequent instrument is 2.5 times the assumed one |
| `returning` | `bias_ar` is 0.97 times the assumed one: the offset returns to zero faster |
| `glitch` | 1 % of the readings are off by 4 standard deviations of the noise, up or down |
| `gain` | the most frequent instrument that sees the bit shows a one as 0.85 |
| `day` | in the first session the noise variance of every instrument is 2 times the usual one |

Of two equally frequent instruments the first in the alphabet is taken. The errors were chosen so that `knowing` finds many of them but not all. In a plan with a single instrument its
back-action cannot be told from the two rates; such cells stay in, `knowing` cannot find the error there either, and the check should not.

A **cell** is a base setting, a noise level and a kind. `right` runs at all three levels, every other kind at one level per base setting: level number
(base setting + position of the kind in the table) mod 3. That makes 64 x 3 + 64 x 7 = 640 cells. In each, five parameters are estimated from 24 sessions of
100 readings, starting from the guess of R44, the default model.

The **cost** of an estimate is the mean over 60 fresh sessions of the log-likelihood under the laboratory as it is minus the one under the estimate, in nats per session. It contains
what the estimation costs in a right laboratory, about `d / (2N)` = 0.10.

## Design: 64 base settings, three noise levels

Drawn as in R41, R42 and R44 from another seed; none of them occurred before. Letters: `f` fast, `p` precise, `r` reference.

| i | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | cycle |
|---|---|---|---|---|---|---|---|---|
| 0 | yes | 0.01158 | 0.02897 | 0.1143 | 2.629 | 0.06638 | 1.0 | p f f r p |
| 1 | no | 0.09538 | 0.04488 | 0.8919 | 0.04192 | 0.002561 | 1.0 | f p f f p |
| 2 | yes | 0.09864 | 0.007305 | 0.6903 | 0.01618 | 0.0467 | 1.0 | f f f r f |
| 3 | no | 0.008329 | 0.06276 | 0.5211 | 0.09887 | 0.1124 | 0.9714 | p p f p p |
| 4 | yes | 0.01806 | 0.04545 | 0.6049 | 0.07199 | 0.0008228 | 1.0 | f f r f r |
| 5 | no | 0.02012 | 0.023 | 0.3537 | 3.775 | 0.02967 | 1.0 | p p f p f |
| 6 | yes | 0.08306 | 0.1705 | 0.172 | 0.08473 | 0.08034 | 1.0 | f r f r p |
| 7 | no | 0.06693 | 0.1684 | 0.3168 | 0.04221 | 0.02971 | 0.9376 | f f p f p |
| 8 | yes | 0.1323 | 0.06821 | 0.1617 | 2.252 | 0.001125 | 0.8237 | r r f p f |
| 9 | no | 0.1137 | 0.01449 | 0.1405 | 0.05491 | 0.001725 | 1.0 | f f f f p |
| 10 | yes | 0.3933 | 0.008143 | 0.733 | 0.3278 | 0.0154 | 1.0 | f f f f r |
| 11 | no | 0.3928 | 0.05315 | 0.1754 | 0.02531 | 0.002078 | 1.0 | p p p f f |
| 12 | yes | 0.01655 | 0.01386 | 0.2293 | 0.1251 | 0.06364 | 1.0 | r p p r f |
| 13 | no | 0.07021 | 0.2644 | 0.8499 | 2.764 | 0.003881 | 1.0 | f p f f p |
| 14 | yes | 0.5154 | 0.01881 | 0.1175 | 3.229 | 0.002832 | 0.9748 | f f r r f |
| 15 | no | 0.03566 | 0.2963 | 0.4531 | 1.553 | 0.007944 | 1.0 | p f p f f |
| 16 | yes | 0.04161 | 0.01735 | 0.9421 | 0.05958 | 0.001159 | 1.0 | r f f r f |
| 17 | no | 0.1434 | 0.2789 | 0.7566 | 0.1177 | 0.000711 | 0.8145 | p f p p p |
| 18 | yes | 0.107 | 0.04905 | 0.8384 | 0.03926 | 0.07885 | 0.8565 | f p r f r |
| 19 | no | 0.009255 | 0.258 | 0.5979 | 2.177 | 0.03568 | 1.0 | p p f f f |
| 20 | yes | 0.4187 | 0.3309 | 0.508 | 0.0454 | 0.08571 | 1.0 | r p p f p |
| 21 | no | 0.06288 | 0.2834 | 0.9454 | 0.2304 | 0.1052 | 1.0 | f p p f f |
| 22 | yes | 0.2503 | 0.13 | 0.1698 | 0.08543 | 0.0006723 | 0.9312 | f r p f r |
| 23 | no | 0.114 | 0.009588 | 0.4848 | 0.1117 | 0.1343 | 1.0 | f p p p f |
| 24 | yes | 0.2954 | 0.01567 | 0.5175 | 0.1173 | 0.1725 | 1.0 | r f r p p |
| 25 | no | 0.01223 | 0.1042 | 0.1207 | 0.092 | 0.001293 | 1.0 | f f p p p |
| 26 | yes | 0.08993 | 0.03116 | 0.1614 | 2.151 | 0.0005686 | 1.0 | f f p r p |
| 27 | no | 0.04185 | 0.03992 | 0.8746 | 1.854 | 0.007853 | 0.9447 | p p p p p |
| 28 | yes | 0.1346 | 0.01115 | 0.7248 | 0.02538 | 0.08356 | 0.9259 | f r f f r |
| 29 | no | 0.09532 | 0.006814 | 0.3385 | 1.252 | 0.001613 | 1.0 | p f p p f |
| 30 | yes | 0.2245 | 0.08127 | 0.9449 | 0.8582 | 0.003406 | 1.0 | p r f f r |
| 31 | no | 0.01403 | 0.02047 | 0.2918 | 1.798 | 0.003312 | 1.0 | p f f p p |
| 32 | yes | 0.05805 | 0.04038 | 0.06852 | 0.01873 | 0.0003725 | 1.0 | f f f r p |
| 33 | no | 0.009354 | 0.3302 | 0.1669 | 1.317 | 0.001571 | 1.0 | f f f p p |
| 34 | yes | 0.577 | 0.02355 | 0.5502 | 0.05806 | 0.0735 | 0.9041 | p r p f p |
| 35 | no | 0.03621 | 0.04393 | 0.8562 | 2.863 | 0.02731 | 1.0 | f f f p p |
| 36 | yes | 0.02152 | 0.04947 | 0.07202 | 2.73 | 0.2793 | 1.0 | f p f r r |
| 37 | no | 0.03763 | 0.3095 | 0.8139 | 0.02006 | 0.006518 | 1.0 | f p p p f |
| 38 | yes | 0.03502 | 0.01297 | 0.1884 | 1.088 | 0.1646 | 1.0 | p r f r f |
| 39 | no | 0.1216 | 0.2889 | 0.3792 | 0.02286 | 0.02905 | 1.0 | f p p f f |
| 40 | yes | 0.1542 | 0.3719 | 0.9134 | 0.03598 | 0.001045 | 0.9832 | f p r r p |
| 41 | no | 0.3093 | 0.2004 | 0.3096 | 0.02249 | 0.02397 | 1.0 | f p f p f |
| 42 | yes | 0.009044 | 0.01072 | 0.1657 | 0.03365 | 0.0004539 | 1.0 | f r r f f |
| 43 | no | 0.04099 | 0.005745 | 0.5897 | 1.545 | 0.01573 | 0.9113 | p p f f f |
| 44 | yes | 0.1651 | 0.2142 | 0.8375 | 3.778 | 0.2051 | 1.0 | r f f p r |
| 45 | no | 0.008473 | 0.007365 | 0.5395 | 0.1769 | 0.008144 | 0.8548 | p f f p p |
| 46 | yes | 0.01681 | 0.334 | 0.5249 | 2.235 | 0.04634 | 0.8211 | f r f r f |
| 47 | no | 0.6257 | 0.385 | 0.93 | 0.05275 | 0.08344 | 0.9267 | p f p f p |
| 48 | yes | 0.01671 | 0.2098 | 0.123 | 0.1329 | 0.01244 | 0.8276 | r r p f p |
| 49 | no | 0.4617 | 0.0339 | 0.7123 | 0.2461 | 0.0004363 | 1.0 | f f p p p |
| 50 | yes | 0.01534 | 0.01853 | 0.3315 | 0.03748 | 0.02311 | 1.0 | r p p p r |
| 51 | no | 0.01365 | 0.149 | 0.431 | 1.849 | 0.09994 | 0.8146 | f f p f f |
| 52 | yes | 0.123 | 0.01894 | 0.6031 | 2.355 | 0.2292 | 0.8147 | f f f p r |
| 53 | no | 0.03226 | 0.006322 | 0.3325 | 1.009 | 0.06525 | 0.8203 | f f p p p |
| 54 | yes | 0.03545 | 0.005797 | 0.5576 | 0.05718 | 0.001475 | 1.0 | r f f p r |
| 55 | no | 0.02168 | 0.1724 | 0.5208 | 0.05157 | 0.006222 | 1.0 | f p f f f |
| 56 | yes | 0.08641 | 0.2316 | 0.5182 | 0.3427 | 0.0009958 | 0.9474 | r f p p r |
| 57 | no | 0.1727 | 0.006273 | 0.6636 | 0.4511 | 0.0004383 | 0.8563 | f f p f p |
| 58 | yes | 0.01153 | 0.02694 | 0.08866 | 0.7653 | 0.0005406 | 1.0 | r f f f f |
| 59 | no | 0.1887 | 0.009725 | 0.3071 | 0.2211 | 0.000689 | 1.0 | p f f p p |
| 60 | yes | 0.465 | 0.0104 | 0.5785 | 0.1087 | 0.03008 | 1.0 | f p r p f |
| 61 | no | 0.1748 | 0.1756 | 0.4482 | 1.848 | 0.265 | 1.0 | f p p f f |
| 62 | yes | 0.1849 | 0.006709 | 0.9314 | 0.407 | 0.0194 | 1.0 | r r p f r |
| 63 | no | 0.08218 | 0.009091 | 0.7932 | 1.754 | 0.01715 | 0.8955 | f f f p f |

## Setting

| quantity | value |
|---|---|
| base seed | 4520261228 |
| base settings | 64 |
| base settings with reference readings | 32 |
| noise levels | 0.35, 1.4, 5.6 |
| readings per session | 100 |
| sessions for an estimate | 24 |
| simulated data sets per check | 19 |
| fresh sessions for the cost | 60 |
| sessions of the exact test | 6 |
| factor on the noise of the common instrument | 1.25 |
| factor on the noise of the rare instrument | 1.5 |
| factor on the back-action of the common instrument | 2.5 |
| factor on bias_ar | 0.97 |
| share of glitches | 0.01 |
| size of a glitch | 4 |
| reading of a one with the wrong gain | 0.85 |
| factor on the noise of one day | 2 |
| factor on the noise in the control | 3 |
| design digest | 799783f482e2d382c5acec3e26944388b9dd1ab6fd18a71c8b83bec8197feb0a |

The digest is the SHA-256 of the six levels and the drawn base settings as `scripts/hybrid_contest.py` records them. Every random
stream is `stream_seed(base seed, purpose, base setting, level, kind, ...)`. One run; no session, base setting, level or kind is
added, dropped or re-drawn after looking at a result. The run keeps a journal of finished cells
(`scripts/run_journal.py`), so an interruption costs the cells in flight; nobody reads it before the run is complete.

## The control

The control **passes** if both hold; otherwise every verdict is **VOID**:

1. With all parameters known nothing is estimated, and the simulated check rejects a right model with probability 0.05 exactly, whatever its measures are. In the
   192 cells of `right` it does so at most 21 times (6 sessions each; more have probability 3e-4). This checks simulator, scores and ranks.
2. With 3 times the noise in every instrument and session `quick` rejects in all 192 cells.

## Predictions and decision rules

The two sign tests (exact, two-sided, one value per base setting: rejections of the first check minus those of the second, summed over the kinds named) form one
Holm family at level 0.05. A sign test **counts** if Holm rejects it, the majority has the stated sign, and at least
8 base settings have a non-zero value. **Intervals** are 95 % normal intervals for the mean over the base settings (H70, H73) or over the cells (H76) and need at least 30 values; intervals of
shares of cells (H69, H75) are exact ones (Clopper-Pearson). The six verdicts without a sign test are not part of a family; each has a chance of error of its own. REFUTED means that the rule
is not met, whatever the reason.

| ID | Prediction | Confirmed if | Stated probability |
|---|---|---|---|
| H69 | the simulated check holds its level | the 95 % interval of the share of right laboratories it rejects ends at most at 0.115 | 0.7 |
| H70 | so does the quick check | over the simulated data sets of the right laboratories, whose parameters are known because they were drawn from them, the interval of the share it rejects ends at most at 0.05 | 0.88 |
| H71 | wrong assumptions need the score tests: `quick` finds more of them than `without_scores` | the sign test counts | 0.99 |
| H72 | errors outside the family need the other six measures: `quick` finds more of them than `scores_only` | the sign test counts | 0.97 |
| H73 | the simulation is not needed to find errors | the interval of the share rejected by `quick` minus the share rejected by `simulated`, over all seven kinds of wrong laboratories, begins at least at -0.05 | 0.8 |
| H74 | not knowing the error costs little: over the four wrong assumptions `quick` rejects at least 0.7 times as often as `knowing` | the ratio of the two counts is at least 0.7 | 0.85 |
| H75 | the score tests name the wrong parameter | among the wrong assumptions `quick` rejects, the interval of the share in which the largest score test is the one of the wrong parameter begins at least at 0.75 | 0.93 |
| H76 | what the check misses is cheap | the interval of the mean cost of the wrong assumptions `quick` does not reject ends at most at 0.3 nats per session | 0.8 |

What the outcomes would mean, written before the run:

* H70 and H73 confirmed: the quick check stays the default, and the simulation is for small samples and for doubts. If H70 fails, the simulated check becomes the default. If only H73
  fails, the README recommends the simulation where power matters.
* H69 not confirmed: the simulation does not deliver what it is made for, and the README says so.
* H71 not confirmed: the score tests are a costly ornament. H72 not confirmed: they are enough.
* H74 and H76 together say how much a missing rejection is worth. If H76 fails, the README gives the cost found and warns that a model may pass and still predict badly.
* H75 not confirmed: the name of the parameter is a hint of unknown quality, and the README says so.

Reported without a prediction: every figure of every cell; rejections per kind and check, and of every measure alone; the level of the quick check at 0.2, 0.1 and
0.01; the cost of rejected and missed errors per kind; how often the right parameter is named per kind; the Brier score of the forecasts.

## What was seen before the registration, and what was not

Not seen: any estimate, likelihood or check on any of the 64 base settings above; they were printed (parameters and plans only) to write the table.

Seen: R37 to R44 with all outcomes, and pilot base settings with earlier states of the module (seeds 900048 and 900049, up to 8 base settings). They changed the module twice.
A first version had six measures and missed `bias_ar` = 0.9 in 7 of 7 cells in which a test that knew the parameter found it; the score tests come from that. Its first combination, the largest measure in units of its
simulated standard deviation, diluted them; the smallest nominal p-value replaced it, and that made the quick check possible. The rules are therefore not blind to the pilot settings; they are blind to the
registered ones.

The runner of the second draft on 15 pilot base settings (seed 900050, 150 cells, `docs/HYBRID_CHECK_EXPLORATION.json`). The control passed: 3 of 45 right models rejected with known parameters, 0 gross
errors missed. With 15 base settings the verdicts of the intervals are open by rule; the figures count, not the verdicts.

| kind | cells | `quick` | `simulated` | `without_scores` | `scores_only` | `knowing` | named | cost | cost if missed |
|---|---|---|---|---|---|---|---|---|---|
| `right` | 45 | 2 | 5 | 2 | 3 | – | – | 0.10 | 0.10 |
| `noise_common` | 15 | 9 | 9 | 7 | 10 | 13 | 9 | 0.59 | 0.34 |
| `noise_rare` | 15 | 9 | 9 | 7 | 11 | 12 | 9 | 0.83 | 0.30 |
| `backaction` | 15 | 5 | 2 | 1 | 6 | 6 | 3 | 0.29 | 0.21 |
| `returning` | 15 | 9 | 11 | 3 | 8 | 10 | 8 | 0.84 | 0.13 |
| `glitch` | 15 | 10 | 11 | 9 | 4 | – | – | – | – |
| `gain` | 15 | 8 | 8 | 8 | 5 | – | – | – | – |
| `day` | 15 | 6 | 7 | 7 | 0 | – | – | – | – |

* H69: 5 of 45 right laboratories rejected.
* H70: 0.028 (0.016 to 0.040).
* H71: 9 base settings to 0; H72: 9 to 1.
* H73: -0.010 (-0.052 to 0.033).
* H74: 32 against 41 of 60, ratio 0.78.
* H75: 29 of 32 named right.
* H76: 0.241 (0.165 to 0.318) nats per session over 28 missed errors.

What the figures changed, and what was looked into:

* Limits and stated probabilities were set after this exploration. Before it the runner had 0.065 for H70, -0.03 for H73, 0.6 for H74, 0.7 for H75 and 0.25 for H76. H70, H74 and H75 became
  stricter. H73 and H76 became wider: with a true difference of -0.01 the interval of 64 base settings would miss -0.03 in half of the runs, and 0.25 lay on the figure found. Five points
  of power, and three times what the estimation itself costs, are the smallest differences that would change the advice.
* H69: five rejections of 45 are more than the two expected. A true level of 0.05 yields five or more in 7 % of the explorations. The bootstrap has no guarantee for estimates at an edge of their range (13 of the 45); two of the
  five have one. Stated at 0.7.
* One right laboratory (base setting 6, level 1.4) was rejected by `quick` with p = 4e-5, because its session 22 scatters too little (5.2 standard deviations, also under the true parameters
  and with the filter of `merged_filter`). Simulator and scores were checked for a defect: the noise drawn in this session is small by itself (mean square 0.60 in 100 readings), and among
  80 000 other sessions of this laboratory 209 are beyond 3 standard deviations (216 expected), 7 beyond 4 (5 expected) and none beyond 5. It is taken for chance; the cell stays in.
* The quick check on few readings (200 right laboratories each, seed 900052): it rejects 21 with 4 sessions of 20 readings, 13 with 8 of 20, 6 with 24 of 20 and 6 with 8 of 100. With fewer than some 200
  readings the score tests reject too often. This run has 2400 readings per cell and says nothing about such samples.

The stated probabilities expect 6.92 confirmed predictions of eight.

## Deviations

None.

## Outcome (appended 2026-12-28, after the run; the rules above are unchanged)

Run at the registration commit `38d665d` in a clean worktree, 2026-12-28T17:39:37Z to 18:52:51Z (73 minutes on four cores,
290 CPU-minutes); results committed alone in `c210f69`. The control passed: with known parameters 13 of 192 right
models rejected, 0 gross errors missed.

| ID | Stated | Verdict | Result |
|---|---|---|---|
| H69 | 0.70 | CONFIRMED | 8 of 192, 4.2 % (1.8 to 8.0) |
| H70 | 0.88 | CONFIRMED | 0.0285 (0.0219 to 0.0351) |
| H71 | 0.99 | CONFIRMED | 53 to 0, p = 2.2e-16; 157 against 80 of 256 errors found |
| H72 | 0.97 | CONFIRMED | 46 to 1, p = 6.8e-13; 113 against 43 of 192 errors found |
| H73 | 0.80 | CONFIRMED | 0.004 (-0.020 to 0.029) |
| H74 | 0.85 | CONFIRMED | 157 against 196 of 256, ratio 0.80 |
| H75 | 0.93 | CONFIRMED | 136 of 157, 86.6 % (80.3 to 91.5) |
| H76 | 0.80 | CONFIRMED | 0.212 (0.175 to 0.249) over 99 cells |

The stated probabilities expected 6.92 confirmations of eight; there are 8. Their Brier score is 0.027 (0.108 would be
expected if they were exactly right).

All eight predictions are confirmed. Two figures behind them need a word.

* **H75 hides a failure.** Pooled over the four wrong assumptions the largest score test is that of the wrong parameter in 136 of 157 cells. By kind it is 42 of 43, 45 of 45 and 47 of 47,
  and 2 of 22 for the back-action. The back-action of an instrument multiplies both rates; a common factor on the back-action of all instruments of a plan is therefore the same as a factor
  on the rates, for every plan. With estimated rates only the ratio of two back-actions shows, and in a plan with two instruments (13 of the 22 cells) their score tests have the
  same size and opposite signs. Which is larger is then decided by the error of the difference quotients (the gap is at most 1.2e-5 of the size and falls to a quarter when
  the step is halved), and in all 13 it was the wrong one. The protocol treated only the plan with a single instrument as such a case. A rule per kind would have refuted the prediction for the back-action.
* **"Cheap" in H76 is relative.** A wrong assumption `quick` does not reject costs 0.21 nats per fresh session in the mean, twice what the estimation costs in a right laboratory (0.11). `quick` misses 99 of 256
  wrong assumptions.

Added after the run, not registered: `HybridCheck.suspects` lists every parameter whose correction would raise the log-likelihood by less than 1.92 nats less than the best one (half the 95 % quantile of
chi-squared), and is empty unless the score tests reject by themselves (corrected for seven measures). On the cells of this run that `quick` rejects it names somebody in 153 of the 157
with a wrong assumption, the wrong parameter is among those named in 151, and it names 174 parameters in these 153 cells. Of the 113 rejected cells with an error outside the parameters it names an
innocent parameter in 17. The limit of 1.92 was chosen before these figures were computed, the condition for an empty list after the first of them. No p-value and no verdict depends on it.

**Corrected after the run.** The registered module took the slopes behind the score tests from difference quotients with a step of a thousandth: of the value for a rate, a
variance or a back-action, absolute for `bias_ar`. This was wrong in three ways.

1. *Too small a step.* In 35 of the 640 cells a variance was estimated at the lower end of its range (1.4e-11). Rounding then made up a few per cent of the quotient, and the score tests of
   the same cell differed by some thousandths between machines. The recomputation of one cell in CI on Windows showed it.
2. *Too large a step.* The likelihood of a session of 100 readings bends within a change of 0.001 in `bias_ar`. The score test of `bias_ar` was off by up to 0.75 (median 0.0003), every other one by at most 0.06,
   except in one cell with a rate of 17 per reading (base setting 19, 0.44), where the quotient of a back-action was exactly zero.
3. *No step at all would do.* If both rates are estimated at the lower end, what a back-action does to the likelihood is lost in rounding. With one instrument in the plan its back-action
   is a factor on the rates and its score test must be zero; rounding stood in its place. No cell of this run is of that kind. A first repair, a wider step, made a right laboratory with
   480 readings fail with p = 4e-7 in this way.

The module now carries the derivative along in the filter. For all twelve parameters, at zero and at one as well, it agrees with difference quotients in 120 digits to eleven digits. A parameter whose
derivative is less than 1e-8 of the terms it is summed from counts as without effect: what is left there is rounding. On 24 random models from all over the ranges the score tests agree with the same
tests computed in 120 digits throughout. The
score tests of all 640 cells were computed again with it: `quick` rejects one cell more, a returning offset (base setting 1, p = 0.032 instead of 0.061), so 271 of 448 wrong laboratories instead
of 270, and still 4 of 192 right ones. The results file is unchanged, and the verdicts above are those of the registered module.

**The run once more** (`scripts/hybrid_check_supplement.py`, `docs/HYBRID_CHECK_SUPPLEMENT.json`; post hoc). All 640 cells with the corrected module, the same readings and the same simulated data sets. `simulated` decides
differently in 0 cells, `quick` in 1. The rules of this protocol give the same eight verdicts:

| ID | Registered | Figures | Corrected module | Figures |
|---|---|---|---|---|
| H69 | CONFIRMED | 8 of 192 | CONFIRMED | 8 of 192 |
| H70 | CONFIRMED | 0.0285 (0.0219 to 0.0351) | CONFIRMED | 0.0285 (0.0219 to 0.0351) |
| H71 | CONFIRMED | 53 to 0 | CONFIRMED | 53 to 0 |
| H72 | CONFIRMED | 46 to 1 | CONFIRMED | 46 to 1 |
| H73 | CONFIRMED | 0.004 (-0.020 to 0.029) | CONFIRMED | 0.007 (-0.017 to 0.030) |
| H74 | CONFIRMED | 157 against 196 | CONFIRMED | 158 against 196 |
| H75 | CONFIRMED | 136 of 157 | CONFIRMED | 147 of 158 |
| H76 | CONFIRMED | 0.212 (0.175 to 0.249) | CONFIRMED | 0.211 (0.174 to 0.248) |

147 of 158 in H75 is partly chance. In 13 cells with a wrong back-action the score tests of two back-actions have the same size, as explained above, and the last digit decides which one counts as the
largest. Depending on that it is 137 to 150 of 158; the lower end, 80.4 to 91.6 %, confirms the prediction as well.

**Few readings, exploratory** (same files; no prediction). The 200 right laboratories of the exploration (seed 900052) once more, now also with the simulated check (19 data sets). Rejected at 0.05, with 95 %
intervals:

| Readings | Sessions | `quick` | `simulated` | `scores_only` | An estimate at an edge |
|---|---|---|---|---|---|
| 80 | 4 | 22 (7.0 to 16.2 %) | 11 (2.8 to 9.6 %) | 37 (13.4 to 24.6 %) | 170 |
| 160 | 8 | 13 (3.5 to 10.9 %) | 8 (1.7 to 7.7 %) | 24 (7.8 to 17.3 %) | 135 |
| 480 | 24 | 5 (0.8 to 5.7 %) | 12 (3.1 to 10.2 %) | 9 (2.1 to 8.4 %) | 72 |
| 800 | 8 | 6 (1.1 to 6.4 %) |  | 13 (3.5 to 10.9 %) | 80 |

No size speaks against the level of the simulated check: every interval contains 5 %. The quick one rejects too often on few readings because of the score tests, whose variance is taken from products of first
derivatives. That form is known for its poor behaviour under right models in small samples (Davidson & MacKinnon 1984, J. Econometrics 25:241), and simulated critical values as the remedy for tests of this
kind (Horowitz 1994, J. Econometrics 61:395). With few readings some estimate usually lies at an edge of its range.

Laboratories rejected at 0.05 by each check; how often the largest score test of a laboratory `quick` rejects is the one of the wrong parameter; mean cost of the
estimate in nats per fresh session, over all cells and over those `quick` does not reject:

| Laboratory | Cells | `quick` | `simulated` | `without_scores` | `scores_only` | `knowing` | Named | Cost | Cost if not rejected |
|---|---|---|---|---|---|---|---|---|---|
| `right` | 192 | 4 | 8 | 4 | 11 |  |  | 0.11 | 0.11 |
| `noise_common` | 64 | 43 | 42 | 36 | 47 | 56 | 42 | 0.50 | 0.28 |
| `noise_rare` | 64 | 45 | 47 | 34 | 55 | 56 | 45 | 0.75 | 0.25 |
| `backaction` | 64 | 22 | 20 | 8 | 30 | 34 | 2 | 0.26 | 0.15 |
| `returning` | 64 | 47 | 50 | 2 | 49 | 50 | 47 | 1.01 | 0.23 |
| `glitch` | 64 | 42 | 42 | 42 | 27 |  |  |  |  |
| `gain` | 64 | 38 | 36 | 39 | 13 |  |  |  |  |
| `day` | 64 | 33 | 31 | 34 | 3 |  |  |  |  |

Share of the 3648 simulated data sets from right models that `quick` rejects at 0.2, 0.1, 0.05 and 0.01: 0.1124, 0.0567, 0.0285, 0.0060.
