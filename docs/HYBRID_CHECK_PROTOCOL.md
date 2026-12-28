# R45 pre-registered campaign: does the estimated hybrid model fit its readings?

**Status:** draft, nothing is registered.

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
   192 cells of `right` it does so at most 21 times (6 sessions each; more have probability 4e-4). This checks simulator, scores and ranks.
2. With 3 times the noise in every instrument and session `quick` rejects in all 192 cells.

## Predictions and decision rules

The two sign tests (exact, two-sided, one value per base setting: rejections of the first check minus those of the second, summed over the kinds named) form one
Holm family at level 0.05. A sign test **counts** if Holm rejects it, the majority has the stated sign, and at least
8 base settings have a non-zero value. **Intervals** are 95 % normal intervals for the mean over the base settings (H70, H73) or over the cells (H76) and need at least 30 values; intervals of
shares of cells (H69, H75) are Wilson intervals. The six verdicts without a sign test are not part of a family; each has a chance of error of its own. REFUTED means that the rule
is not met, whatever the reason.

| ID | Prediction | Confirmed if | Stated probability |
|---|---|---|---|
| H69 | the simulated check holds its level | the 95 % interval of the share of right laboratories it rejects ends at most at 0.115 | 0.9 |
| H70 | so does the quick check | over the simulated data sets of the right laboratories, whose parameters are known because they were drawn from them, the interval of the share it rejects ends at most at 0.065 | 0.9 |
| H71 | wrong assumptions need the score tests: `quick` finds more of them than `without_scores` | the sign test counts | 0.9 |
| H72 | errors outside the family need the other six measures: `quick` finds more of them than `scores_only` | the sign test counts | 0.9 |
| H73 | the simulation is not needed to find errors | the interval of the share rejected by `quick` minus the share rejected by `simulated`, over all seven kinds of wrong laboratories, begins at least at -0.03 | 0.9 |
| H74 | not knowing the error costs little: over the four wrong assumptions `quick` rejects at least 0.6 times as often as `knowing` | the ratio of the two counts is at least 0.6 | 0.8 |
| H75 | the score tests name the wrong parameter | among the wrong assumptions `quick` rejects, the interval of the share in which the largest score test is the one of the wrong parameter begins at least at 0.7 | 0.8 |
| H76 | what the check misses is cheap | the interval of the mean cost of the wrong assumptions `quick` does not reject ends at most at 0.25 nats per session | 0.8 |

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

To be written after the exploration.

## Deviations

None so far.
