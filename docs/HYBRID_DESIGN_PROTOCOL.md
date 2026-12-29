# R46 pre-registered campaign: which plan settles the parameters of the hybrid model?

**Status:** registered before any estimate was made on the 64 base settings below. This file, `scripts/hybrid_design_campaign.py` with its tests (`tests/test_r46_runner.py`), the evaluation of the results by
separate code (`tests/test_r46_results.py`) and the output of the exploration on pilot base settings (`docs/HYBRID_DESIGN_EXPLORATION.json`) are committed together. The results file
`docs/HYBRID_DESIGN_RESULTS.json` is produced afterwards by the unchanged runner. Changes after the run go under *Deviations* below, never into the rules.

## Why this run

R44 estimated the parameters and R45 checked the estimate, both with plans drawn at random. Which order of instruments settles the parameters, and tests the assumptions, with the fewest sessions?

1. **Is a plan worth computing?** The best plan depends on the parameters it is meant to find. Before anything clever is built, the simplest rival gets its chance: one fixed cycle for everybody, against the
   cycle of somebody who knows the truth. If that knowledge buys little, no planner can buy more by choosing among these cycles.
2. **What is the price of the sharpest plan?** A plan with little but `precise` settles the rates best. An assumption about an instrument can only be tested where the instrument, and something to compare it with, occurs.

## Plans

A session has 100 readings: twenty times a cycle of five. Letters: `f` fast, `p` precise, `r` reference. There are 51 cycles that are not rotations of each other.

| arm | cycle |
|---|---|
| `mixed` | `frppr`, the candidate for a recommendation |
| `other` | `frfrp`, the best fixed cycle for all five parameters by information in the exploration |
| `sharp` | `ppppr`, the best fixed cycle for the rates by information in the exploration |
| `random` | the cycle drawn with the base setting |
| `chosen_all` | of the 51, the one with the smallest mean variance of the five coordinates at the **true** parameters |
| `chosen_rates` | the one with the smallest largest variance of `k01`, `k10` and `bias_drift_var` at the true parameters |

The variances are the diagonal of the inverse of the Fisher information, estimated from the scores of 48 simulated sessions of every cycle. The two chosen arms are no competitors anybody could use.

## Measurements

Estimates: `fit_hybrid` with the one-Gaussian likelihood from the guess of R44 (the default model), five free parameters, from 24 sessions and from the first 8 of them. Sessions with the same number share their random
numbers across the arms. The **loss** is the mean squared error of the coordinates (logarithm; logit for `prior_one`), an error larger than 3 counting as 3: `all` over the five parameters, `rates` over `k01`,
`k10` and `bias_drift_var`. Losses are compared as ratios: per base setting the mean over the three noise levels of the logarithm of the ratio.

Checks: the quick check of R45 at 0.05 on 24 sessions of `mixed` and of `sharp`, for a right laboratory, one whose back-action of `precise` is 2.5 times the assumed one, and one whose noise variance of `precise` is 1.6 times
the assumed one. One noise level per base setting: level number (base setting) mod 3.

## Design: 64 base settings, three noise levels

Drawn as in R41, R42, R44 and R45 from another seed; none of them occurred before.

| i | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | cycle |
|---|---|---|---|---|---|---|---|---|
| 0 | yes | 0.07177 | 0.01183 | 0.4214 | 0.0272 | 0.0622 | 1.0 | r p p f r |
| 1 | no | 0.2117 | 0.009746 | 0.2853 | 0.1047 | 0.001134 | 0.8176 | p p f p p |
| 2 | yes | 0.01722 | 0.04987 | 0.1099 | 0.1081 | 0.0005913 | 0.8285 | p p p f r |
| 3 | no | 0.2268 | 0.009552 | 0.843 | 0.02584 | 0.01384 | 1.0 | f f f p f |
| 4 | yes | 0.009211 | 0.08547 | 0.4452 | 0.5841 | 0.167 | 0.9067 | f f r r f |
| 5 | no | 0.3962 | 0.01991 | 0.2379 | 3.446 | 0.005382 | 0.8347 | p p f f p |
| 6 | yes | 0.0596 | 0.02487 | 0.3429 | 0.02739 | 0.1259 | 1.0 | r p p p r |
| 7 | no | 0.009397 | 0.007319 | 0.4991 | 0.1704 | 0.001492 | 1.0 | p p f f p |
| 8 | yes | 0.01495 | 0.02597 | 0.1257 | 0.03109 | 0.0003833 | 0.8673 | f p r p f |
| 9 | no | 0.02055 | 0.01324 | 0.812 | 3.817 | 0.004408 | 1.0 | p f f f p |
| 10 | yes | 0.00861 | 0.1722 | 0.8443 | 0.04863 | 0.006048 | 1.0 | p f r r p |
| 11 | no | 0.01629 | 0.00724 | 0.3776 | 0.0331 | 0.004829 | 1.0 | f p p f p |
| 12 | yes | 0.1567 | 0.01376 | 0.9179 | 0.8251 | 0.09628 | 1.0 | r r f p p |
| 13 | no | 0.01823 | 0.1004 | 0.7183 | 0.03319 | 0.05083 | 1.0 | p f f f p |
| 14 | yes | 0.2373 | 0.007333 | 0.7223 | 0.5605 | 0.002144 | 1.0 | r p p p p |
| 15 | no | 0.06386 | 0.143 | 0.158 | 0.1856 | 0.007509 | 1.0 | p p f f p |
| 16 | yes | 0.3207 | 0.02057 | 0.1528 | 0.1266 | 0.0009858 | 1.0 | f r f p p |
| 17 | no | 0.02097 | 0.01352 | 0.1275 | 0.02812 | 0.02582 | 1.0 | p p f f f |
| 18 | yes | 0.09608 | 0.0957 | 0.6131 | 0.03274 | 0.0007668 | 1.0 | p p r f f |
| 19 | no | 0.02174 | 0.166 | 0.1427 | 0.2245 | 0.0109 | 0.8018 | f f f p f |
| 20 | yes | 0.02817 | 0.07937 | 0.09592 | 0.0399 | 0.001043 | 1.0 | p p r p f |
| 21 | no | 0.01199 | 0.007656 | 0.3784 | 0.06442 | 0.001604 | 0.9594 | p p f p p |
| 22 | yes | 0.1626 | 0.149 | 0.5126 | 3.962 | 0.1271 | 0.8758 | f r f r r |
| 23 | no | 0.1152 | 0.01263 | 0.2239 | 0.446 | 0.1967 | 0.9137 | p p p f f |
| 24 | yes | 0.04554 | 0.02215 | 0.7605 | 0.05217 | 0.0003899 | 1.0 | f r p p f |
| 25 | no | 0.01607 | 0.01488 | 0.2154 | 0.03204 | 0.09489 | 1.0 | p f f p p |
| 26 | yes | 0.3116 | 0.05801 | 0.1561 | 0.4669 | 0.04234 | 0.9206 | r p f p f |
| 27 | no | 0.01202 | 0.02862 | 0.8887 | 0.545 | 0.1502 | 0.9138 | p f f f f |
| 28 | yes | 0.5476 | 0.005864 | 0.6648 | 0.0997 | 0.03292 | 0.9816 | p p r p f |
| 29 | no | 0.008974 | 0.1261 | 0.9231 | 3.237 | 0.001414 | 0.8357 | p p f f f |
| 30 | yes | 0.01406 | 0.3283 | 0.183 | 0.4232 | 0.001801 | 1.0 | r p p r p |
| 31 | no | 0.03177 | 0.1793 | 0.8876 | 0.04412 | 0.001016 | 1.0 | f p f f p |
| 32 | yes | 0.5628 | 0.09525 | 0.06272 | 0.02365 | 0.1769 | 1.0 | f f p r f |
| 33 | no | 0.02352 | 0.1894 | 0.06708 | 3.31 | 0.03262 | 0.8833 | p p f f f |
| 34 | yes | 0.2829 | 0.2005 | 0.5356 | 0.07886 | 0.07003 | 0.9537 | f r f p p |
| 35 | no | 0.3222 | 0.01271 | 0.8108 | 3.473 | 0.0004829 | 0.8869 | f f p f f |
| 36 | yes | 0.02308 | 0.2941 | 0.1153 | 0.8515 | 0.06851 | 1.0 | f r f f p |
| 37 | no | 0.01504 | 0.01864 | 0.7172 | 0.1735 | 0.1793 | 1.0 | f p f f f |
| 38 | yes | 0.03872 | 0.09097 | 0.9465 | 2.183 | 0.008283 | 1.0 | p p r r f |
| 39 | no | 0.01016 | 0.2548 | 0.5504 | 0.8091 | 0.06229 | 1.0 | p p f f f |
| 40 | yes | 0.008305 | 0.08616 | 0.3799 | 0.03436 | 0.01108 | 1.0 | f r f f p |
| 41 | no | 0.0169 | 0.2567 | 0.56 | 1.344 | 0.03959 | 0.9134 | f p f p f |
| 42 | yes | 0.07274 | 0.1841 | 0.851 | 0.07015 | 0.1482 | 0.9453 | f p p r f |
| 43 | no | 0.01543 | 0.2274 | 0.1473 | 0.1465 | 0.007329 | 1.0 | f p f f p |
| 44 | yes | 0.01872 | 0.3758 | 0.3086 | 2.065 | 0.001686 | 0.9614 | p p p p r |
| 45 | no | 0.2104 | 0.05675 | 0.4547 | 0.6728 | 0.1852 | 1.0 | f p f p f |
| 46 | yes | 0.07419 | 0.2824 | 0.3027 | 2.464 | 0.001629 | 0.9527 | r p p r p |
| 47 | no | 0.0155 | 0.0954 | 0.3402 | 1.594 | 0.006025 | 0.9564 | p f f f f |
| 48 | yes | 0.2453 | 0.2401 | 0.8137 | 3.68 | 0.0004042 | 1.0 | p r f f p |
| 49 | no | 0.01254 | 0.01676 | 0.3772 | 0.1276 | 0.0007696 | 1.0 | p f f p p |
| 50 | yes | 0.2142 | 0.05608 | 0.4326 | 2.155 | 0.129 | 1.0 | r f r p p |
| 51 | no | 0.01442 | 0.005082 | 0.1015 | 0.4285 | 0.08474 | 0.8024 | p f f p f |
| 52 | yes | 0.09572 | 0.006647 | 0.1092 | 0.1804 | 0.02348 | 1.0 | p r f p r |
| 53 | no | 0.03821 | 0.1452 | 0.8255 | 0.1263 | 0.001354 | 1.0 | p p f p f |
| 54 | yes | 0.01638 | 0.1262 | 0.3226 | 0.2863 | 0.0009838 | 0.8842 | r p f p r |
| 55 | no | 0.1515 | 0.376 | 0.5057 | 1.094 | 0.05233 | 0.9529 | p f p f f |
| 56 | yes | 0.02817 | 0.03086 | 0.5836 | 0.02522 | 0.0005338 | 1.0 | p p r p f |
| 57 | no | 0.06886 | 0.1501 | 0.9476 | 3.821 | 0.0178 | 0.9536 | f f p f f |
| 58 | yes | 0.05376 | 0.00852 | 0.5661 | 0.03423 | 0.0003427 | 0.9445 | f f r p r |
| 59 | no | 0.1216 | 0.04749 | 0.8626 | 0.04529 | 0.06518 | 1.0 | f f f p f |
| 60 | yes | 0.2596 | 0.3091 | 0.1854 | 0.2266 | 0.0004411 | 1.0 | r p f r r |
| 61 | no | 0.1072 | 0.124 | 0.1633 | 0.0409 | 0.02372 | 1.0 | p f p f f |
| 62 | yes | 0.592 | 0.03297 | 0.4064 | 0.06925 | 0.2236 | 0.9724 | f p f p r |
| 63 | no | 0.008954 | 0.01663 | 0.2986 | 0.05628 | 0.08413 | 1.0 | f f f f p |

## Setting

| quantity | value |
|---|---|
| base seed | 4620261229 |
| base settings | 64 |
| noise levels | 0.35, 1.4, 5.6 |
| readings per session | 100 |
| sessions for an estimate | 24 |
| sessions for the small estimate | 8 |
| sessions behind the information | 48 |
| largest error that counts | 3 |
| factor on the back-action of precise | 2.5 |
| factor on the noise of precise | 1.6 |
| design digest | 6a089d420bbddf1a92931d92f37b45477460e240f4e0387ca2b00e7107a3c55a |

The digest is the SHA-256 of the six levels and the drawn base settings as `scripts/hybrid_contest.py` records them. Every random stream is `stream_seed(base seed, base setting, level, purpose)` and then the number of the
session. One run; nothing is added, dropped or re-drawn after looking at a result. The run keeps a journal of finished cells (`scripts/run_journal.py`); nobody reads it before the run is complete.

## The control

The control **passes** if both hold; otherwise every verdict is **VOID**:

1. The check rejects at most 14 of the 128 right laboratories. If its level were 0.05 and all were independent, more would have probability 0.002.
2. The interval of the logarithm of the ratio of the losses of `mixed` from 8 and from 24 sessions (`all`) begins above 0: more data make a better estimate.

## Predictions and decision rules

The four sign tests (exact, two-sided, one value per base setting) form one Holm family at level 0.05. A sign test **counts** if Holm rejects it, the majority has the stated sign, and at least 8 base settings have a
non-zero value. **Intervals** are 95 % normal intervals for the mean over the base settings and need at least 30 values. REFUTED means that the rule is not met, whatever the reason.

| ID | Prediction | Confirmed if | Stated probability |
|---|---|---|---|
| H77 | knowing the truth buys little: from 24 sessions `mixed` loses about as much as `chosen_all` (`all`) | the interval of the ratio of the losses ends at most at 1.25 | 0.64 |
| H78 | but the plan matters: `random` loses more than `mixed` (`all`, 24 sessions) | the sign test counts | 0.66 |
| H79 | the sharpest plan for the rates is worse for all five: `sharp` loses more than `mixed` (`all`, 24 sessions) | the sign test counts | 0.74 |
| H80 | with few sessions `sharp` settles the rates better: `mixed` loses more (`rates`, 8 sessions) | the sign test counts | 0.6 |
| H81 | for the rates too, `mixed` stays near `chosen_rates` (`rates`, 24 sessions) | the interval of the ratio of the losses ends at most at 1.5 | 0.72 |
| H82 | `sharp` is blind to a wrong back-action of `precise`, `mixed` is not | the sign test of the rejections counts | 0.97 |
| H83 | `mixed` loses little where `sharp` is strong, the noise of `precise` | the interval of the share rejected with `mixed` minus the share rejected with `sharp` begins at least at -0.2 | 0.7 |

What the outcomes would mean, written before the run:

* H77 and H78 confirmed: the README recommends `frppr` for an estimate, and no planner is built. H77 not confirmed: a plan computed from a first estimate becomes the next thing to try.
* H78 not confirmed: the order of the instruments does not matter enough to talk about.
* H80 and H82 confirmed: `sharp` is for somebody who trusts the assumptions and wants the rates, and the README says what it cannot see. H82 not confirmed: this warning is dropped.
* H81 or H83 not confirmed: the README gives the price of `mixed` found here.

Reported without a prediction: every loss and ratio of every arm; the planned number of sessions of all 51 cycles relative to the best; rejections per kind and plan; estimates at an edge; the Brier score.

## What was seen before the registration, and what was not

Not seen: any information, estimate or check on any of the 64 base settings above; they were printed (parameters and plans only) to write the table.

Seen: R37 to R45 with all outcomes, and 16 pilot base settings (seed 900060): the information of all cycles from 48 and from 240 sessions, estimates for the six arms, and 96 checks. The three fixed cycles, the
arms, the kinds and the predictions come from there, so `mixed` was picked among several cycles on those settings. The rules are not blind to them; they are blind to the registered ones. On 48 more settings of the same seed only right laboratories were checked, with `mixed` and `sharp`: 4 of 96 rejected.

The runner of the draft (`b29d415`) on 8 further pilot base settings (seed 900061, 24 cells, `docs/HYBRID_DESIGN_EXPLORATION.json`). Its verdicts are open by rule; the figures count. Ratio of the loss to that of `mixed`:

| arm | `all`, 24 sessions | `rates`, 24 | `all`, 8 | `rates`, 8 |
|---|---|---|---|---|
| `other` | 0.83 (0.59 to 1.17) | 1.09 (0.57 to 2.11) | 1.12 (0.81 to 1.53) | 1.13 (0.72 to 1.77) |
| `sharp` | 1.58 (0.67 to 3.74) | 0.85 (0.58 to 1.23) | 2.01 (1.08 to 3.73) | 0.61 (0.48 to 0.77) |
| `random` | 1.41 (0.79 to 2.51) | 1.32 (0.62 to 2.79) | 1.78 (0.86 to 3.68) | 0.91 (0.57 to 1.46) |
| `chosen_all` | 0.76 (0.52 to 1.09) | 1.16 (0.86 to 1.57) | 1.42 (1.00 to 2.01) | 0.81 (0.56 to 1.16) |
| `chosen_rates` | 1.12 (0.42 to 2.96) | 0.76 (0.49 to 1.17) | 1.61 (0.91 to 2.87) | 0.56 (0.45 to 0.69) |

Rejected of 8 laboratories with `mixed` and with `sharp`: right 0 and 1, back-action 5 and 2, noise 7 and 8.

On the settings on which it was picked, `mixed` lost about as much as `chosen_all` (ratio 0.94); on the 8 new ones it lost more. The draft had stated 0.95, 0.95, 0.94, 0.83, 0.93, 0.98 and 0.85 for H77 to H83. These
were guesses, and too high. The probabilities of H77 to H81 above come from a calculation instead: the 24 pilot settings of both explorations are drawn with replacement, 64 settings are drawn from that sample, and the rule is applied,
4000 times. Each of the two explorations alone gives other values (H77: 0.89 and 0.20), so they are uncertain themselves. Those of H82 and H83 are estimates by eye from the 24 checks of each kind. No rule and no limit
was changed after the rehearsal; in the runner only the stated probabilities were.

## Deviations

None in the run. One test in `tests/test_r46_runner.py` compared the figures of the exploration bit for bit and failed with another math library; it was repaired after the results had been committed.

## Outcome (appended 2026-12-29, after the run; the rules above are unchanged)

Run at the registration commit `d7e5c1a` in a clean worktree, 2026-12-29T03:01Z to 03:37Z (36 minutes on four cores); results committed alone in `9fb06cd`. The control passed: the check rejected 1 of 128 right
laboratories, and with 8 sessions instead of 24 the loss of `mixed` is 3.19 times as large (2.59 to 3.92).

| ID | Stated | Verdict | Result |
|---|---|---|---|
| H77 | 0.64 | CONFIRMED | ratio 0.98 (0.84 to 1.14) |
| H78 | 0.66 | CONFIRMED | 45 to 19, p = 0.0016 |
| H79 | 0.74 | CONFIRMED | 44 to 20, p = 0.0037 |
| H80 | 0.60 | CONFIRMED | 41 to 23, p = 0.033 |
| H81 | 0.72 | REFUTED | ratio 1.29 (1.06 to 1.57) |
| H82 | 0.97 | CONFIRMED | 17 to 1, p = 0.00014; 18 against 2 of 64 found |
| H83 | 0.70 | CONFIRMED | 0.000 (-0.062 to 0.062); 53 against 53 of 64 found |

The stated probabilities expected 5.03 confirmations of seven; there are 6. Their Brier score is 0.155 (0.190 would be expected if they were exactly right).

Loss relative to that of `mixed`, with 95 % intervals over the base settings:

| arm | `all`, 24 sessions | `rates`, 24 | `all`, 8 | `rates`, 8 |
|---|---|---|---|---|
| `other` | 1.03 (0.90 to 1.19) | 1.20 (0.94 to 1.53) | 1.08 (0.94 to 1.24) | 1.17 (0.96 to 1.43) |
| `sharp` | 1.78 (1.42 to 2.24) | 0.80 (0.65 to 1.00) | 1.24 (1.06 to 1.44) | 0.75 (0.62 to 0.90) |
| `random` | 1.59 (1.31 to 1.91) | 1.41 (1.11 to 1.78) | 1.17 (0.97 to 1.41) | 1.18 (0.90 to 1.54) |
| `chosen_all` | 1.02 (0.88 to 1.19) | 1.03 (0.85 to 1.26) | 1.00 (0.87 to 1.14) | 1.04 (0.84 to 1.28) |
| `chosen_rates` | 1.76 (1.38 to 2.25) | 0.78 (0.64 to 0.95) | 1.25 (1.07 to 1.46) | 0.71 (0.60 to 0.84) |

**H81 is refuted.** Whoever wants the rates only pays for `mixed` with a loss 1.29 times that of `chosen_rates`, and an interval that ends at 1.57 instead of 1.5. `sharp`, a fixed cycle as well, loses 1.03 times (0.89 to 1.21) as much as
`chosen_rates` (no prediction).

What the verdicts do not say (figures computed after the run, no prediction):

* **`all` is mostly about the start.** With `mixed` and 24 sessions the mean squared errors are 0.045, 0.047 and 0.182 for the three parameters of `rates`, 1.624 for `prior_one` and 0.823 for `bias_prior_var`: the last two make up
  90 % of the loss. `sharp` loses through `prior_one` (3.294).
* **Half of the random cycles have no reference reading.** That is how the base settings are drawn. There `random` loses 1.90 times as much as `mixed` (1.49 to 2.43), in the other half 1.32 times
  (1.00 to 1.74). Part of what H78 shows is the use of a reference at all.
* **H81 differs between halves of the settings.** The ratio is 1.58 (1.22 to 2.04) in the 32 settings whose random cycle has a reference reading, and 1.05 (0.79 to 1.40) in the other 32. That cycle enters neither
  arm, so the difference has no known cause and may be chance.
* **`chosen_all` is not the best cycle there is.** It is chosen from 48 simulated sessions per cycle and by a large-sample figure. It names 42 different cycles in 192 cells, `mixed` in 6. By that figure `mixed` needs 1.17 times
  the sessions of the best cycle; that is too high, because the smallest of 51 noisy figures is too small. In real estimates the ratio is 0.98.
* **A rival never tried.** By the same figure `frppp` needs 1.16 times the sessions of the best cycle for all five parameters and 1.33 times for the rates; `mixed` needs 1.17 and 1.56. No estimate and no check was made with it.
