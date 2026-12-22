# R41 pre-registered campaign: where the self-diagnosis rule and the noise level disagree (follow-up of R40)

**Status:** registered before any filter was run on the 64 base settings below. This file,
`scripts/hybrid_contest.py` with its tests (`tests/test_r41_runner.py`) and the output of the
exploration on pilot base settings (`docs/HYBRID_CONTEST_EXPLORATION.json`) are committed together.
Rules, base settings, campaigns and session counts were fixed in a draft (`b85f36a`, not a
registration) before the exploration ran at that commit on a clean tree; what changed since is
listed under *Changes since the draft*. The results file `docs/HYBRID_CONTEST_RESULTS.json` is
produced afterwards by the unchanged runner. Changes after the run go under *Deviations* below,
never into the rules.

## Why this run

R40 (`docs/HYBRID_TRANSFER_PROTOCOL.md`, `docs/FINDINGS.md` section 14) confirmed that the rule
"`discrete-N` is ahead of `optimal-4N` exactly if its effective number of components `E_N` is
below `9 N / 16`" does better than the noise level alone where the two disagree (H45, p = 0.016).
Read again on 2026-12-22, after the cross-family reviews had named a gap (a mean of zero does not
imply symmetry about zero, and the sign-flip test of R40 assumes symmetry), that verdict is weaker
than it looks. All figures in this list are post hoc, computed from the stored figures of R40:

1. **It needs the symmetry.** The exact sign test on the same fourteen cluster values (ten
   positive) gives p = 0.180. H42, H43 and H44 keep their verdicts under the sign test in the same
   Holm family (p = 1.9e-6, 0.0117 and 1.9e-6).
2. **It pools the two numbers of particles.** In units of the Brier score, for `N` = 128 the rule is
   better than the baseline in 12 of 14 base settings, for `N` = 32 in 7 of 14, and outside the
   region of R38 in 3 of 8.
3. **It is weakest just below its own threshold.** For `N` = 32, in the band from `3 N / 8` to
   `9 N / 16`, where the rule says "ahead", the discrete filter is ahead in 5 of 13 base settings
   (1 of 6 outside the region of R38).

R40 was not designed to decide these points: rule and baseline agreed in most of its cells. This run
is designed for nothing else. It keeps rule, threshold and baseline exactly as they were and
spends its sessions only where the predictions differ or where the rule is suspected to fail
(the idea of a discriminating design: put the observations where rival models disagree, Atkinson &
Fedorov 1975, doi:10.1093/biomet/62.1.57; here applied as a selection of cells, without their
criterion). It can end the claim that the rule is more than a proxy of the noise level for `N` = 32.

## What changes against R40, and why

* **Sign test instead of sign-flip test.** The deciding test is `sign_test` on one value per base
  setting: exact for "a positive and a negative value are equally likely", no symmetry, no
  moments. If base settings differ in their chance of a positive value and the chances average one
  half, the binomial tail stays an upper bound for the counts that reject here (Hoeffding 1956,
  doi:10.1214/aoms/1177728178). The price: the test speaks about *how many* base settings, not
  about the mean difference. The size is reported as the median with its order-statistic interval
  and as the mean. No test repairs the mean without an assumption: one that keeps its level for
  every distribution with a finite mean has no power beyond that level (Bahadur & Savage 1956,
  doi:10.1214/aoms/1177728077).
* **Cells are chosen from independent pilot sessions.** `E_N` is measured in campaign P with its own
  random streams; the roles of all cells follow from it before any score exists. In R40 `E_N` and
  the scores came from the same sessions.
* **Brier units instead of `z`.** A cluster value is a mean of Brier differences. A `z` grows with
  the number of sessions; a Brier difference does not.
* **64 base settings, all outside the region of R38.** The sign test has no limit of 20 clusters,
  and the weak points of R40 lie outside that region.

## Model, filters, scoring

Model, filters (`discrete`, `optimal`; `kind-N` for `N` components), plans and scoring are those of
R40. The score of a filter in a session is the mean over the readings of `(P(x_t = 1) - x_t)^2`
with the simulated current bit; the paired difference of two filters estimates the difference of
their mean squared errors against the exact posterior without bias and without a reference filter
(derivation in the R40 protocol). In addition:

* **Difference** of a cell for `N`: `optimal-4N` minus `discrete-N`, mean over the sessions (positive:
  the discrete filter is ahead).
* **Rule side** (frozen, R38): +1 if `E_N < 9 N / 16`, else -1.
* **Noise baseline** (frozen, R40): +1 if the noise factor is below `sqrt(N / 8)`, else -1.

## Design: 64 base settings, six noise levels

Base setting `i` (0 to 63) is the "outside" draw of R40 from the stream `stream_seed(base seed, 0,
10 + i)`: `k01`, `k10` between a ninth and nine times their defaults (0.07, 0.045), `prior_one`
between 0.05 and 0.95, `bias_prior_var` between a sixteenth and sixteen times 0.25,
`bias_drift_var` between a thirtieth and thirty times 0.01, with probability one half an
autoregression of the offset between 0.8 and 1 (else the random walk), drawn again until at least
two of the five values lie outside the ranges of R38; then the short plan (12 readings) and the cycle
of the long plan (5 readings, repeated twenty times: 100 readings). Even indices have reference
readings, odd indices none. Every base setting is taken at the noise factors 0.35, 0.7, 1.4, 2.8,
5.6 and 11.2; a *cell* is a base setting at one level, written `sNN/xF`; there are 384.

The drawn base settings (f = fast, p = precise, r = reference; "outside" = how many of the five
values lie outside the ranges of R38):

| i | reference readings | k01 | k10 | prior_one | bias_prior_var | bias_drift_var | bias_ar | outside | short plan | cycle |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | yes | 0.5196 | 0.1694 | 0.5842 | 1.662 | 0.002697 | 0.8121 | 3 | f r p r p f p p p p r p | p r p f p |
| 1 | no | 0.2618 | 0.01217 | 0.09893 | 0.03284 | 0.001045 | 1.0 | 4 | f f f f f f p f p f f f | p f p f f |
| 2 | yes | 0.06187 | 0.1815 | 0.05319 | 0.2018 | 0.01831 | 1.0 | 2 | r p p f f r f f p f p r | f f r r p |
| 3 | no | 0.1213 | 0.05841 | 0.1665 | 2.766 | 0.09389 | 1.0 | 2 | f p p f p p p f f p p f | p p f p p |
| 4 | yes | 0.2943 | 0.2928 | 0.7507 | 0.01924 | 0.003631 | 1.0 | 3 | p f r f r r p f p f p r | f p r r r |
| 5 | no | 0.4071 | 0.03648 | 0.08247 | 1.481 | 0.007321 | 1.0 | 3 | p f p f p f f p f p p p | f f f f p |
| 6 | yes | 0.2227 | 0.009752 | 0.3317 | 3.801 | 0.001513 | 0.9123 | 3 | p f r f f r p f f f f f | p r p p r |
| 7 | no | 0.4396 | 0.01733 | 0.8553 | 0.9818 | 0.009168 | 0.9702 | 2 | f f p f f p f f f f f f | f f f p p |
| 8 | yes | 0.5916 | 0.02172 | 0.3556 | 0.01861 | 0.006918 | 0.8968 | 2 | p r r r f r r p f f p r | f f r p f |
| 9 | no | 0.0225 | 0.361 | 0.2283 | 0.07709 | 0.06744 | 0.8386 | 2 | f p f p f f f f f f f f | f p p f f |
| 10 | yes | 0.129 | 0.04872 | 0.1822 | 0.1251 | 0.0003386 | 1.0 | 2 | p r r p r f p r r r p p | r p r f f |
| 11 | no | 0.5276 | 0.00876 | 0.6233 | 0.1093 | 0.2559 | 1.0 | 3 | p p f p f f f f f f p p | p f f f f |
| 12 | yes | 0.4682 | 0.008534 | 0.3228 | 0.0894 | 0.1137 | 0.8411 | 3 | r r p f p p r f f f p f | r f p f f |
| 13 | no | 0.1453 | 0.2687 | 0.8495 | 0.05503 | 0.03302 | 1.0 | 3 | f f f f f f f f f p f p | p p f p f |
| 14 | yes | 0.0138 | 0.3415 | 0.2655 | 0.0692 | 0.01727 | 0.8936 | 2 | r p r f f f f p r f p r | r f p p r |
| 15 | no | 0.3338 | 0.007679 | 0.6736 | 0.09653 | 0.06016 | 0.9804 | 2 | f f p f f f f f p p p f | f f p p f |
| 16 | yes | 0.01104 | 0.006669 | 0.1758 | 0.07268 | 0.02155 | 0.966 | 3 | p f r p f r r p p r p f | f p f r r |
| 17 | no | 0.04112 | 0.2359 | 0.3517 | 0.09203 | 0.0007183 | 0.955 | 2 | p p f p f p p f p p p f | p f f f p |
| 18 | yes | 0.05897 | 0.006254 | 0.8209 | 0.01671 | 0.001811 | 0.9319 | 3 | p r p f f f r r r p f p | p r p r f |
| 19 | no | 0.008866 | 0.05397 | 0.08393 | 3.687 | 0.01761 | 1.0 | 3 | f p f p f f f p f f p f | f p f f p |
| 20 | yes | 0.01732 | 0.02779 | 0.5254 | 0.04073 | 0.1957 | 0.952 | 3 | f f f r f r p r f f f f | f f p r r |
| 21 | no | 0.01612 | 0.03398 | 0.3498 | 0.01619 | 0.01892 | 1.0 | 2 | f f f p f f f p f f f p | f p f f f |
| 22 | yes | 0.01023 | 0.3048 | 0.09971 | 0.131 | 0.0301 | 1.0 | 3 | f f f f f p p r p p p p | p r f f p |
| 23 | no | 0.371 | 0.1131 | 0.1201 | 0.04277 | 0.168 | 0.9349 | 4 | f f f p f f f f f f p p | p f p f p |
| 24 | yes | 0.2385 | 0.2738 | 0.5832 | 0.1743 | 0.001562 | 1.0 | 2 | f p p p p f p r f f p r | r p r p f |
| 25 | no | 0.02424 | 0.1577 | 0.8118 | 0.486 | 0.004172 | 0.8596 | 2 | f f p f f f p p f f f p | f p f f f |
| 26 | yes | 0.09883 | 0.009435 | 0.3194 | 0.02791 | 0.2817 | 1.0 | 3 | p f p f p r r f r f f p | r r p r f |
| 27 | no | 0.253 | 0.04633 | 0.9265 | 0.03904 | 0.0004882 | 1.0 | 4 | p p f p p f f p p p p p | f f f f p |
| 28 | yes | 0.1306 | 0.06874 | 0.429 | 0.0272 | 0.1414 | 1.0 | 2 | f p p p f f f r p f f r | f f r p r |
| 29 | no | 0.1536 | 0.3742 | 0.1358 | 0.534 | 0.0007845 | 0.9093 | 3 | f f p f p f p p p f f f | f f f f f |
| 30 | yes | 0.4745 | 0.005234 | 0.8356 | 0.06155 | 0.02006 | 1.0 | 4 | p p f p f r f r f r r r | p f p p r |
| 31 | no | 0.01229 | 0.006607 | 0.8788 | 0.08884 | 0.186 | 0.9052 | 4 | f f f f f p f p p f p f | p f f p p |
| 32 | yes | 0.008422 | 0.1198 | 0.3074 | 0.9341 | 0.1393 | 1.0 | 2 | f r r p f p r p f r f p | r p r r f |
| 33 | no | 0.2446 | 0.1633 | 0.5828 | 2.608 | 0.07287 | 1.0 | 3 | p p p f f p f p p f f f | f p f p f |
| 34 | yes | 0.0108 | 0.06699 | 0.7783 | 0.02027 | 0.008511 | 1.0 | 2 | r f r r f f p r p r r p | f f r r f |
| 35 | no | 0.05258 | 0.1564 | 0.7664 | 2.53 | 0.01254 | 0.9029 | 2 | f p p p p f p p p p f f | p f f f p |
| 36 | yes | 0.1947 | 0.1719 | 0.858 | 0.4274 | 0.04354 | 1.0 | 2 | f r p f p p p p p p f f | f p r p r |
| 37 | no | 0.4869 | 0.2391 | 0.6479 | 0.2365 | 0.004906 | 1.0 | 2 | f f f f p p f p p p f f | p f f f f |
| 38 | yes | 0.01333 | 0.1528 | 0.3695 | 3.579 | 0.146 | 0.8311 | 4 | f p f p r r r r f f f f | f p r p r |
| 39 | no | 0.4633 | 0.03482 | 0.1246 | 0.7794 | 0.009413 | 0.9451 | 2 | f p f f f f f f f f p f | f p f p f |
| 40 | yes | 0.3941 | 0.005025 | 0.3415 | 0.4429 | 0.002297 | 0.8224 | 2 | p p p p r f f r f r p f | r r f f f |
| 41 | no | 0.07564 | 0.1879 | 0.102 | 0.04164 | 0.0006699 | 1.0 | 4 | p p f p f f p p p p p f | p f f p f |
| 42 | yes | 0.02362 | 0.01007 | 0.4102 | 2.39 | 0.001265 | 0.9762 | 2 | p p p p p r f r r p f r | f r r f f |
| 43 | no | 0.203 | 0.005663 | 0.4394 | 1.31 | 0.01677 | 1.0 | 2 | p p f f p p f p f f f f | f f p p p |
| 44 | yes | 0.364 | 0.03268 | 0.861 | 0.01849 | 0.2101 | 1.0 | 4 | r f p r p r f r p r r p | f f r p f |
| 45 | no | 0.01563 | 0.07809 | 0.2422 | 0.02237 | 0.05832 | 1.0 | 2 | p f f f p f p f f p f p | f p p f f |
| 46 | yes | 0.06733 | 0.1566 | 0.5382 | 0.02118 | 0.08367 | 1.0 | 2 | p p p p p f p p f p f r | r p f r f |
| 47 | no | 0.02558 | 0.2964 | 0.7222 | 0.1675 | 0.0009589 | 0.8137 | 2 | f p f f f p p p f p f p | f p f p p |
| 48 | yes | 0.5712 | 0.1348 | 0.8317 | 3.987 | 0.292 | 1.0 | 4 | f p p p f f f r r f f p | p f r r p |
| 49 | no | 0.1103 | 0.2226 | 0.4083 | 0.05019 | 0.001399 | 1.0 | 2 | f p p f f p f p f f p f | f p p p p |
| 50 | yes | 0.1278 | 0.03697 | 0.1278 | 2.253 | 0.001451 | 0.8162 | 2 | f p f f r r p p f f f f | r p f f r |
| 51 | no | 0.0119 | 0.007284 | 0.4169 | 0.02662 | 0.04995 | 0.909 | 3 | f f f p f f p f f p p p | f f p f f |
| 52 | yes | 0.3651 | 0.008536 | 0.5875 | 1.642 | 0.006647 | 1.0 | 3 | r r f f p f p f r p p f | f r f r p |
| 53 | no | 0.02255 | 0.009535 | 0.895 | 0.2246 | 0.04496 | 0.833 | 3 | p f f f f p p f p f f p | p f f p f |
| 54 | yes | 0.1085 | 0.0437 | 0.8494 | 1.83 | 0.09442 | 0.9262 | 2 | p f p r r r f p r r f f | r r f p f |
| 55 | no | 0.01898 | 0.2298 | 0.4449 | 3.904 | 0.003545 | 0.9181 | 3 | f p f p f f f f f f p p | p p f f p |
| 56 | yes | 0.01999 | 0.007397 | 0.8304 | 0.07289 | 0.2242 | 1.0 | 4 | p p p p r p f r r f p r | p f f f r |
| 57 | no | 0.1652 | 0.3371 | 0.897 | 0.2311 | 0.1343 | 1.0 | 3 | p p p p f f f p p f f f | f f p f p |
| 58 | yes | 0.0608 | 0.01145 | 0.9179 | 0.4686 | 0.01502 | 0.9112 | 2 | f f r f f f r r p p p r | r r p p r |
| 59 | no | 0.09279 | 0.2854 | 0.6402 | 2.897 | 0.006635 | 1.0 | 2 | f f f f p p f f p f f p | p f f p p |
| 60 | yes | 0.5745 | 0.00527 | 0.8743 | 0.02528 | 0.001663 | 0.8754 | 4 | p p f r f p f p r r f p | f f f r p |
| 61 | no | 0.3158 | 0.009113 | 0.06568 | 2.724 | 0.06343 | 1.0 | 4 | p f p f p f p f f p p p | p p f f f |
| 62 | yes | 0.04399 | 0.1479 | 0.07875 | 0.5375 | 0.01126 | 1.0 | 2 | p f p f f f r p p f p f | r f p r f |
| 63 | no | 0.2419 | 0.04191 | 0.8669 | 2.192 | 0.07989 | 1.0 | 3 | p f p p p p f p f p p p | f f p p p |

## Setting

| quantity | value |
|---|---|
| base seed | 4120261222 |
| base settings | 64 |
| base settings with reference readings | 32 |
| noise levels | 0.35, 0.7, 1.4, 2.8, 5.6, 11.2 |
| sessions campaign P, per cell | 60 |
| sessions campaign E for N = 32, per selected cell | 1000 |
| sessions campaign E for N = 128, per selected cell | 600 |
| sessions campaign S, per cell | 500 |
| readings short plan | 12 |
| readings long plan | 100 |
| design digest | c5e66ef247771efb822e9e14132611ac43c23b0b1ed79dd23fcae6772efb0474 |

The digest is the SHA-256 of the levels and the drawn base settings as the runner records them
(JSON, sorted keys, no spaces). Every random stream is `stream_seed(base seed, campaign, base
setting, level, ...)`; the campaigns, sessions and filters use separate streams. One run; no
session, base setting or level is added, dropped or re-drawn after looking at a result.

## Campaigns

**P -- pilot, all 384 cells.** 60 sessions of the long plan with `discrete-32` and `discrete-128`; only
`E_32` and `E_128` are kept (mean over the readings, then over the sessions). No score is
computed. From these values alone every (cell, N) gets its roles:

* **contest**: rule side and baseline side differ;
* **behind**: the rule side is -1;
* **band**: the rule side is +1 and `E_N >= 3 N / 8` (just below the threshold).

**E -- evaluation, every (cell, N) with at least one role**, on new sessions: for `N` = 32
`discrete-32`, `optimal-128` and `optimal-96`; for `N` = 128 `discrete-128` and `optimal-512`.
The roles stay those of the pilot, whatever `E_N` the evaluation sessions show. `optimal-96` is the
arm at about equal run time: in R40 `discrete-32` took 0.0078 s and `optimal-128` 0.0103 s per
session, so about 97 particles cost what `discrete-32` costs in this implementation. It is
reported and decides nothing.

**S -- positive control, 64 cells** (base setting `i` at level `i mod 6`): the short plan with the exact
filter and the five filters of R40; per session and pair the Brier difference against the simulated
bit (`y`) and against the exact posterior (`t`).

## The positive control

`y - t` has mean zero in every cell. Per pair of R40 and cell one two-sided z-test, per pair one
over all 64 cells pooled: 260 tests, one Holm family at family-wise level 0.01. The control
**passes** if none is rejected. If it fails, every verdict is **VOID** (the verdict the rule would
have given is still reported, marked as such).

## Cluster values and test

For a role and an `N`, the value of a base setting is the mean over its cells with that role of
`rule side * difference`. It is **positive when the rule is right** there, in units of the Brier
score; in contest cells it is the Brier score saved by using the filter the rule names instead of the
one the baseline names. A base setting without such a cell does not contribute.

The test is the exact two-sided sign test over the contributing base settings (a value of exactly
zero carries no sign and is dropped).

## Predictions and decision rules

H48 to H51 form one Holm family at family-wise level 0.05. A prediction is **confirmed** if its test
is rejected by Holm, more values are positive than negative, and at least eight base settings have a
non-zero value. A test that is rejected with more *negative* values is **refuted** and in addition
reported as *rejected against the rule*: the data then say the opposite of the rule, which is more
than a missing confirmation. "Stated probability" is the registrant's probability, fixed at
registration, that the prediction will be confirmed; the Brier score of the four forecasts is
reported (a constant 0.5 scores 0.25).

| ID | Prediction | Rule | Stated probability |
|---|---|---|---|
| H48 | `N` = 32: where rule and noise baseline disagree, the rule is right in more base settings | sign test on the contest cells of `N` = 32: rejected by Holm, more positive than negative, at least 8 contributing | 0.95 |
| H49 | `N` = 128: the same | sign test on the contest cells of `N` = 128: rejected by Holm, more positive than negative, at least 8 contributing | 0.85 |
| H50 | `N` = 32: where the rule says "behind", `optimal-128` is ahead in more base settings | sign test on the behind cells of `N` = 32: rejected by Holm, more positive than negative, at least 8 contributing | 0.93 |
| H51 | `N` = 32: the rule is right just below its threshold: in the band from `3 N / 8` to `9 N / 16` `discrete-32` is ahead in more base settings | sign test on the band cells of `N` = 32: rejected by Holm, more positive than negative, at least 8 contributing | 0.15 |

What the outcomes would mean, written before the run: H48 refuted and H49 confirmed -- the claim that
the rule carries information beyond the noise level is kept for `N` = 128 and withdrawn for `N` = 32
outside the region of R38. H51 rejected against the rule -- the threshold `9 N / 16` is too high for
`N` = 32 in this region; a lower one, `3 N / 8`, would then be a candidate for a later run, not a
result of this one. H50 refuted -- the "behind" side of the rule is not shown outside the region of R38.

Reported without a prediction: every per-cell figure of P, E and S; for every test the share of
positive values with its Clopper-Pearson interval, the median with its order-statistic interval, the
mean and the t-test over base settings; the roles not tested (`behind` and `band` for `N` = 128);
the three roles of `N` = 32 at about equal run time (`optimal-96`); the difference by slices of
`E_N / N` from `3 / 8` upwards, where every cell of the design is evaluated; the gain of the rule
over the baseline in Brier units and relative to the score, per contest cell and per cell of the
whole grid; how often the rule side would change between pilot and evaluation `E_N`; run times;
the Brier score of the four stated probabilities.

## What was seen before registration, and what was not

Not seen: any output of any filter on any of the 64 base settings above; they were printed
(parameters and plans only) to write the table.

Seen:

1. **R38 to R40** with their outcomes and the post hoc figures under *Why this run*.
2. **`--replay-r40`**: the functions of this runner, fed with the random streams of R40, reproduce five
   stored figures of its cell `s12/x2.8` bit for bit (already public).
3. **A structure-only run** on the pilot base settings (seed 900041) with 20 to 40 sessions per cell:
   completeness, finiteness, run time, the number of selected cells and of contributing base
   settings (which depend on `E_N` alone); no difference, p-value or verdict was printed. On the pilot base
   settings 53, 53, 25 and 27 contribute to H48 to H51, and 350 (cell, N) are selected. The run time
   projected to about three hours for the session counts first written down (P 200, E 2000 and
   1000), which were lowered to those above before the draft was committed.
4. **The exploration** (`docs/HYBRID_CONTEST_EXPLORATION.json`, run at `b85f36a`): the draft runner on
   the 64 pilot base settings (seed 900041) with P 30, E 250 and 150, S 125 sessions. These were the
   first scores of this design that were looked at, and they set the stated probabilities.

## What the exploration showed (pilot base settings, not the registered ones)

* **Control**: passed; the largest of the 260 `|z|` is 2.72.
* **H48** (`N` = 32, contest): 46 of 55 base settings positive, p = 4.3e-7. This contradicts the post
  hoc reading of R40 that led to this run (3 of 8 outside the region of R38): the eight base settings
  there were too few to say so.
* **H49** (`N` = 128, contest): 45 of 56 positive, p = 5.4e-6.
* **H50** (`N` = 32, behind): 21 of 22 positive, p = 1.1e-5.
* **H51** (`N` = 32, band): 15 of 26 positive, p = 0.56: neither for nor against the rule.
* **At about equal run time** (`optimal-96` instead of `optimal-128`; 0.0117 s per session for both it
  and `discrete-32`): contest 52 of 55, behind 20 of 22, band 23 of 26 positive.
* **The projection** to the registered session counts confirms H48 to H51 in 99.3, 70.1, 99.7 and 8.8 %
  of 1000 redrawn data sets and rejects none against the rule. For H49 it is too low by its
  construction: it adds noise to pilot estimates that carry as much noise already.

**Stated probabilities.** H48 0.95 and H50 0.93: clear with a quarter of the sessions; what is left is
that the registered base settings are other draws, and for H50 that fewer of them may reach the
"behind" side. H49 0.85: clear on the pilot settings, but the differences are small (median 1.1e-4)
and the projection is lower. H51 0.15: the pilot share is 0.58, and with about 26 contributing base
settings a share of about 0.8 is needed.

## Changes since the draft

1. The stated probabilities (runner: `FORECAST`, all 0.5 in the draft; protocol: "set after the
   exploration").
2. The status paragraph, item 4 of *What was seen*, the section *What the exploration showed*, and the
   half sentence on the Brier score of the forecasts.
3. Nothing else: no rule, base setting, level, session count or campaign; the runner differs from the
   draft in `FORECAST` only (tested).


## If the run stops with an error

The results file is written only at the end, so an aborted run leaves no figure. The cause is fixed
in a new commit that is listed under *Deviations*, and the whole run is repeated with the same seed
and the same rules.

## Limits stated before the run

* The statement is about base settings drawn from one declared box, outside the region of R38, with six
  levels. How often rule and baseline disagree depends on the grid of levels.
* The sign test counts base settings. A rule can be right in more than half of them and lose on
  average, or the reverse; median and mean are reported next to the count.
* Contest cells lie near the rule's threshold or the baseline's; true differences there are small and
  some base settings get their sign by chance, which pulls the share of positive values towards one
  half. A refuted H48 can mean "no better than the noise level" or "too little to be seen with 1000
  sessions"; the interval of the share and of the median tell how much is left.
* `3 N / 8` was chosen after looking at R40. The band is a place to look, not a fitted threshold.
* Three of the four tests share `N` = 32, base settings and partly cells; Holm needs no independence.
* `optimal-96` matches the run time of this pure-Python implementation on the machine of R40, nothing
  else.
* Scoring against the simulated bit is unbiased because the bit is drawn from the model the filters
  assume. All sessions are synthetic; nothing here is a statement about an instrument.

## Deviations

No rule, seed, base setting, session count, level or line of the runner was changed.

1. **The first attempt was lost.** The registered run was first started right after the registration had
   been pushed (2026-12-22T01:33:48Z) and was still computing at 01:54:15Z. When it was looked at again, at
   05:50:34Z, the machine had been up for less than a minute and the run was gone. When it stopped is not
   known; an undisturbed run takes 56 minutes, so it was cut off well before that. The results file is written
   at the end only: there was none, the log was empty, and no figure had been seen. This is the statement of the
   one who ran it; git shows only that the registration was pushed before and the results after. As laid down
   under *If the run stops with an error*, the whole run was repeated with the same seed and the same
   rules. The cause lay outside the code, so there is no fixing commit; the repetition ran at the
   registration commit itself, from 2026-12-22T05:50:45Z to 2026-12-22T06:46:39Z.
2. **A supplement fixed after the registration and before the results existed.** While the repetition was
   computing, an independent reading of the registered code (same model family, read-only, without access to
   the run) found that a confirmed H48 or H49 says less than *What the outcomes would mean* gives it. On the
   pilot settings rule and baseline disagree almost only where the rule says "ahead" (135 of 140 cells for
   `N` = 32, 93 of 101 for `N` = 128), and in these cells the constant answer "always ahead" beats the
   baseline as well (45 of 55 base settings, p = 2.1e-6; 41 of 56, p = 6.9e-4). Beating the one cut-off frozen in R40
   is not yet information beyond the noise level. `scripts/hybrid_contest_supplement.py` therefore compares
   the rule with every noise cut-off `k * sqrt(N / 8)`, `k` = 1, 1.41, 2, 2.83, 4 and infinity ("always
   ahead"); all cells this needs were part of the design. For an `N` it holds if every one of these sign tests has p
   at most 0.025 and more positive than negative values; on the pilot settings it does for both (largest p 0.0013
   and 0.019), which was known when it was fixed. Lower cut-offs (`k` below 1) are left out, because not all of
   their cells were evaluated. Its SHA-256 and the readings below were published
   in the description of pull request 15 at 2026-12-22T05:56:39Z (GitHub's time of that update); the script itself was
   committed after the results. It is no part of the registration and
   changes no verdict.
3. **Readings fixed at the same time.** "`E_N` carries information beyond the noise level" is said for an
   `N` only if the supplement holds for it. "Refuted" without *rejected against the rule* means not shown,
   not shown to be false; this replaces "withdrawn" in *What the outcomes would mean*, which contradicted
   the *Limits*. H48 to H50 confirmed with H51 refuted, not against the rule: the rule stands, its accuracy
   between `3 N / 8` and `9 N / 16` is open.
4. **Three places where text and runner say different things**, found by the same reading; none can change a
   verdict. The runner reports *rejected against the rule* only with at least eight non-zero values, the text
   names no minimum there. "How often the rule side would change between pilot and evaluation" is counted over
   the evaluated cells only, so a change in a cell that was not selected stays unseen. "About 0.8" for the
   share H51 needs is a little high: with 26 base settings 19 positive ones (0.73) are enough if the other
   three tests are rejected, 20 (0.77) in any case.

## Outcome (appended 2026-12-22, after the run; the rules above are unchanged)

Run at the registration commit `b9b597c` in a clean worktree, 2026-12-22T05:50:45Z to 06:46:39Z (56 minutes on
four cores, 223 CPU-minutes); results committed alone in `824e18f` and pushed at 06:48:00Z. The positive control
passed: 260 tests, none rejected, largest `|z|` 2.98.

| ID | Stated | Verdict | Base settings positive / negative | p | Share (95 %) | Median (order-statistic interval) | Mean |
|---|---|---|---|---|---|---|---|
| H48 | 0.95 | CONFIRMED | 45 / 10 | 2.1e-6 | 0.82 (0.69 to 0.91) | 2.0e-4 (1.3e-4 to 3.1e-4) | 3.1e-4 |
| H49 | 0.85 | CONFIRMED | 46 / 9 | 4.3e-7 | 0.84 (0.71 to 0.92) | 8.9e-5 (5.3e-5 to 1.3e-4) | 1.2e-4 |
| H50 | 0.93 | CONFIRMED | 31 / 0 | 9.3e-10 | 1.00 (0.89 to 1.00) | 2.1e-3 (1.1e-3 to 2.6e-3) | 2.2e-3 |
| H51 | 0.15 | REFUTED, not against the rule | 18 / 12 | 0.36 | 0.60 (0.41 to 0.77) | 2.0e-4 (-8.4e-5 to 3.3e-4) | 1.8e-4 |

The stated probabilities expected 2.88 confirmations; their Brier score is 0.013 (0.092 would be expected if they
were exactly right). The t-tests over base settings, reported without a verdict, give p = 1.5e-6, 2.3e-7, 3.1e-9 and
0.046 for H48 to H51: for H51 the mean points towards the rule while the count of base settings does not settle it.

**Supplement** (deviation 2; no part of the registration). The rule beats every cut-off from the baseline of
R40 upwards, for both numbers of particles:

| Cut-off on the noise factor | `N` = 32: cells, positive / negative, p | `N` = 128: cells, positive / negative, p |
|---|---|---|
| `sqrt(N / 8)` (the baseline of R40) | 127, 45 / 10, 2.1e-6 | 98, 46 / 9, 4.3e-7 |
| 1.41 and 2 times that (the same cells) | 93, 41 / 12, 8.2e-5 | 68, 41 / 16, 0.0013 |
| 2.83 and 4 times that (the same cells) | 81, 49 / 10, 2.7e-7 | 52, 22 / 2, 3.6e-5 |
| none: always "ahead" | 79, 31 / 0, 9.3e-10 | 52, 22 / 2, 3.6e-5 |

For `N` = 128 the last two rows are the same comparison: no level of the design lies above those cut-offs. By the
reading fixed before the run ended, `E_N` carries information beyond the noise level for `N` = 32 and for
`N` = 128, on base settings outside the region of R38 and on the six levels of the design. What was compared are
cut-offs at or above `sqrt(N / 8)`; lower ones were not tested.

**Reported without a prediction.**

* Roles not tested, `N` = 128: `behind` 22 of 24 positive, p = 3.6e-5; `band` 16 of 24, p = 0.15.
* At about equal run time (`N` = 32 only; `optimal-96`, 0.0082 s per session; `discrete-32` 0.0083 s): contest 48 of 55 positive, p =
  1.3e-8; behind 29 of 31, p = 4.6e-7; band 26 of 30, p = 5.9e-5.
* Slices of `E_N / N`, base settings in which the discrete filter is ahead: `N` = 32, `3/8` to `1/2` 14 of 21, to
  `9/16` 5 of 11, to `3/4` 8 of 25, above 0 of 24; `N` = 128: 12 of 18, 5 of 8, 5 of 15, 1 of 16.
* Gain of the rule over the baseline: per contest cell 3.4e-4 (0.68 % of the score) for `N` = 32 and 1.2e-4
  (0.18 %) for `N` = 128; over the whole grid 1.1e-4 and 3.0e-5 per cell.
* Between pilot and evaluation the rule side changes in 4 of 207 (`N` = 32) and 6 of 149 (`N` = 128) evaluated
  cells; the largest relative difference of `E_N` is 0.40.

**Post hoc** (computed after the verdicts were known). In the contest cells the constant answer "ahead" is right in 47 of 55
base settings for `N` = 32 and in 42 of 55 for `N` = 128, about as often as the rule; over all cells in which the constant
and the baseline differ it is right in 30 of 64 (p = 0.71) and 38 of 64 (p = 0.17). With base settings split by reference readings, H48 has 26 of 28
positive with them and 19 of 27 without (p = 0.052). Cell by cell (Holm over the evaluated cells per `N`) 101 of 207
cells are decided for `N` = 32, four of them against the rule (`s09/x11.2`, `s24/x2.8`, `s29/x1.4`, `s57/x0.7`), and 12
of 149 for `N` = 128, none against it. Just above the threshold, from `9/16` to `3/4` of `N`, the rule is right in 17 of 25
base settings for `N` = 32 (p = 0.11) and in 10 of 15 for `N` = 128 (p = 0.30), from `3/4` upwards in 24 of 24 and 15 of 16:
the "behind" side is carried by the cells well above the threshold. The evaluated cells below `3/8` of `N` are all contest
cells; there the rule is right in 38 of 38 and 36 of 38: the contest is won well below the threshold. In the behind cells the sampled filter saves in the mean
1.6 % (`N` = 32) and 0.30 % (`N` = 128) of the score, at most 8.1 % in a single cell. The threshold with the most evaluated cells on the right side lies near 0.436 `N` for
`N` = 32 (184 of 207; `9 N / 16` has 179) and near 0.559 `N` for `N` = 128 (123 of 149; `9 N / 16` has 122): a
lower threshold is not shown to be better.
