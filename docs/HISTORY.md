# History of the research line

This repository consolidates an exploratory research line ("Atomic Information
Lab", rounds R1–R12, October 2026). Only the exactly solvable discrete core is
kept; earlier rounds are documented here for provenance. All rounds used
synthetic classical models only.

| Round | Content | Status in this repository |
|---|---|---|
| R1–R2 | Shannon entropy, binary symmetric channel, repeated reads, ideal area per bit (dimension arithmetic) | not included (no code needed) |
| R3–R7 | symmetric two-state CTMC, back-action, greedy information choice, 8-state sensor-bias filter, short exact planning | not included (bundles not audited) |
| R8 | continuous Gaussian AR(1) drift, reference slots, calibration; 15 tests | not included — Monte-Carlo line without exact oracle |
| R9 | calibrated transition rates, actions with energy, online myopic selection; 19 tests; no statistically supported advantage over a fixed reference plan | not included (same reason) |
| R10 | Brier-aligned one-step selection; exact finite-horizon oracle for an 8-state discrete model, **without** a STOP action; 17 tests | discrete oracle superseded by `planner.solve(allow_stop=False)` |
| R11 | exact Bellman recursion with STOP; best fixed sequence, greedy rule; 12 tests | core of `planner` |
| R12 | finite set of static model hypotheses, retention penalty, reference back-action variants; 12 tests | merged into `Problem` (one code path for one or several hypotheses) |
| 0.1.0 (base) | consolidation, independent oracle, fail-closed fixes (rate overflow, NaN-safe mass guard), mutation probes | this repository; tag `v0.1.0` = `84cb661` (2026-11-22) also contains R13–R33 |
| R13 (P0, part) | hard retention limit `P(x_t != x0) <= delta` (pathwise and expected, F29) | `retention.py` (in 0.1.0) |
| R13 (P0, part) | experimental identifiability: Fisher rank, exact witnesses, Cramér–Rao session counts, design search | `identifiability.py` (in 0.1.0) |
| R13 (P0, part) / R34 | continuous line revisited: linear-Gaussian analogue with an exact oracle; adaptivity worth zero there under a covariance-only loss (N-47), but not under a 0-1 decision loss (N-50); whether this bears on the R9 null result cannot be checked (R9 code not in this repository) | `gaussian.py` (unreleased) |
| R35 | cross-family review of R34 (Codex): under an expected retention limit the optimum is a mix of at most two plans, not the best single plan (N-52); the best deterministic policy is data-dependent and beats every fixed plan (the best single plan is up to 41.63 % above it; N-53, corrected in R35b); the squash finding is a checkout artefact, gate kept fail-closed with a diagnosis | `gaussian.py`, `verify_preregistration.py` (unreleased) |
| R36 | CI budget: mutation probe split into four balanced shards | `scripts/mutation_probe.py`, CI (unreleased) |
| R37 (roadmap R14/P1) | the unified hybrid the R1–R12 report listed as missing (stored bit + drifting Gaussian offset): exact mixture filter as short-sequence reference, three Rao-Blackwellised particle filters for long sequences, session-paired statistics; campaigns H1–H16 pre-registered and all confirmed (none blind); the discrete filter is more accurate by orders of magnitude (N-55), the written bit needs a fixed lag (N-59), the model check has blind spots that cost accuracy (N-60) | `hybrid.py`, `paired.py`, `scripts/hybrid_campaigns.py` (unreleased) |
| R38 | blind follow-up of the hybrid line: twelve settings drawn by rule, thirteen predictions with stated probabilities, nine confirmed and four refuted; at equal particle number the discrete filter is ahead everywhere, at comparable cost its advantage is not uniform and reverses in one setting without reference readings (N-64); a particle filter is no reference for the written bit (N-67) | `scripts/hybrid_blind.py`, `paired.ratio_of_means` (unreleased) |
| R39 | noise ladder for the hybrid line: eight new settings at five noise levels, twelve predictions with stated probabilities and thresholds fitted on the settings of R38, all confirmed; noise alone reverses the order at comparable cost in most settings (N-70); the discrete filter's own effective number of components tells the side (N-71); the definition of that number was pinned by a test only after the run (N-74) | `scripts/hybrid_ladder.py`, `paired.sign_test`, `paired.spearman` (unreleased) |
| R40 | transfer test of the self-diagnosis rule of R39: twenty new base settings (ten outside the region of R38) at six noise levels, `N` = 32 and 128, every filter scored against the simulated bit with a positive control on short plans, the base setting as the unit of inference; six predictions with stated probabilities, all confirmed (N-75); the rule beats the noise level alone narrowly and is not without exception (N-77); no bias of the scoring against the bit was detected where it can be checked, and there it costs, in the median, a factor of 6 to 20 in `z` (N-78) | `scripts/hybrid_transfer.py`, `paired.sign_flip_test`, `paired.cluster_t_test` (unreleased) |
| R41 | contest between the self-diagnosis rule and the noise level: 64 new base settings outside the region of R38, cells selected by independent pilot sessions, exact sign tests instead of sign-flip tests after a gap named by the cross-family reviews (a mean of zero does not imply symmetry); four predictions, three confirmed, one refuted (N-80 to N-82); a supplement fixed before the results existed compares the rule with the cut-offs on the noise level from that of R40 upwards; the first attempt at the run was lost to a restart, hence restartable journals for later runs | `scripts/hybrid_contest.py`, `scripts/hybrid_contest_supplement.py`, `scripts/run_journal.py`, `paired.median_interval`, `paired.share_interval` (unreleased) |
| R42 | merging against sampling: a deterministic filter with an error bound, the opponent R37 to R41 had left out, on 64 new base settings; seven predictions with stated probabilities, six confirmed, one undecided (N-85 to N-90); the merged filter replaces the particle filters for this model | `hybrid_merge.py`, `scripts/hybrid_merge_campaign.py`, chain `r42` (unreleased) |
| R43 | planning with STOP in the hybrid model, the gap named in R37: numerical dynamic programming for at most four further readings, 54 deterministic cases on two grids (N-91 to N-94); reading first and calibrating afterwards is the best order with three readings | `hybrid_plan.py`, `scripts/hybrid_planning.py` (unreleased) |
| R44 | estimating the hybrid model from its readings, the step every round before had left out: maximum likelihood with the deterministic filter, or a prior around a guess, on 64 new base settings; ten predictions with stated probabilities, eight confirmed, one undecided, one refuted (N-96 to N-100); the refuted one exposed a ridge on which both rates run away together | `hybrid_fit.py`, `scripts/hybrid_fit_campaign.py`, chain `r44` (unreleased) |
| R45 | does the estimated model fit its readings, an assumption R44 had left untested: six measures of the normal scores and a score test of every parameter not estimated, quick or with a parametric bootstrap, on 64 new base settings with right laboratories and seven kinds of wrong ones; eight of eight predictions confirmed; the quick check finds as much as the bootstrap; the confirmed pooled figure on naming the wrong parameter hid a failure for the back-action (2 of 22), whose cause, an invariance of the model, was found and repaired afterwards (N-101 to N-107) | `hybrid_check.py`, `scripts/hybrid_check_campaign.py`, `scripts/hybrid_check_supplement.py`, chain `r45` (unreleased) |
| R46 | the plan for the estimation: one fixed cycle against the best of 51 chosen with the true parameters, a cycle made for the rates and a random one, by real estimates and by what the check of R45 finds, on 64 new base settings; seven predictions with probabilities computed from two explorations after the guesses of the draft had proved too high, six confirmed, one refuted (N-108 to N-112); no planner was built because the fixed cycle left it nothing to gain | `scripts/hybrid_design_campaign.py`, chain `r46` (unreleased) |

## Source bundles (SHA-256 of the archived ZIP files)

| Round | SHA-256 |
|---|---|
| R8 | `1c3c81b5d7f66d54eed6af0e1db37603ac7e8cea8a5e2ebfaf4418cc4d08a79e` |
| R9 | `322bc70a6eb68e2f2e2735db7f57369e19f91d55d56bc0d412816d863c19ed21` |
| R10 | `c939fd7ee4494d3698042376ed57fb41650b12a389aae98f8f9a9002ca78adfe` |
| R11 | `e8891a3cbd05b6382234a884c0b0b2ad46c8b73bd992e7d262fe2bb1090b6234` |
| R12 | `02bc038f68a5b6cbbeb172fb56217378834dddb7f3b0bf79f32b30348780e532` |

The bundles carry unsigned SHA-256 manifests; all 58 entries matched their
files at the 2026-10-19 audit. A hash shows integrity, not authorship.

## What changed in the consolidation

* One model class for single-model (R10/R11) and mixture (R12) problems.
* Rates whose product with back-action overflows are rejected; previously the
  NaN posterior made both observation branches disappear and the planner
  reported only the energy cost as risk.
* Branch masses are checked with a NaN-safe comparison.
* Deterministic tie rule (tolerance 1e-12, STOP first, then catalogue order).
* Test oracle that shares no code with the package; posterior marginals are
  compared, not only values.
