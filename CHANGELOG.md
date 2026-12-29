# Changelog

All notable changes to this project are documented here. Format: Keep a
Changelog; versioning: SemVer.

## [Unreleased]

### Added -- hardening of tests and CI
- `tests/_fuzzy_libm.py`: a pytest plugin that moves every inexact result of `math.exp`, `log`, `erfc` and 18 others by at
  most one unit in the last place, as another C math library may; CI job "tests with another math library". The reason: a
  test of R42 compared recomputed p-values bit for bit, passed on the machine that had written them and failed on both CI
  platforms. With the plugin it fails everywhere.
- `tests/conftest.py`: with `AIL_NO_SKIPS=1` (set in CI) an unexpected skip fails the session, so a shallow checkout can no
  longer turn the evidence chains into a green run that checked nothing.
- `tests/conftest.py`: every test is followed by a comparison of all module constants with their values before it. The reason: two
  fixtures (R42, R44) changed session counts or lengths for all later tests of their file; the tests of R44 passed in four processes
  and failed in CI, in one. Both fixtures are repaired.
- CI: the tests must leave the working tree unchanged; a newer push to a pull request cancels the older run; workflow audit
  with zizmor; Dependabot for the SHA-pinned actions (at most two pull requests, a week after a release at the earliest).

### Fixed
- `likelihood_profile.py`: of two searches the lower value won even if it was lower by rounding alone and stuck, so the last bit of `exp` and `log` decided which
  points are flagged as not converged (N-95). `docs/PROFILE_LIKELIHOOD.json` computed again: 3 of 341 points flagged instead of 18, no other figure changed.
  Mutant M112 (112 in total).
- `HybridPlanner` accepted any positive `step`: `hybrid-plan --step 1e-9` ran into a `MemoryError`, and so could an action whose
  noise is tiny. Steps below 1/64 and grids of more than 4096 readings are now refused with a message.
- Command-line tests, `verify_preregistration.py` and `mutation_probe.py` no longer hand their standard input to child
  processes; an invalid handle there stops them on Windows (WinError 6).

### Added -- R46: which plan settles the parameters, pre-registered
- `scripts/hybrid_design_campaign.py`, `docs/HYBRID_DESIGN_PROTOCOL.md`, `docs/HYBRID_DESIGN_EXPLORATION.json`, `docs/HYBRID_DESIGN_RESULTS.json`, chain `r46`: H77 to H83, six confirmed, H81
  refuted. Findings N-108 to N-112 (FINDINGS section 21). The README recommends a fixed cycle for estimates; no library code was added.
- Tests: `tests/test_r46_runner.py`, `tests/test_r46_results.py`.

### Added -- R45: does the estimated hybrid model fit its readings, pre-registered
- `hybrid_check.py`: `check_hybrid` (six measures of the normal scores and a score test of every parameter not estimated; quick, or with `replicates` a
  parametric bootstrap that estimates anew every time) and `predictive_scores`. CLI `hybrid-check --sessions FILE`.
- `scripts/hybrid_check_campaign.py`, `docs/HYBRID_CHECK_PROTOCOL.md`, `docs/HYBRID_CHECK_EXPLORATION.json`, `docs/HYBRID_CHECK_RESULTS.json`, chain `r45`: H69 to H76,
  all confirmed. Findings N-101 to N-107 (FINDINGS section 20).
- Added after the registered run: `HybridCheck.suspects`. The largest score test had named the wrong instrument in 20 of 22 cells with a wrong back-action, because with
  estimated rates only ratios of back-actions can be seen. No p-value changed.
- Changed after the registered run: the slopes behind the score tests are derivatives carried along in the filter, no longer difference quotients. Their step was too small next to zero (figures
  differed between machines) and too large for `bias_ar` (score test off by up to 0.75). The score tests are checked against 120 digits on random models, extremes included. `quick` rejects 271 instead of 270 of the 448 wrong laboratories, and the same 4 of 192 right ones.
- `scripts/hybrid_check_supplement.py`, `docs/HYBRID_CHECK_SUPPLEMENT.json` (post hoc): the whole run once more with the corrected module gives the same eight verdicts. With 80 readings the quick
  check rejects 22 of 200 right models, the simulated one 11.
- `hybrid-check` prints a note when the quick check is used on fewer than 200 readings.
- Tests: `tests/test_r45_check.py`, `test_r45_runner.py`, `test_r45_results.py`, `test_r45_supplement.py`. Mutants M132-M148 (148 in total).
- CI: the four test jobs run in four processes. In one process the suite had outgrown the 20-minute limit on Windows.
- `scripts/mutation_probe.py --jobs N` runs several suites at a time, each on its own copy, and reports progress on stderr. With 148 mutants one CI shard had run into the 45-minute limit on one core.
  `SUITE_COST` measured again.

### Added -- R44: estimating the hybrid model from its readings, pre-registered
- `hybrid_fit.py`: `fit_hybrid` (maximum likelihood with the deterministic likelihood of `merged_filter`, or with `prior_sd` a posterior mode around
  a guess), `likelihood_interval`, `likelihood_ratio`, `wald_interval`, `session_information` and `start_information` for planning the
  number of sessions. CLI `hybrid-fit --sessions FILE` and `hybrid-sessions --plan ...`.
- `scripts/hybrid_fit_campaign.py`, `docs/HYBRID_FIT_PROTOCOL.md`, `docs/HYBRID_FIT_RESULTS.json`, chain `r44`: H59 to H68, eight confirmed, one
  undecided, one refuted. Findings N-96 to N-100 (FINDINGS section 19).
- Changed after the registered run: `at_edge` names both rates where they can grow together without bound, and the upper end of their likelihood-ratio intervals
  is then open. No estimate changed.
- Tests: `tests/test_r44_fit.py`, `test_r44_cli.py`, `test_r44_runner.py`, `test_r44_results.py`. Mutants M113-M131 (131 in total).

### Added -- R43: planning with STOP in the hybrid model
- `hybrid_plan.py`: `HybridPlanner` (best rule, value of every option, look-ahead rules, best fixed plan, evaluation of any
  rule) and `HybridBelief`, for at most four further readings; dynamic programming over merged components with a trapezoidal
  rule for the reading. CLI `hybrid-plan [--history reference=0.31,fast=1.12]`.
- `scripts/hybrid_planning.py` and `docs/HYBRID_PLANNING_RESULTS.json`: 54 deterministic cases, each on two grids. Findings
  N-91 to N-94 (FINDINGS section 17): a one-step rule cannot see the use of a calibration; with three readings the best
  order is to read first and calibrate afterwards; the two-step rule is no safe replacement for the full depth.
- Tests: `tests/test_r43_plan.py` against nested Simpson integrals over the path sum (`tests/_hybrid_plan_oracle.py`) and
  against simulated sessions; `tests/test_r43_results.py` ties the figures in the texts to the file. Mutants M106-M111.

### Added -- R42: merging against sampling (64 new base settings), pre-registered
- `docs/HYBRID_MERGE_PROTOCOL.md`, `scripts/hybrid_merge_campaign.py`, `tests/test_r42_runner.py`, exploration
  `docs/HYBRID_MERGE_EXPLORATION.json`; registration `9106a62`, results `docs/HYBRID_MERGE_RESULTS.json` alone in `1dade6b`. Control
  passed; H52 to H56 and H58 confirmed, H57 not decided (stated beforehand at 0.5).
- `merged_filter` is now the recommended filter for the hybrid model: more accurate than the largest sampled filters of R40 and R41
  by about six orders of magnitude in the squared error, and faster. Even one Gaussian per pair of bits beats them in the mean over the noise levels.
  Findings N-85 to N-90 (FINDINGS section 16).
- `scripts/verify_preregistration.py`: `--chain r42`; `--chain all` and CI include it. Tests: `tests/test_r42_results.py`, written before the run.

- `scripts/hybrid_merge_supplement.py`, `docs/HYBRID_MERGE_SUPPLEMENT.json` (post hoc): the same holds against every particle filter used since R37, up to
  4096 particles; the textbook filter does not (undecided against 1024, behind 4096). The protocol had called its opponents the best ones; corrected there.

### Added -- R42: a deterministic filter for long sessions with an error bound
- `hybrid_merge.py`: `merged_filter`, `merge_error`, `error_bound`, `component_limit`; CLI `hybrid --kind merged [--width W]`.
  `hybrid.py` is unchanged, so every stored result of R37 to R41 stays reproducible. Mutants M100-M105 (111 in total with R43).
- `tests/_hybrid_grid.py`: a point-mass filter as a second independent reference, for sessions of any length.

### Added -- R41: contest between the self-diagnosis rule and the noise level (64 new base settings)
- Pre-registered run: `docs/HYBRID_CONTEST_PROTOCOL.md`, `scripts/hybrid_contest.py`, `tests/test_r41_runner.py`, exploration
  `docs/HYBRID_CONTEST_EXPLORATION.json`; registration `b9b597c`, results `docs/HYBRID_CONTEST_RESULTS.json` alone in `824e18f`.
  Control passed; H48 to H50 confirmed, H51 refuted (not against the rule). The first attempt at the run was lost to a restart
  of the machine before it had written anything (protocol, *Deviations*).
- `scripts/hybrid_contest_supplement.py`: the rule against the cut-offs on the noise level from that of R40 upwards and against a constant "ahead";
  fixed after the registration and before the results existed; holds for `N` = 32 and 128.
- Findings N-80 to N-84 (FINDINGS section 15; "Not checked" is now section 16). H45 of R40 is not significant without the
  assumption of symmetry (exact sign test p = 0.180); its statement now rests on R41.
- `scripts/verify_preregistration.py`: `--chain r41` (base settings, session counts, forecasts, tests, and the selection of the
  evaluated cells recomputed from the pilot values); `--chain all` and CI include it.
- Tests: `tests/test_r41_results.py`.

### Added -- R41: tools for runs that must not be lost or misread
- `scripts/run_journal.py`: restartable campaigns for the next registered runs. Each finished work unit is
  appended to a journal with a checksum and forced to disk; a second call computes the missing units only and
  returns the uninterrupted result bit for bit. A journal of another run (seed, code digest, work list) is
  refused, and `progress` shows counts, never figures. `write_atomic` replaces a result file as a whole. The
  reason: the first attempt at the R41 run was lost to a restart of the machine.
- `scripts/mutation_probe.py` no longer gives a verdict without a measurement: a suite of which no test was
  executed was reported as `survives` (or as a green baseline) and is now an error, a survivor must have run
  as many tests as the baseline, and a suite that runs into its time limit is a `hang`, which never counts
  as a kill.
- `.gitattributes`: every checkout has the line ends of the Git blob, so digests of file bytes agree on
  Windows; two old test files were converted from CRLF.

### Fixed
- `paired.median_interval`: the midpoint of an even sample overflowed to infinity near the largest float.

### Added -- R41: cluster statistics that need no symmetry
- `paired.median_interval` (order-statistic interval for a median, exact coverage) and
  `paired.share_interval` (Clopper-Pearson). The module text states what `sign_flip_test` assumes:
  values with mean zero that are not symmetric about zero are rejected at the nominal 5 % level with
  probability 0.124 in an exactly computed example of twenty clusters (raised by the cross-family
  reviews; `tests/test_r41_tools.py`), while the sign test keeps its level. Mutants M96-M99 (99 in total).

### Added -- R40: transfer test of the self-diagnosis rule (twenty new base settings, scored against the simulated bit)
- Pre-registered run: `docs/HYBRID_TRANSFER_PROTOCOL.md`, `scripts/hybrid_transfer.py`,
  `tests/test_r40_runner.py` and the exploration on pilot base settings
  (`scripts/hybrid_transfer_explore.py`, `docs/HYBRID_TRANSFER_EXPLORATION.json`). Rules,
  thresholds, base settings and session counts were fixed in a draft (`c70889e`) before the
  exploration; only the stated probabilities were set after it. Twenty new base settings (ten
  inside the region of R38, ten outside), six noise levels, filters with 32 and 128 components,
  every filter scored against the simulated bit (no reference filter), the thresholds of R38/R39
  unchanged; H42-H45 are exact sign-flip tests over base settings (Holm), H46-H47 count cells;
  campaign S is a positive control of the scoring that voids every verdict if it fails.
  `--replay-r39` reproduces stored Brier scores of R39 bit for bit.
- Results `docs/HYBRID_TRANSFER_RESULTS.json`, from one run at the registration commit `73b049b` in
  a clean worktree, committed alone in `7a0dbc3`. Positive control passed (84 tests, largest `|z|`
  2.40); H42-H47 all confirmed (stated probabilities expected 4.5; Brier score 0.150, most of it
  from H46, stated at 0.10). Outcome, deviations of the reporting (found by an independent reading
  before any figure of the run existed) and post hoc figures below the frozen part of the protocol.
- Findings N-75 to N-79 (FINDINGS section 14; "Not checked" is now section 15): the rule of R39
  transfers pooled over base settings inside and outside the region of R38, for `N` = 32 and 128
  (outside alone only its "ahead" side is shown); it beats the noise level alone narrowly (p =
  0.016) and not stratum by stratum; two decided cells contradict it; the noise baseline would also
  have met the limit of H46, which passed at its minimum of three cells "behind" for `N` = 128 (post
  hoc); against the simulated bit the rule's differences are at most about 1.4 % of the Brier score,
  and on 12-reading plans the median `|z|` is 0.05 to 0.17 times that against the exact filter. A
  second reading of the texts corrected wording and one rounding (FINDINGS section 14).
- `scripts/verify_preregistration.py`: `r40_protocol_setting`, `r40_results_setting` and
  `--chain r40` (design digest recomputed; base settings, strata, levels, session counts, plan
  lengths and the cells of both campaigns); `--chain all` and CI include it.
- Tests: `tests/test_r40_results.py` (every verdict and stored block re-derived with code written
  again, base settings against the protocol, one cell of S and two filters of one cell of L
  recomputed from all sessions -- the latter exactly on Linux and in distribution elsewhere, since
  the discrete filter merges components equal as floats and its path therefore depends on the last
  bit of the readings (found by CI on Windows; FINDINGS section 14) -- provenance from git, chain
  `r40` with 24 fabricated broken histories).

### Added -- R40 tools: tests with base settings as the unit
- `paired.py`: `sign_flip_test` / `SignFlipTest` (exact two-sided randomisation test over the
  `2**k` sign patterns of up to 20 cluster values, Fisher 1935), `cluster_t_test` / `ClusterT`
  (t-test on cluster values with `k - 1` degrees of freedom, Ibragimov & Mueller 2010) and
  `student_t_two_sided` (Student tail from the regularised incomplete beta function);
  `MAX_SIGN_FLIP_CLUSTERS`; public exports.
- Tests: `tests/test_r40_tools.py` (brute-force enumeration with exact fractions, exact level,
  invariances, the Student tail against closed forms, numerical integration and tabulated
  critical values); mutants M90-M95 (95 in total).

### Added -- R39: noise ladder for the hybrid line (eight new settings, five noise levels)
- `paired.py`: `sign_test` / `SignTest` (exact two-sided binomial sign test over sessions, ties
  dropped) and `spearman` (rank correlation with average ranks); public exports.
- Pre-registered run: `docs/HYBRID_LADDER_PROTOCOL.md`, `scripts/hybrid_ladder.py` and the
  exploration on the settings of R38 (`scripts/hybrid_ladder_explore.py`,
  `docs/HYBRID_LADDER_EXPLORATION.json`) committed before the run (`1a5b211`), results
  `docs/HYBRID_LADDER_RESULTS.json` (`b671815`). Eight base settings drawn by the rule of R38
  (four with, four without reference readings), each at the noise factors 0.5, 1, 2, 4 and 8;
  campaigns L (200 readings, reference `discrete-1024`) and S (10 readings, exact reference).
  H30-H41 with stated probabilities and thresholds fitted on the settings of R38: twelve
  confirmed. The runner also offers `--replay-r38` (four stored R38 figures bit for bit),
  `--structure-only` (a dry run on pilot settings that prints no figure) and `--settings`.
- `scripts/verify_preregistration.py --chain r39` (design digest recomputed; base settings,
  levels, session counts and the cells of both campaigns, including the cells that carry the
  large filters); `--chain all` and CI include it.
- Tests: `tests/test_r39_tools.py`, `tests/test_r39_runner.py`, `tests/test_r39_results.py`,
  `tests/test_r39_ess.py`; `component_weights` in the path-enumeration oracle; mutants M85-M89
  (89 in total).
- Findings N-69 to N-74 (FINDINGS section 13): with the noise varied alone the advantage of the
  discrete filter at comparable cost shrinks at every step and is reversed at the highest level
  in six of eight base settings; at equal `N` it is never behind; the filter's own effective
  number of components tells the side of the reversal in all 40 cells for `N` = 64 and for
  `N` = 16 (threshold 9/16 of `N`, fitted on R38; ten of the 80 differences are not
  significant, and on the 70 others any threshold between 0.553 `N` and 0.629 `N` separates
  them; the noise level alone classifies 35 and 36 of the 40 cells); the reversal shows in
  Brier scores without a reference; a discrete filter of 4096 components differs from the
  reference by 4 % to 14 % of the smaller candidate error at the highest level; the sign test
  certifies the short-plan advantage in every cell.

### Changed -- R39: partial cross-family review (2026-12-09, at `978da03`)
- Protocol: section "Cross-family review of the outcome" appended below the outcome (rules
  above unchanged): NR-01, a shared reference does not preserve the sign of a difference in
  general (`D_R = D_T − 2 E[(B − A)(R − T)]`).
- `docs/R40_DESIGN_NOTES.md`: design notes for the next run (candidate, not registered).
- FINDINGS section 13 records the review (NR-01 to NR-03); N-72, the self-critique and the
  README no longer say that the reference's error cannot produce the ratios below 1 at level 8:
  the 4 % to 14 % is a distance between two approximations, not a bound, and the per-cell
  ratios are ratios against the registered reference. The noise-level baseline is labelled as
  chosen in-sample. No verdict and no stored figure changes.

### Fixed -- R39
- The effective number of components of the discrete filter -- the predictor of H34 to H37 --
  was not pinned by any test when the run was registered: two mutants of its definition survived
  the R37 suite. `tests/test_r39_ess.py` checks it against the weights of all bit paths (M88,
  M89). The filter code is unchanged; no figure changes.
- Protocol, *Deviations*: one sentence of the reporting list names figures that campaign S does
  not record (wording only; no rule affected).
- After a second reading of the texts against the results file: the smallest ratio at level 1
  is 2.8, not 2.9; statements that said more than the tests carry were corrected (FINDINGS
  section 13, *Second reading*). No verdict and no stored figure is affected.

### Added -- R38: blind follow-up of the hybrid line on twelve drawn settings
- `paired.py`: `ratio_of_means` / `MeanRatio` (factor between two means of paired positive
  quantities with a delta-method interval on the logarithm, sessions as units); public exports.
- Pre-registered blind run: `docs/HYBRID_BLIND_PROTOCOL.md` and `scripts/hybrid_blind.py`
  committed before the run (`2c4d883`), results `docs/HYBRID_BLIND_RESULTS.json` (`ae4312c`).
  Twelve settings drawn by rule from a seed fixed with the rules (eight with, four without
  reference readings); campaigns D (10 readings, exact reference), E (200 readings), F (2000
  readings), G1 and G2 (R37 setting, not blind). H17-H29 with stated probabilities: nine
  confirmed, four refuted (H17, H21, H22, H25). The runner also offers `--replay-r37` (29 stored
  R37 figures bit for bit), `--structure-only` (a dry run that prints no figure) and
  `--settings`.
- `scripts/verify_preregistration.py --chain r38` (settings digest recomputed; session counts
  and number of settings per campaign); `--chain all` and CI include it. A malformed results
  file now fails the setting check instead of raising.
- `scripts/hybrid_blind_posthoc.py`, `docs/HYBRID_BLIND_POSTHOC.json`: exploratory description
  of the refuted predictions (post hoc, not registered).
- Tests: `tests/test_r38_ratio.py`, `tests/test_r38_runner.py`, `tests/test_r38_results.py`;
  mutants M82-M84 (84 in total).
- Findings N-62 to N-68 (FINDINGS section 12): at equal `N` the discrete filter is ahead in
  every drawn setting, but at comparable cost its advantage is not uniform and is reversed in
  one setting without reference readings; likelihood estimate, pairing identity and predictive
  check hold across the region; the written bit needs a fixed lag with the discrete filter too;
  a particle filter is not a reference for the written bit (the measure of H25 depends on the
  particle number of the reference).

### Changed -- R38
- R37 note: the cross-family review listed as pending is recorded as what took place -- an
  automated Codex code review of pull request #11 at `d38da23` without findings.

### Fixed -- R38
- `tests/test_r38_results.py` hashed the results file as checked out; a Windows checkout converts
  its line endings, so the test of the post hoc provenance failed there (CI, `de45240`). It now
  hashes the committed bytes. The failure was reproduced on Linux with a CRLF checkout.

### Added -- R37: hybrid line, particle filters for long sequences, session-paired statistics (roadmap R14/P1)
- `hybrid.py`: switching linear-Gaussian model (stored bit with back-action, written bit, drifting
  sensor offset, target and reference readings). `exact_filter` (Gaussian mixture, one Kalman
  filter per bit path, up to 32 768 components = 14 target readings); `particle_filter` with
  three Rao-Blackwellised kinds: `bootstrap`, `optimal` (optimal proposal) and `discrete`
  (Fearnhead-Clifford optimal resampling; the default), adaptive resampling for the sampled
  kinds (systematic, stratified, multinomial), likelihood estimate, effective sample size,
  one-step predictive distribution values; `simulate_session`; `fixed_lag_initial`.
- `paired.py`: `paired_difference`, `paired_brier`, `mean_interval`, `holm`, `predictive_check`
  (mean, spread, lag-one dependence and most extreme value of the predictive distribution
  values), `stream_seed` (SHA-256 seed streams, the same on every platform).
- CLI `hybrid` (simulate one session and filter it; `--kind discrete|optimal|bootstrap|exact`);
  public exports.
- Pre-registered campaigns: `docs/HYBRID_PROTOCOL.md` and `scripts/hybrid_campaigns.py` committed
  before the run (`4d37fd3`), results `docs/HYBRID_RESULTS.json` (2000 / 500 / 400 sessions).
  H1-H16 all confirmed; none was blind (dry runs disclosed in the protocol). Re-run at the
  registration commit: identical numbers (`docs/HYBRID_RESULTS_AT_REGISTRATION.json`).
- `scripts/verify_preregistration.py --chain r37`; `--chain all` and CI include it.
- `scripts/hybrid_long_run.py`, `docs/HYBRID_LONG_RUN.json`: exploratory run on 2000 readings
  (post hoc, not registered).
- Tests: independent oracle `tests/_hybrid_oracle.py` (path enumeration, no Kalman recursion),
  independent simulation `tests/_hybrid_sim.py`, `tests/test_r37_hybrid.py`,
  `tests/test_r37_paired.py`, `tests/test_r37_cli.py`, `tests/test_r37_results.py`; mutants
  M57-M81 (81 in total).
- Findings N-54 to N-61 (FINDINGS section 11): the discrete filter is more accurate than both
  sampled filters by orders of magnitude; an unbiased likelihood is not a usable log-likelihood
  with few particles; pairing by session measures accuracy without a reference; the written bit
  needs a fixed lag with every filter; the predictive check has blind spots that cost accuracy.

### Changed -- R36: CI budget of the mutation probe
- One probe job needed 68.6 of its 75 minutes on 2026-11-30 (run 46461190965); the profile
  likelihood suite alone (161 s per run, 12 mutants) is about half of it. The probe now runs as
  four matrix jobs (`--shard K/N`), balanced by longest-processing-time first on measured suite
  costs (`SUITE_COST`); about 15 minutes each locally, limit 45. Tests check that the shards are
  disjoint, cover the catalogue, are balanced within 1.35x and that CI runs every shard.

### Fixed -- R35d: independent review before merge (FINDINGS §10)
- `after_readings=True` refused for the prior; documented as the ex-ante problem.
- Tie tolerance relative to the value scale (`solve_gaussian` and the retention solver were wrong
  for variances of order 1e-12); limits compared up to a few ulps; a two-plan mix reports its
  damage as `delta`.
- `verify_preregistration.py`: diagnosis distinguishes squash/rebase or an older head from a
  shallow clone.
- Tests: scale invariance, admissibility at a plan's own damage, frontier against the rational
  oracle, randomised optimum at `h = 4`, shallow-clone diagnosis.

### Fixed -- R35c: review before merge
- `solve_gaussian_retention(..., after_readings=False)`: the deterministic class assumed no data
  before the start state; with `True` an earlier innovation draws the first reading and the
  deterministic policy equals the randomised optimum. Exact cross-horizon consistency test.

### Fixed -- R35b: self-review of R35 (correction record in FINDINGS §10)
- `GaussianRetentionResult.deterministic` held the best single plan, not the best deterministic
  policy; renamed `best_single_plan`. The deterministic class is now solved exactly
  (`deterministic_value`, `deterministic_damage`, `deterministic_components`: best first reading,
  then a split on the innovation), with a rational oracle and a simulation.
- Claims corrected with exact suprema: single plan up to 52.76 % above the optimum (was "largest
  gap seen 36.6 %"), 41.63 % above the deterministic policy; the coin is worth up to 29.03 %.
  N-53 rescoped (data-dependent beats every fixed plan, not randomised plans).
- New `gaussian_retention_frontier` (the hull for every δ). Test linking the multiplier to the
  retention weight (Gaussian analogue of N-15).
- Beutler & Ross 1985 cited with DOI and scoped as the infinite-horizon analogue (also in
  `retention.py`). Mutant M56; expected verdicts of M54/M55 updated (stronger tests).

### Fixed -- R35: cross-family review of PR #8 (Codex, at `c74cc69`; findings N-52, N-53)
- P2: under the expected limit `E[(x - x0)^2] <= delta` the Gaussian line reported the best
  single plan as the optimum. New `solve_gaussian_retention` (exact over all randomised and
  data-dependent policies: lower convex hull of the plan points, at most two plans, multiplier,
  dual bound over all plans, duality gap, comparison with the best single plan and the
  unconstrained optimum); new `innovation`. `solve_gaussian` / `lookahead_plan` docstrings scope
  their retention limit to single plans. CLI `gaussian --retention-limit`: `optimal` is now the
  exact optimum, the single plan moves to `best_plan_under_limit`.
- N-53: when both hull plans share their first readings, a threshold on the standardised
  innovation realises the mix without a coin (simulation-checked, with a negative control).
- P1: reproduced as the shape of a squash (`2d1080d` is not in this repository); history kept,
  gate kept fail-closed. `verify_preregistration.py` reports the cause under `diagnosis` (also for
  a clone that lacks the registration commit); a test squashes the branch in a scratch clone.
- Mutants M53–M55; `tests/test_r35_retention_mixture.py` (rational pairwise oracle, certificate,
  shape, generative simulation, squash diagnosis).

### Added -- R34: continuous line, Kalman filter + STOP + look-ahead (roadmap R13/P0)
- `gaussian` module: linear-Gaussian analogue of the model (drifting stored value and sensor
  offset, target and reference reads, back-action on the drift); Kalman filter in Joseph form;
  `solve_gaussian` (exact Bayes-optimal plan with STOP, optional retention limit),
  `lookahead_plan` (receding horizon, depth 1 = greedy, depth 2 = two-step look-ahead),
  `reference_plan` / `fixed_plan` (R8/R9 reference-slot baseline), `best_fixed_plan`,
  `gaussian_table`. `scope = MODEL_INTERNAL_EXACT_LINEAR_GAUSSIAN` on every plan.
- Independent oracle `tests/_gaussian_oracle.py`: batch information form in rational arithmetic.
- Pre-registered grid: `docs/GAUSSIAN_PROTOCOL.md`, `scripts/gaussian_grid.py`,
  `docs/GAUSSIAN_GRID_RESULTS.json` (G1–G3, G5, G6 confirmed; G4 refuted). Findings N-47–N-49.
- CLI `gaussian --horizon H [--depth D] [--retention-limit δ]`; `reproduce --table gaussian`
  (not part of `--table all`).
- Mutants M46–M50.

### Fixed -- R34b self-review of R34 (findings N-50, N-51; correction record in FINDINGS §10)
- `gaussian_table` used the default action names and crashed for any other catalogue; it now
  takes the model's own reference and target action (`model_reference_plan`).
- `reproduce --table gaussian --max-horizon N` rejected every `N > 5` (the discrete range check ran
  first) and named the wrong range in the error.
- `GaussianState` accepted invalid states (a negative variance gave a negative loss); it now checks
  finiteness, symmetry, positive semi-definiteness and `damage >= 0` on construction.
- The documented claim that pathwise and expected retention limits coincide was false: the
  posterior damage depends on the data. New `conditional_damage`; `retention_limit` is documented
  as the expected (data-averaged) limit only (N-51).
- N-47 was stated too generally (and claimed to explain the R9 null result, which cannot be
  checked here); now scoped to its three conditions, with the counter-case N-50: under a 0-1 loss
  for the sign of `x0` adaptive stopping beats every fixed plan (`scripts/sign_adaptivity.py`,
  `docs/SIGN_ADAPTIVITY.json`).
- `scripts/verify_preregistration.py --chain r29|r33|r34|all`; CI checks every chain (a squash
  merge of a registration commit now fails CI instead of skipping a test). R33 has no C5 parser and
  says so under `not_checked`.
- CLI `gaussian` gains `--alpha` and `--retention-weight`.
- Mutants M51–M52.
- CHANGELOG: the tagged release 0.1.0 gets its own heading (tag `v0.1.0` → `84cb661`, 2026-11-22);
  `tests/test_changelog_tags.py` keeps every tag and its heading in step.

## [0.1.0] - 2026-11-22

Tag `v0.1.0` (lightweight) points at `84cb661` (merge of #7). No GitHub release and no DOI yet.
Everything below down to the consolidation base was developed after it and before the tag.

### Added -- R33: self-review, observed-data intervals, pre-registered falsification
- `likelihood_ratio_interval` / `likelihood_ratio_statistic` / `DataInterval`: likelihood-ratio
  (profile) intervals from OBSERVED outcome counts, next to the Wald interval; CLI `lr-interval
  --counts counts.json`. `pl_scope = OBSERVED_DATA_LIKELIHOOD_RATIO_WILKS_MODEL_INTERNAL`.
- Pre-registered protocol `docs/PL_FALSIFICATION_PROTOCOL.md` (committed before the run), runner
  `scripts/pl_falsification.py`, predictions `scripts/pl_predict.py` /
  `docs/PL_TRANSFER_PREDICTIONS.json`, results `docs/PL_FALSIFICATION_RESULTS.json`: LR coverage
  0.939–0.962 on the registered data; Wald misses one-sided where the profile is skewed (N-42);
  the transfer of N-37 to a second design is refuted by the registered rule (N-43).
- `scripts/pl_multistart.py` and `docs/PL_MULTISTART.json`: random multi-start benchmark against
  the profile table (N-45).
- Mutants M39–M43.
- CI: the mutation probe runs as its own job (75 min limit); with 45 mutants it outgrew the 20-minute
  limit of the test matrix, which cancelled the job.

### Fixed -- cross-family review of PR #7 (Codex, N-46)
- Observed-data KL now includes outcomes with zero count (their limit `p`); sparse counts gave a
  wrong likelihood-ratio statistic. Mutant M44.
- Nuisance starts on 0 are projected into the open domain and "no information" is decided on the
  linear scale; a zero start was frozen in log coordinates. Mutant M45 (survives by design: two
  independent defences).
- `scripts/pl_falsification.py` retries unfinished restricted fits and reports unresolved cells;
  corrected part A in `docs/PL_FALSIFICATION_RESULTS_A_CORRECTED.json` (conclusions unchanged).

### Fixed -- R33 inner optimisation (N-44)
- The lowest divergence over the starts is kept (a converged higher local minimum no longer
  replaces it); the Newton decrement ends the search only for undamped steps; a step the line
  search shortened never counts as convergence; continuation runs outwards and back inwards.
  Table figures unchanged; 18 far points now reported as not converged.

### Added -- profile likelihood for practical identifiability (R32: roadmap R29 / P1)
- `likelihood_profile` module (`profile_likelihood`, `profile_report`, `profile_statistic`,
  `ParameterProfile`, `LikelihoodInterval`): profile likelihood after Raue et al. (2009) on the
  *expected* data of N sessions (Asimov data set, Cowan et al. 2011). The per-session statistic
  `2 min KL(p* || p)` is computed once; N sessions scale it by N. Reported per parameter: the
  likelihood-ratio analogue of the Cramér–Rao count and their ratio (`profile_to_crlb`),
  `asymmetry`, the smallest N at which the 95 % interval is bounded within the scan
  (`bounded_sessions`), intervals at given N, flatness and outward monotonicity (second valleys).
  Every figure carries `pl_scope = EXPECTED_DATA_PROFILE_MODEL_INTERNAL_ONE_POINT`; the
  Cramér–Rao figures keep `sessions_scope`. Findings N-36–N-40.
- Inner optimisation: projected Fisher scoring in log coordinates with an active set for domain
  bounds and Levenberg damping, two starts per point; a non-converged point is reported and never
  closes an interval.
- CLI `profile-likelihood --design ... [--param ...] [--sessions N,...]`;
  `reproduce --table profile-likelihood` (not part of `--table all`: about six minutes) and its
  output `docs/PROFILE_LIKELIHOOD.json`.
- Mutants M34–M38 (`scripts/mutation_probe.py`).

### Added -- separate outputs and Pareto list (R31: roadmap R29-02, R29-03)
- `metrics.policy_profile` / `PolicyProfile`: Bayes risk and its three
  ingredients, mutual information `I(X0; D_T)` and `I(theta; D_T)` in bits,
  remaining entropy of the current bit, `P(x_T != x0)`, energy, priced energy,
  expected steps and the distribution of the number of readings -- each on its
  own, exact within the model, with `scope = MODEL_INTERNAL_EXACT_FOR_THIS_POLICY`.
  `value == bayes_risk + energy_cost` is checked on every call. Finding N-32.
- `identifiability.design_pareto` and `PARETO_CRITERIA`: the designs no other
  design beats on verdict, `log det`, Cramér–Rao bound and energy per session.
  Finding N-33.
- Fisher spectrum: `IdentifiabilityReport.normalised_eigenvalues` and
  `.condition_number`; `DesignScore.rank`, `.min_normalised_eigenvalue`,
  `.condition_number`, `.campaign_energy_crlb`. All appended with defaults;
  positional construction unchanged. Finding N-34.
- CLI: `solve --profile`, `designs --length N [--pareto] [--top K]`,
  `reproduce --table profile` and `--table design-pareto` (the latter is not
  part of `--table all`: 486 designs take several seconds).
- Mutants M28–M33 (`scripts/mutation_probe.py`), all killed by assertions.

### Changed
- `energy_per_session` is summed with `math.fsum` (correctly rounded, hence
  independent of the order of the readings). A precaution for the Pareto
  comparison, not a repair: no value changed for the default catalogue.
- `reproduce --table identifiability` rows gain `min_normalised_eigenvalue`
  and `condition_number`.

### Changed -- cross-family review of PR #4 @35aef81 (R30: AIL4-01..04, AIL-01..03)
- `ParameterCalibration` gains `sessions_scope` (`CRLB_UNBIASED_REGULAR_LOWER_BOUND_ONLY`):
  `crlb_rse` reached Python consumers and the results JSON without the lower-bound
  scope. Also `empirical_rse_mcse` (moment-based Monte-Carlo error of the RSE) and
  `coverage_all_low` / `coverage_all_high` (coverage over all replications, failed
  fits as miss / hit). All appended with defaults; positional construction unchanged.
  Finding N-29, N-30.
- `estimation.sd_mcse` (public). Regression fixed before release: with 2–3
  converged fits the new error estimate would have aborted the report.
- `scripts/estimator_calibration.py` writes `provenance` (git HEAD, dirty flag,
  SHA-256 of protocol, runner and estimator) into every result.

### Added -- pre-registration chain and post-hoc analysis (R30)
- `scripts/verify_preregistration.py`: checks C1–C5 of the chain protocol →
  results from git history; negative controls on fabricated histories. CI runs it
  with full history (`fetch-depth: 0`). Finding N-31.
- `scripts/estimator_posthoc.py` and `docs/ESTIMATOR_POSTHOC.json`: exact
  reproduction of every registered field, then RSE-ratio intervals, Wilson
  coverage intervals, all-replication coverage bounds and a family-wise
  coverage band -- labelled post hoc, not confirmatory. Finding N-30.
- Registered results reproduced bit-identically from the registration commit
  `1097c2d` and from `35aef81` (Python 3.13). `docs/ESTIMATOR_CALIBRATION_RESULTS.json`
  is left untouched (pinned by SHA-256 in the tests).
- Mutants M24–M27.

### Changed -- Cramér–Rao scope names its condition (cross-family R29, AIL-R29-01)
- `SESSIONS_SCOPE` is now `CRLB_UNBIASED_REGULAR_LOWER_BOUND_ONLY` (was
  `CRLB_NECESSARY_LOWER_BOUND_ONLY`): the count is a lower bound for unbiased
  regular estimators only; a biased estimator can have a smaller MSE.
  `SESSIONS_SCOPE_TEXT` says so. Token change before the first release; JSON
  keys unchanged. Finding N-25.
- `Discrimination` gains `sessions_scope` (`CHERNOFF_SUFFICIENT_KNOWN_PAIR_ONLY`)
  and `notes`, appended with defaults (positional construction unchanged):
  the sufficient Chernoff count had no machine-readable scope in the Python
  API. Finding N-26.

### Added -- estimator calibration (R29 P1)
- `estimation.py`: `sample_counts` (exact multinomial), `fit_mle` (Fisher
  scoring, interior only, fail-closed), `estimator_calibration` (bias, RSE,
  RMSE, Wald coverage with Monte-Carlo errors; failed fits counted).
- Pre-registered protocol `docs/ESTIMATOR_PROTOCOL.md`, runner
  `scripts/estimator_calibration.py`, results JSON; `scripts/chernoff_check.py`.
  Findings N-27, N-28. Mutants M19–M23.

### Changed -- session counts say "lower bound" to every consumer (cross-family R28 Q2)
- `SESSIONS_SCOPE_TEXT`: the scope of every Cramér–Rao session count in words
  (lower bound; necessary, not sufficient). `IdentifiabilityReport.notes`
  carries it whenever a count exists, `reproduce --table identifiability` rows
  now pass the report's `notes` through (new key `notes`), and
  `identify --help` states it for `--target-rse`. JSON key names unchanged.
- README/FINDINGS: the Chernoff count of `discrimination` is a sufficient
  count ("after at most 68 sessions"), not a necessary one. Finding N-24.

### Changed -- identifiability scope (cross-family R25, AIL-R25-01)
- `IdentifiabilityReport.scope` and `DesignScore.scope` (`SCOPE[verdict]`), also in
  the CLI JSON and `reproduce --table identifiability`: `GO` is a local statement
  and is never emitted without its scope. Finding N-22.

### Added -- experimental identifiability (roadmap R13/P0)
- `identifiability.py`: `Calibration` (planning model plus `prep_error`,
  `bias_prior`), `Design` (fixed sequence, optional known writes),
  `outcome_distribution`, `fisher_information` (exact forward-mode
  derivatives), `identifiability` (rank, null space, structural witnesses,
  Cramér–Rao session counts, verdict GO / NO-GO / AMBIGUOUS),
  `discrimination` (KL, Chernoff information), `design_search`.
- CLI `identify`, `reproduce --table identifiability`; findings N-16..N-21.
- Limits: local (Rothenberg) statements need interior points; full rank is
  numerical (tolerance `RANK_TOL`), witnesses exact; one parameter point.

### Added -- retention limit (roadmap R13/P0, formula F29)
- `atomic_information_lab.retention`: planning under `P(x != x0) <= delta`,
  `solve_retention(problem, delta, horizon, mode)` with two readings:
  `pathwise` (every STOP has posterior `P(x != x0 | data) <= delta`; exact DP
  with inadmissible states) and `expected` (`P(x_T != x0) <= delta`; exact
  Lagrangian breakpoint search -- the multiplier shifts the R12 retention
  weight --, mixture of at most two deterministic policies, dual bound and
  duality gap). Also: best deterministic policy under the expected limit
  (exact Pareto-front DP, `best_deterministic_retention`), best fixed
  sequence under the limit (`best_open_loop_retention`),
  `retention_profile` (value, `P(x_T != x0)`, probability of stopping above
  `delta`) for any policy, `pathwise_policy`, `lagrangian_policy`. Every
  result reports what the unconstrained optimum would have done (value,
  retention risk, probability of violating the limit). Infeasible starts and
  bad inputs fail closed (`ValueError`); a broken multiplier search raises.
- CLI: `solve --retention-limit DELTA [--retention-mode pathwise|expected]`,
  `reproduce --table retention`.
- `tests/test_retention.py`: exhaustive search over all 7 204 deterministic
  policies in rational arithmetic (`h = 3`, six cases, nine limits), lower
  convex hull for the randomised optimum, independent exact DP on the
  oracle's messages at `h = 4`; mixture, certificate, ordering, monotonicity,
  zero-limit and static-model controls, fail-closed tests, README table
  pinned to the code. Mutation probe gains M9-M13: loosened pathwise limit,
  wrong mixture weight and too coarse Pareto pruning are killed by the
  tests' assertions; multiplier ignored at STOP and a collapsed Pareto front
  are refused loudly by the solver's own guards (bracket failure,
  "infeasible") instead of returning a wrong number.

Integrates the cumulative patch of an external cross-family review
(rounds R2–R9, patch SHA-256 `f47af938…b7c01a4`). Scope is unchanged:
**synthetic classical two-state models only, no worst-case guarantee, no
hardware evidence.** Cross-checks were run on Windows (CPython 3.12/3.13)
locally; hosted CI on this change is still open.

### Added
- `atomic_information_lab.audit.self_audit` and `solve --self-audit`:
  internal consistency checks (Bellman value vs. explicit policy evaluation,
  cost decomposition, dominance over fixed plans, horizon monotonicity).
  Output is marked `independent_oracle: false`; this is not an independent
  verification. `--self-audit --forced` is rejected with exit code 2.
- `atomic_information_lab.robustness.policy_transfer_report`: evaluates a
  frozen nominal policy under each supplied candidate model and reports the
  signed regret against that model's own optimum. Valid only for the supplied
  finite candidate grid; no statement about models outside it.
- `scripts/research_gate.py` (seeded sweep against the independent oracle,
  horizon ≤ 3, absolute tolerance 3e-11) and `scripts/near_tie_gate.py`
  (decision regret near the 1e-12 tie threshold).
- Tests comparing policy-transfer values with the independent rational oracle
  (`tests/_oracle.py`, no import of the package) at horizon 2 and at horizon 3
  (eight seeded cases, seed 2026102009, tolerance 3e-11). The oracle shares
  the model specification and evaluates the package's nominal policy, so it
  confirms the evaluation and the true optimum independently, not the
  specification itself.

- Policy cross-evaluation (`tests/test_policy_cross_evaluation.py`): the
  package's decision rule is replayed inside the independent oracle and
  scored there, against the oracle optimum (exact, `h ≤ 3`; float, `h = 4`)
  and the brute-force minimum over all policies (`h ≤ 3`), with and without
  STOP, on all 13 oracle cases. Before, the tests compared values only and
  scored the package policy with the package itself. Negative controls:
  never-stop, greedy, and a single wrong decision at depth 2.
- `scripts/research_gate.py`: an action name the oracle does not know now
  raises `ArithmeticError` (verdict fail, exit 2) instead of escaping as
  `StopIteration`.
- `scripts/research_gate.py` measures policy optimality as well
  (`policy_comparisons`, `max_abs_policy_gap`) and reports the claim scope
  machine-readably under `claims`: value agreement and policy optimality
  `measured`, specification independence `not_measured`, physical validity
  `not_claimed`. Schema bumped to `ail-independent-oracle-sweep-r4-v2`;
  `certify(policy_fn=...)` takes a mutant for negative controls. A wrong
  policy with correct values (`solve_fn` untouched) makes the gate fail.
- Metamorphic tests (`tests/test_metamorphic.py`), oracle-free, each with a
  control: reading flip, bit relabelling, hypothesis and action permutation,
  split into identical copies, `λ·E` rescaling, monotonicity in `λ`,
  dominated and cheaper action copies.
- Simulation of the generative story (`tests/_simulator.py`,
  `tests/test_generative_simulation.py`): Gillespie Monte Carlo from the
  verbal model, no shared code, compared per reading pattern by binomial
  z-scores; four cases, power controls (swapped rates, reading before the
  evolution, quadrupled bias flip) far above the threshold. It is the first
  check that sees rates swapped consistently everywhere.
- `scripts/mutation_probe.py` (CI step on ubuntu/3.13) and
  `tests/test_mutation_probe.py` (anchor drift guard): eight mutants on a copy
  of `src/`, verdicts classified as `relation`/`guard`/`survives` and
  compared with the expected ones; green baseline and import-path check
  first. Replaces ad-hoc probes in the working tree.
- `oracle_independence(module, allowed=...)`: the allowlist is a parameter
  (default unchanged), so the simulator is checked with the same rule plus
  `random`.
- Belief input contract tests (`tests/test_belief_contract.py`): 20 000
  seeded and several adversarial float-normalised beliefs per size (8, 16,
  32 states) are accepted, both with built-in floats (compensated `sum()`)
  and with plain-loop normalisation of float-subclass entries (the path
  NumPy scalars take); worst deviation `1e-15` at 32 states, bound
  `2·n·2⁻⁵³` (≥ 140× below 1e-12); boundary `5e-13`/`9e-13` accepted, `2e-12` rejected;
  no renormalisation; `±inf`, NaN and `bool` rejected; `-0.0` equals `0.0`;
  posteriors over full planning trees keep the same margin.

### Corrected (within this unreleased change)
- An earlier draft of this entry said six mutants were killed by the
  metamorphic relations. One of them (bias frozen when `x = 1`) produced a
  non-stochastic kernel and was caught by the fail-closed mass guard, not by
  a relation; it is replaced by a stochastic mutant, and the probe now
  reports which mechanism caught each mutant. The quoted 1e-12 margin
  ("about 3000×") was measured with compensated summation only; the
  realistic plain-summation margin is about 1000×.

### Changed
- `validate_belief` documents its contract (reject, never renormalise) and
  the rounding margin; hypothesis weights now use the same `_SUM_TOL`
  constant as beliefs (same value 1e-12, same NaN-safe comparison).
- **Breaking for callers passing their own beliefs:** probability-mass
  tolerance tightened from 1e-9 to 1e-12 (`validate_belief`, outcome masses in
  `branches`). Beliefs that sum to one only within 1e-9 are now rejected.
- `scripts/research_gate.py`: `oracle_independent_of_package` was a constant
  `True`; it is now measured on the oracle module actually used (imports
  only from an allowlist — also inside functions —, no dynamic-import names,
  package name in no non-docstring string, no package object bound in the
  loaded module). A dependent oracle makes `certify` raise and the CLI print
  `verdict: fail` with exit code 2. The output of a passing run is unchanged
  (stdout SHA-256 identical before/after for the default run and for
  `--horizon 3 --cases 4`). A run-time-assembled import inside a function is
  out of reach of this check.

### Fixed
- A NaN or ±inf option in a Bellman minimum now raises `ArithmeticError`
  (before: a NaN alternative was ignored, a NaN first option was returned as
  the minimum, and a -inf alternative won).
- Overflowing action costs and non-finite terminal risks, recursion values,
  policy evaluations and open-loop values fail closed with `ArithmeticError`
  instead of losing silently against STOP.
- Test-only: the R8/R9 negative controls were inline comparisons (forged
  value vs. oracle) and stayed green when the package's `true_optimal_value`
  was off by +1e-10. They now forge the value inside the package (one field at
  a time) and require the shared check `tests/_transfer_check.py`, which the
  positive transfer tests also use, to reject exactly that field; plus a
  within-tolerance (1e-12) acceptance control and a NaN/±inf fail-closed test.
- Test-only: removing the seed of the R8/R9 case grids kept every test green
  (the oracle agrees for any grid). The grids are now pinned by SHA-256, and
  the research-gate test pins `configs_sha256` for seed 20261020 and checks
  that a different seed changes it.

- Test-only: the three CLI subprocess tests in `tests/test_r3_diagnostics.py`
  failed from a plain checkout (`No module named atomic_information_lab`)
  because, unlike `tests/test_cli.py`, they did not set `PYTHONPATH`; they
  passed only with the package installed.

### Removed
- `tests/test_ail_r2_external_replay.py` from the R9 delivery: it was a
  byte-identical copy of `tests/test_ail_hardening_v2.py` (git blob
  `cbdefc3`) and counted 18 tests twice. The suite counts 298, not 316.

### Packaging
- `MANIFEST.in`: the sdist now ships `tests/` (incl. `_oracle.py`,
  `_transfer_check.py`), `scripts/`, `docs/`, `CHANGELOG.md` and
  `CITATION.cff`. Before, its tests did not collect (7 collection errors,
  exit code 2); now pytest inside the unpacked sdist collects and passes 325
  tests (Windows, CPython 3.12). The wheel is unchanged (package modules
  only). `tests/test_packaging_manifest.py` checks the rule on every run.

## Consolidation base of 0.1.0 (R10–R12 core, never tagged on its own)

### Added
- `Problem` (one or several static model hypotheses), `Action`, `Hypothesis`,
  `Objective`.
- Exact planner with optional STOP (`solve`), forced-horizon variant,
  arbitrary-policy evaluation, greedy rule, best fixed sequence, nominal
  (misspecified) policy.
- `python -m atomic_information_lab {solve,reproduce}`.
- Independent test oracle (rational arithmetic, brute force over all
  policies), golden values, controls, fail-closed and CLI tests.

### Fixed (relative to the historic R10–R12 code)
- Overflowing `rate × back-action` is rejected instead of silently dropping
  both observation branches.
- Branch-mass check is NaN-safe.
