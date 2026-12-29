# Findings — audit of the R1–R12 research line

This file records, claim by claim, what the consolidation of the earlier research
rounds (R8–R12, 2026-10-17) found. Verdicts: **CONFIRMED**, **REFUTED**,
**PARTIAL**, **UNCHECKED**. "Independent oracle" means `tests/_oracle.py`: exact
rational arithmetic over unnormalised forward messages, transitions by
uniformisation instead of the closed form, and brute force over all policies up
to `h = 3` (7204 policies with STOP, 2187 without). It shares no code with the
audited sources.

Claim boundary: synthetic classical two-state models only. No real atomic
sensor, no quantum or laboratory evidence, no hardware calibration.

## 1. Integrity of the source bundles

| Item | Verdict | Evidence |
|---|---|---|
| SHA-256 manifests of the five bundles (R8 13, R9 9, R10 13, R11 10, R12 13 entries) | CONFIRMED | 58/58 entries match; CRC of all five archives clean |
| R11 archive digest cited in the R12 audit (`e8891a3c…`) | CONFIRMED | recomputed |
| Version chain | CONFIRMED | R9 carries `r8_core` unchanged; R10 carries R8/R9 unchanged plus `r10_*`; R11 carries the R10 oracle unchanged; R12 carries the R10 oracle and the R11 module unchanged |
| Manifests prove authorship | REFUTED (as the audit itself says, F-08) | SHA-256 manifests protect against accidental change, not against a forger; no signature |

## 2. Reproduction (Python 3.12.10)

| Item | Verdict | Evidence |
|---|---|---|
| Original test suites R8 15/15, R9 19/19, R10 17/17, R11 12/12, R12 12/12 | CONFIRMED | 75/75, exit 0 each |
| R10: forcing a measurement at `h = 1` costs `0.2595778083` vs. STOP `0.25` (F-01) | CONFIRMED | independent oracle |
| R11 table `h = 0..5` | CONFIRMED | max deviation 4.4e-16 |
| R11: greedy stop stays at `0.25` for every `h`; `h = 5` optimal `0.1418447352` vs. best fixed sequence `0.1569144984` (F-03) | CONFIRMED | independent oracle |
| R12 table and the 12 sensitivity cases | CONFIRMED | max deviation 1.1e-16 |
| R12: model averaging beats the nominal policy at `h = 4` | REFUTED for this example | rational difference exactly 0 |
| Monte-Carlo figures of R8/R9/R10 with the stored seeds | CONFIRMED | all metrics identical |
| Reported percentages 12.40 %, 9.60 %, 2.02 %; BSC 0.531004 bit and the series 0.5310/0.8624/0.9569/0.9954; 0.015936 in² = 0.10281 cm²; R8 figures; R9 confidence intervals containing 0 | CONFIRMED | recomputed |

## 3. Counter-examples and new findings

| ID | Finding | Verdict | Evidence / treatment here |
|---|---|---|---|
| N-1 | The audit calls the solvers "fail-closed". With `k01 = 1e308`, R10/R11/R12 return a wrong result silently: `rate·3.5` overflows to inf, the posterior becomes NaN, `if z > 0` drops both branches, and only the energy price is reported as risk, `(0.0336, 'precise')`. | REFUTED | this package rejects rate overflow and its mass guard is NaN-safe (tests in `test_validation.py`) |
| N-2 | Risk reduction is not information: with `bias_flip = 0.5`, `λ = 0`, the posterior of `x0` stays exactly 0.5, yet `V₁` drops to `0.2493513986`, because back-action makes the current state more predictable. | new | documented; the objective is end risk, not information gain |
| N-3 | Seeds reproduce the metrics but not the split of actions between REF0 and REF1 (R9: 6 counters, R10: 10 counters differ). The two references tie exactly (difference 0.0); rounding decides. Consistent with F-07. | new | fixed tie rule here: tolerance 1e-12, STOP first, then catalogue order |
| N-5 | The earlier "independent" oracles share code with the code they check (R11 uses `branch()`, R12 imports `matrix`). | new | the oracle here shares nothing with `src/` |
| N-6 | The 15 R11 configurations were computed only at `h = 3`; in 14 the adaptive policy equals the fixed sequence, the only gain is 1.15e-4. | new | stated as a limit of the earlier evidence |
| — | "exact for `h ≤ 5`" | PARTIAL | exact within the model, but not under the overflow of N-1 |
| — | "< 4 s per test run" | PARTIAL | R11 took 7.1 s here |
| — | R12 "negative tests NaN" | PARTIAL | a direct NaN is rejected, a NaN produced by overflow was not |
| F-06 | paired random streams ≠ equal potential outcomes | PARTIAL | consistent, not tested |
| F-01…F-05, F-07 (indirectly), F-08, F-09 | audit findings | CONFIRMED | see sections 2 and 3 |
| PR-01, PR-02 (model-internal: without a reference `V = 0.25` for all `h`), NR-02, NR-8 | earlier pattern records | CONFIRMED | |

Found in this package's own development and fixed (same class "silent NaN /
silent underflow"): the first mass guard was NaN-blind (mutation W04), and the
oracle returned `p01 = 0` for a large `q·t` (underflow of `exp`); both now
refuse. A pure value test could not see swapped `k01`/`k10` (values are
symmetric under relabelling 0↔1); a test now compares posterior marginals
against the oracle (mutation W15).

## 4. R11 follow-up (2026-10-21, same-family; cross-family review pending)

| ID | Finding | Verdict | Evidence / treatment |
|---|---|---|---|
| N-7 | Value tests do not show optimal *decisions*: the package policy was scored by the package itself. A decision rule one step short (`solve()` values unchanged) passed every value comparison against the oracle. | new | package decisions replayed and scored inside the oracle and against brute force (`test_policy_cross_evaluation.py`, gate `policy_optimality_on_grid`); mutant M8 killed |
| N-8 | A consistent transcription error (rates swapped everywhere) is invisible to all metamorphic relations and shared by any oracle written from the same equations. | new | Gillespie simulation of the verbal model (`test_generative_simulation.py`); M7 killed (z 28–82) |
| N-9 | 1e-12 belief tolerance: satisfiable by any float-normalised belief (bound `2·n·2⁻⁵³`), also without compensated `sum()` (float subclasses such as `numpy.float64` are summed plainly by CPython ≥ 3.12). | CONFIRMED | `test_belief_contract.py`, worst `1e-15` at n = 32 |
| N-10 | Three CLI subprocess tests depended on an installed package. | fixed | `PYTHONPATH` as in `test_cli.py` |
| N-11 | A claimed "6/6 mutants killed by metamorphic relations" included one mutant caught only by the mass guard. | REFUTED (own claim) | probe classifies `relation` vs `guard`; mutant replaced |

## 5. R13/P0 retention limit (2026-10-21, same-family; cross-family review pending)

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-12 | The unconstrained optimum corrupts the stored bit it is asked about: `P(x_T != x0) = 0.127` (`h = 3`) and `0.135` (`h = 4`); with a limit of 8 % it stops above the limit in 65 % of the runs. The headline risk 0.146 is therefore an optimistic figure as soon as retention matters. | new | `solve_retention(...).unconstrained_*`, README table |
| N-13 | A hard (pathwise) limit is expensive: for `delta <= 0.08` no reading is admissible (value 0.25 = STOP). | new | exhaustive search `h = 3`, independent exact DP `h = 4` |
| N-14 | Under an average (expected) limit, randomising between two policies is strictly better than every deterministic policy (e.g. 0.173 vs 0.211 at `delta = 0.08`, `h = 4`); the feasible side of the Lagrangian mixture is NOT the best deterministic policy (gap up to 0.058 in the tested grid). | new | Pareto-front DP vs exhaustive deterministic optimum |
| N-15 | The R12 retention weight is exactly the Lagrange multiplier of F29: the expected-limit optimum is the R12 planner with weight `beta + mu*`, mixed. | CONFIRMED | duality gap 0 on all tested limits |

## 6. R13/P0 experimental identifiability (2026-10-22, same-family; cross-family rounds R25–R29 folded in)

Model: the planning model plus a preparation error `prep_error` and a start
probability `bias_prior` of the sensor inversion; sessions of a fixed design,
optionally with the written bit recorded. Default parameters, `prep_error = 0.02`.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-16 | Drift and back-action are not separable: only `k·β` enters, so `(c·k, β/c)` gives the same distribution for every design. Separation needs an anchor (one back-action factor fixed). | new (NO-GO without anchor) | exact by construction; witness checked in every report; tangent lies in the Fisher null space |
| N-17 | The preparation error carries zero information unless the written bit is recorded (`x_start` uniform for every `prep_error`). | new (NO-GO without known writes) | exact rational equality, control with known writes differs |
| N-18 | Back-action is only visible as window sums between two target reads (the step generators commute). A periodic `fast, reference, precise` design cannot separate the reference from the precise back-action; a back-action factor after the last target read carries no information. | new | exact rational equality with a control that breaks it; window null space by exact elimination |
| N-19 | Without a reference read, `k01 ↔ k10` (with `x ↔ 1−x`, `b ↔ 1−b`) is a global ambiguity although the Fisher matrix is regular; this is the identifiability side of PR-01 (without a reference `V = 0.25`). | new | exact rational equality; reference read as control |
| N-20 | With anchor and known writes, the ten remaining parameters are locally identifiable from four readings per session on (none of the 54 designs of length 3, 12 of 162 of length 4). Cramér–Rao: the best 4-step design needs at least about 6.7 million sessions for 10 % on `prep_error`, the 6-step design of the table at least 374 000 (lower bounds, see N-23). Identifiable in principle, very expensive in practice. | new | exhaustive design search; CRLB checked against an exact inverse |
| N-22 | Cross-family R25 (AIL-R25-01): a bare `GO` invites a global reading. Every verdict now carries a machine-readable `scope` (`LOCAL_ONLY_GLOBAL_UNPROVEN`, `LOCAL_ONLY_GLOBAL_REFUTED_BY_WITNESS`, `NOT_LOCALLY_IDENTIFIABLE`) in the report, the design search, the CLI JSON and the reproduce table. R25's product-only counter-example is N-16. | fixed | `tests/test_r25_scope.py` (5 tests); DK-20261022T220919-6ebfe9f2a8ab 5/5 |
| N-23 | Cross-family R27 (AIL-R27-01): every session count from the Fisher information is a Cramér–Rao bound, i.e. a variance bound for unbiased estimators under regularity. It is necessary, not sufficient; `design_search` ranks designs by it. Report, design search, CLI JSON and reproduce table now carry `sessions_scope = CRLB_NECESSARY_LOWER_BOUND_ONLY`, and README/FINDINGS say "at least". Open: Monte-Carlo calibration of bias/MSE/coverage of an actual estimator, profile likelihood. | fixed (scope), open (calibration) | `tests/test_r27_sessions_scope.py` |
| N-24 | Cross-family R28 Q2: a field name read back does not prove the consumer chain. Inventory of every consumer of a session count: the CLI JSON (`identify`, `reproduce --table identifiability` and `all`) already carried `sessions_scope` at every count (now checked by walking the parsed output of a real process), but no consumer said it in words -- the CLI printed the counts under the keys `sessions_for_target` / `sessions_for_10pct` with nothing but the token, `identify --help` was silent about `--target-rse`, and the module docstring called the count "the number of sessions needed". Now the report's `notes` carry `SESSIONS_SCOPE_TEXT` ("lower bounds ... necessary, not sufficient") whenever a count exists, the reproduce rows pass `notes` through, and the help text says it. JSON keys unchanged (compatibility). | fixed (consumer text), open (key names, calibration) | `tests/test_r28_consumer_contract.py` |
| N-21 | The two R12 hypotheses are indistinguishable from one reading (both predict a uniform reading); four `precise` reads reach a Bayes error ≤ 1 % after at most 68 sessions (Chernoff upper bound on the error of the likelihood-ratio test: sufficient, not necessary; wording corrected under N-24, the count "need" read as necessary). | new | Chernoff information vs brute-force grid |
| N-25 | Cross-family R29 (AIL-R29-01): the R27 token `CRLB_NECESSARY_LOWER_BOUND_ONLY` called the count "necessary" without its condition. The Cramér–Rao bound limits the variance of *unbiased* regular estimators at one point; a biased estimator can do better there (exact: the constant estimator 1/2 has MSE 0 < p(1−p)/n at p = 1/2, and is biased elsewhere). Token now `CRLB_UNBIASED_REGULAR_LOWER_BOUND_ONLY`, text names the condition. R28 E1 (rename `sessions_for_*` to `min_sessions_*_crlb`): **not done** -- "min" would restate the universal reading this finding refutes; the keys stay, the scope travels with them. | fixed | `tests/test_r29_estimator_scope.py`; mutant M19 |
| N-26 | R28 Q2 inventory, Python API: `Discrimination.sessions_for_error` (a sufficient count) reached Python consumers with no scope at all; the CLI never prints it, so the process-level check of N-24 could not see it. Now `sessions_scope = CHERNOFF_SUFFICIENT_KNOWN_PAIR_ONLY` plus `notes`; an introspection test requires a scope on every public result type that holds a count (positive control: finds exactly the three types). | fixed | mutant M20 |
| N-27 | R28 Q2 "Chernoff direction": correct. Equal-prior Bayes error `0.5·Σ min(P,Q) ≤ 0.5·Σ P^λ Q^(1−λ)`, so `N ≥ ln(1/(2α))/C` is sufficient. Exact binomial enumeration (two cases): the bound holds at every N, the reported 47 / 162 meet α, the exact minimum is 32 / 112. README pair (68): Monte-Carlo error 0.0021 ± 0.0002 at 68, below 1 % between 40 and 50 sessions. | CONFIRMED (sufficient, ~1.4–1.6× conservative) | exact test; `scripts/chernoff_check.py`; mutant M21 |
| N-28 | R29 P1, pre-registered: at the Cramér–Rao count (373 950) the MLE reaches RSE 0.098 on `prep_error` (target 0.10), all ten parameters unbiased within MC error, Wald coverage 0.940–0.953. From count/4 on the MLE is efficient within MC error; at count/16, 0.8 % of fits fail at the boundary and `backaction:reference` is biased by +7.3 % (RSE ratio 1.13). The count is therefore a good *model-internal* planning figure for the MLE at this point -- not a sufficiency proof elsewhere or on an instrument. Profile likelihood still open. | new (P1 met) | `docs/ESTIMATOR_PROTOCOL.md` committed before `docs/ESTIMATOR_CALIBRATION_RESULTS.json`; mutants M22–M23 |
| N-29 | Cross-family R30 (AIL4-01 / AIL-01): `ParameterCalibration.crlb_rse` -- a Cramér–Rao figure -- reached Python consumers and the results JSON (written by `dataclasses.asdict`) with no `sessions_scope`; the R28 invariant held for the CLI only. Now carries `CRLB_UNBIASED_REGULAR_LOWER_BOUND_ONLY`; an introspection test requires a scope on every public type with a `crlb` field, a JSON walker on every `crlb` site in `docs/`. The registered results file keeps the gap on purpose (frozen evidence, SHA-256 pinned in the test). | fixed | `tests/test_r30_crossfamily_ail4.py`; mutant M24 |
| N-30 | Cross-family R30 (AIL4-03 / AIL-02) qualifies N-28: "efficient within MC error" was stated without the MC error of the RSE, and coverage at count/16 was over survivors. Post hoc (labelled so): from count/4 on all 30 RSE-ratio 95 % MC intervals contain 1 and no coverage leaves the family-wise band (Bonferroni, 40 cells) or the screen; at count/16, 4 of 10 exclude 1, and `prep_error` lies *below* the bound (0.951 [0.910, 0.993], bias +2.9 %) -- a concrete case of N-25. Coverage over all replications at count/16: within [0.934, 0.964]. P1 margin: 5.2 MC SE. No equivalence margin was registered; the intervals are descriptive. Found on the way: with 2–3 converged fits the new MC error would have aborted the report (fixed before release, mutant M27). | CONFIRMED with stated limits | `docs/ESTIMATOR_POSTHOC.json`; mutants M25–M27 |
| N-31 | Cross-family R30 (AIL4-04 / AIL-03): pre-registration chain, now checked rather than asserted. `scripts/verify_preregistration.py` C1–C5 pass on the real history: protocol in `1097c2d` without results; results first added in descendant `35aef81`; protocol above "Deviations" byte-identical at registration, results commit and head; runner and estimator unchanged; recorded setting = protocol setting. `identifiability.py` changed in between (scope text only), and re-running at `1097c2d` reproduces the registered JSON bit-identically. Not shown by git: wall-clock order (commit dates are self-declared; `7a5075e` and `35aef81` share one timestamp) -- needs an external anchor. Future runs carry `provenance` (HEAD, dirty flag, file digests). | CONFIRMED (content and order); wall-clock UNCHECKED | negative controls on fabricated histories |

Verification: package distribution vs explicit hidden-path enumeration
(uniformisation, not the closed form) and vs chained `Problem.branches`;
Fisher information vs central differences of the oracle; rank threshold
`1e-9` on the scale-free matrix, zero-information threshold with a measured
gap of 26 orders of magnitude; mutants M14–M27 (`scripts/mutation_probe.py`).
Limits: Rothenberg's theorem is local and needs interior points (an error of
0 is refused); a full rank is a numerical statement, a witness an exact one;
only the default action catalogue and parameter point were searched.

## 7. R31 separate outputs and Pareto list (2026-11-18, same-family; cross-family review pending)

Roadmap R29-02 and R29-03, plus the gate of the cross-family round of 2026-11-15 ("Fisher rank,
smallest eigenvalue and condition number as functions of the design"). All figures are
model-internal: default synthetic model, one parameter point, no instrument.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-32 | The value `solve` returns mixes quantities that move in opposite directions. (a) At `h = 5` the forced planner gains more information about the written bit than the optimum (`I(X0; D)` 0.418 vs 0.387 bit) and is worse on value (0.1619 vs 0.1418), retention (`P(x_T ≠ x0)` 0.199 vs 0.151) and energy (5.03 vs 3.75). (b) At `h = 2` the value-optimal fixed sequence `reference, precise` yields 0.212 bit; `fast, reference` yields 0.290 bit with half the energy and a retention risk of 0.082 instead of 0.186, at a value 0.0027 worse. (c) N-2 measured: with `bias_flip = 0.5`, `I(X0; D) = 0` (≤ 1e-14) at `h = 1..3` while the Bayes risk falls. (d) The optimum at `h = 5` stops after three readings (0.718) or uses all five (0.282), never four. Mutual information is therefore reported next to the risk and is not the objective. | new | `tests/test_r31_policy_profile.py`: exact rational oracle (optimal, forced, greedy, all 39 fixed sequences up to length 3, two-model case with other weights), hidden-path enumeration; mutants M28–M30 |
| N-33 | R29-03: a single D-optimal winner hides the trade-off. Length 5, anchored, known writes: 486 designs, 84 of full rank, 5 non-dominated. The D-optimal design `fast, precise, reference, reference, precise` has a Cramér–Rao bound of 1 517 144 sessions; `fast, fast, reference, precise, precise` has 1 364 627 (−10 %) at `log det` 0.10 instead of 4.16; the smallest bounded campaign energy belongs to `fast, reference, precise, reference, fast` (10.54 M vs 12.44 M energy units, −15 %). Length 4: 3 non-dominated of 12; the D-optimal design needs 49.5 M, `fast, reference, fast, precise` 41.1 M (−17 %). Every figure is a lower bound for unbiased regular estimators (`sessions_scope`); whether an estimator reaches it on these designs was not measured (N-28 measured one design only). | new | `tests/test_r31_design_pareto.py`: second front (sort and sweep), soundness and completeness, extreme designs are members; mutants M31–M32 |
| N-34 | Full rank is not the whole story. The condition number `λmax/λmin` of the scale-free Fisher matrix spans 763–35 242 over the 12 full-rank designs of length 4 and 147–14 337 over the 84 of length 5. The D-optimal design is never the best conditioned one (4074 vs 763; 2385 vs 147). The design with the smallest bound at length 5 has condition 168. Reports and scores now carry rank, eigenvalues and condition number; the condition number is withheld (`None`) exactly when the rank is deficient or a parameter has no information. | new | eigenvalues vs power iteration and exact rational inverse; determinant vs exact rational elimination; mutant M33 |
| N-35 | Own errors of this round, caught by measurement before release. (1) A test asserted that the best length-5 design is more than ten times better conditioned than every length-4 design; measured: 5.2 times (763 vs 147). The claim was dropped, the measured values are pinned. (2) `math.fsum` for the session energy was motivated by order-dependent rounding; measured: the built-in `sum` is already compensated on Python ≥ 3.12 and gave identical values for the default catalogue up to seven readings. The change stays as a precaution and is described as such. (3) Two further test expectations were wrong guesses (a design assumed GO was NO-GO; a prior entropy threshold) and were corrected to measured values, not the code. | negative result (process) | test history of this round |

Limits: one parameter point and the default action catalogue; the Pareto comparison is exact on
stored floats (designs whose criteria differ only by rounding are separated by that rounding); the
profile is exact for a given policy and horizon ≤ 5 only; same-family work, no cross-family round yet.

## 8. R32 profile likelihood (2026-11-21, same-family; cross-family review pending)

Roadmap R29 / P1 (Raue et al. 2009). Profiles on the expected data of N sessions; registered
calibration design `fast, reference, precise, reference, fast, precise`, known writes, fast
back-action as anchor, ten free parameters (`docs/PROFILE_LIKELIHOOD.json`). All figures are
model-internal: default synthetic model, one parameter point, no instrument.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-36 | The Cramér–Rao count of the worst parameter survives the non-local check: for `prep_error` the likelihood-ratio count is 376 115 against 373 950 (+0.6 %). Over all ten parameters the ratio profile/CRLB lies in 0.999–1.035 except the two back-action factors: `backaction:precise` 1.228 (asymmetry 0.648) and `backaction:reference` 1.075 (0.863), both flatter above the truth. | new | profile against the hidden-path oracle with a global search; local limit against the Cramér–Rao curvature (cubic term measured); mutants M34, M38 |
| N-37 | Post hoc, descriptive, not confirmatory: the two parameters with the largest profile/CRLB ratio are exactly the two with a positive MLE bias above 3 Monte-Carlo SE at count/16 in the registered run (`backaction:precise` +2.85 %, 6.2 SE; `backaction:reference` +7.32 %, 5.8 SE; RSE ratios 1.14 and 1.13), and both have asymmetry < 1 (flatter above ↔ biased upwards). The expected-data profile names the parameters that leave the local picture without a single simulation. One parameter point, one design; the size of the bias is not predicted. | new (descriptive) | `test_post_hoc_the_two_most_non_quadratic_parameters_are_the_two_biased_ones` reads both pinned JSON files |
| N-38 | Practical identifiability (Raue: 95 % interval bounded on both sides) is reached within the scan from N = 6 (`bias_prior`) to N = 15 249 (`prep_error`). Below that, most intervals are open towards 0 (to the end of the scan at 2⁻¹⁰ of the value; e.g. a perfect preparation cannot be excluded), but `backaction:precise` is open *above* until N = 1 756 (scan up to 64 × its value). At both registered counts every interval is bounded and every profile is unimodal on both sides; intervals are asymmetric, e.g. [0.01606, 0.02390] around 0.02 (-19.7 % / +19.5 %, the Wald interval would be ±19.6 %), and `backaction:reference` at 23 372: [0.246, 1.063] around 0.55 (-55 % / +93 %). | new | `bounded_sessions` checked against intervals at N−1 and N; mutant M37 |
| N-39 | Structural witnesses seen by the profile: flat (≤ 1e-31 against `FLAT_TOL` 1e-12) for the drift/back-action scale and the hidden preparation error; the label swap is a second exact zero (`π = 3e-32` at `k01 = 0.045`) and the side is flagged non-monotone. A connected interval alone would hide it. | CONFIRMED (consistent with N-16, N-17, N-19) | `tests/test_r32_profile_likelihood.py`; mutant M38 |
| N-40 | Own errors of this round, caught by measurement before release. (1) Fisher scoring in linear coordinates crept along the drift/back-action valley (`k → 0`, `β → ∞` with `k·β` fixed): 7 of 34 points of the `prep_error` profile hit the iteration limit (e.g. 0.1 % too high at `prep_error = 0.26`, after about 1 900 evaluations); log coordinates converge in 6–61 evaluations. (2) A nuisance parameter on its domain bound (e.g. a read error at 0.5) stalled the step halving; now a projected active set. (3) Interval end points were bisected to 1e-4 of the parameter value instead of their distance from the truth; at 10⁹ sessions the interval came out 8 % too wide -- caught by the Wald half-width test. (4) The module name `profile_likelihood` was shadowed by the exported function of the same name; renamed to `likelihood_profile`. (5) One of 341 grid points of the reference table (`bias_flip = 0.381`, statistic 1.21, five orders of magnitude above every interval threshold) does not converge: the read errors run to 0 and a back-action factor to infinity -- the infimum is not attained in the parameter space (R33 tried snapping such parameters onto the bound; it led into a higher valley elsewhere and was withdrawn). It is reported (`not_converged`) and enters no figure; a test pins that. R33 found more defects of the same family; see N-44. | negative result (process) | test history of this round |

Limits: expected data only (no spread over repeated experiments, Wilks' finite-N coverage not
measured -- the next step would be likelihood-ratio intervals on the sampled data of the registered
run); one parameter point and design; "bounded" means within the scan grid (64 × the truth or the
domain bound), and counts read off the grid are conservative; the inner optimisation is local (two
starts per point; one-nuisance cases checked against a global search). Same-family work.

## 9. R33 self-review and pre-registered falsification (2026-11-22, same-family)

Critical review of R32 (blind spots: Wilks' coverage never measured, N-37 post hoc with two
parameters, inner optimisation checked globally only for one nuisance parameter, convergence
tests). Hypotheses and predictions were committed before any run: `docs/PL_FALSIFICATION_PROTOCOL.md`
and `docs/PL_TRANSFER_PREDICTIONS.json` in `dbee072`, the runner in `01048a6`; results
`docs/PL_FALSIFICATION_RESULTS.json` (provenance: head `01048a6`, bound files clean).

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-41 | In-sample calibration on the registered run, before the protocol: the expected-data profile (`Delta = 1` interval midpoint and half-width, `scripts/pl_predict.py`) predicts the **direction** of the back-action bias at count/16 (+1.8 % / +4.7 % predicted, +2.9 % / +7.3 % measured, within 3 MCSE) and **not** the variance inflation (RSE ratio 1.02 predicted, 1.14 / 1.13 measured). A quantitative claim from the profile shape alone would have been false; the protocol registers it as expected to fail (B5). | negative result | `scripts/pl_predict.py` on the registered design, N = 23 372 |
| N-42 | Pre-registered, part A, on the registered data (A0: reproduced bit for bit, deviation 0.0). The 95 % likelihood-ratio interval covers 0.939–0.962 for all ten parameters at N = 23 372 and 373 950 (A1 pass). Where the profile is skewed the **Wald interval misses on one side only**: `backaction:precise` 0 below / 36 above, `backaction:reference` 0 / 45 at N = 23 372 (upper error 3.6 % and 4.5 % instead of 2.5 %, lower 0 %); the LR interval splits its misses 27 / 19 and 29 / 19 (A3 pass). The registered coverage screen was two-sided and could not see it. `prep_error` at 23 372 misses more below for both intervals (Wald 29 / 9, LR 27 / 11): the LR interval does not repair every skew. Cross-family review (Codex) found that unfinished restricted fits were counted as hits or misses; corrected re-run on the same seeds (`docs/PL_FALSIFICATION_RESULTS_A_CORRECTED.json`): 3 unresolved cells at N = 23 372, conclusions unchanged. | CONFIRMED (A0, A1, A3; also after the correction) | `docs/PL_FALSIFICATION_RESULTS.json` part A; observed-data intervals now in the package (`likelihood_ratio_interval`, CLI `lr-interval`), their statistic checked against log-likelihood differences of `fit_mle` (mutant M43) |
| N-43 | Pre-registered, part B: transfer of N-37 to the 4-step design `fast, precise, reference, precise` (never used in a Monte-Carlo run). B2 pass (at N = 30 894 both back-action factors biased upwards, +18.4 % and +18.5 %, predicted +9.4 % and +9.2 %), B3 pass (no flag at N = 417 942), B6 pass (365 against 9 failed fits). **B1 fails**: at N = 30 894 `k01` and `k10` are biased by −8.9 % and −9.1 % where +0.2 % and +0.7 % were predicted. B4 14 / 19, B5 16 / 19. By the registered decision rule N-37 is **not transferred**; the README no longer claims that the profile predicts the MLE's bias. Post hoc only, not a rescue: the failure lies in the regime the profile itself marks as practically non-identifiable (the `Delta = 1` interval of `prep_error` is open there; 36.5 % of the fits fail at the boundary; the biases are conditional on convergence). | REFUTED (as registered) | `docs/PL_FALSIFICATION_RESULTS.json` part B |
| N-46 | Cross-family review of the consolidated PR #7 (Codex, 2026-11-22), four findings, each verified before acting. (1) P1 real: KL on observed frequencies skipped outcomes with zero count, which is wrong for sparse data (30 sessions: 0.363 instead of 0.592); fixed, mutant M44. (2) P2 real: a nuisance start on 0 (default `prep_error`) was frozen in log coordinates while convergence was certified (0.128 instead of 0.105); fixed by deciding "no information" on the linear scale and projecting a 0 start onto the domain bound. These are two independent defences (the line search also projects every value into the open domain), so the single-edit mutant M45 that removes one of them survives by design -- recorded as a limit, not a kill. Own error in the first fix, caught by the pinned table row: raising every start to >= 1e-8 moved far points of `bias_prior` into a higher valley (1.159 instead of 0.673); the floor is now the bound 1e-12 and no table point is worse (full table regenerated and compared). The corrected part-A run is not affected (it uses `fit_mle` only). (3) P2 real: the falsification runner counted unfinished restricted fits as hits or misses; fixed and part A re-run, conclusions unchanged (N-42). (4) P1 not reproduced: the pre-registration verifier passes on a non-fast-forward merge of the head into `main` with full history; it fails only on a squashed history, which is the intended fail-closed outcome -- hence merge commits, never squash. Expected-data figures were unaffected by (1)–(3). | 3 fixed, 1 not reproduced | review threads on PR #7; `tests/test_r32_profile_likelihood.py` |
| N-44 | Self-review of the R32 inner optimisation, four defects, each now a regression test and a mutant: (1) of two starts the converged one was preferred even when the other was lower -- every feasible point bounds the minimum from above, so the lowest value now wins (an intermediate R33 build showed a higher local minimum, 1.29 against 0.84, on the far side of `k01`); (2) the Newton decrement counted as convergence also for damped steps; (3) a tiny step after many halvings counted as convergence (stagnation reported as an optimum); (4) a single forward continuation can stay in a higher valley -- each side is now swept outwards and back. Effect on the published table: every count, ratio, asymmetry and interval unchanged; nine far points of `k01` lower by about 5e-6 relative; 18 instead of 1 far points honestly reported as not converged (values equal to R32 within 1e-9, all at least 300 times above every interval threshold). | fixed | mutants M39–M42; `tests/test_r32_profile_likelihood.py` |
| N-45 | Multi-start benchmark (`scripts/pl_multistart.py`, `docs/PL_MULTISTART.json`), an attempt to refute the table: at 40 points (for every parameter the points at -r and +r and the outermost point of each side) the inner optimisation ran from 12 random starts each (every nuisance parameter its true value times exp(N(0, 1)), 480 runs, 879 s on one core). No start ended lower than the table by more than 1e-6 relative; the largest improvement was 3.1e-11 (rounding). | CONFIRMED (0 of 40 refuted) | `tests/test_r32_profile_likelihood.py` pins the summary and that every benchmarked value is the table's |

Limits: model-internal throughout; one parameter point; two designs; 1000 replications per cell
(Monte-Carlo error about 0.007 on a coverage); the part-B biases at N = 30 894 are over the 63.5 %
converged fits. Same-family work.

## 10. R34 continuous line: Kalman filter, STOP, look-ahead; R34b self-review (2026-11-24, same-family; cross-family review pending)

Module, oracle, tests, protocol `docs/GAUSSIAN_PROTOCOL.md` and runner `scripts/gaussian_grid.py`
were committed together in `f1eb353` before the grid was computed; results
`docs/GAUSSIAN_GRID_RESULTS.json` in `48048e2` (provenance: head `f1eb353`, clean tree).

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-47 | In the linear-Gaussian analogue with known parameters and a loss that depends on the data only through the posterior covariance, the covariance, and hence every terminal loss, does not depend on the data; the Bayes-optimal policy with STOP is an open-loop plan and the value of adaptivity is exactly 0 (Meier, Peschon & Dressler 1967; no dual effect, Bar-Shalom & Tse 1974). **Scope (corrected in R34b):** the first version said this "explains" the R9 null result and attributed the discrete model's adaptive gain to "non-Gaussian structure". Neither is supported: the R9 code is not in this repository, an online rule and a fixed plan differ by a deterministic amount in this class (G5: the fixed reference plan is >= 5 % worse at 26 / 27 points), and N-50 shows that the loss, not the dynamics, decides. | CONFIRMED within its three conditions | covariance invariance test; package optimum = rational brute force over all plans up to `h = 4`, two models, <= 1e-12; generative simulation (6000 runs, abs(z) < 4) with a negative control (offset prior off by 4x: z > 4) |
| N-48 | Look-ahead depth is not monotone. At the default point the greedy rule is optimal (0.10520) and the two-step rule is 5.1 % worse (exploratory, before registration). On the registered grid: two-step worse than greedy at 11 / 27 points (G2 confirmed, 10 excluding the default point), closer to the optimum on average (3.1 % vs 4.0 %, G3 confirmed), worst case 11.8 % (G4 **refuted**: registered bound 10 %); greedy worst case 40.6 %. | G1–G3, G5, G6 CONFIRMED; G4 REFUTED | `docs/GAUSSIAN_GRID_RESULTS.json`; the test re-runs the grid and compares every row |
| N-49 | Post hoc, descriptive only (not registered): 22 / 27 optimal plans start with a target read and place the reference read after it; where the two-step rule loses (15 points) it reads the reference first in 10 and uses the optimum's readings in a worse order in 7. The order matters because the offset drifts between readings. | post hoc | same file |
| N-50 | Counter-case to an over-general reading of N-47 (R34b, exploratory, not pre-registered; a prototype was seen first). Same dynamics, readings and energies; terminal decision "sign of `x0`", 0-1 loss. The risk of a fixed plan is `1/2 - arctan(sqrt((v0 - v)/v))/pi` (closed form, checked by simulation); the Bayes-optimal adaptive value for `h = 2` follows from the Gaussian martingale of the posterior mean. Adaptive beats the best of all fixed plans of length <= 2 at every price: 0.213575 vs 0.213756 (`lambda = 0.004`, +0.08 %), 0.230658 vs 0.231819 (0.012, +0.50 %), 0.268622 vs 0.275019 (0.036, +2.33 %); quadrature error (step halving) <= 9e-7, at least 200x below each gap. Monte Carlo of the verbal model with the Kalman filter reproduces each adaptive value (abs(z) <= 1.4; its SE 0.002 checks the value, not the gap). Control: the same problem with the variance loss has adaptive = open-loop. | CONFIRMED (exploratory) | `scripts/sign_adaptivity.py`, `docs/SIGN_ADAPTIVITY.json`; tests re-run the quadrature coarser and compare |
| N-51 | The R34 docstring and README said that pathwise and expected retention limits coincide in the Gaussian line. False: the posterior damage `E[(x - x0)^2 | D] = Var(x - x0 | D) + E[x - x0 | D]^2` depends on the data (0.037 vs 0.149 after the same two `fast` readings with data 0/0 and 2/-2); only its average is the deterministic damage (law of total expectation, checked by 20 000 simulations). Under Gaussian tails it is unbounded, so a hard pathwise limit would admit only readings carrying no information about `x - x0`. `retention_limit` is now documented as the expected limit; `conditional_damage` added. | REFUTED (own claim), corrected | `tests/test_r34_gaussian.py` |
| N-52 | Cross-family finding (Codex review of PR #8, P2). `solve_gaussian(..., retention_limit=δ)` was documented as the Bayes-optimal policy under the *expected* limit `E[(x − x0)²] ≤ δ`; it is only the best single plan. Every policy, randomised or data-dependent, induces a distribution over the reading sequences it carries out, and its value and damage are the matching averages of the plan values and damages (posterior variances do not depend on the data; a reading's drift has mean zero given everything decided before it). The optimum is the lower convex hull of the plan points at δ: one plan or a mix of two (`solve_gaussian_retention`, with multiplier, dual bound over all plans and duality gap; `gaussian_retention_frontier` gives the hull for every δ). Codex's case (default model, `h = 1`, δ = 0.01): STOP 0.25 vs ½ STOP + ½ `fast` 0.2072698413. **Exact supremum over δ** (default model, corrected in R35b): the best single plan is up to 52.76 % above the optimum for `h ≥ 2` (51.94 % for `h = 1`), a left limit at δ → 0.02, not attained. The multiplier is the retention weight that makes both hull plans optimal (Gaussian analogue of N-15). | CONFIRMED (review correct), fixed | `tests/test_r35_retention_mixture.py`: rational oracle over every plan and every pair of plans (no hull), two models, `h` ≤ 3, 10 limits each, ≤ 1e-12; dual gap ≤ 1e-10; value non-increasing and convex in δ on 41 limits; suprema pinned; mutants M53–M54 |
| N-53 | Refinement of N-47 (exploratory, not pre-registered; R35, corrected and extended in R35b). Under an expected limit the best **deterministic** policy is data-dependent: its first reading is fixed, but from then on the standardised innovation `e/√s` of a reading is a uniform draw supplied by the data (`Φ(e/√s)`), so it can mix any continuations that share the first reading. Its value is the best over first readings `a` of the lower hull of the plans starting with `a` (STOP included); it lies between the randomised optimum and the best single plan. Exact suprema over δ (default model, `h ≥ 2`): best single plan up to 41.63 % above the best deterministic policy (left limit at δ → 0.031); best deterministic policy up to 29.03 % above the randomised optimum (attained near δ = 0.01303; this is the value of an external coin before the first reading). `h = 1`: deterministic = single plan (no data before the only decision). Examples: `h = 2`, δ = 0.03: 0.120491 (mix, needs a coin) / 0.122420 (read `fast`, then stop or read `reference` by the innovation) / 0.164540 (single plan `fast`); `h = 2`, δ = 0.08: the hull plans share `reference`, deterministic = randomised = 0.115260 vs 0.116174. Against randomised open-loop plans adaptivity is still worth exactly zero. Simulation of the verbal model, 20 000 runs each: mixture split value z = −0.97, damage z = 0.66; deterministic policy at δ = 0.03 within \|z\| < 4 for value and damage; negative controls with swapped weights: damage \|z\| > 4 (−138 for the mix). | CONFIRMED (exploratory) | `tests/test_r35_retention_mixture.py`: rational oracle for the deterministic class (single plans and pairs sharing the first reading), `h` ≤ 3, two models; simulation; mutants M55–M56 |

**R34b correction record (self-review of R34, same day).** Besides N-47 (scope) and N-51:
(1) `gaussian_table` crashed for any catalogue without the default action names; (2)
`reproduce --table gaussian --max-horizon N` rejected every `N > 5` and named the wrong range;
(3) `GaussianState` accepted a negative variance (loss -1.0); (4) the README table was first typed
from rounded prototype values (7th digit off; now pinned by a test); (5) the PR text named the
wrong Python version; (6) the R34 registration chain was checked only by a test that *skips* when
the commit is missing, i.e. fail-open under a squash merge -- `verify_preregistration.py --chain
all` now runs in CI; (7) the release state was misreported as "no tag": tag `v0.1.0` exists
(`84cb661`, 2026-11-22) while the CHANGELOG said "not released" (defect A6 of the 2026-11-24
Lagebild, fixed only locally there); (8) Vitus et al. had been cited with an unverified venue
(removed). Each code defect has a regression test; mutants M51–M52 below.

New mutants M46–M50 (reference read sees the target, back-action ignored, STOP removed, Kalman
mean sign, look-ahead executes the wrong action), all killed by relations; M49 leaves every
planning figure exact and is seen only by the oracle means and the generative simulation.
M51 (the determinant check of `GaussianState` removed) and M52 (the table's reference plan
ignores the model's catalogue) reproduce defects (3) and (1) of R34b; M51 is killed by a
relation, M52 by the fail-closed guard (unknown action name), which is how the defect showed.

Limits: model-internal, synthetic, one model class with three actions; the grid varies three of
the eight parameters; `h = 6`. No statement about an instrument.

**R35 correction record (cross-family: Codex review of PR #8 at `c74cc69`).**
P2 (expected retention limit) was correct and is fixed as N-52/N-53: the single-plan result keeps
its function under its correct name (best plan under the limit); the CLI `gaussian
--retention-limit` reports the exact (possibly mixed) optimum as `optimal` and the single plan as
`best_plan_under_limit`. P1 (registration ancestry) was reproduced and needs no history change:
on the pushed branch (`f1eb353 → 48048e2 → 87523e0 → c74cc69`) and on a merge commit of it, the
shape GitHub checks out for `pull_request` (`refs/pull/N/merge`), every chain passes; the review's
commit `2d1080d` (parent `84cb661`) is not in this repository and has the shape of a squash, for
which R34 C2 and C4 fail exactly as reported. The gate is meant to fail there and stays
fail-closed; `verify_preregistration.py` now names the cause under `diagnosis` (and when the
registration commit is missing from a clone), and a test squashes the branch in a scratch clone
and checks both outcomes. Consequence kept from R34: merge with a merge commit, never squash or
rebase. Mutants M53 (mixture weights swapped) and M54 (hull keeps non-convex points) are caught
by the result's own certificate (guard); M55 (shared prefix inverted) by a relation.

**R35b correction record (self-review of R35, same day).** (1) N-52 said "largest gap seen:
36.6 %". That was a coarse grid of limits, not a measurement of the maximum; the exact supremum
is 52.76 % (ratio of a step function and a piecewise-linear function is monotone between
breakpoints, so the supremum sits at a breakpoint or its left limit; a first exact pass missed
the crossings of the per-first-reading hulls and gave 23.45 % for the coin's value, the grid gave
29.02 %, the corrected exact value is 29.03 %). (2) N-53 said a mix needs no coin "when both hull
plans share their first readings" and that "adaptivity is worth more than zero". Too narrow and
too loose at once: the best deterministic policy is data-dependent *whenever* `h ≥ 2` (not only
when the hull plans share a prefix), and adaptivity beats every fixed plan but not randomised
open-loop plans. (3) The result field `deterministic` held the best single plan, not the best
deterministic policy -- the opposite of what the same name means in the discrete line
(`RetentionResult.deterministic_value`); renamed `best_single_plan`, and the deterministic
class is now solved exactly (`deterministic_value`, `deterministic_components`). (4) Beutler &
Ross 1985 was cited as the source of the mix-of-two result; it proves it for infinite-horizon
time-average constrained Markov chains (doi:10.1016/0022-247X(85)90288-4). Here the result
follows from the linear programme over plan weights; the citation is now marked as the
analogue, also in `retention.py`. (5) The claim that GitHub checks out `refs/pull/N/merge` for
`pull_request` rests on community sources and our own merge-commit test; docs.github.com was not
reachable from the session. Mutant M56 (deterministic policy grouped by the last reading) is
caught by the new guard; M54 is now also killed by relations, M55 by the guard.

**R35c (review before merge, 2026-11-30).** `deterministic_value` silently assumed that no
reading was observed before the start state. For a `state` reached by earlier readings, the
innovation of the last of them can draw the first reading as well, so the deterministic policy
reaches the randomised optimum; `solve_gaussian_retention(..., after_readings=True)` makes this
explicit (default `False`, the prior). An exact test checks the step N-53 rests on: for every
first reading `a`, the hull of the plans starting with `a` (`h + 1` from the prior) equals the
price of `a` plus the optimum after `a` with `after_readings=True` (two models, five limits,
<= 1e-11). Hosted CI (Ubuntu and Windows, Python 3.12/3.13, mutation probe) green on #8 and #9
once Actions billing was restored.

**R35d (independent review before merge, 2026-11-30).** Codex could not review #9 (usage limit
reached), so a fresh reviewer that had not seen my reasoning checked `c74cc69..c0bdbaa`. It
confirmed the convex-combination argument (including `retention_weight` and data-dependent
stopping), the characterisation of the deterministic class and every documented number. It also
found, and R35d fixes, each with a regression test that fails on the old code:
(1) `after_readings=True` was accepted for the prior, where no earlier innovation exists (now
refused); the flag is documented as the *ex-ante* problem (limit and damage averaged over the data
that led to the state). (2) An absolute tie tolerance of 1e-12 made the solver wrong when all
variances are of order 1e-12 (STOP 2.5e-13 returned, optimum 1.15e-13), also in `solve_gaussian`;
ties are now relative to the value scale, checked by a scale-invariance test at `c = 1e-12, 1e-6,
1e6` (the registered grid reproduces unchanged). (3) Raw float comparison made a plan
inadmissible at its own damage written as a decimal (`0.02 * 0.55 = 0.011000000000000001`);
limits are now compared up to a few ulps. (4) A two-plan mix reported `delta + 1 ulp` as its
damage; reported as `delta`. (5) The squash diagnosis also fired for heads older than the
registration and for shallow clones; it now names those causes (this session's own clone is
shallow and its chains pass, so "shallow" alone proves nothing). (6) Wording: "41.63 % better"
read as the wrong direction; the best single plan is up to 41.63 % *above* the deterministic
policy. Not changed, stated instead: the optimality of the deterministic class (no deterministic
policy does better) rests on the proof; tests check its value against an independent rational
computation of the same characterisation and its achievability by simulation. With a limit,
the CLI key `optimal` holds a `GaussianRetentionResult`, not a `GaussianPlan` (no `sequence`).

## 11. R37 hybrid line: particle filters for long sequences, session-paired (2026-12-07, same-family; automated cross-family code review: no findings)

Roadmap R14/P1. Module `hybrid.py`, statistics `paired.py`, oracle `tests/_hybrid_oracle.py`,
simulation `tests/_hybrid_sim.py`, their tests, protocol `docs/HYBRID_PROTOCOL.md` and runner
`scripts/hybrid_campaigns.py` were committed together in `4d37fd3` before any campaign run. The
registered run happened at `ba24cec` on a clean tree (CLI, exports and mutants added in between;
all eight registered files byte-identical, `verify_preregistration.py --chain r37`); results
`docs/HYBRID_RESULTS.json` in `4a2f122`. External time anchor (GitHub activity log of the branch,
not commit dates): the branch was created with `ba24cec` at 2026-12-07T00:44:18Z, before the run
started; the results commit was pushed at 06:14:32Z. What no log can show is that no number of
the registered seed was seen before the rules were written; the protocol states it, and the
re-run at the registration commit (below) shows that the stored numbers are what the registered
code produces.

**What this registration is worth.** All sixteen predictions were confirmed, and none was blind.
The protocol lists what had been seen: pilots, and two dry runs of the runner at 8 % and 5 % of
the session counts with other seeds, in which thirteen rules held, two were narrowed before
registration (H1, H6) and one was not yet significant (H9). The registered run is a replication
with fixed rules at twelve times the size, not a test of blind hypotheses. Sixteen out of sixteen
is what such a design makes likely; it carries less weight than rules that were never tried
before their registration. Two rules had margins that turned out too coarse to see effects the
unpredicted figures show (H6, H10; see N-58, N-59).

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-54 | The unified model the R1–R12 report listed as missing has an exact filter. Stored bit `x` with back-action and written bit `x0` (discrete line), drifting sensor offset `b` (Gaussian line), target reading `x + b + noise`, reference reading `b + noise`. Given the bit path the offset is linear-Gaussian with a variance that does not depend on the path, so the posterior is a finite mixture keyed by `(x0, x, mean)`: `2^(targets + 1)` components, twice that directly after a reference reading; the limit of 32 768 is reached after 14 target readings. "Exact" therefore ends where "long" begins; beyond it this repository has only Monte Carlo estimates. | CONFIRMED (model-internal) | oracle without a Kalman recursion and without the package (every bit path, one multivariate normal per path, own matrix exponential and Cholesky): estimates, log-likelihood and predictive distribution values within 1e-9, two parameter sets, three plans; three exact limits on long sequences (known offset = four-state hidden Markov model, frozen bit, reference readings only); label swap; sessions against a simulation written from the verbal model, calibration of the exact posterior on those sessions, two wrong stories detected |
| N-55 | Among Rao-Blackwellised particle filters for this model the one that does not sample the bit is more accurate by orders of magnitude. Short plan, squared error of `P(x = 1)` against the exact filter at `N` = 16 / 64 / 256: bootstrap 3.1e-2 / 2.7e-3 / 4.6e-4, optimal proposal 4.0e-3 / 1.3e-3 / 4.1e-4, discrete (Fearnhead-Clifford) 8.5e-7 / 2.9e-11 / 0. Paired differences optimal − discrete +4.0e-3, +1.3e-3, +4.1e-4 and bootstrap − optimal +2.7e-2 at `N` = 16 (H1, Holm, largest p = 0.022). On 200 readings at comparable run time: discrete-64 2.8e-6 against the reference, optimal-256 2.3e-4, bootstrap-256 2.6e-4. Convergence factors per fourfold `N`: 11.5, 5.8 (bootstrap), 3.1, 3.2 (optimal); bound 2.5 (H2); no interval on the factors was registered, so "3.1 instead of 4" is not a tested statement. Not predicted: the proposal effect is +1.4e-3 at `N` = 64 (p = 0.049, unadjusted) and not measurable at `N` = 256 (+4.6e-5 ± 1.9e-4). Scope: one model, one parameter set, a two-valued hidden bit -- the case the discrete filter was designed for. | H1, H2, H7 CONFIRMED | `docs/HYBRID_RESULTS.json`, campaigns A and B; the test recomputes the `N` = 16 cells of campaign A from all 2000 sessions |
| N-56 | The likelihood estimate of every filter is unbiased on the short plan (H3: mean ratio to the exact likelihood within 1.2 standard errors of 1 in nine cells; also tested with 8 particles and three resampling schemes). Not predicted, and the practical limit of that property: on 200 readings the log-likelihood lies below the reference by 18.4 ± 12.8 (mean ± standard deviation over sessions) for bootstrap-16, 1.9 ± 2.7 for bootstrap-64, 0.36 ± 0.90 for bootstrap-256, 0.11 ± 0.47 for optimal-256 and 0.0012 ± 0.067 for discrete-64; on 2000 readings (exploratory) bootstrap-256 lies 2.5 ± 2.7 below and discrete-64 0.001 ± 0.18 above. An unbiased likelihood does not give a usable log-likelihood when its relative variance is large. | H3 CONFIRMED; the log-likelihood figures are descriptive | same file, `cells.*.loglik_error_*`; `docs/HYBRID_LONG_RUN.json` |
| N-57 | Pairing by session measures accuracy without a reference. For a binary `X`, exact posterior probability `p` and filter output `q`: `E[(X − q)² \| data] = p(1 − p) + (p − q)²`, so the Brier difference of two filters on the same sessions estimates the difference of their squared errors against the exact posterior. Against the exact filter the per-session identity gap is within 1.75 standard errors of zero in nine cells (H4). On 200 readings the Brier differences +0.0187 (bootstrap-16 − optimal-16) and +0.0035 (optimal-16 − discrete-16) are both Holm-significant (H7) and agree with the differences of squared errors against the reference, +0.0195 and +0.0035 (H8: gaps −2.16 and +0.42 standard errors, limit 3.5). The −2.16 is the largest standardised deviation of the run among the "within 3.5" rules (two tests in H8; unadjusted p = 0.03); the reference there is itself a particle filter. | H4, H7, H8 CONFIRMED | same file; `tests/test_r37_paired.py` checks the identity against the exact filter independently |
| N-58 | The sampled filters do not degenerate in the current bit: effective sample size in the last quarter over the first quarter 0.986 to 1.007 (H5), and no filter with `N` ≥ 64 gets worse along 200 readings by the registered margin (H6: Brier, quarter 4 minus quarter 2, upper interval ends 0.0051 to 0.0065 < 0.01). Two qualifications from the unpredicted figures. (1) The differences are +0.002 to +0.003 in every cell including discrete-256, i.e. common to all filters and a property of the 500 sessions; a margin of 0.01 on a Brier score cannot resolve filter errors of order 1e-4 or below. (2) Against the reference the error of the discrete filter does grow from the first to the last quarter (`N` = 16 / 64 / 256: 7.2e-6 to 1.0e-4, 1.1e-7 to 2.3e-6, 1.2e-9 to 8.8e-8); part of that is the start, where the filter is exact until the mixture exceeds `N`. For the discrete filter the effective sample size is 2 to 6 by construction and is not a quality measure. | H5, H6 CONFIRMED; H6's margin too coarse for the discrete filter | same file, campaign B |
| N-59 | The estimate of the written bit taken from the particle ancestry degenerates, and a fixed lag repairs it. After 200 readings it is exactly 0 or 1 in 92 / 90 / 74 % of the sessions (bootstrap, `N` = 16 / 64 / 256) and 83 / 54 / 22 % (optimal); freezing the estimate after 16 readings lowers the Brier score by 0.070 (bootstrap-64) and 0.025 (optimal-64), both Holm-significant (H9), while the reference's own probability moves by 0.00033 on average after reading 16 (H11). For discrete-64 the difference is +0.0008 [−0.0005, +0.0020], inside ±0.005 (H10). **H10 must not be read as immunity:** its margin was coarse. Against the reference the frozen estimate is closer for the discrete filter too (`N` = 64: 4.9e-4 against 4.1e-7; `N` = 16: 8.0e-3 against 7.1e-5, 36 % collapsed), and after 2000 readings (exploratory) 35 % of the discrete-64 sessions have collapsed. Consequence: report the written bit with `fixed_lag_initial` for every filter; the CLI prints both. | H9, H10, H11 CONFIRMED; H10 holds only at this length and margin | same file; `docs/HYBRID_LONG_RUN.json` |
| N-60 | A model check from the readings alone has a level, power, and blind spots that cost accuracy. `predictive_check` (mean, spread and lag-one dependence of the normal scores of the predictive distribution values, plus the most extreme single value; Bonferroni) at level 0.05, 400 sessions of 200 readings per scenario, filter always with the default model: rejection 3.0 / 3.5 / 3.25 % under the model (discrete-64, optimal-256, bootstrap-256; H12), 100 % with ten times the offset drift, 98.5 % with twice the noise variance, 90.75 % after an offset jump of 1.5 (H13) -- and 36.5 % with three times faster bit dynamics, 5.25 % after an offset jump of 0.5 (H14, predicted as weaknesses). The undetected departures are not harmless: the default filter loses +0.0044 Brier against a filter knowing the faster dynamics (+0.043 for the drift, +0.0084 for the noise; H15), and the small jump costs +0.0150 over the twenty readings after it (p = 5e-17, H16; the large jump +0.103). Not rejecting confirms nothing. | H12–H16 CONFIRMED | same file, campaign C; level and power of the check are also tested on exact filters in `tests/test_r37_paired.py` |
| N-61 | Exploratory, post hoc, not registered (written after the results above were seen; own seed 900006; 40 sessions of 2000 readings; clean tree at `3f789af`). Per block of 200 readings the squared error of the current bit against `discrete-1024` shows no significant growth for any filter: last block minus second block +1.8e-6 ± 2.4e-6 (discrete-64), +1.3e-4 ± 1.1e-4 (discrete-16), −5.4e-5 ± 4.6e-5 (optimal-256), −5.0e-5 ± 6.8e-5 (bootstrap-256). The block means of discrete-64 rise from about 1e-6 to 3e-6 over the run (second half minus blocks 2 to 5: +9.5e-7 ± 6.5e-7, p = 0.14): slow growth is neither shown nor excluded by 40 sessions. Effective sample size flat (optimal-256 188 to 191, bootstrap-256 172 to 173). The reference is calibrated over the whole run (Brier minus expected Brier −0.0006 ± 0.0005). Under the model the predictive check rejects 2 of 40 sessions for the reference, discrete-64, optimal-256 and bootstrap-256, and 3 of 40 for discrete-16; with 40 sessions this is compatible with the level and with a rate up to about 0.17. Ancestry of the written bit collapsed in 35 % (discrete-64), 82.5 % (discrete-16), 70 % (optimal-256), 92.5 % (bootstrap-256). | post hoc | `scripts/hybrid_long_run.py`, `docs/HYBRID_LONG_RUN.json`; the test checks the stored claims and re-runs the script at a small scale |

**Reproduction.** The runner re-run at the registration commit `4d37fd3` itself (clean worktree,
same machine, Python 3.13.18) reproduces every number of `docs/HYBRID_RESULTS.json`: 456 of 466
stored values are bit-identical, the other ten are the run times
(`docs/HYBRID_RESULTS_AT_REGISTRATION.json`; compared by a test). This settles that the commit
between registration and run, which changed `__init__.py` and `__main__.py`, changed no number.
The test suite recomputes three cells of campaign A (all 2000 sessions) on every platform of the
CI matrix with a relative tolerance of 1e-6; campaigns B and C are not recomputed in the suite
(eight minutes).

**Self-critique (same day, before the pull request).** (1) Every prediction had been seen; the
protocol says so, and the weight above follows from it. (2) H6 and H10 were written as
non-inferiority margins on Brier scores (0.01 and 0.005) while the discrete filter's errors are
of order 1e-6; the margins could not have been failed by the effects that the reference-based
figures then showed. A sharper rule would have used the squared error against the reference.
(3) The reference of campaign B is the same algorithm as the best candidate with more particles;
agreement between them says less than agreement with a different method would. The exact filter
(campaign A) and the reference-free Brier differences (H7) do not have this weakness. (4) All
power figures of N-60 belong to one size of each departure and one plan; they are examples, not
a power curve. (5) The run times are from one machine and one run each. (6) DOIs of the cited
papers were confirmed in publisher and index records found by web search; doi.org and the
CrossRef API were not reachable from the session (HTTP 403 at the network proxy), so no DOI was
resolved directly.

**Found by hosted CI (same day).** The first version of the `r37` setting parser anchored each
protocol row with `$` and so found no row in a protocol whose blob has CRLF line endings; the
fabricated positive control failed on the Windows runners, where the test wrote its files with
newline translation (the real chain was unaffected: its blobs are LF on every platform). The
parser now ignores the line ending, the fabricated histories are written byte for byte, and a
test commits a CRLF protocol on every platform.

**Cross-family review (2026-12-07).** The Codex review bot reviewed pull request #11 at `d38da23`:
code review completed, no findings; no security review was run. This is an automated review of
the diff by a second model family. Nobody outside this model family has examined the statistical
design or the conclusions, so the weight of this section stays that of a same-family result. The
pull request was merged with a merge commit (`7d9ff2a`); the chain `r37` passes on `main`.

Mutants M57–M81, each with the expected verdict `relation`. Seventeen in `hybrid.py`: reference
reading sees the bit, offset variance not reduced, drift coefficient not squared, bit rates
swapped, predictive value not standardised, merge forgets the written bit, exact limit not
enforced, optimal resampling keeps the old weights or doubles its threshold, systematic draw
fixed, bootstrap weight ignores the drawn bit, optimal weight without the predictive density,
resampling rule inverted, flat prior weights, fixed lag off by one, generator reads the written
bit, generator offset does not drift. Eight in `paired.py`: population standard error, Holm
without step-down or without stopping, check without Bonferroni, variance score without the
cube root, serial score at lag zero, one-sided extreme value, absolute instead of squared error.

Not checked in R37: planning (which reading to take next, when to stop) in the hybrid model;
estimation of its parameters; smoothers for the written bit other than the fixed lag; other
plans, parameter sets or more than two bit states; a power curve of the predictive check;
bit-identical results across operating systems (the suite uses tolerances); sequences beyond
2000 readings; any instrument.

## 12. R38 blind follow-up of the hybrid line: twelve drawn settings, thirteen predictions (2026-12-07, same-family; automated cross-family code review: no findings)

Protocol `docs/HYBRID_BLIND_PROTOCOL.md`, runner `scripts/hybrid_blind.py`, `ratio_of_means` in
`paired.py` and their tests were committed together in `2c4d883` before any filter had run on a
drawn setting. The registered run happened at that commit itself in a clean worktree (52 minutes
on four cores, 206 CPU-minutes); the results file was committed alone in `ae4312c`
(`verify_preregistration.py --chain r38`: C1–C5 pass, nothing else differs between the two
commits). External time anchor (GitHub activity log of the branch, not commit dates): the
registration was pushed at 2026-12-07T09:23:08Z, the run started at 09:23:26Z and ended at
10:15:47Z, the results commit was pushed at 12:57:16Z. As in R37, no log can show that no number
of the registered seed was seen before the rules were written; the protocol lists what was done
instead (replay of 29 R37 figures, rules on fabricated figures, pipeline on pilot settings, a
dry run that printed only whether each number exists).

**What this registration is worth.** Unlike R37, the predictions for D, E and F were blind: the
settings had never been filtered, the thresholds were chosen without data from them, and each
prediction carried a stated probability. Nine of thirteen were confirmed; the probabilities
expected 8.6; their Brier score is 0.217 (constant 0.5: 0.25; exactly right probabilities would
expect 0.200). Thirteen forecasts cannot show calibration, but the two largest errors are
informative: H17 (0.85, refuted) and H18 (0.45, confirmed) concern the same comparison, and the
forecast ranked them the wrong way round because H17 was written as a significance test on a
quantity whose mean has no stable standard error (N-63). G1 and G2 use the R37 setting and are
not blind.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-62 | A blind registration on drawn settings is feasible in this repository and yields refutations where a non-blind one yielded none. Twelve settings (bit rates within a factor 3 of the R37 values, offset prior variance within 4, drift variance within 10, a common noise factor between 1/4 and 4, prior 0.2 to 0.8, drift coefficient 1 or 0.9 to 1, plans drawn action by action; eight with and four without reference readings) from a seed fixed with the rules; their digest is in the frozen protocol and recomputed by the verifier. Thirteen predictions with stated probabilities: nine confirmed, four refuted (H17, H21, H22, H25); R37, where every rule had been seen in a dry run, had sixteen of sixteen. | 9 CONFIRMED, 4 REFUTED | `docs/HYBRID_BLIND_RESULTS.json`; chain `r38`; the test re-derives every verdict from the campaign figures with rules written again, and compares the stored settings with the protocol's table |
| N-63 | At equal `N` on ten readings the discrete filter is more accurate than the optimal proposal in every drawn setting, by a factor between 31 and 1.1e9 at `N` = 16 (H18: at least 10 in twelve of twelve; bootstrap minus optimal positive in all twelve, largest p = 6e-7). The registered significance rule nevertheless failed (H17: positive and Holm-rejected in nine settings, ten required; not rejected in settings 6, 9, 11 with p = 0.19, 0.042, 0.017). Post hoc, from the registered sessions: in exactly these settings -- the three with the least noise -- the squared error of `optimal-16` has a median of 3e-17, 2.5e-11 and 9e-10 while a single session of 2000 carries 76 %, 38 % and 41 % of the sum (setting 5: 24 %, and the largest 1 % of the sessions carry 99 %). The sampled filter is almost always right there and occasionally completely wrong; a paired z-test on means cannot certify a difference that the factor of H18 makes obvious. The limits section of the protocol named the heavy tails for H19, H28 and H29 and missed H17. | H17 REFUTED, H18 CONFIRMED; the tail figures are post hoc | campaign D; `docs/HYBRID_BLIND_POSTHOC.json`, `tails` (the recomputed means equal the stored ones) |
| N-64 | At comparable cost on 200 readings the advantage of the discrete filter is not a constant of the model, and it can be reversed. MSE against the reference, `optimal-256` over `discrete-64` (`optimal-256` takes 1.2 to 1.5 times as long): 2.8e6, 2.2e5, 8.0e3, 1.1e3, 938, 390, 17.8, 7.7, 7.2, 1.13, 1.06 and **0.68**. In setting 8 (no reference readings, `k01 + k10` = 0.20, drift variance 0.096, drift coefficient 0.93) `discrete-64` has 1.13e-3 against 7.7e-4 (`optimal-256`) and 8.9e-4 (`bootstrap-256`): both differences negative and Holm-rejected (p = 6e-27, 4e-13), which refutes H21; in setting 10 the optimal pair is not significant (p = 0.14). The reference is accurate enough to carry this: `discrete-4096` and `optimal-4096` differ from it by 1.3e-5 and 5.5e-5 in setting 8. Without a reference the pooled z of the Brier differences is 2.87 (optimal; 3 required, H22 refuted) and 6.48 (bootstrap); the Brier differences in setting 8 are negative as well (−3.0e-4, −2.3e-4; each within 1.3 standard errors of zero). At equal `N` the discrete filter is ahead in setting 8 too (short plan, `N` = 64: 4.1e-6 against 3.5e-3), and with 4096 particles it is closer to the reference than the optimal proposal in all twelve settings (the reference being a discrete filter, that last comparison is same-family). Post hoc, twelve points: the ratio orders the settings almost by their noise factor (rank correlation −0.86) and by the short-plan error of `discrete-16` against the exact filter (−0.91); hypotheses for a registered follow-up. R37's "eighty to ninety-five times smaller" (N-55) is a statement about its parameter set. | H21, H22 REFUTED | campaign E; `ranks` in the post hoc file |
| N-65 | The statistical tools of R37 hold across the region. Likelihood estimate: mean ratio to the exact likelihood within 2.07 standard errors of 1 in all 72 cells (Bonferroni limit 3.81; H19). Pairing identity for the current and the written bit: within 2.98 standard errors of zero in all 144 cases (limit 3.98; H20). Predictive check at level 0.05 under the model with `discrete-64`: 3.0 % to 7.25 % rejections per setting (12 to 29 of 400; limit 8.27 %), 5.0 % on average over the twelve settings (H26); 3.0 % to 7.5 % over all filters and the reference. In setting 7 the short plan has 64 mixture components, so `discrete-64` is the exact filter there (ratio identically 1). | H19, H20, H26 CONFIRMED | campaigns D and E |
| N-66 | For the current bit the reference of the long campaigns is confirmed by a second filter family, and the log-likelihood of the discrete filter stays usable. `optimal-4096` is 13.1 to 24.8 times closer to `discrete-1024` than `optimal-256` in all twelve settings, on 40 sessions each (H23 required 6 in the eight settings with reference readings; the Monte Carlo rate predicts 16). Log-likelihood after 200 readings minus that of the reference: `discrete-64` mean within 0.058 and standard deviation at most 0.354 in the eight settings (H24; 0.078 and 0.443 in all twelve), `optimal-256` within 0.084 and 0.377, `discrete-16` down to −0.66 ± 1.36, `bootstrap-256` between −0.12 and −0.91 with a standard deviation of 0.54 to 2.02 (particle Markov chain Monte Carlo is reported to work best with a variance of the log-likelihood estimate near 1 and to deteriorate quickly beyond it; Pitt et al. 2012, doi:10.1016/j.jeconom.2012.06.004). In the three noisy settings 0, 8 and 10 the log-likelihood of `optimal-256` is at least as stable as that of `discrete-64`, in line with N-64. | H23, H24 CONFIRMED | campaign E |
| N-67 | The written bit needs a fixed lag with the discrete filter as well; the lag rule is not validated; and a particle filter is no reference for the written bit. (1) On 2000 readings the ancestry estimate has a higher Brier score than the estimate frozen at the lag in all eight settings: pooled z 16.9 (`N` = 16, eight of eight Holm-rejected) and 11.2 (`N` = 64, five of eight), no reversal; collapsed to exactly 0 or 1 in 48 % to 91 % and 0.4 % to 70 % of the sessions (H27; no reference involved; this is the test R37's H10 was too coarse for). (2) H25 measured the mean absolute change of the reference's `P(x0 = 1)` between the lag and reading 200: 0.0193 in setting 0 against a limit of 0.01 (refuted; the other seven 5e-6 to 0.0099; without reference readings 0.022 and 0.062 in settings 8 and 10). (3) Post hoc, own sessions: that measure depends on the reference's particle number -- 256 / 1024 / 4096 particles give 0.038 / 0.020 / 0.0092 ± 0.0013 in setting 0, 0.053 / 0.020 / 0.0086 in setting 8, 0.013 / 0.011 / 0.0088 in setting 2 and 0.081 / 0.067 / 0.060 in setting 10; the final estimates of `discrete-1024` and `discrete-4096` differ by 0.018, 0.018, 0.004 and 0.019 on average, and not one of them is exactly 0 or 1. So about half of the registered 0.0193 is path degeneracy of the reference itself, invisible to the "collapsed" count (the mechanism: Olsson et al. 2008, doi:10.3150/07-BEJ6150). (4) The posterior does move after the lag: on the longest plan the exact filter can carry, the exact `P(x0 = 1)` changes by 0.0075 ± 0.0009 (setting 0, six readings after the lag), 0.0086 ± 0.0010 (setting 2), 0.0075 ± 0.0008 (setting 8) and by less than 0.002 in settings 3, 6, 7, 11; `discrete-1024` reproduces these within 3e-6. Reading: H25 is refuted as registered; whether the rule (mixing time of the bit alone) is long enough in setting 0 is open, the best figure being at the limit; in setting 10, where the offset is a random walk that is never read, the posterior keeps moving by about 0.06 (4096 particles) and no short lag is adequate. The reference-based figures for the written bit in the results file (`mse_initial_last`, `mse_initial_lag`) share the defect and are not interpreted. | H27 CONFIRMED, H25 REFUTED; (3) and (4) post hoc | campaigns E and F; `reference_particles` and `exact_lag` in the post hoc file |
| N-68 | Not blind, R37 setting. Over 2000 readings the error of `discrete-64` against `discrete-1024` does not grow: late (readings 1001 to 2000) over early (201 to 1000) 0.90, interval 0.63 to 1.27 (H28); the error per block of 200 readings is flat from the first block on (1.6e-6 to 3.0e-6), so the growth R37 saw between the first and the last quarter of 200 readings (N-58) is a start-up effect. The optimal proposal converges at the Monte Carlo rate: MSE factor per fourfold `N` 4.45 (3.71 to 5.33) from 256 to 1024 particles (H29) and 4.19 (3.13 to 5.61) from 64 to 256; bootstrap 9.09 (7.16 to 11.56) and 4.11 (3.54 to 4.76); 8000 sessions. R37's 3.2 for the step from 64 to 256 (N-55, 2000 sessions, no interval) lies inside that interval; its 3.1 for 16 to 64 was not measured again. | H28, H29 CONFIRMED | campaigns G1 and G2; `ratio_of_means` |

**Post hoc description** (`scripts/hybrid_blind_posthoc.py`, `docs/HYBRID_BLIND_POSTHOC.json`;
written after the registered results were seen; clean tree at `f9e6c47`; own seed 900039 for
every new session, the registered seed only to recompute registered sessions of campaign D;
eight and a half minutes on four cores). Its four parts are quoted in N-63, N-64 and N-67. None
of its figures is a test: the settings looked at were chosen because of what the registered run
showed, and the rank correlations use twelve points and ten descriptors.

**Reproduction.** The test suite recomputes, on every platform of the CI matrix, the three
`N` = 16 cells of campaign D for settings 0 and 8 from all 2000 registered sessions and the
`discrete-64` figure of the first forty sessions of campaign E for setting 3 (relative tolerance
1e-6). Campaigns E (rest), F, G1 and G2 are not recomputed in the suite (three CPU-hours). There
is no second full run: the run was at the registration commit itself, and the runner reproduces
29 stored R37 figures bit for bit.

**Independent reading of the runner (before the results were seen).** While the registered run
was computing, a separate review pass compared the protocol with the runner sentence by
sentence (read-only, without the registered seed): thresholds, strictness, sets of settings,
Holm families, Bonferroni counts, random streams, the "first forty sessions", block boundaries.
No discrepancy; four places where the wording leaves a choice and the runner takes one (H18
uses the current bit; H25 the net change between two readings; an exactly reproduced cell
counts as passing H19; the printed limits are rounded, the code uses the unrounded ones). The
review was done by the same model family.

**Self-critique (same day, before the pull request).** (1) H17 was a badly built rule (N-63);
its refutation says more about the rule than about the filters, and saying so after the fact is
itself post hoc. As registered it is refuted. (2) H25 used a particle filter as the reference
for the written bit, although N-59 had shown that ancestry estimates degrade; the dependence on
the particle number was found only after the run. The registered verdict stands; its usual
reading ("the lag is too short") is not supported. (3) Twelve settings are a sample. The
reversal of N-64 occurs in one of four settings without reference readings; where the boundary
lies is not known, and the correlation with the noise factor was found by looking. (4) "At
comparable cost" compares `discrete-64` with sampled filters that take 1.1 to 1.5 times as long
on one machine in one run; no equal-time comparison was made. (5) H23 validates the reference
for the current bit on 40 sessions per setting. (6) H28 and H29 were not blind, and H28's
interval (0.63 to 1.27) would also have confirmed a decrease. (7) Thresholds such as 10, 6, 0.1
and 0.5 were choices; H22 failed by 0.13 in a pooled z and H25's best post hoc figure sits at
its limit, so a different but equally defensible threshold would have changed two verdicts. (8)
DOIs of the newly cited papers were confirmed in publisher and index records found by web
search; doi.org and the CrossRef API were not reachable from the session. For Brier (1950, Mon.
Wea. Rev. 78, 1–3) no DOI could be confirmed, so none is given.

**Cross-family review (2026-12-08).** The Codex review bot reviewed pull request #12 at `db77ab8`:
code review completed, no findings; no security review was run. As for R37, this is an automated
review of the diff by a second model family; the verdicts, the post hoc analysis of H25 and the
statement about the `mse_initial_*` fields have not been examined by anybody outside this model
family, so the weight of this section stays that of a same-family result. The pull request was
merged with a merge commit (`378a9dd`); the chain `r38` passes on `main`.

Mutants M82–M84 (`paired.py`, `ratio_of_means`: variance terms added instead of the paired
difference, spread of single sessions instead of the standard error, lower end on the linear
scale), each with the expected verdict `relation`; 84 in total.

Not checked in R38: any setting outside the twelve; the boundary of the reversal in N-64; a lag
rule that accounts for noise and offset uncertainty; an exact or cross-family reference for the
written bit on long sequences; equal run time instead of comparable run time; planning and
parameter estimation in the hybrid model; any instrument.

## 13. R39 noise ladder for the hybrid line: eight new settings, five noise levels, twelve predictions (2026-12-08, same-family; partial cross-family review 2026-12-09)

Protocol `docs/HYBRID_LADDER_PROTOCOL.md`, runner `scripts/hybrid_ladder.py` with its tests and
the exploration on the settings of R38 (`docs/HYBRID_LADDER_EXPLORATION.json`) were committed
together in `1a5b211` before any filter had run on one of the eight base settings. The
registered run happened at that commit itself in a clean worktree (35 minutes on four cores,
139 CPU-minutes); the results file was committed alone in `b671815`, the direct child of the
registration (`verify_preregistration.py --chain r39`: C1–C5 pass, nothing else differs between
the two commits). External time anchor (GitHub activity log of the branch, not commit dates):
the registration was pushed at 2026-12-08T18:22:51Z, the run started at 18:23:10Z and ended at
18:58:01Z, the results commit was pushed at 18:58:42Z. As in R37 and R38, no log can show that
no number of the registered seed was seen before the rules were written; the protocol lists
what was seen instead, including the one point git cannot show (the parameter values of base
setting 0 were printed shortly before the commit that holds the draft rules).

**What this registration is worth.** The eight parameter sets had never been filtered at any
noise level, every threshold was fixed beforehand, and each prediction carried a stated
probability. The thresholds, however, were not blind in the sense of R38: they were chosen on
the twelve settings of R38 run at the same five noise levels (scratch runs and a committed
exploration), and the new parameter sets come from the same region by the same drawing rule.
Twelve of twelve confirmed is therefore an out-of-sample result *within that region*, of rules
fitted there; R38, with thresholds chosen without data, had nine of thirteen. The stated
probabilities expected 9.8 confirmations; their Brier score is 0.042 (constant 0.5: 0.25;
exactly right probabilities would expect 0.141). Were the twelve outcomes independent, the
stated probabilities would give twelve confirmations a probability of 0.08; they are not
(seven of the rules read the same pair of filters in the same 40 cells), and positive
dependence makes twelve of twelve more likely than that. Twelve such forecasts cannot show that
the probabilities were too low; no more is claimed than that every outcome fell on the side
they leaned to. The registration commit lowered the
probability of H31 from 0.80 to 0.65 because the rule failed on the settings of R38 at 96
sessions; it passed here with one base setting to spare.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-69 | Rules fitted on the twelve settings of R38 hold on eight parameter sets that had never been filtered: twelve predictions, twelve confirmed. Design: eight base settings by the drawing rule of R38 from a seed fixed with the rules (four with and four without reference readings; digest in the frozen protocol, recomputed by the verifier), each run at the noise factors 0.5, 1, 2, 4 and 8 on the noise variance of every action, so that the 40 cells differ within a base setting in one parameter only -- R38 had drawn the noise factor together with everything else. Long plans: 300 sessions of 200 readings per cell, `discrete-16`, `discrete-64`, `optimal-64`, `optimal-256` against `discrete-1024`; short plans: 1000 sessions of ten readings against the exact filter. | 12 CONFIRMED, 0 REFUTED | `docs/HYBRID_LADDER_RESULTS.json`; chain `r39`; the test re-derives every verdict from the cell figures with rules written again, compares the stored base settings with the protocol's table, and recomputes two cells of the short plans and forty sessions of one cell of the long plans |
| N-70 | With the measurement noise varied alone, the advantage of the discrete filter at comparable cost shrinks at every step of the ladder in every base setting (point estimates; the steps are not tested one by one), and at the highest level the order is reversed in most of them. `R64` = MSE(`optimal-256`) / MSE(`discrete-64`) against the reference, smallest to largest over the eight base settings: 42 to 7.2e16 (level 0.5), 2.8 to 3.4e6 (level 1), 0.73 to 108 (level 2), 0.47 to 2.4 (level 4), 0.29 to 1.06 (level 8); below 1 in 0, 0, 1, 5 and 7 of the eight cells of a level. H30 holds in eight of eight, and `R64` also falls from level 4 to level 8 in all eight, which the rule did not ask. Paired difference with Holm over the 40 cells, cells with `discrete-64` ahead / behind / not rejected per level: 8/0/0, 8/0/0, 7/1/0, 3/5/0, 0/6/2 (H31: six base settings reversed at level 8, five required; not decided: `s03/x8` with a ratio of 1.06, interval 0.98 to 1.15, and `s11/x8` with 0.99, 0.90 to 1.08). At levels 0.5 and 1 `discrete-64` is closer to the reference in at least 286 of 300 sessions in each of the 16 cells (H32). The ratio first falls below 1 at level 2 in base setting 9, at level 4 in settings 0, 1, 8 and 10, at level 8 in settings 2 and 11, and not within the ladder in setting 3. The smaller pair turns earlier as a point estimate: `R16` = MSE(`optimal-64`) / MSE(`discrete-16`) is 5.7 to 1.7e10, 1.03 to 7.8e3, 0.40 to 16, 0.21 to 0.85 and 0.14 to 0.78; below 1 in 0, 0, 4, 8 and 8 cells (ahead / behind / not rejected: 8/0/0, 7/0/1, 2/2/4, 0/5/3, 0/8/0). With the same number of components the discrete filter is never the less accurate one: MSE(`optimal-64`) / MSE(`discrete-64`) is above 1 in all 40 cells and the difference is rejected in 39 (H33; `s01/x8`: 1.04, p = 0.41); at level 8 that ratio lies between 1.04 and 4.1. So the reversal of R38 (N-64, one setting of twelve) is the rule at high noise and not an exception, and the sampled filter overtakes only through its fourfold number of particles. | H30, H31, H32, H33 CONFIRMED | campaign L |
| N-71 | The discrete filter's own effective number of components separates the two sides of the reversal: without exception where the side is settled (70 of the 80 cases), by the sign of the point estimate in the rest. `E_N` is the mean of `1 / sum(w_i^2)` over the successors the filter holds before it cuts them back, a figure it computes without truth or reference; it ranges from 1.4 to 62 for `N` = 64 and from 1.4 to 17 for `N` = 16. Rank correlation between `E_64` and `R64` over the 40 cells: −0.983 (H34; limit −0.95). "`discrete-64` is ahead of `optimal-256` exactly if `E_64` is below 36" is right in 40 of 40 cells (H35): ahead in 27 cells, all with `E_64` at most 35.6, behind in 13, all with at least 41.0. The same share of `N`, "`discrete-16` is ahead of `optimal-64` exactly if `E_16` is below 9", is right in 40 of 40 (H36): 20 cells ahead with at most 8.67, 20 behind with at least 9.11. Below a quarter of `N` the lead is large: the 18 cells with `E_64` at most 16 have `R64` of at least 6.07, the 10 cells with `E_16` at most 4 have `R16` of at least 18.5 (H37 required 2). Three things limit "40 of 40", all read from the figures after the run. First, "ahead" is the sign of a mean difference, and by the test the rules themselves use (Holm over the 40 cells) that sign is not settled in ten of the 80 cases: `s03/x8` and `s11/x8` for `N` = 64; `s01/x2`, `s02/x4`, `s03/x2`, `s03/x4`, `s09/x1`, `s10/x2`, `s11/x2` and `s11/x4` for `N` = 16. They lie between 0.41 `N` and 0.69 `N`, around the threshold. On the 70 settled cases the rule holds with a margin: any threshold between 0.553 `N` and 0.629 `N` separates them. Second, that the registered 9/16 = 0.5625 also has the sign of the point estimate right in the ten unsettled cases is a thin result: counting them, only thresholds between 0.557 `N` and 0.640 `N` (`N` = 64) and between 0.542 `N` and 0.569 `N` (`N` = 16) classify all 40 cells, a common band of 0.0125 `N` whose two edges are set by unsettled cells (`s03/x8`, `s10/x2`); thresholds of 0.5 `N` and 0.6 `N` classify 38 and 40 cells (`N` = 64) and 38 and 38 (`N` = 16). Third, a baseline: the noise level alone does much of the work. "Ahead up to level 2" is right in 35 of 40 cells for `N` = 64 and "ahead up to level 1" in 36 of 40 for `N` = 16 (cut-offs chosen after the run, which favours the baseline), and the rank correlation of the level with `R64` is −0.894; `E_N` gets the remaining five and four cells right without being told the level. The threshold was fitted on the settings of R38 and nothing derives it; the effective sample size is used as an empirical predictor here, not as an efficiency (Elvira, Martino & Robert 2022, doi:10.1111/insr.12500). | H34, H35, H36, H37 CONFIRMED; the count of unsettled cases, the bands, the two other thresholds and the baseline are post hoc | campaign L, `diagnostic` in the results file |
| N-72 | The reversal shows without any reference filter, and the reference holds at the highest level -- with a measurable error. Pooled z over the eight base settings of the Brier differences against the simulated bit, `optimal-64` minus `discrete-16`: +7.2, +6.1, −2.8, −13.2 and −22.9 from level 0.5 to level 8 (H38 asked for at least 3 at level 0.5 and at most −4 at level 8); for `optimal-256` minus `discrete-64`: +4.7, +6.0, +0.8, −2.7, −5.4. In size: at level 8 the Brier score of the reference is 0.1241 on average over the base settings, and the filters lie above it by 0.0113 (`discrete-16`), 0.0026 (`optimal-64`), 0.0013 (`discrete-64`) and 0.0007 (`optimal-256`); at level 0.5 by 6.5e-5, 8.4e-4, 7.7e-7 and 2.3e-4 over 0.0333. The reference: with 4096 instead of 256 particles the optimal proposal is 5.95 to 10.4 times closer to `discrete-1024` in the eight base settings (H39 required 4, on 40 sessions each; an exact reference and the Monte Carlo rate would give 16), and `discrete-4096`, a larger filter of the reference's own family, differs from the reference by 2.7e-5 to 1.4e-4, which is 4 % to 14 % of the smaller of the two candidate errors of the cell. Post hoc arithmetic: if the error of `optimal-N` falls as 1/`N` and the reference's error adds to it, a factor f means that the reference's error is (16 − f) / (15 f) of the measured error of `optimal-256`, 3.6 % to 11.2 % here; the same-family figure, `discrete-4096` against the reference over that measured error on the same 40 sessions, is 4.1 % to 14.0 %. The two estimates differ by a factor of 1.09 to 1.45, the same-family one being the larger in all eight base settings (40 sessions, no intervals). Neither figure bounds the reference's error: both compare approximations with each other. Restricted by the cross-family review (NR-01, below): a shared reference shifts a difference of mean squared errors by −2 E[(B − A)(R − T)], which can have either sign, so the per-cell ratios of level 8, including the ratios of 0.29 to 0.70, are ratios against this reference and are not certified against the exact filter; what holds without any reference is the pooled comparison against the simulated bit above, and for `N` = 64 that is z = −5.4 at level 8 over the eight base settings, not a verdict per cell. The two cells that stay undecided, `s03/x8` and `s11/x8`, are undecided because their paired differences lie within sampling error (z = +1.4 and −0.3); the distance of `discrete-4096` from the reference there (4 % and 6 % of the error of `optimal-256`) is of the size of the difference itself (6 % and 1 %), so their side cannot be read from this run by either route. In R38 the corresponding factor was 13 to 25 at drawn noise factors of at most 4. | H38, H39 CONFIRMED; the arithmetic is post hoc; restricted by NR-01 | campaign L, `subset` |
| N-73 | On short plans a sign test over sessions certifies the advantage of the discrete filter at equal `N` in every cell; the failure of the test on the mean that it was introduced for did not recur, but its mechanism is visible. Ten readings, `N` = 16, squared error at the last reading against the exact filter (128 to 2048 components): `discrete-16` is closer than `optimal-16` in 83.3 % to 100 % of the 1000 sessions in each of the 40 cells, no ties, all rejected (Holm; H40); the factor between the mean squared errors lies between 13 and 2.6e7. The z-test on the mean rejects in all 40 cells too, so this run holds no case where the sign test succeeds and the z-test fails (H17 of R38 failed in three settings with noise factors of 0.53 to 0.69, a range the ladder covers). Read after the run, the two tests have opposite profiles along the ladder, though: from level 8 to level 0.5 the share of sessions with `discrete-16` closer rises from 83.3–99.2 % to 99.3–100 % and the factor between the means from 13–768 to 1.5e3–2.6e7, while the z of the test on the mean falls from 12.7–18.8 to 2.8–13.3 (largest p = 0.0047). The test on the mean is thus weakest where the factor between the means is largest. The absolute difference is not largest there -- it is smaller at level 0.5 than at level 8 in all eight base settings (1.8e-4 to 7.0e-3 against 8.7e-3 to 1.5e-2) -- but fewer sessions carry it: the standard deviation of the per-session differences is 2.4 to 11 times their mean at level 0.5 and 1.7 to 2.5 times at level 8. That is the mechanism of N-63, at a strength that did not defeat the test here. On long plans the two tests never reject in opposite directions for `discrete-64` against `optimal-256` (H41). They do point in different directions without both rejecting: in `s00/x4` `discrete-64` is closer in 167 of 300 sessions (sign test not rejected) while its mean squared error is the larger one (ratio 0.84, z = −3.0); in `s11/x8` it is closer in 180 of 300 (rejected) at a ratio of 0.99; for `N` = 16 the majority and the mean disagree in five cells (`s01/x2`, `s02/x4`, `s03/x4`, `s10/x2`, `s11/x4`), in each of which the sign test rejects in favour of `discrete-16` and the test on the mean does not reject; no cell of that pair has opposite rejections either (H41 asked about `N` = 64 only). Post hoc, from the stored medians: in all 40 cells and for all three pairs the ratio of the median squared errors is larger than the ratio of the means, so on long plans the errors of the discrete filter are the more skewed ones -- it is closer in the typical session than on average. "Ahead" in N-70 and N-71 means the mean. | H40, H41 CONFIRMED; the profiles along the ladder, the cells of `N` = 16 and the comparison of medians are post hoc | campaigns S and L |
| N-74 | The quantity the rules H34 to H37 predict from was not pinned by any test when it was registered. While the results tests were written, two mutants of the discrete filter's effective number of components -- computed after the cut instead of before it; the inverse of the largest weight instead of `1 / sum(w_i^2)` -- survived the hybrid suite of R37: the figure had been compared only with that of the exact filter, which computes it with the same function, on a plan where nothing is cut, and otherwise checked for its range. `tests/test_r39_ess.py` now compares it, for the exact and for the discrete filter, with the weights of all bit paths enumerated by the independent oracle, including a case where the cut matters, and detects both mutants (M88, M89). The filter code of the registered run is the code these tests check (its hash is in the results file). Had the test failed, the verdicts would have stood for a quantity other than the one the protocol describes; this was not known at registration. | defect in the tests, closed after the run; no figure changes | `tests/test_r39_ess.py`, `tests/_hybrid_oracle.py` (`component_weights`), mutants M88 and M89 |

**Post hoc description.** Everything labelled post hoc above is computed from the registered
results file alone; no session was added. One more observation of that kind, on eight points
and after five descriptors of a base setting had been tried: at level 8 `R64` orders the base
settings almost by the drift variance of the offset (rank correlation −0.95; −0.83 at level 4;
−0.43 to −0.40 at levels 0.5 to 2). A hypothesis for a registered follow-up, as the noise
factor was after R38.

**Reproduction.** The test suite recomputes, on every platform of the CI matrix, two cells of
the short plans from all 1000 registered sessions (`s00/x0.5` and `s09/x8`) and the reference
and `discrete-64` on the first forty sessions of `s02/x8` (relative tolerance 1e-6). The rest of
campaign L is not recomputed in the suite (137 CPU-minutes). There is no second full run: the
run was at the registration commit itself, and the runner reproduces four stored figures of R38
bit for bit.

**Independent reading of the runner (before the results were seen).** While the registered run
was computing, a separate review pass compared the protocol with the runner sentence by
sentence (read-only, no filter run): thresholds and strictness of every rule, sets of cells and
directions of differences, Holm families, the definition of `E_N`, random streams, the "first
forty sessions", the diff of the runner since the draft. No rule differs from the code. One
sentence of the reporting list promises more than campaign S records (protocol, *Deviations*).
Places where the wording leaves a choice and the runner takes one: ratios are compared by
cross-multiplication in H30 only, H34 and H37 use the quotient (the same outcome for a limit of
2); an `E_N` exactly at the threshold or a difference of exactly zero counts as "not ahead";
`E_N` averages all 200 readings, including those before the first cut; H39 takes
MSE(`optimal-256`) on the same forty sessions, not on all 300; the sign test of campaign L
compares per-session means over 200 readings, that of campaign S the last reading; H31 and H41
share one Holm family, and there is no correction across rules. The review was done by the same
model family.

**Self-critique (same day, before the pull request was updated).** (1) Twelve of twelve is what
fitting produces. The thresholds were tuned on twelve settings of the same region; that they
hold on eight more is the result, and it is the weaker kind of confirmation. Outside the
region, for other `N` than 16 and 64 and for other plan lengths nothing is shown. (2) H35 and
H36 look stronger than they are: ten of the 80 classifications rest on a difference that is not
significant, both edges of the common band of thresholds (0.0125 `N` wide) are set by such
cells, and the noise level alone classifies 35 and 36 of the 40 cells (with the best level threshold chosen on this data: an in-sample baseline, not a held-out one). What the run supports is
the rule on the 70 settled cases, with a margin from 0.553 `N` to 0.629 `N`. Had the registered
threshold been 0.5 `N`, both rules would still have passed, with 38 of 40; the rule is not
sharp at the third digit and is not claimed to be. (3) H31 passed by one base setting. Its two
undecided cells are undecided by sampling error, and the distance of `discrete-4096` from the reference there is of the size
of the difference, so their side is open. (4) The reference is a discrete filter, as
`discrete-64` is. Errors the two share would make `discrete-64` look better than it is. For the
ratios below 1 that means the reversal is understated, and the ratios far above 1 at low noise
are too large for it to matter. For a ratio just above 1 it cuts the other way: `s03/x8` (1.06,
undecided) could be produced by the reference, and it is the cell that sets the lower edge of
the band for `N` = 64 and that H35 counts as right on its point estimate. The data show no sign
of shared errors: the reference's error estimated through the other filter family (3.6 % to
11.2 %, N-72) is not above the same-family estimate (4.1 % to 14.0 %), as it would be if a
larger discrete filter hid part of it. That rests on 40 sessions per base setting and on the
Monte Carlo rate; it is an argument, not a measurement. The cross-family review (NR-01) adds the
general point: the shift through a shared reference can have either sign and is bounded only by
2 sqrt(E[(B − A)²] E[(R − T)²]), for which this run has no validated upper limit. The verdicts
on the side of 1 are verdicts against the registered reference, as their rules say. (5) "Comparable cost" is four times the
particles: `optimal-256` took 1.21 to 1.47 times as long as `discrete-64`, `optimal-64` 1.08 to
1.30 times as long as `discrete-16`, on one machine in one run. No comparison at equal run time
was made, and no sampled filter with sixteen times the particles was a candidate. (6) Five
levels are a grid: where between two levels a base setting turns is not known, and the level at
which `discrete-64` falls behind differs by a factor of four or more in noise variance between
base settings. (7) The 40 cells are not independent draws, so the counts and the rank
correlation carry no sampling theory; they were compared with limits fixed beforehand, nothing
more. (8) The stated probabilities were written after the parameter values of the base settings
had been printed; the protocol says so. (9) N-74: a registered predictor without a test of its
definition is a gap in the procedure, found by the mutation probe after the run and not by
review before it. (10) The DOIs cited in the protocol were confirmed in publisher and index
records found by web search; doi.org and the CrossRef API were not reachable from the session.
(11) The verifier's setting check for this chain was tightened after the run: it now requires
the two large filters in exactly the eight cells of the highest level, where the registered
version asked only that no other level carried them. The registered results pass both versions.

**Second reading, of the texts (after the first documentation commit `254743b`).** A separate
read-only pass (same model family) recomputed about seventy quoted figures from the results
file and read the four texts -- this section, the README, the outcome section of the protocol
and the CHANGELOG -- for statements the tests do not carry. The figures reproduced except one
rounding (the smallest `R64` at level 1 is 2.847 and had been written 2.9). Corrected after it:
"the forecasts were too cautious" (twelve dependent forecasts cannot show that); the count of
unsettled cases (ten by the Holm test the rules use, not eight by \|z\| below 2) and the band
of thresholds on the settled ones; a baseline by noise level alone, which had been missing;
the attribution of the two undecided cells of level 8 to the reference (they are undecided by
sampling error); the like-for-like form of the reference arithmetic; "weakest where the
difference is largest" (the factor is largest, the absolute difference is not); bands at half
of `N` and 0.65 `N` in the README, which had been read off this run without a label and are
replaced by the registered limits with counts; and item (4) above, which had applied the
same-family argument only where it favoured the result. No verdict and no stored figure is
affected.

**Cross-family review (2026-12-09, partial).** A review by another model family (007acc2, R39
cross-family answer of 2026-12-09) read the protocol and the results file at `978da03`; the
runner, the registration chain, CI and the simulation were not reproduced in it, and it makes no
statement on readiness to merge. It recomputed from the stored aggregates the verdicts of H35 and
H36 (40 of 40 each), the noise-level baseline (35 and 36 of 40, noted as chosen in-sample), the
Brier score of the forecasts (0.0421; 9.8 expected; 0.14125 if exactly right) and the factors of
H39 (5.95 to 10.4); the z values of H38 were taken as stored. Its status: a scoped positive
result, held for generalisation. Three points:

* **NR-01.** A shared reference does not preserve the sign of a difference in general:
  `D_R = D_T − 2 E[(B − A)(R − T)]`, with a counterexample in which the order flips. The
  sentence of the frozen protocol that rules about the side of 1 "are not affected to first
  order" holds only under conditions this run does not establish, and the distance of
  `discrete-4096` from the reference is not a bound on the reference's error. Recorded below the
  outcome of the protocol (appended, rules above unchanged); N-72 and items (3) and (4) of the
  self-critique are worded after it.
* **NR-02.** H38 covers the pair `optimal-64` / `discrete-16` only, and H39 shows convergence
  towards the same finite reference, not its accuracy against the exact filter. Asked for: both
  pairs against the simulated bit value with a paired proper-score difference, several
  independent references of both families, and exact short plans as a positive control.
* **NR-03.** The 40 cells share eight base settings and the 80 classifications share one model
  and design, so they are not independent; four times the particles is not equal run time;
  twelve of twelve is not a statement about calibration; no universal threshold of the effective
  number of components is claimed; H30 is weaker than full monotonicity. The scratch runs on the
  settings of R38 are only partly stored in reproducible form: no sign of improper use of data,
  but a limit of provenance.

What follows for the next run is collected, unregistered, in `docs/R40_DESIGN_NOTES.md`. No
verdict of R39 changes. The automated review of the pull request, if one runs, covers the diff
only.

**Automated review and merge (2026-12-11 and 2026-12-14).** The Codex review bot reviewed pull
request #13 at `c117b2f` when it was marked ready: code review completed, no findings (its state
block: `has_any_findings` false); no security review was run. Like the reviews of #11 and #12 it
covers the diff, not the statistics. The pull request was merged with a merge commit (`264d2cc`);
the registration `1a5b211` and the results `b671815` are ancestors of `main`, the chains of all
six rounds pass there, and CI on `264d2cc` passed 8 of 8 jobs.

Mutants M85–M87 (`paired.py`: `sign_test` with the one-sided tail as its p-value, with tied
sessions kept in the binomial count; `spearman` with the lowest instead of the average rank for
tied values) and M88–M89 (`hybrid.py`: the effective number of components of the discrete
filter after the cut; the inverse of the largest weight), each with the expected verdict
`relation`, M88 and M89 also with `survives` for the hybrid suite of R37; 89 in total.

Not checked in R39: any base setting outside the eight and any noise factor outside the five;
`N` other than 16 and 64 for the rule of N-71, and plan lengths other than 200; a derivation of
the threshold; equal run time; a sampled filter with more than four times the particles as a
candidate; the bootstrap proposal (not run in this round); the written bit (not scored in this
round); an exact or cross-family reference on long plans beyond the forty sessions of H39;
planning and parameter estimation in the hybrid model; any instrument.

## 14. R40 transfer test of the hybrid line's self-diagnosis rule: twenty new base settings, two new N, scored against the simulated bit (2026-12-15, same-family)

Protocol `docs/HYBRID_TRANSFER_PROTOCOL.md`, runner `scripts/hybrid_transfer.py` with its tests
and the exploration on twenty pilot base settings (`docs/HYBRID_TRANSFER_EXPLORATION.json`) were
committed together in `73b049b`; the draft with every rule (`c70889e`) and the runner tests
(`a53fe1f`) precede it, and the cluster-level tests the rules use were added to `paired.py`
before both (`6878e16`: `sign_flip_test`, `cluster_t_test`, mutants M90–M95). No filter had run
on any of the twenty registered base settings. The registered run happened at `73b049b` itself
in a clean worktree (48 minutes on four cores, 193 CPU-minutes); the results file was committed
alone in `7a0dbc3`, the direct child of the registration (`verify_preregistration.py --chain
r40`: C1–C5 pass, nothing else differs between the two commits). External time anchor (GitHub
activity log of the branch): the registration was pushed at 2026-12-15T22:54:12Z, the run
started at 22:54:18Z and ended at 23:42:35Z, the results were pushed at 23:42:49Z. As before, no
log can show that no figure of the registered seed was seen before the rules were written; the
protocol lists what was seen instead.

**What this registration is worth.** R40 was built from the design notes after R39
(`docs/R40_DESIGN_NOTES.md`) and answers three of their points. (1) The rule of R39 (`discrete-N`
ahead of `optimal-4N` exactly if `E_N < 9 N / 16`) and its zone (`E_N <= N / 4`) are carried over
*unchanged* to new ground: `N` = 32 and 128 instead of 16 and 64, and half of the base settings from
a wider box outside the region of R38 (at least two of five parameters outside; inside and outside
are reported separately). (2) Nothing is scored against a reference filter: every Brier score is
taken against the simulated bit, which removes the shared-reference problem of NR-01 by
construction, at a price in power the protocol measured beforehand. (3) The unit of inference is the
base setting, not the cell: four cluster tests with an exact sign-flip p-value over the twenty base
settings, one Holm family, and the noise level alone as a baseline that the rule has to beat (H45).
A positive control on short plans, where the exact filter runs, checks that the scoring against the
bit is unbiased, and voids every verdict if it is not. The rules were fixed before any Brier score,
difference or verdict of the design was computed (a scan of `E_N / N` alone on pilot base settings
set the number of base settings and the pooling over `N`; protocol, *What was seen*, items 2 and 3);
the stated probabilities after an exploration on pilot base settings. All six predictions were
confirmed, with the control passed. The stated probabilities expected 4.5 confirmations; their Brier
score is 0.150 (a constant 0.5 scores 0.25, exactly right probabilities would expect 0.100), 0.135
of it from H46, stated at 0.10.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-75 | Scored against the simulated bit, the self-diagnosis rule of R39 transfers, pooled over twenty new base settings (ten of them outside the region it was fitted in), to `N` = 32 and 128, with the base setting as the unit: six predictions, six confirmed. Outside the region on its own, only the rule's "ahead" side, equal `N` and the zone are shown (N-77; self-critique 1). Design: twenty base settings from a seed fixed with the rules (ten by the drawing rule of R38, ten from a wider box with at least two of the five parameters outside R38's ranges; even indices with reference readings; digest in the frozen protocol, recomputed by the verifier), each at the noise factors 0.35, 0.7, 1.4, 2.8, 5.6 and 11.2: 120 cells. Campaign L: 1000 sessions of 100 readings per cell, `discrete-32`, `optimal-32`, `optimal-128`, `discrete-128`, `optimal-512`, Brier score against the bit. Campaign S: 500 sessions of 12 readings per cell with the exact filter as well. | 6 CONFIRMED, 0 REFUTED | `docs/HYBRID_TRANSFER_RESULTS.json`; chain `r40`; the test re-derives every verdict and every stored block from the cell figures with code written again (own Holm, own exact sign-flip test by meeting in the middle, own t tail by numerical integration), compares the stored base settings with the protocol's table, and recomputes one cell of campaign S in full and the two filters with 32 components of one cell of campaign L over all 1000 sessions |
| N-76 | Where the rule says "ahead", the discrete filter is ahead; where it says "behind", the sampled filter with four times the particles is; with equal numbers of components the discrete filter is ahead. Cluster values (mean `z` per base setting): `ahead` positive in 20 of 20 base settings (sum +56.1, p = 2 / 2^20; H42), `behind` negative in ten of the eleven base settings that have such cells (sum −36.6, p = 0.0029; H43), `equal` positive in 20 of 20 (sum +136.3, p = 2 / 2^20; H44); the t-tests agree. Cell by cell (Holm over 120 cells per pair) the pair `32` is decided "ahead" / "behind" / not in 17/0/3, 15/0/5, 12/0/8, 7/1/12, 3/7/10 and 0/10/10 cells from level 0.35 to 11.2, the pair `128` in 4/0/16, 5/0/15, 6/0/14, 2/0/18, 0/0/20 and 0/3/17. At equal `N` the discrete filter is decided ahead in 111 (`eq32`) and 108 (`eq128`) of 120 cells and behind in one (`s16/x11.2`, z = −2.86). The zone holds: 148 of the 240 (cell, N) have `E_N <= N / 4`, none is decided "behind", 64 are decided "ahead" (H47). The differences are small in size: the mean Brier difference of pair `32` over the base settings runs from +1.25 % of the score at level 0.35 to −1.39 % at level 11.2, that of pair `128` from +0.32 % to −0.12 %, and at equal `N` (where the discrete filter took about 2.6 times as long as the sampled one) from +4.65 % to +1.96 % (`eq32`) and from +1.26 % to +0.76 % (`eq128`), each as a share of the mean Brier score of the discrete filter (post hoc). | H42, H43, H44, H47 CONFIRMED; sizes post hoc | campaign L, `clusters`, `diagnostic` |
| N-77 | The rule beats the noise baseline, but narrowly and not stratum by stratum, and it is not without exception. Where the two disagree, the rule always says "ahead" at a level where the baseline (noise factor below `sqrt(N / 8)`) says "behind"; `delta_c` is defined in 14 base settings, positive in ten, sum +5.98, p = 0.0161 against a Holm limit of 0.05 (H45). Per stratum, reported without a verdict: inside p = 0.063 (six contribute), outside p = 0.20 (eight). Among decided cells the rule has a balanced accuracy of 0.963 (`N` = 32: 53 of 54 "ahead", 17 of 18 "behind") and 1.0 (`N` = 128: 17 of 17, 3 of 3 -- three is the registered minimum) (H46). The two exceptions lie in the outside stratum: `s12/x2.8` (`E_32 / 32` = 0.586, within 5 % of the threshold, decided "ahead", z = +4.18) and `s17/x11.2` (0.428, decided "behind", z = −3.34). So R39's "without exception where the side is settled" (N-71) does not carry over for `N` = 32: no threshold classifies all 72 decided cells (the best, any threshold above 0.4247 `N` up to 0.4277 `N`, gets 71; 0.5 `N`, 9/16 `N` and 0.6 `N` get 70), while for `N` = 128 any threshold from 0.257 `N` to 0.653 `N` classifies its 20. Post hoc: the baseline, too, has a balanced accuracy among decided cells of 0.907 (`N` = 32; 44 of 54 and 18 of 18; inside 0.896, outside 0.917, above the rule's 0.900 there, though by count 31 of 36 against the rule's 34 of 36) and 1.0 (`N` = 128), so it would have met the limit of H46 as well. Neither H46 nor H42 separates the two (the baseline's own "ahead" cluster value is positive in 20 of 20 base settings, sum +66.97); H43 and H45 do: the baseline's "behind" cluster value is negative in only 11 of 20 (sum −14.14, p = 0.27), and H45 rests cell by cell on ten decided cells of `N` = 32 (nine as the rule says). On all 120 cells the point estimate lies on the rule's side in 104 and 108, on the baseline's in 95 and 93. Spearman between `E_N / N` and `z`: −0.76 and −0.61. | H45, H46 CONFIRMED; the exceptions, the thresholds, the baseline among decided cells and its cluster values are post hoc or reported | campaign L, `reported` |
| N-78 | No bias of the scoring against the simulated bit was detected where it can be checked, and there it costs, in the median, a factor of 6 to 20 in `z`. On the short plans of campaign S the difference of Brier scores against the bit (`y`) and against the exact filter's probability (`t`) agree: 84 pooled z-tests of `y − t` (80 per base setting and pair, with standard errors of 4.0e-5 to 8.2e-4, and 4 per pair over all cells), none rejected at family-wise 0.01, largest `|z|` 2.40; pooled over all cells z = +0.93, −0.63, +0.20, +0.85 (the identity `E[y − t | readings] = 0` holds because the Brier score is proper; Gneiting & Raftery 2007, doi:10.1198/016214506000001437). Over the cells with `|z_t| > 2` the median of `|z_y| / |z_t|` is 0.085, 0.050, 0.173 and 0.082 for the four pairs. A loss of this order, measured on these 12-reading plans only, is why the verdicts are taken per base setting and one reason why 48 (`N` = 32) and 100 (`N` = 128) of the 120 cells stay undecided; small true differences near the reversal are another. By design no verdict of R40 depends on a reference filter (NR-01); the positive control asked for in NR-02 ran in every cell and detected no bias; on long plans the scoring cannot be checked directly (protocol, *Limits*). | control passed | campaign S, `control` |
| N-79 | The stated probabilities were too low for H46, and only there visibly. On the pilot base settings at a quarter of the sessions 17 (`N` = 32) and 1 (`N` = 128) cells had been decided; with four times the sessions 72 and 20 were. The forecast of 0.10 was argued from one pilot cell and did not allow for that; the projection that also pointed low had been recognised before the run as no guide to counts of single cells, and was kept as it ran. One outcome cannot show a miscalibration. | forecast score 0.150 | `forecast` in the results file; protocol, *What the exploration showed* |

**Reproduction.** The test suite recomputes on every platform of the CI matrix all 500 sessions of
`s13/x11.2` in campaign S (the exact filter and all five filters; `y` and `t` of all four pairs and
the exact filter's number of components) and all 1000 sessions of `s06/x1.4` in campaign L for
`discrete-32` and `optimal-32` (Brier scores, `E_N` and the paired difference of `eq32`), relative
tolerance 1e-9 (1e-6 for the paired difference and its standard error) on Linux with glibc, the
platform of the run; elsewhere the cell of campaign L is checked in distribution only, for the
reason in the next paragraph. The three larger filters of campaign L are not recomputed in the suite
(175 CPU-minutes for the campaign). There is no second full run: the run was at the registration
commit itself, and the runner reproduces eight stored Brier scores of R39 bit for bit
(`--replay-r39`).

**Bit for bit on one platform only (found by CI after the documentation commit `53665ae`).** On the
Windows runners the recomputed mean Brier score of `discrete-32` in `s06/x1.4` differed from the
stored one by a relative 6.9e-8 (0.029110198 against 0.029110200), against the test's tolerance of
1e-9; Linux reproduced it exactly. The cause, found on Linux: the discrete filter merges successors
whose `(x0, x, mean)` are equal as floats. Two paths that differ only in readings long past have
offset means whose gap shrinks by `bias_ar (1 - gain)` per target reading (0.43 in this cell), so
after some forty readings they are a few ulps apart, and whether they merge depends on rounding: in
session 90, at reading 51 (counted from 0), parents one ulp apart merge while three pairs of
successors one or two ulps apart stay separate. A different merge changes the random truncation that
follows, and the session continues as under another draw. One ulp up or down in every reading
changed every one of the cell's 1000 sessions (a session's Brier score by up to 0.0017) and the
cell's mean by a relative 1.4e-4, 0.006 of its standard error; perturbing `exp` and `log` inside the
filters by a relative 1e-12 changed no session by more than 1e-12, and the optimal filter, which
does not merge, kept its path under the same nudge of the readings. The readings are drawn by
`NormalDist.inv_cdf`, whose C implementation calls the platform's `log`; that is the likely route by
which they differ on Windows (not observed directly: no Windows machine was used). The stored
figures come from one run on one platform and are not affected; a run elsewhere would be another
realisation of the truncation in some sessions, a difference far inside the sampling error (here
3e-6 of a standard error). The test now checks the cell to 1e-9 on Linux with glibc and within one
standard error elsewhere, and a new test pins the mechanism: one ulp more in every reading changes
the path of `discrete-32` in at least five of ten sessions and that of `optimal-32` in none.

**Independent reading of the runner (before any figure of the run existed).** While the
registered run was computing, a separate read-only pass (same model family, no filter run, no
results file) compared the frozen protocol with the runner sentence by sentence: the sides, the
zone and the baseline with their strictness, the signs of the pairs, the four Holm families and
their levels, the four cluster values, H42–H47, the control with its VOID rule, the drawing of
the base settings, the random streams, the scores, and the diff since the draft (only the stated
probabilities changed in the runner). No rule differs from the code. Three points of the
reporting list are not met by the runner as written (protocol, *Deviations*): the forecast score
would have been missing had the control failed; the baseline's accuracy among decided cells is
not stored (computed afterwards from the stored table); the power comparison of campaign S is
stored as raw lists. Places where the wording leaves a choice and the runner takes one: draws
are rounded to four significant digits and "outside" is judged on the rounded values against
closed intervals, without the offset's autoregression; a base setting whose cluster value is
exactly zero still contributes; the t-tests form their own Holm family at 0.05; H47 looks at the
rule's pair of each `N` only; a cell whose 1000 session differences were all identical would be
"decided" with a stored `z` of 0 (unreachable here; no cell has a standard error of zero).

**Self-critique (same day, before the pull request was updated).** (1) The transfer is shown for the
two sides of the rule pooled over both `N`, and for equal `N`; it is not shown stratum by stratum
for "behind" and for the comparison with the baseline: outside, only three base settings reach the
"behind" side (p = 0.25) and the rule's advantage over the baseline is not significant there (p =
0.20). What holds outside the region is "ahead" and "equal" (p = 2 / 2^10 each) and the zone. (2)
H45 passed with p = 0.016 on 14 base settings, four of them negative, and per cell it rests on ten
decided cells; it is the weakest of the four tests and the one the self-diagnosis claim most depends
on. (3) H46 passed at its minimum for `N` = 128 (three cells decided "behind") and would have passed
for the noise baseline too; it is not evidence for the rule over the baseline, and neither is H42
(the baseline's "ahead" side passes the same test, post hoc); H43 and H45 are. (4) Two decided cells
contradict the rule, so the threshold of R39 is a good empirical rule here, not a boundary; no
threshold is derived and none is claimed. (5) The effects are small: for the rule's pairs at most
about 1.4 % (`N` = 32) and 0.3 % (`N` = 128) of the Brier score against the bit, at equal `N` 0.8 %
to 4.7 %; shares of a score that contains the variance of the bit itself. The verdicts say on which
side a filter is, with sessions as replication; they do not say that the difference matters for any
use. (6) "Four times the particles" is not equal run time: the sampled filter of each of the rule's
pairs took 1.32 and 1.46 times as long as the discrete one, at equal `N` the discrete filter about
2.6 times as long as the sampled one (one machine, one run). (7) The cluster tests assume
independent base settings (true by construction) and cluster values symmetric about zero under the
null hypothesis (an approximation for means of `z`); H46 and H47 count cells and carry no sampling
theory. (8) The stated probabilities were set after the exploration on pilot base settings, with the
parameter values of the registered base settings printed in the protocol; N-79. (9) The scoring
against the bit is checked on 12-reading plans only; on 100 readings it rests on the identity and on
the simulation drawing the bit from the model the filters assume. (10) The DOIs cited in the
protocol (Gneiting & Raftery 2007; Ibragimov & Mueller 2010; Bakirov & Szekely 2006) were confirmed
in publisher and index records found by web search; doi.org was not reachable from the session.

**Second reading, of the texts (after the documentation commit `53665ae`).** A separate read-only
pass (same model family) recomputed about 125 quoted figures from the results file and read this
section, the README, the outcome section of the protocol, the CHANGELOG and the history row for
statements the tests do not carry. The figures reproduced except one rounding (Spearman for `N` =
128 is −0.6149 and had been written −0.62). Corrected after it: "before any figure of the design was
seen" (a scan of `E_N / N` alone had set the number of base settings and the pooling); "transfers
... outside the region" without the restriction that outside only "ahead", equal `N` and the zone
are shown; "about a hundredth of the Brier score" for all differences (it fits pair `32` only; pair
`128` stays below 0.4 %, the pairs at equal `N` reach 4.7 %); the factor of 6 to 20 in `z`, which is
a median over cells of the 12-reading plans, and its use as the whole reason for the undecided
cells; "unbiased, so no verdict depends on a reference filter" (the design removes the reference;
the control detected no bias); the band of best thresholds (above 0.4247 `N` up to 0.4277 `N`, not
0.425 to 0.427); "six doublings" (five); the count of negative controls (24 broken histories and one
intact one, not 25); "every score" of R39 against a reference (its H38 was scored against the bit);
the run-time sentence of item (6); and the baseline among decided cells per stratum, promised by
deviation 2 and missing (outside, its balanced accuracy is 0.917 against the rule's 0.900). Added
from it, post hoc: H42 does not separate the rule from the baseline either; H43 and H45 do. No
verdict and no stored figure is affected.

Mutants M90–M95 (`paired.py`: `sign_flip_test` with strict exceedance, one-sided, without tolerance;
`cluster_t_test` with `k` degrees of freedom and with the population spread; `student_t_two_sided`
with the arguments of the incomplete beta function swapped), each with the expected verdict
`relation`; 95 in total.

Not checked in R40: any base setting outside the twenty, any noise factor outside the six; `N` other
than 32 and 128 for the rule, and plan lengths other than 100; a derivation of the thresholds; equal
run time; the bootstrap proposal; the written bit; the unbiasedness of the scoring on long plans
beyond the identity; bit-for-bit reproduction on platforms other than Linux with glibc; planning and
parameter estimation in the hybrid model; any instrument.

Cross-family review of R40 (2026-12-16, GPT-6.2 round R1 via 007acc2, at `c9b93db`; static plus
own arithmetic, the 1492 tests and the simulation were not re-run there). Verdict PASS_SCOPED for
the arithmetic, P1 for statistical generalisation. Confirmed: coverage 92/240 = 0.3833333 and
selective accuracy 90/92 = 0.9782609, which are two separate quantities and are reported separately.
Scoped: H45 (p = .0161 over 14 contributing settings) does not hold within either stratum alone
(outside p = .20, behind p = .25 over 3 settings) and is not a general proof; H46/H47 are
descriptive; the counterexamples s12/x2.8 and s17/x11.2 stay in the record and are not excluded
post hoc. New, NR-STAT-SIGN-01: a zero mean does not imply sign symmetry, and the sign-flip test
needs symmetry. Exact counterexample: X = +1 with probability .9 and X = -9 with probability .1
(E[X] = 0), n = 20; all twenty values are +1 with probability .9^20 = 0.1215767, and then the
two-sided sign-flip p-value is 2/2^20, so the test rejects a true null at least that often at a
nominal .05 (the review's full count, 0.1239627, was recomputed by a separate script on the Vero
side). The protocol names symmetry as an assumption (see `HYBRID_TRANSFER_PROTOCOL.md`); R40 does
not test it, and no R40 verdict is a claim beyond symmetric cluster values.

Addendum (2026-12-22): the exact sign test, which needs no symmetry, gives p = 0.180 for H45 on the same fourteen
values. R41 (section 15) asks the question again on 64 new base settings.

## 15. R41 contest between the self-diagnosis rule and the noise level: 64 new base settings (2026-12-22, same-family)

Protocol `docs/HYBRID_CONTEST_PROTOCOL.md`, runner `scripts/hybrid_contest.py`, its tests and the exploration on 64
pilot base settings were committed together in `b9b597c` (draft with every rule: `b85f36a`; the statistics were added
before both: `f9d0787`). The run happened at `b9b597c` in a clean worktree (05:50:45Z to 06:46:39Z, 223 CPU-minutes);
the results file was committed alone in `824e18f`, the direct child of the registration (chain `r41`: C1–C5 pass). A
first attempt was lost to a restart of the machine before it had written anything; the repetition used the same commit,
seed and rules (protocol, *Deviations*).

**Why.** The cross-family reviews of R40 named a gap: the sign-flip test assumes that cluster values are symmetric about
zero, and a mean of zero does not imply that (NR-STAT-SIGN-01). Read again without the assumption, H45 of R40 -- the only
registered test in which the rule had to beat the noise level -- gives p = 0.180 in the exact sign test on the same
fourteen values, against 0.016 in the sign-flip test. R41 asks that question again with a test that needs no symmetry,
on 64 new base settings, all outside the region of R38, and only in cells where rule and baseline disagree or where the
rule is suspected to fail. The cells are selected by `E_N` from pilot sessions with their own random streams.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-80 | The rule beats the noise level, for both numbers of particles, outside the region it was fitted in, without an assumption of symmetry. Where rule and baseline (noise factor below `sqrt(N / 8)`) disagree, the rule is right in 45 of 55 base settings for `N` = 32 (p = 2.1e-6) and in 46 of 55 base settings for `N` = 128 (p = 4.3e-7). This alone would not show that `E_N` adds information: rule and baseline disagree almost only where the rule says "ahead" (120 of 127 and 87 of 98 cells), and in these cells a constant "ahead" does as well (47 of 55 and 42 of 55 base settings; over all cells in which the constant and the baseline differ it does not, 30 of 64 and 38 of 64, p = 0.71 and 0.17; post hoc). A supplement fixed after the registration and before the results existed therefore compares the rule with the cut-offs on the noise level from that of the baseline upwards, "always ahead" included; lower ones were not tested, because not all of their cells were evaluated. The rule wins each comparison (largest p 8.2e-5 for `N` = 32 and 0.0013 for `N` = 128). The contest is won well below the threshold: in the contest cells with `E_N` below `3 N / 8` the rule is right in 38 of 38 and 36 of 38 base settings (post hoc). | H48, H49 CONFIRMED; supplement holds for both `N` | `docs/HYBRID_CONTEST_RESULTS.json`; `scripts/hybrid_contest_supplement.py` (SHA-256 published in pull request 15 while the run was computing) |
| N-81 | Where the rule says "behind", the sampled filter with four times the particles is ahead: in 31 of 31 base settings for `N` = 32 (p = 9.3e-10) and, not registered, in 22 of 24 for `N` = 128 (p = 3.6e-5). R40 had three base settings outside the region of R38 on that side. The cells well above the threshold carry this: from 3/4 of `N` upwards the sampled filter is ahead in 24 of 24 and 15 of 16 base settings, between 9/16 and 3/4 of `N` in 17 of 25 and 10 of 15 (p = 0.11 and 0.30, post hoc), and three decided cells there go against the rule. | H50 CONFIRMED | as above |
| N-82 | Near its threshold the rule is not shown to be right (just above it: N-81). In the band from `3 N / 8` to `9 N / 16` the discrete filter is ahead in 18 of 30 base settings for `N` = 32 (p = 0.36) and in 16 of 24 for `N` = 128 (p = 0.15, not registered). The first was expected (stated at 0.15); its t-test, reported without a verdict, gives p = 0.046 in favour of the rule. It is not evidence against the rule either: the interval of the share, 0.41 to 0.77, contains one half and values well above it. A lower threshold is not shown to be better: chosen afterwards on the same evaluated cells, the best one puts 184 of 207 cells on the right side instead of 179 for `N` = 32 (near 0.436 `N`) and 123 of 149 instead of 122 for `N` = 128 (near 0.559 `N`). | H51 REFUTED, not against the rule | as above |
| N-83 | For `N` = 32 the order holds at equal run time (`N` = 128 was not tested at equal time). Against `optimal-96`, which takes as long as `discrete-32` in this implementation (0.0082 and 0.0083 s per session), the rule is right in 48 of 55 (contest), 29 of 31 (behind) and 26 of 30 (band) base settings. In the band the discrete filter is thus ahead at equal time, while against four times the particles that stays open. Descriptive: no prediction was registered, and the time is that of one pure-Python implementation on one machine. | reported | as above |
| N-84 | The gain is small. Following the rule instead of the baseline saves in the mean 0.68 % (`N` = 32) and 0.18 % (`N` = 128) of the Brier score in the cells where they disagree, less over a whole grid of noise levels. Where the rule says "behind", the sampled filter saves 1.6 % and 0.30 % in the mean, at most 8.1 % in a single cell. Single cells settle the side in about half of the evaluated cells for `N` = 32 (101 of 207, four of them against the rule; 45 of the 127 contest cells) and rarely for `N` = 128 (12 of 149; 1 of 98) (post hoc, Holm per `N`). | reported | as above |

**What changes for R40.** H45 keeps its registered verdict, but it rested on the symmetry of fourteen values; the
statement it was meant to carry now rests on H48, H49 and the supplement. H42, H43 and H44 are rejected by the exact sign
test as well (p = 1.9e-6, 0.0117 and 1.9e-6, same Holm family). The post hoc suspicion from R40 that the rule fails for `N`
= 32 outside the region of R38 (3 of 8 base settings) was wrong: eight base settings were too few.

**Self-critique.** (1) The sign test counts base settings. It says that the rule is right in more than half of them, not
by how much; median and mean stand next to every count. (2) "More information than the noise level" means: than a single
cut-off on the noise factor at or above that of R40, on the six levels of this design. A predictor built from noise, switching rates and drift
together was not tried and could do as well as `E_N` or better. (3) The supplement is not registered: it was fixed
after the exploration had been seen, and its answer on the pilot settings was known. What it had not seen are the
registered base settings. (4) With base settings split by reference readings, H48 has 26 of 28 positive with them and 19 of
27 without (p = 0.052, post hoc): without reference readings the statement for `N` = 32 is not shown on its own. (5) All
three confirmed predictions had been stated at 0.85 or more after an exploration of the same kind on pilot settings; the
run confirms them on new ground, it did not put them at much risk. (6) All base settings lie outside the region of R38 and
inside one declared box; `N` = 32 and 128, 100 readings, one cycle shape. (7) `E_N` was averaged over 60
sessions of 100 readings; how often the average of a single session lands on the right side was not tested. (8) The
independent readings of the registered code and of these texts came from the same model family; the second one corrected the
scope of the supplement, the statement on the cells just above the threshold and the account of the lost run.

**Reproduction.** The test suite derives every verdict, share, median, the selection of the cells, the control and the
supplement again from the stored cell figures with code written separately (exact rational arithmetic for the binomial
tails), recomputes all 1000 sessions of one selected cell and its pilot value from the registered streams (Linux), and
checks the main figures quoted here against the results file. There is no second full run.

Mutants M96–M99 (`paired.py`: `median_interval` and `share_interval`); 99 in total.

Not checked in R41: other `N`, plan lengths other than 100, noise factors outside the six levels, base settings outside the
box; a predictor from several parameters at once; a lower threshold on new ground; the written bit; the unbiasedness of
the scoring on plans longer than 12 readings beyond the identity; platforms other than Linux with glibc; any instrument.

## 16. R42 merging against sampling (2026-12-28, same-family)

`src/atomic_information_lab/hybrid_merge.py`; protocol `docs/HYBRID_MERGE_PROTOCOL.md`, runner `scripts/hybrid_merge_campaign.py`, its
tests and the exploration on 64 pilot base settings were committed together in `9106a62` (drafts `dd8f6bc` and `9b802a2`; the separate
evaluation of the results in `71a29cf`). The run took place at `9106a62` in a clean worktree (10:36:34Z to 11:24:18Z, 191 CPU-minutes);
the results file was committed alone in `1dade6b`, the direct child of the registration (chain `r42`: C1–C5 pass).

**Why.** R37 to R41 compared particle filters with each other for five rounds and derived a rule for choosing between two of them. No
round asked whether sampling is needed at all. For this model it is not: given the bit path the offset has the same variance on
every path, so the posterior is a set of weighted points on four lines, and close points can be merged.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-85 | Merging points that lie within `width` conditional standard deviations into at most two, which keep mass, mean, variance and third moment, gives a deterministic filter for sessions of any length with a proven bound: one merge costs at most `K width**4 / 3072` in total variation (`K` = 2.8006), the mean error over sessions drawn from the model grows at most linearly in their length, and at most `8 (1 + 1 / (width sqrt(P_t)))` components are left. The bound is loose and says nothing about a single session. | proof in the module; checked numerically against the exact and the point-mass filter | `hybrid_merge.py`, `tests/test_r42_merge.py` |
| N-86 | It is far more accurate than the largest sampled filters of R40 and R41, and faster. `merged-w1` is closer to the reference in 64 of 64 base settings against each of them; the median gain in squared error is 6.06 (5.36 to 6.47) orders of magnitude against `discrete-128` and 6.63 (6.35 to 7.11) against `optimal-512`. It is in all 64 base settings both more accurate and faster than `discrete-128` and `optimal-512` (time: this pure-Python implementation, not registered). The error falls with the width as the theory says, order 3.99 (3.79 to 4.09). Post hoc the first statement holds against every particle filter used so far, also `discrete-4096`: closer in 64 of 64 base settings and 125 times faster. | H52, H53 CONFIRMED | `docs/HYBRID_MERGE_RESULTS.json`, `tests/test_r42_results.py`, chain `r42` |
| N-87 | A filter from the textbooks (one Gaussian per pair of bits, Kim 1994) already beats the largest sampled ones of R40 and R41 for the current bit: 56 of 64 base settings against `discrete-128` (p = 5.6e-10) and 61 of 64 against `optimal-512` (p = 4.7e-15), median gain 1.4 and 2.1 orders, at a small fraction of the run time. The mean over the noise levels carries this; from the lowest to the highest level it is closer than `discrete-128` in 11, 14, 28, 43, 59 and 62 of 64 cells (post hoc). At low noise it is no replacement, `merged_filter` is. Nor is it better than any number of particles: against `discrete-1024` it is closer in 39 of 64 base settings (p = 0.10, undecided), against `discrete-4096` in 22 of 64 (post hoc). | H54 CONFIRMED | as above, `docs/HYBRID_MERGE_SUPPLEMENT.json` |
| N-88 | The two outer zones of the advice of R41, which had been read off its data, hold on 64 new base settings: the discrete filter is closer than the sampled one with four times the particles below 3/8 in 284 of 287 and 316 of 321 cells, from 3/8 to 3/4 in 28 of 52 and 21 of 33, from 3/4 upwards in 3 of 45 and 4 of 30 (`N` = 32 and 128). Whether 9/16 is the right cut stays open: H51 of R41 (18 of 30) and H57 here (15 of 26, p = 0.56) are both undecided for `N` = 32. For `N` = 128 the discrete filter is ahead in 13 of 15 base settings of the band (p = 0.0074, not registered). | H55, H56 CONFIRMED; H57 REFUTED, not decided | as above |
| N-89 | A single session usually tells the side. By the session's own `E_N` the discrete filter is closer in 99 % of the sessions of the low zone, the sampled one in 83 % (`N` = 32) and 73 % (`N` = 128) of those in the high zone (median base setting). | H58 CONFIRMED | as above |
| N-90 | The reference is trustworthy at this level. Control: largest difference to the point-mass filter 6.6e-9, to the exact filter 6.8e-10, largest `|z|` of 18 tests 1.82. The point-mass filter knows neither paths nor components, and measured against it alone the order of the error is 4.02. | control passed | as above |

**What changes for R37 to R41.** Their verdicts stand: they compare particle filters with each other, and those comparisons were right. Their
practical use shrinks. For this model the answer to "which particle filter?" is "none". The rule on `E_N` stays useful where
sampling cannot be avoided: several continuous quantities, or noise that depends on the bit.

**Self-critique.** (1) Five rounds without an outside opponent are the real defect found here. Comparing only within one family is the known way to
overstate progress (McGreivy & Hakim 2024, arXiv:2407.07218, on weak baselines); from now on a round on methods names the strongest
simple competitor first. (2) The reference belongs to the family of the winner. Only the point-mass filter is independent, with one session per cell.
(3) The predictions were made after an exploration of the same kind; at stated probabilities of 0.93 and more, five of the seven were
hardly at risk. (4) Six orders of magnitude in the squared error sound larger than they are in use: the root mean squared error falls from 0.011 to
2.1e-5, and an error of 0.011 in a probability rarely changes a decision. The gain in practice is speed, determinism and a likelihood without sampling noise.
(5) Everything rests on one continuous quantity with a variance that does not depend on the path. (6) No claim of novelty: every
ingredient is known (module text).

(7) The protocol called its opponents the best sampled filters of R37 to R41; they were not, larger ones had been
used as references. The supplement repairs this after the fact, with one session per cell.

**Reproduction.** The test suite derives zones, verdicts, medians, the control and every table row of the protocol again from the stored
cell figures with separate code, and recomputes one cell from the registered streams (Linux). There is no second full run.

Mutants M100–M105 (`hybrid_merge.py`).

Not checked in R42: other plan lengths than 100 and 12; widths other than 1/16, 1/2, 1 and 2; unknown parameters (the filter is given the true ones);
models with more than one continuous quantity; `E_N` rules for other `N`; any instrument.

## 17. R43 planning with STOP in the hybrid model (2026-12-28, same-family)

`src/atomic_information_lab/hybrid_plan.py`, `scripts/hybrid_planning.py`, `docs/HYBRID_PLANNING_RESULTS.json`. Deterministic
figures on a declared grid of 54 cases (18 variants of the default model, one to three readings); no prediction was
registered and no statement about other models follows. It closes the gap named in R37 ("planning in the hybrid model").

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-91 | Merging makes planning in the hybrid model affordable, and the values are right to the accuracy stated. One reading ahead they agree with Simpson integrals over the path sum to 3e-8, a fixed plan of two readings to 1e-5; with a free choice after the first reading both rules have kinks to integrate and agree to 2e-3. Each stored value was computed on two grids: the largest relative difference is 1.7 % (offset variance 1/16, three readings, the greedy rule, whose value jumps where the rule changes its mind), and below 0.6 % in the other 53 cases. The value of the two-step rule equals the average loss of 1500 simulated sessions within 3.5 standard errors. | confirmed by independent computation | `tests/_hybrid_plan_oracle.py`, `tests/test_r43_plan.py`, `tests/test_r43_results.py` |
| N-92 | A one-step rule cannot see the use of a calibration. Before the first target reading the offset is independent of both bits, so a reference reading carries no information one step ahead (proof in one line; for the written bit it is a pure cost). With two readings left, the best rule starts with the reference in all nine cases with an offset variance of 1 or more and in none of the nine below. The greedy rule loses 1.3 % to 3.4 % at offset variances 1 and 4; at 16 it stops at once, at a loss of 0.25 where 0.08 to 0.16 is possible. It also fails once where the offset is nearly known: at variance 1/64 and doubled noise it prefers the precise action and loses 17 % with two readings and 25 % with three. | measured on the grid; first sentence exact | as above |
| N-93 | With three readings the best order is to read first and calibrate afterwards. The best rule starts with the target in all 18 cases, and the best fixed plan is fast, reference, fast in the 15 cases with an offset variance of 1/16 or more. At variance 1 and default noise, starting with the reference costs 2.9 % more. Therefore the two-step rule, which plans for the two readings it sees, is worse than the greedy one there: it loses 1.7 % to 2.9 % for offset variances from 1 upwards and nothing measurable (below 1e-4) up to 1/4. A deeper look-ahead is not a safe replacement for the full depth. | measured on the grid | as above |
| N-94 | Looking at the data is worth 2 % to 20 % of the loss of the best fixed plan with three readings, most (12 % to 20 %) where the offset is nearly known. With two readings and an offset variance of 1 or more it is worth less than 0.1 %: both readings are then needed, whatever the first one says. | measured on the grid | as above |

**Self-critique.** (1) At most four readings, and three in every figure: the order "read, calibrate, read" says nothing about long
sessions. (2) One objective (`alpha` = 0.5, price of energy 0.012, no retention price) and one set of three actions; energies, back-action
and noise are invented. (3) The first version of N-92 said that the greedy rule never starts with a reference reading in any
model. That was wrong: a reference reading also acts on the bit, and with a strong decay it can pay to erase the
current bit in order to know it (`tests/test_r43_plan.py` keeps the example). (4) The parameters are taken as known.

Mutants M106–M111 (`hybrid_plan.py`).

Not checked in R43: horizons beyond three on the grid; other objectives and catalogues; planning with unknown parameters; the
robustness of the best rule against a wrong model.

## 18. A flag decided by the last bit (2026-12-28, found by the simulated math library, repaired)

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-95 | The flag `converged` of `likelihood_profile.py` depended on the last bit of `exp` and `log`. Every point of a profile is searched from two starts and the lower value wins (N-44). It also won if it was lower by rounding alone, 1e-12 relative, and then a search that was stuck took the flag from one that had converged. With two simulated math libraries the flags changed at up to 7 points of a profile, in five of the ten profiles of the published table, and one published figure changed with them: the upper plateau of `error:fast` was 0.804, 0.709 or 0.618. Intervals and session counts were the same everywhere. | defect, repaired | `tests/_fuzzy_libm.py`, `docs/PROFILE_LIKELIHOOD.json`, mutant M112 |

**Repair.** Two values within the tolerance of a converged search (1e-10 relative) are the same minimum, and the converged run counts. A stuck value that is
lower by more still wins and is still reported as stuck. The published table was computed again: 3 of 341 points are flagged instead of 18, every other
figure agrees with the old table to 1e-9. With the two simulated libraries all ten profiles now give the same figures; the only flag that
still differs is that of `k01` = 2.275. The three are `k01` = 2.275, `error:precise` = 0.147 and `bias_flip` = 0.381, where the minimum is not attained (N-40).

**Self-critique.** The first version of this finding said that no published figure depended on the flag. That had been checked for one of the ten profiles;
the check of the other nine refuted it. What the last bit still decides: at a point where both searches are stuck the value itself can differ (`k01` = 2.275: 8e-5 relative).
Such points are flagged and enter no figure.

## 19. R44 estimating the hybrid model from its readings (2026-12-28, same-family)

`src/atomic_information_lab/hybrid_fit.py`, `scripts/hybrid_fit_campaign.py`, `docs/HYBRID_FIT_PROTOCOL.md`, `docs/HYBRID_FIT_RESULTS.json`. H59 to H68 were
registered with stated probabilities in `96a924e` (base seed 4420261228); the results file was committed alone in `ee3a4ea`, the direct child of the registration
(chain `r44`: C1–C5 pass). 64 new base settings at three noise levels, 192 cells, each with 24 sessions of 100 readings, all five parameters unknown and every
search started from the same guess. The control passed: largest error of the judge 1.1e-4 nats, largest `|z|` of 15 tests 2.72.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-96 | Maximum likelihood with the deterministic filter estimates the hybrid model about as well as the large-sample law says. The loss of 24 sessions is 0.116 nats per fresh session, 1.117 (0.987 to 1.247) times `d / (2N)`; 95 % likelihood-ratio intervals cover in 95.6 % (94.3 % to 97.0 %). The search missed a higher maximum by more than 0.1 nats in one cell of 192. | confirmed as registered (H59, H62, H64) | `docs/HYBRID_FIT_RESULTS.json`, `tests/test_r44_results.py` |
| N-97 | One Gaussian per value of the bit is enough for estimating, the linear model is not. The estimate of `one-gaussian` costs at most 0.25 nats of the training log-likelihood in 188 of 192 cells, and the square of its lasting bias is at most a two-hundredth of the variance of one session in 188 of 192. Treating the bit as linear-Gaussian noise more than doubles the mean loss (0.284 against 0.116; 55 base settings to 9). | confirmed as registered (H60, H61) | as above |
| N-98 | A guess used as a prior (`prior_sd` = 2) helps most where the readings say least. It lowers the loss from 0.116 to 0.102 (50 to 14) and halves the squared error of the written bit, from 0.0475 to 0.0217 (47 to 17). Keeping the two parameters of the start fixed at the same guess is no substitute: the loss is then 0.787 (3 to 61). Whether a guess that is wrong by a factor of 7.4 in every parameter still helps is not decided (40 to 24, p = 0.06); its mean loss, 0.107, was not higher. | confirmed as registered (H65, H66, H68); last sentence: H67 not decided | as above |
| N-99 | The number of sessions can be planned, but not from a guess. Planned from the guess it is within a factor of 2 of the number needed in 54, 64 and 63 of 192 cells (`k01`, `k10`, `bias_drift_var`); planned from the estimate of 8 sessions in 159 of 188, 154 of 178 and 178 of 184. For a standard error of 20 % the median cell needs 33, 32 and 5 sessions, 83 for `bias_prior_var` and 534 for `prior_one`. | measured, no prediction | as above |
| N-100 | The two rates have an edge in common, a ridge on which both grow without bound and only their ratio is determined. The estimate ran up this ridge in 3 of 192 cells, once to `k01` = 525 for a true 0.28, and the registered module reported it as converged, without naming the rates in `at_edge`. This one estimate refutes H63: the mean square of the errors in units of the planned standard error is 2.761 (-0.815 to 6.338) with it, 0.926 (0.758 to 1.094) without the three cells. Of all 450 planned quantities 94.9 % lie within 1.96 planned standard errors. | H63 refuted as registered; cause found post hoc; defect in the report repaired | as above; `tests/test_r44_fit.py`, mutant M131 |

**Self-critique.** (1) H63 was a mean of squares for an estimator without a finite variance in log coordinates: the pilot runs, 60 cells each, had not shown the ridge, and the
rule had no protection against it. A share within the planned interval would have been the right measure. (2) One plan of five actions repeated twenty times, one
guess, `bias_ar` and all noise and back-action values known. (3) Everything here assumes that the readings come from the model. (4) The registered
test file had a defect that CI found during the run (protocol, *Deviations*). (5) Protocol, code and evaluation come from the same model family.

Mutants M113–M131 (`hybrid_fit.py`).

Not checked in R44: readings from another model than the assumed one (a check for that is the next step); other plans, also those chosen for estimation; more than
24 sessions; estimating noise and back-action, which the module offers.

## 20. R45 does the estimated model fit its readings? (2026-12-28, same-family)

`src/atomic_information_lab/hybrid_check.py`, `scripts/hybrid_check_campaign.py`, `docs/HYBRID_CHECK_PROTOCOL.md`, `docs/HYBRID_CHECK_RESULTS.json`. H69 to H76 were
registered with stated probabilities in `38d665d` (base seed 4520261228); the results file was committed alone in `c210f69`, the direct child of the registration
(chain `r45`: C1–C5 pass). 64 new base settings, 640 cells, each with 24 sessions of 100 readings and all five parameters estimated: 192 right laboratories (three noise
levels) and seven kinds of wrong ones, four with a wrong value of a parameter that is not estimated, three with an error outside the model. The control passed: with known parameters 13 of 192
right laboratories were rejected (at most 21 allowed), and no gross error was missed.

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-101 | Both checks hold their level at this size. Simulated: 8 of 192 right laboratories rejected at 0.05 (4.2 %, 1.8 % to 8.0 %). Quick: 4 of 192, and 2.85 % (2.19 % to 3.51 %) of the 3648 data sets simulated from right models. | confirmed as registered (H69, H70) | `docs/HYBRID_CHECK_RESULTS.json`, `tests/test_r45_results.py` |
| N-102 | The simulation buys no power. Quick rejects 270 of 448 wrong laboratories, the bootstrap with a new estimate every time 268, for twenty estimates instead of one; difference per base setting 0.004 (-0.020 to 0.029). | confirmed as registered (H73) | as above |
| N-103 | Neither half of the check is enough. Without the score tests 80 of 256 wrong assumptions are found instead of 157 (0 base settings to 53), a returning offset in 2 of 64 instead of 47. With the score tests alone 43 of 192 errors outside the parameters instead of 113 (1 to 46), an odd day in 3 of 64 instead of 33. Who suspects nothing but the assumptions does better with the score tests alone: 181 of 256, at 11 of 192 right laboratories (no prediction). | confirmed as registered (H71, H72) | as above |
| N-104 | Not knowing what is wrong costs a fifth of the power: 157 against 196 of 256 for a likelihood-ratio test that knows the parameter. What is missed costs 0.212 nats per fresh session (0.175 to 0.249), twice the 0.11 that the estimation costs in a right laboratory. | confirmed as registered (H74, H76) | as above |
| N-105 | The largest score test names the wrong parameter in 136 of 157 cells, but the pooled figure hides that it fails for the back-action (2 of 22). Only ratios of back-actions can be seen when the rates are estimated, whatever the plan. The list `suspects`, added after the run, holds the wrong parameter in 151 of the 153 cells in which it is not empty, with 174 names in all; of 113 errors outside the parameters 17 make an innocent parameter a suspect. | H75 confirmed as registered; cause and repair post hoc | as above; `tests/test_r45_check.py`, mutants M142, M143 |
| N-106 | The registered module took the slopes of the score tests from difference quotients. The step was too small for a variance estimated at the lower end of its range (35 of 640 cells; figures differed between machines), too large for `bias_ar` (its score test off by up to 0.75, all others but one by at most 0.06), and no step serves a back-action next to rates of zero (rounding instead of a zero). With the derivative carried along in the filter `quick` rejects 271 instead of 270 of 448 wrong laboratories and the same 4 of 192 right ones. | defects found by CI on Windows and by following up a count that was off by one; repaired. The run once more with the corrected module gives the same eight verdicts | `docs/HYBRID_CHECK_PROTOCOL.md`; `tests/test_r45_check.py`, `tests/test_r45_results.py`, mutants M144 to M148 |
| N-107 | With 80 readings the quick check does not hold its level. Nothing speaks against that of the simulated one, which rejects 31 of 600 right laboratories with 80 to 480 readings. Of 200 right laboratories with 80 readings it rejects 11 at 0.05 and the quick one 22; with 160 readings 8 and 13, with 480 12 and 5. The score tests cause it: alone they reject 37 of 200 with 80 readings. | exploratory, no prediction | `docs/HYBRID_CHECK_SUPPLEMENT.json`, `tests/test_r45_supplement.py` |

**Self-critique.** (1) H75 pooled four kinds although the invariance behind the failure can be read off the model in one line; a rule per kind would have found it out as refuted. (2) The size of the errors was
chosen so that a knowing test finds most of them; the power says nothing about smaller ones. (3) Limits and probabilities were set after an exploration with
150 cells of the same design, so eight of eight says that the exploration was representative more than that the theory is deep. (4) One size of data; fewer readings were looked at
only for right laboratories (N-107), so the power on few readings is not known. (5) Protocol, code and evaluation come from the same model family.

Mutants M132–M148 (`hybrid_check.py`).

Not checked in R45: the power on few readings; whether score tests with another estimate of their variance (second derivatives, or simulated) find more; two errors at once; other plans; plans chosen for the estimation; real laboratories.

## 21. R46 which plan settles the parameters? (2026-12-29, same-family)

`scripts/hybrid_design_campaign.py`, `docs/HYBRID_DESIGN_PROTOCOL.md`, `docs/HYBRID_DESIGN_RESULTS.json`. H77 to H83 were registered with stated probabilities in `d7e5c1a` (base seed 4620261229); the results file was committed alone in
`9fb06cd`, the direct child of the registration (chain `r46`: C1–C5 pass). 64 new base settings at three noise levels, 192 cells, each with the information of all 51 cycles of five readings and estimates from 24 and 8 sessions for six arms.
Letters: `f` fast, `p` precise, `r` reference. The control passed: 1 of 128 right laboratories rejected (at most 14 allowed).

| ID | Finding | Verdict | Evidence |
|---|---|---|---|
| N-108 | One fixed cycle, `frppr`, does as well for all five parameters as the cycle chosen with the true parameters: 0.98 times its loss (0.84 to 1.14) from 24 sessions. A planner that chooses among these cycles by information has nothing to gain there. | confirmed as registered (H77) | `docs/HYBRID_DESIGN_RESULTS.json`, `tests/test_r46_results.py` |
| N-109 | The plan matters. A random cycle loses 1.59 (1.31 to 1.91) times as much (45 base settings to 19), `ppppr` 1.78 (1.42 to 2.24) (44 to 20). Half of the random cycles have no reference reading; the others lose 1.32 times as much (1.00 to 1.74). | confirmed as registered (H78, H79); the split is post hoc | as above |
| N-110 | For the rates alone the mixed cycle has a price: 1.29 times the loss of the cycle chosen for them (1.06 to 1.57), with a limit of 1.5. `ppppr` loses less from 8 sessions (41 to 23) and as much as the chosen one from 24 (1.03, 0.89 to 1.21; no prediction). | H81 refuted, H80 confirmed as registered | as above |
| N-111 | What settles the rates best tests the assumptions worst. A back-action of `precise` 2.5 times the assumed one is found in 18 of 64 laboratories with `frppr` and in 2 with `ppppr`; a noise variance 1.6 times the assumed one in 53 with either. | confirmed as registered (H82, H83) | as above |
| N-112 | By information `frppp` needs 1.16 times the sessions of the best cycle for all five parameters and 1.33 times for the rates, `frppr` 1.17 and 1.56. | open: no estimate and no check was made with it | as above |

**Self-critique.** (1) The loss over all five parameters is mostly that of the two start parameters (90 % with `frppr`); "as good for all five" says little about the rates, and H81 shows it. (2) `frppr` was picked before its rival `frppp` had been
looked at closely; the exploration held the figures. (3) The probabilities of the draft were guesses from the settings on which the cycle had been picked, and up to 0.31 too high against the calculation that replaced them. (4) `chosen_all` rests on 48 simulated sessions
per cycle; a better choice may exist. (5) Three instruments, cycles of five, sessions of 100 readings, one size of each error. (6) Protocol, code and evaluation come from the same model family.

Not checked in R46: other instruments; plans that are no cycles or change with the readings; the number of sessions against their length; a wrong assumption while estimating; real laboratories.

## 22. Not checked

R6 figures, rounds R1–R7, the literature list of the earlier report, any
statement about other projects, Python < 3.12.
