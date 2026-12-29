# atomic-information-lab

Exact value-of-information and optional stopping in a **synthetic, discrete
two-state measurement model** (plus a linear-Gaussian analogue, `gaussian.py`, and a
hybrid of both with filters for long sequences, `hybrid.py` and `hybrid_merge.py`) — a small,
dependency-free Python reference with independent test oracles.

> **Claim boundary.** Everything here is mathematics inside an *assumed*
> classical model. The parameters are invented, not calibrated against any
> instrument. There is no atomic sensor, no STM/AFM data, no quantum-state
> claim, no hardware access and no production use. "Exact" means: exact for
> the stated model up to floating-point rounding. Model error is unbounded and
> not quantified. The name refers to the motivating question (reading and
> writing single-atom bits), not to a demonstrated capability.

## What it answers

You stored a bit `x0`. It may have flipped since (`x`), and every reading
disturbs it further (back-action). Your sensor may be inverted by an unknown,
slowly flipping bias `b`. Every reading costs energy. **When should you measure,
with which instrument, and when should you stop?**

The library computes the Bayes-optimal adaptive policy with an explicit STOP
action over the complete observation tree (up to five steps), and compares it
with the best fixed measurement sequence, a myopic (greedy) rule, a planner
that must use its whole horizon, and a policy built for the wrong model.

## Model

Hidden state per model hypothesis `θ`: `(x0, x, b)` ∈ {0,1}³. One measurement
with action `a`:

1. `x` evolves for one time unit under a two-state continuous-time Markov chain
   with rates `k01·β_a`, `k10·β_a` (`β_a` = back-action factor):
   `P(0→1) = k01/(k01+k10) · (1 − e^{−(k01+k10)β_a})`, analogously `P(1→0)`.
2. `b` flips with probability `f` (`bias_flip`).
3. The reading is `y = target ⊕ ε` with `ε ~ Bernoulli(e_a)` and
   `target = x ⊕ b` for a target read, `target = 0 ⊕ b` for a read of a known
   reference (which therefore reveals `b`).

Prior: `x0` uniform, `x = x0`, `b` uniform; a finite set of hypotheses `θ`
(at most four) with prior weights. The joint belief over `(θ, x0, x, b)` is
updated exactly:

`p(θ, s' | D, a, y) ∝ p(y | s', a) · Σ_s p(s' | s, a, θ) · p(θ, s | D)`.

Terminal loss (expected Brier score of the posterior-mean forecasts, plus an
optional retention penalty):

`L(b) = α·p0(1−p0) + (1−α)·pt(1−pt) + β_ret·P(x ≠ x0)`

with `p0 = P(x0 = 1 | D)`, `pt = P(x = 1 | D)`. Each reading costs `λ·E_a`.
Bellman recursion with optional stopping:

`V_0(b) = L(b)`,
`V_h(b) = min{ L(b), min_a [ λE_a + Σ_y P(y | b, a) · V_{h−1}(τ(b, a, y)) ] }`.

Ties within `1e-12` are resolved deterministically: STOP first, then actions
in catalogue order (the reported value can exceed the exact optimum by at most
`h·1e-12`).

Default actions (abstract units): `fast (β=1, e=0.12, E=1)`,
`precise (β=3.5, e=0.035, E=2.8)`, `reference (β=0.55, e=0.025, E=0.8)`;
default hypothesis `k01=0.07, k10=0.045, f=0.025`; `α=0.5, λ=0.012`.

## Reproduced results

All numbers below are produced by this code (`python -m atomic_information_lab
reproduce`) and agree with the independent oracle and with the historic result
files to ≤ 1e-12 (see `tests/`).

Single model:

| h | optimal with STOP | forced exactly h | best fixed sequence | greedy | E[steps] |
|--:|--:|--:|--:|--:|--:|
| 0 | 0.2500000000 | 0.2500000000 | 0.2500000000 | 0.25 | 0 |
| 1 | 0.2500000000 | 0.2595778083 | 0.2500000000 | 0.25 | 0 |
| 2 | 0.1702173178 | 0.1702173178 | 0.1702173178 | 0.25 | 2 |
| 3 | 0.1569144984 | 0.1569144984 | 0.1569144984 | 0.25 | 3 |
| 4 | 0.1462466036 | 0.1564022934 | 0.1569144984 | 0.25 | 3.282 |
| 5 | 0.1418447352 | 0.1619161117 | 0.1569144984 | 0.25 | 3.563 |

At `h=5` the adaptive STOP policy is 9.60 % below the best fixed sequence and
12.40 % below the forced-horizon planner — a model-internal number. Forcing
measurements can *increase* the risk (h=1, and h=4→5); the greedy rule never
measures from the initial prior, because no single reading is worth its cost
while the sensor inversion is unknown.

Two hypotheses `θ1=(0.07, 0.045, 0.025)`, `θ2=(0.23, 0.16, 0.10)`, prior (0.5, 0.5):

| h | adaptive (model-averaged) | best fixed sequence | policy optimal for θ1 only |
|--:|--:|--:|--:|
| 1 | 0.2500000000 | 0.2500000000 | 0.2500000000 |
| 2 | 0.1967940161 | 0.1967940161 | 0.2039912561 |
| 3 | 0.1878507467 | 0.1878507467 | 0.1878507467 |
| 4 | 0.1840526517 | 0.1878507467 | 0.1840526517 |

At `h=4` the single-model policy is **exactly** as good as the model-averaged
one (verified in rational arithmetic) — this example does not show a general
advantage of model averaging. With retention weight 0.4 and reference
back-action ≥ 0.55, STOP at the start is optimal.

### Retention limit `P(x ≠ x0) ≤ δ` (roadmap R13/P0, formula F29)

The unconstrained optimum above pays for its low risk with the stored bit:
at `h=4` it ends with `P(x ≠ x0) = 0.135`, i.e. the measurements themselves
corrupt the bit in 13.5 % of the runs. A retention *weight* only prices that;
a *limit* forbids it. `solve_retention` keeps two readings apart:

* **pathwise** -- every STOP has posterior `P(x ≠ x0 | data) ≤ δ`; a reading
  is admissible only if every outcome still leaves a legal way to stop.
* **expected** -- `P(x_T ≠ x0) ≤ δ` over all outcomes (F29). One constraint:
  the optimum is a deterministic policy or a mix of two (Beutler & Ross 1985),
  found through the Lagrangian -- which is the R12 retention weight shifted by
  the multiplier `μ*`. The result carries a dual bound and its duality gap.
  The best *deterministic* policy meeting the limit is reported as well,
  exactly (dynamic programming over Pareto fronts of risk and cost).

Single model, `h=4` (`python -m atomic_information_lab reproduce --table retention`):

| δ | pathwise | best fixed sequence (pathwise) | expected, randomised | expected, deterministic | unconstrained stops above δ |
|--:|--:|--:|--:|--:|--:|
| 0 | 0.2500000000 | 0.2500000000 | 0.2500000000 | 0.2500000000 | 100 % |
| 0.05 | 0.2500000000 | 0.2500000000 | 0.2019508536 | 0.2500000000 | 100 % |
| 0.08 | 0.2500000000 | 0.2500000000 | 0.1731213658 | 0.2110043057 | 65.4 % |
| 0.10 | 0.1715517030 | 0.1715517030 | 0.1624697730 | 0.1660146745 | 28.2 % |
| 1 | 0.1462466036 | 0.1569144984 | 0.1462466036 | 0.1462466036 | 0 % |

The hard (pathwise) limit is expensive: up to `δ = 0.08` no reading is worth
taking. A limit on the *average* risk can be met by randomising -- e.g. at
`δ = 0.08`, run the measuring policy with probability 0.98 and stop at once
otherwise -- which is better than every deterministic policy (0.173 vs 0.211).
All values agree with exhaustive search over all 7 204 deterministic policies
(`h = 3`) and with an independent exact dynamic program on the oracle's
rational messages (`h = 4`), `tests/test_retention.py`.

### Experimental identifiability (roadmap R13/P0)

Before a planner can be trusted on an instrument, its parameters have to be
measured. `identifiability.py` asks which of them calibration sessions can
separate: drift (`k01`, `k10`), sensor bias (`bias_flip`, `bias_prior`,
read errors), back-action factors and a **preparation error** `prep_error`
(the bit is not in the written state before the first reading; the planner
assumes 0). A session runs a fixed action sequence; with *known writes* the
experimenter also records which bit was written.

* **Fisher information** per session from exact forward-mode derivatives;
  by Rothenberg (1971) a non-singular matrix means locally identifiable.
  The null space is reported, and the Cramér–Rao bound gives a lower bound
  on the sessions an **unbiased** regular estimator needs for a 10 % relative
  standard error, at this parameter point of this model. It is not
  sufficient, and it is no lower bound for biased estimators, whose mean
  squared error can be smaller (`sessions_scope` =
  `CRLB_UNBIASED_REGULAR_LOWER_BOUND_ONLY`, AIL-R29-01). Every JSON object of `identify` and
  `reproduce --table identifiability` that holds a count also holds
  `sessions_scope` and says the same in words in `notes`; `identify --help`
  says it for `--target-rse`. `tests/test_r28_consumer_contract.py` runs the
  CLI as a process and checks this end to end.
* **Structural witnesses**: a second parameter point with the same outcome
  distribution, checked every time (difference ≤ 1e-13), each re-derived in
  exact rational arithmetic in the tests. The list of known witnesses is not
  exhaustive: GO means "locally identifiable, no known global ambiguity".

Default parameters, `prep_error = 0.02`, design `fast, reference, precise,
reference, fast, precise` unless stated
(`python -m atomic_information_lab reproduce --table identifiability`):

| scenario | verdict | rank | witness | sessions for 10 %, at least (worst parameter, CRLB) |
|---|---|--:|---|--:|
| all free, unknown writes | NO-GO | 9/11 | `drift_backaction_scale`, `prep_error_hidden` | — |
| all free, known writes | NO-GO | 10/11 | `drift_backaction_scale` | — |
| fast back-action fixed, unknown writes | NO-GO | 9/10 | `prep_error_hidden` | — |
| fast back-action fixed, known writes, periodic F-R-P | NO-GO | 9/10 | `backaction_window` | — |
| fast back-action fixed, known writes | GO | 10/10 | none | 373 950 (`prep_error`) |
| no reference read (target reads only) | AMBIGUOUS | 6/6 | `label_swap` | 1 293 272 944 (`bias_flip`) |
| best 4-step design (D-optimal) | GO | 10/10 | none | 6 687 058 (`prep_error`) |

What this means:

* **Drift and back-action are never separable on their own** — only the
  products `k·β` enter the model. One action's back-action must be fixed by
  definition or by an independent measurement (an anchor; here `fast`, `β = 1`).
* **The preparation error is invisible unless the written bit is recorded**:
  without known writes `x_start` is uniform for every `prep_error`.
* **Back-action is seen only through windows**: the bit is observed only by
  target reads, and all step generators are multiples of one rate matrix, so
  only the *sum* of back-action factors between two target reads counts. In a
  strictly periodic `fast, reference, precise` design the reference read is
  always summed with the following precise read, and the two cannot be told
  apart (exact witness).
* **Without a reference read** `k01` and `k10` can be swapped (with `x ↔ 1−x`,
  `b ↔ 1−b`) without changing any reading — locally identifiable, globally
  ambiguous, and the Cramér–Rao bound alone already demands at least about 10⁹ sessions.
* **GO needs at least four readings per session** (exhaustive search over all
  162 designs of length 4; none of length 3 suffices), and even the best one
  needs at least about 6.7 million sessions to pin the 2 % preparation error to 10 %.
  The physically motivated next step is therefore not a larger planner but a
  cheaper handle on `prep_error` and on the reference back-action.

`discrimination` tells two model hypotheses apart: for the R12 pair a single
reading carries no information (both predict a uniform reading), four
`precise` reads reach a Bayes error ≤ 1 % after at most 68 sessions (Chernoff
upper bound on the error of the likelihood-ratio test between the two known
hypotheses: sufficient, not necessary -- fewer may do; `Discrimination`
carries `sessions_scope = CHERNOFF_SUFFICIENT_KNOWN_PAIR_ONLY`). A Monte-Carlo
check (`scripts/chernoff_check.py`, seed 20261104) puts the actual error at
68 sessions at 0.0021 ± 0.0002 and below 1 % already between 40 and 50
sessions; on a small binary case the exact Bayes error confirms the direction
(reported 47 / 162, exact minimum 32 / 112, `tests/test_r29_estimator_scope.py`).

### Does an actual estimator reach the Cramér–Rao counts? (R29 P1)

`estimation.py` fits the maximum-likelihood estimator to simulated outcome
counts (exact multinomial draws; Fisher scoring started 20 % away from the
truth; failed fits counted, not dropped) and measures bias, relative standard
error and coverage of the 95 % Wald interval against the bound. Protocol
fixed in [docs/ESTIMATOR_PROTOCOL.md](docs/ESTIMATOR_PROTOCOL.md) before the
run (separate commit); results in `docs/ESTIMATOR_CALIBRATION_RESULTS.json`
(`python scripts/estimator_calibration.py`, R = 1000 per N, about 5 min).
6-step design of the table, known writes, anchor `fast`:

| sessions N | converged | `prep_error` RSE (CRLB) | `backaction:reference` bias / RSE (CRLB) | coverage range, 10 parameters |
|--:|--:|--:|--:|--:|
| 23 372 (count / 16) | 992 / 1000 | 0.381 (0.400) | +7.3 % / 0.397 (0.352) | 0.942–0.964 |
| 93 488 (count / 4) | 1000 / 1000 | 0.201 (0.200) | +0.3 % / 0.179 (0.176) | 0.936–0.956 |
| **373 950 (count)** | 1000 / 1000 | **0.098** (0.100) | +0.4 % / 0.088 (0.088) | 0.940–0.953 |
| 1 495 800 (count · 4) | 1000 / 1000 | 0.049 (0.050) | +0.1 % / 0.043 (0.044) | 0.939–0.956 |

Pre-registered primary endpoint met: at the Cramér–Rao count the MLE reaches
the 10 % target on `prep_error` (0.098 ± 0.0023 Monte-Carlo SE, 5.2 SE below
the 0.11 limit). Model-internal: the data come from the fitted model, one
point, one design -- this calibrates the count as a planning figure *inside
the model*, not on an instrument.

Post hoc, not confirmatory ([docs/ESTIMATOR_POSTHOC.json](docs/ESTIMATOR_POSTHOC.json),
`scripts/estimator_posthoc.py`; a new run first reproduces all 517 registered
values exactly):

* From a quarter of the count on, all 30 ratios empirical RSE / Cramér–Rao RSE
  have a 95 % Monte-Carlo interval containing 1, and no coverage leaves the
  family-wise band (Bonferroni over 40 cells) or the registered screen
  [0.93, 0.97]. That -- and only that -- is meant by "efficient within
  Monte-Carlo error" here; no equivalence margin was registered.
* At a sixteenth the asymptotics break: 8 of 1000 fits fail at the boundary,
  4 of 10 ratio intervals exclude 1, `backaction:reference` is biased by +7.3 %.
  `prep_error` lies *below* the bound (ratio 0.951, interval 0.910–0.993) with
  a bias of +2.9 % -- a biased estimator is not bound by Cramér–Rao.
* Coverage at that N is over the 992 converged fits; over all 1000
  replications it lies between 0.934 and 0.964 whatever the failed fits did
  (`coverage_all_low/high`).

The chain protocol → results is checked from git
(`python scripts/verify_preregistration.py`, also in CI): the protocol text
above "Deviations" and the runner are byte-identical from the registration
commit `1097c2d` to the results commit, and the recorded setting matches the
protocol. Re-running at `1097c2d` reproduces the registered file
bit-identically (Python 3.13). Git proves content and order, not wall-clock
time; commit dates are self-declared.

See [docs/FINDINGS.md](docs/FINDINGS.md) for every audited claim and its
verdict, including counter-examples.

### Separate outputs: risk, information, retention, energy, steps (R29-02)

`solve` returns one number, expected terminal loss plus priced energy.
`policy_profile` (`metrics.py`) evaluates one policy on the full observation
tree and reports each quantity on its own: the Bayes risk and its three
ingredients, the mutual information `I(X0; D_T)` between the written bit and
everything recorded up to the stopping time (bits), `P(x_T ≠ x0)`, energy and
the distribution of the number of readings. `value = bayes_risk +
energy_cost` is checked on every call. The information figure is reported
next to the risk; it is **not** the objective.

`python -m atomic_information_lab reproduce --table profile` (default model):

| h | policy | value | Bayes risk | I(X0; D) bit | P(x_T ≠ x0) | E[energy] | E[steps] |
|--:|---|--:|--:|--:|--:|--:|--:|
| 1 | forced | 0.259578 | 0.249978 | 0.0000 | 0.0306 | 0.800 | 1.000 |
| 2 | optimal with STOP | 0.170217 | 0.127017 | 0.2120 | 0.1862 | 3.600 | 2.000 |
| 3 | optimal with STOP | 0.156914 | 0.123314 | 0.3680 | 0.1271 | 2.800 | 3.000 |
| 4 | optimal with STOP | 0.146247 | 0.109266 | 0.3855 | 0.1348 | 3.082 | 3.282 |
| 5 | optimal with STOP | 0.141845 | 0.096847 | 0.3866 | 0.1511 | 3.750 | 3.563 |
| 5 | forced | 0.161916 | 0.101540 | 0.4179 | 0.1994 | 5.031 | 5.000 |
| 5 | best fixed sequence | 0.156914 | 0.123314 | 0.3680 | 0.1271 | 2.800 | 3.000 |

What the single number hides (finding N-32, all model-internal):

* **More information, worse outcome.** At `h = 5` the forced planner learns
  more about the written bit than the optimum (0.418 vs 0.387 bit) and is
  worse on value, on retention (0.199 vs 0.151) and on energy.
* **The value-optimal sequence is not the most informative one.** At `h = 2`
  the optimum `reference, precise` yields 0.212 bit; `fast, reference` yields
  0.290 bit with half the energy (1.8 vs 3.6) and less than half the
  retention risk (0.082 vs 0.186), at a value 0.0027 worse.
* **Risk can fall with zero information** (N-2, now measured): with
  `bias_flip = 0.5` every reading is noise about `x0`, `I(X0; D) = 0` at every
  horizon, yet the risk falls because back-action makes the current bit more
  predictable.
* From `h = 3` to `h = 5` the optimum gains 0.019 bit and its retention risk
  rises from 0.127 to 0.151: the later readings buy accuracy on the *current*
  bit. It stops after three readings (probability 0.718) or uses all five
  (0.282), never four.

No mutual information is reported for the current bit `X_T`: its marginal
changes with every reading, so "prior minus posterior entropy" would not be a
mutual information of two fixed variables; `entropy_current_bits` is the
remaining uncertainty.

### Pareto list of calibration designs and the Fisher spectrum (R29-03)

`design_search` ranks by verdict and then by `log det` of the Fisher
information (D-optimality) and returns one winner. `design_pareto` keeps
every design that no other design beats at once on verdict, `log det`, the
Cramér–Rao bound for the worst parameter and energy per session. Each score
also carries `campaign_energy_crlb` (bound × energy per session: the energy of
the smallest campaign the bound allows an unbiased regular estimator -- it
inherits `sessions_scope`, it is not a budget) and the Fisher spectrum: rank,
smallest eigenvalue and condition number `λmax/λmin` of the scale-free matrix.

`python -m atomic_information_lab designs --length 5 --pareto` (anchored
parameters, known writes; 486 designs, 84 of full rank, 5 non-dominated):

| design | log det | sessions, at least (CRLB) | energy / session | campaign energy (CRLB) | condition |
|---|--:|--:|--:|--:|--:|
| `fast, precise, reference, reference, precise` (D-optimal) | 4.163 | 1 517 144 | 8.2 | 12.44 M | 2385 |
| `fast, precise, reference, reference, fast` | 4.138 | 1 671 322 | 6.4 | 10.70 M | 1603 |
| `fast, reference, precise, precise, reference` | 3.663 | 1 382 893 | 8.2 | 11.34 M | 2099 |
| `fast, reference, precise, reference, fast` | 3.197 | 1 647 073 | 6.4 | 10.54 M | 1493 |
| `fast, fast, reference, precise, precise` | 0.102 | 1 364 627 | 8.4 | 11.46 M | 168 |

The D-optimal design has neither the smallest bound (11 % above the best)
nor the cheapest bounded campaign (18 % above the best), and it is 14 times
worse conditioned than the last row (finding N-33). Among full-rank designs
the condition number spans 763–35 242 (length 4, 12 designs) and 147–14 337
(length 5, 84 designs): a full rank says the parameters separate, not how
evenly (N-34). All counts are lower bounds for unbiased regular estimators
at this parameter point; the list ranks necessary effort and does not say any
design achieves it. Only the default catalogue and parameter point were
searched.

### Profile likelihood: practical identifiability beyond the local picture (R29 / P1)

The Cramér–Rao counts read the curvature of the log-likelihood at one point.
`likelihood_profile.py` follows Raue et al. (2009,
doi:10.1093/bioinformatics/btp358): fix one parameter at `c`, re-optimise all
others, and see how fast the fit degrades. It does so on the **expected** data
of N sessions (the "Asimov" data set of Cowan et al. 2011,
doi:10.1140/epjc/s10052-011-1554-0), where the likelihood-ratio statistic is
exactly `N · π(c)` with the per-session `π(c) = 2 · min KL(p* ‖ p_c)`. So one
profile answers every N:

* **95 % interval** after N sessions: the connected set around the truth with
  `π(c) ≤ 3.841 / N` (Wilks, one degree of freedom, pointwise);
* **practically identifiable** in Raue's sense once that interval is bounded
  on both sides -- `bounded_sessions` is the smallest such N within the scan
  (64 × the truth or the domain bound);
* **profile count**: the smallest N whose `Δ = 1` interval lies within
  ±10 % -- equal to the Cramér–Rao count if the profile were exactly
  quadratic. `profile/CRLB` measures how far the local picture is off,
  `asymmetry = π(+10 %) / π(−10 %)` in which direction (< 1: flatter above).

Registered calibration design (`fast, reference, precise, reference, fast,
precise`, known writes, fast back-action as anchor), every parameter
(`python -m atomic_information_lab reproduce --table profile-likelihood`,
about eleven minutes; `docs/PROFILE_LIKELIHOOD.json`):

| parameter | sessions, at least (CRLB) | profile count | profile/CRLB | asymmetry | 95 % interval bounded from N = |
|---|--:|--:|--:|--:|--:|
| `k01` | 46 451 | 46 658 | 1.004 | 0.991 | 1 710 |
| `k10` | 51 648 | 52 443 | 1.015 | 0.970 | 1 710 |
| `bias_flip` | 4 708 | 4 867 | 1.034 | 0.934 | 120 |
| `prep_error` | 373 950 | 376 115 | 1.006 | 1.012 | 15 249 |
| `bias_prior` | 128 | 128 | 0.999 | 1.000 | 6 |
| `error:fast` | 870 | 891 | 1.024 | 0.954 | 32 |
| `error:precise` | 17 239 | 17 324 | 1.005 | 0.991 | 654 |
| `error:reference` | 4 902 | 5 075 | 1.035 | 0.932 | 127 |
| `backaction:precise` | 37 442 | 45 971 | 1.228 | 0.648 | 1 756 |
| `backaction:reference` | 290 269 | 312 114 | 1.075 | 0.863 | 4 257 |

What it shows (findings N-36–N-39, all model-internal):

* **The worst-case planning figure holds beyond the local picture.** For
  `prep_error` the profile count is 0.6 % above the Cramér–Rao count, so the
  registered 373 950 sessions are not an artefact of the quadratic
  approximation. All parameters except the two back-action factors stay
  within 3.5 %.
* **The back-action factors are not quadratic.** For `backaction:precise`
  the local picture understates the effort by 23 %, for
  `backaction:reference` by 7.5 %; both profiles are flatter above the truth.
  On the registered design these are exactly the two parameters whose MLE was
  biased upwards (> 3 Monte-Carlo SE) at count/16 (+2.9 %, +7.3 %; post hoc,
  N-37). **A pre-registered transfer to a second design did not hold up**
  (N-43): the back-action effect appeared where predicted and was absent where
  predicted absent, but its size was twice the prediction, and the drift rates,
  predicted unbiased, came out −9 % in a regime where 37 % of the fits failed.
  Read the profile as a diagnostic of *which* parameters are non-quadratic, not
  as a predictor of the MLE's bias.
* **Practical identifiability sets in early but unevenly.** With fewer than 15 249 sessions the 95 % interval of `prep_error` runs to the lower end of the scan (2⁻¹⁰ of the true value) -- the data cannot exclude a perfect preparation; the drift rates need 1 710 and `backaction:reference` 4 257 sessions on that side, while `backaction:precise` needs 1 756 sessions before its interval closes *above* (within 64 × its value). `bias_prior` is bounded from 6 sessions.
  At the registered counts (23 372 and 373 950) every 95 % interval is
  bounded and every profile is unimodal, e.g. `prep_error` at 373 950:
  [0.01606, 0.02390] around 0.02 (-19.7 % / +19.5 %, the Wald interval would be ±19.6 %), and `backaction:reference` at 23 372: [0.246, 1.063] around 0.55 (-55 % / +93 %).
* **Structural controls.** Where `identifiability` knows an exact witness,
  the profile is flat (≤ 1e-31; drift/back-action scale, hidden preparation
  error) or falls back to a second zero (label swap, `π = 3e-32` at the
  swapped point) and is flagged as non-monotone.

Limits (`pl_scope`): expected data -- the intervals here describe the
typical experiment; their coverage on sampled data is measured below; one
parameter point and design; "bounded" means within the scan grid, and counts
read off the grid are conservative; the inner optimisation is local
(continuation in both directions plus a start at the truth; checked against a
global search of the oracle for one nuisance parameter and by a multi-start
benchmark, N-45). 3 of 341 far points are reported as not converged and enter
no figure (18 before N-95: the flag of a converged run was lost to rounding).

### Intervals from observed data, and why not Wald (R33, pre-registered)

`likelihood_ratio_interval(start, design, free, counts, name)` gives the
likelihood-ratio (profile) interval of one parameter from **observed** outcome
counts, next to the Wald interval (CLI `lr-interval --counts counts.json`). Its
behaviour was measured in a protocol committed before the run
(`docs/PL_FALSIFICATION_PROTOCOL.md`, results `docs/PL_FALSIFICATION_RESULTS.json`),
on the very data of the registered estimator run (same seeds, reproduced bit
for bit):

| N | parameter | Wald coverage | Wald misses below / above | LR coverage | LR misses below / above |
|--:|---|--:|--:|--:|--:|
| 23 372 | `prep_error` | 0.962 | 29 / 9 | 0.962 | 27 / 11 |
| 23 372 | `backaction:precise` | 0.964 | 0 / 36 | 0.954 | 27 / 19 |
| 23 372 | `backaction:reference` | 0.955 | 0 / 45 | 0.952 | 29 / 19 |
| 373 950 | `prep_error` | 0.942 | 32 / 26 | 0.943 | 31 / 26 |
| 373 950 | `backaction:precise` | 0.953 | 18 / 29 | 0.955 | 24 / 21 |
| 373 950 | `backaction:reference` | 0.950 | 16 / 34 | 0.950 | 24 / 26 |

* LR coverage lies in 0.939–0.962 for all ten parameters at both N (screen
  [0.93, 0.97]; finding N-42).
* **Two-sided Wald coverage hid a one-sided failure.** Where the profile is
  skewed, the Wald interval never misses below and misses above 3.6–4.5 % of
  the time instead of 2.5 %; the LR interval splits its misses. The registered
  run's coverage screen (two-sided) could not see this.
* It does not repair every skew: for `prep_error` at 23 372 both intervals
  miss more often below than above (Wald 29 / 9, LR 27 / 11).
* A cross-family review (Codex) found three real defects in this round --
  sparse observed counts, a nuisance start on 0, unfinished restricted fits in
  the coverage runner -- all fixed with tests; the corrected re-run of part A
  keeps every conclusion (findings N-42, N-46).
* So for skewed parameters report the LR interval, and do not read a one-sided
  bound off either interval at small N. Its coverage is a model-internal
  measurement at one parameter point, not a guarantee.

### The continuous line: Kalman filter, STOP and look-ahead (R13/P0, R34, pre-registered)

The earlier R8/R9 rounds used a Gaussian drift model with reference slots and found "no
statistically supported advantage over a fixed reference plan"; they were left out because they
had no exact oracle. `gaussian.py` is the linear-Gaussian analogue of the model above: the
stored value `x` drifts (variance `drift_var · β_a` per reading, back-action speeds it up), the
sensor offset `b` drifts, a target read sees `x + b + noise`, a reference read `b + noise`.
Loss: `α·Var(x0|D) + (1−α)·Var(x|D) + β_ret·E[(x−x0)²]` plus `λ·E_a` per reading; prior
variance 1/4, so the loss before any reading is 0.25 as in the discrete model.

**Adaptivity is worth exactly zero here -- under three conditions** (N-47): linear-Gaussian
dynamics and readings, known parameters, and a loss that depends on the data only through the
posterior covariance (as the variance loss above does). Then the Kalman covariance does not
depend on the data and the Bayes-optimal policy with STOP is an open-loop plan computed in
advance (Meier, Peschon & Dressler 1967, doi:10.1109/TAC.1967.1098668; no dual effect,
Bar-Shalom & Tse 1974, doi:10.1109/TAC.1974.1100635). The third condition is what matters
most: with the **same dynamics** but a 0-1 loss for the sign of `x0`, the terminal risk
`Φ(−|m|/√v)` depends on the posterior mean, and the Bayes-optimal adaptive policy (`h = 2`)
beats the best fixed plan by 0.08 %, 0.50 % and 2.33 % at `λ = 0.004, 0.012, 0.036` (N-50,
`scripts/sign_adaptivity.py`, exploratory; quadrature error ≤ 9e-7, Monte-Carlo check of the
adaptive values). So the discrete model's 9.6 % adaptive gain is not explained by
"non-Gaussian dynamics" alone: its Brier loss `p(1−p)` depends on the posterior itself. Whether
the R9 null result has this cause cannot be checked here (the R9 code is not in this
repository); note that in this model class the difference between an online rule and a fixed
plan is a deterministic number, computable exactly. The covariance fact gives this line its
exact oracle:
`tests/_gaussian_oracle.py` recomputes every posterior by batch least squares in rational
arithmetic (no Kalman recursion), agreement ≤ 1e-12; a generative simulation checks the
reported variance against the empirical error, with a negative control that it can fail.

Default point (`python -m atomic_information_lab reproduce --table gaussian`):

| h | optimum (STOP) | plan | two-step look-ahead | greedy | best forced `h` | fixed reference plan |
|--:|--:|---|--:|--:|--:|--:|
| 1 | 0.1645397 | fast | 0.1645397 | 0.1645397 | 0.1645397 | 0.2651000 |
| 2 | 0.1152415 | reference, precise | 0.1152415 | 0.1182078 | 0.1152415 | 0.1161737 |
| 3 | 0.1051982 | fast, reference, fast | 0.1105364 | 0.1051982 | 0.1051982 | 0.1244557 |
| 6 | 0.1051982 | fast, reference, fast | 0.1105364 | 0.1051982 | 0.1235152 | 0.1252184 |

Pre-registered grid (`docs/GAUSSIAN_PROTOCOL.md`, committed before the run; 27 points of
offset prior × drift × energy price, `h = 6`; `docs/GAUSSIAN_GRID_RESULTS.json`):

* **Look-ahead depth is not monotone** (G2 confirmed; compare the "lookahead pathology" of game
  search, Nau 1983): the two-step rule is worse than the greedy rule at 11 of 27 points; on average it is closer to the optimum (3.1 % vs 4.0 %, G3), but its
  worst case is 11.8 % above the optimum -- the registered bound of 10 % is **refuted** (G4).
  Greedy's worst case is 40.6 %. Neither heuristic dominates (N-48).
* The fixed reference plan `reference, fast, reference, …` is at least 5 % above the optimum at
  26 of 27 points (G5); with a non-small offset prior every optimal plan that reads the target
  also reads the reference (G6).
* Post hoc, descriptive: 22 of 27 optimal plans start with a target read and put the reference
  read after it (bracketing); in 10 of the 15 points where the two-step rule loses, it reads the
  reference first, and in 7 it uses the same readings as the optimum in a worse order (N-49).

Practical consequence inside this model class: the exact search costs `Σ_k |A|^k` covariance
updates (1 092 for three actions and `h = 6`, about 0.03 s; `h = 10`: about 2.6 s), so there is no
reason to use either heuristic.

**Retention limit on the data-averaged damage `E[(x−x0)²] ≤ δ`** (the expected reading of F29;
added in R35 after the cross-family review of PR #8, corrected in R35b). The limit constrains an
expectation, so the optimum over all policies is the lower convex hull of the plan points
(damage, value) at δ -- one plan or a mix of two (N-52). `solve_gaussian_retention` solves three
nested policy classes exactly and reports them side by side:

| policy class | how it is found | worst gap over δ (default model, `h ≥ 2`) |
|---|---|---|
| randomised optimum (`value`) | lower hull at δ; certified by a dual bound over all plans | -- |
| best deterministic policy (`deterministic_value`) | best first reading, then the data draw: a threshold on the standardised innovation (N-53) | up to 29.03 % above the optimum |
| best single plan (`best_single_plan`, = `solve_gaussian(..., retention_limit=δ)`) | best plan meeting the limit | up to 52.76 % above the optimum, 41.63 % above the deterministic policy |

So under this limit a data-dependent rule beats every fixed plan, while against randomised
open-loop plans adaptivity is still worth zero. `gaussian_retention_frontier` returns the hull
for every δ at once (the slopes are the price of the limit). The limit is **not** pathwise: the
posterior damage `E[(x−x0)²|D]` (`conditional_damage`) depends on the data (e.g. 0.037 or 0.149
after the same two readings) and is unbounded under Gaussian tails, so a hard pathwise version
would admit only readings that carry no information about `x − x0` (N-51). CLI: `gaussian
--horizon 6 [--depth 2] [--retention-limit δ] [--alpha a] [--retention-weight w]`; with a limit,
`optimal` holds all three classes and `best_plan_under_limit` the single plan. Every figure carries
`scope = MODEL_INTERNAL_EXACT_LINEAR_GAUSSIAN`.

### The hybrid line: particle filters for long sequences, session-paired (R14/P1, R37, pre-registered)

> **Read with R42.** The comparisons below are between particle filters only. R42 ran the opponents they had left out: a textbook
> filter without sampling beats the two largest filters of R40 and R41 in the mean over the noise levels, and the deterministic
> `merged_filter` beats every particle filter used here. It is the recommended one for this model.

Up to here the repository has two separate lines: a stored bit with binary readings (exact up to
five readings) and a continuous value with Gaussian readings (exact, open loop). The R1–R12
report listed "a unified, calibrated hybrid" as missing. `hybrid.py` is that model -- unified,
still not calibrated (the parameters stay invented): the stored bit `x` of the discrete line
(two-state chain, back-action per reading, written bit `x0`), the sensor offset `b` of the
Gaussian line (`b ← bias_ar·b + N(0, bias_drift_var)`), a target reading `x + b + noise`, a
reference reading `b + noise`, and the three Gaussian instruments.

**What is exact, and where it ends.** Given the path of the bit the offset is linear-Gaussian,
so the posterior is a finite mixture with one Kalman filter per bit path. `exact_filter` carries
that mixture (the conditional variance does not depend on the path; paths with the same
`(x0, x, mean)` are merged). The number of components doubles with every target reading: 512
after the ten readings of the short plan below, and the limit of 32 768 is reached after 14
target readings. `tests/_hybrid_oracle.py` recomputes the same posterior without a Kalman
recursion and without importing the package (every bit path, one multivariate normal per path,
its own matrix exponential and Cholesky factorisation); agreement within 1e-9 for two parameter
sets (N-54).

**Three particle filters for everything longer** (`particle_filter`). All three are
Rao-Blackwellised: a particle carries the bit, the offset is integrated exactly (Chen & Liu 2000,
doi:10.1111/1467-9868.00246; Doucet, Godsill & Andrieu 2000, doi:10.1023/A:1008935410038).
`bootstrap` draws the next bit from the dynamics, `optimal` draws it given the next reading, and
`discrete` does not sample the bit at all: every particle is expanded into both successors and
the `2N` candidates are reduced to `N` by the optimal resampling of Fearnhead & Clifford 2003
(doi:10.1111/1467-9868.00421). Each returns the estimates of `x`, `x0` and `b`, a likelihood
estimate, the effective sample size and the one-step predictive distribution value of every
reading.

**Session-paired statistics** (`paired.py`). For a binary hidden quantity `X`, its exact
posterior probability `p` and any filter output `q`, `E[(X − q)² | data] = p(1 − p) + (p − q)²`.
The first term is the same for every filter, so on the *same* simulated sessions the difference
of two filters' Brier scores estimates the difference of their squared errors against the exact
posterior -- for sequences of any length, without computing that posterior. A session (one seed)
is the independent unit of every interval; readings inside a session never are. Several
comparisons are corrected with Holm's procedure. `predictive_check` tests "model and filter"
from the readings alone (uniformity and independence of the predictive distribution values:
mean, spread, lag-one dependence and the single most extreme reading).

**Pre-registered campaigns** (`docs/HYBRID_PROTOCOL.md`, committed in `4d37fd3` before the run;
results `docs/HYBRID_RESULTS.json`; seed 20261207; chain `r37` checked from git). A: 2000
sessions of a 10-reading plan against the exact filter. B: 500 sessions of 200 readings against
`discrete-1024` (a high-accuracy reference, not an exact one). C: 400 sessions of 200 readings
per scenario, generated by the model and by five departures from it, filtered with the model.
Sixteen predictions, **sixteen confirmed -- and none of them was blind**: every rule had been
seen to hold, or had been narrowed (H1, H6), in a dry run at 8 % of the session counts with other
random numbers, as the protocol states. What the registered run adds is the replication at
twelve times the size with fixed rules, one run, nothing dropped or re-drawn.

* **The discrete filter is more accurate by orders of magnitude** (H1, H7; N-55). Short plan,
  squared error of `P(x = 1 | readings)` against the exact filter at `N` = 16 / 64 / 256:
  bootstrap 3.1e-2 / 2.7e-3 / 4.6e-4, optimal proposal 4.0e-3 / 1.3e-3 / 4.1e-4, discrete
  8.5e-7 / 2.9e-11 / 0 (with 256 particles the mixture of this plan is never cut before an
  estimate is taken). On 200 readings
  at comparable cost (run times of one machine): discrete-64 (36 ms per session) 2.8e-6 against
  the reference, optimal-256 (47 ms) 2.3e-4, bootstrap-256 (41 ms) 2.6e-4 -- eighty to
  ninety-five times smaller. The proposal
  matters with few particles (bootstrap − optimal at `N` = 16: +0.027, p = 8e-17) and is not
  measurable at `N` = 256 (+4.6e-5 ± 1.9e-4; reported without a prediction).
* **Convergence** (H2): the error falls by 11.5 and 5.8 (bootstrap) and by 3.1 and 3.2 (optimal)
  per fourfold `N`; the registered bound was 2.5, the `1/N` rate predicts 4, and no interval on
  these factors was registered.
* **Likelihood: unbiased, but not usable in the logarithm with few particles** (H3; N-56). On the
  short plan the mean ratio to the exact likelihood is within 1.2 standard errors of 1 in all
  nine cells. Reported without a prediction: on 200 readings the *log*-likelihood lies below the
  reference by 18.4 ± 12.8 (mean ± standard deviation over sessions) for bootstrap-16, 0.36 ±
  0.90 for bootstrap-256, 0.11 ± 0.47 for optimal-256 and 0.0012 ± 0.067 for discrete-64.
* **The effective sample size does not decay** (H5; N-58): last quarter over first quarter between
  0.986 and 1.007 for the sampled filters. For the discrete filter it is small by construction
  (2 to 6; its weights are posterior masses and are not equalised) and says nothing about its
  accuracy.
* **No filter with `N` ≥ 64 gets measurably worse along 200 readings** (H6): Brier score of the
  current bit, quarter 4 minus quarter 2, upper interval ends 0.0051 to 0.0065, below the
  registered 0.01. The differences themselves are +0.002 to +0.003 in every cell including the
  most accurate one, so they belong to the sessions drawn, not to a filter. H6 cannot see the
  small errors of the discrete filter, which do grow from the first to the last quarter against
  the reference (`N` = 64: 1.1e-7 to 2.3e-6); see the long run below.
* **Pairing measures what it claims** (H4, H8; N-57): the identity gap is within 1.8 standard
  errors of zero in all nine cells against the exact filter. On 200 readings the Brier
  differences bootstrap-16 − optimal-16 = +0.0187 and optimal-16 − discrete-16 = +0.0035 (both
  Holm-significant, no reference involved) agree with the squared-error differences against the
  reference, +0.0195 and +0.0035 (gaps −2.2 and +0.4 standard errors; registered limit 3.5).
* **The written bit needs a fixed lag** (H9–H11; N-59). After 200 readings the estimate of `x0`
  rests on the ancestry of the particles, which collapses: it is exactly 0 or 1 in 90 %
  (bootstrap-64) and 54 % (optimal-64) of the sessions. Freezing the estimate after 16 readings
  (`fixed_lag_initial`) lowers the Brier score by 0.070 and 0.025 and gives up almost nothing:
  the reference's own probability moves by 0.0003 on average after reading 16. For discrete-64
  the difference is +0.0008 [−0.0005, +0.0020], inside the registered ±0.005 (H10) -- but that
  margin was coarse, and H10 must not be read as "the discrete filter is immune": against the
  reference the frozen estimate is closer for it too (4.9e-4 against 4.1e-7), and in the long
  run below 35 % of its sessions have collapsed after 2000 readings. Use the fixed-lag estimate
  with every filter.
* **A model check from the readings alone: level, power and blind spots** (H12–H16; N-60). Under
  the model, `predictive_check` at level 0.05 rejects 3.0 % / 3.5 % / 3.25 % of the sessions
  (discrete-64, optimal-256, bootstrap-256). It rejects 100 % with ten times the offset drift,
  98.5 % with twice the noise variance and 90.75 % after an offset jump of 1.5 -- but only
  36.5 % with three times faster bit dynamics and 5.25 % (its own level) after an offset jump of
  0.5. Both blind spots cost accuracy: against a filter that knows the faster dynamics the
  default filter loses +0.0044 Brier, and the undetected jump costs +0.0150 in the twenty
  readings after it (p = 5e-17). A check that does not reject confirms nothing.

**Exploratory long run** (`scripts/hybrid_long_run.py`, `docs/HYBRID_LONG_RUN.json`; written
after the registered results were seen, own seed, 40 sessions of 2000 readings, descriptive
only; N-61). Per block of 200 readings the error of the current bit against the reference shows
no significant growth for any filter (last block minus second block: discrete-64 +1.8e-6 ±
2.4e-6, optimal-256 −5.4e-5 ± 4.6e-5, bootstrap-256 −5.0e-5 ± 6.8e-5); the point estimates of
discrete-64 rise from about 1e-6 to 3e-6, which 40 sessions cannot tell from noise. The
effective sample size stays flat (optimal-256: 188 to 191, bootstrap-256: 172 to 173). What does
degrade with length is the ancestry estimate of the written bit, for every filter (collapsed
after 2000 readings: discrete-64 35 %, optimal-256 70 %, bootstrap-256 92.5 %), and the
log-likelihood of the sampled filters (bootstrap-256: −2.5 ± 2.7; discrete-64: +0.001 ± 0.18).
Under the model the predictive check rejects 2 of 40 sessions for each filter with `N` ≥ 64.

CLI: `hybrid --plan fast,fast,precise,reference --repeat 50 [--kind discrete|optimal|bootstrap|exact]
[--particles N] [--seed S] [--lag L]` simulates one session and filters it. Exact figures carry
`scope = MODEL_INTERNAL_EXACT_SWITCHING_LINEAR_GAUSSIAN`, particle figures
`scope = MONTE_CARLO_ESTIMATE_SWITCHING_LINEAR_GAUSSIAN`. Not covered here: planning (which reading
to take next; added in R43, below), estimating the parameters of the hybrid model (R44, below), checking whether the estimated model fits (R45, below), choosing the plan for an estimate (R46, below), and any other
smoother for the written bit than the fixed lag.

### The hybrid line across a parameter region: a blind follow-up (R38, pre-registered)

> **Read with R42.** The comparisons below are between particle filters only. R42 ran the opponents they had left out: a textbook
> filter without sampling beats the two largest filters of R40 and R41 in the mean over the noise levels, and the deterministic
> `merged_filter` beats every particle filter used here. It is the recommended one for this model.

R37 confirmed sixteen predictions on one parameter set, and every one of its rules had been seen
to hold in a dry run. R38 asks what that left open: do the conclusions hold away from that
parameter set, and do rules hold that could not be tried first? **Nine of thirteen predictions
were confirmed and four refuted** -- and one of the four refutations turned out to rest on a
measure that was not fit for its purpose.

**Design** (`docs/HYBRID_BLIND_PROTOCOL.md`, committed in `2c4d883` before the run; results
`docs/HYBRID_BLIND_RESULTS.json`; seed 3820261207; chain `r38` checked from git). Twelve settings
are drawn by a rule written into the protocol: bit rates within a factor 3 of the R37 values,
the prior variance of the offset within a factor 4, its drift variance within a factor 10, the
noise variance of every instrument times a common factor between 1/4 and 4, a prior between 0.2
and 0.8, a drift coefficient of 1 or between 0.9 and 1, a plan of ten readings and a cycle of
four. Eight settings have reference readings; four have none, so the offset is never read on
its own -- a regime R37 did not touch. Campaign D: ten readings, 2000 sessions per setting,
against the exact filter. E: 200 readings, 400 sessions per setting, against `discrete-1024`;
on the first 40 sessions also `optimal-4096` and `discrete-4096`. F: 2000 readings, 500 sessions
per setting with reference readings, no reference filter. G1 and G2 use the R37 setting and are
not blind (400 sessions of 2000 readings; 8000 sessions of the short plan).

**What "blind" means here.** Seed and rules were written before the settings were printed, and
no filter ran on a drawn setting before the registration commit. The runner was checked without
looking at a result: it reproduces 29 stored R37 figures bit for bit, its decision rules were
tested on fabricated figures, the whole pipeline ran on settings from a pilot seed with shortened
plans, and a dry run at 5 % of the session counts printed only whether each number exists and is
finite (fixing the analysis before seeing its outcome: MacCoun & Perlmutter 2015,
doi:10.1038/526187a). Every prediction carries a probability stated beforehand; they summed to
8.6 expected confirmations. Their Brier score is 0.217 -- a constant 0.5 scores 0.25, exactly
right probabilities would expect 0.200 -- and the two largest misses are instructive: H17 (0.85,
refuted) and H18 (0.45, confirmed) are about the same comparison.

* **Equal `N`, ten readings: the discrete filter is ahead in every setting, and the registered
  significance rule still failed** (H17 refuted, H18 confirmed; N-63). Squared error of
  `P(x = 1)` against the exact filter at `N` = 16: the optimal proposal is between 31 and 1.1e9
  times less accurate than the discrete filter, in all twelve settings. H17 required the paired
  difference to be significant (Holm) in ten of them; it is in nine. In the three others -- the
  settings with the least noise -- the squared error of the sampled filter is below 1e-9 in half
  the sessions and large in a few: one session of 2000 carries 76 %, 41 % and 38 % of its sum
  (post hoc). The mean of such values has no stable standard error. The rule tested the wrong
  thing, and 0.85 was overconfident.
* **Comparable cost, 200 readings: the advantage is not uniform, and in one setting it is
  reversed** (H21, H22 refuted; N-64). `discrete-64` against `optimal-256`, which takes 1.2 to
  1.5 times as long: the ratio of their squared errors against the reference ranges from 2.8e6
  down to 1.13 and 1.06, and to 0.68 in setting 8 -- no reference readings, fast bit, strongly
  drifting offset -- where `discrete-64` (1.13e-3) is significantly *less* accurate than
  `optimal-256` (7.7e-4, p = 6e-27) and `bootstrap-256` (8.9e-4, p = 4e-13). Without any
  reference the pooled z of the Brier differences is 2.87 for the optimal proposal (3 was
  required) and 6.48 for the bootstrap proposal. R37's "eighty to ninety-five times smaller"
  describes its parameter set, not the region. Post hoc, the ratio orders the twelve settings
  almost by their noise factor (rank correlation −0.86); that is a hypothesis from twelve
  points, not a finding.
* **The statistical tools carry over** (H19, H20, H26; N-65). The likelihood estimate is
  unbiased in all 72 cells (largest |z| 2.07, Bonferroni limit 3.81), the pairing identity holds
  in all 144 cases (2.98, limit 3.98), and under the model the predictive check rejects 3.0 % to
  7.25 % of the sessions (5.0 % on average over the twelve settings; limit 8.27 %).
* **Two filter families give the same answer for the current bit** (H23, H24; N-66). With 4096
  instead of 256 particles the optimal proposal is 13 to 25 times closer to `discrete-1024` in
  all twelve settings (the Monte Carlo rate predicts 16), so the reference is not a private
  opinion of the discrete family. The log-likelihood of `discrete-64` stays within 0.08 of the
  reference with a standard deviation of at most 0.44; `optimal-256` within 0.08 and 0.38;
  `bootstrap-256` lies 0.12 to 0.91 below it with a standard deviation of 0.54 to 2.0.
* **The written bit: a fixed lag, yes; a particle reference for it, no** (H27 confirmed, H25
  refuted; N-67). On 2000 readings the ancestry estimate of the discrete filter is worse than
  the frozen one in all eight settings (pooled z 16.9 and 11.2 for `N` = 16 and 64, no reversal;
  no reference involved). H25 asked whether the reference's own `P(x0 = 1)` still moves after
  the lag: 0.019 in setting 0, limit 0.01. A look after the run (exploratory) shows what that
  figure measures: with 256 / 1024 / 4096 particles the same quantity is 0.038 / 0.020 / 0.009
  in setting 0 and 0.053 / 0.020 / 0.009 in setting 8. Half of the registered figure is the
  reference losing its ancestry over 200 noisy readings, without a single estimate collapsing
  to 0 or 1. The posterior itself does move after the lag -- exactly, by 0.0075 within six
  readings in setting 0, and by 0.060 with 4096 particles in setting 10, where the offset is a
  random walk that is never read. So H25 is refuted as registered, whether the lag rule is long
  enough in setting 0 is open (0.0092 ± 0.0013 with 4096 particles), and the figures for the
  written bit *against the reference* (`mse_initial_*` in the results file) should not be used.
* **Not blind, R37 setting** (H28, H29; N-68). Over 2000 readings the error of `discrete-64`
  against the reference does not grow: late over early 0.90 (0.63 to 1.27), and the error per
  block of 200 readings is flat from the first block on (1.6e-6 to 3.0e-6). What R37 saw between
  the first and the last quarter of 200 readings is a start-up effect. The optimal proposal
  converges at the Monte Carlo rate: 4.45 (3.71 to 5.33) per fourfold `N` from 256 to 1024 and
  4.19 (3.13 to 5.61) from 64 to 256; R37's 3.2 for that step lies inside the interval and had
  come without one.

**What follows for use.** `discrete` stays the default: at equal `N` it was never behind. Do not
quote a fixed advantage for it; with noisy readings and no reference reading, compare it with a
sampled filter with more particles before relying on it. Take the written bit from
`fixed_lag_initial`, with a lag longer than the bit's mixing time when the readings are noisy,
and judge that estimate by its Brier score on simulated sessions, not against a particle filter.
New in the package: `ratio_of_means` (factor between two mean squared errors with a delta-method
interval, sessions as units; Oehlert 1992, doi:10.1080/00031305.1992.10475842).

### The hybrid line on a noise ladder: where the discrete filter's advantage ends (R39, pre-registered)

> **Read with R42.** The comparisons below are between particle filters only. R42 ran the opponents they had left out: a textbook
> filter without sampling beats the two largest filters of R40 and R41 in the mean over the noise levels, and the deterministic
> `merged_filter` beats every particle filter used here. It is the recommended one for this model.

R38 found that the advantage of the discrete filter at comparable cost is not uniform and is
reversed in one of twelve settings, and saw after the run that the ratio followed the noise
factor. R39 turns that observation into a designed experiment: eight new parameter sets, the
measurement noise varied alone on five fixed levels, and rules that predict the side of the
reversal from a number the filter computes about itself. **Twelve of twelve predictions were
confirmed** -- with thresholds that had been fitted on the settings of R38, which is the weaker
kind of confirmation.

**Design** (`docs/HYBRID_LADDER_PROTOCOL.md`, committed in `1a5b211` before the run; results
`docs/HYBRID_LADDER_RESULTS.json`; seed 3920261208; chain `r39` checked from git). Eight base
settings are drawn by the rule of R38, four with and four without reference readings, and each
is run at the noise factors 0.5, 1, 2, 4 and 8 on the noise variance of every instrument: 40
cells that differ within a base setting in one parameter only. Campaign L: 200 readings, 300
sessions per cell, `discrete-16`, `discrete-64`, `optimal-64` and `optimal-256` against
`discrete-1024`; at the highest level on the first 40 sessions also `optimal-4096` and
`discrete-4096`. Campaign S: ten readings, 1000 sessions per cell, `discrete-16` and
`optimal-16` against the exact filter.

**What was seen before, and what the forecasts were worth.** No filter had run on the eight
base settings at any noise level. The design, the form of every rule and every threshold come
from runs on the twelve settings of R38 at the same five levels; the committed exploration
(`docs/HYBRID_LADDER_EXPLORATION.json`) shows the registered rules applied to them: eleven hold
there, H31 does not (5 of 12 base settings at 96 sessions, 8 required). The stated
probabilities summed to 9.8 expected confirmations; their Brier score is 0.042 -- a constant
0.5 scores 0.25, exactly right probabilities would expect 0.141. Twelve forecasts whose
outcomes depend on each other cannot show that those probabilities were too low; and because
every threshold had been fitted in the same region, twelve of twelve is to be read with reserve.

* **Noise alone turns the order** (H30–H33; N-70). `R64`, the squared error of `optimal-256`
  over that of `discrete-64` against the reference, falls at every step of the ladder in every
  base setting (H30 asked for every step but the last): 42 to 7.2e16 at level 0.5, 2.8 to 3.4e6
  at level 1, 0.73 to 108 at level 2, 0.47 to 2.4 at level 4 and 0.29 to 1.06 at level 8. It is
  below 1 in 0, 0, 1, 5 and 7 of the eight base settings, significantly in 0, 0, 1, 5 and 6; at
  level 8 the two others are undecided (1.06 and 0.99). The smaller pair, `discrete-16` against
  `optimal-64`, turns earlier: below 1 in 0, 0, 4, 8 and 8 base settings, significantly in 0,
  0, 2, 5 and 8. With the *same*
  number of components the discrete filter is never behind: the ratio is above 1 in all 40
  cells, between 1.04 and 4.1 at level 8. The reversal of R38 is the rule at high noise, and it
  comes from the fourfold number of particles.
* **The filter can tell by itself** (H34–H37; N-71). The effective number of components `E_N`
  -- `1 / sum(w_i^2)` over the successors the discrete filter holds before it cuts them back,
  averaged over the readings (`trace.ess`) -- orders the 40 cells almost perfectly: rank
  correlation −0.983 with `R64`. The statement "the discrete filter is ahead of the sampled
  filter with four times the particles exactly if `E_N` is below 9/16 of `N`" is right in 40 of
  40 cells for `N` = 64 and in 40 of 40 for `N` = 16. Where `E_N` is at most a quarter of `N`,
  the discrete filter is ahead by a factor of at least 6 (`N` = 64, 18 cells) and 18 (`N` = 16,
  10 cells). The limits belong to the result, and all of them were read after the run. The
  threshold was fitted on the settings of R38 and nothing derives it. In ten of the 80 cases
  the difference is not significant, so "right" means the sign of a point estimate there. On
  the 70 settled cases any threshold between 0.553 `N` and 0.629 `N` does as well; on all 80
  only one between 0.557 `N` and 0.569 `N` -- 0.5 `N` and 0.6 `N` classify 38 and 40 cells for
  `N` = 64 and 38 and 38 for `N` = 16. And the noise level alone classifies 35 and 36 of the 40
  cells (best level threshold chosen on this data): `E_N` adds five and four, without being told
  the level.
* **It shows without a reference, and the reference holds** (H38, H39; N-72). In Brier scores
  against the simulated bit the pooled z of `optimal-64` minus `discrete-16` is +7.2 at level
  0.5 and −22.9 at level 8. In size the reversal is small for `N` = 64 -- at level 8
  `discrete-64` lies 0.0013 and `optimal-256` 0.0007 above the reference's Brier score of
  0.124 -- and larger for `N` = 16 (0.0113 against 0.0026). With 4096 instead of 256 particles
  the optimal proposal is 6 to 10 times closer to the reference (an exact reference would give
  16), and a discrete filter of 4096 components differs from the reference by 4 % to 14 % of
  the smaller candidate error at level 8. That is a distance between two approximations, not a
  bound on the reference's error, and a shared reference can shift a difference either way
  (cross-family review NR-01, recorded below the outcome of the protocol). The per-cell
  ratios, including the ratios of 0.29 to 0.70 at level 8, are therefore ratios against this
  reference; without one, the reversal at level 8 is shown by the pooled Brier comparison
  (z −22.9 for `N` = 16, −5.4 for `N` = 64), not cell by cell.
* **A sign test for short plans** (H40, H41; N-73). On ten readings `discrete-16` is closer to
  the exact filter than `optimal-16` in 83 % to 100 % of the sessions, in all 40 cells. The
  test on the mean rejects everywhere too, yet it is weakest where the factor between the mean
  squared errors is largest (1.5e3 to 2.6e7 at the lowest level, where its z falls to 2.8):
  there a few sessions carry the difference. On long plans the two tests never reject in
  opposite directions, but near the reversal the majority of the sessions and the mean can
  disagree (two cells for `N` = 64, five for `N` = 16): the discrete filter is closer in the
  typical session than on average.
* **A gap in the tests, found after the run** (N-74). The definition of `E_N`, from which four
  rules predict, was not pinned by any test when it was registered: computing it after the cut,
  or as the inverse of the largest weight, went unnoticed by the suite. `tests/test_r39_ess.py`
  now checks it against an enumeration of all bit paths. No figure changes.

**What follows for use.** `discrete` stays the default at equal `N`. Whether `optimal` with
four times the particles would do better can be read from the run itself: average `trace.ess`
over the readings and compare it with `N`. The two limits are the registered ones, a quarter
and 9/16 of `N`, fitted on the settings of R38; the counts describe this run. At or below a
quarter of `N` the discrete filter was ahead by a factor of at least 6, significantly in all 28
cases. Between a quarter and 9/16 of `N` it was ahead in all 19, significantly in 15. At or
above 9/16 of `N` its mean squared error was the larger one in all 33, significantly in 27; in
the six others it was still closer in a significant majority of the sessions. `optimal` took
1.1 to 1.5 times as long. This is a rule of thumb for the declared parameter region, for `N` =
16 and 64 and for 200 readings; it is not derived, and the effective sample size is no
efficiency in general (Elvira, Martino & Robert 2022, doi:10.1111/insr.12500).
New in the package: `sign_test` (exact binomial sign test over sessions; Dixon & Mood 1946,
doi:10.1080/01621459.1946.10501898) and `spearman` (rank correlation with average ranks;
Spearman 1904, doi:10.2307/1412159).

### The self-diagnosis rule on new ground, scored against the bit (R40, pre-registered)

> **Read with R42.** The comparisons below are between particle filters only. R42 ran the opponents they had left out: a textbook
> filter without sampling beats the two largest filters of R40 and R41 in the mean over the noise levels, and the deterministic
> `merged_filter` beats every particle filter used here. It is the recommended one for this model.

R39 confirmed a rule that the discrete filter can apply to itself: `discrete-N` is ahead of the
sampled filter with four times the particles exactly if its effective number of components `E_N` is
below 9/16 of `N`. The thresholds had been fitted on the settings of R38, the new settings came from
the same region, and the rule's verdicts were taken against a reference filter. R40 carries the rule
over *unchanged* to new ground and removes the reference: twenty new base settings, ten of them from
a wider box outside the region of R38; `N` = 32 and 128 instead of 16 and 64; every Brier score
against the simulated bit; and the base setting, not the cell, as the unit of inference. **Six of
six predictions were confirmed, with the positive control passed.** Outside the region, though, the
rule's "behind" side and its advantage over the noise level alone are not shown on their own, and
two decided cells contradict the rule.

**Design** (`docs/HYBRID_TRANSFER_PROTOCOL.md`, committed in `73b049b` before the run; results
`docs/HYBRID_TRANSFER_RESULTS.json`; seed 4020261215; chain `r40` checked from git). Twenty base
settings, ten by the drawing rule of R38 ("inside") and ten from a box with rates between a ninth
and nine times their defaults, at least two of five parameters outside R38's ranges ("outside");
each at six noise factors from 0.35 to 11.2 (five doublings): 120 cells. Campaign L: 1000 sessions
of 100 readings per cell with `discrete-32`, `optimal-32`, `optimal-128`, `discrete-128` and
`optimal-512`, Brier score against the simulated bit. Per base setting the `z` of its cells are
averaged on the side the rule names ("ahead", "behind"), for equal `N` ("equal"), and where the rule
and a noise-only baseline disagree; four exact sign-flip tests over the base settings (Holm).
Campaign S: 500 sessions of 12 readings per cell with the exact filter as well, a positive control
that voids every verdict if scoring against the bit is not unbiased where it can be checked.

**What was seen before, and what the forecasts were worth.** No filter had run on the twenty base
settings. The rules were written before any Brier score, difference or verdict of the design was
computed (a scan of `E_N / N` alone on pilot settings set the number of base settings and the
pooling over `N`); the stated probabilities were set after an exploration with the draft runner on
twenty pilot base settings at a quarter of the sessions (`docs/HYBRID_TRANSFER_EXPLORATION.json`),
where H46 failed. They expected 4.5 confirmations; their Brier score is 0.150 (a constant 0.5 scores
0.25, exactly right probabilities would expect 0.100), most of it from H46, stated at 0.10 and
confirmed.

* **Both sides of the rule, and equal `N`** (H42–H44, H47; N-76). Where the rule says "ahead", the
  discrete filter is ahead in all 20 base settings (exact p = 2 / 2^20); where it says "behind", the
  sampled filter is ahead in ten of the eleven base settings that have such cells (p = 0.0029); at
  equal `N` the discrete filter is ahead in all 20. Cell by cell, of 120, the pair for `N` = 32 is
  decided "ahead" in 54 and "behind" in 18, the pair for `N` = 128 in 17 and 3; at equal `N` the
  discrete filter is decided ahead in 111 and 108 cells and behind in one. No (cell, N) with `E_N`
  at most a quarter of `N` is decided "behind" (148 of 240 lie there). In size the differences are
  small: for the rule's pairs at most about 1.4 % (`N` = 32) and 0.3 % (`N` = 128) of the Brier
  score against the bit, at equal `N` 0.8 % to 4.7 % -- where the discrete filter took about 2.6
  times as long.
* **Better than the noise level alone -- narrowly** (H45, H46; N-77). Where the rule and the
  baseline "noise factor below `sqrt(N / 8)`" disagree, the rule is right more often or by more: 14
  base settings contribute, ten positive, p = 0.016 (Holm limit 0.05). Stratum by stratum this is
  not significant (inside p = 0.063, outside p = 0.20), and outside only three base settings reach
  the "behind" side at all. Among decided cells the rule's balanced accuracy is 0.963 (`N` = 32) and
  1.0 (`N` = 128, at the minimum of three cells "behind") -- but, computed after the run, the
  baseline's is 0.907 and 1.0, so H46 does not separate the two, nor does H42; H43 and H45 do (on
  its "behind" side the baseline fails the test of H43, p = 0.27). Two decided cells contradict the
  rule, both outside: `s12/x2.8` (`E_32` at 0.586 `N`, decided "ahead") and `s17/x11.2` (0.428 `N`,
  decided "behind"); for `N` = 32 no threshold classifies all 72 decided cells.
* **The bit as the yardstick** (control; N-78). On the 12-reading plans the Brier difference against
  the bit agrees with that against the exact filter: 84 tests (80 per base setting and pair, 4
  pooled), none rejected, largest `|z|` 2.40 -- no bias was detected where it can be checked. By
  design no verdict of R40 depends on a reference filter (the concern of the cross-family review of
  R39). The price is power: on those plans the median ratio of `|z|` against the bit to `|z|`
  against the exact filter is 0.05 to 0.17 per pair; a loss of this order is why the verdicts are
  taken per base setting and one reason why 48 and 100 of the 120 cells stay undecided for `N` = 32
  and 128.

**What follows for use.** The rule of R39 -- average `trace.ess` over the readings and compare it
with 9/16 of `N` -- held for `N` = 32 and 128, pooled over base settings inside and outside the
region it was fitted in (outside alone, only its "ahead" side is shown). It is a rule of thumb with
exceptions, not a boundary; it beat the noise level alone by a small margin; the differences it
decides are at most about 1.4 % of the Brier score against the bit; and the sampled filter with four
times the particles took 1.3 to 1.5 times as long. New in the package: `sign_flip_test` (exact
two-sided randomisation test over cluster values; Fisher 1935, *The Design of Experiments*, section
21), `cluster_t_test` (t-test over cluster values with `k - 1` degrees of freedom; Ibragimov &
Mueller 2010, doi:10.1198/jbes.2009.08046) and `student_t_two_sided`.

### Rule against noise level, where they disagree (R41, pre-registered)

> **Read with R42.** The comparisons below are between particle filters only. R42 ran the opponents they had left out: a textbook
> filter without sampling beats the two largest filters of R40 and R41 in the mean over the noise levels, and the deterministic
> `merged_filter` beats every particle filter used here. It is the recommended one for this model.

In R40 the rule beat the noise level alone only narrowly (H45, p = 0.016), with a test that assumes cluster values
symmetric about zero. The exact sign test, which does not, gives p = 0.180 on the same fourteen values. R41 asks the
question again, with that test, on 64 new base settings outside the region of R38, and only in cells where rule and
baseline disagree or where the rule is suspected to fail. **Three of four predictions were confirmed, the fourth was refuted
(stated beforehand at 0.15): the rule carries information that the noise level does not; close to its own threshold it is not
shown to be right.**

**Design** (`docs/HYBRID_CONTEST_PROTOCOL.md`, committed in `b9b597c` before the run; results
`docs/HYBRID_CONTEST_RESULTS.json`; seed 4120261222; chain `r41`). `E_N` is measured in 60 pilot sessions per cell with their
own random streams; it selects 207 (`N` = 32) and 149 (`N` = 128) of 384 cells, which then get 1000 and 600 fresh sessions of
100 readings. One value per base setting, exact two-sided sign test, one Holm family. A positive control with the exact
filter (260 tests, none rejected) voids every verdict if it fails.

| Where | Base settings in which the rule is right | p | Verdict |
|---|---|---|---|
| `N` = 32, rule and noise baseline disagree (H48) | 45 of 55 | 2.1e-6 | confirmed |
| `N` = 128, the same (H49) | 46 of 55 | 4.3e-7 | confirmed |
| `N` = 32, rule says "behind" (H50) | 31 of 31 | 9.3e-10 | confirmed |
| `N` = 32, `E_N` from `3 N / 8` to `9 N / 16` (H51) | 18 of 30 | 0.36 | refuted, not against the rule |

* **Not only against one cut-off** (N-80). In the cells of H48 and H49 the rule nearly always says "ahead", and a constant
  "ahead" does as well there; these two tests alone show only that the cut-off of R40 is too low in these cells. A
  supplement, fixed after the registration but before the results existed, compares the rule with the cut-offs on the noise
  level from that of R40 upwards and with the constant answer; the rule wins each comparison for both `N` (largest p 0.0013). Lower cut-offs were not tested.
* **At equal run time** (N-83, not registered). Against `optimal-96`, as slow as `discrete-32` here, the rule is right in 48 of
  55, 29 of 31 and 26 of 30 base settings for the three roles of `N` = 32.
* **Small gains** (N-84). Following the rule instead of the baseline saves 0.68 % (`N` = 32) and 0.18 % (`N` = 128) of the Brier
  score in the cells where they disagree. Where the rule says "behind", the sampled filter saves 1.6 % and 0.30 % in the mean, at
  most 8.1 % in a single cell (post hoc).

**What follows for use.** Average `trace.ess` over the readings (R41 also averaged over 60 sessions; a single session was not
tested) and divide by `N`. From about 3/4 upwards take the sampled filter with four times the particles: it was ahead in 24 of
24 (`N` = 32) and 15 of 16 (`N` = 128) base settings. Between 3/8 and 3/4 neither filter is shown to be better slice by slice;
9/16 is the cut that was tested, not a boundary. Below 3/8 keep the discrete filter, also at noise levels at which the noise
alone would speak against it: there it was ahead in 38 of 38 and 36 of 38 base settings. These zones were read off after the
run (post hoc). At equal run time, tested for `N` = 32 only and not registered, the discrete
filter was ahead in 26 of 30 base settings between 3/8 and 9/16. A predictor built from noise, switching rates and drift
together was not tried. New in the package: `median_interval` and `share_interval` (Clopper-Pearson).

### Merging instead of sampling: a deterministic filter for long sessions (R42, pre-registered)

R37 to R41 asked which *particle* filter follows the hybrid model best. They never asked whether sampling is needed. It is
not: given the path of the bit the offset has the same variance on every path, so the posterior is a set of weighted points on
four lines, and points that lie close together can be merged. `merged_filter` replaces the points within `width` standard deviations of each other
by at most two that keep mass, mean, variance and third moment. It is deterministic, its cost per reading does not grow with
the session, and its mean error has a proven bound (`error_bound`). **Six of seven predictions were confirmed, the control passed; the seventh
ended undecided.**

**Design** (`docs/HYBRID_MERGE_PROTOCOL.md`, committed in `9106a62` before the run; results `docs/HYBRID_MERGE_RESULTS.json`; seed
4220261228; chain `r42`). 64 new base settings, six noise levels, 100 sessions of 100 readings per cell. The reference is the same filter with
`width` = 1/16, checked against a point-mass filter that shares no code and no idea with it and, on short plans, against the exact filter.

| Filter | Median squared error, current bit | Largest | ms per session |
|---|---|---|---|
| `discrete-128` | 2.8e-5 | 0.001 | 32.6 |
| `optimal-512` | 1.3e-4 | 6.2e-4 | 45.8 |
| one Gaussian per pair of bits (textbook, Kim 1994) | 9.1e-7 | 2.7e-4 | 0.9 |
| `merged_filter`, `width` = 1 | 3.8e-11 | 4.2e-9 | 11.0 |
| `merged_filter`, `width` = 0.5 (default) | 2.4e-13 | 1.4e-11 | 19.2 |

* **Accuracy** (H52, H53). With `width` = 1 the median gain is 6.06 (5.36 to 6.47) orders of magnitude against `discrete-128` and 6.63 (6.35 to
  7.11) against `optimal-512`, and the filter is in all 64 base settings both more accurate and faster. Halving the width divides the error by about
  2 to the power 3.99.
* **Even a textbook filter is ahead** (H54). One Gaussian per pair of bits beats both sampled filters in most base settings (56 and 61 of 64) at a
  small fraction of the time. This holds for the mean over the noise levels; at the three lowest levels it is closer than `discrete-128` only in 11 to 28 of 64 cells.
* **More particles do not help** (post hoc, one session per cell, `docs/HYBRID_MERGE_SUPPLEMENT.json`). Even `discrete-4096` is farther from the reference than `width` = 1 in 64 of 64
  base settings and takes 125 times as long. The textbook filter does lose to it (22 of 64).
  At the two lowest noise levels `discrete-4096` is closer than `width` = 1 in 58 and 44 of 64 cells; both errors are negligible there.
* **The advice of R41 on `E_N` holds on new ground at its ends** (H55, H56), if you must sample: the discrete filter was closer below 3/8 in 284 of 287 and
  316 of 321 cells, from 3/8 to 3/4 in 28 of 52 and 21 of 33, from 3/4 upwards in 3 of 45 and 4 of 30 (`N` = 32 and 128). Whether 9/16
  is the right cut is still not decided (H57, 15 of 26).
* **A single session usually tells the side** (H58): by its own `E_N` the rule names the closer filter in 99 % and 99 % of the sessions in the low zone and
  83 % and 73 % in the high zone (median base setting).

**What follows for use.** Use `merged_filter`. Its default `width` = 0.5 costs 19 ms for 100 readings here; compare two widths if one session matters.
The particle filters stay for models this argument does not cover: several continuous quantities, or noise that depends on the bit.
In practice the gain is speed, determinism and a likelihood without sampling noise; errors of 0.01 in a probability rarely
change a decision.

### Planning in the hybrid model: read first, calibrate afterwards (R43)

The hybrid line could filter but not say which reading to take next. `hybrid_plan.py` closes that gap: `HybridPlanner(model,
objective)` computes the best rule with STOP for at most four further readings, by dynamic programming over the merged
components with an integral over the reading. It is numerical, not exact; `step` and `width` set the accuracy, and every
stored figure was computed on two grids (largest relative difference 1.7 %, 0.6 % in all cells but one).

`docs/HYBRID_PLANNING_RESULTS.json` holds 54 deterministic cases: the default model with the prior variance of the
sensor offset from 1/64 to 16, the noise variance at half, one and two times its default, and one to three readings. No
prediction was registered; these are figures, not tests of a hypothesis. Default noise:

| Prior variance of the offset | Best rule, 3 readings | First reading | Greedy rule | Two-step rule | Best fixed plan |
|---|---|---|---|---|---|
| 1/64 | 0.0674 | fast | 0.0680 | 0.0674 | 0.0843 |
| 1/16 | 0.0793 | fast | 0.0819 | 0.0793 | 0.0938 |
| 1/4 (default) | 0.0902 | fast | 0.0905 | 0.0902 | 0.0969 |
| 1 | 0.0936 | fast | 0.0936 | 0.0963 | 0.0982 |
| 4 | 0.0940 | fast | 0.0940 | 0.0966 | 0.0986 |
| 16 | 0.0941 | fast | 0.2500 | 0.0966 | 0.0987 |

* **A one-step rule cannot see what a calibration is for.** Before the first target reading the offset is independent of
  both bits, so one step ahead a reference reading carries no information, in any model of this class (it can only act on the
  current bit through its back-action). In none of the cases here does the greedy rule start with one. With two readings left the best rule starts with the reference as soon as the prior variance of the
  offset is 1 or more; the greedy rule loses 1.3 % to 3.4 % there, and at 16 it stops at once and leaves the whole loss of 0.25
  where 0.08 to 0.16 is possible.
* **With three readings the order turns round.** The best rule then starts with the target in all 18 models, and the best fixed
  plan is fast, reference, fast wherever the offset variance is 1/16 or more: the bit is read at once and the reading is
  understood afterwards. Calibrating first costs 2.9 % more at a prior variance of 1 (default noise).
* **So looking two steps ahead is not enough either.** For offset variances from 1 upwards the two-step rule plans for the
  two readings it sees, starts with the reference and loses 1.7 % to 2.9 %; up to 1/4 it loses nothing measurable. When three readings are
  affordable, use the full depth (`solve(horizon=3)`, seconds in pure Python).
* **Looking at the data pays** 2 % to 20 % of the loss of the best fixed plan with three readings, most where the offset is
  nearly known; with two readings and an offset variance of 1 or more, nothing.

### Estimating the hybrid model from its readings (R44, pre-registered)

Up to here the parameters of the hybrid model were known. `hybrid_fit.py` estimates them from recorded sessions with the deterministic likelihood of `merged_filter`:
`fit_hybrid` (maximum likelihood, or with `prior_sd` a posterior mode around a guess), `likelihood_interval`, `wald_interval`, and, before any
measurement, `session_information` (how many sessions of this plan until a parameter is known to 20 %?) and `start_information` (what no plan can beat).

Ten predictions with stated probabilities were registered in `96a924e` before any estimate was made on 64 new base settings (`docs/HYBRID_FIT_PROTOCOL.md`; seed
4420261228; chain `r44`): three noise levels, 24 sessions of 100 readings, all five parameters unknown. **Eight are confirmed, one is undecided (H67), one is
refuted (H63).** Loss in nats per fresh session, and mean squared error of the probability of the written bit against the filter with the true parameters:

| Estimate from 24 sessions | Loss | Written bit |
|---|---|---|
| `fit_hybrid`, maximum likelihood | 0.116 | 0.0475 |
| the same around a guess (`prior_sd` = 2) | 0.102 | 0.0217 |
| the same around a guess that is wrong by a factor of 7.4 in every parameter | 0.107 | 0.0296 |
| the two parameters of the start kept at the guess | 0.787 | 0.0444 |
| the bit treated as linear-Gaussian noise | 0.284 | 0.0664 |
| 8 sessions only | 0.320 | 0.1008 |
| no estimate, the guess as it is | 28.387 | 0.0747 |

* **It works about as well as the large-sample law says** (H59, H62, H64). The loss is 1.117 (0.987 to 1.247) times `d / (2N)`, and 95 % likelihood-ratio intervals cover in 95.6 %.
* **Say what you believe** (H65, H66, H68). A guess with a wide prior halves the error of the written bit. Fixing the same guess is far worse than believing it a little.
* **Plan in two steps** (no prediction). A number of sessions planned from the guess is within a factor of 2 of the number needed in about a third of the
  cells; planned from the maximum-likelihood estimate of 8 sessions, in 85 % to 97 % of the cells that gave a plan. In the median cell a rate takes about 33 sessions until it is known to 20 %, `prior_one` 534.
* **Rates can run away** (H63). If both rates are large only their ratio matters, and the likelihood is a level ridge. In 3 of 192 cells the estimate
  ran up this ridge, once to 525 for a true 0.28, which refutes the prediction about planned errors. The module now names both rates in `at_edge` there; with a
  prior it did not happen. Apart from that the planned errors are right: 94.9 % of 450 estimates lie within 1.96 of them (post hoc).

**What follows for use.** Measure about 8 sessions, estimate with `fit_hybrid(guess, sessions)`, plan the rest with `session_information` at that estimate, and give the
final fit `prior_sd=2.0` if you have a guess worth believing. Look at `at_edge` before you quote a rate or plan with it. (Planning from an estimate
with a prior was not measured.) All of this assumes that the readings come from the model.

### Does the estimated model fit its readings? (R45, pre-registered)

An estimate always comes out, also from readings the model cannot produce. `check_hybrid(guess, sessions)` estimates the parameters and then asks whether the readings look like
readings of the estimated model: six measures of the normal scores (mean, spread, neighbours, largest score, one instrument, one session) and a score test of every
parameter that was *not* estimated (noise and back-action of each instrument, `bias_ar`).

Eight predictions with stated probabilities were registered in `38d665d` before any estimate was made on 64 new base settings (`docs/HYBRID_CHECK_PROTOCOL.md`; seed 4520261228;
chain `r45`): 24 sessions of 100 readings, five estimated parameters, right laboratories and seven kinds of wrong ones. **All eight are confirmed.** Laboratories rejected at the 5 % level:

| Laboratory | Cells | Quick check | Simulated check | A test that knows the error |
|---|---|---|---|---|
| right | 192 | 4 | 8 | |
| noise variance of the most used instrument 1.25 times the assumed one | 64 | 43 | 42 | 56 |
| noise variance of the least used instrument 1.5 times | 64 | 45 | 47 | 56 |
| back-action of the most used instrument 2.5 times | 64 | 22 | 20 | 34 |
| `bias_ar` 0.97 times: the offset returns to zero faster | 64 | 47 | 50 | 50 |
| 1 % of the readings off by 4 standard deviations | 64 | 42 | 42 | |
| the most used instrument shows a one as 0.85 | 64 | 38 | 36 | |
| one session of 24 with twice the noise variance | 64 | 33 | 31 | |

* **The quick check is enough** (H70, H73). It needs one estimate instead of twenty and finds as much; it rejects 2.85 % of right models at a nominal 5 %.
* **Both halves are needed** (H71, H72). The usual residual measures find the change of `bias_ar` in 2 of 64 cells, the score tests an odd day in 3 of 64.
* **It says where to look, not always whom to blame** (H75). `suspects` lists the assumptions that explain the readings about equally well. If the back-action is wrong that is
  usually more than one instrument: with estimated rates only the ratio of two back-actions can be seen, whatever the plan. The registered module named only the largest and was right in 2 of 22 such
  cells, which the confirmed pooled figure (136 of 157) hides.
* **No rejection is no proof.** The check misses 99 of 256 wrong assumptions of this size; they cost 0.21 nats per fresh session, twice what the estimation itself costs.

**What follows for use.** Run `python -m atomic_information_lab hybrid-check --sessions FILE` before you quote an estimate. With fewer than some 200 readings add
`--replicates 99`: of 200 right laboratories with 80 readings the quick check rejects 22, the simulated one 11 (exploratory, `docs/HYBRID_CHECK_SUPPLEMENT.json`). The command says so itself.

### Which plan settles the parameters? (R46, pre-registered)

R44 and R45 estimated with plans drawn at random. The best plan depends on the parameters it is meant to find, so the simplest rival came first: one fixed cycle of five readings for everybody, against the cycle of somebody who
knows the true parameters, chosen from all 51 by Fisher information. Seven predictions with stated probabilities were registered in `d7e5c1a` (`docs/HYBRID_DESIGN_PROTOCOL.md`; seed 4620261229; chain `r46`; 64 new base settings, three
noise levels, sessions of 100 readings). **Six are confirmed, one is refuted (H81).** Squared error relative to the fixed cycle fast, reference, precise, precise, reference (95 % interval):

| Cycle | All five parameters, 24 sessions | Rates only, 24 sessions | All five, 8 sessions | Rates only, 8 sessions |
|---|---|---|---|---|
| chosen with the true parameters, for all five | 1.02 (0.88 to 1.19) | 1.03 (0.85 to 1.26) | 1.00 (0.87 to 1.14) | 1.04 (0.84 to 1.28) |
| chosen with the true parameters, for the rates | 1.76 (1.38 to 2.25) | 0.78 (0.64 to 0.95) | 1.25 (1.07 to 1.46) | 0.71 (0.60 to 0.84) |
| four times precise, then reference | 1.78 (1.42 to 2.24) | 0.80 (0.65 to 1.00) | 1.24 (1.06 to 1.44) | 0.75 (0.62 to 0.90) |
| drawn at random | 1.59 (1.31 to 1.91) | 1.41 (1.11 to 1.78) | 1.17 (0.97 to 1.41) | 1.18 (0.90 to 1.54) |

* **Nothing to gain from a planner here** (H77). For all five parameters the fixed cycle does as well as the one chosen with the truth: 0.98 times its loss (0.84 to 1.14).
* **For the rates alone the mixed cycle has a price** (H80, H81). It loses 1.29 times as much as the cycle chosen for them (1.06 to 1.57); the limit was 1.5. Four times precise, then reference, is as good as the chosen one.
* **The sharp cycle is nearly blind to a wrong back-action** (H82, H83). If that of `precise` is 2.5 times the assumed one, the check of R45 finds it in 18 of 64 laboratories with the mixed cycle and in 2 with the sharp one.
  A noise variance 1.6 times the assumed one is found in 53 of 64 with either.

**What follows for use.** Measure in the cycle `fast,reference,precise,precise,reference`. Take `precise,precise,precise,precise,reference` if you want the rates only and trust your figures for the back-action. All of this holds for the three instruments
of the default model; with others, compare cycles with `session_information`. Half of the random cycles had no reference reading, and part of their loss comes from that.

## How it is verified

* **Independent oracle** (`tests/_oracle.py`, no import of the package):
  exact rational arithmetic (`fractions.Fraction`) over *unnormalised* forward
  messages per observation history, with the Markov step computed by
  uniformisation instead of the closed form; plus brute force over **every**
  deterministic policy for `h ≤ 3` (7 204 policies with STOP, 2 187 without)
  using explicit hidden-path enumeration.
* Posterior marginals (not only values) are compared, because values are
  invariant under relabelling `x ↔ 1−x` and would not reveal swapped rates.
* Golden values from the historic result files; structural properties
  (monotonicity in `h`, dominance chain, normalisation over the full tree,
  strict propriety of the Brier score); negative controls each paired with a
  positive control; fail-closed tests at every public boundary and the CLI.
* **Policy cross-evaluation** (`tests/test_policy_cross_evaluation.py`): the
  package's *decisions* -- its own belief filter plus its own Bellman choice --
  are replayed inside the oracle's dynamics and scored by the oracle; the score
  must equal the oracle's optimum and, for `h ≤ 3`, the brute-force minimum.
  A value comparison alone cannot see a wrong decision whose value is computed
  correctly elsewhere; negative controls (never stopping, greedy, one wrong
  decision at depth 2) are detected.
* **Metamorphic relations** (`tests/test_metamorphic.py`, no oracle): flipping
  every reading, relabelling the bit (`k01 ↔ k10`), permuting hypotheses or
  actions, splitting a hypothesis into identical copies, rescaling
  `λ ↔ E` and adding a dominated action must leave the results unchanged.
  They see errors without any reference values, but not every error: rates
  swapped consistently everywhere keeps every relation true.
* **Simulation of the generative story** (`tests/_simulator.py`,
  `tests/test_generative_simulation.py`): a Monte-Carlo simulation written
  from the verbal model alone (Gillespie jumps, no matrices, no shared code)
  is compared with the package per reading pattern -- probability and
  posterior of `x0`, `x`, "changed" and the model index -- by binomial
  z-scores (`|z| ≤ 5`; measured null 2.0–2.7, wrong stories 28–91). This is
  the only check that sees a consistent transcription error such as swapped
  rates.
* **Reproducible mutation probe** (`scripts/mutation_probe.py`, four sharded CI jobs balanced by measured suite cost, `--shard K/N`, each running four suites at a time, `--jobs N`):
  148 mutants (model, planner, retention, identifiability, estimator, profile likelihood, the
  Gaussian line, the hybrid line with its merged filter and its planner, the session-paired statistics and the cluster-level tests; the
  count is pinned by a test) are applied to a copy of `src/`; each
  suite's verdict (`relation`, `guard`, `survives`, `hang`) is compared with the
  expected one, after a green baseline and a check that the copy is what was
  imported. No verdict without a measurement: a suite of which no test ran is an
  error, a survivor must have run as many tests as the baseline, and a suite that
  runs into its time limit is a `hang`, never a kill. It records the limits too: M7 (swapped rates) survives the
  metamorphic suite and is killed by the simulation; M8 (decision rule one
  step short, values unchanged) is killed only by the policy cross-evaluation.
* **Another math library** (`tests/_fuzzy_libm.py`): the results of `exp`, `log`, `erfc` and the other functions
  taken from the C library move by at most one unit in the last place, and the tests must still pass (a CI
  job of its own). A figure that is compared bit for bit with a stored one passes on the machine that wrote it
  and fails on another; this shows it on every machine.
* **Green means executed** (`tests/conftest.py`): in CI a test that skips itself, for want of the git history say,
  fails the run, and the tests must leave the working tree as it was. A test that leaves a module constant changed is
  reported at the test that did it: later tests of the same process would check something else, and whether that shows
  depends on their order and on how they are spread over processes (this happened in the registration of R44).
* **Separate outputs and Pareto list** (R31): `policy_profile` against the exact
  rational oracle for optimal, forced, greedy and every fixed sequence up to
  length 3, and against explicit hidden-path enumeration; the Pareto list
  against a second, differently written front with soundness and completeness
  checks; Fisher eigenvalues, determinant and condition number against exact
  rational linear algebra (`tests/test_r31_*.py`; mutants M28–M33, all killed
  by assertions).
* **Profile likelihood** (R32, `tests/test_r32_profile_likelihood.py`): the
  profile statistic against the hidden-path oracle with its own global search
  (log grid and golden section) over the nuisance parameter; the local limit
  against the Cramér–Rao curvature with the cubic term measured; flat profiles
  at every exact witness and the label swap as a second zero; the definitions
  of `bounded_sessions`, nested intervals and the Wilks threshold exactly;
  non-converged points never close an interval; the consumer contract of the
  CLI; mutants M34–M38. R33 adds regressions for four defects of the inner
  optimisation found in self-review (M39–M42), the observed-data statistic
  against log-likelihood differences of `fit_mle` (M43), and the
  pre-registered results.
* **Hybrid line and session-paired statistics** (R37, `tests/test_r37_*.py`): the exact filter
  against the path-enumeration oracle and against three exact long-sequence limits (known
  offset, frozen bit, reference readings only); the discrete particle filter equal to the exact
  filter while the mixture fits; the Fearnhead-Clifford resampling unbiased by quadrature over
  its random number; the likelihood estimate unbiased for every filter; the session generator
  against a simulation written from the verbal model (Gillespie jumps, `random.gauss`), with
  two wrong stories as power controls; the pairing identity against the exact filter; level and
  power of the predictive check. The registered results are checked four ways: every verdict
  re-derived from the stored numbers by rules written again in the test, the `N = 16` cells of
  campaign A recomputed from all 2000 registered sessions, provenance from git, and the chain
  `r37` with nine fabricated broken histories as negative controls. Mutants M57–M81.
* **Blind follow-up of the hybrid line** (R38, `tests/test_r38_*.py`): the settings sampler
  against the rule written again; the decision rules on fabricated figures (each rule crossed
  alone refutes exactly its prediction, figures just inside a rule keep every verdict); the
  per-session functions against direct computations; 29 stored R37 figures reproduced bit for
  bit by the new runner (`--replay-r37`); the whole pipeline on pilot settings with shortened
  plans; `ratio_of_means` against a hand computation, with its coverage measured on skewed
  paired samples. The registered results are checked six ways: every verdict re-derived from
  the campaign figures by rules written again, the blocks stored next to the verdicts against
  those figures, the settings against the table and the digest of the protocol, the `N = 16`
  cells of campaign D recomputed for two settings (2000 sessions each) and forty sessions of
  campaign E for one, provenance from git, and the chain `r38` with nineteen fabricated broken
  histories as negative controls. Mutants M82–M84.
* **Noise ladder of the hybrid line** (R39, `tests/test_r39_*.py`): `sign_test` against the
  binomial sum written out and `spearman` against a hand computation; the design sampler
  against the rule of R38 and the protocol's table; the decision rules on fabricated figures
  (each rule crossed alone refutes exactly its prediction, figures just inside keep every
  verdict); four stored R38 figures reproduced bit for bit (`--replay-r38`); the quoted
  exploration figures against the committed file; the effective number of components of the
  exact and of the discrete filter against the weights of all bit paths, with a case where the
  cut matters. The registered results are checked six ways: every verdict re-derived from the
  cell figures by rules written again, the blocks stored next to the verdicts against those
  figures, the base settings against the table and the digest of the protocol, two cells of
  campaign S recomputed from all 1000 sessions and forty sessions of one cell of campaign L,
  provenance from git, and the chain `r39` with 23 fabricated broken histories as negative
  controls. Mutants M85–M89.
* **Transfer test of the hybrid line** (R40, `tests/test_r40_*.py`): `sign_flip_test` against an
  enumeration of all sign patterns written separately, with its level checked exactly;
  `student_t_two_sided` against closed forms, critical values and a numerical integration of the
  density; `cluster_t_test` against a direct computation; the design sampler against the rule
  written out again and the protocol's table; the decision rules on fabricated figures (a crossing
  refutes the predictions it touches and no other; a failed control voids all); the scoring identity
  by simulation; the runner against its draft (only the stated probabilities differ); the quoted
  exploration figures against the committed file. The registered results are checked five ways:
  every verdict and every stored block re-derived from the cell figures with code written again (own
  Holm, own exact sign-flip test by meeting in the middle, own t tail by numerical integration, own
  pooling for the control), the base settings against the table and the digest of the protocol, one
  cell of campaign S recomputed from all 500 sessions with all six filters and the two filters with
  32 components of one cell of campaign L from all 1000 sessions (exactly on Linux, the platform of
  the run; within one standard error elsewhere, because the discrete filter merges components that
  are equal as floats, so its path depends on the last bit of the readings), provenance from git,
  and the chain `r40` with 24 fabricated broken histories as negative controls. Mutants M90–M95.
* **Contest between rule and noise level** (R41, `tests/test_r41_*.py`): `median_interval` and `share_interval` against
  exact binomial tails, with the level of the sign test and of `sign_flip_test` on a skewed example computed exactly; the
  decision rules on fabricated figures; the runner against its draft (only the stated probabilities differ). The registered
  results are checked five ways: every verdict, share, median, the control and the supplement re-derived from the cell
  figures with code written again, the evaluated cells against the pilot values, one cell recomputed from all 1000 sessions
  (Linux), provenance from git, and the chain `r41` with 18 altered settings and two broken histories as negative
  controls. Mutants M96–M99.
* **Merged filter** (R42, `tests/test_r42_*.py`): the two points of a cell against a case solved by hand and against the
  moments of random cells; one merge against the proven bound, with a worst case that reaches 85 % of it; the average total
  variation of the joint posterior of both bits and the offset against the bound for whole sessions; short sessions against
  the path sum of `tests/_hybrid_oracle.py`, long ones against a point-mass filter (`tests/_hybrid_grid.py`) that knows
  neither paths nor components; the number of components against its limit; relabelling the bit. The registered results are
  re-derived from the cell figures with code written before the run and independently of the runner (zones, sign tests in
  exact rational arithmetic, Holm, medians, control); one cell is recomputed from the registered streams (Linux);
  provenance and the chain `r42` are checked from git, with 18 altered settings and two broken histories as negative
  controls. Mutants M100–M105.
* **Planning in the hybrid model** (R43, `tests/test_r43_*.py`): values one and two readings ahead against nested Simpson
  integrals over the path sum (`tests/_hybrid_plan_oracle.py`; another rule, other points, no recursion in the belief); the
  value of a rule against 1500 simulated sessions filtered exactly; limits with a known answer; the inequalities every
  dynamic programme obeys; the greedy rule's blindness for calibration on 25 random models. Mutants M106–M111.
* **Estimating the hybrid model** (R44, `tests/test_r44_fit.py`, `tests/test_r44_runner.py`, `tests/test_r44_results.py`): likelihood and scores against sums over
  all paths of the bit and finite differences, the search on data sets with false maxima, the bounds per session in closed form; every verdict of the
  registered run from separate code committed before it, one cell recomputed with the public filter, altered results as negative controls. Mutants M113–M131.
* **Checking the fit** (R45, `tests/test_r45_check.py`, `tests/test_r45_runner.py`, `tests/test_r45_results.py`): normal scores against the innovations of one
  multivariate normal density, score tests against likelihood-ratio tests that estimate the parameter in question, their slopes against difference quotients in 120 digits, the level where it is exact; every verdict of the
  registered run from separate code committed before it, altered results as negative controls. Mutants M132–M148.
* **Choosing the plan** (R46, `tests/test_r46_runner.py`, `tests/test_r46_results.py`): the information behind the choice against the public function, which computes it from another likelihood; every verdict of the
  registered run from separate code committed before it, one estimate and one check recomputed from their streams, altered results as negative controls. No new library code, so no new mutants.
* **Restartable runs** (`scripts/run_journal.py`, `tests/test_run_journal.py`; for registered runs after
  R41, whose first attempt was lost to a restart of the machine): a run killed between units, inside the
  last line of its journal or after a worker's error ends with the result of the uninterrupted run, bit
  for bit; a journal of another seed, code digest or work list, or one with a damaged line, is refused.
  Progress is shown as counts only: a decision to stop or go on that depends on interim figures would
  void the error rates of a registered test.
* Mutation probes: each guard was removed in turn and the corresponding test
  was required to fail (15/15).

What these checks establish, in the terms `scripts/research_gate.py` reports
under `claims`: **value agreement** and **policy optimality** on the tested
grids are *measured*; **independence of the specification** is *not measured*
by the gate (the oracle is a second transcription of the same equations); the
simulation of the generative story narrows this statistically for the tested
sequences, it is not a proof; **physical validity** is *not claimed*.

## Usage

```bash
python -m pip install .
python -m atomic_information_lab solve --horizon 4
python -m atomic_information_lab solve --horizon 1 --forced
python -m atomic_information_lab reproduce --table single
python -m atomic_information_lab solve --horizon 4 --retention-limit 0.08 --retention-mode expected
python -m atomic_information_lab identify --design fast,precise,reference,precise --known-write
python -m atomic_information_lab solve --horizon 4 --profile
python -m atomic_information_lab designs --length 5 --pareto
python -m atomic_information_lab profile-likelihood --design fast,reference,precise --known-write \
    --free k01,backaction:precise --sessions 1000,100000
python -m atomic_information_lab lr-interval --design fast,reference,precise --known-write \
    --free k01,backaction:precise --param k01 --counts counts.json
python -m atomic_information_lab gaussian --horizon 6
python -m atomic_information_lab hybrid --plan fast,fast,precise,reference --repeat 50 --seed 3
python -m atomic_information_lab hybrid --plan fast,fast,precise,reference --repeat 2 --kind exact
python -m atomic_information_lab hybrid --plan fast,fast,precise,reference --repeat 50 --kind merged --width 0.5
python -m atomic_information_lab hybrid-plan --horizon 2 --bias-prior-var 4
python -m atomic_information_lab hybrid-plan --horizon 1 --history reference=0.31,fast=1.12
python -m atomic_information_lab hybrid-sessions --plan fast,precise,reference,fast,fast --repeat 20 --target 0.2
python -m atomic_information_lab hybrid-fit --sessions sessions.json --prior-sd 2
```

```python
from atomic_information_lab import Problem, TWO_HYPOTHESES, solve, best_open_loop

pr = Problem(TWO_HYPOTHESES, (0.5, 0.5))
print(solve(pr, horizon=4))  # Decision(value=0.18405..., action='fast')
print(best_open_loop(pr, 4))  # (0.18785..., ('fast', 'reference', 'fast'))

from atomic_information_lab import optimal_policy, policy_profile

profile = policy_profile(pr, optimal_policy(pr), 4)
print(profile.bayes_risk, profile.information_initial_bits, profile.p_changed, profile.expected_energy)

from atomic_information_lab import HybridModel, fixed_lag_initial, merged_filter, predictive_check, simulate_session

model, plan = HybridModel(), ("fast", "fast", "precise", "reference") * 50
session = simulate_session(model, plan, seed=3)  # hidden truth and 200 readings
trace = merged_filter(model, plan, session.readings, width=0.5)  # deterministic, error bounded
print(trace.current[-1], fixed_lag_initial(trace, 16))  # P(x = 1 | readings), P(x0 = 1 | first 16)
print(predictive_check(trace.pit).reject)  # do the readings contradict the model?

from atomic_information_lab import HybridPlanner

planner = HybridPlanner(model)  # which reading next, or stop?
belief = planner.update(planner.initial_belief(), "reference", 0.31)
print(planner.solve(belief, horizon=2))  # Decision(value=..., action=...)

from atomic_information_lab import fit_hybrid, likelihood_interval

data = [(plan, simulate_session(model, plan, seed=s).readings) for s in range(12)]  # or your own sessions
fit = fit_hybrid(HybridModel(k01=0.2, bias_drift_var=0.002), data)  # started from a guess; prior_sd=2.0 also believes it
print(fit.values, fit.at_edge)  # estimates, and the parameters the readings cannot tell from an edge of their range
print(likelihood_interval(fit, data, "k01"))
```

Run the tests: `python -m pip install pytest && python -m pytest`.

## Limits

* Horizon ≤ 5, ≤ 4 hypotheses, ≤ 4 actions; cost grows like `(2·|A|)^h`.
  The full reproduction of the discrete tables takes about 10 s (one Windows laptop,
  Python 3.12); the whole test suite about six minutes (Linux, Python 3.13, 2026-12-07).
* Discrete core: binary observations, static model index, one bit, planning over at most five
  readings. The Gaussian line plans open loop. The hybrid line *filters* long sequences (tested up
  to 2000 readings) and *plans* at most four readings ahead (R43; numerical, known parameters, figures for three
  readings and one objective). It *estimates* its parameters from recorded sessions (R44) under the assumption that the readings come from
  this model; R45 checks that assumption and prices seven kinds of errors of one size each. The particle figures of R37 to R39 are
  Monte Carlo estimates with intervals over sessions, not exact values, and their reference on long
  sequences is itself a particle filter: checked against a second filter family for the current bit
  (R38, twelve settings), not reliable for the written bit. Statements about a parameter region rest
  on twelve drawn settings (R38) and eight more at five noise levels (R39), not on the region; the
  rule of thumb of R39 was fitted on the former. R40 carries it to twenty further base settings, ten
  outside that region, and to `N` = 32 and 128, scored against the simulated bit: confirmed pooled
  over base settings, with two exceptions among decided cells and differences of at most about 1.4 %
  of the Brier score. R41 adds 64 base settings outside that region: the rule beats every cut-off on the noise level from
  that of R40 upwards (lower ones were not tested), but between 3/8 and 3/4 of `N` it is not shown to be right slice by slice, nor in R42. `merged_filter` (R42)
  replaces the particle filters for this model; its bound holds for the mean over sessions drawn from the assumed model, not for one session,
  and its argument needs a single continuous quantity whose variance does not depend on the path. Retention limits (`solve_retention`) cover one limit on the stored bit; no
  limits on energy or step counts.
* Rates and back-action large enough to overflow floating point are rejected
  (`ValueError`), never silently clipped.
* Beliefs and hypothesis weights you pass in must sum to one within `1e-12`;
  otherwise they are rejected, **never renormalised**. Normalising in float
  (`v / sum(v)`) always satisfies this, also with plain summation or NumPy
  scalars: for up to 32 states the rounding error is below `2·n·2⁻⁵³ ≈ 7e-15`
  (measured worst case `1e-15`, `tests/test_belief_contract.py`).
  Values rounded to fewer than about 12 significant digits are refused.
* Pure Python, no dependencies, Python ≥ 3.12.

## Roadmap status

From section 13.1 of the R1–R12 report (2026-10-18):

| Gate | Work package | Status |
|---|---|---|
| R13 / P0 | Hard retention / risk limits `P(x_t ≠ x0) ≤ δ`, violation → STOP | **done** (`retention.py`, both readings, oracle-verified) |
| R13 / P0 | Experimental identifiability (preparation error, bias, drift, back-action separable or NO-GO) | **done** (`identifiability.py`: NO-GO without an anchor and known writes, GO from four readings; witnesses exact, Fisher rank numerical) |
| R29 / P1 | Does the MLE reach the Cramér–Rao counts? Pre-registered, chain checked from git, scope on every CRLB figure (cross-family R30) | **done, model-internal** (`estimation.py`; findings N-28–N-31) |
| R29-02 | Separate outputs Bayes risk / MI(X0;Y) / P(X_T≠X0) / energy / steps | **done** (`metrics.py`, oracle-verified; finding N-32; same-family, cross-family review pending) |
| R29-03 | Pareto list in `design_search` instead of a single D-optimal winner | **done** (`design_pareto`, Fisher spectrum on every report; findings N-33, N-34; same-family, cross-family review pending) |
| R29 / P1 | Profile likelihood for practical identifiability (Raue et al. 2009, doi:10.1093/bioinformatics/btp358) | **done** (`likelihood_profile.py`: expected-data profiles, observed-data LR intervals; LR coverage measured pre-registered; findings N-36–N-45; same-family) |
| R13 / P0 | Gaussian filter + STOP + two-step look-ahead, fixed reference plan as baseline | **done** (`gaussian.py`: exact open-loop optimum with STOP, rational batch oracle; pre-registered grid G1–G6, G4 refuted; findings N-47–N-51 incl. self-review R34b; cross-family review by Codex on PR #8: P2 fixed as N-52/N-53 in R35/R35b, P1 reproduced as a squash artefact, gate kept fail-closed) |
| R14 / P1 | RBPF/SMC for long sequences; session-paired preregistration | **done, model-internal** (`hybrid.py`: exact mixture filter as short-sequence reference with its own oracle, three Rao-Blackwellised particle filters; `paired.py`: session-paired intervals, Holm, predictive check; campaigns H1–H16 pre-registered, all confirmed, none blind; chain `r37`; findings N-54–N-61; same-family; automated cross-family code review of pull request #11 by Codex at `d38da23`: no findings -- a review of the diff, not of the statistics). **Blind follow-up R38**: twelve settings drawn by rule, H17–H29 pre-registered with stated probabilities, nine confirmed, four refuted (the discrete filter's advantage at comparable cost is not uniform and reverses in one setting); chain `r38`; findings N-62–N-68; same-family. **Noise ladder R39**: eight new settings at five noise levels, H30–H41 pre-registered with stated probabilities and thresholds fitted on the settings of R38, twelve confirmed (noise alone reverses the order at comparable cost in most settings; the filter's own effective number of components tells the side); chain `r39`; findings N-69–N-74; same-family; partial cross-family review of protocol and results (2026-12-09): no verdict changed, one restriction on what the verdicts against the reference may be generalised to (NR-01). **Transfer test R40**: twenty new base settings (ten outside the region of R38) at six noise levels, `N` = 32 and 128, Brier scores against the simulated bit with a positive control, the base setting as the unit (exact sign-flip tests); H42–H47 pre-registered with stated probabilities, six confirmed (the rule of R39 transfers pooled over base settings and beats the noise level alone narrowly; two decided cells contradict it; not shown stratum by stratum outside the region); chain `r40`; findings N-75–N-79; same-family. **Contest R41**: 64 new base settings outside the region of R38, evaluated only where rule and noise level disagree or the rule is suspected to fail, exact sign tests; H48–H51 pre-registered with stated probabilities, three confirmed, one refuted (the rule beats every cut-off on the noise level from that of R40 upwards; close to its threshold it is not shown to be right); chain `r41`; findings N-80–N-84; same-family. **Merging R42**: a deterministic filter with an error bound (`hybrid_merge.py`) against the best sampled filters on 64 new base settings; H52–H58 pre-registered with stated probabilities, six confirmed, one undecided (more accurate by about six orders of magnitude in the squared error, and faster; even a textbook filter beats the sampled ones in the mean); chain `r42`; findings N-85–N-90; same-family |
| R37 / P2 | Planning with STOP in the hybrid model | **done for at most four readings, model-internal** (`hybrid_plan.py`, R43: numerical dynamic programming, 54 cases on two grids; findings N-91–N-94; same-family) |
| R43 / next | Estimating the parameters of the hybrid model from readings, with the deterministic likelihood of `merged_filter` | **done, model-internal** (`hybrid_fit.py`, R44: maximum likelihood or a prior around a guess, intervals, number of sessions; H59–H68 pre-registered with stated probabilities, eight confirmed, one undecided, one refuted; chain `r44`; findings N-96–N-100; same-family) |
| R44 / next | Does the estimated model fit the readings at all? A check that allows for the estimation | **done, model-internal** (`hybrid_check.py`, R45: seven measures of misfit with score tests of every assumption, quick or simulated; H69–H76 pre-registered with stated probabilities, eight confirmed; chain `r45`; findings N-101–N-107; same-family) |
| R45 / next | Choose the plan for the estimation: which order of instruments settles the parameters, and tests the assumptions, with the fewest sessions? | **done, model-internal** (R46: a fixed cycle against the one chosen with the true parameters; H77–H83 pre-registered with stated probabilities, six confirmed, one refuted; chain `r46`; findings N-108–N-112; same-family) |
| next | Is there one cycle for both purposes? `fast,reference,precise,precise,precise` looks better for the rates and as good for the rest by information, but was never used for an estimate or a check (N-112) | open |
| R15 / P2 | Laboratory integration (STM/AFM raw data); Hexa-NTK / CodeFactory adapters | open, outside this repository |

## History

The code consolidates research rounds R8–R12 of an earlier exploratory line;
see [docs/HISTORY.md](docs/HISTORY.md). Only the exactly solvable discrete core
(R10–R12) was kept. The continuous Gaussian-drift Monte-Carlo line (R8/R9) is
documented there but not included, because it has no exact oracle and showed no
statistically supported advantage. R34 and R37 return to that model class with what those
rounds lacked: an exact oracle for the Gaussian case (`gaussian.py`) and, for the hybrid with
a stored bit, an exact short-sequence reference plus session-paired intervals (`hybrid.py`,
`paired.py`). R38 tests the hybrid line a second time, blind, on parameter sets drawn by rule.
R39 varies the measurement noise alone on eight further parameter sets and asks where the
advantage of the discrete filter ends. R40 carries the rule found there, unchanged, to new parameter sets, to
other numbers of particles and to scoring against the simulated bit instead of a reference.
R41 evaluates only the cells where that rule and the noise level disagree, or where the rule is suspected to fail.
R42 asks what the five rounds before it had left out, whether this model needs sampling at all, and finds that it does not.
R43 plans in the hybrid model instead of only filtering. R44 estimates its parameters, which every round before had taken as known.
R45 asks whether the estimated model fits the readings at all, which R44 had taken for granted.
R46 asks in which order the instruments should be used for that, and finds that one fixed cycle does as well as a choice made with the truth, except for the rates alone.

## License and citation

Apache-2.0 (see `LICENSE`). Citation metadata in `CITATION.cff`.
