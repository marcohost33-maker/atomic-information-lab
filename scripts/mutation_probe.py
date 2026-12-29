"""Reproducible mutation probes: does a test suite really see a given model error?

Each mutant is one exact text replacement in a COPY of ``src/`` (the working
tree is never touched). The suite runs against that copy and every failure
is classified:

* ``relation`` -- at least one test failed on an assertion, i.e. the property
  the test states was violated;
* ``guard``    -- only fail-closed guards fired (ValueError/ArithmeticError);
  the mutant is caught, but not by the property under test;
* ``survives`` -- the suite stayed green, with as many tests run as on the unmutated copy;
* ``crash``    -- anything else (TypeError, collection error, ...); never an
  expected verdict, so a crashing suite fails the probe instead of counting
  as a kill;
* ``hang``     -- the suite ran into the time limit (``HANG_FACTOR`` times its baseline, at least
  ``HANG_FLOOR`` seconds). Like a crash never an expected verdict: a time-out says that something
  is slow, not that a stated property was violated.

A run in which no test was executed (all skipped, nothing collected) is an error, not a survivor:
it measured nothing.

A baseline run of the unmutated copy must pass every suite, and each run
checks that the package it imported is the mutated copy, so a kill cannot
come from a broken setup or a stale installed package.

With ``--jobs N`` N suites run at the same time, each on a copy of its own. The time limits come from
baselines that ran under the same load. Progress goes to stderr, so that a cancelled job leaves a trace.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "ail-mutation-probe-v1"

MODEL = "atomic_information_lab/model.py"
PLANNER = "atomic_information_lab/planner.py"
METAMORPHIC = "tests/test_metamorphic.py"
SIMULATION = "tests/test_generative_simulation.py"
CROSS = "tests/test_policy_cross_evaluation.py"
RETENTION_FILE = "atomic_information_lab/retention.py"
RETENTION = "tests/test_retention.py"
IDENT_FILE = "atomic_information_lab/identifiability.py"
IDENT = "tests/test_identifiability.py"
ESTIM_FILE = "atomic_information_lab/estimation.py"
R29 = "tests/test_r29_estimator_scope.py"
R30 = "tests/test_r30_crossfamily_ail4.py"
METRICS_FILE = "atomic_information_lab/metrics.py"
PROFILE = "tests/test_r31_policy_profile.py"
PARETO = "tests/test_r31_design_pareto.py"
PL_FILE = "atomic_information_lab/likelihood_profile.py"
PL = "tests/test_r32_profile_likelihood.py"
GAUSS_FILE = "atomic_information_lab/gaussian.py"
GAUSS = "tests/test_r34_gaussian.py"
R35 = "tests/test_r35_retention_mixture.py"
HYBRID_FILE = "atomic_information_lab/hybrid.py"
PAIRED_FILE = "atomic_information_lab/paired.py"
HYBRID = "tests/test_r37_hybrid.py"
PAIRED = "tests/test_r37_paired.py"
RATIO = "tests/test_r38_ratio.py"
TOOLS = "tests/test_r39_tools.py"
ESS = "tests/test_r39_ess.py"
CLUSTER = "tests/test_r40_tools.py"
FREE = "tests/test_r41_tools.py"
MERGE_FILE = "atomic_information_lab/hybrid_merge.py"
PLAN_FILE = "atomic_information_lab/hybrid_plan.py"
MERGE = "tests/test_r42_merge.py"
PLAN = "tests/test_r43_plan.py"
FIT_FILE = "atomic_information_lab/hybrid_fit.py"
FIT = "tests/test_r44_fit.py"
CHECK_FILE = "atomic_information_lab/hybrid_check.py"
CHECK = "tests/test_r45_check.py"

# id: (file, old, new, what it breaks, {suite: expected verdict})
MUTANTS = {
    "M1_reference_reads_x": (
        MODEL,
        "target = (0 if action.reads_reference else x) ^ b",
        "target = x ^ b",
        "a reference read reports the stored bit instead of the bias",
        {METAMORPHIC: "relation", SIMULATION: "relation"},
    ),
    "M2_cost_not_lambda_times_energy": (
        MODEL,
        "cost = self.objective.energy_lambda * action.energy",
        "cost = self.objective.energy_lambda + 0.01 * action.energy",
        "step cost is not the product lambda * E",
        {METAMORPHIC: "relation"},
    ),
    "M3_one_kernel_for_all_hypotheses": (
        MODEL,
        "kern = self._kernel[(t, action.name)]",
        "kern = self._kernel[(0, action.name)]",
        "every hypothesis evolves with the first hypothesis' kernel",
        {METAMORPHIC: "relation", SIMULATION: "relation"},
    ),
    "M4_model_posterior_slice": (
        MODEL,
        "return tuple(sum(belief[8 * t : 8 * (t + 1)]) for t in range(len(self.hypotheses)))",
        "return tuple(sum(belief[8 * t : 8 * t + 4]) * 2 for t in range(len(self.hypotheses)))",
        "model posterior sums the wrong half of each block",
        {METAMORPHIC: "relation", SIMULATION: "relation"},
    ),
    "M5_k10_ignored": (
        MODEL,
        "p01, p10 = _step_probabilities(r01, r10)",
        "p01, p10 = _step_probabilities(r01, r01)",
        "the 1->0 rate is replaced by the 0->1 rate",
        {METAMORPHIC: "relation", SIMULATION: "relation"},
    ),
    "M6_bias_flip_depends_on_x": (
        MODEL,
        "(f if b != b2 else 1.0 - f)",
        "((f if x == 0 else min(0.5, 4 * f)) if b != b2 else 1.0 - (f if x == 0 else min(0.5, 4 * f)))",
        "the inversion bit flips four times as often when x = 1 (kernel stays stochastic)",
        {METAMORPHIC: "relation", SIMULATION: "relation"},
    ),
    "M7_rates_swapped_everywhere": (
        MODEL,
        "p01, p10 = _step_probabilities(r01, r10)",
        "p10, p01 = _step_probabilities(r01, r10)",
        "k01 and k10 swapped consistently (a specification-level error)",
        {METAMORPHIC: "survives", SIMULATION: "relation"},
    ),
    "M8_policy_looks_one_step_short": (
        PLANNER,
        "return _solve(problem, b, h, allow_stop).action",
        "return _solve(problem, b, max(h - 1, 1), allow_stop).action",
        "the decision rule plans one step short; solve() values are unchanged",
        {CROSS: "relation"},
    ),
    "M9_pathwise_limit_loosened": (
        RETENTION_FILE,
        "    if pc <= delta:\n",
        "    if pc <= delta + 0.02:\n",
        "the hard limit admits stops up to 2 percentage points above delta",
        {RETENTION: "relation"},
    ),
    "M10_mixture_weight_off": (
        RETENTION_FILE,
        "q = (delta - hi[2]) / (lo[2] - hi[2])",
        "q = 0.9 * (delta - hi[2]) / (lo[2] - hi[2])",
        "the randomised policy under-uses the allowed risk (still feasible, no longer optimal)",
        {RETENTION: "relation"},
    ),
    "M11_multiplier_ignored_at_stop": (
        RETENTION_FILE,
        "best = (loss + mu * pc, loss, pc, STOP)",
        "best = (loss, loss, pc, STOP)",
        "the Lagrangian forgets the retention price when stopping (the multiplier search then refuses)",
        {RETENTION: "guard"},
    ),
    "M12_pareto_front_collapsed": (
        RETENTION_FILE,
        "sorted(points, key=lambda t: (t[0], t[1]))",
        "sorted(points, key=lambda t: (t[1], t[0]))",
        "the Pareto pruning keeps only the cheapest point (the solver then refuses as infeasible)",
        {RETENTION: "guard"},
    ),
    "M13_pareto_pruning_too_coarse": (
        RETENTION_FILE,
        "if best_j is None or j < best_j - TIE_TOL:",
        "if best_j is None or j < best_j - 0.01:",
        "the Pareto pruning drops plans less than 0.01 cheaper: feasible but suboptimal deterministic values",
        {RETENTION: "relation"},
    ),
    "M14_prep_error_ignored_with_known_write": (
        IDENT_FILE,
        "[((0,), 0.5, eps), ((1,), 0.5, 1 - eps)]",
        "[((0,), 0.5, 0 * eps), ((1,), 0.5, 1 - 0 * eps)]",
        "a recorded write is treated as a perfect preparation",
        {IDENT: "relation"},
    ),
    "M15_fisher_divides_by_p_squared": (
        IDENT_FILE,
        "gi = p.g[i] / p.v",
        "gi = p.g[i] / p.v**2",
        "Fisher information with the wrong weight 1/p^2 (ranks often unchanged, values wrong)",
        {IDENT: "relation"},
    ),
    "M16_windows_ignore_reference_reads": (
        IDENT_FILE,
        "if not cal.action(name).reads_reference:",
        "if True:",
        "every read closes a back-action window, so the window witness is never found",
        {IDENT: "relation"},
    ),
    "M17_rank_tolerance_too_loose": (
        IDENT_FILE,
        "if lk <= RANK_TOL:",
        "if lk <= 1e-2:",
        "weakly informative directions are called non-identifiable",
        {IDENT: "relation"},
    ),
    "M18_no_zero_information_threshold": (
        IDENT_FILE,
        "ZERO_INFO_TOL = 1e-20",
        "ZERO_INFO_TOL = 0.0",
        "exact-in-theory zero information left as rounding noise (1e-33) is counted as information",
        {IDENT: "relation"},
    ),
    "M19_scope_back_to_necessary": (
        IDENT_FILE,
        'SESSIONS_SCOPE = "CRLB_UNBIASED_REGULAR_LOWER_BOUND_ONLY"',
        'SESSIONS_SCOPE = "CRLB_NECESSARY_LOWER_BOUND_ONLY"',
        "the R27 token returns: the count is called necessary without the unbiasedness condition (AIL-R29-01)",
        {R29: "relation"},
    ),
    "M20_discrimination_without_scope": (
        IDENT_FILE,
        "    sessions_scope: str = DISCRIMINATION_SCOPE\n",
        "",
        "the sufficient Chernoff count reaches Python consumers without a machine-readable scope",
        {R29: "relation"},
    ),
    "M21_chernoff_count_without_one_half": (
        IDENT_FILE,
        "ceil(log(1 / (2 * alpha)) / c)",
        "ceil(log(1 / alpha) / c)",
        "the factor 1/2 of the equal-prior Bayes error is dropped: the count is still sufficient but larger",
        {R29: "relation"},
    ),
    "M22_failed_fits_dropped": (
        ESTIM_FILE,
        "failures[reason] = failures.get(reason, 0) + 1",
        "pass",
        "failed MLE fits vanish from the report instead of being counted",
        {R29: "relation"},
    ),
    "M23_mle_stops_after_one_step": (
        ESTIM_FILE,
        "if rel < _REL_STEP_TOL:",
        "if True:",
        "Fisher scoring stops after one step and calls the result converged",
        {R29: "relation"},
    ),
    "M24_crlb_rse_without_lower_bound_scope": (
        ESTIM_FILE,
        "                SESSIONS_SCOPE,\n                sd_mcse",
        "                ESTIMATOR_SCOPE,\n                sd_mcse",
        "the Cramer-Rao figure of the estimator report travels with the Monte-Carlo scope instead (AIL4-01)",
        {R30: "relation"},
    ),
    "M25_all_replication_coverage_ignores_failures": (
        ESTIM_FILE,
        "(hits + replications - m) / replications",
        "hits / m",
        "the upper all-replication coverage bound silently becomes the survivor coverage (AIL4-03)",
        {R30: "relation"},
    ),
    "M26_rse_mcse_assumes_normality": (
        ESTIM_FILE,
        "var_s2 = max(m4 - m2 * m2 * (m - 3) / (m - 1), 0.0) / m",
        "var_s2 = 2 * (m2 * m / (m - 1)) ** 2 / (m - 1)",
        "the Monte-Carlo error of the RSE ignores the fourth moment: too small for heavy tails",
        {R30: "relation"},
    ),
    "M27_rse_mcse_on_two_fits": (
        ESTIM_FILE,
        'if m >= 4 else float("nan")',
        'if m >= 2 else float("nan")',
        "two or three converged fits make the whole calibration raise instead of reporting nan",
        {R30: "guard"},
    ),
    "M28_information_about_the_current_bit": (
        METRICS_FILE,
        'acc["h0"] += mass * binary_entropy_bits(min(max(p0, 0.0), 1.0))',
        'acc["h0"] += mass * binary_entropy_bits(min(max(pt, 0.0), 1.0))',
        "the information figure uses the posterior of the current bit instead of the written bit",
        {PROFILE: "relation"},
    ),
    "M29_retention_not_weighted_by_path": (
        METRICS_FILE,
        'acc["chg"] += mass * m["p_changed"]',
        'acc["chg"] += m["p_changed"] / (2 ** len(hist))',
        "P(x_T != x0) averages over leaves as if every outcome were equally likely",
        {PROFILE: "relation"},
    ),
    "M30_energy_price_counts_steps": (
        METRICS_FILE,
        'energy_cost = o.energy_lambda * acc["energy"]',
        "energy_cost = o.energy_lambda * sum(k * q for k, q in enumerate(stop_mass))",
        "the energy price counts readings instead of their energy",
        {PROFILE: "relation"},
    ),
    "M31_identical_designs_remove_each_other": (
        IDENT_FILE,
        "if j != i and cj != ci and all(a <= b for a, b in zip(cj, ci, strict=True)):",
        "if j != i and all(a <= b for a, b in zip(cj, ci, strict=True)):",
        "weak dominance: two designs with identical criteria both vanish from the Pareto list",
        {PARETO: "relation"},
    ),
    "M32_pareto_ignores_energy": (
        IDENT_FILE,
        "        float(score.energy_per_session),\n    )",
        "        0.0,\n    )",
        "energy per session is not a criterion: cheaper designs with a larger bound are dropped",
        {PARETO: "relation"},
    ),
    "M33_condition_number_inverted": (
        IDENT_FILE,
        "condition = max(lam) / min_eig",
        "condition = min_eig / max(lam)",
        "the condition number is reported as lambda_min / lambda_max",
        {PARETO: "relation"},
    ),
    "M34_profile_is_a_slice": (
        PL_FILE,
        "    truth_values = truth.parameters()\n    nuis = tuple(f for f in free if f != name)",
        "    truth_values = truth.parameters()\n    nuis = ()",
        "the other parameters are held at the truth instead of re-optimised (a slice, not a profile)",
        {PL: "relation"},
    ),
    "M35_wilks_threshold_is_z": (
        PL_FILE,
        "    return z * z",
        "    return z",
        "the interval threshold uses the normal quantile instead of chi-square(1)",
        {PL: "relation"},
    ),
    "M36_unconverged_point_bounds": (
        PL_FILE,
        "            if pt.converged and pt.statistic > threshold:",
        "            if pt.statistic > threshold:",
        "a non-converged (over-estimated) profile value may close an interval",
        {PL: "relation"},
    ),
    "M37_bounded_from_the_steeper_side": (
        PL_FILE,
        "    pr = min(low_plateau, high_plateau)",
        "    pr = max(low_plateau, high_plateau)",
        "bounded_sessions follows the steeper side, so one side is still open at that N",
        {PL: "relation"},
    ),
    "M38_second_valley_ignored": (
        PL_FILE,
        "    return dip",
        "    return None",
        "a profile that falls back to a second zero (global ambiguity) is reported as monotone",
        {PL: "relation"},
    ),
    "M39_converged_beats_lower": (
        PL_FILE,
        "        if best is None or _prefer(run[0], run[2], best[0], best[2]):",
        "        if best is None or (run[2] and not best[2]) or (run[2] == best[2] and run[0] < best[0]):",
        "of two starts a converged but higher local minimum replaces a lower value (R32 behaviour)",
        {PL: "relation"},
    ),
    "M40_damped_decrement_converges": (
        PL_FILE,
        "        if cur == 0.0 or (mu == 0.0 and decrement <= _INNER_DECREMENT * cur):",
        "        if cur == 0.0 or decrement <= _INNER_DECREMENT * cur:",
        "the decrement of a damped step ends the search (R32 behaviour)",
        {PL: "relation"},
    ),
    "M41_shortened_step_converges": (
        PL_FILE,
        "        if rel < _INNER_REL_STEP and full and mu == 0.0:",
        "        if rel < _INNER_REL_STEP:",
        "a tiny step after many halvings counts as convergence (R32 behaviour)",
        {PL: "relation"},
    ),
    "M42_no_backward_sweep": (
        PL_FILE,
        "        if _prefer(2.0 * v, ok, cur.statistic, cur.converged):",
        "        if False:",
        "only the forward continuation runs; a point stuck in a higher valley stays there",
        {PL: "relation"},
    ),
    "M43_observed_lambda_not_centred": (
        PL_FILE,
        "    lam = 2.0 * total * (v - kl_full)\n    return max(lam, 0.0), ok, lam < 0.0",
        "    lam = 2.0 * total * v\n    return max(lam, 0.0), ok, lam < 0.0",
        "the observed-data statistic forgets to subtract the divergence at the full estimate",
        {PL: "relation"},
    ),
    "M44_unobserved_mass_skipped": (
        PL_FILE,
        "            total += max(p.v, 0.0)\n            continue",
        "            continue",
        "outcomes with zero observed count are skipped in KL(emp || p) (cross-family review of PR #7)",
        {PL: "relation"},
    ),
    "M45_zero_start_frozen": (
        PL_FILE,
        "        scaled = [fim[i][i] * max(vals[i], 1e-6) ** 2 for i in range(k)]",
        "        scaled = [fim[i][i] * vals[i] ** 2 for i in range(k)]",
        "'no information' decided in log coordinates; SURVIVES by design: the zero start is defended twice "
        "(start projection, and the line search projects every value into the open domain), so removing one "
        "defence alone leaves the Codex case correct -- a documented limit of single-edit mutants (N-46)",
        {PL: "survives"},
    ),
    "M46_gauss_reference_reads_target": (
        GAUSS_FILE,
        "    return (0.0, 0.0, 1.0) if action.reads_reference else (0.0, 1.0, 1.0)",
        "    return (0.0, 1.0, 1.0)",
        "a Gaussian reference read sees the stored value instead of the offset alone (R34)",
        {GAUSS: "relation"},
    ),
    "M47_gauss_backaction_ignored": (
        GAUSS_FILE,
        "    q = model.drift_var * action.backaction",
        "    q = model.drift_var",
        "back-action no longer speeds up the drift of the stored value (R34)",
        {GAUSS: "relation"},
    ),
    "M48_gauss_no_stop_before_horizon": (
        GAUSS_FILE,
        "    options = [(terminal_loss(model, st), ())]  # STOP first: wins ties",
        "    options = [(terminal_loss(model, st), ())] if h == 0 else []",
        "the Gaussian planner must use its whole horizon (STOP removed) (R34)",
        {GAUSS: "relation"},
    ),
    "M49_gauss_innovation_sign": (
        GAUSS_FILE,
        "        mean = tuple(mean[i] + k[i] * innov for i in range(3))",
        "        mean = tuple(mean[i] - k[i] * innov for i in range(3))",
        "Kalman mean update with the wrong sign; the covariances (and every planning figure) stay exact, "
        "so only the oracle means and the generative simulation can see it (R34)",
        {GAUSS: "relation"},
    ),
    "M50_gauss_lookahead_takes_last_action": (
        GAUSS_FILE,
        "        a = model.action(first[0])",
        "        a = model.action(first[-1])",
        "the receding-horizon rule executes the last action of its plan instead of the first (R34)",
        {GAUSS: "relation"},
    ),
    "M51_gauss_state_det_unchecked": (
        GAUSS_FILE,
        "            or det < -tol * scale**3\n",
        "",
        "GaussianState accepts a matrix whose principal 1x1 and 2x2 minors are fine but whose "
        "determinant is negative (R34b defect 3)",
        {GAUSS: "relation"},
    ),
    "M52_gauss_table_default_names": (
        GAUSS_FILE,
        "        ref = fixed_plan(model, model_reference_plan(model, h))",
        "        ref = fixed_plan(model, reference_plan(h))",
        "the table's reference plan uses the default action names regardless of the catalogue (R34b defect 1); "
        "caught as a guard: the unknown action name raises ValueError, exactly how the defect showed",
        {GAUSS: "guard"},
    ),
    "M53_gauss_mixture_weight_swapped": (
        GAUSS_FILE,
        "    q = (d2 - delta) / (d2 - d1)  # weight of the plan with less damage",
        "    q = (delta - d1) / (d2 - d1)  # weight of the plan with less damage",
        "the two hull plans get each other's weight (R35): the mix misses the limit or the optimum; "
        "caught as a guard by the result's own certificate (damage <= delta, duality gap 0)",
        {R35: "guard"},
    ),
    "M54_gauss_hull_not_convex": (
        GAUSS_FILE,
        "                hull.pop()\n",
        "                break\n",
        "the lower hull keeps non-convex front points (R35): the mix interpolates between the wrong plans; "
        "since R35b killed by relations (rational oracles) as well as by the certificate",
        {R35: "relation"},
    ),
    "M55_gauss_shared_prefix_inverted": (
        GAUSS_FILE,
        "    while n < min(len(a), len(b)) and a[n] == b[n]:",
        "    while n < min(len(a), len(b)) and a[n] != b[n]:",
        "the shared prefix that lets the data replace the coin is computed wrongly (R35, N-53); since R35b "
        "caught as a guard: the deterministic components then appear not to share a first reading",
        {R35: "guard"},
    ),
    "M56_gauss_deterministic_groups_by_last_reading": (
        GAUSS_FILE,
        "            sub = _hull_at(_lower_hull([p for p in points if p[2][:1] == (a.name,)], tie), delta)",
        "            sub = _hull_at(_lower_hull([p for p in points if p[2][-1:] == (a.name,)], tie), delta)",
        "the best deterministic policy mixes plans that do not share their first reading (R35b): it would "
        "need a coin before any data; caught as a guard by the shared-first-reading check",
        {R35: "guard"},
    ),
    "M57_hybrid_reference_reads_the_bit": (
        HYBRID_FILE,
        "            resid = r0 if (is_ref or xn == 0) else r0 - 1.0",
        "            resid = r0 if xn == 0 else r0 - 1.0",
        "a reference reading contains the stored bit (exact filter and discrete particle filter)",
        {HYBRID: "relation"},
    ),
    "M58_hybrid_offset_variance_not_reduced": (
        HYBRID_FILE,
        "    return s, p_pred / s, p_pred * noise_var / s",
        "    return s, p_pred / s, p_pred",
        "a reading does not reduce the offset variance (Kalman update of the variance dropped)",
        {HYBRID: "relation"},
    ),
    "M59_hybrid_ar_coefficient_not_squared": (
        HYBRID_FILE,
        "    p_pred = rho * rho * p_var + drift_var",
        "    p_pred = rho * p_var + drift_var",
        "the AR(1) offset carries rho instead of rho**2 of its variance; invisible at rho = 1, caught by the "
        "second model of the oracle comparison",
        {HYBRID: "relation"},
    ),
    "M60_hybrid_bit_rates_swapped": (
        HYBRID_FILE,
        "        probs = (1.0 - p01, p01) if x == 0 else (p10, 1.0 - p10)",
        "        probs = (1.0 - p10, p10) if x == 0 else (p01, 1.0 - p01)",
        "the bit leaves 0 with the rate of leaving 1 and vice versa",
        {HYBRID: "relation"},
    ),
    "M61_hybrid_predictive_value_not_standardised": (
        HYBRID_FILE,
        "            pit_terms.append(pw * _cdf(resid / sd))",
        "            pit_terms.append(pw * _cdf(resid))",
        "the predictive distribution value uses the raw residual instead of the standardised one",
        {HYBRID: "relation"},
    ),
    "M62_hybrid_merge_forgets_written_bit": (
        HYBRID_FILE,
        "            cands.append(((x0, xn, mp + gain * resid), pw, -half * resid * resid))",
        "            cands.append(((0, xn, mp + gain * resid), pw, -half * resid * resid))",
        "components are merged across the written bit, so its posterior is lost",
        {HYBRID: "relation"},
    ),
    "M63_hybrid_exact_limit_not_enforced": (
        HYBRID_FILE,
        "        if len(comps) > MAX_EXACT_COMPONENTS:",
        "        if len(comps) > 4 * MAX_EXACT_COMPONENTS:",
        "the exact filter runs past its component limit instead of refusing",
        {HYBRID: "relation"},
    ),
    "M64_hybrid_optimal_resampling_keeps_old_weights": (
        HYBRID_FILE,
        "    return [(i, weights[i] if i in keep else c) for i in range(m) if i in keep or i in picked]",
        "    return [(i, weights[i]) for i in range(m) if i in keep or i in picked]",
        "Fearnhead-Clifford survivors below the threshold keep their own weight instead of c: biased, mass lost",
        {HYBRID: "relation"},
    ),
    "M65_hybrid_optimal_resampling_threshold_doubled": (
        HYBRID_FILE,
        "    while kept < n - 1 and weights[order[kept]] * (n - kept) >= rest:",
        "    while kept < n - 1 and weights[order[kept]] * (n - kept) >= 2.0 * rest:",
        "weights above the threshold are thinned instead of kept (the threshold equation is not solved)",
        {HYBRID: "relation"},
    ),
    "M66_hybrid_systematic_draw_fixed": (
        HYBRID_FILE,
        "        points = [(u + k) / n for k in range(n)]",
        "        points = [(0.5 + k) / n for k in range(n)]",
        "systematic resampling without its uniform offset: deterministic and biased",
        {HYBRID: "relation"},
    ),
    "M67_hybrid_bootstrap_weight_ignores_the_drawn_bit": (
        HYBRID_FILE,
        "                    e = -half * resid * resid",
        "                    e = -half * r0 * r0",
        "the bootstrap weight is the density for bit 0 whatever bit was drawn",
        {HYBRID: "relation"},
    ),
    "M68_hybrid_optimal_weight_without_predictive_density": (
        HYBRID_FILE,
        "                        e = top + log(both)",
        "                        e = top",
        "the optimal-proposal weight drops the sum over both successors (likelihood estimate biased)",
        {HYBRID: "relation"},
    ),
    "M69_hybrid_resampling_rule_inverted": (
        HYBRID_FILE,
        "        resample = ess < threshold * n",
        "        resample = ess > threshold * n",
        "resampling fires when the effective sample size is high instead of low",
        {HYBRID: "relation"},
    ),
    "M70_hybrid_prior_weights_flat": (
        HYBRID_FILE,
        "        ws = [(1.0 - model.prior_one) / n0] * n0 + [model.prior_one / n1] * n1",
        "        ws = [0.5 / n0] * n0 + [0.5 / n1] * n1",
        "the particles start with a fair prior of the written bit whatever prior_one says",
        {HYBRID: "relation"},
    ),
    "M71_hybrid_fixed_lag_off_by_one": (
        HYBRID_FILE,
        "    return trace.initial[min(lag, trace.steps) - 1]",
        "    return trace.initial[min(lag, trace.steps - 1)]",
        "the fixed-lag estimate is read one reading late",
        {HYBRID: "relation"},
    ),
    "M72_hybrid_generator_reads_the_written_bit": (
        HYBRID_FILE,
        "        y = (0 if is_ref else x) + b + sqrt(noise_var) * _normal(rng)",
        "        y = (0 if is_ref else x0) + b + sqrt(noise_var) * _normal(rng)",
        "simulated readings show the written bit instead of the current one",
        {HYBRID: "relation"},
    ),
    "M73_hybrid_generator_offset_does_not_drift": (
        HYBRID_FILE,
        "        b = model.bias_ar * b + drift_sd * _normal(rng)",
        "        b = model.bias_ar * b",
        "the simulated offset never drifts",
        {HYBRID: "relation"},
    ),
    "M74_paired_standard_error_population": (
        PAIRED_FILE,
        "    se = sqrt(fsum((x - mean) ** 2 for x in xs) / (n - 1) / n)",
        "    se = sqrt(fsum((x - mean) ** 2 for x in xs) / n / n)",
        "the standard error divides by n instead of n - 1 (intervals too narrow)",
        {PAIRED: "relation"},
    ),
    "M75_paired_holm_without_step_down": (
        PAIRED_FILE,
        "        if ps[i] > alpha / (m - rank):",
        "        if ps[i] > alpha / m:",
        "Holm's thresholds do not relax after a rejection (plain Bonferroni)",
        {PAIRED: "relation"},
    ),
    "M76_paired_holm_does_not_stop": (
        PAIRED_FILE,
        "            break\n        reject[i] = True",
        "            continue\n        reject[i] = True",
        "Holm's procedure keeps rejecting after its first failure (family-wise error not controlled)",
        {PAIRED: "relation"},
    ),
    "M77_paired_check_without_bonferroni": (
        PAIRED_FILE,
        "    p = min(1.0, 4.0 * min(p_extreme, *(_two_sided(z) for z in (z_mean, z_var, z_acf))))",
        "    p = min(1.0, min(p_extreme, *(_two_sided(z) for z in (z_mean, z_var, z_acf))))",
        "the predictive check takes the smallest of four p-values without correction",
        {PAIRED: "relation"},
    ),
    "M78_paired_variance_score_without_cube_root": (
        PAIRED_FILE,
        "    z_var = ((fsum(z * z for z in zs) / n) ** (1.0 / 3.0) - (1.0 - spread)) / sqrt(spread)",
        "    z_var = ((fsum(z * z for z in zs) / n) - (1.0 - spread)) / sqrt(spread)",
        "the variance score skips the cube root: three times too wide, so the check over-rejects",
        {PAIRED: "relation"},
    ),
    "M79_paired_serial_score_uses_lag_zero": (
        PAIRED_FILE,
        "    z_acf = fsum(zs[t] * zs[t - 1] for t in range(1, n)) / sqrt(n - 1)",
        "    z_acf = fsum(zs[t] * zs[t] for t in range(1, n)) / sqrt(n - 1)",
        "the serial-dependence score multiplies each score with itself",
        {PAIRED: "relation"},
    ),
    "M80_paired_extreme_value_one_sided": (
        PAIRED_FILE,
        "    p_extreme = 1.0 if closest >= 0.5 else -expm1(n * log1p(-2.0 * closest))",
        "    p_extreme = 1.0 if closest >= 0.5 else -expm1(n * log1p(-closest))",
        "the extreme-value p-value counts one tail for a two-tailed minimum (half the true level)",
        {PAIRED: "relation"},
    ),
    "M81_paired_brier_absolute_error": (
        PAIRED_FILE,
        "    return (outcome - forecast) ** 2",
        "    return abs(outcome - forecast)",
        "the Brier score is the absolute instead of the squared error (not a proper score)",
        {PAIRED: "relation"},
    ),
    "M82_paired_ratio_terms_added": (
        PAIRED_FILE,
        "    us = [u / mean_a - v / mean_b for u, v in zip(xa, xb, strict=True)]",
        "    us = [u / mean_a + v / mean_b for u, v in zip(xa, xb, strict=True)]",
        "the ratio interval adds the two linearised terms: a factor common to numerator and "
        "denominator widens the interval instead of cancelling",
        {RATIO: "relation"},
    ),
    "M83_paired_ratio_spread_of_single_sessions": (
        PAIRED_FILE,
        "    log_se = sqrt(fsum((u - centre) ** 2 for u in us) / (n - 1) / n)",
        "    log_se = sqrt(fsum((u - centre) ** 2 for u in us) / (n - 1))",
        "the ratio interval takes the spread of single sessions for the standard error of the mean",
        {RATIO: "relation"},
    ),
    "M84_paired_ratio_lower_end_on_linear_scale": (
        PAIRED_FILE,
        "ratio / spread, ratio * spread, confidence)",
        "ratio * (2.0 - spread), ratio * spread, confidence)",
        "the lower end of the ratio interval is mirrored on the linear instead of the logarithmic scale",
        {RATIO: "relation"},
    ),
    "M85_paired_sign_test_one_sided": (
        PAIRED_FILE,
        "min(1.0, 2 * tail / 2**m))",
        "min(1.0, tail / 2**m))",
        "the sign test reports the one-sided tail as its two-sided p-value: half the stated level",
        {TOOLS: "relation"},
    ),
    "M86_paired_sign_test_ties_counted": (
        PAIRED_FILE,
        "    m = positive + negative\n",
        "    m = n\n",
        "tied sessions stay in the binomial count of the sign test, as if they carried a sign",
        {TOOLS: "relation"},
    ),
    "M87_paired_rank_ties_lowest_rank": (
        PAIRED_FILE,
        "            ranks[order[k]] = (i + j) / 2.0 + 1.0",
        "            ranks[order[k]] = i + 1.0",
        "tied values all get the lowest rank of their group instead of the average rank",
        {TOOLS: "relation"},
    ),
    "M88_hybrid_discrete_ess_after_the_cut": (
        HYBRID_FILE,
        "        rec.add(summary, log_inc, pit, cut, len(comps))",
        "        rec.add((*summary[:4], 1.0 / fsum(w * w for w in comps.values())), log_inc, pit, cut, len(comps))",
        "the discrete filter reports its effective number of components after the cut: never above N, "
        "so the figure the R39 rules predict from is a different one (the R37 suite does not see it)",
        {ESS: "relation", HYBRID: "survives"},
    ),
    "M89_hybrid_ess_inverse_largest_weight": (
        HYBRID_FILE,
        "    ess = 1.0 / fsum(w * w for w in comps.values())",
        "    ess = 1.0 / max(comps.values())",
        "the effective number of components is the inverse of the largest weight instead of 1 / sum(w**2) "
        "(the R37 suite does not see it)",
        {ESS: "relation", HYBRID: "survives"},
    ),
    "M90_sign_flip_strict_exceedance": (
        PAIRED_FILE,
        "    hits = sum(abs(v) >= target - tolerance for v in sums)",
        "    hits = sum(abs(v) > target for v in sums)",
        "the sign-flip test counts only patterns strictly beyond the observed sum: the observed "
        "pattern and its mirror drop out, and the p-value can reach zero",
        {CLUSTER: "relation"},
    ),
    "M91_sign_flip_one_sided": (
        PAIRED_FILE,
        "    hits = sum(abs(v) >= target - tolerance for v in sums)",
        "    hits = sum(v >= target - tolerance for v in sums)",
        "the sign-flip test counts one tail of the pattern sums as its two-sided p-value",
        {CLUSTER: "relation"},
    ),
    "M92_sign_flip_no_rounding_tolerance": (
        PAIRED_FILE,
        "    tolerance = 1e-12 * fsum(nonzero)",
        "    tolerance = 0.0",
        "pattern sums that equal the observed sum up to rounding are not counted as reached",
        {CLUSTER: "relation"},
    ),
    "M93_cluster_t_k_degrees_of_freedom": (
        PAIRED_FILE,
        "    return ClusterT(k, mean, se, t, k - 1, student_t_two_sided(t, k - 1))",
        "    return ClusterT(k, mean, se, t, k - 1, student_t_two_sided(t, k))",
        "the cluster t-test takes its p-value from k instead of k - 1 degrees of freedom",
        {CLUSTER: "relation"},
    ),
    "M94_cluster_t_population_spread": (
        PAIRED_FILE,
        "    se = sqrt(fsum((x - mean) ** 2 for x in xs) / (k - 1) / k)",
        "    se = sqrt(fsum((x - mean) ** 2 for x in xs) / k / k)",
        "the cluster t-test divides the squared deviations by k instead of k - 1",
        {CLUSTER: "relation"},
    ),
    "M95_student_tail_beta_arguments_swapped": (
        PAIRED_FILE,
        "    return min(1.0, _regularized_beta(df / 2.0, 0.5, df / (df + t * t)))",
        "    return min(1.0, _regularized_beta(0.5, df / 2.0, df / (df + t * t)))",
        "the Student tail evaluates I_x(1/2, df/2) instead of I_x(df/2, 1/2)",
        {CLUSTER: "relation"},
    ),
    "M96_median_interval_one_tail": (
        PAIRED_FILE,
        "        if 2 * tail / 2**n > 1.0 - confidence:",
        "        if tail / 2**n > 1.0 - confidence:",
        "the median interval spends the whole error probability on one side: too narrow",
        {FREE: "relation"},
    ),
    "M97_median_interval_rank_off_by_one": (
        PAIRED_FILE,
        "    return MedianInterval(n, middle, xs[r - 1], xs[n - r], 1.0 - miss, confidence)",
        "    return MedianInterval(n, middle, xs[r], xs[n - r - 1], 1.0 - miss, confidence)",
        "the median interval takes the next inner order statistics and still reports the outer coverage",
        {FREE: "relation"},
    ),
    "M98_share_interval_one_sided_level": (
        PAIRED_FILE,
        "    half = (1.0 - confidence) / 2.0\n    low = 0.0",
        "    half = 1.0 - confidence\n    low = 0.0",
        "each end of the share interval uses the full error probability",
        {FREE: "relation"},
    ),
    "M99_share_interval_upper_end_without_shift": (
        PAIRED_FILE,
        "_beta_quantile(successes + 1, n - successes, 1.0 - half)",
        "_beta_quantile(successes, n - successes + 1, 1.0 - half)",
        "the upper end uses the beta parameters of the lower end (an equal-tailed interval that is too short)",
        {FREE: "relation"},
    ),
    "M100_third_moment_dropped": (
        MERGE_FILE,
        "    half = fsum(w * ((d - mean) / sd) ** 3 for d, w in points) / 2.0\n",
        "    half = 0.0\n",
        "the two points of a cell lie symmetrically about the mean, whatever the skewness",
        {MERGE: "relation"},
    ),
    "M101_shares_of_the_two_points_swapped": (
        MERGE_FILE,
        "mass / (1.0 + z * z)))",
        "mass * z * z / (1.0 + z * z)))",
        "each of the two points carries the mass of the other one",
        {MERGE: "relation"},
    ),
    "M102_cells_twice_as_long": (
        MERGE_FILE,
        "points[stop][0] - points[start][0] <= reach:",
        "points[stop][0] - points[start][0] <= 2.0 * reach:",
        "cells are longer than the width the error bound is stated for",
        {MERGE: "relation"},
    ),
    "M103_width_in_units_of_the_variance": (
        MERGE_FILE,
        "        reach = width * sqrt(p_var)\n",
        "        reach = width * p_var\n",
        "cells far too short: accurate, but the number of components leaves its limit",
        {MERGE: "relation"},
    ),
    "M104_written_bit_ignored_when_merging": (
        MERGE_FILE,
        "lines.setdefault((x0, x), []).append((m, w))",
        "lines.setdefault((x, x), []).append((m, w))",
        "components with different written bits are merged",
        {MERGE: "relation"},
    ),
    "M105_bound_without_the_factor_two": (
        MERGE_FILE,
        "min(1.0, 2.0 * max(0, readings - 1) * merge_error(width))",
        "min(1.0, max(0, readings - 1) * merge_error(width))",
        "the bound forgets what conditioning on the readings costs",
        {MERGE: "relation"},
    ),
    "M106_reference_reading_shows_the_bit": (
        PLAN_FILE,
        "centre = rho * m + (0.0 if is_ref else new)",
        "centre = rho * m + new",
        "the last reading of a plan sees the bit even when it reads the reference",
        {PLAN: "relation"},
    ),
    "M107_inner_reading_is_free": (
        PLAN_FILE,
        "        parts = [cost]\n",
        "        parts = [0.0]\n",
        "only the last reading is paid for",
        {PLAN: "relation"},
    ),
    "M108_planner_looks_one_step_short": (
        PLAN_FILE,
        "self._solve(post, after, horizon - 1).value)",
        "self._loss(post))",
        "after the first reading the planner stops, whatever the horizon",
        {PLAN: "relation"},
    ),
    "M109_stops_too_early": (
        PLAN_FILE,
        "loss <= min(self._costs.values()):",
        "loss <= 12.0 * min(self._costs.values()):",
        "the shortcut stops although a reading could still pay for itself",
        {PLAN: "relation"},
    ),
    "M110_policy_plans_past_the_end": (
        PLAN_FILE,
        "belief.bias_var, min(depth, remaining)).action",
        "belief.bias_var, depth).action",
        "the look-ahead rule counts on readings it no longer has",
        {PLAN: "relation"},
    ),
    "M111_transition_after_the_reading_forgotten": (
        PLAN_FILE,
        "for new, chance in ((0, 1.0 - p01), (1, p01)) if x == 0 else ((0, p10), (1, 1.0 - p10)):",
        "for new, chance in ((0, 1.0 - p01), (1, p01)) if x == 0 else ((0, p01), (1, 1.0 - p01)):",
        "the last reading uses the 0->1 rate for both directions",
        {PLAN: "relation"},
    ),
    "M112_rounding_beats_converged": (
        PL_FILE,
        "    if ok != old_ok and abs(v - old) <= _INNER_DECREMENT * min(v, old):\n        return ok\n",
        "",
        "a stuck run that is lower by rounding alone takes the flag from a converged one (N-95)",
        {PL: "relation"},
    ),
    "M113_fit_swaps_the_rates": (
        FIT_FILE,
        "        for line, stay0, stay1 in ((zero, 1.0 - p01, p01), (one, p10, 1.0 - p10)):",
        "        for line, stay0, stay1 in ((zero, 1.0 - p10, p10), (one, p01, 1.0 - p01)):",
        "the likelihood of the fit uses each rate for the other direction",
        {FIT: "relation"},
    ),
    "M114_fit_forgets_the_third_moment": (
        FIT_FILE,
        "                    half = 0.5 * third / (second * sd)",
        "                    half = 0.0 * third / (second * sd)",
        "merged points keep mean and variance but not their skewness",
        {FIT: "relation"},
    ),
    "M115_one_gaussian_loses_the_spread": (
        FIT_FILE,
        "                var = sum(w * (p + (m - mean) ** 2) for w, m, p in weighted) / mass",
        "                var = sum(w * p for w, m, p in weighted) / mass",
        "the collapsed Gaussian ignores how far its parts lie apart",
        {FIT: "relation"},
    ),
    "M116_linear_forgets_the_flips_of_ones": (
        FIT_FILE,
        "share * p10 * (1.0 - p10) + ",
        "",
        "the pseudo-likelihood takes a written one for certain to stay",
        {FIT: "relation"},
    ),
    "M117_search_stops_on_a_slope": (
        FIT_FILE,
        "        if found is None:\n            search.converged",
        "        if True:\n            search.converged",
        "a search with a huge information matrix calls itself converged far from the top",
        {FIT: "relation"},
    ),
    "M118_guess_pulls_in_value_only": (
        FIT_FILE,
        "                gradient[i] -= self.weight * (u[j] - self.centre[j])\n",
        "",
        "the gradient of a fit with a prior ignores the prior",
        {FIT: "relation"},
    ),
    "M119_penalty_left_in_the_log_likelihood": (
        FIT_FILE,
        "        found.value + target.penalty(found.u),",
        "        found.value,",
        "the log-likelihood of a fit with a prior is reported with the penalty",
        {FIT: "relation"},
    ),
    "M120_likelihood_ratio_without_the_two": (
        FIT_FILE,
        "    return 2.0 * (fit.log_likelihood - _maximise(",
        "    return 1.0 * (fit.log_likelihood - _maximise(",
        "the statistic is compared with a quantile it cannot reach often enough",
        {FIT: "relation"},
    ),
    "M121_start_of_a_session_says_too_much": (
        FIT_FILE,
        '        "bias_prior_var": 0.5 if',
        '        "bias_prior_var": 1.0 if',
        "one squared Gaussian is counted as two",
        {FIT: "relation"},
    ),
    "M122_information_of_all_sessions_for_one": (
        FIT_FILE,
        "    matrix = tuple(tuple(v / sessions for v in row) for row in info)",
        "    matrix = tuple(tuple(v / 1.0 for v in row) for row in info)",
        "the planner promises the precision of all simulated sessions from one",
        {FIT: "relation"},
    ),
    "M123_updates_without_damping": (
        FIT_FILE,
        "        keep = 1.0 if seen >= 0.2 * predicted else 0.8 * predicted / (predicted - seen)",
        "        keep = 1.0",
        "a wrong curvature makes the corrected information indefinite",
        {FIT: "relation"},
    ),
    "M124_faint_cells_divide_by_zero": (
        FIT_FILE,
        " or mass < _FAINT:",
        ":",
        "products of the smallest weights underflow and the likelihood of a poor model raises",
        {FIT: "relation"},
    ),
    "M125_held_coordinate_never_tried_again": (
        FIT_FILE,
        "            points = [(guess[j], TOLERANCE)] if flat else []",
        "            points = []",
        "a parameter that jumped to its edge stays there",
        {FIT: "relation"},
    ),
    "M126_interval_from_the_wrong_side": (
        FIT_FILE,
        'return _interval(name, level, u - z * error, u + z * error, "wald")',
        'return _interval(name, level, u - z * error, u + error, "wald")',
        "the upper end of the Wald interval lacks the quantile",
        {FIT: "relation"},
    ),
    "M127_search_from_the_guess_only": (
        FIT_FILE,
        "    return [ranked[0], *far[:1]]",
        "    return [guess, *far[:1]]",
        "a poor guess leads to a false maximum although the grid holds a better start",
        {FIT: "relation"},
    ),
    "M128_no_second_start_far_away": (
        FIT_FILE,
        "    return [ranked[0], *far[:1]]",
        "    return [ranked[0]]",
        "the best grid point can lie beside a false maximum",
        {FIT: "relation"},
    ),
    "M129_no_start_from_the_linear_optimum": (
        FIT_FILE,
        "    ends = [climb(first, s) for s in starts]",
        "    ends = [climb(first, s) for s in starts[:2]]",
        "both grid starts can lie beside a false maximum",
        {FIT: "relation"},
    ),
    "M130_gives_up_at_a_blind_start": (
        FIT_FILE,
        "    for here in (u, *starts):",
        "    for here in (u,):",
        "poor starting values are mistaken for readings that say nothing",
        {FIT: "guard"},
    ),
    "M131_endless_rates_not_named": (
        FIT_FILE,
        "    return pair if shift > 0.0 and target.value(far)",
        "    return () if shift > 0.0 and target.value(far)",
        "rates of any size are reported as estimates although only their ratio matters",
        {FIT: "relation"},
    ),
    "M132_scores_of_the_estimated_not_removed": (
        CHECK_FILE,
        "            basis.append([v / sqrt(size) for v in column])",
        "            basis.append([0.0 for v in column])",
        "what the estimated parameters explain counts against an assumption",
        {CHECK: "relation"},
    ),
    "M133_quick_check_without_bonferroni": (
        CHECK_FILE,
        "min(1.0, len(observed) * smallest[0])",
        "min(1.0, smallest[0])",
        "the smallest of seven p-values is taken for one",
        {CHECK: "relation"},
    ),
    "M134_nominal_value_of_one_for_the_largest_of_many": (
        CHECK_FILE,
        "else -expm1(count * log1p(-p))",
        "else p",
        "the largest of 2400 scores is judged like a single one",
        {CHECK: "relation"},
    ),
    "M135_no_new_estimate_for_simulated_data": (
        CHECK_FILE,
        "            again = target.model(found.u)",
        "            again = model",
        "simulated data sets are judged under the parameters they were drawn with (Durbin 1973)",
        {CHECK: "relation"},
    ),
    "M136_impossible_direction_counts": (
        CHECK_FILE,
        "max(0.0, z) if own[name] == 0.0 else min(0.0, z) if own[name] == end else z",
        "z",
        "a parameter at the end of its range is found wrong in a direction it cannot go",
        {CHECK: "relation"},
    ),
    "M137_neighbours_across_sessions": (
        CHECK_FILE,
        "pairs = [a * b for zs in scores for a, b in zip(zs, zs[1:], strict=False)]",
        "pairs = [a * b for a, b in zip(every, every[1:], strict=False)]",
        "the last reading of a session counts as neighbour of the first one of the next",
        {CHECK: "relation"},
    ),
    "M138_upper_tail_lost_in_rounding": (
        CHECK_FILE,
        "_STD.inv_cdf(max(below, _TINY)) if below < above else -_STD.inv_cdf(max(above, _TINY))",
        "_STD.inv_cdf(min(max(below, _TINY), 1.0 - 1e-16))",
        "no score above 8.2 standard deviations",
        {CHECK: "relation"},
    ),
    "M139_tiny_groups_judged": (
        CHECK_FILE,
        "if len(zs) >= MIN_GROUP]",
        "if zs]",
        "the spread of four readings names a session",
        {CHECK: "relation"},
    ),
    "M140_observed_not_among_the_rows": (
        CHECK_FILE,
        "sum(p <= smallest[0] for p in smallest) / (replicates + 1)",
        "sum(p <= smallest[0] for p in smallest[1:]) / replicates",
        "a p-value of zero from 19 simulations",
        {CHECK: "relation"},
    ),
    "M141_the_same_simulated_data_every_time": (
        CHECK_FILE,
        "stream_seed(seed, r, i)",
        "stream_seed(seed, 0, i)",
        "one simulated data set counted 19 times",
        {CHECK: "relation"},
    ),
    "M142_only_the_largest_score_test_is_a_suspect": (
        CHECK_FILE,
        "if most - z * z <= _CLOSE)",
        "if most - z * z <= 0.0)",
        "of two assumptions no reading can tell apart one is accused, and a numerical error decides which",
        {CHECK: "relation"},
    ),
    "M143_suspects_without_evidence": (
        CHECK_FILE,
        "if len(self.departures) * self.departures[-1].nominal > self.level:",
        "if self.departures[-1].nominal > 1.0:",
        "parameters are accused although the score tests do not reject",
        {CHECK: "relation"},
    ),
    "M144_other_rate_does_not_move": (
        CHECK_FILE,
        "a * bend * moved, u10 * share + b * bend * moved",
        "a * bend * moved, u10 * share",
        "the derivative of a flip probability forgets that both rates share the time, below a rate of 1e-3 only",
        {CHECK: "relation"},
    ),
    "M145_zero_is_no_place_for_a_derivative": (
        CHECK_FILE,
        "model = with_parameters(model, {name: _SPECK})",
        "pass",
        "at a rate of zero the bit that never flips has no weight, and its derivative is dropped with it",
        {CHECK: "relation"},
    ),
    "M146_spread_of_the_offset_does_not_move": (
        CHECK_FILE,
        "2.0 * drho * p",
        "drho * p",
        "the derivative in bias_ar is wrong, so its score test is too",
        {CHECK: "relation"},
    ),
    "M147_rounding_counts_as_evidence": (
        CHECK_FILE,
        "_NOISE = 1e-8",
        "_NOISE = 0.0",
        "a parameter without any effect gets a score test made of rounding, or takes a direction from the others",
        {CHECK: "relation"},
    ),
    "M148_staying_as_one_minus_leaving": (
        CHECK_FILE,
        "chances = (b + a * kept) / total,",
        "chances = 1.0 - a * left / total,",
        "at high rates the chance to stay is lost in rounding, and with it what the rates do to the likelihood",
        {CHECK: "relation"},
    ),
}
# Rough wall time of one run of each suite in seconds (Linux, Python 3.13, measured 2026-12-28).
# Only used to balance shards; a wrong figure costs balance, never coverage. A suite missing here
# fails tests/test_mutation_probe.py, so a new suite gets a weight when it gets a mutant. A suite that
# grows needs a new figure: the probe prints the time of every baseline.
SUITE_COST = {
    METAMORPHIC: 1.2,
    SIMULATION: 2.9,
    CROSS: 5.5,
    RETENTION: 39.6,
    IDENT: 5.6,
    "tests/test_r29_estimator_scope.py": 2.3,
    "tests/test_r30_crossfamily_ail4.py": 11.2,
    PROFILE: 1.3,
    PARETO: 14.9,
    PL: 161.5,
    GAUSS: 14.2,
    R35: 11.9,
    HYBRID: 7.0,
    PAIRED: 3.5,
    RATIO: 0.8,
    TOOLS: 0.7,
    ESS: 0.7,
    CLUSTER: 2.1,
    FREE: 6.1,
    MERGE: 4.0,
    PLAN: 10.0,
    FIT: 39.0,
    CHECK: 91.0,
}


def mutant_cost(mid: str) -> float:
    return sum(SUITE_COST[s] for s in MUTANTS[mid][4])


def shard(k: int, n: int) -> list[str]:
    """Mutant ids of shard ``k`` of ``n`` (1-based): longest processing time first.

    Deterministic: mutants sorted by cost (descending, then id), each to the least loaded shard
    (ties: lowest index). The shards are disjoint and cover the catalogue (tested). Each shard
    also runs the baseline of the suites it uses, so the shards together cost a little more than
    one run, but none of them comes near the job limit (R35d: one job needed 68.6 of 75 min).
    """
    if type(k) is not int or type(n) is not int or not 1 <= k <= n:
        raise ValueError("shard must be K/N with 1 <= K <= N")
    loads = [0.0] * n
    members: list[list[str]] = [[] for _ in range(n)]
    for mid in sorted(MUTANTS, key=lambda m: (-mutant_cost(m), m)):
        i = min(range(n), key=lambda j: (loads[j], j))
        loads[i] += mutant_cost(mid)
        members[i].append(mid)
    return sorted(members[k - 1])


_RELATION_PREFIXES = ("AssertionError", "assert ", "Failed: DID NOT RAISE")
_GUARD_ERRORS = ("ValueError", "ArithmeticError", "ZeroDivisionError", "OverflowError", "FloatingPointError")


def classify(message: str) -> str:
    """Verdict of one failing test from its junit failure message."""
    if message.startswith(_RELATION_PREFIXES):
        return "relation"
    if message.split(":", 1)[0].strip() in _GUARD_ERRORS:
        return "guard"
    return "crash"


def _copy_src(dest: Path) -> Path:
    src = dest / "src"
    shutil.copytree(ROOT / "src", src, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    return src


HANG_FACTOR = 10.0
HANG_FLOOR = 300.0  # seconds; loaded CI runners are slow, a wrong "hang" would be a false alarm
BASELINE_LIMIT = 1800.0


def hang_limit(baseline_seconds: float) -> float:
    return max(HANG_FLOOR, HANG_FACTOR * baseline_seconds)


def _run_suite(src: Path, suite: str, work: Path, limit: float = BASELINE_LIMIT) -> tuple[str, list[str], int]:
    """Verdict, names of the failing tests, and the number of tests that were really executed."""
    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1"}
    probe = subprocess.run(
        [sys.executable, "-c", "import atomic_information_lab as m; print(m.__file__)"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        cwd=work,
    )
    if probe.returncode != 0 or not Path(probe.stdout.strip()).resolve().is_relative_to(src.resolve()):
        raise RuntimeError(f"probe would not test the copy: imported {probe.stdout.strip()!r} {probe.stderr}")
    report = work / "report.xml"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "pythonpath=",  # pyproject's pythonpath=src would shadow the copy
        f"--junitxml={report}",
        str(ROOT / suite),
    ]
    try:
        run = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, cwd=ROOT, timeout=limit
        )
    except subprocess.TimeoutExpired:
        return "hang", [], 0
    failed, kinds, executed = [], set(), 0
    for case in ET.parse(report).getroot().iter("testcase"):
        executed += case.find("skipped") is None
        for tag in ("failure", "error"):
            node = case.find(tag)
            if node is not None:
                failed.append(case.get("name"))
                kinds.add(classify(node.get("message") or ""))
    report.unlink()
    for verdict in ("crash", "relation", "guard"):  # a crash anywhere makes the run untrustworthy
        if verdict in kinds:
            return verdict, failed, executed
    if not executed:
        raise RuntimeError(f"{suite}: no test was executed, so there is nothing to conclude")
    if run.returncode != 0:
        raise RuntimeError(f"{suite}: no test failed, yet pytest ended with {run.returncode}: {run.stdout[-500:]}")
    return "survives", [], executed


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def probe(mutant_ids=None, jobs: int = 1) -> dict:
    if type(jobs) is not int or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    ids = list(MUTANTS) if mutant_ids is None else list(mutant_ids)
    unknown = set(ids) - set(MUTANTS)
    if unknown:
        raise ValueError(f"unknown mutants: {sorted(unknown)}")
    suites = sorted({s for i in ids for s in MUTANTS[i][4]}, key=lambda s: (-SUITE_COST[s], s))
    size, limit = {}, {}
    with tempfile.TemporaryDirectory(prefix="ail-mutation-") as tmp:
        work = Path(tmp)

        def baseline(suite: str) -> None:
            own = work / f"baseline-{suites.index(suite)}"
            src = _copy_src(own)
            start = time.perf_counter()
            verdict, failed, size[suite] = _run_suite(src, suite, own)
            seconds = time.perf_counter() - start
            limit[suite] = hang_limit(seconds)
            if verdict != "survives":
                raise RuntimeError(f"baseline is not green for {suite}: {verdict} {failed[:5]}")
            _say(f"baseline {suite}: {seconds:.1f} s")

        def mutant(mid: str) -> dict:
            rel, old, new, what, expected = MUTANTS[mid]
            own = work / mid
            src = _copy_src(own)
            target = src / rel
            text = target.read_text(encoding="utf-8")
            if text.count(old) != 1:
                raise RuntimeError(f"{mid}: anchor must occur exactly once in {rel}, found {text.count(old)}")
            target.write_text(text.replace(old, new), encoding="utf-8")
            row = {"breaks": what, "suites": {}}
            for suite, want in expected.items():
                verdict, failed, executed = _run_suite(src, suite, own, limit[suite])
                if verdict == "survives" and executed != size[suite]:
                    raise RuntimeError(f"{mid}: {suite} executed {executed} tests, the baseline {size[suite]}")
                row["suites"][suite] = {"expected": want, "observed": verdict, "failed_tests": len(failed)}
            row["as_expected"] = all(v["expected"] == v["observed"] for v in row["suites"].values())
            _say(f"{mid}: {'as expected' if row['as_expected'] else 'NOT AS EXPECTED'}")
            return row

        with ThreadPoolExecutor(jobs) as pool:  # threads only wait: every suite is a process of its own
            list(pool.map(baseline, suites))
            longest_first = sorted(ids, key=lambda m: (-mutant_cost(m), m))
            rows = dict(zip(longest_first, pool.map(mutant, longest_first), strict=True))
    results = {mid: rows[mid] for mid in ids}
    return {
        "schema": SCHEMA,
        "baseline": "green",
        "mutants": results,
        "all_as_expected": all(r["as_expected"] for r in results.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mutants", nargs="*", help="mutant ids (default: all)")
    parser.add_argument("--shard", default=None, metavar="K/N", help="run only shard K of N (CI matrix)")
    parser.add_argument("--jobs", type=int, default=1, metavar="N", help="suites run at the same time (default: 1)")
    args = parser.parse_args()
    try:
        if args.shard is not None:
            if args.mutants:
                raise ValueError("--shard and explicit mutant ids are exclusive")
            parts = args.shard.split("/")
            if len(parts) != 2 or not all(x.isdigit() for x in parts):
                raise ValueError("shard must be K/N with 1 <= K <= N")
            ids = shard(int(parts[0]), int(parts[1]))
        else:
            ids = args.mutants or None
        out = probe(ids, args.jobs)
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"schema": SCHEMA, "verdict": "fail", "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["all_as_expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
