"""Command line: python -m atomic_information_lab <command> ... (see --help for the list of commands)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys

from .identifiability import SESSIONS_SCOPE, SESSIONS_SCOPE_TEXT
from .model import DEFAULT_ACTIONS, Hypothesis, Objective, Problem
from .planner import MAX_HORIZON, optimal_policy, solve
from .reproduce import (
    design_pareto_table,
    design_score_row,
    identifiability_table,
    profile_likelihood_table,
    profile_row,
    profile_table,
    retention_table,
    single_model_table,
    two_model_sensitivity,
    two_model_table,
)
from .retention import RETENTION_MODES, solve_retention


def _finite_float(text: str) -> float:
    try:
        v = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from exc
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError(f"must be finite: {text!r}")
    return v


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="atomic_information_lab", description="Exact optional-stop planning in a synthetic two-state model."
    )
    sub = ap.add_subparsers(dest="command", required=True)
    rp = sub.add_parser("reproduce", help="print the reference tables as JSON")
    rp.add_argument(
        "--table",
        choices=(
            "single",
            "two-model",
            "sensitivity",
            "retention",
            "identifiability",
            "profile",
            "design-pareto",
            "profile-likelihood",
            "gaussian",
            "all",
        ),
        default="all",
    )
    rp.add_argument("--max-horizon", type=int, default=None)
    gp = sub.add_parser(
        "gaussian", help="linear-Gaussian line: exact plan with STOP vs. look-ahead and reference plan (R13/P0)"
    )
    gp.add_argument("--horizon", type=int, required=True)
    gp.add_argument("--depth", type=int, default=2, help="look-ahead depth of the receding-horizon rule")
    gp.add_argument("--bias-prior-var", type=_finite_float, default=0.25)
    gp.add_argument("--drift-var", type=_finite_float, default=0.02)
    gp.add_argument("--energy-lambda", type=_finite_float, default=0.012)
    gp.add_argument("--alpha", type=_finite_float, default=0.5)
    gp.add_argument("--retention-weight", type=_finite_float, default=0.0)
    gp.add_argument(
        "--retention-limit",
        type=_finite_float,
        default=None,
        help="limit on E[(x - x0)^2]; 'optimal' is then the exact (possibly mixed) optimum",
    )
    hp = sub.add_parser(
        "hybrid",
        help="switching linear-Gaussian hybrid: simulate one session and filter it "
        "(exact mixture filter or particle filter, roadmap R14/P1)",
    )
    hp.add_argument("--plan", required=True, help="comma-separated action names, e.g. fast,fast,precise,reference")
    hp.add_argument("--repeat", type=int, default=1, help="repeat the plan this many times (default 1)")
    hp.add_argument("--kind", choices=("discrete", "optimal", "bootstrap", "exact", "merged"), default="discrete")
    hp.add_argument("--particles", type=int, default=256, help="number of particles (not for exact and merged)")
    hp.add_argument(
        "--width", type=_finite_float, default=0.5, help="cell width of --kind merged, in standard deviations"
    )
    hp.add_argument("--seed", type=int, default=0, help="seed of the simulated session and of the filter")
    hp.add_argument("--lag", type=int, default=16, help="readings after which the written-bit estimate is frozen")
    ahead = sub.add_parser(
        "hybrid-plan",
        help="switching linear-Gaussian hybrid: stop now, or which reading next? (dynamic programming, R43)",
    )
    ahead.add_argument("--horizon", type=int, default=2, help="readings still allowed (at most 4; 3 takes seconds)")
    ahead.add_argument(
        "--history", default="", help="readings taken so far as action=value, e.g. reference=0.31,fast=1.12"
    )
    ahead.add_argument("--alpha", type=_finite_float, default=0.5)
    ahead.add_argument("--energy-lambda", type=_finite_float, default=0.012)
    ahead.add_argument("--retention-weight", type=_finite_float, default=0.0)
    ahead.add_argument("--step", type=_finite_float, default=0.5, help="grid of the integral, in standard deviations")
    ahead.add_argument("--width", type=_finite_float, default=1.0, help="cell width of the belief")
    fp = sub.add_parser(
        "hybrid-fit",
        help="switching linear-Gaussian hybrid: maximum-likelihood estimates of its parameters from recorded sessions, "
        "with intervals (R44)",
    )
    fp.add_argument(
        "--sessions",
        required=True,
        help='JSON file: a list of {"plan": ["fast", ...], "readings": [0.93, ...]}, one entry per session',
    )
    fp.add_argument("--likelihood", choices=("merged", "one-gaussian", "linear"), default="merged")
    fp.add_argument(
        "--prior-sd",
        type=_finite_float,
        help="take the values below as a guess with this standard deviation on the logarithmic scale (2: within a "
        "factor of 7 with probability two thirds), not only as a starting point; advisable with few sessions",
    )
    fp.add_argument("--level", type=_finite_float, default=0.95, help="confidence level of the intervals")
    fp.add_argument("--no-intervals", action="store_true", help="estimates only (intervals take most of the time)")
    ck = sub.add_parser(
        "hybrid-check",
        help="switching linear-Gaussian hybrid: do the recorded sessions fit the model whose parameters are estimated "
        "from them? Seven measures of misfit, among them a score test of every parameter not estimated (R45)",
    )
    ck.add_argument(
        "--sessions",
        required=True,
        help='JSON file: a list of {"plan": [...], "readings": [...]}, one entry per session',
    )
    ck.add_argument("--prior-sd", type=_finite_float, help="as in hybrid-fit")
    ck.add_argument(
        "--replicates",
        type=int,
        default=0,
        help="simulated data sets (default 0: quick check without them); use 99 with fewer than 200 readings in all",
    )
    ck.add_argument("--level", type=_finite_float, default=0.05, help="level of the test")
    ck.add_argument("--seed", type=int, default=0)
    ck.add_argument("--known", action="store_true", help="test the values below as they are, estimate nothing")
    many = sub.add_parser(
        "hybrid-sessions",
        help="switching linear-Gaussian hybrid: how many sessions of a plan until its parameters are known to a target "
        "relative error? (R44)",
    )
    many.add_argument("--plan", required=True, help="comma-separated action names of one session")
    many.add_argument("--repeat", type=int, default=1, help="repeat the plan this many times (default 1)")
    many.add_argument("--target", type=_finite_float, default=0.2, help="standard error of log(parameter)")
    many.add_argument("--simulated", type=int, default=100, help="simulated sessions behind the information")
    many.add_argument("--seed", type=int, default=0)
    for q in (fp, ck, many):
        q.add_argument(
            "--free",
            default="k01,k10,prior_one,bias_prior_var,bias_drift_var",
            help="comma-separated parameters to estimate, also bias_ar, noise:ACTION, backaction:ACTION; the values "
            "below are the starting point for these and the truth for all others",
        )
    for q in (hp, ahead, fp, ck, many):
        q.add_argument("--k01", type=_finite_float, default=0.07)
        q.add_argument("--k10", type=_finite_float, default=0.045)
        q.add_argument("--prior-one", type=_finite_float, default=0.5)
        q.add_argument("--bias-prior-var", type=_finite_float, default=0.25)
        q.add_argument("--bias-drift-var", type=_finite_float, default=0.01)
        q.add_argument("--bias-ar", type=_finite_float, default=1.0)
    sp = sub.add_parser("solve", help="solve one single-model instance")
    sp.add_argument("--horizon", type=int, required=True)
    sp.add_argument("--k01", type=_finite_float, default=0.07)
    sp.add_argument("--k10", type=_finite_float, default=0.045)
    sp.add_argument("--bias-flip", type=_finite_float, default=0.025)
    sp.add_argument("--alpha", type=_finite_float, default=0.5)
    sp.add_argument("--energy-lambda", type=_finite_float, default=0.012)
    sp.add_argument("--retention-weight", type=_finite_float, default=0.0)
    sp.add_argument("--forced", action="store_true", help="no STOP before the horizon")
    sp.add_argument(
        "--self-audit", action="store_true", help="report internal consistency checks (NOT an independent oracle)"
    )
    sp.add_argument(
        "--profile",
        action="store_true",
        help="also report Bayes risk, information about the written bit (bits), P(x != x0), energy and steps "
        "of the returned policy, each on its own (roadmap R29-02); model-internal figures",
    )
    sp.add_argument(
        "--retention-limit",
        type=_finite_float,
        default=None,
        metavar="DELTA",
        help="require P(x != x0) <= DELTA (roadmap R13); see --retention-mode",
    )
    sp.add_argument("--retention-mode", choices=RETENTION_MODES, default="pathwise")
    ip = sub.add_parser("identify", help="which parameters calibration sessions can separate (roadmap R13)")
    ip.add_argument("--design", required=True, help="comma-separated action names, e.g. fast,reference,precise")
    ip.add_argument("--known-write", action="store_true", help="the written bit x0 is recorded per session")
    ip.add_argument(
        "--free",
        default="anchored",
        help="'all', 'anchored' (all but backaction:fast) or comma-separated parameter names",
    )
    ip.add_argument("--k01", type=_finite_float, default=0.07)
    ip.add_argument("--k10", type=_finite_float, default=0.045)
    ip.add_argument("--bias-flip", type=_finite_float, default=0.025)
    ip.add_argument("--prep-error", type=_finite_float, default=0.02)
    ip.add_argument("--bias-prior", type=_finite_float, default=0.5)
    ip.add_argument(
        "--target-rse",
        type=_finite_float,
        default=0.1,
        help=f"target relative standard error (default 0.1); {SESSIONS_SCOPE_TEXT}",
    )
    dp = sub.add_parser(
        "designs",
        help="score every fixed calibration design of one length; --pareto keeps the non-dominated ones "
        "(roadmap R29-03)",
    )
    dp.add_argument("--length", type=int, required=True, help="number of readings per session")
    dp.add_argument("--known-write", choices=("both", "yes", "no"), default="both")
    dp.add_argument(
        "--free",
        default="anchored",
        help="'all', 'anchored' (all but backaction:fast) or comma-separated parameter names",
    )
    dp.add_argument(
        "--pareto",
        action="store_true",
        help="only designs that no other design beats on verdict, log det, Cramer-Rao bound and energy at once",
    )
    dp.add_argument("--top", type=int, default=10, help="number of designs printed (0 = all); ignored with --pareto")
    dp.add_argument("--k01", type=_finite_float, default=0.07)
    dp.add_argument("--k10", type=_finite_float, default=0.045)
    dp.add_argument("--bias-flip", type=_finite_float, default=0.025)
    dp.add_argument("--prep-error", type=_finite_float, default=0.02)
    dp.add_argument("--bias-prior", type=_finite_float, default=0.5)
    dp.add_argument(
        "--target-rse",
        type=_finite_float,
        default=0.1,
        help=f"target relative standard error (default 0.1); {SESSIONS_SCOPE_TEXT}",
    )
    lp = sub.add_parser(
        "profile-likelihood",
        help="profile likelihood on the expected data of N sessions: practical identifiability beyond the "
        "local Cramer-Rao picture (roadmap R29 / P1, Raue et al. 2009)",
    )
    lp.add_argument("--design", required=True, help="comma-separated action names, e.g. fast,reference,precise")
    lp.add_argument("--known-write", action="store_true", help="the written bit x0 is recorded per session")
    lp.add_argument(
        "--free",
        default="anchored",
        help="'all', 'anchored' (all but backaction:fast) or comma-separated parameter names",
    )
    lp.add_argument(
        "--param",
        default=None,
        help="comma-separated free parameters to profile (default: all free ones; about 10-80 s each)",
    )
    lp.add_argument(
        "--sessions",
        default="",
        help="comma-separated session counts N at which the likelihood-ratio interval is reported",
    )
    lp.add_argument("--level", type=_finite_float, default=0.95, help="confidence level of the intervals")
    lp.add_argument("--k01", type=_finite_float, default=0.07)
    lp.add_argument("--k10", type=_finite_float, default=0.045)
    lp.add_argument("--bias-flip", type=_finite_float, default=0.025)
    lp.add_argument("--prep-error", type=_finite_float, default=0.02)
    lp.add_argument("--bias-prior", type=_finite_float, default=0.5)
    lp.add_argument(
        "--target-rse",
        type=_finite_float,
        default=0.1,
        help=f"target relative standard error (default 0.1); {SESSIONS_SCOPE_TEXT}",
    )
    ci = sub.add_parser(
        "lr-interval",
        help="likelihood-ratio (profile) interval from OBSERVED session counts, next to the Wald interval (R33)",
    )
    ci.add_argument("--design", required=True, help="comma-separated action names, e.g. fast,reference,precise")
    ci.add_argument("--known-write", action="store_true", help="the written bit x0 is recorded per session")
    ci.add_argument(
        "--free",
        default="anchored",
        help="'all', 'anchored' (all but backaction:fast) or comma-separated parameter names",
    )
    ci.add_argument("--param", required=True, help="comma-separated free parameters to report")
    ci.add_argument(
        "--counts",
        required=True,
        help='JSON file mapping outcomes to counts, e.g. {"1,0,1": 12, ...} (x0 first with --known-write)',
    )
    ci.add_argument("--level", type=_finite_float, default=0.95)
    ci.add_argument("--k01", type=_finite_float, default=0.07, help="start value of the fit")
    ci.add_argument("--k10", type=_finite_float, default=0.045, help="start value of the fit")
    ci.add_argument("--bias-flip", type=_finite_float, default=0.025, help="start value of the fit")
    ci.add_argument("--prep-error", type=_finite_float, default=0.02, help="start value of the fit")
    ci.add_argument("--bias-prior", type=_finite_float, default=0.5, help="start value of the fit")
    return ap


def _read_counts(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("--counts must hold a non-empty JSON object outcome -> count")
    out = {}
    for key, n in raw.items():
        try:
            outcome = tuple(int(x) for x in str(key).split(","))
        except ValueError as exc:
            raise ValueError(f"bad outcome key {key!r}: comma-separated 0/1") from exc
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"count of {key!r} must be an int >= 0")
        out[outcome] = n
    return out


def _lr_interval(args) -> dict:
    from .identifiability import Design
    from .likelihood_profile import DATA_PL_SCOPE, DATA_PL_SCOPE_TEXT, likelihood_ratio_interval

    cal, free = _calibration_and_free(args)
    design = Design(tuple(a.strip() for a in args.design.split(",")), args.known_write)
    counts = _read_counts(args.counts)
    names = tuple(n.strip() for n in args.param.split(","))
    rows = [dataclasses.asdict(likelihood_ratio_interval(cal, design, free, counts, n, args.level)) for n in names]
    return {"lr_intervals": rows, "pl_scope": DATA_PL_SCOPE, "notes": [DATA_PL_SCOPE_TEXT]}


def _profile_likelihood(args) -> dict:
    from .identifiability import Design
    from .likelihood_profile import PL_SCOPE, PL_SCOPE_TEXT, profile_report

    cal, free = _calibration_and_free(args)
    design = Design(tuple(a.strip() for a in args.design.split(",")), args.known_write)
    names = None if args.param is None else tuple(n.strip() for n in args.param.split(","))
    try:
        sessions = tuple(int(n) for n in args.sessions.split(",") if n.strip())
    except ValueError as exc:
        raise ValueError("--sessions must be comma-separated integers") from exc
    rows = profile_report(cal, design, free, names, args.target_rse, sessions, args.level)
    return {
        "profile_likelihood": [profile_row(r) for r in rows],
        "pl_scope": PL_SCOPE,
        "sessions_scope": SESSIONS_SCOPE,
        "notes": [PL_SCOPE_TEXT, SESSIONS_SCOPE_TEXT],
    }


def _calibration_and_free(args):
    from .identifiability import Calibration, parameter_names

    cal = Calibration(Hypothesis(args.k01, args.k10, args.bias_flip), DEFAULT_ACTIONS, args.prep_error, args.bias_prior)
    names = parameter_names(cal)
    if args.free == "all":
        free = names
    elif args.free == "anchored":
        free = tuple(n for n in names if n != "backaction:fast")
    else:
        free = tuple(f.strip() for f in args.free.split(","))
    return cal, free


def _designs(args) -> dict:
    from .identifiability import PARETO_CRITERIA, SESSIONS_SCOPE, design_pareto, design_search

    if args.top < 0:
        raise ValueError("--top must be >= 0")
    cal, free = _calibration_and_free(args)
    modes = {"both": (False, True), "yes": (True,), "no": (False,)}[args.known_write]
    scores = design_search(cal, free, args.length, modes, args.target_rse)
    shown = design_pareto(scores) if args.pareto else (scores if args.top == 0 else scores[: args.top])
    return {
        "designs": {
            "length": args.length,
            "scored": len(scores),
            "full_rank": sum(s.log_det is not None for s in scores),
            "pareto": args.pareto,
            "criteria": list(PARETO_CRITERIA) if args.pareto else None,
            "target_rse": args.target_rse,
            "sessions_scope": SESSIONS_SCOPE,
            "notes": [SESSIONS_SCOPE_TEXT],
            "items": [design_score_row(s) for s in shown],
        }
    }


def _identify(args) -> dict:
    from .identifiability import Design, identifiability

    cal, free = _calibration_and_free(args)
    design = Design(tuple(a.strip() for a in args.design.split(",")), args.known_write)
    r = identifiability(cal, design, free, args.target_rse)
    return {"identifiability": dataclasses.asdict(r)}


def _gaussian(args) -> dict:
    from .gaussian import (
        DEFAULT_GAUSSIAN_MODEL,
        GaussianObjective,
        fixed_plan,
        lookahead_plan,
        model_reference_plan,
        solve_gaussian,
        solve_gaussian_retention,
    )

    m = dataclasses.replace(
        DEFAULT_GAUSSIAN_MODEL,
        bias_prior_var=args.bias_prior_var,
        drift_var=args.drift_var,
        objective=GaussianObjective(
            alpha=args.alpha, energy_lambda=args.energy_lambda, retention_weight=args.retention_weight
        ),
    )
    opt = solve_gaussian(m, args.horizon, retention_limit=args.retention_limit)
    look = lookahead_plan(m, args.horizon, args.depth, retention_limit=args.retention_limit)
    out = {"horizon": args.horizon, "optimal": dataclasses.asdict(opt), "lookahead": dataclasses.asdict(look)}
    out["lookahead"]["depth"] = args.depth
    if args.retention_limit is None:
        out["reference_plan"] = dataclasses.asdict(fixed_plan(m, model_reference_plan(m, args.horizon)))
    else:
        # R35 (Codex review of PR #8): under the expected limit the optimum is a mix of at most two
        # plans; the single plan is reported next to it under its own name, never as "optimal".
        out["best_plan_under_limit"] = out.pop("optimal")
        out["optimal"] = dataclasses.asdict(solve_gaussian_retention(m, args.horizon, args.retention_limit))
    return out


def _hybrid_model(args):
    from .hybrid import HybridModel

    return HybridModel(
        k01=args.k01,
        k10=args.k10,
        prior_one=args.prior_one,
        bias_prior_var=args.bias_prior_var,
        bias_drift_var=args.bias_drift_var,
        bias_ar=args.bias_ar,
    )


def _hybrid_plan(args) -> dict:
    from .hybrid_plan import HYBRID_PLAN_SCOPE, HybridPlanner

    objective = Objective(args.alpha, args.energy_lambda, args.retention_weight)
    planner = HybridPlanner(_hybrid_model(args), objective, step=args.step, width=args.width)
    belief, history = planner.initial_belief(), []
    for item in (part.strip() for part in args.history.split(",") if part.strip()):
        name, sep, value = item.partition("=")
        try:
            y = float(value)
        except ValueError:
            y = math.nan
        if not sep or not math.isfinite(y):
            raise ValueError(f"--history entries are action=value with a finite value, got {item!r}")
        belief = planner.update(belief, name.strip(), y)
        history.append([name.strip(), y])
    best = planner.solve(belief, args.horizon)
    return {
        "scope": HYBRID_PLAN_SCOPE,
        "history": history,
        "belief": {**belief.marginals(), "components": len(belief.components)},
        "horizon": args.horizon,
        "next": best.action,
        "value": best.value,
        "option_values": planner.action_values(belief, args.horizon),
    }


def _names(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _read_sessions(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, list) or not all(isinstance(r, dict) and set(r) == {"plan", "readings"} for r in raw):
        raise ValueError('--sessions must hold a JSON list of {"plan": [...], "readings": [...]}')
    for r in raw:
        if not isinstance(r["plan"], list) or not isinstance(r["readings"], list):
            raise ValueError("plan and readings of a session must be JSON lists")
    return [(tuple(r["plan"]), tuple(r["readings"])) for r in raw]


def _hybrid_fit(args) -> dict:
    from .hybrid_fit import fit_hybrid, likelihood_interval, wald_interval

    sessions = _read_sessions(args.sessions)
    options = {"likelihood": args.likelihood, "prior_sd": args.prior_sd}
    fit = fit_hybrid(_hybrid_model(args), sessions, _names(args.free), **options)
    out = {
        "scope": fit.scope,
        "likelihood": fit.likelihood,
        "prior_sd": fit.prior_sd,
        "sessions": fit.sessions,
        "readings": fit.readings,
        "converged": fit.converged,
        "reason": fit.reason,
        "log_likelihood": fit.log_likelihood,
        "estimates": fit.values,
        "std_errors_of_coordinates": dict(zip(fit.free, fit.std_errors, strict=True)),
        "at_edge": list(fit.at_edge),
        "intervals": None,
    }
    if not args.no_intervals and fit.likelihood != "linear" and fit.converged:
        out["intervals"] = {}
        for name in fit.free:
            if fit.prior_sd is None:
                i = likelihood_interval(fit, sessions, name, args.level)
            else:  # a likelihood ratio says nothing about a posterior mode
                i = wald_interval(fit, name, args.level)
            ends = {"low": i.low, "high": i.high if math.isfinite(i.high) else None}
            opens = {"low_open": i.low_open, "high_open": i.high_open}
            out["intervals"][name] = {**ends, **opens, "level": i.level, "method": i.method}
    return out


def _hybrid_check(args) -> dict:
    from .hybrid_check import check_hybrid

    sessions, free = _read_sessions(args.sessions), () if args.known else _names(args.free)
    if not args.known and not free:
        raise ValueError("--free names no parameter; use --known to test the given values")
    options = {"prior_sd": args.prior_sd, "replicates": args.replicates, "seed": args.seed, "level": args.level}
    check = check_hybrid(_hybrid_model(args), sessions, free, **options)
    out = {**dataclasses.asdict(check), "suspects": check.suspects}
    del out["simulated"]
    if free and not args.replicates and sum(len(ys) for _, ys in sessions) < 200:
        out["note"] = (
            "with so few readings the quick check rejects right models too often "
            "(21 of 200 with 80 readings at level 0.05); use --replicates 99"
        )
    return out


def _hybrid_sessions(args) -> dict:
    from .hybrid_fit import session_information, start_information

    if args.repeat < 1:
        raise ValueError("--repeat must be at least 1")
    model, free, plan = _hybrid_model(args), _names(args.free), _names(args.plan) * args.repeat
    known = session_information(model, plan, free, sessions=args.simulated, seed=args.seed)
    ideal = {n: i for n, i in start_information(model).items() if n in free}
    return {
        "scope": known.scope,
        "readings_per_session": len(plan),
        "target_std_error": args.target,
        "std_error_of_one_session": {n: known.std_error(n, 1) for n in free},
        "sessions": {n: known.sessions_for(n, args.target) for n in free},
        "fewest_possible": {n: math.ceil(1.0 / (i * args.target**2)) if i > 0.0 else None for n, i in ideal.items()},
        "simulated_sessions": known.simulated,
    }


def _hybrid(args) -> dict:
    from .hybrid import (
        MAX_HYBRID_STEPS,
        exact_filter,
        fixed_lag_initial,
        particle_filter,
        simulate_session,
    )
    from .paired import MIN_SESSIONS, predictive_check, stream_seed

    names = tuple(a.strip() for a in args.plan.split(",") if a.strip())
    if not names:
        raise ValueError("--plan must name at least one action")
    if not 1 <= args.repeat or len(names) * args.repeat > MAX_HYBRID_STEPS:
        raise ValueError(f"--repeat out of range (at most {MAX_HYBRID_STEPS} readings in total)")
    plan = names * args.repeat
    model = _hybrid_model(args)
    session = simulate_session(model, plan, args.seed)
    if args.kind == "exact":
        trace = exact_filter(model, plan, session.readings)
    elif args.kind == "merged":
        from .hybrid_merge import merged_filter

        trace = merged_filter(model, plan, session.readings, width=args.width)
    else:
        trace = particle_filter(
            model, plan, session.readings, particles=args.particles, kind=args.kind, seed=stream_seed(args.seed, 1)
        )
    out = {
        "scope": trace.scope,
        "kind": trace.kind,
        "particles": trace.particles,
        "seed": args.seed,
        "readings": trace.steps,
        "simulated_truth": {"initial": session.initial, "current": session.states[-1]},
        "estimate": {
            "current": trace.current[-1],
            "initial": trace.initial[-1],
            "initial_fixed_lag": fixed_lag_initial(trace, args.lag),
            "lag": args.lag,
            "bias_mean": trace.bias_mean[-1],
            "bias_var": trace.bias_var[-1],
        },
        "log_likelihood": trace.log_likelihood[-1],
        "effective_sample_size": {"min": min(trace.ess), "mean": math.fsum(trace.ess) / trace.steps},
        "resampling_steps": sum(trace.resampled),
        "components": trace.components[-1],
        "predictive_check": None,
    }
    if trace.steps >= MIN_SESSIONS:
        out["predictive_check"] = dataclasses.asdict(predictive_check(trace.pit))
    return out


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "reproduce":
            # the Gaussian table has its own horizon range (checked below); every other table is discrete
            if args.table != "gaussian" and args.max_horizon is not None and not 0 <= args.max_horizon <= MAX_HORIZON:
                raise ValueError("--max-horizon out of range")
            out = {}
            single_h = 5 if args.max_horizon is None else args.max_horizon
            two_h = 4 if args.max_horizon is None else args.max_horizon
            if args.table in ("single", "all"):
                out["single_model"] = single_model_table(single_h)
            if args.table in ("two-model", "all"):
                out["two_model"] = two_model_table(two_h)
            if args.table in ("sensitivity", "all"):
                out["two_model_sensitivity"] = two_model_sensitivity(two_h)
            if args.table in ("retention", "all"):
                out["retention"] = retention_table(4 if args.max_horizon is None else args.max_horizon)
            if args.table in ("identifiability", "all"):
                out["identifiability"] = identifiability_table()
            if args.table in ("profile", "all"):
                out["profile"] = profile_table(single_h)
            if args.table == "design-pareto":  # not part of "all": 486 designs take several seconds
                out["design_pareto"] = design_pareto_table()
            if args.table == "profile-likelihood":  # not part of "all": ten profiles take several minutes
                out["profile_likelihood"] = profile_likelihood_table()
            if args.table == "gaussian":  # not part of "all": its own model class (R34)
                from .gaussian import MAX_GAUSSIAN_HORIZON, gaussian_table

                gh = 8 if args.max_horizon is None else args.max_horizon
                if not 0 <= gh <= MAX_GAUSSIAN_HORIZON:
                    raise ValueError(f"--max-horizon out of range (Gaussian table: 0..{MAX_GAUSSIAN_HORIZON})")
                out["gaussian"] = gaussian_table(max_horizon=gh)
        elif args.command == "identify":
            out = _identify(args)
        elif args.command == "designs":
            out = _designs(args)
        elif args.command == "profile-likelihood":
            out = _profile_likelihood(args)
        elif args.command == "lr-interval":
            out = _lr_interval(args)
        elif args.command == "gaussian":
            out = _gaussian(args)
        elif args.command == "hybrid":
            out = _hybrid(args)
        elif args.command == "hybrid-plan":
            out = _hybrid_plan(args)
        elif args.command == "hybrid-fit":
            out = _hybrid_fit(args)
        elif args.command == "hybrid-check":
            out = _hybrid_check(args)
        elif args.command == "hybrid-sessions":
            out = _hybrid_sessions(args)
        else:
            pr = Problem(
                (Hypothesis(args.k01, args.k10, args.bias_flip),),
                actions=DEFAULT_ACTIONS,
                objective=Objective(args.alpha, args.energy_lambda, args.retention_weight),
            )
            if args.retention_limit is not None:
                if args.forced or args.self_audit or args.profile:
                    raise ValueError("--retention-limit cannot be combined with --forced, --self-audit or --profile")
                r = solve_retention(pr, args.retention_limit, args.horizon, args.retention_mode)
                out = {"horizon": args.horizon, "retention": dataclasses.asdict(r)}
                print(json.dumps(out, indent=2))
                return 0
            d = solve(pr, horizon=args.horizon, allow_stop=not args.forced)
            out = {"value": d.value, "first_action": d.action, "horizon": args.horizon, "forced": args.forced}
            if args.self_audit:
                if args.forced:
                    raise ValueError("--self-audit is defined for optional-stop only; omit --forced")
                from .audit import self_audit

                out["self_audit"] = self_audit(pr, args.horizon)
            if args.profile:
                from .metrics import policy_profile

                prof = policy_profile(pr, optimal_policy(pr, allow_stop=not args.forced), args.horizon)
                out["profile"] = dataclasses.asdict(prof)
    except (ValueError, ArithmeticError, OSError) as exc:
        own_range = args.command not in ("reproduce", "solve") or getattr(args, "table", None) == "gaussian"
        hint = "" if own_range else f" (horizon range 0..{MAX_HORIZON})"
        print(f"error: {exc}{hint}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
