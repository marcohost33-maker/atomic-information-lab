"""Runner for the pre-registered R41 campaign (docs/HYBRID_CONTEST_PROTOCOL.md): where two rules disagree.

R40 confirmed that the self-diagnosis rule (``discrete-N`` is ahead of ``optimal-4N`` exactly if its
effective number of components ``E_N`` is below ``9 N / 16``) beats the noise level alone where the
two disagree (H45), by an exact sign-flip test over base settings. Read again after the run, that
verdict rests on two things R40 did not test: the sign-flip test assumes cluster values symmetric
about zero, and both numbers of particles were pooled. Without the assumption (sign test) the
p-value is 0.18; for ``N`` = 32 outside the region of R38 the rule is better in three of eight base
settings. This runner

* draws 64 new base settings, all from the wide box of R40 outside the region of R38,
* measures ``E_32`` and ``E_128`` in a *pilot* campaign on its own random streams and fixes from
  them, before any score exists, on which cells the rule and the noise baseline disagree, on
  which the rule says "behind", and which lie just below the rule's threshold,
* spends all sessions of the evaluation on those cells, with new random streams, scored against
  the simulated bit in units of the Brier score, and
* tests with the exact sign test over base settings, which needs no symmetry; four tests, one
  Holm family, the two numbers of particles kept apart where rule and baseline compete.

Campaign S (short plans, exact filter) is the positive control of the scoring, as in R40; if it
fails, every verdict is VOID.

Modes
-----
(no option)          the registered run; writes docs/HYBRID_CONTEST_RESULTS.json
``--stdout``         the same, printed instead of written
``--replay-r40``     plumbing check on figures that are already public: the evaluation function of
                     this runner, fed with the random streams of R40, must reproduce stored figures
                     of docs/HYBRID_TRANSFER_RESULTS.json; prints PASS/FAIL per figure
``--structure-only`` dry run on *pilot* settings (another seed, scaled-down session counts) that
                     prints whether the output is complete and finite -- never a figure or a
                     verdict; ``--scale`` and ``--base-seed`` are accepted only in this mode
``--settings``       print the drawn base settings and the digest of the design (no filter is run)

Sessions are independent and every random stream is derived from the base seed with
``stream_seed``, so ``--jobs`` only changes the wall-clock time, never a number.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import fsum, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_blind as hb  # noqa: E402
import hybrid_transfer as ht  # noqa: E402

from atomic_information_lab.hybrid import PARTICLE_SCOPE, particle_filter, simulate_session  # noqa: E402
from atomic_information_lab.paired import (  # noqa: E402
    cluster_t_test,
    holm,
    median_interval,
    share_interval,
    sign_test,
    stream_seed,
)

SCHEMA = "ail-hybrid-contest-v1"
STATUS = "pre-registered; base settings never run before; rule, threshold and baseline of R40 unchanged"
BASE_SEED = 4120261222  # round 41, 2026-12-22; never used before this run
PILOT_SEED = 900041  # exploration and structure-only dry run; draws other base settings
RESULTS = ROOT / "docs" / "HYBRID_CONTEST_RESULTS.json"
PROTOCOL = ROOT / "docs" / "HYBRID_CONTEST_PROTOCOL.md"
R40_RESULTS = ht.RESULTS

# ---------------------------------------------------------------------------------------------
# design: 64 base settings outside the region of R38, the six noise levels of R40
# ---------------------------------------------------------------------------------------------

N_BASES = 64
LEVELS = ht.LEVELS  # 0.35, 0.7, 1.4, 2.8, 5.6, 11.2
LONG_REPEAT = ht.LONG_REPEAT  # 20 times the cycle of five readings


def draw_base(base: int, index: int) -> dict:
    """Base setting ``index``: the "outside" draw of R40 on the stream ``(base, 0, N_INSIDE + index)``."""
    return dict(ht.draw_base(base, ht.N_INSIDE + index), index=index)


def draw_bases(base: int = BASE_SEED) -> list[dict]:
    return [draw_base(base, index) for index in range(N_BASES)]


design_digest = ht.design_digest
cell_setting = ht.cell_setting
cell_name = ht.cell_name

# ---------------------------------------------------------------------------------------------
# campaign constants
# ---------------------------------------------------------------------------------------------

SESSIONS = {"P": 60, "E32": 1000, "E128": 600, "S": 500}
MINIMUM = {"P": 20, "E32": 30, "E128": 30, "S": 30}
CHUNK = {"P": 60, "E32": 125, "E128": 60, "S": 125}
CAMPAIGN = {"P": 1, "E32": 2, "E128": 3, "S": 4}  # part of every stream
FILTERS = {
    "E32": (("discrete", 32), ("optimal", 128), ("optimal", 96)),
    "E128": (("discrete", 128), ("optimal", 512)),
}
RULE_PAIR = {32: ("optimal-128", "discrete-32"), 128: ("optimal-512", "discrete-128")}  # as in R40
TIME_PAIR = ("optimal-96", "discrete-32")  # about equal run time in R40 (3 N particles); reported
PARTICLES = (32, 128)

# decision rules (docs/HYBRID_CONTEST_PROTOCOL.md), fixed before the exploration
LEVEL = hb.LEVEL  # 0.05: Holm over the four sign tests
CONTROL_LEVEL = ht.CONTROL_LEVEL  # 0.01: Holm over the tests of the positive control
BAND = (3, 8)  # the band just below the threshold: 3 N / 8 <= E_N < 9 N / 16
MIN_CLUSTERS = 8  # base settings with a non-zero value; fewer can never reach Holm's first limit
TESTS = {  # id: (role of the cells, N); a positive cluster value always means "the rule is right"
    "H48": ("contest", 32),
    "H49": ("contest", 128),
    "H50": ("behind", 32),
    "H51": ("band", 32),
}
ROLES = ("contest", "behind", "band")
FORECAST = {  # stated probabilities, set after the exploration on pilot settings (the rules were fixed before it)
    "H48": 0.95,
    "H49": 0.85,
    "H50": 0.93,
    "H51": 0.15,
}
rule_side = ht.rule_side
baseline_side = ht.baseline_side


def roles(ess: float, noise_factor: float, n: int) -> dict:
    """What the pilot value ``E_N`` makes of a cell (all rules in exact cross-multiplied form)."""
    rule, baseline = rule_side(ess, n), baseline_side(noise_factor, n)
    return {
        "rule": rule,
        "baseline": baseline,
        "contest": rule != baseline,
        "behind": rule == -1,
        "band": rule == 1 and BAND[1] * ess >= BAND[0] * n,
    }


# ---------------------------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------------------------


def pilot_session(model, plan, session_seed: int, filter_seeds) -> dict:
    """``E_N`` of both discrete filters, averaged over the readings; no score is computed."""
    s = simulate_session(model, plan, session_seed)
    return {
        str(n): hb._mean(particle_filter(model, plan, s.readings, particles=n, kind="discrete", seed=seed).ess)
        for n, seed in zip(PARTICLES, filter_seeds, strict=True)
    }


def _streams(seed: int, campaign: str, index: int, level: int, i: int, filters: int) -> tuple[int, list[int]]:
    """Stream of session ``i`` and of its filters."""
    number = CAMPAIGN[campaign]
    return (
        stream_seed(seed, number, index, level, i),
        [stream_seed(seed, number, index, level, 1000 + k, i) for k in range(filters)],
    )


def _work(job) -> tuple:
    campaign, index, level, start, stop, seed, st = job
    t0 = time.perf_counter()
    model = hb.model_of(st)
    rows = []
    for i in range(start, stop):
        if campaign == "S":
            own, seeds = _streams(seed, campaign, index, level, i, len(ht.FILTERS))
            rows.append(ht.control_session(model, st["short_plan"], ht.FILTERS, own, seeds))
            continue
        plan = st["long_cycle"] * LONG_REPEAT
        if campaign == "P":
            own, seeds = _streams(seed, campaign, index, level, i, len(PARTICLES))
            rows.append(pilot_session(model, plan, own, seeds))
        else:
            own, seeds = _streams(seed, campaign, index, level, i, len(FILTERS[campaign]))
            rows.append(ht.long_session(model, plan, FILTERS[campaign], own, seeds))
    return campaign, index, level, start, rows, time.perf_counter() - t0


def _jobs(campaign: str, cells: list[tuple[int, int]], bases: list[dict], sessions: int, seed: int) -> list[tuple]:
    by = {b["index"]: b for b in bases}
    jobs = []
    for index, level in cells:
        st = cell_setting(by[index], level)
        for start in range(0, sessions, CHUNK[campaign]):
            jobs.append((campaign, index, level, start, min(sessions, start + CHUNK[campaign]), seed, st))
    return jobs


def _run_jobs(work: list[tuple], jobs: int) -> tuple[dict, float]:
    """Rows per (campaign, base setting, level) in session order, and the CPU seconds spent."""
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_work, work, chunksize=1))
    else:
        done = [_work(job) for job in work]
    rows: dict = {}
    for campaign, index, level, _start, part, _seconds in sorted(done, key=lambda d: d[:4]):
        rows.setdefault((campaign, index, level), []).extend(part)
    return rows, fsum(d[5] for d in done)


# ---------------------------------------------------------------------------------------------
# selection from the pilot campaign, aggregation of the evaluation
# ---------------------------------------------------------------------------------------------


def select(pilot: list[dict]) -> dict:
    """Per ``N``: the cells the evaluation runs on, each with its roles (from pilot values only)."""
    out = {}
    for n in PARTICLES:
        chosen = {}
        for c in pilot:
            r = roles(c["ess"][str(n)], c["noise_factor"], n)
            if any(r[role] for role in ROLES):
                chosen[c["base"], c["level"]] = r
        out[n] = chosen
    return out


def control_cells(bases: list[dict]) -> list[tuple[int, int]]:
    """One level per base setting, running through the levels: the cells of the positive control."""
    return [(b["index"], b["index"] % len(LEVELS)) for b in bases]


def aggregate_e(rows: list[dict], n: int) -> dict:
    """Per filter: Brier score, ``E``, run time; per pair: sampled minus discrete (positive: discrete ahead)."""
    campaign = f"E{n}"
    labels = [hb._label(c) for c in FILTERS[campaign]]
    out = {
        "sessions": len(rows),
        "cells": {
            c: {
                "brier": hb._mean([r[c]["brier"] for r in rows]),
                "ess": hb._mean([r[c]["ess"] for r in rows]),
                "seconds_per_session": hb._mean([r[c]["seconds"] for r in rows]),
            }
            for c in labels
        },
    }
    pairs = {"rule": RULE_PAIR[n], **({"time": TIME_PAIR} if n == 32 else {})}
    out["pairs"] = {}
    for name, (a, b) in pairs.items():
        test = hb._paired([r[a]["brier"] for r in rows], [r[b]["brier"] for r in rows])
        out["pairs"][name] = {**test, "z": ht._z(test)}
    return out


# ---------------------------------------------------------------------------------------------
# decision rules
# ---------------------------------------------------------------------------------------------


def control(s_cells: list[dict]) -> dict:
    """Positive control: per cell and pair, and per pair pooled, does ``y - t`` have mean zero?"""
    tests = {}
    for pair in ht.PAIRS:
        for c in s_cells:
            tests[f"{c['name']}/{pair}"] = ht._pool([c[pair]["y_minus_t"]])
        tests[f"all/{pair}"] = ht._pool([c[pair]["y_minus_t"] for c in s_cells])
    names = list(tests)
    rejected = holm([tests[k]["p_value"] for k in names], CONTROL_LEVEL)
    for name, r in zip(names, rejected, strict=True):
        tests[name]["holm_rejected"] = r
    return {
        "pass": not any(rejected),
        "level": CONTROL_LEVEL,
        "tests": tests,
        "largest_abs_z": max(abs(t["z"]) for t in tests.values()),
    }


def cluster_values(e_cells: list[dict], keep, pair: str = "rule") -> dict:
    """Per base setting: mean of ``rule side * Brier difference`` over its cells with ``keep(cell)``."""
    groups: dict = {}
    for c in e_cells:
        if keep(c):
            groups.setdefault(c["base"], []).append(c["roles"]["rule"] * c["pairs"][pair]["difference"])
    return {f"s{b:02d}": hb._mean(v) for b, v in sorted(groups.items())}


def cluster_test(values: list[float]) -> dict:
    """Exact sign test over base settings; next to it the share, the median, the mean and the t-test."""
    s = sign_test(values, [0.0] * len(values)) if values else None
    k = s.positive + s.negative if s else 0
    out = {
        "clusters": len(values),
        "positive": s.positive if s else 0,
        "negative": s.negative if s else 0,
        "p_value": s.p_value if s else 1.0,
    }
    share = share_interval(s.positive, k) if k else None
    out["share"] = {"value": share.share, "low": share.low, "high": share.high} if share else None
    m = median_interval(values) if len(values) >= 6 else None
    out["median"] = {"value": m.median, "low": m.low, "high": m.high, "coverage": m.coverage} if m else None
    t = cluster_t_test(values) if len(values) >= 2 else None
    out["mean"] = hb._mean(values) if values else None
    out["t_test"] = {"t": t.t, "df": t.df, "p_value": t.p_value} if t and isfinite(t.t) else None
    return out


def role_values(e_cells: list[dict], role: str, n: int, pair: str = "rule") -> dict:
    return cluster_values([c for c in e_cells if c["n"] == n], lambda c: c["roles"][role], pair)


def decide(e_cells: list[dict], s_cells: list[dict]) -> dict:
    """The four verdicts from the aggregated figures (rules of docs/HYBRID_CONTEST_PROTOCOL.md)."""
    gate = control(s_cells)
    values = {hid: role_values(e_cells, role, n) for hid, (role, n) in TESTS.items()}
    tests = {hid: cluster_test(list(v.values())) for hid, v in values.items()}
    rejected = holm([t["p_value"] for t in tests.values()], LEVEL)
    predictions = {}
    for (hid, t), r in zip(tests.items(), rejected, strict=True):
        role, n = TESTS[hid]
        enough = t["positive"] + t["negative"] >= MIN_CLUSTERS
        ok = r and enough and t["positive"] > t["negative"]
        p = {
            "verdict": hb._verdict(ok),
            "role": role,
            "particles": n,
            **t,
            "holm_rejected": r,
            "rejected_against_the_rule": r and enough and t["negative"] > t["positive"],
            "required_clusters": MIN_CLUSTERS,
            "stated_probability": FORECAST[hid],
            "values": values[hid],
        }
        if not gate["pass"]:
            p["verdict_without_control"], p["verdict"] = p["verdict"], "VOID"
        predictions[hid] = p
    return {"control": gate, "predictions": predictions}


SLICES = (  # reported: (name, lower, upper) limits on E_N / N; from 3/8 on every cell of the design is evaluated
    ("3/8 to 1/2", 0.375, 0.5),
    ("1/2 to 9/16", 0.5, 0.5625),
    ("9/16 to 3/4", 0.5625, 0.75),
    ("from 3/4", 0.75, 4.0),
)


def describe(e_cells: list[dict], pilot: list[dict]) -> dict:
    """Figures reported without a prediction (no verdict depends on them)."""
    out: dict = {"roles_not_tested": {}, "slices": {}, "value": {}, "pilot_against_evaluation": {}}
    for role in ROLES:
        for n in PARTICLES:
            if (role, n) not in TESTS.values():
                out["roles_not_tested"][f"{role}/{n}"] = cluster_test(list(role_values(e_cells, role, n).values()))
    out["equal_run_time"] = {
        role: cluster_test(list(role_values(e_cells, role, 32, "time").values())) for role in ROLES
    }
    grid = len(pilot)
    for n in PARTICLES:
        cells = [c for c in e_cells if c["n"] == n]
        for name, low, high in SLICES:
            rows = [c for c in cells if low <= c["pilot_ess"] / n < high]
            v: dict = {}
            for c in rows:
                v.setdefault(c["base"], []).append(c["pairs"]["rule"]["difference"])
            means = [hb._mean(x) for x in v.values()]
            out["slices"][f"{n}/{name}"] = {
                "cells": len(rows),
                "clusters": len(means),
                "discrete_ahead": sum(m > 0.0 for m in means),
                "mean_difference": hb._mean(means) if means else None,
            }
        contest = [c for c in cells if c["roles"]["contest"]]
        gain = [c["roles"]["rule"] * c["pairs"]["rule"]["difference"] for c in contest]
        relative = [g / c["cells"][f"discrete-{n}"]["brier"] for g, c in zip(gain, contest, strict=True)]
        out["value"][str(n)] = {  # what choosing by the rule instead of by the noise level is worth
            "contest_cells": len(contest),
            "grid_cells": grid,
            "mean_gain_per_contest_cell": hb._mean(gain) if gain else None,
            "mean_relative_gain_per_contest_cell": hb._mean(relative) if gain else None,
            "mean_gain_per_grid_cell": fsum(gain) / grid,
        }
        ess = [(c["pilot_ess"], c["cells"][f"discrete-{n}"]["ess"]) for c in cells]
        out["pilot_against_evaluation"][str(n)] = {
            "cells": len(cells),
            "rule_side_changes": sum(rule_side(a, n) != rule_side(b, n) for a, b in ess),
            "largest_relative_difference": max((abs(b / a - 1.0) for a, b in ess), default=None),
        }
    seconds: dict = {}
    for c in e_cells:
        for label, x in c["cells"].items():
            seconds.setdefault(label, []).append(x["seconds_per_session"])
    out["seconds_per_session"] = {label: hb._mean(v) for label, v in seconds.items()}
    return out


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _counts(scale: float) -> dict:
    return {key: max(MINIMUM[key], round(n * scale)) for key, n in SESSIONS.items()}


def _head(index: int, level: int) -> dict:
    return {"name": cell_name(index, level), "base": index, "level": level, "noise_factor": LEVELS[level]}


def run_pilot(bases: list[dict], sessions: int, seed: int, jobs: int = 1) -> tuple[list[dict], float]:
    """``E_32`` and ``E_128`` of every cell of the design; no score."""
    # the costly levels (high noise) first
    grid = [(b["index"], level) for level in reversed(range(len(LEVELS))) for b in bases]
    rows, seconds = _run_jobs(_jobs("P", grid, bases, sessions, seed), jobs)
    cells = []
    for index, level in sorted(grid):
        r = rows["P", index, level]
        ess = {str(n): hb._mean([x[str(n)] for x in r]) for n in PARTICLES}
        cells.append({**_head(index, level), "sessions": len(r), "ess": ess})
    return cells, seconds


def run_design(bases: list[dict], counts: dict, seed: int, jobs: int = 1) -> dict:
    """Pilot, selection, evaluation of the selected cells, positive control."""
    pilot, seconds_p = run_pilot(bases, counts["P"], seed, jobs)
    chosen = select(pilot)
    pilot_ess = {(c["base"], c["level"]): c["ess"] for c in pilot}
    work = []
    for n in PARTICLES:
        cells = sorted(chosen[n], key=lambda k: (-k[1], k[0]))
        work += _jobs(f"E{n}", cells, bases, counts[f"E{n}"], seed)
    rows, seconds_e = _run_jobs(work, jobs)
    e_cells = []
    for n in PARTICLES:
        for index, level in sorted(chosen[n]):
            e_cells.append(
                {
                    **_head(index, level),
                    "n": n,
                    "pilot_ess": pilot_ess[index, level][str(n)],
                    "roles": chosen[n][index, level],
                    **aggregate_e(rows[f"E{n}", index, level], n),
                }
            )
    s_grid = control_cells(bases)
    rows, seconds_s = _run_jobs(_jobs("S", s_grid, bases, counts["S"], seed), jobs)
    s_cells = [{**_head(i, lv), **ht.aggregate_s(rows["S", i, lv])} for i, lv in s_grid]
    return {
        "pilot": pilot,
        "E": e_cells,
        "S": s_cells,
        "seconds": {"P": seconds_p, "E": seconds_e, "S": seconds_s},
    }


def run(scale: float = 1.0, jobs: int = 1, base: int = BASE_SEED) -> dict:
    counts = _counts(scale)
    bases = draw_bases(base)
    d = run_design(bases, counts, base, jobs)
    decision = decide(d["E"], d["S"])
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "scope": PARTICLE_SCOPE,
        "setting": {
            "base_seed": base,
            "scale": scale,
            "sessions": counts,
            "levels": list(LEVELS),
            "bases": bases,
            "design_digest": design_digest(bases),
            "readings": {"short": ht.SHORT_READINGS, "long": ht.CYCLE_READINGS * LONG_REPEAT},
            "filters": {key: [hb._label(c) for c in value] for key, value in FILTERS.items()},
            "level": LEVEL,
            "control_level": CONTROL_LEVEL,
        },
        "provenance": {
            "git_head": hb._git("rev-parse", "HEAD"),
            "dirty": bool(hb._git("status", "--porcelain", "--untracked-files=no")),
            "sha256_protocol": hb._sha(PROTOCOL) if PROTOCOL.exists() else "missing",
            "sha256_runner": hb._sha(Path(__file__)),
            "sha256_r38_runner": hb._sha(Path(hb.__file__)),
            "sha256_r40_runner": hb._sha(Path(ht.__file__)),
            "sha256_hybrid": hb._sha(module_dir / "hybrid.py"),
            "sha256_paired": hb._sha(module_dir / "paired.py"),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "control": decision["control"],
        "predictions": decision["predictions"],
        "forecast": ht.forecast_score(decision["predictions"]),
        "reported": describe(d["E"], d["pilot"]),
        "campaigns": {"P": {"cells": d["pilot"]}, "E": {"cells": d["E"]}, "S": {"cells": d["S"]}},
        "cpu_seconds_machine_dependent": d["seconds"],
    }


# ---------------------------------------------------------------------------------------------
# plumbing checks that show no new figure
# ---------------------------------------------------------------------------------------------


def structure_report(out: dict) -> dict:
    """What may be seen of a dry run: completeness and finiteness, no figure and no verdict."""
    numbers = [v for _p, v in hb._leaves(out) if isinstance(v, float)]
    verdicts = [p.get("verdict") for p in out["predictions"].values()]
    return {
        "schema": out["schema"],
        "base_seed": out["setting"]["base_seed"],
        "sessions": out["setting"]["sessions"],
        "bases": len(out["setting"]["bases"]),
        "levels": len(out["setting"]["levels"]),
        "predictions": sorted(out["predictions"], key=lambda k: int(k[1:])),
        "every_prediction_has_a_verdict": all(v in ("CONFIRMED", "REFUTED", "VOID") for v in verdicts),
        "numbers": len(numbers),
        "non_finite_numbers": sum(not isfinite(v) for v in numbers),
        "campaign_cells": {key: len(value["cells"]) for key, value in out["campaigns"].items()},
        "contributing_base_settings": {hid: p["clusters"] for hid, p in out["predictions"].items()},
        "cpu_seconds_machine_dependent": out["cpu_seconds_machine_dependent"],
    }


R40_REPLAY = (12, 3)  # (base setting, level) of R40: s12/x2.8, the cell decided "ahead" against the rule
R40_REPLAYED = (("discrete", 32, 0), ("optimal", 128, 2))  # filters with their position in the R40 streams


def _replay(job) -> list:
    st, start, stop = job
    index, level = R40_REPLAY
    seed = ht.BASE_SEED
    model, plan = hb.model_of(st), st["long_cycle"] * LONG_REPEAT
    filters = tuple(f[:2] for f in R40_REPLAYED)
    rows = []
    for i in range(start, stop):
        seeds = [stream_seed(seed, 1, index, level, 1000 + k, i) for _kind, _n, k in R40_REPLAYED]
        rows.append(ht.long_session(model, plan, filters, stream_seed(seed, 1, index, level, i), seeds))
    return rows


def replay_r40(jobs: int = 1) -> list[tuple[str, float, float]]:
    """(figure, stored, recomputed) for one cell of campaign L of R40, by the functions this run uses."""
    index, level = R40_REPLAY
    stored = json.loads(R40_RESULTS.read_text(encoding="utf-8"))
    cell = next(c for c in stored["campaigns"]["L"]["cells"] if (c["base"], c["level"]) == R40_REPLAY)
    base = next(b for b in stored["setting"]["bases"] if b["index"] == index)
    sessions = stored["setting"]["sessions"]["L"]
    step = max(1, sessions // max(1, jobs))
    work = [(cell_setting(base, level), a, min(sessions, a + step)) for a in range(0, sessions, step)]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = [r for part in pool.map(_replay, work) for r in part]
    else:
        rows = [r for job in work for r in _replay(job)]
    a, b = RULE_PAIR[32]
    test = hb._paired([r[a]["brier"] for r in rows], [r[b]["brier"] for r in rows])
    name = f"L/{cell_name(index, level)}"
    return [
        (f"{name}/{a}/brier", cell["cells"][a]["brier"], hb._mean([r[a]["brier"] for r in rows])),
        (f"{name}/{b}/brier", cell["cells"][b]["brier"], hb._mean([r[b]["brier"] for r in rows])),
        (f"{name}/{b}/ess", cell["cells"][b]["ess"], hb._mean([r[b]["ess"] for r in rows])),
        (f"{name}/difference", cell["pairs"]["32"]["brier"]["difference"], test["difference"]),
        (f"{name}/std_error", cell["pairs"]["32"]["brier"]["std_error"], test["std_error"]),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="work units to run in parallel (does not change any number)")
    ap.add_argument("--replay-r40", action="store_true")
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--settings", action="store_true")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--base-seed", type=int, default=None)
    args = ap.parse_args(argv)
    if not args.structure_only and (args.scale is not None or args.base_seed is not None):
        ap.error("--scale and --base-seed are accepted only together with --structure-only")
    if sum((args.replay_r40, args.structure_only, args.settings)) > 1:
        ap.error("--replay-r40, --structure-only and --settings are exclusive")
    if args.settings:
        bases = draw_bases()
        design = {"levels": list(LEVELS), "bases": bases, "design_digest": design_digest(bases)}
        sys.stdout.write(json.dumps(design, indent=1) + "\n")
        return 0
    if args.replay_r40:
        ok = True
        for figure, stored, recomputed in replay_r40(args.jobs):
            good = hb.same(stored, recomputed)
            ok = ok and good
            print(f"{'PASS' if good else 'FAIL'}  {figure}  stored={stored!r}  recomputed={recomputed!r}")
        return 0 if ok else 1
    if args.structure_only:
        base = PILOT_SEED if args.base_seed is None else args.base_seed
        if base == BASE_SEED:
            ap.error("the registered seed is not available for a dry run")
        out = run(0.05 if args.scale is None else args.scale, args.jobs, base)
        sys.stdout.write(json.dumps(structure_report(out), indent=1) + "\n")
        return 0
    out = json.dumps(run(1.0, args.jobs, BASE_SEED), indent=1) + "\n"
    if args.stdout:
        sys.stdout.write(out)
    else:
        RESULTS.write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
