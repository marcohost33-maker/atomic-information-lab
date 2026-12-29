"""Supplement to R45, written after its verdicts were known: few readings, and the whole run once more.

**Few readings.** R45 measured the check on 24 sessions of 100 readings. Here right laboratories only, with 80 to 800
readings: how often do the quick and the simulated check reject them at 0.05? The base settings are drawn with a seed
of their own, by the rule of R45. The quick check on these laboratories had been looked at before the registration (the
protocol quotes the counts); the simulated one is new. No registered prediction is tested.

**The run once more.** The registered module took the slopes of the score tests from difference quotients, and three
errors came to light after the run (protocol, *Corrected after the run*). The module now carries the derivative along.
All 640 cells are checked again with the same readings and the same streams, and the rules of the protocol are applied
to the result. What the change cannot touch is taken from the registered file: the estimates (compared here), the test
that knows the error, the costs. The registered verdicts are those of ``docs/HYBRID_CHECK_RESULTS.json``, whatever
comes out here.

Usage::

    python scripts/hybrid_check_supplement.py --journal /outside/the/repo/supplement.journal --jobs 4

writes ``docs/HYBRID_CHECK_SUPPLEMENT.json``; about 85 minutes on four cores.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import hybrid_check_campaign as cc  # noqa: E402
from run_journal import run_journalled, write_atomic  # noqa: E402

from atomic_information_lab import share_interval, simulate_session  # noqa: E402

RESULTS = ROOT / "docs" / "HYBRID_CHECK_SUPPLEMENT.json"
SEED = 900052
LABORATORIES = 200
REPLICATES = 19
SIZES = ((4, 4, True), (8, 4, True), (24, 4, True), (8, 20, False))  # sessions, cycles of five readings, simulated too
FILES = (
    "scripts/hybrid_check_supplement.py",
    "scripts/hybrid_check_campaign.py",
    "src/atomic_information_lab/hybrid.py",
    "src/atomic_information_lab/hybrid_fit.py",
    "src/atomic_information_lab/hybrid_check.py",
)


def _work(job) -> dict:
    return _again(*job[1:]) if job[0] == "again" else _few(*job)


def _again(index: int, level: int, kind: str, st: dict) -> dict:
    """One cell of R45 with the present module: every field the slopes of the score tests can change."""
    model, plan, seed = cc.hb.model_of(st), tuple(st["long_cycle"]) * cc.hc.LONG_REPEAT, cc.BASE_SEED
    where, own = (index, level, cc.KINDS.index(kind)), range(cc.SESSIONS)
    data = [(plan, cc.readings(model, plan, kind, i, cc.stream_seed(seed, cc.STREAM["data"], *where, i))) for i in own]
    guess, stream = cc.fc.guess_of(model), cc.stream_seed(seed, cc.STREAM["check"], *where)
    c = cc.ck.check_hybrid(guess, data, replicates=cc.REPLICATES, seed=stream)
    out = {
        "base": index,
        "level": level,
        "kind": kind,
        "values": c.values,
        "measures": {d.name: {"nominal": d.nominal, "where": d.where} for d in c.departures},
        "score_tests": c.score_tests,
        "simulated": list(c.simulated),
        "p_simulated": c.p_value,
        "p_quick": cc.quick([d.nominal for d in c.departures]),
    }
    if kind == "right":
        stream = cc.stream_seed(seed, cc.STREAM["known"], *where)
        known = [
            (plan, simulate_session(model, plan, cc.stream_seed(seed, cc.STREAM["known"], *where, i)).readings)
            for i in range(cc.KNOWN_SESSIONS)
        ]
        out["p_known"] = cc.ck.check_hybrid(model, known, (), replicates=cc.REPLICATES, seed=stream).p_value
        loud = cc.with_noise(model, cc.GROSS)
        gross = [
            (plan, simulate_session(loud, plan, cc.stream_seed(seed, cc.STREAM["control"], *where, i)).readings)
            for i in own
        ]
        out["p_gross"] = cc.ck.check_hybrid(guess, gross).p_value
    return out


def once_more(cells: list[dict], registered: list[dict]) -> dict:
    """The verdicts from the new cells, and how far they are from the registered ones."""
    merged = [{**old, **new} for old, new in zip(registered, cells, strict=True)]
    pairs = list(zip(cells, registered, strict=True))
    moved = {n: [abs(c["score_tests"][n] - o["score_tests"][n]) for c, o in pairs] for n in cells[0]["score_tests"]}
    return {
        **cc.decide(merged),
        "values_moved": max(abs(c["values"][n] - v) / max(v, 1e-6) for c, o in pairs for n, v in o["values"].items()),
        "score_tests_moved": {n: {"largest": max(v), "median": median(v)} for n, v in moved.items()},
        "changed": {
            check: [
                {"base": c["base"], "level": c["level"], "kind": c["kind"], "was": o[check], "is": c[check]}
                for c, o in pairs
                if (c[check] <= cc.ALPHA) != (o[check] <= cc.ALPHA)
            ]
            for check in ("p_quick", "p_simulated")
        },
    }


def _few(sessions: int, cycles: int, simulated: bool, i: int) -> dict:
    base = cc.hc.draw_bases(SEED)[i % 64]
    model = cc.hb.model_of(cc.hc.cell_setting(base, cc.LEVELS[i % len(cc.LEVELS)]))
    plan = tuple(base["long_cycle"]) * cycles
    streams = [cc.stream_seed(SEED, sessions, cycles, i, s) for s in range(sessions)]
    data = [(plan, simulate_session(model, plan, seed).readings) for seed in streams]
    own = cc.stream_seed(SEED, sessions, cycles, i, sessions)
    check = cc.ck.check_hybrid(cc.fc.guess_of(model), data, replicates=REPLICATES if simulated else 0, seed=own)
    nominal = {d.name: d.nominal for d in check.departures}
    return {
        "sessions": sessions,
        "readings": sessions * len(plan),
        "laboratory": i,
        "nominal": nominal,
        "p_quick": cc.quick(list(nominal.values())),
        "p_simulated": check.p_value if simulated else None,
        "at_edge": list(check.at_edge),
    }


def summary(cells: list[dict]) -> list[dict]:
    out = []
    for sessions, cycles, simulated in SIZES:
        rows = [c for c in cells if (c["sessions"], c["readings"]) == (sessions, sessions * 5 * cycles)]

        def share(hits: int, n: int = len(rows)) -> dict:
            return asdict(share_interval(hits, n))

        out.append(
            {
                "sessions": sessions,
                "readings": sessions * 5 * cycles,
                "quick": share(sum(c["p_quick"] <= cc.ALPHA for c in rows)),
                "simulated": share(sum(c["p_simulated"] <= cc.ALPHA for c in rows)) if simulated else None,
                "score_tests_alone": share(sum(c["nominal"]["assumption"] <= cc.ALPHA for c in rows)),
            }
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--journal", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    sha = {name: cc.hb._sha(ROOT / name) for name in (*FILES, "docs/HYBRID_CHECK_RESULTS.json")}
    registered = json.loads(cc.RESULTS.read_text(encoding="utf-8"))
    few = [[*size, i] for size in SIZES for i in range(LABORATORIES)]
    bases = {b["index"]: b for b in registered["setting"]["bases"]}
    settings = [(c["base"], c["level"], c["kind"]) for c in registered["cells"]]
    again = [["again", b, level, kind, cc.hc.cell_setting(bases[b], level)] for b, level, kind in settings]
    work = few + again
    done = run_journalled(_work, work, args.journal, {"campaign": "r45-supplement", "sha256": sha}, args.jobs)
    out = {
        "schema": "ail-hybrid-check-supplement-v1",
        "status": "post hoc; the registered verdicts stand, no verdict is made or changed here",
        "setting": {
            "seed": SEED,
            "laboratories": LABORATORIES,
            "replicates": REPLICATES,
            "sizes": [list(s) for s in SIZES],
            "levels": list(cc.LEVELS),
        },
        "sha256": sha,
        "summary": summary(done[: len(few)]),
        "cells": done[: len(few)],
        "once_more": {**once_more(done[len(few) :], registered["cells"]), "cells": done[len(few) :]},
    }
    write_atomic(RESULTS, json.dumps(out, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
