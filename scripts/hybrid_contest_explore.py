"""Exploration before the registration of R41 (docs/HYBRID_CONTEST_PROTOCOL.md): pilot settings only.

Runs the draft runner of R41 (``scripts/hybrid_contest.py``) unchanged on 64 *pilot* base settings
-- drawn by the same rule from ``PILOT_SEED``, never from the registered seed -- with a quarter of
the sessions, and writes docs/HYBRID_CONTEST_EXPLORATION.json. The rules are fixed in the draft
before this script is run; the exploration may only inform the stated probabilities and the
session counts.

The output also holds a *projection* to the registered session counts: every paired Brier
difference is redrawn from its predictive distribution for a fresh estimate -- normal, centred on
the pilot estimate, variance ``se_pilot**2 + se_reg**2`` with ``se_reg = se_pilot * sqrt(pilot /
registered sessions)`` -- and the 64 base settings are drawn again with replacement, because the
registered ones are other draws from the same box. The share of replicates that confirm a
prediction is a guide to its probability, not the probability itself: the predictive variance is
wider than the spread of the true differences, which pulls shares of signs towards one half.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_blind as hb  # noqa: E402
import hybrid_contest as hc  # noqa: E402

from atomic_information_lab.hybrid import _normal  # noqa: E402
from atomic_information_lab.paired import holm, stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-contest-exploration-v1"
STATUS = "exploratory; pilot base settings only (never the registered ones); rules fixed before it ran"
SEED = hc.PILOT_SEED
COUNTS = {"P": 30, "E32": 250, "E128": 150, "S": 125}
REPLICATES = 1000
PROJECTION_SEED = 900141
OUT = ROOT / "docs" / "HYBRID_CONTEST_EXPLORATION.json"


def project(e_cells: list[dict], replicates: int = REPLICATES) -> dict:
    """Share of redrawn data sets in which each test is rejected for, or against, the rule."""
    rng = random.Random(stream_seed(PROJECTION_SEED, 0))
    cells: dict = {hid: {} for hid in hc.TESTS}
    for hid, (role, n) in hc.TESTS.items():
        for c in e_cells:
            if c["n"] == n and c["roles"][role]:
                t = c["pairs"]["rule"]
                spread = t["std_error"] * sqrt(1.0 + c["sessions"] / hc.SESSIONS[f"E{n}"])
                cells[hid].setdefault(c["base"], []).append((c["roles"]["rule"] * t["difference"], spread))
    hits = {hid: [0, 0] for hid in hc.TESTS}
    clusters = {hid: [] for hid in hc.TESTS}
    for _ in range(replicates):
        drawn = [int(rng.random() * hc.N_BASES) for _ in range(hc.N_BASES)]
        tests = {}
        for hid, by in cells.items():
            values = [hb._mean([m + s * _normal(rng) for m, s in by[b]]) for b in drawn if b in by]
            tests[hid] = hc.cluster_test(values)
            clusters[hid].append(len(values))
        for (hid, t), r in zip(tests.items(), holm([t["p_value"] for t in tests.values()], hc.LEVEL), strict=True):
            if r and t["clusters"] >= hc.MIN_CLUSTERS:
                hits[hid][t["positive"] < t["negative"]] += 1
    return {
        "replicates": replicates,
        "registered_sessions": hc.SESSIONS,
        "confirmed_share": {hid: h[0] / replicates for hid, h in hits.items()},
        "rejected_against_the_rule_share": {hid: h[1] / replicates for hid, h in hits.items()},
        "contributing_clusters": {hid: [min(k), max(k)] for hid, k in clusters.items()},
    }


def explore(jobs: int = 1, replicates: int = REPLICATES) -> dict:
    bases = hc.draw_bases(SEED)
    d = hc.run_design(bases, COUNTS, SEED, jobs)
    decision = hc.decide(d["E"], d["S"])
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "setting": {
            "seed": SEED,
            "sessions": COUNTS,
            "registered_sessions": hc.SESSIONS,
            "levels": list(hc.LEVELS),
            "bases": bases,
            "design_digest": hc.design_digest(bases),
            "projection_seed": PROJECTION_SEED,
        },
        "provenance": {
            "git_head": hb._git("rev-parse", "HEAD"),
            "dirty": bool(hb._git("status", "--porcelain", "--untracked-files=no")),
            "sha256_runner": hb._sha(ROOT / "scripts" / "hybrid_contest.py"),
            "sha256_explore": hb._sha(Path(__file__)),
            "sha256_hybrid": hb._sha(module_dir / "hybrid.py"),
            "sha256_paired": hb._sha(module_dir / "paired.py"),
        },
        "pilot": {
            "control": decision["control"],
            "predictions": decision["predictions"],
            "reported": hc.describe(d["E"], d["pilot"]),
        },
        "projection": project(d["E"], replicates),
        "campaigns": {"P": {"cells": d["pilot"]}, "E": {"cells": d["E"]}, "S": {"cells": d["S"]}},
        "cpu_seconds_machine_dependent": d["seconds"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1, help="work units to run in parallel (does not change any number)")
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args(argv)
    out = json.dumps(explore(args.jobs), indent=1) + "\n"
    if args.stdout:
        sys.stdout.write(out)
    else:
        OUT.write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
