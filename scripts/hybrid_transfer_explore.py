"""Exploration before the registration of R40 (docs/HYBRID_TRANSFER_PROTOCOL.md): pilot settings only.

Runs the draft runner of R40 (``scripts/hybrid_transfer.py``) unchanged on twelve *pilot* base
settings -- drawn by the same rule from ``PILOT_SEED``, never from the registered seed -- with
fewer sessions, and writes docs/HYBRID_TRANSFER_EXPLORATION.json. The rules and thresholds of R40
are fixed in the draft before this script is run; the exploration may only inform the stated
probabilities and the session counts.

Besides the verdicts on the pilot settings at the pilot session counts, the output holds a
*projection* to the registered session count of campaign L: every paired Brier difference is
redrawn from its predictive distribution for a fresh estimate with the registered number of
sessions -- normal, centred on the pilot estimate, with variance ``se_pilot**2 + se_reg**2``
(a flat prior on the cell's mean; ``se_reg = se_pilot * sqrt(pilot / registered sessions)``) --
and the decision rules are applied to each of ``REPLICATES`` redrawn grids. The share of
replicates in which a prediction is confirmed is a pilot-based guide to its probability, not the
probability itself: it treats the pairs of a cell as independent, keeps the effective numbers of
components at their pilot values and knows nothing of how the registered base settings differ.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_blind as hb  # noqa: E402
import hybrid_transfer as ht  # noqa: E402

from atomic_information_lab.hybrid import _normal  # noqa: E402
from atomic_information_lab.paired import stream_seed  # noqa: E402

SCHEMA = "ail-hybrid-transfer-exploration-v1"
STATUS = "exploratory; pilot base settings only (never the registered ones); rules fixed before it ran"
SEED = ht.PILOT_SEED
COUNTS = {"L": 250, "S": 125}
REPLICATES = 1000
PROJECTION_SEED = 900140
OUT = ROOT / "docs" / "HYBRID_TRANSFER_EXPLORATION.json"


def _redrawn(l_cells: list[dict], rng: random.Random, registered: int) -> list[dict]:
    """A copy of the L cells with every paired Brier difference redrawn for ``registered`` sessions."""
    out = []
    for c in l_cells:
        pairs = {}
        for name, p in c["pairs"].items():
            t = p["brier"]
            se_pilot = t["std_error"]
            se_reg = se_pilot * sqrt(c["sessions"] / registered)
            diff = t["difference"] + sqrt(se_pilot**2 + se_reg**2) * _normal(rng)
            z = diff / se_reg if se_reg > 0.0 else 0.0
            pairs[name] = {"brier": {"difference": diff, "std_error": se_reg, "z": z, "p_value": ht._two_sided(z)}}
        out.append({**c, "pairs": pairs})
    return out


CHUNK = 100  # replicates per work unit; every unit has its own stream


def _project_chunk(job) -> tuple[dict, dict]:
    l_cells, s_cells, chunk, replicates = job
    rng = random.Random(stream_seed(PROJECTION_SEED, chunk))
    registered = ht.SESSIONS["L"]
    hits = dict.fromkeys(ht.FORECAST, 0)
    clusters = {hid: [] for hid in ht.CLUSTER_TESTS}
    for _ in range(replicates):
        decision = ht.decide(_redrawn(l_cells, rng, registered), s_cells)
        for hid, p in decision["predictions"].items():
            hits[hid] += p.get("verdict_without_control", p["verdict"]) == "CONFIRMED"
            if hid in clusters:
                clusters[hid].append(p["clusters"])
    return hits, clusters


def project(l_cells: list[dict], s_cells: list[dict], replicates: int = REPLICATES, jobs: int = 1) -> dict:
    """Share of redrawn grids in which each prediction is confirmed (the control is not redrawn)."""
    starts = range(0, replicates, CHUNK)
    work = [(l_cells, s_cells, k, min(CHUNK, replicates - start)) for k, start in enumerate(starts)]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_project_chunk, work, chunksize=1))
    else:
        done = [_project_chunk(job) for job in work]
    hits = {hid: sum(h[hid] for h, _c in done) for hid in ht.FORECAST}
    clusters = {hid: sorted({n for _h, c in done for n in c[hid]}) for hid in ht.CLUSTER_TESTS}
    return {
        "replicates": replicates,
        "registered_sessions_l": ht.SESSIONS["L"],
        "confirmed_share": {hid: n / replicates for hid, n in hits.items()},
        "contributing_clusters": clusters,
    }


def explore(jobs: int = 1, replicates: int = REPLICATES) -> dict:
    bases = ht.draw_bases(SEED)
    l_cells, s_cells, seconds = ht.run_design(bases, COUNTS, SEED, jobs)
    decision = ht.decide(l_cells, s_cells)
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "setting": {
            "seed": SEED,
            "sessions": COUNTS,
            "registered_sessions": ht.SESSIONS,
            "levels": list(ht.LEVELS),
            "bases": bases,
            "design_digest": ht.design_digest(bases),
            "projection_seed": PROJECTION_SEED,
        },
        "provenance": {
            "git_head": hb._git("rev-parse", "HEAD"),
            "dirty": bool(hb._git("status", "--porcelain", "--untracked-files=no")),
            "sha256_runner": hb._sha(ROOT / "scripts" / "hybrid_transfer.py"),
            "sha256_explore": hb._sha(Path(__file__)),
            "sha256_hybrid": hb._sha(module_dir / "hybrid.py"),
            "sha256_paired": hb._sha(module_dir / "paired.py"),
        },
        "pilot": {
            "control": decision["control"],
            "predictions": decision["predictions"],
            "clusters": decision["clusters"],
            "reported": ht.describe(decision, l_cells, s_cells, bases),
        },
        "projection": project(l_cells, s_cells, replicates, jobs),
        "diagnostic": decision["cells"],
        "campaigns": {"L": {"cells": l_cells}, "S": {"cells": s_cells}},
        "cpu_seconds_machine_dependent": seconds,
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
