"""Supplement to R42, post hoc: the largest particle filters of the earlier rounds against the merged filter.

R42 compares the deterministic filters with ``discrete-128`` and ``optimal-512``, the largest filters of R40 and R41,
and its protocol calls them "the two best sampled filters of R37 to R41". That is wrong: R37 also ran ``discrete-256``,
R37 to R39 used ``discrete-1024`` as their reference, and R38 and R39 checked it with ``discrete-4096`` and
``optimal-4096``. This script closes the gap on the 64 base settings of R42, at all six noise levels, with one new
session of 100 readings per cell (random streams of their own). It was written after the verdicts of R42 were known,
tests no registered prediction and changes no verdict.

Usage::

    python scripts/hybrid_merge_supplement.py --journal /outside/the/repo/supplement.journal --jobs 4

writes ``docs/HYBRID_MERGE_SUPPLEMENT.json``. The distances are mean squared differences to ``merged_filter`` with
width 1/16, as in R42; that reference is itself about 5e-20 away from the point-mass filter, so smaller distances mean
nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import fsum, log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import hybrid_merge_campaign as hm  # noqa: E402
from run_journal import run_journalled, write_atomic  # noqa: E402

from atomic_information_lab import merged_filter, particle_filter, simulate_session  # noqa: E402
from atomic_information_lab.paired import median_interval, sign_test  # noqa: E402

RESULTS = ROOT / "docs" / "HYBRID_MERGE_SUPPLEMENT.json"
CAMPAIGN = 5  # part of every stream; R42 uses 1 to 4
LARGE = (("discrete", 256), ("discrete", 1024), ("discrete", 4096), ("optimal", 4096))
WIDTHS = (1.0, 0.5)
FILES = (
    "scripts/hybrid_merge_supplement.py",
    "scripts/hybrid_merge_campaign.py",
    "src/atomic_information_lab/hybrid.py",
)


def _work(job) -> dict:
    index, level, seed, st = job
    model, plan = hm.hb.model_of(st), st["long_cycle"] * hm.hc.LONG_REPEAT
    readings = simulate_session(model, plan, hm.stream_seed(seed, CAMPAIGN, index, level, 0)).readings
    reference = merged_filter(model, plan, readings, width=hm.REFERENCE_WIDTH)
    scores = {}
    for k, (kind, n) in enumerate(LARGE):
        own = hm.stream_seed(seed, CAMPAIGN, index, level, 1000 + k, 0)
        t, seconds = hm._timed(particle_filter, model, plan, readings, particles=n, kind=kind, seed=own)
        scores[f"{kind}-{n}"] = hm._score(t, reference, seconds)
    for width in WIDTHS:
        t, seconds = hm._timed(merged_filter, model, plan, readings, width=width)
        scores[hm.label_of(width)] = hm._score(t, reference, seconds)
    t, seconds = hm._timed(hm.one_gaussian_filter, model, plan, readings)
    scores[hm.ONE] = hm._score(t, reference, seconds)
    return {"base": index, "level": level, "scores": scores}


def by_base(cells: list[dict], name: str, column: str = "current") -> dict[int, float]:
    groups: dict[int, list[float]] = {}
    for c in cells:
        groups.setdefault(c["base"], []).append(c["scores"][name][column])
    return {b: fsum(v) / len(v) for b, v in groups.items()}


def summary(cells: list[dict]) -> dict:
    """Per deterministic and large particle filter: sign test over base settings, gain, run time, cells per level."""
    out = {}
    for own in (hm.label_of(1.0), hm.label_of(0.5), hm.ONE):
        for kind, n in LARGE:
            other = f"{kind}-{n}"
            a, b = by_base(cells, own), by_base(cells, other)
            gains = [log10(max(b[i], hm.FLOOR) / max(a[i], hm.FLOOR)) for i in a]
            test = sign_test([b[i] for i in a], [a[i] for i in a])
            times = [by_base(cells, x, "seconds") for x in (own, other)]
            closer = [0] * len(hm.LEVELS)
            for c in cells:
                closer[c["level"]] += c["scores"][own]["current"] < c["scores"][other]["current"]
            middle = median_interval(gains)
            out[f"{own}/{other}"] = {
                "positive": test.positive,
                "negative": test.negative,
                "p_value": test.p_value,
                "log10_gain": {"median": middle.median, "low": middle.low, "high": middle.high, "smallest": min(gains)},
                "times_faster": fsum(times[1].values()) / fsum(times[0].values()),
                "cells_closer_by_level": closer,
            }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--journal", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    bases = hm.hc.draw_bases(hm.BASE_SEED)
    sha = {name: hm.hb._sha(ROOT / name) for name in FILES}
    work = [
        [b["index"], level, hm.BASE_SEED, hm.hc.cell_setting(b, level)]
        for level in reversed(range(len(hm.LEVELS)))
        for b in bases
    ]
    cells = run_journalled(_work, work, args.journal, {"campaign": "r42-supplement", "sha256": sha}, args.jobs)
    cells = sorted(cells, key=lambda c: (c["base"], c["level"]))
    out = {
        "schema": "ail-hybrid-merge-supplement-v1",
        "status": "post hoc; no registered prediction, no verdict",
        "setting": {
            "base_seed": hm.BASE_SEED,
            "campaign": CAMPAIGN,
            "design_digest": hm.hc.design_digest(bases),
            "levels": list(hm.LEVELS),
            "sessions_per_cell": 1,
            "reference_width": hm.REFERENCE_WIDTH,
        },
        "sha256": sha,
        "summary": summary(cells),
        "cells": cells,
    }
    write_atomic(RESULTS, json.dumps(out, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
