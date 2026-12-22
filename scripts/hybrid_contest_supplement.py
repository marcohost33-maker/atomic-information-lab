"""Supplement to R41: does the rule beat *every* noise cut-off, or only the one frozen in R40?

Fixed after the registration of R41 and before its results existed (the repeated run was still
computing; the SHA-256 of this file went into the description of the pull request then). It is **not**
part of the registration, changes no verdict of H48 to H51 and adds no sampling: it reads the
committed figures again.

Why. H48 and H49 compare the rule with the baseline of R40, "``discrete-N`` is ahead iff the noise
factor is below ``sqrt(N / 8)``". On the pilot settings the two disagree almost only where the rule
says "ahead". There the constant answer "always ahead", which knows neither ``E_N`` nor the noise,
beats that baseline too. A confirmed H48 or H49 may thus say no more than that this one cut-off is
too low in the wide box. "``E_N`` carries information beyond the noise level" needs more: the rule
must beat whatever cut-off is put on the noise.

What is compared. For a cut-off ``c = k * sqrt(N / 8)`` with ``k >= 1`` (``k`` = infinity: "always
ahead") every cell on which rule and cut-off disagree is a contest cell or a behind cell of R41:

* rule "ahead", noise at or above ``c``: the noise is at or above ``sqrt(N / 8)`` too, a contest cell;
* rule "behind", noise below ``c``: a behind cell.

All of these were evaluated by design, so there is no gap in the comparison. For ``k < 1`` this is not
so, and lower cut-offs are left out: they say "behind" more often than the baseline, which R41 shows to
say it too often if H48 and H49 hold.

Rule. Per ``k`` in ``FACTORS`` the exact sign test over base settings of R41 (value: mean over the
disagreement cells of rule side times Brier difference). For one ``N`` the statement "the rule beats
every cut-off of the list" is accepted if **each** test has ``p <= 0.05 / 2`` and more positive than
negative values. Requiring all of them needs no correction over ``k`` (intersection-union test, Berger
1982); the 2 is Bonferroni over the two ``N``.

Seen before it was fixed: the pilot figures of docs/HYBRID_CONTEST_EXPLORATION.json. There the
statement holds for both ``N``; the largest p-value is 0.0013 for 32 and 0.0192 for 128.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import inf, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_contest as hc  # noqa: E402

LEVEL = 0.05 / len(hc.PARTICLES)
FACTORS = (1.0, sqrt(2.0), 2.0, 2.0 * sqrt(2.0), 4.0, inf)


def side(noise_factor: float, n: int, k: float) -> int:
    """What the noise cut-off ``k * sqrt(n / 8)`` says: 1 for "discrete ahead", -1 for "behind"."""
    return 1 if noise_factor < k * sqrt(n / 8) else -1


def supplement(doc: dict) -> dict:
    noise = {(c["base"], c["level"]): c["noise_factor"] for c in doc["campaigns"]["P"]["cells"]}
    cells = doc["campaigns"]["E"]["cells"]
    out = {}
    for n in hc.PARTICLES:
        rows = {}
        for k in FACTORS:
            differ = [
                c for c in cells if c["n"] == n and c["roles"]["rule"] != side(noise[c["base"], c["level"]], n, k)
            ]
            assert all(c["roles"]["contest"] or c["roles"]["behind"] for c in differ)
            values = hc.cluster_values(differ, lambda _c: True)
            test = hc.cluster_test(list(values.values()))
            rows["always ahead" if k == inf else f"{k:.3f}"] = {
                "cells": len(differ),
                "cells_rule_ahead": sum(c["roles"]["rule"] == 1 for c in differ),
                **{key: test[key] for key in ("clusters", "positive", "negative", "p_value", "share")},
                "holds": test["p_value"] <= LEVEL and test["positive"] > test["negative"],
            }
        out[str(n)] = {
            "cut_offs": rows,
            "largest_p_value": max(r["p_value"] for r in rows.values()),
            "rule_beats_every_cut_off": all(r["holds"] for r in rows.values()),
        }
    return {"schema": "ail-hybrid-contest-supplement-v1", "level_per_n": LEVEL, "particles": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("document", nargs="?", type=Path, default=hc.RESULTS, help="results or exploration JSON of R41")
    args = ap.parse_args(argv)
    doc = json.loads(args.document.read_text(encoding="utf-8"))
    sys.stdout.write(json.dumps(supplement(doc), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
