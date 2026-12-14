"""Exploration for the design of R39 on the twelve settings of R38 (not blind; none of it is a test).

The rules of docs/HYBRID_LADDER_PROTOCOL.md were written with the figures of this script in
view. It puts the twelve parameter sets of R38 -- which the registered run of R38 has already
shown -- on the noise ladder of R39 and runs both campaigns of ``scripts/hybrid_ladder.py`` on
them with an own seed and fewer sessions. The base settings of R39 are drawn from another seed
and are not touched here.

Modes
-----
(no option)   run and write docs/HYBRID_LADDER_EXPLORATION.json
``--stdout``  the same, printed instead of written
``--rules``   no filter is run: what the decision rules of the runner, as they stand, give on
              the stored figures (the session counts differ from the registered ones, so this
              calibrates the stated probabilities and is no verdict)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_blind as hb  # noqa: E402
import hybrid_ladder as hl  # noqa: E402

SCHEMA = "ail-hybrid-ladder-exploration-v1"
STATUS = "exploratory; the twelve settings of R38 (seen before), own seed; run before the R39 registration"
SEED = 900539  # used for nothing else
COUNTS = {"L": 96, "L_subset": 12, "S": 600}
OUTPUT = ROOT / "docs" / "HYBRID_LADDER_EXPLORATION.json"


def old_bases() -> list[dict]:
    """The twelve settings of R38 without their drawn noise factor (and that factor, for the record)."""
    stored = json.loads(hb.RESULTS.read_text(encoding="utf-8"))["setting"]
    drawn = hb.draw_settings()
    if drawn != stored["settings"] or hb.settings_digest(drawn) != stored["settings_digest"]:
        raise RuntimeError("the settings drawn by the R38 rule differ from the stored ones")
    return [hl.strip(st) for st in drawn]


def explore(jobs: int = 1, counts: dict | None = None, seed: int = SEED) -> dict:
    counts = dict(COUNTS if counts is None else counts)
    bases = old_bases()
    l_cells, s_cells, seconds = hl.run_design(bases, counts, seed, jobs)
    module_dir = ROOT / "src" / "atomic_information_lab"
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "setting": {
            "seed": seed,
            "sessions": counts,
            "levels": list(hl.LEVELS),
            "bases": bases,
            "r38_noise_factors": [st["noise_factor"] for st in hb.draw_settings()],
            "l_cells": [hb._label(c) for c in hl.L_CELLS],
            "l_reference": hb._label(hl.L_REFERENCE),
            "l_extra": [hb._label(c) for c in hl.L_EXTRA],
            "s_cells": [hb._label(c) for c in hl.S_CELLS],
        },
        "provenance": {
            "git_head": hb._git("rev-parse", "HEAD"),
            "dirty": bool(hb._git("status", "--porcelain", "--untracked-files=no")),
            "sha256_script": hb._sha(Path(__file__)),
            "sha256_runner": hb._sha(Path(hl.__file__)),
            "sha256_r38_runner": hb._sha(Path(hb.__file__)),
            "sha256_hybrid": hb._sha(module_dir / "hybrid.py"),
            "sha256_paired": hb._sha(module_dir / "paired.py"),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "diagnostic": hl.diagnostic_table(l_cells),
        "campaigns": {"L": {"cells": l_cells}, "S": {"cells": s_cells}},
        "cpu_seconds_machine_dependent": seconds,
    }


def rules(doc: dict) -> dict:
    """The runner's decision rules on the stored figures of an exploration (no verdict of R39)."""
    return hl.decide(doc["campaigns"]["L"]["cells"], doc["campaigns"]["S"]["cells"])


def _short(prediction: dict) -> dict:
    """A prediction without its long tables."""
    return {k: v for k, v in prediction.items() if not isinstance(v, dict) or k in ("pooled_z", "limits", "falls")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdout", action="store_true")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="work units to run in parallel (does not change any number)")
    args = ap.parse_args(argv)
    if args.rules:
        doc = json.loads(OUTPUT.read_text(encoding="utf-8"))
        sys.stdout.write(json.dumps({k: _short(v) for k, v in rules(doc).items()}, indent=1) + "\n")
        return 0
    out = json.dumps(explore(args.jobs), indent=1) + "\n"
    if args.stdout:
        sys.stdout.write(out)
    else:
        OUTPUT.write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
