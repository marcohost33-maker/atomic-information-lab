"""Check the evidence chain of a pre-registered run from git history alone (R30, AIL-03 / AIL4-04).

Usage:
    python scripts/verify_preregistration.py [--repo DIR] [--chain CHAIN|all] [--head REV]
    python scripts/verify_preregistration.py [--repo DIR] [--prereg COMMIT] [--head REV]   (R29 files)

Chains (R34b, R37 to R42, R44 to R46): ``r29`` (default; protocol ``docs/ESTIMATOR_PROTOCOL.md``
registered in ``1097c2d``), ``r33`` (``docs/PL_FALSIFICATION_PROTOCOL.md``, runner registered in
``01048a6``), ``r34`` (``docs/GAUSSIAN_PROTOCOL.md``, registered in ``f1eb353``), ``r37``
(``docs/HYBRID_PROTOCOL.md``, registered in ``4d37fd3``), ``r38``
(``docs/HYBRID_BLIND_PROTOCOL.md``, registered in ``2c4d883``), ``r39``
(``docs/HYBRID_LADDER_PROTOCOL.md``, registered in ``1a5b211``), ``r40``
(``docs/HYBRID_TRANSFER_PROTOCOL.md``, registered in ``73b049b``), ``r41``
(``docs/HYBRID_CONTEST_PROTOCOL.md``, registered in ``b9b597c``), ``r42``
(``docs/HYBRID_MERGE_PROTOCOL.md``, registered in ``9106a62``), ``r44``
(``docs/HYBRID_FIT_PROTOCOL.md``, registered in ``96a924e``), ``r45``
(``docs/HYBRID_CHECK_PROTOCOL.md``, registered in ``38d665d``) and ``r46``
(``docs/HYBRID_DESIGN_PROTOCOL.md``, registered in ``d7e5c1a``); ``all`` checks every chain. C5 is
chain-specific; for ``r33`` it is not implemented and listed under ``not_checked`` instead of
being counted as a pass. Prints a JSON report and exits 0 only if every check passes.

What git can show, and is checked here:

* C1 the protocol exists in the registration commit and the results file does not;
* C2 the results file was first added in a later commit that descends from the
  registration commit (content-addressed ancestry, not a timestamp);
* C3 the part of the protocol written before the run -- everything above the
  ``## Deviations`` heading -- is byte-identical at the registration commit, at the
  results commit and at ``--head``; later text may only be appended below it;
* C4 every file of the registration commit (protocol, runner, estimator) is
  byte-identical at the results commit; other package files that changed in between
  are listed, because they could change numbers (a reproduction at the registration
  commit settles that, see FINDINGS);
* C5 the fixed setting parsed from the protocol (sessions, replications, seeds,
  start offset, design) equals the setting recorded in the results.

If the registration commit is not an ancestor of ``--head`` (a squash or rebase merge, a
squashed checkout as in the Codex review of PR #8, a head older than the registration, or a
shallow clone), the report names the likely cause under ``diagnosis`` (R35, R35d); the checks
stay fail-closed. Merge registered work with a merge commit.

What git cannot show, and is stated in ``limits`` instead of being checked: commit dates
are written by the committer and prove no wall-clock order; a results file can be
produced before the protocol commit and committed after it. Only an external anchor
(a push event, a timestamp authority, a third party holding the hash) closes that gap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PROTOCOL = "docs/ESTIMATOR_PROTOCOL.md"
RESULTS = "docs/ESTIMATOR_CALIBRATION_RESULTS.json"
PREREG = "1097c2d"
FROZEN_END = "\n## Deviations"
SQUASH_HINT = (
    "the registration commit {pre} is not an ancestor of head {head}: the history was squashed or "
    "rebased, or head predates the registration, so the registered commits are not reachable from it. "
    "Merge registered work with a merge commit (never squash or rebase); the checks stay fail-closed"
)
SHALLOW_HINT = (
    "the registration commit {pre} is not an ancestor of head {head} in this shallow clone: either the "
    "history was squashed or rebased (or head predates the registration), or the shallow boundary cuts "
    "the ancestry. Fetch the full history (fetch-depth 0, or git fetch --unshallow) to tell them apart; "
    "the checks stay fail-closed"
)
MISSING_HINT = (
    "registration commit {pre} is not in this clone: fetch the full history (fetch-depth 0) or merge "
    "without squashing; nothing can be checked without it"
)
LIMITS = (
    "commit dates are self-declared by the committer; git proves content and ancestry, not wall-clock order",
    "a result computed before the registration commit and committed after it passes C1-C5; "
    "only an external time anchor (push event, timestamp authority, hash held by a third party) excludes that",
    "C4 lists changed package files; whether they change numbers is settled by re-running at the registration "
    "commit, not by this script",
)


class GitError(RuntimeError):
    pass


def _git(repo: Path, *args: str, check: bool = True) -> str | None:
    # no inherited stdin: its handle can be invalid on Windows (WinError 6)
    r = subprocess.run(["git", "-C", str(repo), *args], stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    if r.returncode != 0:
        if check:
            raise GitError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace').strip()}")
        return None
    return r.stdout.decode("utf-8")


def _show(repo: Path, rev: str, path: str) -> str | None:
    return _git(repo, "show", f"{rev}:{path}", check=False)


def _frozen(text: str) -> str | None:
    i = text.find(FROZEN_END)
    return None if i < 0 else text[:i]


def _int(s: str) -> int:
    return int(re.sub(r"[\s   ']", "", s))


def protocol_setting(text: str) -> dict:
    """The fixed setting written in the protocol (parsed, so a silent edit of either side is seen)."""
    frozen = _frozen(text)
    if frozen is None:
        raise ValueError("protocol has no '## Deviations' heading")

    def one(pattern: str) -> str:
        m = re.search(pattern, frozen)
        if not m:
            raise ValueError(f"protocol setting not found: {pattern}")
        return m.group(1)

    sessions = [_int(x) for x in one(r"\* Sessions: N ∈ \{([^}]*)\}").split(",")]
    design = tuple(x.strip() for x in one(r"\* Design: `([^`]*)`").split(","))
    return {
        "sessions": sessions,
        "replications": _int(one(r"Replications: R = ([\d\s  ]+)\b")),
        "seed_base": _int(one(r"Seed: `(\d+) \+ index of N`")),
        "start_offset": round(float(one(r"started at `true · ([\d.]+)`")) - 1, 12),
        "design": design,
        "known_write": "`known_write=True`" in frozen,
    }


def results_setting(results: dict) -> dict:
    runs = results["runs"]
    return {
        "sessions": [r["sessions"] for r in runs],
        "replications": sorted({r["replications"] for r in runs}),
        "seeds": [r["seed"] for r in runs],
        "start_offset": sorted({round(r["start_offset"], 12) for r in runs}),
        "design": sorted({tuple(r["design"]["sequence"]) for r in runs}),
        "known_write": sorted({r["design"]["known_write"] for r in runs}),
    }


def r34_protocol_setting(text: str) -> dict:
    """Grid and horizon of the R34 protocol (parsed from the frozen part)."""
    frozen = _frozen(text)
    if frozen is None:
        raise ValueError("protocol has no '## Deviations' heading")

    def values(param: str) -> list[float]:
        m = re.search(rf"\| `{param}` \| ([^|]+) \|", frozen)
        if not m:
            raise ValueError(f"protocol grid row not found: {param}")
        return sorted(float(x) for x in m.group(1).split(","))

    h = re.search(r"horizon `h = (\d+)`", frozen)
    if not h:
        raise ValueError("protocol horizon not found")
    grid = {p: values(p) for p in ("bias_prior_var", "drift_var", "energy_lambda")}
    return {
        "grid": grid,
        "horizon": int(h.group(1)),
        "points": len(grid["bias_prior_var"]) * len(grid["drift_var"]) * len(grid["energy_lambda"]),
    }


def r34_results_setting(results: dict) -> dict:
    rows = results["rows"]
    grid = {p: sorted({r[p] for r in rows}) for p in ("bias_prior_var", "drift_var", "energy_lambda")}
    points = {(r["bias_prior_var"], r["drift_var"], r["energy_lambda"]) for r in rows}
    return {"grid": grid, "horizon": results["horizon"], "points": len(rows), "distinct_points": len(points)}


R37_ROWS = {
    "base_seed": ("base seed", int),
    "sessions_a": ("sessions campaign A", int),
    "sessions_b": ("sessions campaign B", int),
    "sessions_c": ("sessions campaign C", int),
    "readings_short": ("readings short plan", int),
    "readings_long": ("readings long plan", int),
    "lag": ("fixed lag", int),
    "level": ("level of the predictive check", float),
}


def _setting_rows(text: str, rows: dict) -> dict:
    """Values of the two-column setting table in the frozen part of a protocol.

    Line endings carry no meaning: a protocol committed with CRLF gives the same setting.
    """
    frozen = _frozen(text)
    if frozen is None:
        raise ValueError("protocol has no '## Deviations' heading")
    out = {}
    for key, (label, kind) in rows.items():
        m = re.search(rf"^\| {re.escape(label)} \| ([^|]+) \|\r?$", frozen, flags=re.MULTILINE)
        if not m:
            raise ValueError(f"protocol setting row not found: {label}")
        out[key] = kind(m.group(1).strip())
    return out


def r37_protocol_setting(text: str) -> dict:
    """Seed, session counts, plan lengths, lag and level of the R37 protocol (frozen part)."""
    return _setting_rows(text, R37_ROWS)


def r37_results_setting(results: dict) -> dict:
    """The same quantities as the runner recorded them, plus what each campaign says it ran."""
    st, camp = results["setting"], results["campaigns"]
    return {
        "base_seed": st["base_seed"],
        "sessions_a": st["sessions"]["A"],
        "sessions_b": st["sessions"]["B"],
        "sessions_c": st["sessions"]["C"],
        "readings_short": len(st["short_plan"]),
        "readings_long": len(st["long_plan_cycle"]) * st["long_plan_repeat"],
        "lag": st["lag"],
        "level": st["level"],
        "scale": st["scale"],
        "ran_sessions": [camp[c]["sessions"] for c in ("A", "B", "C")],
        "ran_readings": [camp[c]["readings"] for c in ("A", "B", "C")],
        "predictions": sorted(results["predictions"], key=lambda k: int(k[1:])),
    }


def _c5_r37(proto_pre: str | None, results_text: str | None) -> dict:
    want = r37_protocol_setting(proto_pre or "")
    got = r37_results_setting(json.loads(results_text or "{}"))
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["scale"] == 1.0
        and got["ran_sessions"] == [want["sessions_a"], want["sessions_b"], want["sessions_c"]]
        and got["ran_readings"] == [want["readings_short"], want["readings_long"], want["readings_long"]]
        and got["predictions"] == [f"H{i}" for i in range(1, 17)],
        "protocol": want,
        "results": got,
    }


R38_ROWS = {
    "base_seed": ("base seed", int),
    "settings": ("settings", int),
    "anchored": ("settings with reference readings", int),
    "sessions_d": ("sessions campaign D, per setting", int),
    "sessions_e": ("sessions campaign E, per setting", int),
    "sessions_e_subset": ("sessions campaign E with the two large filters, per setting", int),
    "sessions_f": ("sessions campaign F, per setting", int),
    "sessions_g1": ("sessions campaign G1", int),
    "sessions_g2": ("sessions campaign G2", int),
    "readings_short": ("readings short plan", int),
    "readings_long": ("readings long plan", int),
    "readings_very_long": ("readings very long plan", int),
    "settings_digest": ("settings digest", str),
}


def r38_protocol_setting(text: str) -> dict:
    """Seed, number of settings, session counts, plan lengths and settings digest of the R38 protocol."""
    return _setting_rows(text, R38_ROWS)


def r38_results_setting(results: dict) -> dict:
    """The same quantities as the runner recorded them, the digest recomputed, and what each campaign ran."""
    st, camp = results["setting"], results["campaigns"]
    settings = st["settings"]
    recomputed = hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "base_seed": st["base_seed"],
        "settings": len(settings),
        "anchored": sum(bool(x["anchored"]) for x in settings),
        "sessions_d": st["sessions"]["D"],
        "sessions_e": st["sessions"]["E"],
        "sessions_e_subset": st["sessions"]["E_subset"],
        "sessions_f": st["sessions"]["F"],
        "sessions_g1": st["sessions"]["G1"],
        "sessions_g2": st["sessions"]["G2"],
        "readings_short": st["readings"]["short"],
        "readings_long": st["readings"]["long"],
        "readings_very_long": st["readings"]["very_long"],
        "settings_digest": st["settings_digest"],
        "recomputed_digest": recomputed,
        "scale": st["scale"],
        "ran_sessions": {
            "D": sorted({x["sessions"] for x in camp["D"]["settings"]}),
            "E": sorted({x["sessions"] for x in camp["E"]["settings"]}),
            "E_subset": sorted({x["subset_sessions"] for x in camp["E"]["settings"]}),
            "F": sorted({x["sessions"] for x in camp["F"]["settings"].values()}),
            "G1": [camp["G1"]["sessions"]],
            "G2": [camp["G2"]["sessions"]],
        },
        "ran_settings": [len(camp["D"]["settings"]), len(camp["E"]["settings"]), len(camp["F"]["settings"])],
        "plan_lengths": [
            sorted({len(x["short_plan"]) for x in settings}),
            sorted({len(x["long_cycle"]) for x in settings}),
        ],
        "ran_readings": [camp["G1"]["readings"], camp["G2"]["readings"]],
        "predictions": sorted(results["predictions"], key=lambda k: int(k[1:])),
    }


def _c5_r38(proto_pre: str | None, results_text: str | None) -> dict:
    want = r38_protocol_setting(proto_pre or "")
    got = r38_results_setting(json.loads(results_text or "{}"))
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["settings_digest"]
        and got["scale"] == 1.0
        and got["ran_sessions"]
        == {
            "D": [want["sessions_d"]],
            "E": [want["sessions_e"]],
            "E_subset": [want["sessions_e_subset"]],
            "F": [want["sessions_f"]],
            "G1": [want["sessions_g1"]],
            "G2": [want["sessions_g2"]],
        }
        and got["ran_settings"] == [want["settings"], want["settings"], want["anchored"]]
        and got["plan_lengths"][0] == [want["readings_short"]]
        and len(got["plan_lengths"][1]) == 1
        and got["ran_readings"] == [want["readings_very_long"], want["readings_short"]]
        and got["predictions"] == [f"H{i}" for i in range(17, 30)],
        "protocol": want,
        "results": got,
    }


def _levels(text: str) -> list[float]:
    return [float(x) for x in text.split(",")]


R39_ROWS = {
    "base_seed": ("base seed", int),
    "bases": ("base settings", int),
    "anchored": ("base settings with reference readings", int),
    "levels": ("noise levels", _levels),
    "sessions_l": ("sessions campaign L, per cell", int),
    "sessions_l_subset": ("sessions campaign L with the two large filters, per cell of the highest level", int),
    "sessions_s": ("sessions campaign S, per cell", int),
    "readings_short": ("readings short plan", int),
    "readings_long": ("readings long plan", int),
    "design_digest": ("design digest", str),
}


def r39_protocol_setting(text: str) -> dict:
    """Seed, base settings, noise levels, session counts, plan lengths and design digest of the R39 protocol."""
    return _setting_rows(text, R39_ROWS)


def r39_results_setting(results: dict) -> dict:
    """The same quantities as the runner recorded them, the digest recomputed, and what each campaign ran."""
    st, camp = results["setting"], results["campaigns"]
    bases, levels = st["bases"], st["levels"]
    design = {"levels": levels, "bases": bases}
    recomputed = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    l_cells, s_cells = camp["L"]["cells"], camp["S"]["cells"]
    return {
        "base_seed": st["base_seed"],
        "bases": len(bases),
        "anchored": sum(bool(b["anchored"]) for b in bases),
        "levels": levels,
        "sessions_l": st["sessions"]["L"],
        "sessions_l_subset": st["sessions"]["L_subset"],
        "sessions_s": st["sessions"]["S"],
        "readings_short": st["readings"]["short"],
        "readings_long": st["readings"]["long"],
        "design_digest": st["design_digest"],
        "recomputed_digest": recomputed,
        "scale": st["scale"],
        "grid": sorted([b["index"], level] for b in bases for level in range(len(levels))),
        "ran_cells": {
            "L": sorted([c["base"], c["level"]] for c in l_cells),
            "S": sorted([c["base"], c["level"]] for c in s_cells),
        },
        "ran_noise": sorted({(c["level"], c["noise_factor"]) for c in (*l_cells, *s_cells)}),
        "ran_sessions": {
            "L": sorted({c["sessions"] for c in l_cells}),
            "L_subset": sorted({c["subset"]["sessions"] for c in l_cells if "subset" in c}),
            "S": sorted({c["sessions"] for c in s_cells}),
        },
        "subset_cells": sorted([c["base"], c["level"]] for c in l_cells if "subset" in c),
        "plan_lengths": [
            sorted({len(b["short_plan"]) for b in bases}),
            sorted({len(b["long_cycle"]) for b in bases}),
        ],
        "predictions": sorted(results["predictions"], key=lambda k: int(k[1:])),
    }


R40_ROWS = {
    "base_seed": ("base seed", int),
    "bases": ("base settings", int),
    "inside": ("base settings inside the region of R38", int),
    "anchored": ("base settings with reference readings", int),
    "levels": ("noise levels", _levels),
    "sessions_l": ("sessions campaign L, per cell", int),
    "sessions_s": ("sessions campaign S, per cell", int),
    "readings_short": ("readings short plan", int),
    "readings_long": ("readings long plan", int),
    "design_digest": ("design digest", str),
}


def r40_protocol_setting(text: str) -> dict:
    """Seed, base settings, strata, noise levels, session counts, plan lengths and digest of the R40 protocol."""
    return _setting_rows(text, R40_ROWS)


def r40_results_setting(results: dict) -> dict:
    """The R40 quantities as the runner recorded them, the digest recomputed, and what each campaign ran."""
    st, camp = results["setting"], results["campaigns"]
    bases, levels = st["bases"], st["levels"]
    design = {"levels": levels, "bases": bases}
    recomputed = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    l_cells, s_cells = camp["L"]["cells"], camp["S"]["cells"]
    return {
        "base_seed": st["base_seed"],
        "bases": len(bases),
        "inside": sum(b["stratum"] == "inside" for b in bases),
        "anchored": sum(bool(b["anchored"]) for b in bases),
        "levels": levels,
        "sessions_l": st["sessions"]["L"],
        "sessions_s": st["sessions"]["S"],
        "readings_short": st["readings"]["short"],
        "readings_long": st["readings"]["long"],
        "design_digest": st["design_digest"],
        "recomputed_digest": recomputed,
        "scale": st["scale"],
        "grid": sorted([b["index"], level] for b in bases for level in range(len(levels))),
        "ran_cells": {
            "L": sorted([c["base"], c["level"]] for c in l_cells),
            "S": sorted([c["base"], c["level"]] for c in s_cells),
        },
        "ran_noise": sorted({(c["level"], c["noise_factor"]) for c in (*l_cells, *s_cells)}),
        "ran_sessions": {"L": sorted({c["sessions"] for c in l_cells}), "S": sorted({c["sessions"] for c in s_cells})},
        "plan_lengths": [
            sorted({len(b["short_plan"]) for b in bases}),
            sorted({len(b["long_cycle"]) for b in bases}),
        ],
        "strata": [b["stratum"] for b in sorted(bases, key=lambda b: b["index"])],
        "predictions": sorted(results["predictions"], key=lambda k: int(k[1:])),
    }


def _c5_r40(proto_pre: str | None, results_text: str | None) -> dict:
    want = r40_protocol_setting(proto_pre or "")
    got = r40_results_setting(json.loads(results_text or "{}"))
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["design_digest"]
        and got["scale"] == 1.0
        and got["ran_cells"] == {"L": got["grid"], "S": got["grid"]}
        and len(got["grid"]) == want["bases"] * len(want["levels"])
        and got["ran_noise"] == list(enumerate(want["levels"]))
        and got["ran_sessions"] == {"L": [want["sessions_l"]], "S": [want["sessions_s"]]}
        and got["plan_lengths"][0] == [want["readings_short"]]
        and len(got["plan_lengths"][1]) == 1
        and want["readings_long"] % got["plan_lengths"][1][0] == 0
        and got["strata"] == ["inside"] * want["inside"] + ["outside"] * (want["bases"] - want["inside"])
        and got["predictions"] == [f"H{i}" for i in range(42, 48)],
        "protocol": want,
        "results": got,
    }


R41_ROWS = {
    "base_seed": ("base seed", int),
    "bases": ("base settings", int),
    "anchored": ("base settings with reference readings", int),
    "levels": ("noise levels", _levels),
    "sessions_p": ("sessions campaign P, per cell", int),
    "sessions_e32": ("sessions campaign E for N = 32, per selected cell", int),
    "sessions_e128": ("sessions campaign E for N = 128, per selected cell", int),
    "sessions_s": ("sessions campaign S, per cell", int),
    "readings_short": ("readings short plan", int),
    "readings_long": ("readings long plan", int),
    "design_digest": ("design digest", str),
}


def r41_protocol_setting(text: str) -> dict:
    """Seed, base settings, noise levels, session counts, plan lengths and design digest of the R41 protocol."""
    return _setting_rows(text, R41_ROWS)


R41_FILTERS = {"E32": ["discrete-32", "optimal-128", "optimal-96"], "E128": ["discrete-128", "optimal-512"]}


def _r41_selection(pilot_cells: list[dict]) -> list:
    """The cells campaign E has to hold, ``[N, base setting, level, pilot value, roles]``, from the pilot alone.

    Written again from the protocol: rule ``E < 9 N / 16`` against baseline ``factor < sqrt(N / 8)``
    (contest), rule side "behind", or ``3 N / 8 <= E < 9 N / 16`` (band).
    """
    out = []
    for n in (32, 128):
        for c in pilot_cells:
            share = c["ess"][str(n)] / n
            ahead, baseline = share < 9 / 16, c["noise_factor"] ** 2 < n / 8
            roles = {
                "rule": 1 if ahead else -1,
                "baseline": 1 if baseline else -1,
                "contest": ahead != baseline,
                "behind": not ahead,
                "band": ahead and share >= 3 / 8,
            }
            if roles["contest"] or roles["behind"] or roles["band"]:
                out.append([n, c["base"], c["level"], c["ess"][str(n)], roles])
    return sorted(out, key=lambda row: row[:3])


def r41_results_setting(results: dict) -> dict:
    """The R41 quantities as recorded, digest and selection recomputed, and what each campaign ran."""
    st, camp = results["setting"], results["campaigns"]
    bases, levels = st["bases"], st["levels"]
    design = {"levels": levels, "bases": bases}
    recomputed = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    p_cells, e_cells, s_cells = (camp[c]["cells"] for c in "PES")
    return {
        "base_seed": st["base_seed"],
        "bases": len(bases),
        "anchored": sum(bool(b["anchored"]) for b in bases),
        "levels": levels,
        "sessions_p": st["sessions"]["P"],
        "sessions_e32": st["sessions"]["E32"],
        "sessions_e128": st["sessions"]["E128"],
        "sessions_s": st["sessions"]["S"],
        "readings_short": st["readings"]["short"],
        "readings_long": st["readings"]["long"],
        "design_digest": st["design_digest"],
        "recomputed_digest": recomputed,
        "scale": st["scale"],
        "grid": sorted([b["index"], level] for b in bases for level in range(len(levels))),
        "ran_cells": {
            "P": sorted([c["base"], c["level"]] for c in p_cells),
            "S": sorted([c["base"], c["level"]] for c in s_cells),
        },
        "selected": _r41_selection(p_cells),
        "evaluated": sorted(
            ([c["n"], c["base"], c["level"], c["pilot_ess"], c["roles"]] for c in e_cells), key=lambda row: row[:3]
        ),
        "filters": st["filters"],
        "ran_filters": {
            f"E{n}": sorted({tuple(sorted(c["cells"])) for c in e_cells if c["n"] == n}) for n in (32, 128)
        },
        "test_levels": [st["level"], st["control_level"]],
        "dirty": results["provenance"]["dirty"],
        "ran_noise": sorted({(c["level"], c["noise_factor"]) for c in (*p_cells, *e_cells, *s_cells)}),
        "ran_sessions": {
            "P": sorted({c["sessions"] for c in p_cells}),
            "E32": sorted({c["sessions"] for c in e_cells if c["n"] == 32}),
            "E128": sorted({c["sessions"] for c in e_cells if c["n"] == 128}),
            "S": sorted({c["sessions"] for c in s_cells}),
        },
        "plan_lengths": [
            sorted({len(b["short_plan"]) for b in bases}),
            sorted({len(b["long_cycle"]) for b in bases}),
        ],
        "strata": sorted({b["stratum"] for b in bases}),
        "predictions": sorted(results["predictions"], key=lambda k: int(k[1:])),
    }


def _c5_r41(proto_pre: str | None, results_text: str | None) -> dict:
    want = r41_protocol_setting(proto_pre or "")
    got = r41_results_setting(json.loads(results_text or "{}"))
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["design_digest"]
        and got["scale"] == 1.0
        and len(got["grid"]) == want["bases"] * len(want["levels"])
        and got["ran_cells"]["P"] == got["grid"]
        and got["ran_cells"]["S"] == [[i, i % len(want["levels"])] for i in range(want["bases"])]
        and got["evaluated"] == got["selected"]
        and {k: got["filters"][k] for k in R41_FILTERS} == R41_FILTERS
        and got["ran_filters"] == {k: [tuple(sorted(v))] for k, v in R41_FILTERS.items()}
        and got["test_levels"] == [0.05, 0.01]
        and got["dirty"] is False
        and got["ran_noise"] == list(enumerate(want["levels"]))
        and got["ran_sessions"]
        == {
            "P": [want["sessions_p"]],
            "E32": [want["sessions_e32"]],
            "E128": [want["sessions_e128"]],
            "S": [want["sessions_s"]],
        }
        and got["plan_lengths"][0] == [want["readings_short"]]
        and len(got["plan_lengths"][1]) == 1
        and want["readings_long"] % got["plan_lengths"][1][0] == 0
        and got["strata"] == ["outside"]
        and got["predictions"] == [f"H{i}" for i in range(48, 52)],
        "protocol": want,
        "results": got,
    }


R42_ROWS = {
    "base_seed": ("base seed", int),
    "bases": ("base settings", int),
    "anchored": ("base settings with reference readings", int),
    "levels": ("noise levels", _levels),
    "sessions_p": ("sessions campaign P, per cell", int),
    "sessions_l": ("sessions campaign L, per cell", int),
    "sessions_g": ("sessions campaign G, per cell", int),
    "sessions_x": ("sessions campaign X, per cell", int),
    "readings_short": ("readings short plan", int),
    "readings_long": ("readings long plan", int),
    "reference_width": ("width of the reference", float),
    "design_digest": ("design digest", str),
}


def r42_protocol_setting(text: str) -> dict:
    """Seed, base settings, levels, session counts, plan lengths, reference and digest of the R42 protocol."""
    return _setting_rows(text, R42_ROWS)


R42_FILTERS = [
    "discrete-32",
    "optimal-128",
    "discrete-128",
    "optimal-512",
    "merged-w2",
    "merged-w1",
    "merged-w0.5",
    "one-gaussian",
]


def _forecasts(text: str, ids: list[str]) -> dict:
    """The stated probabilities in the last column of the prediction table."""
    frozen = _frozen(text) or ""
    out = {}
    for hid in ids:
        m = re.search(rf"^\| {hid} \|.*\| ([0-9.]+) \|\r?$", frozen, flags=re.MULTILINE)
        if not m:
            raise ValueError(f"no stated probability for {hid}")
        out[hid] = float(m.group(1))
    return out


def _r42_zone(ess: float, n: int) -> str:
    """The zone of a cell, written again from the protocol (limits 3/8, 9/16 and 3/4 of ``n``)."""
    return "low" if 8 * ess < 3 * n else "band" if 16 * ess < 9 * n else "middle" if 4 * ess < 3 * n else "high"


def r42_results_setting(results: dict) -> dict:
    """The R42 quantities as recorded, digest and zones recomputed, and what each campaign ran."""
    st, camp = results["setting"], results["campaigns"]
    bases, levels = st["bases"], st["levels"]
    design = {"levels": levels, "bases": bases}
    recomputed = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    cells = {name: camp[name]["cells"] for name in "PLGX"}
    pilot = {(c["base"], c["level"]): c["ess"] for c in cells["P"]}
    return {
        "base_seed": st["base_seed"],
        "bases": len(bases),
        "anchored": sum(bool(b["anchored"]) for b in bases),
        "levels": levels,
        "sessions_p": st["sessions"]["P"],
        "sessions_l": st["sessions"]["L"],
        "sessions_g": st["sessions"]["G"],
        "sessions_x": st["sessions"]["X"],
        "readings_short": st["readings"]["short"],
        "readings_long": st["readings"]["long"],
        "reference_width": st["reference_width"],
        "design_digest": st["design_digest"],
        "recomputed_digest": recomputed,
        "grid": sorted([b["index"], level] for b in bases for level in range(len(levels))),
        "ran_cells": {name: sorted([c["base"], c["level"]] for c in part) for name, part in cells.items()},
        "ran_sessions": {name: sorted({c["sessions"] for c in part}) for name, part in cells.items()},
        "ran_noise": sorted({(c["level"], c["noise_factor"]) for part in cells.values() for c in part}),
        "filters": st["filters"],
        "ran_filters": sorted({tuple(sorted(c["scores"])) for c in cells["L"]}),
        "zones_from_the_pilot": all(
            c["rule"][str(n)]["pilot_ess"] == pilot[c["base"], c["level"]][str(n)]
            and c["rule"][str(n)]["zone"] == _r42_zone(pilot[c["base"], c["level"]][str(n)], n)
            for c in cells["L"]
            for n in (32, 128)
        ),
        "test_levels": [st["level"], st["control_level"]],
        "tolerance": results["control"]["tolerance"],
        "dirty": results["provenance"]["dirty"],
        "plan_lengths": [
            sorted({len(b["short_plan"]) for b in bases}),
            sorted({len(b["long_cycle"]) for b in bases}),
        ],
        "strata": sorted({b["stratum"] for b in bases}),
        "forecasts": {hid: p["stated_probability"] for hid, p in sorted(results["predictions"].items())},
    }


def _c5_r42(proto_pre: str | None, results_text: str | None) -> dict:
    want = r42_protocol_setting(proto_pre or "")
    got = r42_results_setting(json.loads(results_text or "{}"))
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["design_digest"]
        and len(got["grid"]) == want["bases"] * len(want["levels"])
        and all(got["ran_cells"][name] == got["grid"] for name in "PLGX")
        and got["ran_sessions"] == {name: [want[f"sessions_{name.lower()}"]] for name in "PLGX"}
        and got["ran_noise"] == list(enumerate(want["levels"]))
        and got["filters"] == R42_FILTERS
        and got["ran_filters"] == [tuple(sorted(R42_FILTERS))]
        and got["zones_from_the_pilot"]
        and got["test_levels"] == [0.05, 0.01]
        and got["tolerance"] == 1e-6
        and got["dirty"] is False
        and got["plan_lengths"][0] == [want["readings_short"]]
        and len(got["plan_lengths"][1]) == 1
        and want["readings_long"] % got["plan_lengths"][1][0] == 0
        and got["strata"] == ["outside"]
        and got["forecasts"] == _forecasts(proto_pre or "", [f"H{i}" for i in range(52, 59)]),
        "protocol": want,
        "results": got,
    }


R44_ROWS = {
    "base_seed": ("base seed", int),
    "bases": ("base settings", int),
    "anchored": ("base settings with reference readings", int),
    "levels": ("noise levels", _levels),
    "readings": ("readings per session", int),
    "train": ("sessions for an estimate", int),
    "few": ("sessions for the short estimate", int),
    "test": ("fresh sessions for the loss", int),
    "posterior": ("fresh sessions for the posterior", int),
    "score": ("sessions for the scores at the truth", int),
    "planned": ("simulated sessions behind a plan", int),
    "judge_width": ("width of the judge", float),
    "prior_sd": ("standard deviation of the prior", float),
    "shift": ("shift of the wrong guess", float),
    "design_digest": ("design digest", str),
}
R44_SIX_LEVELS = [0.35, 0.7, 1.4, 2.8, 5.6, 11.2]  # the digest covers the six levels of R40, of which three are run
R44_ARMS = ["few", "guess", "linear", "merged", "one-gaussian", "three", "wrong-guess"]


def r44_protocol_setting(text: str) -> dict:
    """Seed, base settings, levels, session counts, the two guesses and the digest of the R44 protocol."""
    return _setting_rows(text, R44_ROWS)


def r44_results_setting(results: dict) -> dict:
    """The R44 quantities as recorded, the digest recomputed, and what each cell ran."""
    st, cells = results["setting"], results["cells"]
    bases = st["bases"]
    design = {"levels": R44_SIX_LEVELS, "bases": bases}
    recomputed = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    counts = ("train", "few", "test", "posterior", "score", "planned")
    drawn = {b["index"]: b for b in bases}
    return {
        "base_seed": st["base_seed"],
        "bases": len(bases),
        "anchored": sum(bool(b["anchored"]) for b in bases),
        "levels": st["levels"],
        "readings": st["readings"],
        **{k: st["sessions"][k] for k in counts},
        "judge_width": st["judge_width"],
        "prior_sd": st["prior_sd"],
        "shift": st["shift"],
        "design_digest": st["design_digest"],
        "recomputed_digest": recomputed,
        "ran": sorted([c["base"], c["noise_factor"]] for c in cells),
        "ran_sessions": sorted({tuple(c["sessions"][k] for k in (*counts, "readings")) for c in cells}),
        "ran_arms": sorted({tuple(sorted(c["loss"])) for c in cells}),
        "truth_is_the_base_setting": all(c["truth"] == {n: drawn[c["base"]][n] for n in st["free"]} for c in cells),
        "free": st["free"],
        "guess": st["guess"],
        "test_levels": [st["level"], st["control_level"]],
        "tolerance": results["control"]["tolerance"],
        "dirty": results["provenance"]["dirty"],
        "strata": sorted({b["stratum"] for b in bases}),
        "forecasts": {hid: p["stated_probability"] for hid, p in sorted(results["predictions"].items())},
    }


def _c5_r44(proto_pre: str | None, results_text: str | None) -> dict:
    want = r44_protocol_setting(proto_pre or "")
    got = r44_results_setting(json.loads(results_text or "{}"))
    counts = tuple(want[k] for k in ("train", "few", "test", "posterior", "score", "planned", "readings"))
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["design_digest"]
        and got["ran"] == sorted([i, level] for i in range(want["bases"]) for level in want["levels"])
        and got["ran_sessions"] == [counts]
        and got["ran_arms"] == [tuple(sorted([*R44_ARMS, "nothing"]))]
        and got["truth_is_the_base_setting"]
        and got["free"] == ["k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var"]
        and list(got["guess"].values()) == [0.07, 0.045, 0.5, 0.25, 0.01]
        and got["test_levels"] == [0.05, 0.01]
        and got["tolerance"] == 0.01
        and got["dirty"] is False
        and got["strata"] == ["outside"]
        and got["forecasts"] == _forecasts(proto_pre or "", [f"H{i}" for i in range(59, 69)]),
        "protocol": want,
        "results": got,
    }


R45_ROWS = {
    "base_seed": ("base seed", int),
    "bases": ("base settings", int),
    "anchored": ("base settings with reference readings", int),
    "levels": ("noise levels", _levels),
    "readings": ("readings per session", int),
    "sessions": ("sessions for an estimate", int),
    "replicates": ("simulated data sets per check", int),
    "fresh": ("fresh sessions for the cost", int),
    "known_sessions": ("sessions of the exact test", int),
    "noise_common": ("factor on the noise of the common instrument", float),
    "noise_rare": ("factor on the noise of the rare instrument", float),
    "backaction": ("factor on the back-action of the common instrument", float),
    "returning": ("factor on bias_ar", float),
    "glitch_share": ("share of glitches", float),
    "glitch_size": ("size of a glitch", float),
    "gain": ("reading of a one with the wrong gain", float),
    "day": ("factor on the noise of one day", float),
    "gross": ("factor on the noise in the control", float),
    "design_digest": ("design digest", str),
}
R45_KINDS = ["right", "noise_common", "noise_rare", "backaction", "returning", "glitch", "gain", "day"]
R45_WRONG = {"noise_common": "noise:", "noise_rare": "noise:", "backaction": "backaction:", "returning": "bias_ar"}


def r45_protocol_setting(text: str) -> dict:
    """Seed, base settings, levels, session counts, the sizes of the errors and the digest of the R45 protocol."""
    return _setting_rows(text, R45_ROWS)


def _r45_parameter(cycle: list[str], kind: str) -> str:
    """The parameter that is wrong, found again from the plan."""
    if kind == "returning":
        return "bias_ar"
    ranked = sorted(set(cycle), key=lambda a: (cycle.count(a) if kind == "noise_rare" else -cycle.count(a), a))
    return R45_WRONG[kind] + ranked[0]


def r45_results_setting(results: dict) -> dict:
    """The R45 quantities as recorded, the digest recomputed, and what each cell ran."""
    st, cells = results["setting"], results["cells"]
    bases = st["bases"]
    design = {"levels": R44_SIX_LEVELS, "bases": bases}
    recomputed = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    drawn = {b["index"]: b for b in bases}
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var")
    return {
        "base_seed": st["base_seed"],
        "bases": len(bases),
        "anchored": sum(bool(b["anchored"]) for b in bases),
        **{k: st[k] for k in ("levels", "readings", "sessions", "replicates", "fresh", "known_sessions")},
        **{k: st["wrong"][k][2] for k in R45_WRONG},
        "glitch_share": st["glitch"][0],
        "glitch_size": st["glitch"][1],
        **{k: st[k] for k in ("gain", "day", "gross", "design_digest")},
        "recomputed_digest": recomputed,
        "ran": sorted([c["base"], c["kind"], c["noise_factor"]] for c in cells),
        "ran_sessions": sorted({(c["sessions"], c["readings"], len(c["simulated"])) for c in cells}),
        "truth_is_the_base_setting": all(c["truth"] == {n: drawn[c["base"]][n] for n in names} for c in cells),
        "the_wrong_parameter_was_tested": all(
            c["knowing"]["parameter"] == _r45_parameter(drawn[c["base"]]["long_cycle"], c["kind"])
            for c in cells
            if c["kind"] in R45_WRONG
        ),
        "free": st["free"],
        "guess": st["guess"],
        "test_levels": [st["alpha"], st["level"]],
        "dirty": results["provenance"]["dirty"],
        "strata": sorted({b["stratum"] for b in bases}),
        "forecasts": {hid: p["stated_probability"] for hid, p in sorted(results["predictions"].items())},
    }


def _c5_r45(proto_pre: str | None, results_text: str | None) -> dict:
    want = r45_protocol_setting(proto_pre or "")
    got = r45_results_setting(json.loads(results_text or "{}"))
    ran = [[i, "right", level] for i in range(want["bases"]) for level in want["levels"]]
    ran += [
        [i, kind, want["levels"][(i + j) % len(want["levels"])]]
        for i in range(want["bases"])
        for j, kind in enumerate(R45_KINDS)
        if j
    ]
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["design_digest"]
        and got["ran"] == sorted(ran)
        and got["ran_sessions"] == [(want["sessions"], want["readings"], want["replicates"])]
        and got["truth_is_the_base_setting"]
        and got["the_wrong_parameter_was_tested"]
        and got["free"] == ["k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var"]
        and list(got["guess"].values()) == [0.07, 0.045, 0.5, 0.25, 0.01]
        and got["test_levels"] == [0.05, 0.05]
        and got["dirty"] is False
        and got["strata"] == ["outside"]
        and got["forecasts"] == _forecasts(proto_pre or "", [f"H{i}" for i in range(69, 77)]),
        "protocol": want,
        "results": got,
    }


R46_ROWS = {
    "base_seed": ("base seed", int),
    "bases": ("base settings", int),
    "levels": ("noise levels", _levels),
    "readings": ("readings per session", int),
    "many": ("sessions for an estimate", int),
    "few": ("sessions for the small estimate", int),
    "information": ("sessions behind the information", int),
    "cut": ("largest error that counts", float),
    "backaction": ("factor on the back-action of precise", float),
    "noise": ("factor on the noise of precise", float),
    "design_digest": ("design digest", str),
}
R46_FIXED = {"mixed": "frppr", "other": "frfrp", "sharp": "ppppr"}


def r46_protocol_setting(text: str) -> dict:
    """Seed, base settings, levels, session counts, the sizes of the errors and the digest of the R46 protocol."""
    return _setting_rows(text, R46_ROWS)


def _r46_best(cell: dict, what: str) -> str:
    """The cycle with the smallest variance, found again from the recorded ones."""
    known = {c: v[what] for c, v in cell["information"].items() if v[what] is not None}
    return min(sorted(known), key=known.__getitem__)


def r46_results_setting(results: dict) -> dict:
    """The R46 quantities as recorded, the digest recomputed, and what each cell ran."""
    st, cells = results["setting"], results["cells"]
    bases = st["bases"]
    design = {"levels": R44_SIX_LEVELS, "bases": bases}
    recomputed = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    drawn = {b["index"]: b for b in bases}
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var")
    return {
        "base_seed": st["base_seed"],
        "bases": len(bases),
        **{k: st[k] for k in ("levels", "readings", "many", "few", "information", "cut", "design_digest")},
        "backaction": st["wrong"]["backaction"][1],
        "noise": st["wrong"]["noise"][1],
        "recomputed_digest": recomputed,
        "ran": sorted([c["base"], c["noise_factor"], bool(c["checks"])] for c in cells),
        "ran_fits": sorted({tuple(sorted(c["fits"])) for c in cells}),
        "ran_checks": sorted({tuple(sorted(c["checks"])) for c in cells if c["checks"]}),
        "cycles": sorted({len(c["information"]) for c in cells}),
        "truth_is_the_base_setting": all(c["truth"] == {n: drawn[c["base"]][n] for n in names} for c in cells),
        "plans_follow_the_rule": all(
            c["plans"]
            == {
                **R46_FIXED,
                "random": "".join(a[0] for a in drawn[c["base"]]["long_cycle"]),
                "chosen_all": _r46_best(c, "all"),
                "chosen_rates": _r46_best(c, "rates"),
            }
            for c in cells
        ),
        "wrong": [st["wrong"]["backaction"][0], st["wrong"]["noise"][0]],
        "free": st["free"],
        "guess": st["guess"],
        "test_levels": [st["alpha"], st["level"]],
        "dirty": results["provenance"]["dirty"],
        "strata": sorted({b["stratum"] for b in bases}),
        "forecasts": {hid: p["stated_probability"] for hid, p in sorted(results["predictions"].items())},
    }


def _c5_r46(proto_pre: str | None, results_text: str | None) -> dict:
    want = r46_protocol_setting(proto_pre or "")
    got = r46_results_setting(json.loads(results_text or "{}"))
    levels = want["levels"]
    ran = [[i, x, k == i % len(levels)] for i in range(want["bases"]) for k, x in enumerate(levels)]
    arms = (*R46_FIXED, "random", "chosen_all", "chosen_rates")
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["design_digest"]
        and got["ran"] == sorted(ran)
        and got["ran_fits"] == [tuple(sorted(f"{a}/{n}" for a in arms for n in (want["many"], want["few"])))]
        and got["ran_checks"]
        == [tuple(sorted(f"{k}/{a}" for k in ("right", "backaction", "noise") for a in ("mixed", "sharp")))]
        and got["cycles"] == [51]
        and got["truth_is_the_base_setting"]
        and got["plans_follow_the_rule"]
        and got["wrong"] == ["backaction:precise", "noise:precise"]
        and got["free"] == ["k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var"]
        and list(got["guess"].values()) == [0.07, 0.045, 0.5, 0.25, 0.01]
        and got["test_levels"] == [0.05, 0.05]
        and got["dirty"] is False
        and got["strata"] == ["outside"]
        and got["forecasts"] == _forecasts(proto_pre or "", [f"H{i}" for i in range(77, 84)]),
        "protocol": want,
        "results": got,
    }


def _c5_r39(proto_pre: str | None, results_text: str | None) -> dict:
    want = r39_protocol_setting(proto_pre or "")
    got = r39_results_setting(json.loads(results_text or "{}"))
    return {
        "pass": all(got[k] == v for k, v in want.items())
        and got["recomputed_digest"] == want["design_digest"]
        and got["scale"] == 1.0
        and got["ran_cells"] == {"L": got["grid"], "S": got["grid"]}
        and len(got["grid"]) == want["bases"] * len(want["levels"])
        and got["ran_noise"] == list(enumerate(want["levels"]))
        and got["ran_sessions"]
        == {"L": [want["sessions_l"]], "L_subset": [want["sessions_l_subset"]], "S": [want["sessions_s"]]}
        and got["subset_cells"] == [cell for cell in got["grid"] if cell[1] == len(want["levels"]) - 1]
        and got["plan_lengths"][0] == [want["readings_short"]]
        and len(got["plan_lengths"][1]) == 1
        and want["readings_long"] % got["plan_lengths"][1][0] == 0
        and got["predictions"] == [f"H{i}" for i in range(30, 42)],
        "protocol": want,
        "results": got,
    }


def _c5_r29(proto_pre: str | None, results_text: str | None) -> dict:
    want = protocol_setting(proto_pre or "")
    got = results_setting(json.loads(results_text or "{}"))
    n = len(want["sessions"])
    return {
        "pass": got["sessions"] == want["sessions"]
        and got["replications"] == [want["replications"]]
        and got["seeds"] == [want["seed_base"] + i for i in range(n)]
        and got["start_offset"] == [want["start_offset"]]
        and got["design"] == [want["design"]]
        and got["known_write"] == [want["known_write"]],
        "protocol": {**want, "design": list(want["design"])},
        "results": {**got, "design": [list(d) for d in got["design"]]},
    }


def _c5_r34(proto_pre: str | None, results_text: str | None) -> dict:
    want = r34_protocol_setting(proto_pre or "")
    got = r34_results_setting(json.loads(results_text or "{}"))
    return {
        "pass": got["grid"] == want["grid"]
        and got["horizon"] == want["horizon"]
        and got["points"] == got["distinct_points"] == want["points"],
        "protocol": want,
        "results": got,
    }


CHAINS = {
    "r29": {"prereg": PREREG, "protocol": PROTOCOL, "results": RESULTS, "setting": _c5_r29},
    "r33": {
        "prereg": "01048a6",
        "protocol": "docs/PL_FALSIFICATION_PROTOCOL.md",
        "results": "docs/PL_FALSIFICATION_RESULTS.json",
        "setting": None,
    },
    "r34": {
        "prereg": "f1eb353",
        "protocol": "docs/GAUSSIAN_PROTOCOL.md",
        "results": "docs/GAUSSIAN_GRID_RESULTS.json",
        "setting": _c5_r34,
    },
    "r37": {
        "prereg": "4d37fd3",
        "protocol": "docs/HYBRID_PROTOCOL.md",
        "results": "docs/HYBRID_RESULTS.json",
        "setting": _c5_r37,
    },
    "r38": {
        "prereg": "2c4d883",
        "protocol": "docs/HYBRID_BLIND_PROTOCOL.md",
        "results": "docs/HYBRID_BLIND_RESULTS.json",
        "setting": _c5_r38,
    },
    "r39": {
        "prereg": "1a5b211",
        "protocol": "docs/HYBRID_LADDER_PROTOCOL.md",
        "results": "docs/HYBRID_LADDER_RESULTS.json",
        "setting": _c5_r39,
    },
    "r40": {
        "prereg": "73b049b",
        "protocol": "docs/HYBRID_TRANSFER_PROTOCOL.md",
        "results": "docs/HYBRID_TRANSFER_RESULTS.json",
        "setting": _c5_r40,
    },
    "r41": {
        "prereg": "b9b597c",
        "protocol": "docs/HYBRID_CONTEST_PROTOCOL.md",
        "results": "docs/HYBRID_CONTEST_RESULTS.json",
        "setting": _c5_r41,
    },
    "r42": {
        "prereg": "9106a62",
        "protocol": "docs/HYBRID_MERGE_PROTOCOL.md",
        "results": "docs/HYBRID_MERGE_RESULTS.json",
        "setting": _c5_r42,
    },
    "r44": {
        "prereg": "96a924e0469f5af493643f86c9ac04333eb3375c",
        "protocol": "docs/HYBRID_FIT_PROTOCOL.md",
        "results": "docs/HYBRID_FIT_RESULTS.json",
        "setting": _c5_r44,
    },
    "r45": {
        "prereg": "38d665d34284464af6ec0eded76dacf04ed6bd70",
        "protocol": "docs/HYBRID_CHECK_PROTOCOL.md",
        "results": "docs/HYBRID_CHECK_RESULTS.json",
        "setting": _c5_r45,
    },
    "r46": {
        "prereg": "d7e5c1a16c8a7e9bb68c1332d87b715c7bd97575",
        "protocol": "docs/HYBRID_DESIGN_PROTOCOL.md",
        "results": "docs/HYBRID_DESIGN_RESULTS.json",
        "setting": _c5_r46,
    },
}


def verify(
    repo: Path,
    prereg: str,
    head: str = "HEAD",
    protocol: str = PROTOCOL,
    results: str = RESULTS,
    setting=_c5_r29,
) -> dict:
    checks: dict[str, dict] = {}
    try:
        pre = _git(repo, "rev-parse", "--verify", f"{prereg}^{{commit}}").strip()
    except GitError as exc:
        raise GitError(f"{exc}; {MISSING_HINT.format(pre=prereg)}") from exc
    head_sha = _git(repo, "rev-parse", "--verify", f"{head}^{{commit}}").strip()

    proto_pre = _show(repo, pre, protocol)
    checks["C1_protocol_registered_before_results"] = {
        "pass": proto_pre is not None and _show(repo, pre, results) is None,
        "protocol_in_registration_commit": proto_pre is not None,
        "results_in_registration_commit": _show(repo, pre, results) is not None,
    }

    added = _git(repo, "log", "--diff-filter=A", "--format=%H", head_sha, "--", results).split()
    res_commit = added[-1] if added else None
    descends = (
        res_commit is not None
        and res_commit != pre
        and _git(repo, "merge-base", "--is-ancestor", pre, res_commit, check=False) is not None
    )
    checks["C2_results_added_in_a_descendant"] = {"pass": descends, "results_commit": res_commit}

    frozen = {"registration": proto_pre, "head": _show(repo, head_sha, protocol)}
    if res_commit:
        frozen["results"] = _show(repo, res_commit, protocol)
    parts = {k: (None if v is None else _frozen(v)) for k, v in frozen.items()}
    checks["C3_frozen_protocol_unchanged"] = {
        "pass": parts["registration"] is not None and len({*parts.values()}) == 1,
        "identical": {k: v == parts["registration"] for k, v in parts.items()},
        "frozen_bytes": None if parts["registration"] is None else len(parts["registration"].encode()),
    }

    registered = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", pre).split()
    changed_registered, changed_other = [], []
    if res_commit:
        changed_registered = [
            f for f in registered if f != protocol and _show(repo, pre, f) != _show(repo, res_commit, f)
        ]
        between = _git(repo, "diff", "--name-only", pre, res_commit).split()
        changed_other = [f for f in between if f not in registered and f != results]
    checks["C4_registered_code_unchanged_at_run"] = {
        "pass": res_commit is not None and not changed_registered,
        "registered_files": registered,
        "registered_files_changed": changed_registered,
        "other_files_changed_before_results": changed_other,
    }

    not_checked = []
    if setting is None:
        not_checked.append("C5_setting_matches_protocol: no setting parser for this chain")
    else:
        c5 = {"pass": False}
        try:
            if res_commit:
                c5 = setting(proto_pre, _show(repo, res_commit, results))
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            c5 = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
        checks["C5_setting_matches_protocol"] = c5

    diagnosis = []
    anc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", pre, head_sha],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
    )
    if anc.returncode != 0:
        shallow = (_git(repo, "rev-parse", "--is-shallow-repository", check=False) or "").strip() == "true"
        if shallow:
            diagnosis.append(SHALLOW_HINT.format(pre=pre[:7], head=head_sha[:7]))
        elif anc.returncode == 1:
            diagnosis.append(SQUASH_HINT.format(pre=pre[:7], head=head_sha[:7]))
        else:
            err = anc.stderr.decode(errors="replace").strip()
            diagnosis.append(f"ancestry of {pre[:7]} and {head_sha[:7]} could not be determined: {err}")
    return {
        "schema": "ail-preregistration-check-v1",
        "registration_commit": pre,
        "head": head_sha,
        "protocol": protocol,
        "results": results,
        "checks": checks,
        "all_pass": all(c["pass"] for c in checks.values()) and not diagnosis,
        "diagnosis": diagnosis,
        "not_checked": not_checked,
        "limits": list(LIMITS),
    }


def verify_chain(repo: Path, chain: str, head: str = "HEAD") -> dict:
    c = CHAINS[chain]
    return {"chain": chain, **verify(repo, c["prereg"], head, c["protocol"], c["results"], c["setting"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--prereg", default=None, help="registration commit for the R29 files (legacy form)")
    ap.add_argument("--chain", choices=(*CHAINS, "all"), default=None)
    ap.add_argument("--head", default="HEAD")
    args = ap.parse_args(argv)
    if args.prereg is not None and args.chain is not None:
        ap.error("--prereg and --chain are exclusive")
    try:
        if args.chain == "all":
            reports = [verify_chain(Path(args.repo), c, args.head) for c in CHAINS]
            report = {
                "schema": "ail-preregistration-check-v1",
                "chains": reports,
                "all_pass": all(r["all_pass"] for r in reports),
            }
        elif args.chain is not None:
            report = verify_chain(Path(args.repo), args.chain, args.head)
        else:
            report = verify(Path(args.repo), args.prereg or PREREG, args.head)
    except GitError as exc:
        print(json.dumps({"schema": "ail-preregistration-check-v1", "all_pass": False, "error": str(exc)}))
        return 2
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
