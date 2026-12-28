"""R42: the registered run "merging against sampling" -- verdicts, control, provenance, chain.

Independent lines of evidence about ``docs/HYBRID_MERGE_RESULTS.json``:

* zones, values per base setting, sign tests, Holm, median intervals, control and verdicts are derived
  again from the per-cell figures with code that shares nothing with the runner or with the
  package's statistics (exact rational arithmetic for the binomial tails);
* the stored base settings are the ones printed in the protocol before the run;
* one cell of campaign L and its pilot value are recomputed from the registered streams;
* the run happened at the registration commit on a clean tree with its files (from git);
* the ``r42`` chain passes the fail-closed verifier and fails at C5 for every way of breaking it tried here.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import platform
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from math import comb, erfc, fsum, isfinite, log2, log10, sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/HYBRID_MERGE_PROTOCOL.md"
RESULTS = "docs/HYBRID_MERGE_RESULTS.json"
REGISTRATION = "0" * 40
RESULTS_COMMIT = "0" * 40
FILES = {
    "protocol": PROTOCOL,
    "runner": "scripts/hybrid_merge_campaign.py",
    "r38_runner": "scripts/hybrid_blind.py",
    "r39_runner": "scripts/hybrid_ladder.py",
    "r40_runner": "scripts/hybrid_transfer.py",
    "r41_runner": "scripts/hybrid_contest.py",
    "journal": "scripts/run_journal.py",
    "point_mass_filter": "tests/_hybrid_grid.py",
    "gaussian": "src/atomic_information_lab/gaussian.py",
    "hybrid": "src/atomic_information_lab/hybrid.py",
    "hybrid_merge": "src/atomic_information_lab/hybrid_merge.py",
    "model": "src/atomic_information_lab/model.py",
    "paired": "src/atomic_information_lab/paired.py",
}
LEVELS = (0.35, 0.7, 1.4, 2.8, 5.6, 11.2)
SEED = 4220261228


# this file is older than the results; without them there is nothing to check (the line goes with the outcome commit)
if not (ROOT / RESULTS).exists():
    pytest.skip("the registered run has not produced its results yet", allow_module_level=True)


def _stored() -> dict:
    return json.loads((ROOT / RESULTS).read_text(encoding="utf-8"))


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------- the rules, written again
def _zone(ess: float, n: int) -> str:
    share = Fraction(ess) / n
    limits = ((Fraction(3, 8), "low"), (Fraction(9, 16), "band"), (Fraction(3, 4), "middle"))
    return next((name for limit, name in limits if share < limit), "high")


def _sign_p(positive: int, negative: int) -> Fraction:
    m = positive + negative
    tail = sum(comb(m, j) for j in range(min(positive, negative) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**m))


def _holm(p_values: list, alpha) -> list[bool]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    out = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        out[i] = True
    return out


def _median(xs: list[float]) -> tuple[float, float, float]:
    xs, k = sorted(xs), len(xs)
    rank = max(j for j in range(1, k // 2 + 1) if Fraction(2 * sum(comb(k, i) for i in range(j)), 2**k) <= 0.05)
    return (xs[k // 2] if k % 2 else (xs[k // 2 - 1] + xs[k // 2]) / 2), xs[rank - 1], xs[k - rank]


def _by_base(r: dict, value) -> dict[int, float]:
    """Mean of ``value(cell)`` over the cells of a base setting for which it is not None."""
    groups: dict[int, list[float]] = {}
    for c in r["campaigns"]["L"]["cells"]:
        v = value(c)
        if v is not None:
            groups.setdefault(c["base"], []).append(v)
    return {b: fsum(v) / len(v) for b, v in groups.items()}


def _error(r: dict, name: str, column: str = "current") -> dict[int, float]:
    return _by_base(r, lambda c: c["scores"][name][column])


def _advantage(r: dict, zone: str, n: int) -> dict[int, float]:
    pilot = {(c["base"], c["level"]): c["ess"][str(n)] for c in r["campaigns"]["P"]["cells"]}

    def value(c):
        if _zone(pilot[c["base"], c["level"]], n) != zone:
            return None
        return c["scores"][f"optimal-{4 * n}"]["current"] - c["scores"][f"discrete-{n}"]["current"]

    return _by_base(r, value)


def _sessions(r: dict, zone: str, n: int) -> dict[int, Fraction]:
    groups: dict[int, list[int]] = {}
    for c in r["campaigns"]["L"]["cells"]:
        total, ahead, behind = c["rule"][str(n)]["sessions_by_own_zone"][zone]
        g = groups.setdefault(c["base"], [0, 0])
        g[0] += total
        g[1] += ahead - behind
    return {b: Fraction(d, 2 * total) for b, (total, d) in groups.items() if total}


def _difference(a: dict, b: dict) -> dict:
    return {k: a[k] - b[k] for k in a}


def _tests(r: dict) -> dict[str, tuple[dict, int]]:
    e = {name: _error(r, name) for name in r["setting"]["filters"]}
    return {
        "merged/discrete-128": (_difference(e["discrete-128"], e["merged-w1"]), 1),
        "merged/optimal-512": (_difference(e["optimal-512"], e["merged-w1"]), 1),
        "one/discrete-128": (_difference(e["discrete-128"], e["one-gaussian"]), 1),
        "one/optimal-512": (_difference(e["optimal-512"], e["one-gaussian"]), 1),
        "cells/low/32": (_advantage(r, "low", 32), 1),
        "cells/low/128": (_advantage(r, "low", 128), 1),
        "cells/high/32": (_advantage(r, "high", 32), -1),
        "cells/high/128": (_advantage(r, "high", 128), -1),
        "cells/band/32": (_advantage(r, "band", 32), 1),
        "sessions/low/32": (_sessions(r, "low", 32), 1),
        "sessions/low/128": (_sessions(r, "low", 128), 1),
        "sessions/high/32": (_sessions(r, "high", 32), -1),
        "sessions/high/128": (_sessions(r, "high", 128), -1),
    }


MEMBERS = {
    "H52": ("merged/discrete-128", "merged/optimal-512"),
    "H54": ("one/discrete-128", "one/optimal-512"),
    "H55": ("cells/low/32", "cells/low/128"),
    "H56": ("cells/high/32", "cells/high/128"),
    "H57": ("cells/band/32",),
    "H58": ("sessions/low/32", "sessions/low/128", "sessions/high/32", "sessions/high/128"),
}


def _control(r: dict) -> tuple[bool, float]:
    ps, largest = [], 0.0
    cells = r["campaigns"]["L"]["cells"]
    for level in range(6):
        rows = [c for c in cells if c["level"] == level]
        assert len(rows) == 64
        for pick in (lambda c: c["calibration"], lambda c: c["y_minus_t"]["32"], lambda c: c["y_minus_t"]["128"]):
            z = fsum(pick(c)["mean"] for c in rows) / sqrt(fsum(pick(c)["std_error"] ** 2 for c in rows))
            largest = max(largest, abs(z))
            ps.append(erfc(abs(z) / sqrt(2.0)))
    assert len(ps) == 18
    differences = [c["probability"] for name in "GX" for c in r["campaigns"][name]["cells"]]
    return max(differences) <= 1e-6 and not any(_holm(ps, 0.01)), largest


def test_every_verdict_follows_from_the_cells_by_the_registered_rules():
    r = _stored()
    passed, _largest = _control(r)
    assert passed is r["control"]["pass"]
    tests, counts = _tests(r), {}
    for name, (values, _sign) in tests.items():
        counts[name] = (sum(v > 0 for v in values.values()), sum(v < 0 for v in values.values()))
    rejected = dict(zip(tests, _holm([_sign_p(*c) for c in counts.values()], Fraction(1, 20)), strict=True))
    counted = {}
    for hid, names in MEMBERS.items():
        assert set(r["predictions"][hid]["tests"]) == set(names)
        for name in names:
            stored, (positive, negative), sign = r["predictions"][hid]["tests"][name], counts[name], tests[name][1]
            assert (stored["positive"], stored["negative"]) == (positive, negative), name
            assert stored["base_settings"] == len(tests[name][0])
            assert stored["p_value"] == pytest.approx(float(_sign_p(positive, negative)), rel=1e-12)
            assert stored["holm_rejected"] is rejected[name]
            middle = _median([float(v) for v in tests[name][0].values()])[0]
            assert stored["median"] == pytest.approx(middle, rel=1e-9, abs=1e-15)
            against = rejected[name] and (positive - negative) * sign <= 0 and positive + negative >= 10
            assert stored["rejected_against_the_prediction"] is against
            counted[name] = rejected[name] and (positive - negative) * sign > 0 and positive + negative >= 10
    ok = {hid: all(counted[n] for n in names) for hid, names in MEMBERS.items()}
    own = _error(r, "merged-w1")
    assert (
        min(min(_error(r, name).values()) for name in r["setting"]["filters"]) > 1e-30
    )  # no error is raised to the floor
    for name in ("discrete-128", "optimal-512"):
        median, low, high = _median([log10(v / own[b]) for b, v in _error(r, name).items()])
        stored = r["predictions"]["H52"]["log10_gain"][name]
        assert [stored[k] for k in ("median", "low", "high")] == pytest.approx([median, low, high], rel=1e-9)
        ok["H52"] &= low >= 5.0
    narrow = _error(r, "merged-w0.5")
    median, low, high = _median([0.5 * log2(own[b] / narrow[b]) for b in own])
    stored = r["predictions"]["H53"]["order"]
    assert [stored[k] for k in ("median", "low", "high")] == pytest.approx([median, low, high], rel=1e-9)
    ok["H53"] = 3.5 <= low and high <= 4.5
    for hid, confirmed in ok.items():
        want = "VOID" if not passed else "CONFIRMED" if confirmed else "REFUTED"
        assert r["predictions"][hid]["verdict"] == want, hid
    assert set(ok) == set(r["predictions"]) == {f"H{i}" for i in range(52, 59)}


def test_forecast_score():
    r = _stored()
    ps = r["predictions"].values()
    brier = fsum((p["stated_probability"] - (p["verdict"] == "CONFIRMED")) ** 2 for p in ps) / len(ps)
    assert r["forecast"]["brier"] == pytest.approx(brier, rel=1e-12)


def test_no_figure_is_missing_or_not_a_number():
    def numbers(node):
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, list):
            for v in node:
                yield from numbers(v)
        elif isinstance(node, float):
            yield node

    assert all(isfinite(v) for v in numbers(_stored()))


def test_distances_to_the_point_mass_filter_support_the_reference():
    r = _stored()
    cells = r["campaigns"]["G"]["cells"]
    for name, stored in r["reported"]["mean_square_to_grid"].items():
        assert stored == pytest.approx(fsum(c["square_to_grid"][name] for c in cells) / len(cells), rel=1e-9)
    assert all(c["square_to_grid"]["reference"] <= c["probability"] ** 2 for c in cells)


def test_reported_errors_are_those_of_the_cells():
    r = _stored()
    for name in r["setting"]["filters"]:
        for column in ("current", "initial", "log_likelihood", "seconds"):
            v = list(_error(r, name, column).values())
            stored = r["reported"]["errors"][name][column]
            want = [fsum(v) / len(v), _median(v)[0], max(v)]
            assert [stored[k] for k in ("mean", "median", "largest")] == pytest.approx(want, rel=1e-9)


@pytest.mark.skipif(platform.system() != "Linux", reason="the path of the discrete filter depends on the last bit")
def test_one_cell_reproduces_from_the_current_code():
    """All sessions of one cell of campaign L with the registered streams, and its pilot value."""
    hm = _load("hybrid_merge_campaign")
    r = _stored()
    c = next(x for x in r["campaigns"]["L"]["cells"] if (x["base"], x["level"]) == (2, 3))
    st = hm.hc.cell_setting(r["setting"]["bases"][2], 3)
    pilot = hm._work(("P", 2, 3, 0, r["setting"]["sessions"]["P"], SEED, st))["rows"]
    ess = {n: fsum(x[n] for x in pilot) / len(pilot) for n in ("32", "128")}
    rows = hm._work(("L", 2, 3, 0, r["setting"]["sessions"]["L"], SEED, st))["rows"]
    got = hm.aggregate_l(rows, ess)
    for n in ("32", "128"):
        assert got["rule"][n]["pilot_ess"] == pytest.approx(c["rule"][n]["pilot_ess"], rel=1e-9)
        count = {zone: [0, 0, 0] for zone in ("low", "band", "middle", "high")}  # counted again
        for row in rows:
            sampled, discrete = (row["scores"][f]["current"] for f in (f"optimal-{4 * int(n)}", f"discrete-{n}"))
            for k, hit in enumerate((True, discrete < sampled, sampled < discrete)):
                count[_zone(row["ess"][n], int(n))][k] += hit
        assert count == c["rule"][n]["sessions_by_own_zone"]
    for name, score in got["scores"].items():
        rel = 1e-3 if name.startswith("merged") else 1e-7  # tiny differences of nearly equal numbers
        assert score["current"] == pytest.approx(c["scores"][name]["current"], rel=rel, abs=1e-18), name


def test_stored_base_settings_are_the_ones_printed_before_the_run():
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    number = r" ([^|]+) \|"
    rows = re.findall(r"^\| (\d+) \| (?:yes|no) \|" + number * 6, text, re.M)
    bases = _stored()["setting"]["bases"]
    assert len(rows) == len(bases) == 64
    for row, b in zip(rows, bases, strict=True):
        keys = ("index", "k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
        assert [float(x) for x in row] == [b[k] for k in keys]


# ------------------------------------------------------------------------- provenance and chain
def _git(*args: str, repo: Path = ROOT, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=check)


def _need_history() -> None:
    if _git("cat-file", "-e", f"{RESULTS_COMMIT}^{{commit}}").returncode != 0:
        pytest.skip("needs the full git history")


def test_results_were_produced_at_the_registration_commit_by_the_registered_files():
    _need_history()
    prov = _stored()["provenance"]
    assert prov["git_head"] == REGISTRATION and prov["dirty"] is False
    assert set(prov["sha256"]) == set(FILES)
    for key, path in FILES.items():
        blob = _git("show", f"{REGISTRATION}:{path}", check=True).stdout
        assert prov["sha256"][key] == hashlib.sha256(blob).hexdigest(), path
    assert _git("rev-parse", f"{RESULTS_COMMIT}^", check=True).stdout.decode().strip() == REGISTRATION
    changed = _git("diff", "--name-only", REGISTRATION, RESULTS_COMMIT, check=True).stdout.decode().split()
    assert changed == [RESULTS]
    assert _git("show", f"{RESULTS_COMMIT}:{RESULTS}", check=True).stdout == (ROOT / RESULTS).read_bytes()


def test_verifier_passes_the_r42_chain():
    _need_history()
    report = _load("verify_preregistration").verify_chain(ROOT, "r42")
    assert report["all_pass"], json.dumps(report["checks"], indent=1)
    assert report["registration_commit"] == REGISTRATION and report["not_checked"] == []


def _seed(r):
    r["setting"]["base_seed"] += 1


def _drop_cell(r):
    r["campaigns"]["L"]["cells"].pop()


def _repeated_cell(r):
    r["campaigns"]["L"]["cells"].append(copy.deepcopy(r["campaigns"]["L"]["cells"][0]))


def _pilot_hole(r):
    r["campaigns"]["P"]["cells"].pop(7)


def _control_hole(r):
    r["campaigns"]["G"]["cells"].pop(9)


def _fewer_sessions(r):
    r["campaigns"]["L"]["cells"][3]["sessions"] = 99


def _fewer_control_sessions(r):
    r["campaigns"]["X"]["cells"][3]["sessions"] = 1


def _other_base(r):
    r["setting"]["bases"][5]["k01"] *= 1.5


def _other_base_redigested(r):
    r["setting"]["bases"][5]["k01"] *= 1.5
    design = {"levels": r["setting"]["levels"], "bases": r["setting"]["bases"]}
    text = json.dumps(design, sort_keys=True, separators=(",", ":"))
    r["setting"]["design_digest"] = hashlib.sha256(text.encode()).hexdigest()


def _other_zone(r):
    rule = r["campaigns"]["L"]["cells"][0]["rule"]["32"]
    rule["zone"] = "band" if rule["zone"] != "band" else "low"


def _other_pilot_value(r):
    r["campaigns"]["L"]["cells"][0]["rule"]["128"]["pilot_ess"] += 1e-3


def _missing_filter(r):
    r["campaigns"]["L"]["cells"][0]["scores"].pop("one-gaussian")


def _coarser_reference(r):
    r["setting"]["reference_width"] = 0.5


def _missing_prediction(r):
    r["predictions"].pop("H57")


def _other_forecast(r):
    r["predictions"]["H56"]["stated_probability"] = 0.01


def _test_level(r):
    r["setting"]["level"] = 0.1


def _wider_tolerance(r):
    r["control"]["tolerance"] = 1e-3


def _dirty_tree(r):
    r["provenance"]["dirty"] = True


BREAKS = (
    _seed,
    _drop_cell,
    _repeated_cell,
    _pilot_hole,
    _control_hole,
    _fewer_sessions,
    _fewer_control_sessions,
    _other_base,
    _other_base_redigested,
    _other_zone,
    _other_pilot_value,
    _missing_filter,
    _coarser_reference,
    _missing_prediction,
    _other_forecast,
    _test_level,
    _wider_tolerance,
    _dirty_tree,
)


def _c5(results: dict) -> bool:
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    try:
        return _load("verify_preregistration")._c5_r42(text, json.dumps(results))["pass"]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return False  # what the verifier makes of it


def test_the_stored_results_pass_c5():
    assert _c5(_stored())


@pytest.mark.parametrize("broken", BREAKS, ids=lambda f: f.__name__.strip("_"))
def test_every_change_of_the_setting_fails_c5(broken):
    r = _stored()
    broken(r)
    assert not _c5(r)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_changed_rule_or_results_in_the_registration_fail(tmp_path):
    text = (ROOT / RESULTS).read_text(encoding="utf-8")
    protocol = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    softer = protocol.replace("both median gains at least 5", "both median gains at least 3")
    assert softer != protocol
    v = _load("verify_preregistration")
    for case, first, later in (
        ("clean", {PROTOCOL: protocol}, protocol),
        ("rule", {PROTOCOL: protocol}, softer),
        ("early", {PROTOCOL: protocol, RESULTS: text}, protocol),
    ):
        repo = tmp_path / case
        (repo / "docs").mkdir(parents=True)
        _git("init", "-q", repo=repo, check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
            _git("config", key, value, repo=repo, check=True)
        for step in (first, {PROTOCOL: later, RESULTS: text}):
            for path, content in step.items():
                (repo / path).write_text(content, encoding="utf-8", newline="")
            _git("add", "-A", repo=repo, check=True)
            _git("commit", "-q", "--allow-empty", "-m", "step", repo=repo, check=True)
        pre = _git("rev-parse", "HEAD~1", repo=repo, check=True).stdout.decode().strip()
        report = v.verify(repo, pre, "HEAD", PROTOCOL, RESULTS, v._c5_r42)
        failed = {k[:2] for k, c in report["checks"].items() if not c["pass"]}
        assert failed == {"clean": set(), "rule": {"C3"}, "early": {"C1", "C2"}}[case] | (failed & {"C4", "C5"})
        assert (failed == set()) is (case == "clean")
