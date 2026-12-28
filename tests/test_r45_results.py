"""R45: the registered run "does the estimated model fit its readings" -- verdicts, control, provenance, chain.

Independent lines of evidence about ``docs/HYBRID_CHECK_RESULTS.json``:

* p-values of all five checks, sign tests, Holm, intervals, control and verdicts are derived again from the measures of
  the cells with code that shares nothing with the runner or with the package's statistics;
* one cell is recomputed from the registered streams with the public functions, and its nominal p-values with
  ``statistics.NormalDist``;
* the run happened at the registration commit on a clean tree with its files (from git);
* the ``r45`` chain passes the fail-closed verifier and fails at C5 for every way of breaking it tried here.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from fractions import Fraction
from math import comb, fsum, sqrt
from pathlib import Path
from statistics import NormalDist

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/HYBRID_CHECK_PROTOCOL.md"
RESULTS = "docs/HYBRID_CHECK_RESULTS.json"
REGISTRATION = "0" * 40
RESULTS_COMMIT = "0" * 40
if not (ROOT / RESULTS).exists():
    pytest.skip("the registered run has not produced its results yet", allow_module_level=True)

SEED = 4520261228
KINDS = ("right", "noise_common", "noise_rare", "backaction", "returning", "glitch", "gain", "day")
WRONG, OUTSIDE = KINDS[1:5], KINDS[5:]
MEASURES = ("mean", "spread", "serial", "extreme", "instrument", "session", "assumption")
IDS = [f"H{i}" for i in range(69, 77)]
Z = 1.959963984540054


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
def _says(cell: dict) -> dict[str, bool]:
    """The verdicts of all checks on one cell."""
    p = [cell["measures"][m]["nominal"] for m in MEASURES]
    better = 1 + sum(q <= min(p) for q in cell["simulated"])
    out = {
        "quick": 7 * min(p) <= 0.05,
        "simulated": Fraction(better, 1 + len(cell["simulated"])) <= Fraction(1, 20),
        "without_scores": 6 * min(p[:6]) <= 0.05,
        "scores_only": p[6] <= 0.05,
    }
    if "knowing" in cell:  # chi-square with one degree of freedom
        out["knowing"] = max(0.0, cell["knowing"]["ratio"]) >= Z * Z
    return out


def _mean_interval(x: list[float]) -> tuple[float, float, float]:
    mean = fsum(x) / len(x)
    half = Z * sqrt(fsum((v - mean) ** 2 for v in x) / (len(x) - 1) / len(x))
    return mean, mean - half, mean + half


def _at_most(hits: int, n: int, p: float) -> float:
    return fsum(comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(hits + 1))


def _ends_at_most_at(hits: int, n: int, limit: float) -> bool:
    """The exact 95 % interval of a share ends at most at ``limit``: so few hits would be rare there."""
    return _at_most(hits, n, limit) <= 0.025


def _begins_at_least_at(hits: int, n: int, limit: float) -> bool:
    return _at_most(n - hits, n, 1.0 - limit) <= 0.025


def _bases(cells: list[dict], value) -> list[float]:
    groups: dict[int, list[float]] = {}
    for c in cells:
        groups.setdefault(c["base"], []).append(value(c))
    return [fsum(v) / len(v) for v in groups.values()]


def _sign(cells: list[dict], more: str, less: str) -> tuple[int, int, Fraction]:
    sums: dict[int, int] = {}
    for c in cells:
        says = _says(c)
        sums[c["base"]] = sums.get(c["base"], 0) + says[more] - says[less]
    up, down = sum(v > 0 for v in sums.values()), sum(v < 0 for v in sums.values())
    tail = sum(comb(up + down, j) for j in range(min(up, down) + 1))
    return up, down, min(Fraction(1), Fraction(2 * tail, 2 ** (up + down)))


def evaluate(r: dict) -> dict:
    """Verdict and decisive figures of every prediction."""
    cells = r["cells"]
    right = [c for c in cells if c["kind"] == "right"]
    inside = [c for c in cells if c["kind"] in WRONG]
    outside = [c for c in cells if c["kind"] in OUTSIDE]
    control = sum(c["p_known"] <= 0.05 for c in right) <= 21 and all(c["p_gross"] <= 0.05 for c in right)
    out: dict = {}
    rejected = sum(_says(c)["simulated"] for c in right)
    out["H69"] = (_ends_at_most_at(rejected, len(right), 0.115), (rejected, len(right)))
    level = _mean_interval(_bases(right, lambda c: sum(7 * q <= 0.05 for q in c["simulated"]) / len(c["simulated"])))
    out["H70"] = (level[2] <= 0.05, level)
    signs = {"H71": _sign(inside, "quick", "without_scores"), "H72": _sign(outside, "quick", "scores_only")}
    first = min(signs, key=lambda h: signs[h][2])
    for h, (up, down, p) in signs.items():
        holm = signs[first][2] <= Fraction(1, 40) and (h == first or p <= Fraction(1, 20))
        out[h] = (holm and up > down and up + down >= 8, (up, down, float(p)))
    gap = _mean_interval(_bases(inside + outside, lambda c: float(_says(c)["quick"] - _says(c)["simulated"])))
    out["H73"] = (gap[1] >= -0.05, gap)
    found = [c for c in inside if _says(c)["quick"]]
    known = sum(_says(c)["knowing"] for c in inside)
    out["H74"] = (len(found) >= 0.7 * known, (len(found), known))
    named = sum(c["measures"]["assumption"]["where"] == c["knowing"]["parameter"] for c in found)
    out["H75"] = (_begins_at_least_at(named, len(found), 0.75), (named, len(found)))
    missed = _mean_interval([c["cost"] for c in inside if not _says(c)["quick"]])
    out["H76"] = (missed[2] <= 0.3, missed)
    names = {True: "CONFIRMED", False: "REFUTED"}
    return {h: (names[bool(ok)] if control else "VOID", figures) for h, (ok, figures) in out.items()}


# --------------------------------------------------------------------------- what the file says
def test_the_runner_and_the_independent_evaluation_agree():
    r = _stored()
    own = evaluate(r)
    p = r["predictions"]
    assert sorted(own) == IDS == sorted(p)
    assert {h: v for h, (v, _f) in own.items()} == {h: p[h]["verdict"] for h in IDS}
    assert own["H69"][1] == (p["H69"]["rejected"]["hits"], p["H69"]["rejected"]["cells"])
    for h, key in (("H70", "rejected"), ("H73", "quick_minus_simulated"), ("H76", "cost_of_the_missed")):
        assert own[h][1] == pytest.approx([p[h][key][k] for k in ("mean", "low", "high")], abs=1e-12)
        assert p[h][key]["base_settings"] >= 30
    for h in ("H71", "H72"):
        t = p[h]["test"]
        assert own[h][1] == (t["as_predicted"], t["against"], pytest.approx(t["p_value"], rel=1e-9))
    assert own["H74"][1] == (p["H74"]["rejected"]["quick"], p["H74"]["rejected"]["knowing"])
    assert own["H75"][1] == (p["H75"]["named_right"]["hits"], p["H75"]["named_right"]["cells"])


def test_the_stored_p_values_of_the_checks():
    for c in _stored()["cells"]:
        says = _says(c)
        assert says["quick"] is (c["p_quick"] <= 0.05) and says["simulated"] is (c["p_simulated"] <= 0.05)
        if "knowing" in c:
            assert says["knowing"] is (c["knowing"]["p_value"] <= 0.05)


def test_nominal_p_values_follow_from_the_values():
    """The largest of ``n`` normal variables, computed with ``statistics.NormalDist`` where that is exact enough."""
    r = _stored()
    plans = {b["index"]: len(set(b["long_cycle"])) for b in r["setting"]["bases"]}
    for c in r["cells"]:
        counts = (1, 1, 1, 2400, 2 * plans[c["base"]], 48, 7)
        for name, n in zip(MEASURES, counts, strict=True):
            m = c["measures"][name]
            if m["value"] < 5.0:
                single = 2.0 * NormalDist().cdf(-m["value"])
                assert m["nominal"] == pytest.approx(1.0 - (1.0 - single) ** n, rel=1e-6, abs=1e-12)
        tests = c["score_tests"]
        assert len(tests) == 7 and c["measures"]["assumption"]["value"] == max(map(abs, tests.values()))


def test_forecast_and_reported_figures():
    r = _stored()
    hits = [p["verdict"] == "CONFIRMED" for p in r["predictions"].values()]
    stated = [p["stated_probability"] for p in r["predictions"].values()]
    assert r["forecast"]["brier"] == pytest.approx(fsum((s - h) ** 2 for s, h in zip(stated, hits, strict=True)) / 8)
    for kind in KINDS:
        rows = [c for c in r["cells"] if c["kind"] == kind]
        got = r["reported"]["kinds"][kind]
        assert got["cells"] == len(rows) == (192 if kind == "right" else 64)
        assert got["rejected"] == {k: sum(_says(c)[k] for c in rows) for k in got["rejected"]}


def test_one_cell_is_recomputed_from_the_registered_streams():
    cc = _load("hybrid_check_campaign")
    r = _stored()
    c = next(x for x in r["cells"] if x["kind"] == "returning" and x["base"] == 3)
    st = cc.hc.cell_setting(r["setting"]["bases"][3], c["level"])
    model, plan = cc.hb.model_of(st), tuple(st["long_cycle"]) * 20
    ar = next(b["bias_ar"] for b in r["setting"]["bases"] if b["index"] == 3)
    lab = cc.hf.with_parameters(model, {"bias_ar": 0.97 * ar})
    where = (3, c["level"], KINDS.index("returning"))
    data = [(plan, cc.simulate_session(lab, plan, cc.stream_seed(SEED, 1, *where, i)).readings) for i in range(24)]
    again = cc.ck.check_hybrid(cc.fc.guess_of(model), data)
    assert again.p_value == pytest.approx(c["p_quick"], rel=1e-3)
    assert {d.name: d.where for d in again.departures} == {n: m["where"] for n, m in c["measures"].items()}
    assert again.score_tests == pytest.approx(c["score_tests"], abs=1e-3)


# ------------------------------------------------------------------------- provenance and chain
def _git(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=check)


def _need_history() -> None:
    if _git("cat-file", "-e", f"{RESULTS_COMMIT}^{{commit}}").returncode != 0:
        pytest.skip("needs the full git history")


def test_results_were_produced_at_the_registration_commit_by_the_registered_files():
    _need_history()
    prov = _stored()["provenance"]
    assert prov["git_head"] == REGISTRATION and prov["dirty"] is False
    cc = _load("hybrid_check_campaign")
    files = {"protocol": PROTOCOL} | {k: p.relative_to(ROOT).as_posix() for k, p in cc._files().items()}
    assert set(prov["sha256"]) == set(files) and len(files) >= 19
    for key, path in files.items():
        blob = _git("show", f"{REGISTRATION}:{path}", check=True).stdout
        assert prov["sha256"][key] == hashlib.sha256(blob).hexdigest(), path
    assert _git("rev-parse", f"{RESULTS_COMMIT}^", check=True).stdout.decode().strip() == REGISTRATION
    changed = _git("diff", "--name-only", REGISTRATION, RESULTS_COMMIT, check=True).stdout.decode().split()
    assert changed == [RESULTS]
    assert _git("show", f"{RESULTS_COMMIT}:{RESULTS}", check=True).stdout == (ROOT / RESULTS).read_bytes()


def test_verifier_passes_the_r45_chain():
    _need_history()
    report = _load("verify_preregistration").verify_chain(ROOT, "r45")
    assert report["all_pass"], json.dumps(report["checks"], indent=1)
    assert report["registration_commit"] == REGISTRATION and report["not_checked"] == []


def _wrong(r, i=0):
    return [c for c in r["cells"] if c["kind"] in WRONG][i]


BREAKS = {
    "seed": lambda r: r["setting"].update(base_seed=1),
    "dropped cell": lambda r: r["cells"].pop(),
    "repeated cell": lambda r: r["cells"].append(copy.deepcopy(r["cells"][0])),
    "other kind": lambda r: _wrong(r).update(kind="right"),
    "other level": lambda r: r["cells"][9].update(noise_factor=2.8),
    "fewer sessions": lambda r: r["cells"][3].update(sessions=23),
    "fewer replicates": lambda r: r["cells"][3]["simulated"].pop(),
    "other base": lambda r: r["setting"]["bases"][5].update(k01=0.5),
    "other truth": lambda r: r["cells"][7]["truth"].update(k10=0.5),
    "other parameter": lambda r: _wrong(r, 2)["knowing"].update(parameter="noise:none"),
    "larger error": lambda r: r["setting"]["wrong"]["backaction"].__setitem__(2, 5.0),
    "more glitches": lambda r: r["setting"].update(glitch=[0.05, 4.0]),
    "level of the checks": lambda r: r["setting"].update(alpha=0.1),
    "better guess": lambda r: r["setting"]["guess"].update(k01=0.1),
    "known start": lambda r: r["setting"]["free"].remove("prior_one"),
    "missing prediction": lambda r: r["predictions"].pop("H72"),
    "other forecast": lambda r: r["predictions"]["H76"].update(stated_probability=0.01),
    "dirty tree": lambda r: r["provenance"].update(dirty=True),
}


def _c5(results: dict) -> bool:
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    try:
        return _load("verify_preregistration")._c5_r45(text, json.dumps(results))["pass"]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return False  # what the verifier makes of it


def test_the_stored_results_pass_c5():
    assert _c5(_stored())


@pytest.mark.parametrize("name", BREAKS)
def test_every_change_of_the_setting_fails_c5(name):
    r = _stored()
    BREAKS[name](r)
    assert not _c5(r)
