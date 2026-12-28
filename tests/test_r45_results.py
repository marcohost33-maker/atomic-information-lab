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
REGISTRATION = "38d665d34284464af6ec0eded76dacf04ed6bd70"
RESULTS_COMMIT = "c210f693b7928ca6abf8f64c4dd3a094e6630b6d"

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


def _registered_check(monkeypatch):
    """``hybrid_check.py`` as it was registered: it wrote the file and has been corrected since."""
    path = f"{REGISTRATION}:src/atomic_information_lab/hybrid_check.py"
    code = subprocess.run(["git", "-C", str(ROOT), "show", path], capture_output=True, check=True).stdout
    name = "atomic_information_lab._registered_hybrid_check"
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    monkeypatch.setitem(sys.modules, name, module)
    exec(compile(code, path, "exec"), module.__dict__)
    return module


def _cell_again(check, cc, kind: str, base: int):
    """The registered cell and the quick check of the same readings, drawn again from their streams."""
    r = _stored()
    c = next(x for x in r["cells"] if x["kind"] == kind and x["base"] == base)
    st = cc.hc.cell_setting(r["setting"]["bases"][base], c["level"])
    model, plan = cc.hb.model_of(st), tuple(st["long_cycle"]) * 20
    ar = next(b["bias_ar"] for b in r["setting"]["bases"] if b["index"] == base)
    lab = cc.hf.with_parameters(model, {"bias_ar": (0.97 if kind == "returning" else 1.0) * ar})
    where = (base, c["level"], KINDS.index(kind))
    data = [(plan, cc.simulate_session(lab, plan, cc.stream_seed(SEED, 1, *where, i)).readings) for i in range(24)]
    return c, check.check_hybrid(cc.fc.guess_of(model), data)


@pytest.mark.parametrize(("base", "edge", "z", "p"), [(4, [], 1e-3, 1e-2), (3, ["bias_prior_var"], 1e-2, 5e-2)])
def test_one_cell_is_recomputed_from_the_registered_streams(base, edge, z, p, monkeypatch):
    """With the registered module. The second cell is one of the 35 in which its step was too small."""
    c, again = _cell_again(_registered_check(monkeypatch), _load("hybrid_check_campaign"), "returning", base)
    assert c["at_edge"] == edge
    assert again.p_value == pytest.approx(c["p_quick"], rel=p)
    assert {d.name: d.where for d in again.departures} == {n: m["where"] for n, m in c["measures"].items()}
    assert again.score_tests == pytest.approx(c["score_tests"], abs=z)


def test_the_one_cell_the_corrected_slopes_change():
    """The registered step for ``bias_ar`` was too large; every other measure is the same."""
    cc = _load("hybrid_check_campaign")
    c, again = _cell_again(cc.ck, cc, "returning", 1)
    assert round(c["p_quick"], 3) == 0.061 and round(again.p_value, 3) == 0.032
    assert again.largest.where == c["measures"]["assumption"]["where"] == "bias_ar"
    assert "a returning offset (base setting 1, p = 0.032 instead of 0.061)" in _outcome()
    for d in again.departures[:-1]:
        assert d.nominal == pytest.approx(c["measures"][d.name]["nominal"], rel=1e-6)


# ------------------------------------------------------------- what the texts say about the file
def _text(path: str) -> str:
    return " ".join((ROOT / path).read_text(encoding="utf-8").split())


def _outcome() -> str:
    return " ".join((ROOT / PROTOCOL).read_text(encoding="utf-8").split("## Outcome", 1)[1].split())


def _suspects(cell: dict) -> list[str]:
    """The rule of ``HybridCheck.suspects`` written again."""
    z = cell["score_tests"]
    if 7 * cell["measures"]["assumption"]["nominal"] > 0.05:
        return []
    return [n for n in z if max(v * v for v in z.values()) - z[n] ** 2 <= Z * Z]


def _count(cells: list[dict], check: str) -> int:
    return sum(_says(c)[check] for c in cells)


def _of(cells: list[dict], *kinds: str) -> list[dict]:
    return [c for c in cells if c["kind"] in kinds]


def test_the_table_of_the_outcome():
    r, text = _stored(), _outcome()
    own = evaluate(r)
    for h, (verdict, _figures) in own.items():
        assert f"| {h} | {r['predictions'][h]['stated_probability']:.2f} | {verdict} |" in text
    assert "| 8 of 192, 4.2 % (1.8 to 8.0) |" in text and own["H69"][1] == (8, 192)
    assert "| {:.4f} ({:.4f} to {:.4f}) |".format(*own["H70"][1]) in text
    for h in ("H71", "H72"):
        assert "{} to {}, p = ".format(*own[h][1]) in text
    assert "| {:.3f} ({:.3f} to {:.3f}) |".format(*own["H73"][1]) in text
    assert "| {} against {} of 256, ratio 0.80 |".format(*own["H74"][1]) in text
    assert "| {} of {}, 86.6 % (80.3 to 91.5) |".format(*own["H75"][1]) in text
    assert "| {:.3f} ({:.3f} to {:.3f}) over 99 cells |".format(*own["H76"][1]) in text


def test_the_table_of_the_kinds_in_protocol_and_readme():
    cells, protocol, readme = _stored()["cells"], _outcome(), _text("README.md")
    rows = {"right": "right", "glitch": "1 % of the readings off by 4 standard deviations"}
    rows |= {"noise_common": "noise variance of the most used instrument 1.25 times the assumed one"}
    rows |= {"noise_rare": "noise variance of the least used instrument 1.5 times"}
    rows |= {"backaction": "back-action of the most used instrument 2.5 times"}
    rows |= {"returning": "`bias_ar` 0.97 times: the offset returns to zero faster"}
    rows |= {"gain": "the most used instrument shows a one as 0.85"}
    rows |= {"day": "one session of 24 with twice the noise variance"}
    for kind in KINDS:
        group = _of(cells, kind)
        quick, simulated = _count(group, "quick"), _count(group, "simulated")
        halves = f"{_count(group, 'without_scores')} | {_count(group, 'scores_only')}"
        knowing = _count(group, "knowing") if kind in WRONG else ""
        line = f"| `{kind}` | {len(group)} | {quick} | {simulated} | {halves} | {knowing} |"
        assert " ".join(line.split()) in protocol
        line = f"| {rows[kind]} | {len(group)} | {quick} | {simulated} | {knowing} |"
        assert " ".join(line.split()) in readme


def test_figures_quoted_in_the_findings():
    cells, text = _stored()["cells"], _text("docs/FINDINGS.md")
    right, inside, outside = _of(cells, "right"), _of(cells, *WRONG), _of(cells, *OUTSIDE)
    found = [c for c in inside if _says(c)["quick"]]
    assert (_count(right, "simulated"), _count(right, "quick")) == (8, 4)
    assert f"Quick rejects {_count(inside + outside, 'quick')} of 448 wrong laboratories" in text
    assert f"a new estimate every time {_count(inside + outside, 'simulated')}," in text
    assert f"{_count(inside, 'without_scores')} of 256 wrong assumptions are found instead of {len(found)}" in text
    back = _of(cells, "returning")
    assert f"in {_count(back, 'without_scores')} of 64 instead of {_count(back, 'quick')}" in text
    pair = _count(outside, "scores_only"), _count(outside, "quick")
    assert "{} of 192 errors outside the parameters instead of {}".format(*pair) in text
    day = _of(cells, "day")
    assert f"an odd day in {_count(day, 'scores_only')} of 64 instead of {_count(day, 'quick')}" in text
    alone = _count(inside, "scores_only"), _count(right, "scores_only")
    assert "{} of 256, at {} of 192 right laboratories".format(*alone) in text
    costs = [c["cost"] for c in inside if not _says(c)["quick"]]
    assert len(costs) == 99 and "0.212 nats per fresh session (0.175 to 0.249), twice the 0.11" in text
    assert fsum(costs) / 99 == pytest.approx(0.212, abs=5e-4)
    assert fsum(c["cost"] for c in right) / 192 == pytest.approx(0.11, abs=5e-3)


def test_suspects_post_hoc():
    """Added after the run: the figures of the rule in the texts, and the package against the rule written again."""
    from atomic_information_lab.hybrid_check import Departure, HybridCheck

    r = _stored()
    cells, protocol, findings, readme = r["cells"], _outcome(), _text("docs/FINDINGS.md"), _text("README.md")
    for c in cells:
        parts = [Departure(n, m["value"], m["nominal"], None, m["where"]) for n, m in c["measures"].items()]
        said = HybridCheck(tuple(parts), c["score_tests"], 0.0, 0.05, True, 0, 0, (), {}, (), True, 24, 2400).suspects
        assert list(said) == _suspects(c)
    top = {}
    for kind in WRONG:
        group = [c for c in _of(cells, kind) if _says(c)["quick"]]
        top[kind] = sum(c["measures"]["assumption"]["where"] == c["knowing"]["parameter"] for c in group), len(group)
    assert top == {"noise_common": (42, 43), "noise_rare": (45, 45), "backaction": (2, 22), "returning": (47, 47)}
    assert "By kind it is 42 of 43, 45 of 45 and 47 of 47, and 2 of 22 for the back-action" in protocol
    assert "in 136 of 157 cells" in findings and "(2 of 22)" in findings and "2 of 22 such cells" in readme
    named = [c for c in _of(cells, *WRONG) if _says(c)["quick"] and _suspects(c)]
    hits = sum(c["knowing"]["parameter"] in _suspects(c) for c in named)
    assert (len(named), hits, sum(len(_suspects(c)) for c in named)) == (153, 151, 174)
    outside = [c for c in _of(cells, *OUTSIDE) if _says(c)["quick"]]
    assert (len(outside), sum(bool(_suspects(c)) for c in outside)) == (113, 17)
    assert "in 153 of the 157" in protocol and "in 151, and it names 174 parameters in these 153 cells" in protocol
    assert "Of the 113 rejected cells" in protocol and "innocent parameter in 17." in protocol
    assert "151 of the 153 cells in which it is not empty, with 174 names in all; of 113 errors" in findings


def test_the_cells_in_which_the_step_was_too_small():
    ends = [any(v < 1e-6 for n, v in c["values"].items() if n != "prior_one") for c in _stored()["cells"]]
    assert sum(ends) == 35 and "In 35 of the 640 cells a variance was estimated at the lower end" in _outcome()


def test_two_instruments_leave_one_ratio_of_back_actions():
    r = _stored()
    two = {b["index"] for b in r["setting"]["bases"] if set(b["long_cycle"]) == {"fast", "precise"}}
    pairs = [c for c in _of(r["cells"], "backaction") if c["base"] in two]
    for c in pairs:
        z = c["score_tests"]
        assert z["backaction:fast"] == pytest.approx(-z["backaction:precise"], abs=1e-3)
    found = [c for c in pairs if _says(c)["quick"]]
    gaps = [abs(1.0 + c["score_tests"]["backaction:fast"] / c["score_tests"]["backaction:precise"]) for c in found]
    assert len(found) == 13 and "(13 of the 22 cells)" in _outcome() and max(gaps) < 1.3e-5
    assert not any(c["measures"]["assumption"]["where"] == c["knowing"]["parameter"] for c in found)
    assert "in all 13 it was the wrong one" in _outcome()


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
