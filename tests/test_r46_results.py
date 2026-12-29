"""R46: the registered run "which plan settles the parameters" -- verdicts, control, provenance, chain.

Independent lines of evidence about ``docs/HYBRID_DESIGN_RESULTS.json``:

* losses, ratios, sign tests, Holm, intervals, control and verdicts are derived again from the errors of the estimates
  and the p-values of the checks with code that shares nothing with the runner or with the package's statistics;
* one estimate and one check are recomputed from the registered streams with the public functions;
* the run happened at the registration commit on a clean tree with its files (from git);
* the ``r46`` chain passes the fail-closed verifier and fails at C5 for every way of breaking it tried here.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from fractions import Fraction
from math import comb, exp, fsum, log, sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/HYBRID_DESIGN_PROTOCOL.md"
RESULTS = "docs/HYBRID_DESIGN_RESULTS.json"
REGISTRATION = "d7e5c1a16c8a7e9bb68c1332d87b715c7bd97575"
RESULTS_COMMIT = "9fb06cd3c0905dfcb20667262378d399c061e824"

SEED = 4620261229
FIVE = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var")
RATES = ("k01", "k10", "bias_drift_var")
ARMS = ("mixed", "other", "sharp", "random", "chosen_all", "chosen_rates")
IDS = [f"H{i}" for i in range(77, 84)]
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
def _loss(cell: dict, arm: str, sessions: int, names) -> float:
    errors = cell["fits"][f"{arm}/{sessions}"]["errors"]
    return sum(min(9.0, errors[n] ** 2) for n in names) / len(names)


def _logs(cells: list[dict], over: tuple, under: tuple, names) -> list[float]:
    """One value per base setting: mean logarithm of the ratio of two losses."""
    groups: dict[int, list[float]] = {}
    for c in cells:
        groups.setdefault(c["base"], []).append(log(_loss(c, *over, names)) - log(_loss(c, *under, names)))
    return [fsum(v) / len(v) for v in groups.values()]


def _interval(x: list[float]) -> tuple[float, float, float]:
    mean = fsum(x) / len(x)
    half = Z * sqrt(fsum((v - mean) ** 2 for v in x) / (len(x) - 1) / len(x))
    return mean, mean - half, mean + half


def _sign(x: list[float]) -> tuple[int, int, Fraction]:
    up, down = sum(v > 0 for v in x), sum(v < 0 for v in x)
    tail = sum(comb(up + down, j) for j in range(min(up, down) + 1))
    return up, down, min(Fraction(1), Fraction(2 * tail, 2 ** (up + down)))


def _found(cells: list[dict], key: str) -> list[int]:
    return [int(c["checks"][key] <= 0.05) for c in cells if c["checks"]]


def _gap(cells: list[dict], kind: str) -> list[float]:
    return [float(a - b) for a, b in zip(_found(cells, f"{kind}/mixed"), _found(cells, f"{kind}/sharp"), strict=True)]


def evaluate(r: dict) -> dict:
    """Verdict and decisive figures of every prediction."""
    cells = r["cells"]
    right = sum(_found(cells, "right/mixed")) + sum(_found(cells, "right/sharp"))
    control = right <= 14 and _interval(_logs(cells, ("mixed", 8), ("mixed", 24), FIVE))[1] > 0
    out: dict = {}
    for h, rival, names, limit in (("H77", "chosen_all", FIVE, 1.25), ("H81", "chosen_rates", RATES, 1.5)):
        x = tuple(exp(v) for v in _interval(_logs(cells, ("mixed", 24), (rival, 24), names)))
        out[h] = (x[2] <= limit, x)
    signs = {
        "H78": _sign(_logs(cells, ("random", 24), ("mixed", 24), FIVE)),
        "H79": _sign(_logs(cells, ("sharp", 24), ("mixed", 24), FIVE)),
        "H80": _sign(_logs(cells, ("mixed", 8), ("sharp", 8), RATES)),
        "H82": _sign(_gap(cells, "backaction")),
    }
    going = True
    for left, h in zip((4, 3, 2, 1), sorted(signs, key=lambda k: signs[k][2]), strict=True):
        up, down, p = signs[h]
        going = going and p <= Fraction(1, 20 * left)
        out[h] = (going and up > down and up + down >= 8, (up, down, float(p)))
    noise = _interval(_gap(cells, "noise"))
    out["H83"] = (noise[1] >= -0.2, noise)
    names = {True: "CONFIRMED", False: "REFUTED"}
    return {h: (names[bool(ok)] if control else "VOID", figures) for h, (ok, figures) in sorted(out.items())}


# --------------------------------------------------------------------------- what the file says
def test_the_runner_and_the_independent_evaluation_agree():
    r = _stored()
    own, p = evaluate(r), r["predictions"]
    assert list(own) == IDS == sorted(p)
    assert {h: v for h, (v, _f) in own.items()} == {h: p[h]["verdict"] for h in IDS}
    for h, key in (("H77", "ratio"), ("H81", "ratio"), ("H83", "mixed_minus_sharp")):
        assert own[h][1] == pytest.approx([p[h][key][k] for k in ("mean", "low", "high")], rel=1e-9)
        assert p[h][key]["enough"]
    for h in ("H78", "H79", "H80", "H82"):
        t = p[h]["test"]
        assert own[h][1] == (t["as_predicted"], t["against"], pytest.approx(t["p_value"], rel=1e-9))


def test_the_stored_losses_follow_from_the_errors():
    for c in _stored()["cells"]:
        for arm in ARMS:
            for n in (24, 8):
                f = c["fits"][f"{arm}/{n}"]
                assert f["all"] == pytest.approx(_loss(c, arm, n, FIVE))
                assert f["rates"] == pytest.approx(_loss(c, arm, n, RATES))


def test_forecast_and_reported_figures():
    r = _stored()
    hits = [p["verdict"] == "CONFIRMED" for p in r["predictions"].values()]
    stated = [p["stated_probability"] for p in r["predictions"].values()]
    assert r["forecast"]["brier"] == pytest.approx(fsum((s - h) ** 2 for s, h in zip(stated, hits, strict=True)) / 7)
    cells = r["cells"]
    assert r["reported"]["rejected"] == {k: sum(_found(cells, k)) for k in r["reported"]["rejected"]}
    for arm in ARMS:
        for n in (24, 8):
            for what, names in (("all", FIVE), ("rates", RATES)):
                got = r["reported"]["losses"][f"{arm}/{n}"]["against_mixed"][what]
                own = [exp(v) for v in _interval(_logs(cells, (arm, n), ("mixed", n), names))]
                assert own == pytest.approx([got[k] for k in ("mean", "low", "high")], rel=1e-9)


def _sessions(dc, r: dict, base: int, level: int, cycle: str, purpose: int, change=()):
    model = dc.hb.model_of(dc.hc.cell_setting(r["setting"]["bases"][base], level))
    lab = dc.hf.with_parameters(model, dict(change)) if change else model
    plan = tuple({"f": "fast", "p": "precise", "r": "reference"}[x] for x in cycle) * 20
    seed = dc.stream_seed(SEED, base, level, purpose)
    return model, [(plan, dc.simulate_session(lab, plan, dc.stream_seed(seed, i)).readings) for i in range(24)]


def test_one_estimate_is_recomputed_from_the_registered_streams():
    r, dc = _stored(), _load("hybrid_design_campaign")
    c = next(x for x in r["cells"] if (x["base"], x["level"]) == (0, dc.LEVELS[0]))
    model, data = _sessions(dc, r, 0, c["level"], "frppr", 2)
    fit = dc.hf.fit_hybrid(dc.fc.guess_of(model), data[:8], likelihood="one-gaussian")
    for n in ("k01", "k10"):
        expected = c["fits"]["mixed/8"]["errors"][n]
        assert log(fit.values[n] / c["truth"][n]) == pytest.approx(expected, abs=0.02)


def test_one_check_is_recomputed_from_the_registered_streams():
    r, dc = _stored(), _load("hybrid_design_campaign")
    c = next(x for x in r["cells"] if x["base"] == 1 and x["checks"])
    model, _none = _sessions(dc, r, 1, c["level"], "frppr", 3)
    write = 2.5 * dc.hf.hybrid_parameters(model)["backaction:precise"]
    _model, data = _sessions(dc, r, 1, c["level"], "frppr", 3, {"backaction:precise": write}.items())
    again = dc.ck.check_hybrid(dc.fc.guess_of(model), data)
    assert log(again.p_value) == pytest.approx(log(c["checks"]["backaction/mixed"]), abs=0.05)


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
    dc = _load("hybrid_design_campaign")
    files = {"protocol": PROTOCOL} | {k: p.relative_to(ROOT).as_posix() for k, p in dc._files().items()}
    assert set(prov["sha256"]) == set(files) and len(files) >= 19
    for key, path in files.items():
        blob = _git("show", f"{REGISTRATION}:{path}", check=True).stdout
        assert prov["sha256"][key] == hashlib.sha256(blob).hexdigest(), path
    assert _git("rev-parse", f"{RESULTS_COMMIT}^", check=True).stdout.decode().strip() == REGISTRATION
    changed = _git("diff", "--name-only", REGISTRATION, RESULTS_COMMIT, check=True).stdout.decode().split()
    assert changed == [RESULTS]
    assert _git("show", f"{RESULTS_COMMIT}:{RESULTS}", check=True).stdout == (ROOT / RESULTS).read_bytes()


def test_verifier_passes_the_r46_chain():
    _need_history()
    report = _load("verify_preregistration").verify_chain(ROOT, "r46")
    assert report["all_pass"], json.dumps(report["checks"], indent=1)
    assert report["registration_commit"] == REGISTRATION and report["not_checked"] == []


BREAKS = {
    "seed": lambda r: r["setting"].update(base_seed=1),
    "dropped cell": lambda r: r["cells"].pop(),
    "repeated cell": lambda r: r["cells"].append(copy.deepcopy(r["cells"][0])),
    "other level": lambda r: r["cells"][9].update(noise_factor=2.8),
    "more sessions": lambda r: r["setting"].update(many=25),
    "larger cut": lambda r: r["setting"].update(cut=4.0),
    "other base": lambda r: r["setting"]["bases"][5].update(k01=0.5),
    "other truth": lambda r: r["cells"][7]["truth"].update(k10=0.5),
    "larger error": lambda r: r["setting"]["wrong"]["backaction"].__setitem__(1, 5.0),
    "other instrument": lambda r: r["setting"]["wrong"]["noise"].__setitem__(0, "noise:fast"),
    "other fixed plan": lambda r: r["cells"][4]["plans"].update(mixed="frfrp"),
    "other random plan": lambda r: r["cells"][4]["plans"].update(random="fffff"),
    "plan not the best": lambda r: r["cells"][4]["plans"].update(chosen_all="rrrrr"),
    "missing estimate": lambda r: r["cells"][0]["fits"].pop("sharp/8"),
    "missing check": lambda r: r["cells"][0]["checks"].pop("noise/sharp"),
    "no checks": lambda r: r["cells"][0].update(checks={}),
    "missing cycle": lambda r: r["cells"][0]["information"].pop("fffff"),
    "level of the checks": lambda r: r["setting"].update(alpha=0.1),
    "better guess": lambda r: r["setting"]["guess"].update(k01=0.1),
    "known start": lambda r: r["setting"]["free"].remove("prior_one"),
    "missing prediction": lambda r: r["predictions"].pop("H80"),
    "other forecast": lambda r: r["predictions"]["H81"].update(stated_probability=0.01),
    "dirty tree": lambda r: r["provenance"].update(dirty=True),
}


def _c5(results: dict) -> bool:
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    try:
        return _load("verify_preregistration")._c5_r46(text, json.dumps(results))["pass"]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return False  # what the verifier makes of it


def test_the_stored_results_pass_c5():
    assert _c5(_stored())


@pytest.mark.parametrize("name", BREAKS)
def test_every_change_of_the_setting_fails_c5(name):
    r = _stored()
    BREAKS[name](r)
    assert not _c5(r)


# ------------------------------------------------------------- what the texts say about the file
def _text(path: str) -> str:
    return " ".join((ROOT / path).read_text(encoding="utf-8").split())


def _outcome() -> str:
    return " ".join((ROOT / PROTOCOL).read_text(encoding="utf-8").split("## Outcome", 1)[1].split())


def _ratio(cells: list[dict], over: str, under: str, sessions: int, names) -> str:
    return "{:.2f} ({:.2f} to {:.2f})".format(
        *(exp(v) for v in _interval(_logs(cells, (over, sessions), (under, sessions), names)))
    )


def test_the_table_of_the_verdicts():
    r, text = _stored(), _outcome()
    own = evaluate(r)
    for h, (verdict, x) in own.items():
        said = {
            "H77": "ratio {:.2f} ({:.2f} to {:.2f})",
            "H81": "ratio {:.2f} ({:.2f} to {:.2f})",
            "H83": "{:.3f} ({:.3f} to {:.3f}); 53 against 53 of 64 found",
            "H82": "{} to {}, p = {:.2g}; 18 against 2 of 64 found",
        }.get(h, "{} to {}, p = {:.2g}")
        line = f"| {h} | {r['predictions'][h]['stated_probability']:.2f} | {verdict} | {said.format(*x)} |"
        assert line in text, line
    cells = r["cells"]
    found = {k: sum(_found(cells, k)) for k in ("backaction/mixed", "backaction/sharp", "noise/mixed", "noise/sharp")}
    assert list(found.values()) == [18, 2, 53, 53]
    assert sum(_found(cells, "right/mixed")) + sum(_found(cells, "right/sharp")) == 1
    f = r["forecast"]
    assert (round(f["expected"], 2), f["confirmed"], round(f["brier"], 3)) == (5.03, 6, 0.155)
    assert "expected 5.03 confirmations of seven; there are 6. Their Brier score is 0.155" in text


def test_the_table_of_the_arms_in_protocol_and_readme():
    cells, protocol, readme = _stored()["cells"], _outcome(), _text("README.md")
    rows = {
        "chosen_all": "chosen with the true parameters, for all five",
        "chosen_rates": "chosen with the true parameters, for the rates",
        "sharp": "four times precise, then reference",
        "random": "drawn at random",
    }
    for arm in ARMS[1:]:
        line = " | ".join(_ratio(cells, arm, "mixed", n, names) for n in (24, 8) for names in (FIVE, RATES))
        assert f"| `{arm}` | {line} |" in protocol
        assert arm == "other" or f"| {rows[arm]} | {line} |" in readme


def test_figures_computed_after_the_run():
    r, text = _stored(), _outcome()
    cells, findings = r["cells"], _text("docs/FINDINGS.md")
    square = {n: fsum(min(9.0, c["fits"]["mixed/24"]["errors"][n] ** 2) for c in cells) / 192 for n in FIVE}
    assert [round(square[n], 3) for n in FIVE] == [0.045, 0.047, 1.624, 0.823, 0.182]
    start = (square["prior_one"] + square["bias_prior_var"]) / fsum(square.values())
    assert round(start, 2) == 0.90 and "90 % of the loss" in text and "(90 % with `frppr`)" in findings
    with_reference = {b["index"] for b in r["setting"]["bases"] if "reference" in b["long_cycle"]}
    assert len(with_reference) == 32
    inside = [c for c in cells if c["base"] in with_reference]
    others = [c for c in cells if c["base"] not in with_reference]
    assert _ratio(others, "random", "mixed", 24, FIVE) == "1.90 (1.49 to 2.43)"
    assert _ratio(inside, "random", "mixed", 24, FIVE) == "1.32 (1.00 to 1.74)"
    assert _ratio(inside, "mixed", "chosen_rates", 24, RATES) == "1.58 (1.22 to 2.04)"
    assert _ratio(others, "mixed", "chosen_rates", 24, RATES) == "1.05 (0.79 to 1.40)"
    assert _ratio(cells, "sharp", "chosen_rates", 24, RATES) == "1.03 (0.89 to 1.21)"
    for figure in ("1.90 times", "(1.49 to 2.43)", "(1.00 to 1.74)", "1.58 (1.22 to 2.04)", "1.05 (0.79 to 1.40)"):
        assert figure in text, figure
    plans = [c["plans"]["chosen_all"] for c in cells]
    assert (len(set(plans)), plans.count("frppr")) == (42, 6)
    assert "42 different cycles in 192 cells, `mixed` in 6" in text


def test_planned_sessions_of_the_two_rivals():
    cells, texts = _stored()["cells"], (_outcome(), _text("docs/FINDINGS.md"))

    def planned(cycle: str, what: str) -> str:
        logs = [
            log(c["information"][cycle][what] / min(v[what] for v in c["information"].values() if v[what] is not None))
            for c in cells
        ]
        return f"{exp(fsum(logs) / len(logs)):.2f}"

    got = [planned(c, w) for c in ("frppp", "frppr") for w in ("all", "rates")]
    assert got == ["1.16", "1.33", "1.17", "1.56"]
    assert all("1.16 times the sessions of the best cycle" in t and "1.17 and 1.56" in t for t in texts)
