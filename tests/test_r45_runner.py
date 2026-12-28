"""R45: runner of the campaign "does the estimated model fit" -- design, laboratories, rules, plumbing.

No test in this file estimates anything on a registered base setting. Decision rules are checked on
fabricated cells, the pipeline on pilot settings with shortened plans.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import random
import re
import subprocess
import sys
from math import fsum, sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_CHECK_PROTOCOL.md"
IDS = [f"H{i}" for i in range(69, 77)]


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cc = _load("hybrid_check_campaign")
hb, hc, hf, fc, ck = cc.hb, cc.hc, cc.hf, cc.fc, cc.ck


# ------------------------------------------------------------------------------------- the design
def test_seeds_and_base_settings_are_new():
    old = (fc.BASE_SEED, fc.PILOT_SEED, fc.hm.BASE_SEED, hc.BASE_SEED)
    drawn = [hc.draw_bases(s) for s in (cc.BASE_SEED, cc.PILOT_SEED, *old)]
    values = [b["k01"] * b["k10"] * b["bias_drift_var"] for group in drawn for b in group]
    assert len(set(values)) == len(values) == 6 * 64


def _frozen() -> str:
    text = PROTOCOL.read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")]


def test_protocol_and_runner_state_the_same_setting():
    bases = hc.draw_bases(cc.BASE_SEED)
    assert _load("verify_preregistration").r45_protocol_setting(PROTOCOL.read_text(encoding="utf-8")) == {
        "base_seed": cc.BASE_SEED,
        "bases": len(bases),
        "anchored": sum(b["anchored"] for b in bases),
        "levels": [hc.LEVELS[k] for k in cc.LEVELS],
        "readings": cc.READINGS,
        "sessions": cc.SESSIONS,
        "replicates": cc.REPLICATES,
        "fresh": cc.FRESH,
        "known_sessions": cc.KNOWN_SESSIONS,
        **{k: v[2] for k, v in cc.WRONG.items()},
        "glitch_share": cc.GLITCH[0],
        "glitch_size": cc.GLITCH[1],
        "gain": cc.GAIN,
        "day": cc.DAY,
        "gross": cc.GROSS,
        "design_digest": hc.design_digest(bases),
    }


def test_protocol_lists_the_drawn_base_settings():
    rows = re.findall(r"^\| (\d+) \| (yes|no) \| (.+) \|\r?$", _frozen(), re.M)
    assert len(rows) == 64
    keys = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    for (index, anchored, rest), b in zip(rows, hc.draw_bases(cc.BASE_SEED), strict=True):
        cells = [x.strip() for x in rest.split("|")]
        assert int(index) == b["index"] and (anchored == "yes") is b["anchored"]
        assert [float(x) for x in cells[:6]] == [b[k] for k in keys]
        assert cells[6:] == [" ".join(x[0] for x in b["long_cycle"])]


def test_protocol_and_runner_state_the_same_rules():
    rows = re.findall(r"^\| (H\d+) \| (.+?) \| (.+?) \| ([^|]+) \|\r?$", _frozen(), re.M)
    assert [r[0] for r in rows] == IDS == sorted(cc.FORECAST)
    assert {r[0]: float(r[3]) for r in rows} == cc.FORECAST
    rule = {r[0]: r[2] for r in rows}
    assert rule["H69"].endswith(f"ends at most at {cc.SIMULATED_MOST}")
    assert rule["H70"].endswith(f"ends at most at {cc.QUICK_MOST}")
    assert rule["H71"] == rule["H72"] == "the sign test counts"
    assert rule["H73"].endswith(f"begins at least at {cc.POWER_LOSS}")
    assert rule["H74"].endswith(f"at least {cc.RELATIVE:g}") and rule["H75"].endswith(
        f"begins at least at {cc.NAMED:g}"
    )
    assert rule["H76"].endswith(f"ends at most at {cc.MISSED:g} nats per session")
    text = " ".join(_frozen().split())
    for phrase in (
        "All checks reject at 0.05",
        "Holm family at level 0.05",
        "at least 8 base settings",
        "need at least 30 values",
        f"at most {cc.KNOWN_LIMIT} times",
        "640 cells",
    ):
        assert phrase in text, phrase
    assert (cc.ALPHA, cc.LEVEL, fc.MIN_CLUSTERS, fc.MIN_BASES) == (0.05, 0.05, 8, 30)


def test_the_limit_of_the_exact_test_and_of_h69():
    from math import comb

    def tail(k: int) -> float:
        return fsum(comb(192, j) * 0.05**j * 0.95 ** (192 - j) for j in range(k, 193))

    assert round(tail(cc.KNOWN_LIMIT + 1), 4) == 3e-4
    ends = [fc._share([i < h for i in range(192)])["high"] for h in (13, 14)]
    assert ends[0] <= cc.SIMULATED_MOST < ends[1]


# --------------------------------------------------------------------------------- the laboratories
def _setting():
    base = hc.draw_bases(cc.PILOT_SEED)[0]
    return hb.model_of(hc.cell_setting(base, 2)), tuple(base["long_cycle"])


def test_errors_sit_in_instruments_the_plan_uses():
    model = hb.DEFAULT
    plan = ("reference", "precise", "precise", "fast", "fast")
    assert [cc.instrument(model, plan, w) for w in ("common", "rare", "sees")] == ["fast", "reference", "fast"]
    plan = ("reference",) * 3 + ("precise",) * 2
    assert [cc.instrument(model, plan, w) for w in ("common", "rare", "sees")] == ["reference", "precise", "precise"]
    verifier = _load("verify_preregistration")
    for b in hc.draw_bases(cc.BASE_SEED):
        for kind in cc.WRONG:
            name = cc.wrong_parameter(model, tuple(b["long_cycle"]) * 20, kind)
            assert name == verifier._r45_parameter(b["long_cycle"], kind)
            assert ":" not in name or name.split(":")[1] in b["long_cycle"]


def test_laboratories_differ_from_the_model_in_the_stated_way_only():
    model, cycle = _setting()
    known = hf.hybrid_parameters(model)
    for kind, (_name, _which, factor) in cc.WRONG.items():
        lab = hf.hybrid_parameters(cc.laboratory(model, cycle, kind, 3))
        name = cc.wrong_parameter(model, cycle, kind)
        assert {n for n in known if lab[n] != known[n]} == {name} and lab[name] == factor * known[name]
    assert cc.laboratory(model, cycle, "day", 1) == cc.laboratory(model, cycle, "right", 0) == model
    odd = cc.laboratory(model, cycle, "day", 0)
    assert [a.noise_var / b.noise_var for a, b in zip(odd.actions, model.actions, strict=True)] == [2.0] * 3


def test_glitches_and_gain_change_the_readings_as_stated():
    model, plan = hb.DEFAULT, ("fast", "precise", "fast", "reference") * 5000
    noise = {a.name: sqrt(a.noise_var) for a in model.actions}
    s = cc.simulate_session(model, plan, 7)
    assert cc.readings(model, plan, "right", 0, 7) == s.readings
    moved = [
        (y - x) / noise[a] for y, x, a in zip(cc.readings(model, plan, "glitch", 0, 7), s.readings, plan, strict=True)
    ]
    sizes = [round(m, 6) for m in moved if m != 0.0]
    assert set(sizes) == {-4.0, 4.0} and 150 < len(sizes) < 250 and 60 < sizes.count(4.0) < 140
    gained = cc.readings(model, plan, "gain", 0, 7)
    for y, x, bit, a in zip(gained, s.readings, s.states, plan, strict=True):
        assert y == pytest.approx(x - (0.15 if bit and a == "fast" else 0.0))


# --------------------------------------------------------------------------------- decision rules
def _cell(base, kind, *, quick=0.5, simulated=0.5, first=0.5, score=0.5, knowing=0.5, cost=0.1, named=True, sims=None):
    nominal = dict.fromkeys(ck.DEPARTURES[:-1], first) | {"assumption": score}
    c = {
        "base": base,
        "level": cc.LEVELS[base % 3],
        "kind": kind,
        "converged": True,
        "at_edge": [],
        "unfinished": 0,
        "seconds": 1.0,
        "measures": {n: {"nominal": p, "p_value": 0.5, "where": "x" if named else "y"} for n, p in nominal.items()},
        "p_quick": quick,
        "p_simulated": simulated,
        "simulated": sims or [0.5] * 19,
    }
    if kind in cc.WRONG:
        c["knowing"] = {"parameter": "x", "p_value": knowing}
    if kind in (*cc.WRONG, "right"):
        c["cost"] = cost
    if kind == "right":
        c |= {"p_known": 0.5, "p_gross": 1e-9}
    return c


def _campaign(**changes) -> list[dict]:
    """Everything as predicted: errors are found by the quick check, those outside not by the score tests."""
    out = []
    for b in range(64):
        for level in cc.LEVELS:
            out.append(_cell(b, "right", quick=0.01 if b % 20 == 0 else 0.5) | {"level": level})
        for kind in cc.WRONG:
            found = (b + len(kind)) % 4 != 0
            p = 0.01 if found else 0.5
            out.append(_cell(b, kind, quick=p, simulated=p, score=p / 7, knowing=0.01, cost=0.5 if found else 0.12))
        for kind in cc.OUTSIDE:
            out.append(_cell(b, kind, quick=0.01, simulated=0.01, first=0.001))
    for c in out:
        for key, change in changes.items():
            change(c) if key == "every" or c["kind"] in key.split("__") else None
    return out


def _verdicts(cells) -> dict:
    return {hid: p["verdict"] for hid, p in cc.decide(cells)["predictions"].items()}


def test_a_campaign_as_predicted_confirms_everything():
    assert _verdicts(_campaign()) == dict.fromkeys(IDS, "CONFIRMED")


def _hit(share, key="p_simulated"):
    rng = random.Random(1)
    return lambda c: c.update({key: 0.04 if rng.random() < share else 0.5})


@pytest.mark.parametrize(
    ("hid", "changes"),
    [
        ("H69", {"right": _hit(0.15)}),
        ("H70", {"right": lambda c: c.update(simulated=[0.05 / 7.1] * 2 + [0.5] * 17)}),
        (
            "H71",
            {"noise_common__noise_rare__backaction__returning": lambda c: c["measures"]["mean"].update(nominal=1e-4)},
        ),
        ("H72", {"glitch__gain__day": lambda c: c["measures"]["assumption"].update(nominal=0.04)}),
        ("H73", {"glitch__gain": lambda c: c.update(p_quick=0.06)}),
        ("H74", {"backaction__returning": lambda c: c.update(p_quick=0.5, p_simulated=0.5, cost=0.12)}),
        ("H75", {"noise_common__noise_rare": lambda c: c["measures"]["assumption"].update(where="y")}),
        ("H76", {"returning": lambda c: c.update(cost=0.9)}),
    ],
)
def test_every_prediction_can_fail_alone(hid, changes):
    verdicts = _verdicts(_campaign(**changes))
    assert verdicts.pop(hid) == "REFUTED" and set(verdicts.values()) == {"CONFIRMED"}


@pytest.mark.parametrize("key", ["p_known", "p_gross"])
def test_a_failed_control_voids_every_verdict(key):
    cells = _campaign()
    right = [c for c in cells if c["kind"] == "right"]
    if key == "p_gross":
        right[5][key] = 0.06
    else:
        for c in right[: cc.KNOWN_LIMIT]:
            c[key] = 0.05
        assert cc.decide(cells)["control"]["pass"]
        right[-1][key] = 0.05
    d = cc.decide(cells)
    assert not d["control"]["pass"] and set(_verdicts(cells).values()) == {"VOID"}
    assert {p["verdict_without_control"] for p in d["predictions"].values()} == {"CONFIRMED"}


def test_the_checks_at_their_limits():
    c = _cell(0, "backaction", quick=0.05, simulated=0.05, first=0.05 / 6, score=0.05, knowing=0.05)
    assert all(cc.rejects(c, k) for k in ("quick", "simulated", "without_scores", "scores_only", "knowing"))
    c = _cell(0, "backaction", quick=0.051, simulated=0.1, first=0.051 / 6, score=0.051, knowing=0.051)
    assert not any(cc.rejects(c, k) for k in ("quick", "simulated", "without_scores", "scores_only", "knowing"))
    assert cc.quick([0.5, 0.01, 0.2]) == pytest.approx(0.03) and cc.quick([0.5] * 7) == 1.0


def test_fewer_than_thirty_base_settings_decide_nothing_about_intervals():
    v = _verdicts([c for c in _campaign() if c["base"] < 29])
    assert v["H70"] == v["H73"] == "REFUTED" and v["H71"] == "CONFIRMED"


# --------------------------------------------------------------------------------------- the pipeline
@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Two pilot base settings with short sessions, once in one process and once in two."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cc, "SESSIONS", 4)
        mp.setattr(cc, "FRESH", 5)
        mp.setattr(cc, "KNOWN_SESSIONS", 2)
        mp.setattr(hc, "LONG_REPEAT", 4)
        folder = tmp_path_factory.mktemp("r45")
        bases = hc.draw_bases(cc.PILOT_SEED)[:2]
        one = cc.run(cc.PILOT_SEED, bases, folder / "a.journal", 1)
        again = cc.run(cc.PILOT_SEED, bases, folder / "a.journal", 2)
    return one, again


def test_the_small_campaign_is_complete_and_restartable(small):
    one, again = small
    assert one["cells"] == again["cells"] and one["predictions"] == again["predictions"]
    assert len(one["cells"]) == 2 * (3 + 7) and json.dumps(one, allow_nan=False)
    assert one["status"].startswith("exploration")
    kinds = [c["kind"] for c in one["cells"] if c["base"] == 0]
    assert kinds == ["right"] * 3 + list(cc.KINDS[1:])
    for c in one["cells"]:
        assert c["noise_factor"] == hc.LEVELS[c["level"]] and len(c["simulated"]) == cc.REPLICATES
        nominal = [m["nominal"] for m in c["measures"].values()]
        assert c["p_quick"] == min(1.0, 7.0 * min(nominal))
        assert c["p_simulated"] == (1 + sum(p <= min(nominal) for p in c["simulated"])) / 20
        assert ("cost" in c) is (c["kind"] not in cc.OUTSIDE) and ("knowing" in c) is (c["kind"] in cc.WRONG)
        if "knowing" in c:
            assert c["knowing"]["ratio"] > -1e-3  # the wider model contains the narrower one


def test_the_knowing_test_against_the_public_estimator():
    model, cycle = _setting()
    plan = cycle * 8
    data = tuple((plan, cc.readings(model, plan, "noise_common", i, 100 + i)) for i in range(8))
    fit = hf.fit_hybrid(fc.guess_of(model), data, likelihood="one-gaussian")
    fitted = hf.with_parameters(model, fit.values)
    got = cc.knowing(model, plan, "noise_common", data, fitted)
    wide = hf.fit_hybrid(
        cc.laboratory(model, plan, "noise_common", 0), data, (*cc.FREE, got["parameter"]), likelihood="one-gaussian"
    )
    assert got["ratio"] == pytest.approx(2.0 * (wide.log_likelihood - fit.log_likelihood), abs=2e-3)


# --------------------------------------------------------------------------------------- the exploration
REGISTRATION = "38d665d34284464af6ec0eded76dacf04ed6bd70"


def _explored() -> dict:
    return json.loads((ROOT / "docs" / "HYBRID_CHECK_EXPLORATION.json").read_text(encoding="utf-8"))


def test_no_registered_base_setting_was_explored():
    r = _explored()
    assert r["setting"]["base_seed"] == cc.PILOT_SEED != cc.BASE_SEED and not r["provenance"]["dirty"]
    assert r["setting"]["bases"] == hc.draw_bases(cc.PILOT_SEED)[: cc.EXPLORE_BASES]
    # the module as it was registered; ``suspects`` was added after the run
    path = f"{REGISTRATION}:src/atomic_information_lab/hybrid_check.py"
    module = subprocess.run(["git", "-C", str(ROOT), "show", path], capture_output=True, check=True).stdout
    assert r["provenance"]["sha256"]["hybrid_check"] == hashlib.sha256(module).hexdigest()


def test_protocol_quotes_the_exploration_as_stored():
    r = _explored()
    p, text = cc.decide(copy.deepcopy(r["cells"]))["predictions"], _frozen()
    checks = ("quick", "simulated", "without_scores", "scores_only", "knowing")
    for kind in cc.KINDS:
        rows = [c for c in r["cells"] if c["kind"] == kind]
        counts = [sum(cc.rejects(c, k) for c in rows) if k != "knowing" or kind in cc.WRONG else "–" for k in checks]
        assert f"| `{kind}` | {len(rows)} | " + " | ".join(map(str, counts)) + " | " in text
    level, gap, cost = (
        p[h][k] for h, k in (("H70", "rejected"), ("H73", "quick_minus_simulated"), ("H76", "cost_of_the_missed"))
    )
    for hid, d in (("H70", level), ("H73", gap), ("H76", cost)):
        assert f"* {hid}: {d['mean']:.3f} ({d['low']:.3f} to {d['high']:.3f})" in text
    assert f"* H69: {p['H69']['rejected']['hits']} of {p['H69']['rejected']['cells']} right" in text
    assert f"* H75: {p['H75']['named_right']['hits']} of {p['H75']['named_right']['cells']} named" in text
    found = p["H74"]["rejected"]
    assert f"* H74: {found['quick']} against {found['knowing']} of {p['H74']['cells']}" in text
