"""R39: runner of the noise ladder -- design, decision rules, plumbing.

No test in this file runs a filter on a registered base setting. The design is checked on the
parameters it draws, the decision rules on fabricated aggregates, the per-session function on
the default model (its figures are public since R37) and the whole pipeline on pilot settings
with shortened plans, of which only the structure is looked at.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

import pytest

from atomic_information_lab.hybrid import DEFAULT_HYBRID_MODEL, HybridModel, particle_filter, simulate_session
from atomic_information_lab.paired import stream_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_LADDER_PROTOCOL.md"


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hl = _load("hybrid_ladder")
hb = hl.hb  # the module object the runner itself uses (other test files load their own copy)
explore = _load("hybrid_ladder_explore")
IDS = [f"H{i}" for i in range(30, 42)]
BASES = (0, 1, 2, 3, 8, 9, 10, 11)
LEVELS = (0.5, 1.0, 2.0, 4.0, 8.0)


# ------------------------------------------------------------------------------------- the design
def _draw_again(base: int, index: int) -> dict:
    """The sampling rule of R38 without noise factor and lag, written out again (not imported)."""
    rng = random.Random(stream_seed(base, 0, index))

    def four(v):
        return float(f"{v:.4g}")

    def log_uniform(low, high):
        return four(low * (high / low) ** rng.random())

    anchored = index < 8
    st = {"index": index, "anchored": anchored}
    st["k01"] = log_uniform(0.07 / 3.0, 0.07 * 3.0)
    st["k10"] = log_uniform(0.045 / 3.0, 0.045 * 3.0)
    st["prior_one"] = four(0.2 + 0.6 * rng.random())
    st["bias_prior_var"] = log_uniform(0.25 / 4.0, 0.25 * 4.0)
    st["bias_drift_var"] = log_uniform(0.01 / 10.0, 0.01 * 10.0)
    walk = rng.random() < 0.5
    ar = four(0.9 + 0.1 * rng.random())
    st["bias_ar"] = 1.0 if walk else ar
    rng.random()  # the noise factor of R38: drawn, so that the plans stay those of the R38 rule, and dropped

    def plan(length, min_target):
        while True:
            names = []
            for _ in range(length):
                u = rng.random()
                if anchored:
                    names.append("fast" if u < 0.4 else ("precise" if u < 0.7 else "reference"))
                else:
                    names.append("fast" if u < 0.6 else "precise")
            targets = sum(n != "reference" for n in names)
            if targets >= min_target and (not anchored or "reference" in names):
                return names

    st["short_plan"] = plan(10, 5)
    st["long_cycle"] = plan(4, 2)
    return st


def test_base_settings_follow_the_declared_rule():
    bases = hl.draw_bases()
    assert hl.BASE_INDICES == BASES and hl.LEVELS == LEVELS
    assert bases == hl.draw_bases() == [_draw_again(hl.BASE_SEED, i) for i in BASES]
    assert [b["index"] for b in bases] == list(BASES)
    assert [b["anchored"] for b in bases] == [True] * 4 + [False] * 4
    for b in bases:
        assert "noise_factor" not in b and "lag" not in b
        assert len(b["short_plan"]) == 10 and len(b["long_cycle"]) == 4
        assert ("reference" in b["short_plan"]) == ("reference" in b["long_cycle"]) == b["anchored"]
        assert 0.07 / 3 * 0.9995 <= b["k01"] <= 0.21 * 1.0005 and 0.001 * 0.9995 <= b["bias_drift_var"] <= 0.1 * 1.0005


def test_a_cell_is_its_base_setting_with_the_noise_of_its_level():
    base = hl.draw_bases(hl.PILOT_SEED)[5]
    for level, factor in enumerate(LEVELS):
        st = hl.cell_setting(base, level)
        assert {k: v for k, v in st.items() if k != "noise_factor"} == base and st["noise_factor"] == factor
        model = hb.model_of(st)
        assert type(model) is HybridModel
        assert (model.k01, model.k10, model.prior_one, model.bias_prior_var, model.bias_drift_var, model.bias_ar) == (
            base["k01"],
            base["k10"],
            base["prior_one"],
            base["bias_prior_var"],
            base["bias_drift_var"],
            base["bias_ar"],
        )
        for a, b in zip(model.actions, DEFAULT_HYBRID_MODEL.actions, strict=True):
            assert a.noise_var == b.noise_var * factor
            assert (a.name, a.backaction, a.reads_reference) == (b.name, b.backaction, b.reads_reference)
    assert [hl.cell_name(8, level) for level in range(5)] == ["s08/x0.5", "s08/x1", "s08/x2", "s08/x4", "s08/x8"]


def test_seeds_are_new_and_the_digest_sees_any_change():
    seeds = [hl.BASE_SEED, hl.PILOT_SEED, explore.SEED, hb.BASE_SEED, hb.PILOT_SEED, hb.R37_SEED]
    assert len(set(seeds)) == len(seeds)
    bases, pilot = hl.draw_bases(), hl.draw_bases(hl.PILOT_SEED)
    old = [hl.strip(st) for st in hb.draw_settings()]
    assert all(a["k01"] != b["k01"] for a, b in zip(bases, pilot, strict=True))
    assert all(a["k01"] != o["k01"] for a in bases for o in old)  # none of the twelve settings of R38
    digest = hl.design_digest(bases)
    assert re.fullmatch(r"[0-9a-f]{64}", digest) and digest != hl.design_digest(pilot)
    changed = copy.deepcopy(bases)
    changed[3]["long_cycle"][0] = "fast" if changed[3]["long_cycle"][0] != "fast" else "precise"
    assert hl.design_digest(changed) != digest


def _frozen() -> str:
    return PROTOCOL.read_text(encoding="utf-8").split("\n## Deviations")[0]


def _protocol_rows() -> dict:
    return {
        m.group(1).strip(): m.group(2).strip() for m in re.finditer(r"^\| ([^|]+) \| ([^|]+) \|\r?$", _frozen(), re.M)
    }


def test_protocol_and_runner_state_the_same_setting():
    rows = _protocol_rows()
    bases = hl.draw_bases()
    assert int(rows["base seed"]) == hl.BASE_SEED
    assert int(rows["base settings"]) == len(bases) == 8
    assert int(rows["base settings with reference readings"]) == sum(b["anchored"] for b in bases) == 4
    assert tuple(float(x) for x in rows["noise levels"].split(",")) == hl.LEVELS
    for name, label in (
        ("L", "sessions campaign L, per cell"),
        ("L_subset", "sessions campaign L with the two large filters, per cell of the highest level"),
        ("S", "sessions campaign S, per cell"),
    ):
        assert int(rows[label]) == hl.SESSIONS[name], label
    assert int(rows["readings short plan"]) == hb.SHORT_READINGS
    assert int(rows["readings long plan"]) == hb.CYCLE_READINGS * hb.LONG_REPEAT
    assert rows["design digest"] == hl.design_digest(bases)


def test_protocol_lists_the_drawn_base_settings():
    letters = {"f": "fast", "p": "precise", "r": "reference"}
    numbers, plan = r" \| ".join([r"([^|]+)"] * 6), r"([fpr ]+)"
    pattern = rf"^\| (\d+) \| (yes|no) \| {numbers} \| {plan} \| {plan} \|\r?$"
    listed = []
    for m in re.finditer(pattern, _frozen(), re.M):
        listed.append(
            {
                "index": int(m.group(1)),
                "anchored": m.group(2) == "yes",
                **{
                    key: float(m.group(3 + j))
                    for j, key in enumerate(("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar"))
                },
                "short_plan": [letters[c] for c in m.group(9).split()],
                "long_cycle": [letters[c] for c in m.group(10).split()],
            }
        )
    assert listed == hl.draw_bases()


def test_protocol_and_runner_state_the_same_probabilities_and_thresholds():
    frozen = _frozen()
    stated = {m.group(1): float(m.group(2)) for m in re.finditer(r"^\| (H\d+) \|.*\| ([0-9.]+) \|\r?$", frozen, re.M)}
    assert stated == hl.FORECAST and list(stated) == IDS
    rule = {
        m.group(1): m.group(2) for m in re.finditer(r"^\| (H\d+) \| [^|]+ \| ([^|]+) \| [0-9.]+ \|\r?$", frozen, re.M)
    }
    assert list(rule) == IDS
    # the numbers of the rules as the runner computes them for the registered design
    assert hl.need(hl.REVERSED_SHARE, 8) == 5 and "at least five of the eight" in rule["H31"]
    assert hl.need(hl.ADVANTAGE_SHARE, 16) == 15 and "at least 15 of the 16" in rule["H32"]
    assert hl.need(hl.EQUAL_SHARE, 40) == 34 and "at least 34 of the 40" in rule["H33"]
    assert hl.RANK_LIMIT == -0.95 and "-0.95" in rule["H34"]
    assert hl.THRESHOLD == (9, 16) and hl.need(hl.RULE_SHARE["64"], 40) == 36
    assert "below 36" in rule["H35"] and "at least 36 of the 40" in rule["H35"]
    assert (
        hl.need(hl.RULE_SHARE["16"], 40) == 34 and "below 9" in rule["H36"] and "at least 34 of the 40" in rule["H36"]
    )
    assert hl.SAFE == (1, 4) and hl.SAFE_RATIO == 2.0 and hl.need(hl.SAFE_MIN_SHARE, 40) == 8
    assert "at most 16" in rule["H37"] and "at most 4" in rule["H37"] and "at least 2" in rule["H37"]
    assert "at least eight cells" in rule["H37"]
    assert (
        (hl.BRIER_Z_TOP, hl.BRIER_Z_LOW) == (-4.0, 3.0) and "at most -4" in rule["H38"] and "at least 3" in rule["H38"]
    )
    assert hl.REFERENCE_FACTOR == 4.0 and "4 * MSE(optimal-4096" in rule["H39"]
    assert "all 40" in rule["H40"] and "in no cell" in rule["H41"]
    assert hl.LEVEL == 0.05


# ------------------------------------------------------------------------------ rules on fabricated figures
def test_share_of_cells():
    assert hl.need((5, 8), 8) == 5 and hl.need((15, 16), 16) == 15 and hl.need((17, 20), 40) == 34
    assert hl.need((9, 10), 40) == 36 and hl.need((1, 5), 40) == 8
    assert hl.need((5, 8), 12) == 8 and hl.need((9, 10), 60) == 54 and hl.need((1, 5), 41) == 9  # rounded up


def test_holm_marks_and_sides():
    tests = hl._mark(
        {
            "a": {"difference": 1.0, "p_value": 1e-6},
            "b": {"difference": -1.0, "p_value": 1e-6},
            "c": {"difference": 1.0, "p_value": 0.4},
            "d": {"difference": 2.0, "p_value": 0.03},  # below 0.05 alone, above its Holm threshold 0.05 / 2
            "e": {"positive": 90, "negative": 10, "p_value": 1e-9},
            "f": {"positive": 10, "negative": 90, "p_value": 1e-9},
        }
    )
    assert [tests[k]["holm_rejected"] for k in "abcdef"] == [True, True, False, False, True, True]
    assert [hl._side(tests[k]) for k in "abcdef"] == [1, -1, 0, 0, 1, -1]


def _test(difference: float, rejected: bool = True) -> dict:
    half = abs(difference) / 5.0
    return {
        "difference": difference,
        "std_error": abs(difference) / 10.0,
        "low": difference - half,
        "high": difference + half,
        "p_value": 1e-12 if rejected else 0.5,
    }


def _sign(positive: int, negative: int, rejected: bool = True) -> dict:
    return {
        "positive": positive,
        "negative": negative,
        "ties": 0,
        "share": positive / (positive + negative),
        "p_value": 1e-40 if rejected else 0.5,
    }


# per level: MSE against the reference and the effective number of components of the discrete filters
GOOD = {
    "discrete-64": (1e-12, 1e-8, 1e-5, 3e-4, 1.9e-3),
    "optimal-256": (1e-4, 2e-4, 3e-4, 4e-4, 5e-4),  # ratio to discrete-64: 1e8, 2e4, 30, 1.33, 0.26
    "discrete-16": (1e-9, 1e-6, 2e-4, 3e-3, 1e-2),
    "optimal-64": (4e-4, 8e-4, 1.2e-3, 1.6e-3, 2e-3),  # ratio to discrete-16: 4e5, 800, 6, 0.53, 0.2
}
GOOD_ESS = {"discrete-64": (2.0, 4.0, 12.0, 30.0, 50.0), "discrete-16": (1.9, 3.0, 6.0, 10.0, 14.0)}


def _good():
    """Aggregates far inside every rule: all twelve predictions confirmed."""
    l_cells, s_cells = [], []
    for b in BASES:
        for level in range(5):
            mse = {c: v[level] for c, v in GOOD.items()}
            pairs = {}
            for pair, (a, d) in hl.PAIRS.items():
                diff = mse[a] - mse[d]
                pairs[pair] = {
                    "mse": _test(diff),
                    "sign": _sign(290, 10) if diff > 0 else _sign(10, 290),
                    "brier": _test(diff),
                }
            pairs["16"]["brier"] = {4: _test(-1e-3), 0: _test(4e-4)}.get(level, _test(1e-5, rejected=False))
            cell = {
                "base": b,
                "level": level,
                "cells": {c: {"mse": mse[c], "ess": GOOD_ESS.get(c, (0.0,) * 5)[level]} for c in mse},
                "pairs": pairs,
            }
            if level == 4:
                cell["subset"] = {"mse_optimal_256": 5e-4, "mse_optimal_4096": 5e-5}
            l_cells.append(cell)
            s_cells.append({"base": b, "level": level, "sign": _sign(950, 50)})
    return l_cells, s_cells


def _cell(cells, base: int, level: int) -> dict:
    return next(c for c in cells if c["base"] == base and c["level"] == level)


def _verdicts(change=None) -> dict:
    l_cells, s_cells = _good()
    if change is not None:
        change(l_cells, s_cells)
    out = hl.decide(l_cells, s_cells)
    assert list(out) == IDS
    json.dumps(out)
    return {k: v["verdict"] for k, v in out.items()}


def test_fabricated_good_figures_confirm_everything():
    assert _verdicts() == dict.fromkeys(IDS, "CONFIRMED")
    out = hl.decide(*_good())
    assert {k: v["stated_probability"] for k, v in out.items()} == hl.FORECAST
    assert out["H31"]["required"] == 5 and out["H32"]["required"] == 15 and out["H33"]["required"] == 34
    assert out["H35"]["required"] == 36 and out["H35"]["threshold"] == 36.0
    assert out["H36"]["required"] == 34 and out["H36"]["threshold"] == 9.0
    assert {k: (z["limit"], z["required_cells"]) for k, z in out["H37"]["zones"].items()} == {
        "64": (16.0, 8),
        "16": (4.0, 8),
    }
    assert out["H40"]["required"] == 40
    score = hl.forecast_score(out)
    assert score["confirmed"] == 12 and score["expected"] == pytest.approx(sum(hl.FORECAST.values()))
    assert score["brier"] == pytest.approx(sum((1 - p) ** 2 for p in hl.FORECAST.values()) / 12)
    assert score["brier_if_exactly_right"] == pytest.approx(sum(p * (1 - p) for p in hl.FORECAST.values()) / 12)


def test_a_grid_with_a_hole_is_refused():
    l_cells, s_cells = _good()
    with pytest.raises(ValueError, match="full grid"):
        hl.decide(l_cells[:-1], s_cells[:-1])
    with pytest.raises(ValueError, match="full grid"):
        hl.decide(l_cells, s_cells[:-1])


def _each(cells, bases, level, change):
    for b in bases:
        change(_cell(cells, b, level))


def _set_mse(cell, label, value):
    cell["cells"][label]["mse"] = value


def _set_ess(cell, label, value):
    cell["cells"][label]["ess"] = value


def _weak(test):
    test["p_value"] = 0.5


def _h34_scrambled(l_cells, s_cells):
    for b in BASES:  # inside the safe zone and on the right side of the threshold, but in the wrong order
        for level, value in zip(range(3), (12.0, 4.0, 2.0), strict=True):
            _set_ess(_cell(l_cells, b, level), "discrete-64", value)


def _brier_16(level, difference):
    """Eight base settings with this difference and standard error 1e-4: pooled z = sqrt(8) * difference / 1e-4."""

    def change(l_cells, s_cells):
        _each(l_cells, BASES, level, lambda c: c["pairs"]["16"].update(brier={**_test(difference), "std_error": 1e-4}))

    return change


def _contradiction(l_cells, s_cells):
    _cell(l_cells, 9, 4)["pairs"]["64"]["sign"] = _sign(290, 10)  # the mean says the opposite there


CROSSINGS = {
    "H30 a rise at the bottom": ("H30", lambda lc, sc: _set_mse(_cell(lc, 2, 1), "discrete-64", 1e-13)),
    "H30 a rise from 1 to 2": ("H30", lambda lc, sc: _set_mse(_cell(lc, 8, 2), "optimal-256", 0.5)),
    "H30 level 4 above level 2": ("H30", lambda lc, sc: _set_mse(_cell(lc, 0, 3), "optimal-256", 1e-2)),
    "H30 level 8 above level 2": ("H30", lambda lc, sc: _set_mse(_cell(lc, 11, 4), "optimal-256", 1.0)),
    "H31 four of eight": ("H31", lambda lc, sc: _each(lc, (0, 1, 8, 9), 4, lambda c: _weak(c["pairs"]["64"]["mse"]))),
    "H32 two weak sign tests": (
        "H32",
        lambda lc, sc: [_weak(_cell(lc, b, lv)["pairs"]["64"]["sign"]) for b, lv in ((0, 0), (10, 1))],
    ),
    "H32 one weak, one mean the other way": (
        "H32",
        lambda lc, sc: [
            _weak(_cell(lc, 3, 0)["pairs"]["64"]["sign"]),
            _cell(lc, 3, 1)["pairs"]["64"].update(mse=_test(-1e-9, rejected=False)),
        ],
    ),
    "H33 one reversed": ("H33", lambda lc, sc: _cell(lc, 8, 4)["pairs"]["equal"].update(mse=_test(-1e-4))),
    "H33 seven weak": ("H33", lambda lc, sc: _each(lc, BASES[:7], 4, lambda c: _weak(c["pairs"]["equal"]["mse"]))),
    "H34 wrong order": ("H34", _h34_scrambled),
    "H35 five cells": ("H35", lambda lc, sc: _each(lc, BASES[:5], 3, lambda c: _set_ess(c, "discrete-64", 40.0))),
    "H36 seven cells": ("H36", lambda lc, sc: _each(lc, BASES[:7], 3, lambda c: _set_ess(c, "discrete-16", 8.0))),
    "H37 a small ratio, 64": ("H37", lambda lc, sc: _set_mse(_cell(lc, 1, 2), "optimal-256", 1.9e-5)),
    "H37 a small ratio, 16": ("H37", lambda lc, sc: _set_mse(_cell(lc, 10, 1), "optimal-64", 1.9e-6)),
    "H37 an almost empty zone": (
        "H37",
        lambda lc, sc: [_set_ess(_cell(lc, b, lv), "discrete-16", 4.5 + lv) for b in BASES[:5] for lv in (0, 1)],
    ),
    "H38 at the top": ("H38", _brier_16(4, -1.38e-4)),  # pooled z = sqrt(8) * -1.38 = -3.90
    "H38 at the bottom": ("H38", _brier_16(0, 1.06e-4)),  # pooled z = 3.00 - 0.002
    "H39 one base setting": ("H39", lambda lc, sc: _cell(lc, 3, 4)["subset"].update(mse_optimal_4096=1.26e-4)),
    "H40 one weak": ("H40", lambda lc, sc: _weak(_cell(sc, 9, 4)["sign"])),
    "H40 one reversed": ("H40", lambda lc, sc: _cell(sc, 0, 2).update(sign=_sign(50, 950))),
    "H41 a contradiction": ("H41", _contradiction),
}


@pytest.mark.parametrize("name", sorted(CROSSINGS))
def test_crossing_one_rule_refutes_exactly_that_prediction(name):
    target, change = CROSSINGS[name]
    assert _verdicts(change) == {k: ("REFUTED" if k == target else "CONFIRMED") for k in IDS}


KEPT = {
    "H30 levels 4 and 8 may rise among themselves": lambda lc, sc: _set_mse(_cell(lc, 0, 4), "optimal-256", 5e-3),
    "H31 five of eight": lambda lc, sc: _each(lc, (0, 1, 8), 4, lambda c: _weak(c["pairs"]["64"]["mse"])),
    "H32 one weak sign test": lambda lc, sc: _weak(_cell(lc, 0, 0)["pairs"]["64"]["sign"]),
    "H33 six weak": lambda lc, sc: _each(lc, BASES[:6], 4, lambda c: _weak(c["pairs"]["equal"]["mse"])),
    "H34 one swap": lambda lc, sc: [_set_ess(_cell(lc, 0, lv), "discrete-64", v) for lv, v in ((0, 4.0), (1, 2.0))],
    "H35 four cells": lambda lc, sc: _each(lc, BASES[:4], 3, lambda c: _set_ess(c, "discrete-64", 40.0)),
    "H35 exactly at the threshold": lambda lc, sc: _each(lc, BASES, 4, lambda c: _set_ess(c, "discrete-64", 36.0)),
    "H36 six cells": lambda lc, sc: _each(lc, BASES[:6], 3, lambda c: _set_ess(c, "discrete-16", 8.0)),
    "H37 exactly two": lambda lc, sc: _set_mse(_cell(lc, 1, 2), "optimal-256", 2e-5),
    "H37 just outside the zone": lambda lc, sc: [
        _set_ess(_cell(lc, 1, 2), "discrete-64", 16.01),
        _set_mse(_cell(lc, 1, 2), "optimal-256", 1.5e-5),
    ],
    "H38 at the top": _brier_16(4, -1.42e-4),  # pooled z = -4.02
    "H38 at the bottom": _brier_16(0, 1.07e-4),  # pooled z = 3.03
    "H39 exactly four": lambda lc, sc: _cell(lc, 3, 4)["subset"].update(mse_optimal_4096=1.25e-4),
    "H41 one test silent": lambda lc, sc: _cell(lc, 9, 4)["pairs"]["64"].update(sign=_sign(290, 10, rejected=False)),
}


@pytest.mark.parametrize("name", sorted(KEPT))
def test_figures_just_inside_a_rule_keep_every_verdict(name):
    assert _verdicts(KEPT[name]) == dict.fromkeys(IDS, "CONFIRMED")


def test_a_zero_error_of_the_discrete_filter_counts_as_an_infinite_ratio():
    l_cells, s_cells = _good()
    for b in BASES:
        _set_mse(_cell(l_cells, b, 0), "discrete-64", 0.0)
    out = hl.decide(l_cells, s_cells)
    assert out["H30"]["verdict"] == "CONFIRMED" and out["H34"]["verdict"] == "CONFIRMED"
    assert out["H30"]["ratios"]["s00/x0.5"] is None and out["H37"]["verdict"] == "CONFIRMED"
    json.dumps(out, allow_nan=False)
    for b in BASES:  # two levels without error: the ratio does not fall between them
        _set_mse(_cell(l_cells, b, 1), "discrete-64", 0.0)
    assert hl.decide(l_cells, s_cells)["H30"]["verdict"] == "REFUTED"


def test_forecast_score():
    predictions = {
        "a": {"verdict": "CONFIRMED", "stated_probability": 0.9},
        "b": {"verdict": "REFUTED", "stated_probability": 0.6},
        "c": {"verdict": "CONFIRMED", "stated_probability": 0.5},
    }
    score = hl.forecast_score(predictions)
    assert score["confirmed"] == 2 and score["expected"] == pytest.approx(2.0)
    assert score["brier"] == pytest.approx((0.01 + 0.36 + 0.25) / 3)
    assert score["brier_if_exactly_right"] == pytest.approx((0.09 + 0.24 + 0.25) / 3)


# ------------------------------------------------------------------------- per-session functions
def test_ladder_session_against_a_direct_computation_and_against_the_r38_function():
    model, plan = DEFAULT_HYBRID_MODEL, ("fast", "fast", "precise", "reference") * 10
    seeds = {"session": 31, "ref": 32, "a": 33, "b": 34, "extra": 35}
    cells = (("optimal", 16), ("discrete", 8))
    row = hl.ladder_session(
        model,
        plan,
        cells,
        ("discrete", 64),
        seeds["session"],
        [seeds["a"], seeds["b"]],
        seeds["ref"],
        extra=(("bootstrap", 32),),
        extra_seeds=[seeds["extra"]],
    )
    s = simulate_session(model, plan, seeds["session"])
    ref = particle_filter(model, plan, s.readings, particles=64, kind="discrete", seed=seeds["ref"])
    assert set(row) == {"reference", "optimal-16", "discrete-8", "extra-bootstrap-32"}
    for label, kind, n, seed in (("optimal-16", "optimal", 16, seeds["a"]), ("discrete-8", "discrete", 8, seeds["b"])):
        t = particle_filter(model, plan, s.readings, particles=n, kind=kind, seed=seed)
        assert set(row[label]) == {"sq", "brier", "ess", "seconds"}
        assert row[label]["sq"] == pytest.approx(
            sum((a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)) / 40, rel=1e-12
        )
        assert row[label]["brier"] == pytest.approx(
            sum((x - q) ** 2 for x, q in zip(s.states, t.current, strict=True)) / 40, rel=1e-12
        )
        assert row[label]["ess"] == pytest.approx(sum(t.ess) / 40, rel=1e-12)
    # the discrete filter weighs both successors of its 8 components before it cuts back: between 1 and 16
    assert 1.0 <= row["discrete-8"]["ess"] <= 16.0 and 1.0 <= row["optimal-16"]["ess"] <= 16.0
    assert row["reference"]["brier"] == pytest.approx(
        sum((x - p) ** 2 for x, p in zip(s.states, ref.current, strict=True)) / 40
    )
    assert row["reference"]["ess"] == pytest.approx(sum(ref.ess) / 40, rel=1e-12)
    x = particle_filter(model, plan, s.readings, particles=32, kind="bootstrap", seed=seeds["extra"])
    assert row["extra-bootstrap-32"] == pytest.approx(
        sum((a - b) ** 2 for a, b in zip(x.current, ref.current, strict=True)) / 40, rel=1e-12
    )
    # the same streams through the function that produced the registered figures of R38: bit for bit
    old = hb.long_session(
        model,
        plan,
        cells,
        ("discrete", 64),
        6,
        seeds["session"],
        [seeds["a"], seeds["b"]],
        seeds["ref"],
        extra=(("bootstrap", 32),),
        extra_seeds=[seeds["extra"]],
    )
    for label in ("optimal-16", "discrete-8"):
        assert (row[label]["sq"], row[label]["brier"]) == (old[label]["sq"], old[label]["brier"])
    assert row["reference"]["brier"] == old["reference"]["brier"]
    assert row["extra-bootstrap-32"] == old["extra-bootstrap-32"]


def test_replay_reads_the_streams_of_r38():
    """The replay addresses each cell by its position in the R38 tuple (its stream), not by its own order."""
    assert hl.R38_E_CELLS == (("discrete", 16), ("discrete", 64), ("optimal", 256), ("bootstrap", 256))
    assert hl.R38_REPLAY_SETTINGS == (0, 8) and hl.R38_RESULTS == hb.RESULTS
    stored = json.loads(hb.RESULTS.read_text(encoding="utf-8"))
    for index in hl.R38_REPLAY_SETTINGS:
        subset = stored["campaigns"]["E"]["settings"][index]
        assert subset["subset_sessions"] == 40 and {"mse_discrete_64", "mse_optimal_256"} <= set(subset["subset"])


# ----------------------------------------------------------------------------------- the pipeline
def test_work_units_cover_every_session_once_and_are_reassembled_in_order():
    counts = dict(hl.SESSIONS)
    bases = [{"index": i} for i in BASES]
    jobs = hl._jobs(counts, bases, 1)
    seen: dict = {}
    for campaign, index, level, start, stop, _seed, st, subset in jobs:
        assert 0 <= start < stop and st["noise_factor"] == LEVELS[level] and st["index"] == index
        if campaign == "L":
            assert subset == 40
            if level == 4:
                assert stop <= 40 or start >= 40  # the costly sessions form their own unit
        seen.setdefault((campaign, index, level), []).extend(range(start, stop))
    expected = {(c, i, lv): counts[c] for c in ("L", "S") for i in BASES for lv in range(5)}
    assert {k: sorted(v) for k, v in seen.items()} == {k: list(range(n)) for k, n in expected.items()}
    assert jobs[0][0] == "L" and jobs[0][2] == 4  # the costly units first
    done = [
        ("L", 0, 1, 4, ["e", "f"], 1.0),
        ("L", 0, 1, 0, ["a", "b"], 2.0),
        ("S", 8, 0, 0, ["x"], 0.5),
        ("L", 0, 1, 2, ["c", "d"], 3.0),
    ]
    rows, seconds = hl._collect(done)
    assert rows == {("L", 0, 1): ["a", "b", "c", "d", "e", "f"], ("S", 8, 0): ["x"]}
    assert seconds == {"L": 6.0, "S": 0.5}


def test_session_counts_scale_with_a_floor():
    assert hl._counts(1.0) == {"L": 300, "L_subset": 40, "S": 1000}
    assert hl._counts(0.1) == {"L": 30, "L_subset": 4, "S": 100}
    assert hl._counts(0.001) == {"L": 30, "L_subset": 2, "S": 30}


def _leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _leaves(value, f"{path}/{i}")
    else:
        yield path, node


def test_whole_pipeline_on_pilot_settings_with_shortened_plans(monkeypatch):
    """Both campaigns, aggregation and rules run end to end; only the structure of the output is asserted."""
    monkeypatch.setattr(hl, "BASE_INDICES", (1, 9))
    monkeypatch.setattr(hb, "LONG_REPEAT", 5)  # 20 readings
    monkeypatch.setattr(hl, "L_REFERENCE", ("discrete", 96))
    monkeypatch.setattr(hl, "L_EXTRA", (("optimal", 128), ("discrete", 80)))
    out = hl.run(scale=0.001, jobs=1, base=hl.PILOT_SEED)
    json.dumps(out)  # serialisable as it stands
    assert out["setting"]["base_seed"] == hl.PILOT_SEED and out["setting"]["sessions"]["L_subset"] == 2
    assert [b["index"] for b in out["setting"]["bases"]] == [1, 9]
    assert out["setting"]["design_digest"] == hl.design_digest(out["setting"]["bases"])
    report = hl.structure_report(out)
    assert report["predictions"] == IDS and report["every_prediction_has_a_verdict"]
    assert report["every_prediction_has_a_probability"]
    assert report["non_finite_numbers"] == 0 and report["numbers"] > 500
    assert report["campaign_cells"] == {"L": 10, "S": 10}
    assert report["campaign_sessions"] == {"L": [30], "S": [30]} and report["subset_sessions"] == [2]
    # the report itself carries no figure of the run: only counts, names, flags and run times
    for path, value in _leaves(report):
        assert path.startswith("/cpu_seconds") or not isinstance(value, float), path
    assert "CONFIRMED" not in json.dumps(report) and "REFUTED" not in json.dumps(report)
    # every cell of the grid, in order, and the large filters only at the highest level
    cells = out["campaigns"]["L"]["cells"]
    assert [(c["base"], c["level"]) for c in cells] == [(b, lv) for b in (1, 9) for lv in range(5)]
    assert [c["name"] for c in cells[:5]] == ["s01/x0.5", "s01/x1", "s01/x2", "s01/x4", "s01/x8"]
    assert ["subset" in c for c in cells] == [False, False, False, False, True] * 2
    assert set(cells[4]["subset"]) == {"sessions", "mse_optimal_256", "mse_discrete_64", "mse_optimal_128"} | {
        "mse_discrete_80"
    }
    assert set(out["diagnostic"]) == {c["name"] for c in cells}
    # provenance names the files that produced the numbers
    assert set(out["provenance"]) >= {
        "git_head",
        "dirty",
        "sha256_protocol",
        "sha256_runner",
        "sha256_r38_runner",
        "sha256_hybrid",
        "sha256_paired",
    }
    assert out["forecast"]["confirmed"] == sum(p["verdict"] == "CONFIRMED" for p in out["predictions"].values())


def test_command_line_refuses_what_would_unblind_or_mislabel(capsys):
    for argv in (
        ["--scale", "0.1"],
        ["--base-seed", "5"],
        ["--structure-only", "--base-seed", str(hl.BASE_SEED)],
        ["--structure-only", "--replay-r38"],
        ["--settings", "--structure-only"],
    ):
        with pytest.raises(SystemExit) as exc:
            hl.main(argv)
        assert exc.value.code == 2, argv
    capsys.readouterr()
    assert hl.main(["--settings"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["bases"] == hl.draw_bases() and shown["levels"] == list(LEVELS)
    assert shown["design_digest"] == hl.design_digest(shown["bases"])


# ------------------------------------------------------------------ the exploration on the settings of R38
EXPLORATION = ROOT / "docs" / "HYBRID_LADDER_EXPLORATION.json"


def _exploration() -> dict:
    return json.loads(EXPLORATION.read_text(encoding="utf-8"))


def test_exploration_is_labelled_and_uses_only_the_settings_of_r38():
    doc = _exploration()
    assert doc["schema"] == explore.SCHEMA == "ail-hybrid-ladder-exploration-v1"
    assert doc["status"] == explore.STATUS and doc["status"].startswith("exploratory")
    assert doc["setting"]["seed"] == explore.SEED == 900539
    assert doc["setting"]["sessions"] == explore.COUNTS == {"L": 96, "L_subset": 12, "S": 600}
    old = explore.old_bases()
    assert doc["setting"]["bases"] == old == [hl.strip(st) for st in hb.draw_settings()] and len(old) == 12
    assert doc["setting"]["r38_noise_factors"] == [st["noise_factor"] for st in hb.draw_settings()]
    assert doc["setting"]["levels"] == list(LEVELS)
    new = hl.draw_bases()
    assert all(o["k01"] != n["k01"] for o in old for n in new)  # no base setting of R39 is among them
    for campaign, sessions in (("L", 96), ("S", 600)):
        cells = doc["campaigns"][campaign]["cells"]
        assert [(c["base"], c["level"]) for c in cells] == [(b, lv) for b in range(12) for lv in range(5)]
        assert {c["sessions"] for c in cells} == {sessions}
        assert [c["noise_factor"] for c in cells] == list(LEVELS) * 12
    subsets = [c["subset"]["sessions"] for c in doc["campaigns"]["L"]["cells"] if "subset" in c]
    assert subsets == [12] * 12
    assert set(doc["diagnostic"]) == {c["name"] for c in doc["campaigns"]["L"]["cells"]}
    # run on a clean tree at the commit that precedes the registration
    assert doc["provenance"]["dirty"] is False and doc["provenance"]["git_head"].startswith("621532f")


def test_protocol_quotes_the_exploration_as_stored():
    """Every figure the protocol quotes from the exploration, recomputed here from the stored cells."""
    doc = _exploration()
    l_cells, s_cells = doc["campaigns"]["L"]["cells"], doc["campaigns"]["S"]["cells"]
    got = hl.decide(l_cells, s_cells)
    frozen = _frozen()
    quoted = {m.group(1): m.group(2) for m in re.finditer(r"^   \| (H\d\d) \| ([^|]+) \|\r?$", frozen, re.M)}
    assert list(quoted) == IDS
    assert [k for k in IDS if got[k]["verdict"] == "REFUTED"] == ["H31"] and "not met" in quoted["H31"]

    assert sum(got["H30"]["falls"].values()) == len(got["H30"]["falls"]) == 12 and "12 of 12" in quoted["H30"]
    top = [v for c, v in got["H30"]["ratios"].items() if c.endswith("/x8")]
    assert (got["H31"]["negative_rejected_at_highest_level"], got["H31"]["required"]) == (5, 8)
    assert "in 5 of 12, 8 required" in quoted["H31"]
    assert sum(v < 1.0 for v in top) == 9 and len(top) == 12 and "below 1 in 9 of 12" in quoted["H31"]
    assert (got["H32"]["ahead_at_two_lowest_levels"], got["H32"]["required"]) == (24, 23)
    assert "24 of 24, 23 required" in quoted["H32"]
    assert (got["H33"]["positive_rejected"], got["H33"]["required"], got["H33"]["negative_rejected"]) == (57, 51, 0)
    assert "57 of 60, 51 required" in quoted["H33"] and "in none" in quoted["H33"]
    assert f"{got['H34']['rank_correlation']:.3f}" == "-0.973" and "-0.973" in quoted["H34"]
    assert (got["H35"]["correct"], got["H35"]["required"]) == (55, 54) and "55 of 60, 54 required" in quoted["H35"]
    assert (got["H36"]["correct"], got["H36"]["required"]) == (55, 51) and "55 of 60, 51 required" in quoted["H36"]

    zones = got["H37"]["zones"]
    assert (zones["64"]["cells"], zones["16"]["cells"]) == (32, 20) and zones["64"]["required_cells"] == 12
    assert (f"{zones['64']['smallest_ratio']:.2f}", f"{zones['16']['smallest_ratio']:.2f}") == ("2.96", "7.99")
    for phrase in ("ratio 2", "32 cells", "at least 2.96", "20 cells", "at least 7.99", "12 cells required"):
        assert phrase in quoted["H37"], phrase
    # with the ratio of the draft the rule fails in exactly the cell the protocol names
    diagnostic = doc["diagnostic"]
    under_three = [c for c, v in diagnostic.items() if v["ess_discrete_64"] <= 16.0 and v["ratio_64"] < 3.0]
    assert under_three == ["s02/x2"] and not [
        c for c, v in diagnostic.items() if v["ess_discrete_16"] <= 4.0 and v["ratio_16"] < 3.0
    ]
    assert f"{diagnostic['s02/x2']['ess_discrete_64']:.1f}" == "11.3"
    flat = re.sub(r"\s+", " ", frozen)
    assert "one cell of 32 (`s02/x2`: `E_64` = 11.3, `R64` = 2.96)" in flat

    z = got["H38"]["pooled_z"]
    assert (f"{z['top']:+.1f}", f"{z['low']:+.1f}") == ("-13.4", "+7.0")
    assert "-13.4 at level 8 and +7.0 at level 0.5" in quoted["H38"]
    factors = sorted(v["mse_optimal_256"] / v["mse_optimal_large"] for v in got["H39"]["cells"].values())
    assert f"{factors[0]:.2f}" == "4.90" and 7.35 <= factors[1] and factors[-1] <= 13.75 and len(factors) == 12
    assert "4.90" in quoted["H39"] and "between 7.4 and 13.7" in quoted["H39"]
    assert got["H40"]["discrete_closer_and_rejected"] == got["H40"]["required"] == 60
    assert f"{min(c['sign']['share'] for c in s_cells):.3f}" == "0.768"
    assert "60 of 60" in quoted["H40"] and "0.768" in quoted["H40"]
    assert got["H41"]["contradictions"] == [] and "no contradiction" in quoted["H41"]

    # the thresholds that were tried on these cells
    def right(pair, share):
        n, name = hl.PARTICLES[pair], hl.DIAGNOSTIC[pair]
        return sum(
            (share[1] * c["cells"][name]["ess"] < share[0] * n) == (c["pairs"][pair]["mse"]["difference"] > 0.0)
            for c in l_cells
        )

    shares = ((2, 5), (1, 2), (9, 16), (3, 5), (7, 10))
    assert [right("64", s) for s in shares] == [52, 55, 55, 56, 54]
    assert [right("16", s) for s in shares] == [50, 56, 55, 56, 51]
    assert "classifies 52, 55, 55, 56 and 54 of the 60 cells correctly for N = 64, and 50, 56, 55, 56 and 51" in flat
    assert f"{max(c['reference']['ess'] for c in l_cells):.0f}" == "1111" and "reaches 1111 at level 8" in flat


DRAFT = "621532f"  # the commit before the registration: the runner as a draft


def _draft_runner() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{DRAFT}:scripts/hybrid_ladder.py"], capture_output=True, check=False
        )
    except OSError:
        return None
    return out.stdout.decode("utf-8") if out.returncode == 0 else None


def _top_level(source: str) -> tuple[dict, dict, set]:
    import ast

    constants, functions, imports = {}, {}, set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = node.value
        elif isinstance(node, ast.FunctionDef):
            functions[node.name] = ast.dump(node)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            imports.add(ast.dump(node))
    return constants, functions, imports


def test_the_runner_differs_from_its_draft_in_what_the_protocol_lists_and_nothing_else():
    import ast

    source = _draft_runner()
    if source is None:
        pytest.skip(f"needs git history with {DRAFT}")
    old_constants, old_functions, old_imports = _top_level(source)
    constants, functions, imports = _top_level((ROOT / "scripts" / "hybrid_ladder.py").read_text(encoding="utf-8"))
    assert set(old_constants) == set(constants) and set(old_functions) == set(functions)
    changed = {k for k in constants if ast.dump(constants[k]) != ast.dump(old_constants[k])}
    assert changed == {"SAFE_RATIO", "FORECAST"}
    assert {k for k in functions if functions[k] != old_functions[k]} == {"decide"}
    assert old_imports <= imports and len(imports - old_imports) == 1  # float_info, for the infinite ratio

    flat = re.sub(r"\s+", " ", _frozen())
    assert ast.literal_eval(old_constants["SAFE_RATIO"]) == 3.0 and hl.SAFE_RATIO == 2.0
    assert "H37 asks for a ratio of at least 2 where the draft asked for 3" in flat
    draft = ast.literal_eval(old_constants["FORECAST"])
    listed = {
        m.group(1): (float(m.group(2)), float(m.group(3)))
        for m in re.finditer(r"(H\d\d) (\d\.\d\d) to (\d\.\d\d)", flat)
    }
    same = re.search(r"H37 (\d\.\d\d) \(unchanged", flat)
    listed["H37"] = (float(same.group(1)), float(same.group(1)))
    assert listed == {k: (draft[k], hl.FORECAST[k]) for k in IDS}
    # the exploration ran on the draft itself
    import hashlib

    assert _exploration()["provenance"]["sha256_runner"] == hashlib.sha256(source.encode("utf-8")).hexdigest()


def test_the_verifier_reads_the_setting_of_the_protocol():
    """The chain `r39` is added with the results; its parser has to read this protocol before the run."""
    verifier = _load("verify_preregistration")
    bases = hl.draw_bases()
    assert verifier.r39_protocol_setting(PROTOCOL.read_text(encoding="utf-8")) == {
        "base_seed": hl.BASE_SEED,
        "bases": len(bases),
        "anchored": sum(b["anchored"] for b in bases),
        "levels": list(hl.LEVELS),
        "sessions_l": hl.SESSIONS["L"],
        "sessions_l_subset": hl.SESSIONS["L_subset"],
        "sessions_s": hl.SESSIONS["S"],
        "readings_short": hb.SHORT_READINGS,
        "readings_long": hb.CYCLE_READINGS * hb.LONG_REPEAT,
        "design_digest": hl.design_digest(bases),
    }
    with pytest.raises(ValueError, match="Deviations"):
        verifier.r39_protocol_setting("| base seed | 1 |\n")
