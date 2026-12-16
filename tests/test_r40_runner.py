"""R40: runner of the transfer test -- design, scoring, decision rules, plumbing.

No test in this file runs a filter on a registered base setting. The design is checked on the
parameters it draws, the scoring on the default model (its figures are public since R37), the
decision rules on fabricated aggregates and the whole pipeline on pilot settings with shortened
plans, of which only the structure is looked at.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import re
import sys
from math import erfc, sqrt
from pathlib import Path

import pytest

from atomic_information_lab.hybrid import DEFAULT_HYBRID_MODEL, exact_filter, particle_filter, simulate_session
from atomic_information_lab.paired import stream_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_TRANSFER_PROTOCOL.md"


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ht = _load("hybrid_transfer")
hb, hl = ht.hb, ht.hl  # the module objects the runner itself uses
IDS = [f"H{i}" for i in range(42, 48)]
LEVELS = (0.35, 0.7, 1.4, 2.8, 5.6, 11.2)
R38_RANGES = {  # the ranges of R38, written out again (not imported)
    "k01": (0.07 / 3.0, 0.07 * 3.0),
    "k10": (0.045 / 3.0, 0.045 * 3.0),
    "prior_one": (0.2, 0.8),
    "bias_prior_var": (0.25 / 4.0, 0.25 * 4.0),
    "bias_drift_var": (0.01 / 10.0, 0.01 * 10.0),
}
WIDE = {
    "k01": (0.07 / 9.0, 0.07 * 9.0),
    "k10": (0.045 / 9.0, 0.045 * 9.0),
    "prior_one": (0.05, 0.95),
    "bias_prior_var": (0.25 / 16.0, 0.25 * 16.0),
    "bias_drift_var": (0.01 / 30.0, 0.01 * 30.0),
}


def _frozen() -> str:
    text = PROTOCOL.read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")]


# ------------------------------------------------------------------------------------- the design
def _draw_again(base: int, index: int) -> dict:
    """The sampling rule of the protocol, written out again (not imported)."""
    rng = random.Random(stream_seed(base, 0, index))

    def four(v):
        return float(f"{v:.4g}")

    inside = index < 10
    box = R38_RANGES if inside else WIDE
    attempts = 0
    while True:
        attempts += 1
        st = {}
        for name in ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var"):
            low, high = box[name]
            u = rng.random()
            st[name] = four(low + (high - low) * u) if name == "prior_one" else four(low * (high / low) ** u)
        walk = rng.random() < 0.5
        ar = four((0.9 if inside else 0.8) + (0.1 if inside else 0.2) * rng.random())
        out = sum(not R38_RANGES[k][0] <= v <= R38_RANGES[k][1] for k, v in st.items())
        if inside or out >= 2:
            break
    anchored = index % 2 == 0
    st = {
        "index": index,
        "stratum": "inside" if inside else "outside",
        "anchored": anchored,
        "attempts": attempts,
        **st,
        "bias_ar": 1.0 if walk else ar,
    }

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

    st["short_plan"] = plan(12, 6)
    st["long_cycle"] = plan(5, 2)
    return st


def test_base_settings_follow_the_declared_rule():
    for seed in (ht.BASE_SEED, ht.PILOT_SEED):
        bases = ht.draw_bases(seed)
        assert len(bases) == 20
        assert bases == [_draw_again(seed, i) for i in range(20)]
        for b in bases:
            values = {k: b[k] for k in R38_RANGES}
            outside = sum(not R38_RANGES[k][0] <= v <= R38_RANGES[k][1] for k, v in values.items())
            assert ht.outside_count(b) == outside
            if b["index"] < 10:
                assert b["stratum"] == "inside" and outside == 0 and b["attempts"] == 1
                assert b["bias_ar"] == 1.0 or 0.9 <= b["bias_ar"] <= 1.0
            else:
                assert b["stratum"] == "outside" and outside >= 2
                assert all(WIDE[k][0] <= v <= WIDE[k][1] for k, v in values.items())
                assert b["bias_ar"] == 1.0 or 0.8 <= b["bias_ar"] <= 1.0
            assert b["anchored"] == (b["index"] % 2 == 0)
            for plan, length, least in ((b["short_plan"], 12, 6), (b["long_cycle"], 5, 2)):
                assert len(plan) == length and sum(a != "reference" for a in plan) >= least
                assert ("reference" in plan) == b["anchored"]
    # the twenty registered base settings are new: none of their rates is that of a pilot setting
    pilot = ht.draw_bases(ht.PILOT_SEED)
    assert all(b["k01"] != p["k01"] for b in ht.draw_bases() for p in pilot)


def test_a_cell_is_its_base_setting_with_the_noise_of_its_level():
    base = ht.draw_bases()[11]
    for level, factor in enumerate(LEVELS):
        st = ht.cell_setting(base, level)
        model = hb.model_of(st)
        assert st["noise_factor"] == factor and ht.cell_name(11, level) == f"s11/x{factor:g}"
        for a, d in zip(model.actions, DEFAULT_HYBRID_MODEL.actions, strict=True):
            assert a.noise_var == d.noise_var * factor and a.backaction == d.backaction
        assert (model.k01, model.k10, model.bias_drift_var) == (base["k01"], base["k10"], base["bias_drift_var"])
    assert ht.LEVELS == LEVELS and ht.CYCLE_READINGS * ht.LONG_REPEAT == 100 and ht.SHORT_READINGS == 12


def test_seeds_are_new_and_the_digest_sees_any_change():
    old = {hb.BASE_SEED, hb.PILOT_SEED, hb.R37_SEED, hl.BASE_SEED, hl.PILOT_SEED}
    assert ht.BASE_SEED not in old and ht.PILOT_SEED not in old and ht.BASE_SEED != ht.PILOT_SEED
    bases = ht.draw_bases()
    digest = ht.design_digest(bases)
    changed = copy.deepcopy(bases)
    changed[19]["long_cycle"][0] = "fast" if changed[19]["long_cycle"][0] != "fast" else "precise"
    assert ht.design_digest(changed) != digest
    changed = copy.deepcopy(bases)
    changed[0]["bias_drift_var"] *= 1.0001
    assert ht.design_digest(changed) != digest


# ------------------------------------------------------------------------------- the protocol
def _setting_table() -> dict:
    rows = re.findall(r"^\| ([a-z][^|]+) \| ([^|]+) \|\r?$", _frozen(), re.M)
    return {k.strip(): v.strip() for k, v in rows}


def test_protocol_and_runner_state_the_same_setting():
    table = _setting_table()
    bases = ht.draw_bases()
    assert table["base seed"] == str(ht.BASE_SEED)
    assert table["base settings"] == str(len(bases)) == "20"
    assert table["base settings inside the region of R38"] == str(ht.N_INSIDE) == "10"
    assert table["base settings with reference readings"] == str(sum(b["anchored"] for b in bases)) == "10"
    assert table["noise levels"] == ", ".join(f"{x:g}" for x in ht.LEVELS)
    assert table["sessions campaign L, per cell"] == str(ht.SESSIONS["L"])
    assert table["sessions campaign S, per cell"] == str(ht.SESSIONS["S"])
    assert table["readings short plan"] == "12" and table["readings long plan"] == "100"
    assert table["design digest"] == ht.design_digest(bases)


def test_protocol_lists_the_drawn_base_settings():
    rows = re.findall(r"^\| (\d+) \| (inside|outside) \| (yes|no) \| ([^\n]+) \|\r?$", _frozen(), re.M)
    assert len(rows) == 20
    short = {"fast": "f", "precise": "p", "reference": "r"}
    for b, (i, stratum, ref, rest) in zip(ht.draw_bases(), rows, strict=True):
        cols = [c.strip() for c in rest.split("|")]
        assert int(i) == b["index"] and stratum == b["stratum"] and (ref == "yes") == b["anchored"]
        values = [b[k] for k in ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")]
        assert [float(c) for c in cols[:6]] == values
        assert int(cols[6]) == ht.outside_count(b)
        assert cols[7] == " ".join(short[a] for a in b["short_plan"])
        assert cols[8] == " ".join(short[a] for a in b["long_cycle"])


def _prediction_rows(text: str) -> dict:
    return {
        m.group(1): [c.strip() for c in m.group(2).split("|")]
        for m in re.finditer(r"^\| (H4\d) \| (.+) \|\r?$", text, re.M)
    }


def test_protocol_and_runner_state_the_same_rules():
    flat = re.sub(r"\s+", " ", _frozen())
    rows = _prediction_rows(_frozen())
    assert list(rows) == IDS == list(ht.FORECAST)
    assert list(ht.CLUSTER_TESTS) == IDS[:4]
    assert [ht.CLUSTER_TESTS[h][0] for h in IDS[:4]] == ["ahead", "behind", "equal", "rule-over-baseline"]
    for h, value in zip(IDS[:4], ("`ahead_c`", "`behind_c`", "`equal_c`", "`delta_c`"), strict=True):
        assert value in rows[h][1] and "at least 8 contributing base settings" in rows[h][1]
        sign = "negative" if ht.CLUSTER_TESTS[h][1] < 0 else "positive"
        assert f"sum {sign}" in rows[h][1]
    assert ht.MIN_CLUSTERS == 8 and ht.LEVEL == 0.05 and ht.CONTROL_LEVEL == 0.01
    assert "family-wise level 0.05 (the four sign-flip p-values)" in flat
    assert "one Holm family at family-wise level 0.01" in flat
    assert ht.THRESHOLD == (9, 16) and ht.SAFE == (1, 4) and ht.BASELINE == 8
    assert "`E_N < 9 N / 16`" in flat and "`E_N <= N / 4`" in flat and "`sqrt(N / 8)`" in flat
    assert ht.BALANCED == (9, 10) and ht.MIN_DECIDED_SIDE == 3 and "at least 0.9" in rows["H46"][1]
    assert "at least three decided on each side" in rows["H46"][1]
    assert ht.SAFE_MIN == 24 and "at least 24 of the 240" in rows["H47"][1]
    assert ht.FILTERS == (("discrete", 32), ("optimal", 32), ("optimal", 128), ("discrete", 128), ("optimal", 512))
    assert ht.PAIRS == {
        "32": ("optimal-128", "discrete-32"),
        "128": ("optimal-512", "discrete-128"),
        "eq32": ("optimal-32", "discrete-32"),
        "eq128": ("optimal-128", "discrete-128"),
    }


def test_rule_baseline_and_zone_at_their_edges():
    assert ht.rule_side(17.999, 32) == 1 and ht.rule_side(18.0, 32) == -1
    assert ht.rule_side(71.999, 128) == 1 and ht.rule_side(72.0, 128) == -1
    assert ht.in_safe_zone(8.0, 32) and not ht.in_safe_zone(8.001, 32)
    assert ht.in_safe_zone(32.0, 128) and not ht.in_safe_zone(32.001, 128)
    assert [ht.baseline_side(f, 32) for f in LEVELS] == [1, 1, 1, -1, -1, -1]
    assert [ht.baseline_side(f, 128) for f in LEVELS] == [1, 1, 1, 1, -1, -1]
    assert ht.baseline_side(1.999, 32) == 1 and ht.baseline_side(2.0, 32) == -1  # sqrt(32 / 8) = 2


# ---------------------------------------------------------------------------------- the scoring
def test_session_functions_against_a_direct_computation():
    model = DEFAULT_HYBRID_MODEL
    plan = ["fast", "precise", "reference", "fast", "fast"] * 4
    seeds = [11, 12, 13, 14, 15]
    row = ht.long_session(model, plan, ht.FILTERS, 7, seeds)
    s = simulate_session(model, plan, 7)
    for cell, seed in zip(ht.FILTERS, seeds, strict=True):
        t = particle_filter(model, plan, s.readings, particles=cell[1], kind=cell[0], seed=seed)
        r = row[f"{cell[0]}-{cell[1]}"]
        assert r["brier"] == sum((q - x) ** 2 for q, x in zip(t.current, s.states, strict=True)) / len(plan)
        assert r["ess"] == sum(t.ess) / len(plan) and r["seconds"] > 0.0
    short = plan[:12]
    row = ht.control_session(model, short, ht.FILTERS, 8, seeds)
    s = simulate_session(model, short, 8)
    exact = exact_filter(model, short, s.readings)
    current = {
        f"{c[0]}-{c[1]}": particle_filter(model, short, s.readings, particles=c[1], kind=c[0], seed=sd).current
        for c, sd in zip(ht.FILTERS, seeds, strict=True)
    }
    assert row["components"] == float(exact.components[-1])
    for name, (a, b) in ht.PAIRS.items():
        y = [(p - x) ** 2 - (q - x) ** 2 for p, q, x in zip(current[a], current[b], s.states, strict=True)]
        t = [(p - u) ** 2 - (q - u) ** 2 for p, q, u in zip(current[a], current[b], exact.current, strict=True)]
        assert row[name]["y"] == pytest.approx(sum(y) / 12, abs=1e-15)
        assert row[name]["t"] == pytest.approx(sum(t) / 12, abs=1e-15)
        # the identity of the protocol, reading by reading: y - t = mean of 2 (T - x)(A - B)
        gap = sum(
            2.0 * (u - x) * (p - q) for p, q, u, x in zip(current[a], current[b], exact.current, s.states, strict=True)
        )
        assert row[name]["y"] - row[name]["t"] == pytest.approx(gap / 12, abs=1e-14)


def test_brier_helpers():
    assert ht.brier([0.2, 0.9], [0, 1]) == pytest.approx((0.04 + 0.01) / 2)
    assert ht.brier_difference([0.2, 0.9], [0.5, 0.5], [0, 1]) == pytest.approx((0.04 - 0.25 + 0.01 - 0.25) / 2)
    assert ht.brier_difference([0.3, 0.3], [0.3, 0.3], [0.7, 0.1]) == 0.0
    with pytest.raises(ValueError):
        ht.brier_difference([0.1], [0.1, 0.2], [0, 1])


def test_simulated_bit_scores_like_the_exact_posterior_on_average():
    """The identity behind the scoring, checked by simulation on the default model (public since R37)."""
    model, plan = DEFAULT_HYBRID_MODEL, ["fast", "precise", "fast", "reference", "fast", "fast"]
    filters = (("discrete", 4), ("optimal", 4))
    y, t = [], []
    for i in range(400):
        s = simulate_session(model, plan, stream_seed(5, i))
        exact = exact_filter(model, plan, s.readings)
        a, b = (
            particle_filter(model, plan, s.readings, particles=n, kind=k, seed=stream_seed(6, j, i)).current
            for j, (k, n) in enumerate(filters)
        )
        y.append(ht.brier_difference(a, b, s.states))
        t.append(ht.brier_difference(a, b, exact.current))
    e = hb._z_of_mean([u - v for u, v in zip(y, t, strict=True)])
    assert abs(e["z"]) < 4.0
    assert hb._z_of_mean(t)["std_error"] < hb._z_of_mean(y)["std_error"]  # the price of the bit


# ------------------------------------------------------------------------------ the decision rules
def _test(z: float) -> dict:
    return {"difference": z * 1e-3, "std_error": 1e-3, "low": 0.0, "high": 0.0, "p_value": erfc(abs(z) / sqrt(2.0))}


def _l_cell(index: int, level: int, ess32: float, ess128: float, z: dict) -> dict:
    cells = {f"{k}-{n}": {"brier": 0.1, "ess": 1.0, "seconds_per_session": 0.01} for k, n in ht.FILTERS}
    cells["discrete-32"]["ess"], cells["discrete-128"]["ess"] = ess32, ess128
    return {
        "name": ht.cell_name(index, level),
        "base": index,
        "level": level,
        "noise_factor": LEVELS[level],
        "sessions": 1000,
        "cells": cells,
        "pairs": {p: {"brier": {**_test(z[p]), "z": z[p]}} for p in ht.PAIRS},
    }


def _s_cell(index: int, level: int, gap: float = 0.0) -> dict:
    zero = {"mean": 0.0, "std_error": 0.01, "z": 0.0}
    return {
        "name": ht.cell_name(index, level),
        "base": index,
        "level": level,
        "noise_factor": LEVELS[level],
        "sessions": 500,
        "exact_components": 4.0,
        **{p: {"y": zero, "t": zero, "y_minus_t": {"mean": gap, "std_error": 0.01, "z": gap / 0.01}} for p in ht.PAIRS},
    }


def _good() -> tuple[list[dict], list[dict]]:
    """Every base setting: the rule says "behind" from level 2.8 on, and is right by a wide margin."""
    l_cells, s_cells = [], []
    for i in range(20):
        for lv in range(6):
            behind = lv >= 3
            z = (6.0 + 0.1 * i) * (-1.0 if behind else 1.0)  # differs between base settings
            eq = 5.0 + 0.1 * i
            ess = (30.0, 100.0) if behind else (6.0, 20.0)
            l_cells.append(_l_cell(i, lv, *ess, {"32": z, "128": z, "eq32": eq, "eq128": eq}))
            s_cells.append(_s_cell(i, lv))
    return l_cells, s_cells


def test_fabricated_good_figures_confirm_everything():
    l_cells, s_cells = _good()
    d = ht.decide(l_cells, s_cells)
    assert d["control"]["pass"] and len(d["control"]["tests"]) == 84
    assert [p["verdict"] for p in d["predictions"].values()] == ["CONFIRMED"] * 6
    assert list(d["predictions"]) == IDS
    for h in IDS[:4]:
        p = d["predictions"][h]
        assert p["clusters"] == 20 and p["p_value"] == 2 / 2**20 and p["holm_rejected"]
        assert p["t_test"]["df"] == 19 and p["t_test_holm_rejected"]
    acc = d["predictions"]["H46"]["accuracy"]
    assert acc["32"]["balanced_accuracy"] == acc["128"]["balanced_accuracy"] == 1.0
    assert d["predictions"]["H47"]["zone"] == 60 + 60  # N = 32 at E 6 <= 8, N = 128 at E 20 <= 32
    # delta: at 2.8 the baseline says "ahead" for N = 128 and the rule "behind" -- and the rule is right
    for i in range(20):
        v = d["clusters"][f"s{i:02d}"]
        assert v["cells_disagreeing"] == 1 and v["rule-over-baseline"] == pytest.approx((6.0 + 0.1 * i) / 12)


def _confirmed(d: dict) -> list[str]:
    return [h for h, p in d["predictions"].items() if p["verdict"] == "CONFIRMED"]


def test_each_rule_fails_on_its_own_crossing():
    # H42: one base setting's "ahead" cells reversed in sign is not enough to refute ...
    l_cells, s_cells = _good()
    for c in l_cells:
        if c["base"] == 0 and c["level"] < 3:
            for p in ("32", "128"):
                c["pairs"][p]["brier"].update(_test(-1.0), z=-1.0)
    assert _confirmed(ht.decide(l_cells, s_cells)) == IDS
    # ... but "ahead" cells that are behind everywhere refute H42 and H46 only (and nothing else)
    l_cells, s_cells = _good()
    for c in l_cells:
        if c["level"] < 3:
            for p in ("32", "128"):
                c["pairs"][p]["brier"].update(_test(-6.0), z=-6.0)
    assert _confirmed(ht.decide(l_cells, s_cells)) == ["H43", "H44", "H45"]  # the zone is decided "behind"
    # H43: the reversal predicted but not there
    l_cells, s_cells = _good()
    for c in l_cells:
        if c["level"] >= 3:
            for p in ("32", "128"):
                c["pairs"][p]["brier"].update(_test(0.5), z=0.5)
    assert _confirmed(ht.decide(l_cells, s_cells)) == ["H42", "H44", "H47"]
    # H44: equal numbers of components, the sampled filter ahead
    l_cells, s_cells = _good()
    for c in l_cells:
        for p in ("eq32", "eq128"):
            c["pairs"][p]["brier"].update(_test(-5.0), z=-5.0)
    assert _confirmed(ht.decide(l_cells, s_cells)) == ["H42", "H43", "H45", "H46", "H47"]
    # H47: one cell of the zone decided "behind"
    l_cells, s_cells = _good()
    l_cells[0]["pairs"]["32"]["brier"].update(_test(-6.0), z=-6.0)
    d = ht.decide(l_cells, s_cells)
    assert "H47" not in _confirmed(d) and d["predictions"]["H47"]["decided_behind_in_zone"] == ["s00/x0.35/N32"]


def test_too_few_contributors_refute_even_a_clear_sign():
    l_cells, s_cells = _good()
    for c in l_cells:  # in thirteen base settings the rule never says "behind"
        if c["base"] < 13:
            c["cells"]["discrete-32"]["ess"], c["cells"]["discrete-128"]["ess"] = 6.0, 20.0
    d = ht.decide(l_cells, s_cells)
    p = d["predictions"]["H43"]
    assert p["clusters"] == 7 and p["sum"] < 0.0 and p["holm_rejected"] and p["verdict"] == "REFUTED"
    assert p["required_clusters"] == 8


def test_the_sign_must_be_the_predicted_one():
    l_cells, s_cells = _good()
    for c in l_cells:
        for p in ("eq32", "eq128"):
            c["pairs"][p]["brier"].update(_test(-5.0), z=-5.0)
    p = ht.decide(l_cells, s_cells)["predictions"]["H44"]
    assert p["holm_rejected"] and p["sum"] < 0.0 and p["verdict"] == "REFUTED"


def test_a_failed_control_voids_every_verdict():
    l_cells, s_cells = _good()
    s_cells = [_s_cell(c["base"], c["level"], 0.05 if c["base"] == 3 else 0.0) for c in s_cells]
    d = ht.decide(l_cells, s_cells)
    assert not d["control"]["pass"]
    assert [t for t, v in d["control"]["tests"].items() if v["holm_rejected"]] == [f"s03/{p}" for p in ht.PAIRS]
    for p in d["predictions"].values():
        assert p["verdict"] == "VOID" and p["verdict_without_control"] == "CONFIRMED"
    assert ht.forecast_score(d["predictions"]) == {"scored": 0}


def test_control_pools_cells_by_their_standard_errors():
    tests = [{"mean": m, "std_error": s} for m, s in ((0.1, 0.3), (-0.2, 0.4))]
    pooled = ht._pool(tests)
    assert pooled["mean"] == pytest.approx(-0.05) and pooled["std_error"] == pytest.approx(0.25)
    assert pooled["z"] == pytest.approx(-0.2) and pooled["p_value"] == pytest.approx(erfc(0.2 / sqrt(2.0)))


def test_a_grid_with_a_hole_is_refused():
    l_cells, s_cells = _good()
    with pytest.raises(ValueError):
        ht.decide(l_cells[:-1], s_cells[:-1])
    with pytest.raises(ValueError):
        ht.decide(l_cells, s_cells[:-6])
    twice = copy.deepcopy(l_cells)
    twice[1] = copy.deepcopy(twice[0])
    with pytest.raises(ValueError):
        ht.decide(twice, s_cells)


def test_forecast_score():
    preds = {
        "H42": {"verdict": "CONFIRMED", "stated_probability": 0.8},
        "H43": {"verdict": "REFUTED", "stated_probability": 0.6},
        "H44": {"verdict": "VOID", "stated_probability": 0.9},
    }
    f = ht.forecast_score(preds)
    assert f["scored"] == 2 and f["confirmed"] == 1 and f["expected"] == pytest.approx(1.4)
    assert f["brier"] == pytest.approx((0.04 + 0.36) / 2)
    assert f["brier_if_exactly_right"] == pytest.approx((0.16 + 0.24) / 2)


def test_described_figures_on_fabricated_cells():
    l_cells, s_cells = _good()
    bases = ht.draw_bases(ht.PILOT_SEED)
    d = ht.decide(l_cells, s_cells)
    r = ht.describe(d, l_cells, s_cells, bases)
    assert r["rule"]["32/all"]["point_side_right"] == 120 and r["rule"]["32/inside"]["cells"] == 60
    assert r["baseline"]["32/all"]["point_side_right"] == 120  # both right for N = 32 here
    assert r["baseline"]["128/all"]["point_side_right"] == 100  # the baseline misses level 2.8
    assert r["rank_correlation"]["32"] < -0.8 and r["rank_correlation"]["128"] < -0.8
    assert r["near_threshold"] == {"32": [], "128": []}
    assert set(r["cluster_tests"]) == {"ahead-32", "behind-32", "ahead-128", "behind-128"} | {
        f"{k}/{s}" for k in ("ahead", "behind", "equal", "rule-over-baseline") for s in ("inside", "outside")
    }
    assert r["cluster_tests"]["behind/outside"]["clusters"] == 10


# ----------------------------------------------------------------------------------- the pipeline
def test_work_units_cover_every_session_once_and_are_reassembled_in_order():
    counts = dict(ht.SESSIONS)
    bases = [{"index": i} for i in range(20)]
    jobs = ht._jobs(counts, bases, 1)
    seen: dict = {}
    for campaign, index, level, start, stop, _seed, st in jobs:
        assert 0 <= start < stop and st["noise_factor"] == LEVELS[level] and st["index"] == index
        seen.setdefault((campaign, index, level), []).extend(range(start, stop))
    expected = {(c, i, lv): counts[c] for c in ("L", "S") for i in range(20) for lv in range(6)}
    assert {k: sorted(v) for k, v in seen.items()} == {k: list(range(n)) for k, n in expected.items()}
    assert jobs[0][0] == "L" and jobs[0][2] == 5  # the costly units first


def test_session_counts_scale_with_a_floor():
    assert ht._counts(1.0) == ht.SESSIONS
    assert ht._counts(0.001) == {"L": 30, "S": 30}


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
    monkeypatch.setattr(ht, "N_BASES", 2)
    monkeypatch.setattr(ht, "N_INSIDE", 1)
    monkeypatch.setattr(ht, "LONG_REPEAT", 2)  # 10 readings
    out = ht.run(scale=0.001, jobs=1, base=ht.PILOT_SEED)
    json.dumps(out)  # serialisable as it stands
    assert out["setting"]["base_seed"] == ht.PILOT_SEED and out["setting"]["readings"]["long"] == 10
    assert [(b["index"], b["stratum"]) for b in out["setting"]["bases"]] == [(0, "inside"), (1, "outside")]
    report = ht.structure_report(out)
    assert report["predictions"] == IDS and report["every_prediction_has_a_verdict"]
    assert report["every_prediction_has_a_probability"]
    assert report["non_finite_numbers"] == 0 and report["numbers"] > 500
    assert report["campaign_cells"] == {"L": 12, "S": 12}
    assert report["campaign_sessions"] == {"L": [30], "S": [30]}
    for path, value in _leaves(report):
        assert path.startswith("/cpu_seconds") or not isinstance(value, float), path
    for word in ("CONFIRMED", "REFUTED", "VOID"):
        assert word not in json.dumps(report)
    cells = out["campaigns"]["L"]["cells"]
    assert [c["name"] for c in cells[:6]] == [f"s00/x{f:g}" for f in LEVELS]
    assert set(out["diagnostic"]) == {c["name"] for c in cells} and set(out["clusters"]) == {"s00", "s01"}
    assert set(out["provenance"]) >= {
        "git_head",
        "dirty",
        "sha256_protocol",
        "sha256_runner",
        "sha256_r38_runner",
        "sha256_r39_runner",
        "sha256_hybrid",
        "sha256_paired",
    }
    assert "reference" not in json.dumps(out["setting"]["filters"])  # no reference filter is run


def test_command_line_refuses_what_would_unblind_or_mislabel(capsys):
    for argv in (
        ["--scale", "0.1"],
        ["--base-seed", "5"],
        ["--structure-only", "--base-seed", str(ht.BASE_SEED)],
        ["--structure-only", "--replay-r39"],
        ["--settings", "--structure-only"],
    ):
        with pytest.raises(SystemExit) as exc:
            ht.main(argv)
        assert exc.value.code == 2, argv
    capsys.readouterr()
    assert ht.main(["--settings"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["bases"] == ht.draw_bases() and shown["levels"] == list(LEVELS)
    assert shown["design_digest"] == ht.design_digest(shown["bases"])


def test_replay_reads_the_streams_of_r39():
    """The replay addresses each filter by its position in the R39 tuple (its stream)."""
    assert ht.R39_FILTERS == (("discrete", 16), ("discrete", 64), ("optimal", 64), ("optimal", 256))
    assert ht.R39_REPLAY == ((0, 0), (8, 0)) and ht.R39_RESULTS == hl.RESULTS
    stored = json.loads(hl.RESULTS.read_text(encoding="utf-8"))
    cells = {(c["base"], c["level"]): c for c in stored["campaigns"]["L"]["cells"]}
    for key in ht.R39_REPLAY:
        assert {"discrete-16", "discrete-64", "optimal-64", "optimal-256"} <= set(cells[key]["cells"])


def test_the_verifier_reads_the_setting_of_the_protocol():
    """The chain `r40` is added with the results; its parser has to read this protocol before the run."""
    verifier = _load("verify_preregistration")
    bases = ht.draw_bases()
    assert verifier.r40_protocol_setting(PROTOCOL.read_text(encoding="utf-8")) == {
        "base_seed": ht.BASE_SEED,
        "bases": len(bases),
        "inside": sum(b["stratum"] == "inside" for b in bases),
        "anchored": sum(b["anchored"] for b in bases),
        "levels": list(ht.LEVELS),
        "sessions_l": ht.SESSIONS["L"],
        "sessions_s": ht.SESSIONS["S"],
        "readings_short": ht.SHORT_READINGS,
        "readings_long": ht.CYCLE_READINGS * ht.LONG_REPEAT,
        "design_digest": ht.design_digest(bases),
    }


# ------------------------------------------------------------------- the draft and the exploration
DRAFT = "c70889e"  # runner, protocol and exploration script before the exploration: not a registration
CHANGED_AT_REGISTRATION = {"FORECAST"}
EXPLORATION = ROOT / "docs" / "HYBRID_TRANSFER_EXPLORATION.json"
explore = _load("hybrid_transfer_explore")


def _at_draft(path: str) -> str | None:
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(ROOT), "show", f"{DRAFT}:{path}"], capture_output=True, check=False)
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


def test_the_runner_differs_from_its_draft_in_the_stated_probabilities_only():
    import ast

    source = _at_draft("scripts/hybrid_transfer.py")
    if source is None:
        pytest.skip(f"needs git history with {DRAFT}")
    old_constants, old_functions, old_imports = _top_level(source)
    constants, functions, imports = _top_level((ROOT / "scripts" / "hybrid_transfer.py").read_text(encoding="utf-8"))
    assert set(old_constants) == set(constants) and old_functions == functions and old_imports == imports
    changed = {k for k in constants if ast.dump(constants[k]) != ast.dump(old_constants[k])}
    assert changed == CHANGED_AT_REGISTRATION
    assert ast.literal_eval(old_constants["FORECAST"]) == dict.fromkeys(IDS, 0.5)  # the draft stated nothing


def test_the_rules_of_the_protocol_are_those_of_the_draft():
    """Prediction and rule of every row, the base settings and the setting (but session counts) are unchanged."""
    draft = _at_draft("docs/HYBRID_TRANSFER_PROTOCOL.md")
    if draft is None:
        pytest.skip(f"needs git history with {DRAFT}")
    old_rows, rows = _prediction_rows(draft), _prediction_rows(_frozen())
    assert {h: r[:2] for h, r in old_rows.items()} == {h: r[:2] for h, r in rows.items()}
    assert [r[2] for r in old_rows.values()] == ["set after the exploration"] * 6
    assert [float(r[2]) for r in rows.values()] == [ht.FORECAST[h] for h in IDS]

    def table(text: str, pattern: str) -> list:
        return re.findall(pattern, text, re.M)

    base_rows = r"^\| \d+ \| (?:inside|outside) \|.*\|\r?$"
    assert table(draft, base_rows) == table(_frozen(), base_rows)
    setting = r"^\| ([a-z][^|]+) \| ([^|]+) \|\r?$"
    old_setting = {k.strip(): v.strip() for k, v in table(draft, setting)}
    new_setting = _setting_table()
    sessions = {"sessions campaign L, per cell", "sessions campaign S, per cell"}
    assert {k: v for k, v in old_setting.items() if k not in sessions} == {
        k: v for k, v in new_setting.items() if k not in sessions
    }
    for section in ("## Scoring against the simulated bit", "## Cluster values", "## The positive control"):
        start = draft.index(section)
        end = draft.index("\n## ", start + 3)
        assert re.sub(r"\s+", " ", draft[start:end]) in re.sub(r"\s+", " ", _frozen()), section


def _exploration() -> dict:
    return json.loads(EXPLORATION.read_text(encoding="utf-8"))


def test_exploration_is_labelled_and_uses_only_pilot_settings():
    doc = _exploration()
    assert doc["schema"] == explore.SCHEMA == "ail-hybrid-transfer-exploration-v1"
    assert doc["status"] == explore.STATUS and doc["status"].startswith("exploratory")
    assert doc["setting"]["seed"] == explore.SEED == ht.PILOT_SEED != ht.BASE_SEED
    assert doc["setting"]["sessions"] == explore.COUNTS == {"L": 250, "S": 125}
    assert doc["setting"]["bases"] == ht.draw_bases(ht.PILOT_SEED)
    assert doc["setting"]["levels"] == list(LEVELS)
    registered = ht.draw_bases()
    assert all(p["k01"] != b["k01"] for p in doc["setting"]["bases"] for b in registered)
    for campaign, sessions in (("L", 250), ("S", 125)):
        cells = doc["campaigns"][campaign]["cells"]
        assert [(c["base"], c["level"]) for c in cells] == [(b, lv) for b in range(20) for lv in range(6)]
        assert {c["sessions"] for c in cells} == {sessions}
    assert doc["projection"]["replicates"] == explore.REPLICATES == 1000
    assert set(doc["projection"]["confirmed_share"]) == set(IDS)
    # run on a clean tree at the draft commit, with the draft's runner
    assert doc["provenance"]["dirty"] is False and doc["provenance"]["git_head"].startswith(DRAFT)
    source = _at_draft("scripts/hybrid_transfer.py")
    if source is not None:
        import hashlib

        assert doc["provenance"]["sha256_runner"] == hashlib.sha256(source.encode("utf-8")).hexdigest()


def test_exploration_verdicts_recomputed_from_its_cells():
    doc = _exploration()
    l_cells, s_cells = doc["campaigns"]["L"]["cells"], doc["campaigns"]["S"]["cells"]
    got = ht.decide(l_cells, s_cells)
    assert {h: p["verdict"] for h, p in got["predictions"].items()} == {
        h: p["verdict"] for h, p in doc["pilot"]["predictions"].items()
    }
    assert got["control"]["pass"] == doc["pilot"]["control"]["pass"]


def test_protocol_quotes_the_exploration_as_stored():
    """Every figure the protocol quotes from the exploration, recomputed from the stored cells."""
    import statistics

    doc = _exploration()
    flat = re.sub(r"\s+", " ", _frozen())
    l_cells, s_cells = doc["campaigns"]["L"]["cells"], doc["campaigns"]["S"]["cells"]
    got = ht.decide(l_cells, s_cells)
    p = got["predictions"]
    assert got["control"]["pass"] and f"{got['control']['largest_abs_z']:.2f}" == "2.49"
    assert "the largest of the 84 `|z|` is 2.49" in flat
    assert [p[h]["verdict"] for h in IDS] == ["CONFIRMED"] * 4 + ["REFUTED", "CONFIRMED"]
    assert all(p[h]["t_test_holm_rejected"] for h in IDS[:4])
    for h in ("H42", "H44"):
        assert p[h]["clusters"] == 20 and p[h]["p_value"] == 2 / 2**20
        assert all(v[ht.CLUSTER_TESTS[h][0]] > 0.0 for v in got["clusters"].values())
    assert p["H43"]["clusters"] == 11 and f"{p['H43']['sum']:.2f}" == "-18.75" and p["H43"]["p_value"] == 4 / 2**11
    behind = [v["behind"] for v in got["clusters"].values() if v["behind"] is not None]
    assert sum(v < 0.0 for v in behind) == 10 and "11 contributing, sum -18.75, p-value 0.00195" in flat
    assert p["H45"]["clusters"] == 18 and f"{p['H45']['sum']:+.2f}" == "+5.87"
    assert f"{p['H45']['p_value']:.6f}" == "0.000137" and "sum +5.87, p-value 0.000137" in flat
    delta = [v["rule-over-baseline"] for v in got["clusters"].values() if v["rule-over-baseline"] is not None]
    assert (f"{min(delta):.2f}", f"{max(delta):.2f}") == ("-0.04", "1.25") and "between -0.04 and 1.25" in flat
    acc = p["H46"]["accuracy"]
    assert (acc["32"]["decided_ahead"], acc["32"]["decided_behind"]) == (12, 5)
    assert (acc["32"]["right_ahead"], acc["32"]["right_behind"], acc["128"]["decided"]) == (12, 5, 1)
    assert '17 of 120 (12 "ahead", 5 "behind", the rule right in all 17)' in flat
    assert p["H47"]["zone"] == 165 and p["H47"]["decided_behind_in_zone"] == []
    zone = [r[f"z_{n}"] for r in got["cells"].values() for n in ("32", "128") if r[f"safe_{n}"]]
    assert f"{min(zone):.2f}" == "-1.21" and "165 of the 240" in flat and "-1.21" in flat
    # the price of the bit
    for pair, figure in (("32", "0.114"), ("128", "0.078"), ("eq32", "0.163"), ("eq128", "0.113")):
        ratios = [abs(c[pair]["y"]["z"]) / abs(c[pair]["t"]["z"]) for c in s_cells if abs(c[pair]["t"]["z"]) > 2]
        assert f"{statistics.median(ratios):.3f}" == figure and figure in flat
    # run times and the projection
    seconds = doc["pilot"]["reported"]["seconds_per_session"]
    for label, figure in (("discrete-32", "0.0079"), ("optimal-128", "0.0104"), ("discrete-128", "0.0271")):
        assert f"{seconds[label]:.4f}" == figure and f"`{label}` {figure} s" in flat
    share = doc["projection"]["confirmed_share"]
    assert [round(100 * share[h], 1) for h in IDS] == [100.0, 99.4, 100.0, 99.9, 4.4, 2.8]
    # H46: one "behind" cell of N = 128 within reach of the Holm limit with four times the sessions
    cells128 = [r["z_128"] for r in got["cells"].values() if r["rule_128"] == -1]
    assert len(cells128) == 16 and sum(z <= -1.77 for z in cells128) == 1
    # the stated probabilities in the protocol are those of the runner
    assert ht.FORECAST == {"H42": 0.95, "H43": 0.8, "H44": 0.95, "H45": 0.85, "H46": 0.1, "H47": 0.85}
