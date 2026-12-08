"""R38: runner of the blind follow-up -- settings sampler, decision rules, plumbing.

No test in this file runs a filter on a registered setting. The sampler is checked on the
parameters it draws, the decision rules on fabricated aggregates, the per-session functions on
the default model (its R37 figures are public) and the whole pipeline on pilot settings with
shortened plans, of which only the structure is looked at.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import re
import sys
from math import ceil, erfc, sqrt
from pathlib import Path

import pytest

from atomic_information_lab.hybrid import (
    DEFAULT_HYBRID_MODEL,
    HybridModel,
    fixed_lag_initial,
    particle_filter,
    simulate_session,
)
from atomic_information_lab.paired import predictive_check, stream_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_BLIND_PROTOCOL.md"


def _load():
    spec = importlib.util.spec_from_file_location("hybrid_blind", ROOT / "scripts" / "hybrid_blind.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hybrid_blind"] = mod
    spec.loader.exec_module(mod)
    return mod


hb = _load()
PAIRS = ("optimal-256-minus-discrete-64", "bootstrap-256-minus-discrete-64")
IDS = [f"H{i}" for i in range(17, 30)]


# ------------------------------------------------------------------------------------- the sampler
def _draw_again(base: int, index: int) -> dict:
    """The sampling rule of the protocol, written out again (not imported from the runner)."""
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
    st["noise_factor"] = log_uniform(0.25, 4.0)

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
    backaction = {"fast": 1.0, "precise": 3.5, "reference": 0.55}
    mean_backaction = sum(backaction[n] for n in st["long_cycle"]) / 4
    st["lag"] = min(100, ceil(3.0 / ((st["k01"] + st["k10"]) * mean_backaction)))
    return st


def test_settings_follow_the_declared_rule():
    settings = hb.draw_settings()
    assert settings == hb.draw_settings() and len(settings) == 12
    assert settings == [_draw_again(hb.BASE_SEED, i) for i in range(12)]
    assert [st["anchored"] for st in settings] == [True] * 8 + [False] * 4
    limits = {
        "k01": (0.07 / 3, 0.21),
        "k10": (0.015, 0.135),
        "prior_one": (0.2, 0.8),
        "bias_prior_var": (0.0625, 1.0),
        "bias_drift_var": (0.001, 0.1),
        "noise_factor": (0.25, 4.0),
    }
    for st in settings:
        for name, (low, high) in limits.items():
            assert low * 0.9995 <= st[name] <= high * 1.0005, (st["index"], name)  # four significant digits
        assert st["bias_ar"] == 1.0 or 0.9 <= st["bias_ar"] <= 1.0
        short, cycle = st["short_plan"], st["long_cycle"]
        assert len(short) == 10 and len(cycle) == 4 and set(short) | set(cycle) <= {"fast", "precise", "reference"}
        assert sum(n != "reference" for n in short) >= 5 and sum(n != "reference" for n in cycle) >= 2
        assert ("reference" in short) == ("reference" in cycle) == st["anchored"]
        assert 1 <= st["lag"] <= 100
        model = hb.model_of(st)
        assert type(model) is HybridModel
        assert (model.k01, model.k10, model.prior_one, model.bias_ar) == (
            st["k01"],
            st["k10"],
            st["prior_one"],
            st["bias_ar"],
        )
        for a, b in zip(model.actions, DEFAULT_HYBRID_MODEL.actions, strict=True):
            assert a.noise_var == b.noise_var * st["noise_factor"]
            assert (a.name, a.backaction, a.reads_reference) == (b.name, b.backaction, b.reads_reference)


def test_pilot_settings_are_other_settings_and_the_digest_sees_any_change():
    settings = hb.draw_settings()
    pilot = hb.draw_settings(hb.PILOT_SEED)
    assert hb.PILOT_SEED != hb.BASE_SEED != hb.R37_SEED
    assert all(a["k01"] != b["k01"] for a, b in zip(settings, pilot, strict=True))
    digest = hb.settings_digest(settings)
    assert re.fullmatch(r"[0-9a-f]{64}", digest) and digest != hb.settings_digest(pilot)
    changed = copy.deepcopy(settings)
    changed[3]["lag"] += 1
    assert hb.settings_digest(changed) != digest


def test_lag_rule_on_the_default_model():
    # (0.07 + 0.045) * mean backaction (1 + 1 + 3.5 + 0.55) / 4 = 0.1739 per reading; 3 / 0.1739 = 17.2
    assert hb.lag_of(0.07, 0.045, ["fast", "fast", "precise", "reference"]) == 18
    assert hb.lag_of(0.001, 0.001, ["fast", "fast", "fast", "fast"]) == 100  # capped
    assert hb.lag_of(0.21, 0.135, ["precise"] * 4) == 3


def _protocol_rows() -> dict:
    frozen = PROTOCOL.read_text(encoding="utf-8").split("\n## Deviations")[0]
    return {m.group(1).strip(): m.group(2).strip() for m in re.finditer(r"^\| ([^|]+) \| ([^|]+) \|\r?$", frozen, re.M)}


def test_protocol_and_runner_state_the_same_setting():
    rows = _protocol_rows()
    assert int(rows["base seed"]) == hb.BASE_SEED
    assert int(rows["settings"]) == hb.N_SETTINGS and int(rows["settings with reference readings"]) == hb.N_ANCHORED
    for name, label in (
        ("D", "sessions campaign D, per setting"),
        ("E", "sessions campaign E, per setting"),
        ("E_subset", "sessions campaign E with the two large filters, per setting"),
        ("F", "sessions campaign F, per setting"),
        ("G1", "sessions campaign G1"),
        ("G2", "sessions campaign G2"),
    ):
        assert int(rows[label]) == hb.SESSIONS[name], label
    assert int(rows["readings short plan"]) == hb.SHORT_READINGS
    assert int(rows["readings long plan"]) == hb.CYCLE_READINGS * hb.LONG_REPEAT
    assert int(rows["readings very long plan"]) == hb.CYCLE_READINGS * hb.VERY_LONG_REPEAT
    assert rows["settings digest"] == hb.settings_digest(hb.draw_settings())


# ------------------------------------------------------------------------------ rules on fabricated figures
def test_limits():
    for tests in (72, 144):  # union bound: tests * P(|Z| > limit) = family level
        assert tests * erfc(hb.z_limit(tests) / sqrt(2.0)) == pytest.approx(0.01, rel=1e-9)
    assert hb.z_limit(144) > hb.z_limit(72) > 3.5
    assert hb.rejection_limit(400) == pytest.approx(0.05 + 3.0 * sqrt(0.05 * 0.95 / 400), rel=1e-14)


def test_holm_counts_and_pooled_z():
    tests = {
        "a": {"difference": 1.0, "p_value": 1e-6},
        "b": {"difference": -1.0, "p_value": 1e-6},
        "c": {"difference": 1.0, "p_value": 0.4},
        "d": {"difference": 2.0, "p_value": 0.03},  # below 0.05 alone, above its Holm threshold 0.05 / 2
    }
    assert hb.holm_counts(tests) == {"positive_rejected": 1, "negative_rejected": 1}
    assert [tests[k]["holm_rejected"] for k in "abcd"] == [True, True, False, False]
    assert hb.pooled_z([{"difference": 1.0, "std_error": 3.0}, {"difference": 2.0, "std_error": 4.0}]) == 0.6
    assert hb.pooled_z([{"difference": 0.0, "std_error": 0.0}]) == 0.0
    assert hb.pooled_z([{"difference": 0.5, "std_error": 0.0}]) == float("inf")
    assert hb.pooled_z([{"difference": -0.5, "std_error": 0.0}]) == float("-inf")


def _good():
    """Aggregates far inside every rule: all thirteen predictions confirmed."""
    settings = [{"index": i, "anchored": i < 8} for i in range(12)]
    cells = [f"{kind}-{n}" for n in (16, 64) for kind in ("bootstrap", "optimal", "discrete")]
    test = {"difference": 1e-3, "std_error": 1e-4, "low": 8e-4, "high": 1.2e-3, "p_value": 1e-12}
    d = [
        {
            "optimal_minus_discrete_16": dict(test),
            "factor_optimal_over_discrete_16": 1000.0,
            "likelihood_ratio": {c: {"z": 0.5} for c in cells},
            "identity_gap_current": {c: {"z": -0.5} for c in cells},
            "identity_gap_initial": {c: {"z": 0.2} for c in cells},
        }
        for _ in settings
    ]
    e = [
        {
            "sessions": 400,
            "mse_against_reference": {pair: dict(test) for pair in PAIRS},
            "brier": {pair: dict(test) for pair in PAIRS},
            "subset": {"mse_optimal_256": 1e-4, "mse_optimal_4096": 1e-5},
            "cells": {
                "discrete-64": {"loglik_error_mean": 0.001, "loglik_error_sd": 0.05, "check_rejection_rate": 0.03}
            },
            "reference": {"mean_abs_change_after_lag": 0.001},
        }
        for _ in settings
    ]
    f = {i: {c: {"brier_initial_last_minus_lag": dict(test)} for c in ("discrete-16", "discrete-64")} for i in range(8)}
    g1 = {"late_over_early": {"ratio": 1.1, "log_std_error": 0.1, "low": 0.9, "high": 1.34}}
    g2 = {"mse_factors": {"optimal-256-to-1024": {"ratio": 3.9, "log_std_error": 0.05, "low": 3.5, "high": 4.3}}}
    return d, e, f, g1, g2, settings


def _verdicts(change=None) -> dict:
    d, e, f, g1, g2, settings = _good()
    if change is not None:
        change(d, e, f, g1, g2)
    out = hb.decide(d, e, f, g1, g2, settings)
    assert list(out) == IDS
    json.dumps(out)
    return {k: v["verdict"] for k, v in out.items()}


def test_fabricated_good_figures_confirm_everything():
    assert _verdicts() == dict.fromkeys(IDS, "CONFIRMED")


def _weak(test):
    test["p_value"] = 0.5


def _reversed(test):
    test["difference"] = -abs(test["difference"])


def _h17_three_weak(d, e, f, g1, g2):
    for i in (0, 5, 11):
        _weak(d[i]["optimal_minus_discrete_16"])


def _h18_four_small(d, e, f, g1, g2):
    for i in (1, 2, 3, 9):
        d[i]["factor_optimal_over_discrete_16"] = 9.99


def _h21_three_weak(d, e, f, g1, g2):
    for i in (0, 1, 2):
        _weak(e[i]["mse_against_reference"][PAIRS[1]])


def _h22_small(d, e, f, g1, g2):
    for s in e:
        s["brier"][PAIRS[0]]["difference"] = 5e-5  # pooled z = 12 * 5e-5 / (1e-4 * sqrt(12)) = 1.7


def _h27_small(d, e, f, g1, g2):
    for s in f.values():
        s["discrete-64"]["brier_initial_last_minus_lag"]["difference"] = 5e-5  # pooled z = 1.4


CROSSINGS = {
    "H17 nine of twelve": ("H17", _h17_three_weak),
    "H17 one reversed": ("H17", lambda d, e, f, g1, g2: _reversed(d[4]["optimal_minus_discrete_16"])),
    "H18 eight of twelve": ("H18", _h18_four_small),
    "H19 one cell": ("H19", lambda d, e, f, g1, g2: d[7]["likelihood_ratio"]["bootstrap-16"].update(z=-3.82)),
    "H20 current bit": ("H20", lambda d, e, f, g1, g2: d[0]["identity_gap_current"]["optimal-64"].update(z=3.99)),
    "H20 written bit": ("H20", lambda d, e, f, g1, g2: d[11]["identity_gap_initial"]["discrete-16"].update(z=-3.99)),
    "H21 nine of twelve": ("H21", _h21_three_weak),
    "H21 one reversed": ("H21", lambda d, e, f, g1, g2: _reversed(e[10]["mse_against_reference"][PAIRS[0]])),
    "H22 pooled": ("H22", _h22_small),
    "H23 anchored": ("H23", lambda d, e, f, g1, g2: e[3]["subset"].update(mse_optimal_4096=1.7e-5)),
    "H24 spread": ("H24", lambda d, e, f, g1, g2: e[7]["cells"]["discrete-64"].update(loglik_error_sd=0.5)),
    "H24 mean": ("H24", lambda d, e, f, g1, g2: e[0]["cells"]["discrete-64"].update(loglik_error_mean=-0.1)),
    "H25 anchored": ("H25", lambda d, e, f, g1, g2: e[2]["reference"].update(mean_abs_change_after_lag=0.01)),
    "H26 any setting": ("H26", lambda d, e, f, g1, g2: e[9]["cells"]["discrete-64"].update(check_rejection_rate=0.083)),
    "H27 pooled": ("H27", _h27_small),
    "H27 one reversed": ("H27", lambda d, e, f, g1, g2: _reversed(f[6]["discrete-16"]["brier_initial_last_minus_lag"])),
    "H28 upper end": ("H28", lambda d, e, f, g1, g2: g1["late_over_early"].update(high=2.0)),
    "H29 above four": ("H29", lambda d, e, f, g1, g2: g2["mse_factors"]["optimal-256-to-1024"].update(low=4.01)),
    "H29 below four": ("H29", lambda d, e, f, g1, g2: g2["mse_factors"]["optimal-256-to-1024"].update(high=3.99)),
}


@pytest.mark.parametrize("name", sorted(CROSSINGS))
def test_crossing_one_rule_refutes_exactly_that_prediction(name):
    target, change = CROSSINGS[name]
    assert _verdicts(change) == {k: ("REFUTED" if k == target else "CONFIRMED") for k in IDS}


KEPT = {
    "H17 ten of twelve": lambda d, e, f, g1, g2: [_weak(d[i]["optimal_minus_discrete_16"]) for i in (0, 5)],
    "H18 nine of twelve, one exact": lambda d, e, f, g1, g2: [
        d[i].update(factor_optimal_over_discrete_16=v) for i, v in ((1, 9.0), (2, 9.0), (3, 9.0), (4, None), (5, 10.0))
    ],
    "H19 at the limit": lambda d, e, f, g1, g2: d[7]["likelihood_ratio"]["bootstrap-16"].update(z=-3.81),
    "H20 at the limit": lambda d, e, f, g1, g2: d[0]["identity_gap_current"]["optimal-64"].update(z=3.97),
    "H23 without reference readings": lambda d, e, f, g1, g2: e[9]["subset"].update(mse_optimal_4096=1e-3),
    "H24 without reference readings": lambda d, e, f, g1, g2: e[11]["cells"]["discrete-64"].update(loglik_error_sd=3.0),
    "H25 without reference readings": lambda d, e, f, g1, g2: e[8]["reference"].update(mean_abs_change_after_lag=0.2),
    "H26 at the limit": lambda d, e, f, g1, g2: e[9]["cells"]["discrete-64"].update(check_rejection_rate=0.0825),
    "H28 below two": lambda d, e, f, g1, g2: g1["late_over_early"].update(high=1.999),
    "H29 four at the lower end": lambda d, e, f, g1, g2: g2["mse_factors"]["optimal-256-to-1024"].update(low=4.0),
}


@pytest.mark.parametrize("name", sorted(KEPT))
def test_figures_just_inside_a_rule_keep_every_verdict(name):
    assert _verdicts(KEPT[name]) == dict.fromkeys(IDS, "CONFIRMED")


# ------------------------------------------------------------------------- per-session functions
def test_short_session_replays_campaign_a_of_r37():
    """The short-plan function, fed with the R37 streams, gives the stored R37 figures (all 2000 sessions)."""
    figures = hb.replay_r37(jobs=1, sessions_b=0)
    assert len(figures) == 9 and {f.split("/")[0] for f, _s, _r in figures} == {"A", "H3", "H4"}
    for figure, stored, recomputed in figures:
        assert recomputed == pytest.approx(stored, rel=1e-6, abs=1e-18), figure  # other platforms: last digits


def test_long_session_against_a_direct_computation():
    model, plan, lag = DEFAULT_HYBRID_MODEL, ("fast", "fast", "precise", "reference") * 10, 6
    seeds = {"session": 11, "ref": 12, "cell": 13, "extra": 14}
    row = hb.long_session(
        model,
        plan,
        (("optimal", 16),),
        ("discrete", 64),
        lag,
        seeds["session"],
        [seeds["cell"]],
        seeds["ref"],
        extra=(("bootstrap", 32),),
        extra_seeds=[seeds["extra"]],
        block=10,
    )
    s = simulate_session(model, plan, seeds["session"])
    ref = particle_filter(model, plan, s.readings, particles=64, kind="discrete", seed=seeds["ref"])
    t = particle_filter(model, plan, s.readings, particles=16, kind="optimal", seed=seeds["cell"])
    x = particle_filter(model, plan, s.readings, particles=32, kind="bootstrap", seed=seeds["extra"])
    sq = [(a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)]
    cell, reference = row["optimal-16"], row["reference"]
    assert set(row) == {"reference", "optimal-16", "extra-bootstrap-32"}
    assert cell["sq"] == pytest.approx(sum(sq) / 40, rel=1e-12)
    assert cell["sq_q1"] == pytest.approx(sum(sq[:10]) / 10, rel=1e-12)
    assert cell["sq_q4"] == pytest.approx(sum(sq[30:]) / 10, rel=1e-12)
    assert cell["sq_blocks"] == pytest.approx([sum(sq[j : j + 10]) / 10 for j in range(0, 40, 10)], rel=1e-12)
    assert cell["brier"] == pytest.approx(sum((a - b) ** 2 for a, b in zip(s.states, t.current, strict=True)) / 40)
    assert cell["loglik_error"] == pytest.approx(t.log_likelihood[-1] - ref.log_likelihood[-1], abs=1e-12)
    assert cell["brier_initial_last"] == pytest.approx((s.initial - t.initial[-1]) ** 2, abs=1e-15)
    assert cell["brier_initial_lag"] == pytest.approx((s.initial - t.initial[lag - 1]) ** 2, abs=1e-15)
    assert cell["sq_initial_last"] == pytest.approx((ref.initial[-1] - t.initial[-1]) ** 2, abs=1e-15)
    assert cell["sq_initial_lag"] == pytest.approx((ref.initial[-1] - fixed_lag_initial(t, lag)) ** 2, abs=1e-15)
    assert cell["collapsed"] == float(t.initial[-1] in (0.0, 1.0))
    assert cell["reject"] == float(predictive_check(t.pit, 0.05).reject)
    assert reference["settle"] == pytest.approx(abs(ref.initial[lag - 1] - ref.initial[-1]), abs=1e-15)
    assert reference["brier"] == pytest.approx(
        sum((a - b) ** 2 for a, b in zip(s.states, ref.current, strict=True)) / 40
    )
    assert reference["entropy"] == pytest.approx(sum(p * (1 - p) for p in ref.current) / 40)
    assert row["extra-bootstrap-32"] == pytest.approx(
        sum((a - b) ** 2 for a, b in zip(x.current, ref.current, strict=True)) / 40, rel=1e-12
    )


def test_lag_session_against_a_direct_computation():
    model, plan, lag = DEFAULT_HYBRID_MODEL, ("fast", "precise", "reference", "fast") * 30, 9
    row = hb.lag_session(model, plan, (("bootstrap", 16), ("discrete", 16)), lag, 21, [22, 23])
    s = simulate_session(model, plan, 21)
    for label, kind, seed in (("bootstrap-16", "bootstrap", 22), ("discrete-16", "discrete", 23)):
        t = particle_filter(model, plan, s.readings, particles=16, kind=kind, seed=seed)
        assert row[label]["brier_initial_last"] == pytest.approx((s.initial - t.initial[-1]) ** 2, abs=1e-15)
        assert row[label]["brier_initial_lag"] == pytest.approx((s.initial - t.initial[lag - 1]) ** 2, abs=1e-15)
        assert row[label]["collapsed"] == float(t.initial[-1] in (0.0, 1.0))
    assert row["bootstrap-16"]["collapsed"] == 1.0  # 120 readings and 16 sampled particles: one ancestor is left


# ----------------------------------------------------------------------------------- the pipeline
def test_work_units_cover_every_session_once_and_are_reassembled_in_order():
    counts = dict(hb.SESSIONS)
    settings = [{"index": i, "anchored": i < 8} for i in range(12)]
    jobs = hb._jobs(counts, settings, 1)
    seen: dict = {}
    for campaign, index, start, stop, _base, _st, subset in jobs:
        assert 0 <= start < stop
        if campaign == "E":
            assert subset == 40 and (stop <= 40 or start >= 40)  # the costly sessions form their own unit
        seen.setdefault((campaign, index), []).extend(range(start, stop))
    expected = {("G1", -1): counts["G1"], ("G2", -1): counts["G2"]}
    expected.update({("D", i): counts["D"] for i in range(12)})
    expected.update({("E", i): counts["E"] for i in range(12)})
    expected.update({("F", i): counts["F"] for i in range(8)})
    assert {k: sorted(v) for k, v in seen.items()} == {k: list(range(n)) for k, n in expected.items()}
    done = [
        ("D", 0, 4, ["e", "f"], 1.0),
        ("D", 0, 0, ["a", "b"], 2.0),
        ("G2", -1, 0, ["x"], 0.5),
        ("D", 0, 2, ["c", "d"], 3.0),
    ]
    rows, seconds = hb._collect(done)
    assert rows == {("D", 0): ["a", "b", "c", "d", "e", "f"], ("G2", -1): ["x"]}
    assert seconds == {"D": 6.0, "G2": 0.5}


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
    """Every campaign, aggregation and rule runs end to end; only the structure of the output is asserted."""
    monkeypatch.setattr(hb, "N_SETTINGS", 3)
    monkeypatch.setattr(hb, "N_ANCHORED", 2)
    monkeypatch.setattr(hb, "LONG_REPEAT", 10)  # 40 readings
    monkeypatch.setattr(hb, "VERY_LONG_REPEAT", 20)  # 80 readings
    monkeypatch.setattr(hb, "G1_BLOCK", 8)
    monkeypatch.setattr(hb, "E_REFERENCE", ("discrete", 32))
    monkeypatch.setattr(hb, "G1_REFERENCE", ("discrete", 32))
    monkeypatch.setattr(hb, "E_EXTRA", (("optimal", 64), ("discrete", 48)))
    out = hb.run(scale=0.001, jobs=1, base=hb.PILOT_SEED)
    json.dumps(out)  # serialisable as it stands
    assert out["setting"]["base_seed"] == hb.PILOT_SEED and out["setting"]["sessions"]["E_subset"] == 2
    assert [st["index"] for st in out["setting"]["settings"]] == [0, 1, 2]
    report = hb.structure_report(out)
    assert report["predictions"] == IDS and report["every_prediction_has_a_verdict"]
    assert report["non_finite_numbers"] == 0 and report["numbers"] > 500
    assert report["campaign_sessions"] == {"D": [30] * 3, "E": [30] * 3, "F": [30] * 2, "G1": 30, "G2": 30}
    # the report itself carries no figure of the run: only counts, names, flags and run times
    for path, value in _leaves(report):
        assert path.startswith("/cpu_seconds") or not isinstance(value, float), path
    assert "CONFIRMED" not in json.dumps(report) and "REFUTED" not in json.dumps(report)
    # provenance names the files that produced the numbers
    assert set(out["provenance"]) >= {"git_head", "dirty", "sha256_protocol", "sha256_runner", "sha256_hybrid"}


def test_command_line_refuses_what_would_unblind_or_mislabel(capsys):
    for argv in (
        ["--scale", "0.1"],
        ["--base-seed", "5"],
        ["--structure-only", "--base-seed", str(hb.BASE_SEED)],
        ["--structure-only", "--replay-r37"],
        ["--settings", "--structure-only"],
    ):
        with pytest.raises(SystemExit) as exc:
            hb.main(argv)
        assert exc.value.code == 2, argv
    capsys.readouterr()
    assert hb.main(["--settings"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["settings"] == hb.draw_settings() and shown["settings_digest"] == hb.settings_digest(shown["settings"])
