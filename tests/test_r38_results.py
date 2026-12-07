"""R38: the registered blind run -- its verdicts, its settings, its provenance and its chain.

Six independent lines of evidence about ``docs/HYBRID_BLIND_RESULTS.json``:

* every verdict follows from the figures of the campaigns by the registered rules, re-applied
  here with code that shares nothing with the runner (own Holm procedure, own pooling, own
  normal quantile);
* the blocks stored next to each verdict are those same campaign figures, and every stored
  interval and p-value agrees with its standard error;
* the stored settings are the twelve rows the protocol printed before the run and the settings
  the runner draws today, and their digest is the registered one;
* the N = 16 cells of campaign D are recomputed for two settings from the current package with
  the registered streams (2000 sessions each), and the first 40 sessions of campaign E for one
  setting (reference and ``discrete-64``); both agree with the stored figures;
* the run happened at the registration commit itself on a clean tree, and the files hashed into
  the results are the files of that commit (from git);
* the ``r38`` chain passes the fail-closed verifier, and every way of breaking the chain that is
  tried here makes it fail at the expected check.

The outcome is pinned as well: which predictions held, the Brier score of the probabilities
stated before the run, and the statements the README and FINDINGS make about the figures.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from math import erfc, exp, fsum, inf, sqrt
from pathlib import Path

import pytest

from atomic_information_lab.hybrid import (
    DEFAULT_HYBRID_MODEL,
    PARTICLE_SCOPE,
    HybridModel,
    exact_filter,
    particle_filter,
    simulate_session,
)
from atomic_information_lab.paired import stream_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/HYBRID_BLIND_PROTOCOL.md"
RESULTS = "docs/HYBRID_BLIND_RESULTS.json"
RUNNER = "scripts/hybrid_blind.py"
REGISTRATION = "2c4d883c82e1b65a67179d6a90cfda2cf1fbd544"
RESULTS_COMMIT = "ae4312c47758621f6dccb424bed4139d57460a31"
REGISTERED_HASHES = {
    "sha256_protocol": PROTOCOL,
    "sha256_runner": RUNNER,
    "sha256_hybrid": "src/atomic_information_lab/hybrid.py",
    "sha256_paired": "src/atomic_information_lab/paired.py",
}
BASE_SEED = 3820261207
DIGEST = "3f34875a983ee964cbf987f164fd543a29be5908c2459dac5e0382160a9641dd"
IDS = [f"H{i}" for i in range(17, 30)]
SESSIONS = {"D": 2000, "E": 400, "E_subset": 40, "F": 500, "G1": 400, "G2": 8000}
D_CELLS = tuple(f"{kind}-{n}" for n in (16, 64) for kind in ("bootstrap", "optimal", "discrete"))
E_CELLS = ("discrete-16", "discrete-64", "optimal-256", "bootstrap-256")
F_CELLS = ("discrete-16", "discrete-64")
PAIRS = ("optimal-256-minus-discrete-64", "bootstrap-256-minus-discrete-64")
ALL, ANCHORED = range(12), range(8)
Z95 = 1.959963984540054
ACTIONS = {"f": "fast", "p": "precise", "r": "reference"}


def _stored():
    return json.loads((ROOT / RESULTS).read_text(encoding="utf-8"))


def _s(i):
    return f"s{i:02d}"


# ------------------------------------------------------------------ the rules, written out again
def _holm(p_values, alpha=0.05):
    """Holm's step-down procedure (not imported from the package)."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    rejected = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        rejected[i] = True
    return rejected


def _signs(tests):
    """Number of positive and of negative differences that Holm rejects, over all ``tests`` at once."""
    names = sorted(tests)
    rejected = dict(zip(names, _holm([tests[n]["p_value"] for n in names]), strict=True))
    positive = {n for n in names if rejected[n] and tests[n]["difference"] > 0}
    negative = {n for n in names if rejected[n] and tests[n]["difference"] < 0}
    return positive, negative, rejected


def _pooled(tests):
    tests = list(tests)
    return fsum(t["difference"] for t in tests) / sqrt(fsum(t["std_error"] ** 2 for t in tests))


def _two_sided_limit(tests, family_level=0.01):
    """z with ``P(|Z| > z) = family_level / tests``, by bisection on the complementary error function."""
    target, low, high = family_level / tests, 0.0, 10.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if erfc(mid / sqrt(2.0)) > target else (low, mid)
    return 0.5 * (low + high)


def _within(v, centre, limit):
    if v["std_error"] == 0.0:
        return v["mean"] == centre
    return abs(v["mean"] - centre) <= limit * v["std_error"]


def _derive(r):
    """The thirteen verdicts from the campaign figures alone (the ``predictions`` block is not read)."""
    camp = r["campaigns"]
    d, e, f, g1, g2 = camp["D"]["settings"], camp["E"]["settings"], camp["F"]["settings"], camp["G1"], camp["G2"]
    positive, negative, _ = _signs({_s(i): d[i]["optimal_minus_discrete_16"] for i in ALL})
    factors = [
        d[i]["mse_current"]["optimal-16"] / d[i]["mse_current"]["discrete-16"]
        if d[i]["mse_current"]["discrete-16"] > 0.0
        else inf
        for i in ALL
    ]
    lr_limit, gap_limit = _two_sided_limit(72), _two_sided_limit(144)
    pos_e, neg_e, _ = _signs({f"{pair}/{_s(i)}": e[i]["mse_against_reference"][pair] for pair in PAIRS for i in ALL})
    rate_limit = 0.05 + 3.0 * sqrt(0.05 * 0.95 / 400)
    h27 = []
    for cell in F_CELLS:
        tests = {_s(i): f[_s(i)][cell]["brier_initial_last_minus_lag"] for i in ANCHORED}
        h27.append(_pooled(tests.values()) >= 3.0 and not _signs(tests)[1])
    growth, rate = g1["late_over_early"], g2["mse_factors"]["optimal-256-to-1024"]
    ok = {
        "H17": len(positive) >= 10 and not negative,
        "H18": sum(v >= 10.0 for v in factors) >= 9,
        "H19": all(_within(d[i]["likelihood_ratio"][c], 1.0, lr_limit) for i in ALL for c in D_CELLS),
        "H20": all(
            _within(d[i][f"identity_gap_{which}"][c], 0.0, gap_limit)
            for i in ALL
            for c in D_CELLS
            for which in ("current", "initial")
        ),
        "H21": all(sum(name.startswith(pair + "/") for name in pos_e) >= 10 for pair in PAIRS) and not neg_e,
        "H22": all(_pooled(e[i]["brier"][pair] for i in ALL) >= 3.0 for pair in PAIRS),
        "H23": all(6.0 * e[i]["subset"]["mse_optimal_4096"] <= e[i]["subset"]["mse_optimal_256"] for i in ANCHORED),
        "H24": all(
            abs(e[i]["cells"]["discrete-64"]["loglik_error_mean"]) < 0.1
            and e[i]["cells"]["discrete-64"]["loglik_error_sd"] < 0.5
            for i in ANCHORED
        ),
        "H25": all(e[i]["reference"]["mean_abs_change_after_lag"] < 0.01 for i in ANCHORED),
        "H26": all(e[i]["cells"]["discrete-64"]["check_rejection_rate"] <= rate_limit for i in ALL),
        "H27": all(h27),
        "H28": growth["high"] < 2.0,
        "H29": rate["low"] <= 4.0 <= rate["high"],
    }
    return {k: ("CONFIRMED" if v else "REFUTED") for k, v in ok.items()}


# ------------------------------------------------------------------ shape and scope
def test_results_carry_scope_setting_and_all_thirteen_predictions():
    r = _stored()
    assert r["schema"] == "ail-hybrid-blind-v1" and r["scope"] == PARTICLE_SCOPE
    assert r["status"].startswith("pre-registered") and "G1, G2 not blind" in r["status"]
    st, camp = r["setting"], r["campaigns"]
    assert st["base_seed"] == BASE_SEED and st["scale"] == 1.0 and st["sessions"] == SESSIONS
    assert st["readings"] == {"short": 10, "long": 200, "very_long": 2000} and st["anchored_settings"] == 8
    assert (st["d_cells"], st["e_cells"], st["f_cells"]) == (list(D_CELLS), list(E_CELLS), list(F_CELLS))
    assert (st["e_reference"], st["e_extra"]) == ("discrete-1024", ["optimal-4096", "discrete-4096"])
    assert (st["g1_cell"], st["g1_reference"]) == ("discrete-64", "discrete-1024")
    assert st["g2_cells"] == [f"{kind}-{n}" for kind in ("optimal", "bootstrap") for n in (64, 256, 1024)]
    assert [len(camp[c]["settings"]) for c in "DEF"] == [12, 12, 8]
    assert list(camp["F"]["settings"]) == [_s(i) for i in ANCHORED]
    assert {x["sessions"] for x in camp["D"]["settings"]} == {2000}
    assert {(x["sessions"], x["subset_sessions"]) for x in camp["E"]["settings"]} == {(400, 40)}
    assert {x["sessions"] for x in camp["F"]["settings"].values()} == {500}
    assert (camp["G1"]["sessions"], camp["G1"]["readings"]) == (400, 2000)
    assert (camp["G2"]["sessions"], camp["G2"]["readings"]) == (8000, 10)
    assert list(r["predictions"]) == IDS
    assert all(p["verdict"] in ("CONFIRMED", "REFUTED") for p in r["predictions"].values())
    for x in camp["D"]["settings"]:
        assert set(x["mse_current"]) == set(x["likelihood_ratio"]) == set(D_CELLS)
    for x in camp["E"]["settings"]:
        assert set(x["cells"]) == set(E_CELLS) and set(x["mse_against_reference"]) == set(x["brier"]) == set(PAIRS)


def _numbers(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _numbers(value)
    elif isinstance(node, list):
        for value in node:
            yield from _numbers(value)
    elif isinstance(node, float):
        yield node


def test_no_figure_is_missing_or_not_a_number():
    r = _stored()
    values = list(_numbers(r["campaigns"])) + list(_numbers(r["predictions"]))
    assert len(values) >= 2900 and all(v == v and abs(v) != inf for v in values)
    text = (ROOT / RESULTS).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    # the only figure that may be absent is the factor of a setting in which the discrete filter is exact
    exact = sum(x["mse_current"]["discrete-16"] == 0.0 for x in r["campaigns"]["D"]["settings"])
    assert text.count("null") == 2 * exact  # once in campaign D, once next to H18


# ------------------------------------------------------------------ rules re-applied to the campaign figures
def test_every_verdict_follows_from_the_campaign_figures_by_the_registered_rules():
    r = _stored()
    assert _derive(r) == {k: v["verdict"] for k, v in r["predictions"].items()}


def test_limits_are_the_ones_the_protocol_states():
    p = _stored()["predictions"]
    assert _two_sided_limit(72) == pytest.approx(p["H19"]["limit"], rel=1e-9) == pytest.approx(3.8101, abs=5e-5)
    assert _two_sided_limit(144) == pytest.approx(p["H20"]["limit"], rel=1e-9) == pytest.approx(3.9782, abs=5e-5)
    assert p["H26"]["limit"] == pytest.approx(0.05 + 3.0 * sqrt(0.05 * 0.95 / 400), rel=1e-12)
    assert p["H26"]["limit"] == pytest.approx(0.0827, abs=5e-5)
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    frozen = text[: text.index("\n## Deviations")]
    for stated in ("within 3.8101 standard errors", "within 3.9782 standard errors", "= 0.0827 in all twelve"):
        assert stated in frozen


def test_blocks_next_to_the_verdicts_are_the_campaign_figures():
    r = _stored()
    p, camp = r["predictions"], r["campaigns"]
    d, e, f, g1, g2 = camp["D"]["settings"], camp["E"]["settings"], camp["F"]["settings"], camp["G1"], camp["G2"]

    def plain(test):
        return {k: v for k, v in test.items() if k != "holm_rejected"}

    # H17, H18
    tests = {_s(i): d[i]["optimal_minus_discrete_16"] for i in ALL}
    positive, negative, rejected = _signs(tests)
    assert {k: plain(v) for k, v in p["H17"]["tests"].items()} == tests
    assert {k: v["holm_rejected"] for k, v in p["H17"]["tests"].items()} == rejected
    assert (p["H17"]["positive_rejected"], p["H17"]["negative_rejected"]) == (len(positive), len(negative))
    assert list(p["H18"]["factors"]) == [_s(i) for i in ALL]
    for i in ALL:
        mse = d[i]["mse_current"]
        assert d[i]["factor_optimal_over_discrete_16"] == p["H18"]["factors"][_s(i)]
        if mse["discrete-16"] > 0.0:
            assert p["H18"]["factors"][_s(i)] == pytest.approx(mse["optimal-16"] / mse["discrete-16"], rel=1e-12)
        else:  # the discrete filter is exact in this setting: no factor, and the setting counts
            assert p["H18"]["factors"][_s(i)] is None
        assert d[i]["optimal_minus_discrete_16"]["difference"] == pytest.approx(
            mse["optimal-16"] - mse["discrete-16"], abs=1e-15
        )
        assert d[i]["bootstrap_minus_optimal_16"]["difference"] == pytest.approx(
            mse["bootstrap-16"] - mse["optimal-16"], abs=1e-15
        )
    assert p["H18"]["settings_with_factor_at_least_10"] == sum(
        v is None or v >= 10.0 for v in p["H18"]["factors"].values()
    )

    # H19, H20: one z per cell, computed from the stored mean and standard error
    assert set(p["H19"]["z"]) == {f"{_s(i)}/{c}" for i in ALL for c in D_CELLS} and len(p["H19"]["z"]) == 72
    for i in ALL:
        for c in D_CELLS:
            v, z = d[i]["likelihood_ratio"][c], p["H19"]["z"][f"{_s(i)}/{c}"]
            assert v["sd"] == pytest.approx(v["std_error"] * sqrt(2000), rel=1e-9)
            if v["std_error"] > 0.0:
                assert z == pytest.approx((v["mean"] - 1.0) / v["std_error"], rel=1e-9)
            else:  # the filter is the exact filter in this cell: every ratio is exactly 1
                assert z == 0.0 and v["mean"] == 1.0 and d[i]["mse_current"][c] == 0.0
    exact_cells = [f"{_s(i)}/{c}" for i in ALL for c in D_CELLS if d[i]["likelihood_ratio"][c]["std_error"] == 0.0]
    assert exact_cells == ["s07/discrete-64"]  # 64 mixture components on that plan: nothing is cut
    assert d[7]["exact_components"] == 64.0
    assert len(p["H20"]["z"]) == 144
    for i in ALL:
        for c in D_CELLS:
            for which in ("current", "initial"):
                v = d[i][f"identity_gap_{which}"][c]
                z = p["H20"]["z"][f"{_s(i)}/{c}/{which}"]
                if v["std_error"] > 0.0:
                    assert z == pytest.approx(v["mean"] / v["std_error"], rel=1e-9, abs=1e-12)
                else:
                    assert z == 0.0 and v["mean"] == 0.0

    # H21, H22
    tests = {f"{pair}/{_s(i)}": e[i]["mse_against_reference"][pair] for pair in PAIRS for i in ALL}
    positive, negative, rejected = _signs(tests)
    assert {k: plain(v) for k, v in p["H21"]["tests"].items()} == tests and len(tests) == 24
    assert {k: v["holm_rejected"] for k, v in p["H21"]["tests"].items()} == rejected
    assert p["H21"]["positive_rejected_by_pair"] == {
        pair: sum(name.startswith(pair + "/") for name in positive) for pair in PAIRS
    }
    assert p["H21"]["negative_rejected"] == len(negative)
    for pair in PAIRS:
        assert p["H22"]["pooled_z"][pair] == pytest.approx(_pooled(e[i]["brier"][pair] for i in ALL), rel=1e-9)
        a, b = pair.split("-minus-")
        for i in ALL:
            cells = e[i]["cells"]
            assert e[i]["mse_against_reference"][pair]["difference"] == pytest.approx(
                cells[a]["mse_current"] - cells[b]["mse_current"], abs=1e-15
            )
            assert e[i]["brier"][pair]["difference"] == pytest.approx(
                cells[a]["brier_current"] - cells[b]["brier_current"], abs=1e-14
            )

    # H23 to H26
    assert list(p["H23"]["settings"]) == list(p["H24"]["settings"]) == [_s(i) for i in ANCHORED]
    assert list(p["H25"]["mean_abs_change_after_lag"]) == [_s(i) for i in ANCHORED]
    assert list(p["H26"]["rejection_rates"]) == [_s(i) for i in ALL]
    for i in ANCHORED:
        sub, cell = e[i]["subset"], e[i]["cells"]["discrete-64"]
        assert p["H23"]["settings"][_s(i)] == {
            "mse_optimal_256": sub["mse_optimal_256"],
            "mse_optimal_large": sub["mse_optimal_4096"],
        }
        assert p["H24"]["settings"][_s(i)] == {
            "loglik_error_mean": cell["loglik_error_mean"],
            "loglik_error_sd": cell["loglik_error_sd"],
        }
        assert p["H25"]["mean_abs_change_after_lag"][_s(i)] == e[i]["reference"]["mean_abs_change_after_lag"]
    for i in ALL:
        rate = e[i]["cells"]["discrete-64"]["check_rejection_rate"]
        assert p["H26"]["rejection_rates"][_s(i)] == rate
        for value in (rate, e[i]["reference"]["check_rejection_rate"]):
            assert value * 400 == pytest.approx(round(value * 400), abs=1e-9)  # a count of sessions
        ref = e[i]["reference"]
        assert ref["calibration"]["difference"] == pytest.approx(
            ref["brier_current"] - ref["expected_brier_current"], abs=1e-14
        )

    # H27
    assert set(p["H27"]["cells"]) == set(F_CELLS)
    for cell in F_CELLS:
        tests = {_s(i): f[_s(i)][cell]["brier_initial_last_minus_lag"] for i in ANCHORED}
        positive, negative, rejected = _signs(tests)
        block = p["H27"]["cells"][cell]
        assert {k: plain(v) for k, v in block["tests"].items()} == tests
        assert {k: v["holm_rejected"] for k, v in block["tests"].items()} == rejected
        assert (block["positive_rejected"], block["negative_rejected"]) == (len(positive), len(negative))
        assert block["pooled_z"] == pytest.approx(_pooled(tests.values()), rel=1e-9)
        for i in ANCHORED:
            x = f[_s(i)][cell]
            assert x["brier_initial_last_minus_lag"]["difference"] == pytest.approx(
                x["brier_initial_last"] - x["brier_initial_lag"], abs=1e-14
            )

    # H28, H29
    assert p["H28"]["late_over_early"] == g1["late_over_early"]
    assert p["H29"]["optimal_256_to_1024"] == g2["mse_factors"]["optimal-256-to-1024"]
    blocks = g1["mse_current_by_block"]
    assert len(blocks) == 10
    assert g1["late_over_early"]["ratio"] == pytest.approx((fsum(blocks[5:]) / 5) / (fsum(blocks[1:5]) / 4), rel=1e-9)
    assert g1["last_block_over_second_block"]["ratio"] == pytest.approx(blocks[9] / blocks[1], rel=1e-9)
    assert g1["late_minus_early"]["difference"] == pytest.approx(
        fsum(blocks[5:]) / 5 - fsum(blocks[1:5]) / 4, abs=1e-15
    )
    assert set(g2["mse_factors"]) == {
        f"{k}-{a}-to-{b}" for k in ("optimal", "bootstrap") for a, b in ((64, 256), (256, 1024))
    }
    for name, factor in g2["mse_factors"].items():
        kind, a, _, b = name.split("-")
        assert factor["ratio"] == pytest.approx(
            g2["mse_current"][f"{kind}-{a}"] / g2["mse_current"][f"{kind}-{b}"], rel=1e-12
        )


def _blocks(node, keys):
    if isinstance(node, dict):
        if keys <= set(node):
            yield node
        else:
            for child in node.values():
                yield from _blocks(child, keys)
    elif isinstance(node, list):
        for child in node:
            yield from _blocks(child, keys)


def test_stored_intervals_and_p_values_are_consistent_with_their_standard_errors():
    r = _stored()
    paired = list(_blocks(r, {"difference", "std_error", "low", "high", "p_value"}))
    assert len(paired) >= 150
    for b in paired:
        assert b["low"] == pytest.approx(b["difference"] - Z95 * b["std_error"], abs=1e-12)
        assert b["high"] == pytest.approx(b["difference"] + Z95 * b["std_error"], abs=1e-12)
        if b["std_error"] > 0:
            assert b["p_value"] == pytest.approx(
                erfc(abs(b["difference"]) / b["std_error"] / sqrt(2)), rel=1e-9, abs=1e-300
            )
    ratios = list(_blocks(r, {"ratio", "log_std_error", "low", "high"}))
    assert len(ratios) == 2 + 4 + 2  # G1 twice, G2 four times, and the two copies next to H28 and H29
    for b in ratios:
        assert b["low"] == pytest.approx(b["ratio"] * exp(-Z95 * b["log_std_error"]), rel=1e-12)
        assert b["high"] == pytest.approx(b["ratio"] * exp(Z95 * b["log_std_error"]), rel=1e-12)


# ------------------------------------------------------------------ the settings
def _protocol_settings():
    """The twelve rows of the table of drawn settings in the frozen part of the protocol."""
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    frozen = text[: text.index("\n## Deviations")]
    out = []
    for line in frozen.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 12 and cells[0].isdigit():
            out.append(
                {
                    "index": int(cells[0]),
                    "anchored": {"yes": True, "no": False}[cells[1]],
                    "k01": float(cells[2]),
                    "k10": float(cells[3]),
                    "prior_one": float(cells[4]),
                    "bias_prior_var": float(cells[5]),
                    "bias_drift_var": float(cells[6]),
                    "bias_ar": float(cells[7]),
                    "noise_factor": float(cells[8]),
                    "short_plan": [ACTIONS[c] for c in cells[9].split()],
                    "long_cycle": [ACTIONS[c] for c in cells[10].split()],
                    "lag": int(cells[11]),
                }
            )
    return out


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stored_settings_are_the_registered_ones():
    st = _stored()["setting"]
    settings = st["settings"]
    assert settings == _protocol_settings() and len(settings) == 12
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == st["settings_digest"] == DIGEST
    assert f"| settings digest | {DIGEST} |" in (ROOT / PROTOCOL).read_text(encoding="utf-8")
    assert [x["anchored"] for x in settings] == [True] * 8 + [False] * 4
    for x in settings:
        assert ("reference" in x["short_plan"]) == ("reference" in x["long_cycle"]) == x["anchored"]
    runner = _load_script("hybrid_blind")
    assert runner.draw_settings(BASE_SEED) == settings and runner.BASE_SEED == BASE_SEED


# ------------------------------------------------------------------ reproduction from the current code
def _model(st):
    actions = tuple(replace(a, noise_var=a.noise_var * st["noise_factor"]) for a in DEFAULT_HYBRID_MODEL.actions)
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    return HybridModel(**{name: st[name] for name in names}, actions=actions)


@pytest.mark.parametrize("index", [0, 8])
def test_campaign_d_cells_with_sixteen_particles_reproduce_from_the_current_code(index):
    """All 2000 registered sessions of campaign D for one setting with and one without reference
    readings: exact filter and the three N = 16 filters.

    Written from the protocol (streams ``(base, 1, setting, i)`` for sessions and
    ``(base, 1, setting, 1000 + k, i)`` for cell ``k``), not by calling the runner. Guards the
    stored figures against any later change of the package.
    """
    r = _stored()
    st = r["setting"]["settings"][index]
    stored = r["campaigns"]["D"]["settings"][index]
    model, plan = _model(st), tuple(st["short_plan"])
    kinds = ("bootstrap", "optimal", "discrete")  # cells 0, 1, 2
    sq = {k: [] for k in kinds}
    sq0 = {k: [] for k in kinds}
    ratio = {k: [] for k in kinds}
    gap = {k: [] for k in kinds}
    components = []
    for i in range(stored["sessions"]):
        s = simulate_session(model, plan, stream_seed(BASE_SEED, 1, index, i))
        exact = exact_filter(model, plan, s.readings)
        p, p0, x = exact.current[-1], exact.initial[-1], s.states[-1]
        components.append(exact.components[-1])
        for k, kind in enumerate(kinds):
            t = particle_filter(
                model, plan, s.readings, particles=16, kind=kind, seed=stream_seed(BASE_SEED, 1, index, 1000 + k, i)
            )
            q = t.current[-1]
            sq[kind].append((p - q) ** 2)
            sq0[kind].append((p0 - t.initial[-1]) ** 2)
            ratio[kind].append(exp(t.log_likelihood[-1] - exact.log_likelihood[-1]))
            gap[kind].append((x - q) ** 2 - (x - p) ** 2 - (p - q) ** 2)
    n = len(components)
    assert fsum(components) / n == pytest.approx(stored["exact_components"], rel=1e-12)
    for kind in kinds:
        cell = f"{kind}-16"
        assert fsum(sq[kind]) / n == pytest.approx(stored["mse_current"][cell], rel=1e-6)
        assert fsum(sq0[kind]) / n == pytest.approx(stored["mse_initial"][cell], rel=1e-6)
        assert fsum(ratio[kind]) / n == pytest.approx(stored["likelihood_ratio"][cell]["mean"], rel=1e-6)
        assert fsum(gap[kind]) / n == pytest.approx(stored["identity_gap_current"][cell]["mean"], abs=1e-9)
    difference = [a - b for a, b in zip(sq["optimal"], sq["discrete"], strict=True)]
    assert fsum(difference) / n == pytest.approx(stored["optimal_minus_discrete_16"]["difference"], rel=1e-6)


def test_campaign_e_first_forty_sessions_reproduce_from_the_current_code():
    """Setting 3, the 40 sessions that also ran the large filters: the reference ``discrete-1024``
    and ``discrete-64`` from the protocol's streams (``(base, 2, setting, i)`` for sessions,
    ``(base, 2, setting, 999, i)`` for the reference, ``(base, 2, setting, 1000 + k, i)`` for cell
    ``k``). The other cells and the remaining 360 sessions are not recomputed here (minutes)."""
    r = _stored()
    index = 3
    st = r["setting"]["settings"][index]
    stored = r["campaigns"]["E"]["settings"][index]
    model, plan = _model(st), tuple(st["long_cycle"]) * 50
    assert len(plan) == 200
    total = []
    for i in range(stored["subset_sessions"]):
        s = simulate_session(model, plan, stream_seed(BASE_SEED, 2, index, i))
        ref = particle_filter(
            model, plan, s.readings, particles=1024, kind="discrete", seed=stream_seed(BASE_SEED, 2, index, 999, i)
        )
        t = particle_filter(
            model, plan, s.readings, particles=64, kind="discrete", seed=stream_seed(BASE_SEED, 2, index, 1001, i)
        )
        total.append(fsum((a - b) ** 2 for a, b in zip(t.current, ref.current, strict=True)) / len(plan))
    assert fsum(total) / len(total) == pytest.approx(stored["subset"]["mse_discrete_64"], rel=1e-6)


# ------------------------------------------------------------------ registration chain (from git)
def _git(*args, repo=ROOT, check=False):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=check)


def _git_has(rev):
    if shutil.which("git") is None:
        return False
    return _git("cat-file", "-e", f"{rev}^{{commit}}").returncode == 0


needs_history = pytest.mark.skipif(
    not _git_has(REGISTRATION), reason="needs git history with the R38 registration (CI: fetch-depth 0)"
)


@needs_history
def test_results_were_produced_at_the_registration_commit_by_the_registered_files():
    """The run happened on a clean tree at the registration commit itself; every hashed file is
    the registered one; the results file did not exist at registration; the protocol has only
    been extended below its frozen part."""
    prov = _stored()["provenance"]
    assert prov["git_head"] == REGISTRATION and prov["dirty"] is False

    def at(rev, path):
        return _git("show", f"{rev}:{path}", check=True).stdout

    for key, path in REGISTERED_HASHES.items():
        assert hashlib.sha256(at(REGISTRATION, path)).hexdigest() == prov[key], path
    assert _git("cat-file", "-e", f"{REGISTRATION}:{RESULTS}").returncode != 0
    registered = at(REGISTRATION, PROTOCOL).decode("utf-8")
    current = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    cut = registered.index("\n## Deviations")
    assert current[:cut] == registered[:cut] and "\n## Deviations" in current[cut:]


def _load_verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_preregistration", ROOT / "scripts" / "verify_preregistration.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_history
def test_verifier_passes_the_r38_chain():
    vp = _load_verifier()
    assert list(vp.CHAINS)[-1] == "r38"
    rep = vp.verify_chain(ROOT, "r38")
    assert rep["all_pass"], {k: v["pass"] for k, v in rep["checks"].items()}
    assert rep["registration_commit"] == REGISTRATION and not rep["not_checked"]
    c4 = rep["checks"]["C4_registered_code_unchanged_at_run"]
    assert set(c4["registered_files"]) == {
        PROTOCOL,
        RUNNER,
        "src/atomic_information_lab/__init__.py",
        "src/atomic_information_lab/paired.py",
        "tests/test_r38_ratio.py",
        "tests/test_r38_runner.py",
    }
    # the results commit is the registration commit plus the results file: no other file differs,
    # so the modules that were not touched by the registration (``hybrid.py``) are covered as well
    assert not c4["registered_files_changed"] and not c4["other_files_changed_before_results"]
    assert rep["checks"]["C2_results_added_in_a_descendant"]["results_commit"] == RESULTS_COMMIT
    c5 = rep["checks"]["C5_setting_matches_protocol"]
    assert c5["protocol"] == {
        "base_seed": BASE_SEED,
        "settings": 12,
        "anchored": 8,
        "sessions_d": 2000,
        "sessions_e": 400,
        "sessions_e_subset": 40,
        "sessions_f": 500,
        "sessions_g1": 400,
        "sessions_g2": 8000,
        "readings_short": 10,
        "readings_long": 200,
        "readings_very_long": 2000,
        "settings_digest": DIGEST,
    }
    assert c5["results"]["recomputed_digest"] == DIGEST
    assert vp.main(["--chain", "r38"]) == 0


def _frozen_protocol():
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")] + "\n## Deviations\n\n(none yet)\n"


def test_protocol_setting_parser_reads_the_frozen_part_only():
    vp = _load_verifier()
    proto = _frozen_protocol()
    assert vp.r38_protocol_setting(proto)["sessions_f"] == 500
    assert vp.r38_protocol_setting(proto)["settings_digest"] == DIGEST
    with pytest.raises(ValueError):
        vp.r38_protocol_setting(proto.replace("\n## Deviations", "\n## Changes"))
    with pytest.raises(ValueError):
        vp.r38_protocol_setting(proto.replace("| settings digest |", "| digest |"))
    row = "| sessions campaign G1 | 400 |\n"
    with pytest.raises(ValueError):  # a row repeated below the frozen part does not count
        vp.r38_protocol_setting(proto.replace(row, "") + "\n" + row)
    crlf = proto.replace("\n", "\r\n")
    assert vp.r38_protocol_setting(crlf) == vp.r38_protocol_setting(proto)


def _fabricate(tmp, steps):
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": os.environ["PATH"],
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    subprocess.run(["git", "init", "-q", str(tmp)], check=True, env=env)
    shas = []
    for files in steps:
        for rel, text in files.items():
            path = tmp / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))  # byte for byte: no newline translation on Windows
        subprocess.run(["git", "-C", str(tmp), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(tmp), "commit", "-q", "-m", "s"], check=True, env=env)
        out = subprocess.run(["git", "-C", str(tmp), "rev-parse", "HEAD"], capture_output=True, text=True, env=env)
        shas.append(out.stdout.strip())
    return shas


def _other_setting(r):
    r["setting"]["settings"][3]["k01"] = 0.05


def _other_setting_with_its_digest(r):
    _other_setting(r)
    settings = r["setting"]["settings"]
    r["setting"]["settings_digest"] = hashlib.sha256(
        json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


EDITS = {
    "other_seed": lambda r: r["setting"].update(base_seed=900038),
    "scaled_run": lambda r: r["setting"].update(scale=0.05),
    "fewer_sessions_in_one_setting": lambda r: r["campaigns"]["D"]["settings"][7].update(sessions=100),
    "fewer_large_filter_sessions": lambda r: r["campaigns"]["E"]["settings"][5].update(subset_sessions=20),
    "setting_dropped_from_campaign": lambda r: r["campaigns"]["E"]["settings"].pop(),
    "setting_added_to_campaign": lambda r: r["campaigns"]["F"]["settings"].update(
        s08=r["campaigns"]["F"]["settings"]["s07"]
    ),
    "shorter_long_run": lambda r: r["campaigns"]["G1"].update(readings=200),
    "other_setting": _other_setting,
    "other_setting_with_its_digest": _other_setting_with_its_digest,
    "setting_moved_between_groups": lambda r: r["setting"]["settings"][8].update(anchored=True),
    "campaign_reshaped": lambda r: r["campaigns"]["F"].update(settings=list(r["campaigns"]["F"]["settings"].values())),
    "campaign_missing": lambda r: r["campaigns"].pop("G2"),
    "prediction_missing": lambda r: r["predictions"].pop("H23"),
    "prediction_added": lambda r: r["predictions"].update(H30={"verdict": "CONFIRMED"}),
}
CONTROLS = {
    "none": None,
    "results_with_protocol": "C1_protocol_registered_before_results",
    "frozen_edit": "C3_frozen_protocol_unchanged",
    "protocol_row_edit": "C3_frozen_protocol_unchanged",
    "runner_edit": "C4_registered_code_unchanged_at_run",
    "module_edit": "C4_registered_code_unchanged_at_run",
    **dict.fromkeys(EDITS, "C5_setting_matches_protocol"),
}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("broken", sorted(CONTROLS))
def test_r38_chain_negative_controls(tmp_path, broken):
    """A fabricated history with one defect each: the verifier must fail, and at the expected check."""
    vp = _load_verifier()
    proto = _frozen_protocol()
    res = _stored()
    good = json.dumps(res)
    P, R, S, M = PROTOCOL, RESULTS, RUNNER, "src/atomic_information_lab/hybrid.py"
    first = {P: proto, S: "x = 1\n", M: "y = 1\n"}
    outcome = {P: proto + "\n## Outcome\n\nok\n"}
    if broken in EDITS:
        edited = copy.deepcopy(res)
        EDITS[broken](edited)
        assert edited != res
        steps = [first, {R: json.dumps(edited)}, outcome]
    else:
        row = "| sessions campaign F, per setting | 500 |"
        assert row in proto and "in at least ten settings" in proto
        steps = {
            "none": [first, {R: good}, outcome],
            "results_with_protocol": [{**first, R: good}],
            "frozen_edit": [
                first,
                {R: good},
                {P: proto.replace("in at least ten settings", "in at least six settings", 1)},
            ],
            "protocol_row_edit": [first, {R: good, P: proto.replace(row, row.replace("500", "50"))}],
            "runner_edit": [first, {R: good, S: "x = 2\n"}],
            "module_edit": [first, {M: "y = 2\n"}, {R: good}],
        }[broken]
    shas = _fabricate(tmp_path, steps)
    c = vp.CHAINS["r38"]
    rep = vp.verify(tmp_path, shas[0], "HEAD", c["protocol"], c["results"], c["setting"])
    failed = sorted(k for k, v in rep["checks"].items() if not v["pass"])
    if CONTROLS[broken] is None:
        assert rep["all_pass"] and not failed, {k: v for k, v in rep["checks"].items() if not v["pass"]}
    else:
        assert not rep["all_pass"] and CONTROLS[broken] in failed, failed


# ------------------------------------------------------------------ the outcome and what is said about it
VERDICTS = {h: "CONFIRMED" for h in IDS} | dict.fromkeys(("H17", "H21", "H22", "H25"), "REFUTED")


def _stated_probabilities():
    """The probability stated for each prediction in the frozen part of the protocol."""
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    frozen = text[: text.index("\n## Deviations")]
    out = {}
    for line in frozen.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0] in IDS:
            out[cells[0]] = float(cells[3])
    return out


def test_stored_verdicts_are_the_documented_ones_and_the_forecasts_are_scored():
    r = _stored()
    assert {k: v["verdict"] for k, v in r["predictions"].items()} == VERDICTS
    stated = _stated_probabilities()
    assert list(stated) == IDS and all(0.0 < v < 1.0 for v in stated.values())
    confirmed = {h: VERDICTS[h] == "CONFIRMED" for h in IDS}
    assert sum(confirmed.values()) == 9
    assert fsum(stated.values()) == pytest.approx(8.58, abs=1e-9)  # "8.6 expected confirmations"
    brier = fsum((stated[h] - confirmed[h]) ** 2 for h in IDS) / len(IDS)
    assert brier == pytest.approx(0.2167, abs=5e-5)  # documented as 0.217
    assert fsum(v * (1.0 - v) for v in stated.values()) / len(IDS) == pytest.approx(0.2002, abs=5e-5)
    # the two largest misses are H17 and H25, the two forecasts that were refuted against a majority probability
    miss = sorted(IDS, key=lambda h: -((stated[h] - confirmed[h]) ** 2))
    assert miss[:2] == ["H17", "H25"] and (stated["H17"], stated["H18"]) == (0.85, 0.45)
    outcome = (ROOT / PROTOCOL).read_text(encoding="utf-8").split("\n## Outcome", 1)[1]
    for h in IDS:
        assert f"| {h} | {stated[h]:.2f} | {VERDICTS[h]} |" in outcome


def test_results_support_the_statements_made_about_them():
    """The figures quoted in README, FINDINGS (N-62 to N-68) and the outcome section of the protocol."""
    r = _stored()
    p, camp = r["predictions"], r["campaigns"]
    d, e, f, g1, g2 = camp["D"]["settings"], camp["E"]["settings"], camp["F"]["settings"], camp["G1"], camp["G2"]
    settings = r["setting"]["settings"]

    # N-63: ahead in every setting at equal N, significant in nine
    factors = list(p["H18"]["factors"].values())
    assert min(factors) == pytest.approx(30.9, abs=0.05) and max(factors) == pytest.approx(1.1e9, rel=0.01)
    tests = p["H17"]["tests"]
    assert all(t["difference"] > 0 for t in tests.values())
    assert {k: round(t["p_value"], 3) for k, t in tests.items() if not t["holm_rejected"]} == {
        "s06": 0.193,
        "s09": 0.042,
        "s11": 0.017,
    }
    by_noise = sorted(range(12), key=lambda i: settings[i]["noise_factor"])
    assert sorted(by_noise[:3]) == [6, 9, 11]  # "the three settings with the least noise"
    assert all(x["bootstrap_minus_optimal_16"]["difference"] > 0 for x in d)
    assert max(x["bootstrap_minus_optimal_16"]["p_value"] for x in d) == pytest.approx(6.3e-7, rel=0.01)

    # N-64: comparable cost, 200 readings
    cells = [x["cells"] for x in e]
    ratio = [c["optimal-256"]["mse_current"] / c["discrete-64"]["mse_current"] for c in cells]
    assert [float(f"{v:.2g}") for v in sorted(ratio)] == [
        0.68,
        1.1,
        1.1,
        7.2,
        7.7,
        18,
        390,
        940,
        1100,
        8000,
        2.2e5,
        2.8e6,
    ]
    assert ratio.index(min(ratio)) == 8 and (ratio[0], ratio[10]) == pytest.approx((1.13, 1.06), abs=0.005)
    assert not settings[8]["anchored"] and settings[8]["k01"] + settings[8]["k10"] == pytest.approx(0.20, abs=0.005)
    assert (settings[8]["bias_drift_var"], settings[8]["bias_ar"]) == pytest.approx((0.096, 0.93), abs=0.005)
    assert [cells[8][c]["mse_current"] for c in ("discrete-64", "optimal-256", "bootstrap-256")] == pytest.approx(
        [1.13e-3, 7.7e-4, 8.9e-4], rel=0.01
    )
    negative = {k: t["p_value"] for k, t in p["H21"]["tests"].items() if t["holm_rejected"] and t["difference"] < 0}
    assert negative == pytest.approx(
        {"optimal-256-minus-discrete-64/s08": 5.9e-27, "bootstrap-256-minus-discrete-64/s08": 4.4e-13}, rel=0.02
    )
    unrejected = {k: t["p_value"] for k, t in p["H21"]["tests"].items() if not t["holm_rejected"]}
    assert unrejected == pytest.approx({"optimal-256-minus-discrete-64/s10": 0.14}, abs=0.005)
    assert p["H21"]["positive_rejected_by_pair"] == dict(zip(PAIRS, (10, 11), strict=True))
    assert [p["H22"]["pooled_z"][pair] for pair in PAIRS] == pytest.approx([2.87, 6.48], abs=0.005)
    for pair, value in zip(PAIRS, (-3.0e-4, -2.3e-4), strict=True):
        brier = e[8]["brier"][pair]
        assert brier["difference"] == pytest.approx(value, rel=0.03)
        assert abs(brier["difference"]) < 1.3 * brier["std_error"]
    sub = e[8]["subset"]
    assert (sub["mse_discrete_4096"], sub["mse_optimal_4096"]) == pytest.approx((1.3e-5, 5.5e-5), rel=0.02)
    assert all(x["subset"]["mse_discrete_4096"] < x["subset"]["mse_optimal_4096"] for x in e)
    assert (d[8]["mse_current"]["discrete-64"], d[8]["mse_current"]["optimal-64"]) == pytest.approx(
        (4.1e-6, 3.5e-3), rel=0.02
    )
    slower = [
        c[kind]["seconds_per_session"] / c["discrete-64"]["seconds_per_session"]
        for c in cells
        for kind in ("optimal-256", "bootstrap-256")
    ]
    assert 1.1 <= min(slower) and max(slower) < 1.5  # one machine, one run

    # N-65: the tools carry over
    assert max(abs(z) for z in p["H19"]["z"].values()) == pytest.approx(2.07, abs=0.005)
    assert max(abs(z) for z in p["H20"]["z"].values()) == pytest.approx(2.98, abs=0.005)
    rates = list(p["H26"]["rejection_rates"].values())
    assert (min(rates), max(rates)) == (0.03, 0.0725) and fsum(rates) / 12 == pytest.approx(0.05, abs=1e-12)
    every = [c[k]["check_rejection_rate"] for c in cells for k in E_CELLS] + [
        x["reference"]["check_rejection_rate"] for x in e
    ]
    assert (min(every), max(every)) == (0.03, 0.075)

    # N-66: two families, log-likelihood
    gain = [x["subset"]["mse_optimal_256"] / x["subset"]["mse_optimal_4096"] for x in e]
    assert (min(gain[:8]), max(gain[:8])) == pytest.approx((13.1, 19.3), abs=0.05)
    assert (min(gain), max(gain)) == pytest.approx((13.1, 24.8), abs=0.05)

    def loglik(cell, which, key):
        return [cells[i][cell][f"loglik_error_{key}"] for i in which]

    assert max(map(abs, loglik("discrete-64", ANCHORED, "mean"))) == pytest.approx(0.058, abs=5e-4)
    assert max(loglik("discrete-64", ANCHORED, "sd")) == pytest.approx(0.354, abs=5e-4)
    assert max(map(abs, loglik("discrete-64", ALL, "mean"))) == pytest.approx(0.078, abs=5e-4)
    assert max(loglik("discrete-64", ALL, "sd")) == pytest.approx(0.443, abs=5e-4)
    assert max(map(abs, loglik("optimal-256", ALL, "mean"))) == pytest.approx(0.084, abs=5e-4)
    assert max(loglik("optimal-256", ALL, "sd")) == pytest.approx(0.377, abs=5e-4)
    boot = loglik("bootstrap-256", ALL, "mean")
    assert (max(boot), min(boot)) == pytest.approx((-0.12, -0.91), abs=0.005)
    assert (min(loglik("bootstrap-256", ALL, "sd")), max(loglik("bootstrap-256", ALL, "sd"))) == pytest.approx(
        (0.54, 2.02), abs=0.005
    )
    assert (min(loglik("discrete-16", ALL, "mean")), max(loglik("discrete-16", ALL, "sd"))) == pytest.approx(
        (-0.66, 1.36), abs=0.005
    )
    for i in (0, 8, 10):  # the three noisy settings: optimal-256 at least as stable as discrete-64
        assert cells[i]["optimal-256"]["loglik_error_sd"] < cells[i]["discrete-64"]["loglik_error_sd"]
        assert abs(cells[i]["optimal-256"]["loglik_error_mean"]) < abs(cells[i]["discrete-64"]["loglik_error_mean"])

    # N-67: the written bit
    for cell, z, rejected, low, high in (("discrete-16", 16.9, 8, 0.48, 0.91), ("discrete-64", 11.2, 5, 0.004, 0.70)):
        block = p["H27"]["cells"][cell]
        assert block["pooled_z"] == pytest.approx(z, abs=0.05)
        assert (block["positive_rejected"], block["negative_rejected"]) == (rejected, 0)
        assert all(t["difference"] > 0 for t in block["tests"].values())
        collapsed = [f[_s(i)][cell]["initial_collapsed_share"] for i in ANCHORED]
        assert (min(collapsed), max(collapsed)) == pytest.approx((low, high), abs=0.005)
    change = [x["reference"]["mean_abs_change_after_lag"] for x in e]
    assert change[0] == pytest.approx(0.0193, abs=5e-5) and [i for i in ANCHORED if change[i] >= 0.01] == [0]
    assert (min(change[1:8]), max(change[1:8])) == pytest.approx((5e-6, 0.0099), rel=0.1)
    assert (change[8], change[10]) == pytest.approx((0.022, 0.062), abs=5e-4)
    assert [i for i in range(8, 12) if change[i] >= 0.01] == [8, 10]

    # N-68: not blind
    growth = g1["late_over_early"]
    assert (growth["ratio"], growth["low"], growth["high"]) == pytest.approx((0.90, 0.63, 1.27), abs=0.005)
    blocks = g1["mse_current_by_block"]
    assert (min(blocks), max(blocks)) == pytest.approx((1.6e-6, 3.0e-6), rel=0.02)
    for name, figures in (
        ("optimal-256-to-1024", (4.45, 3.71, 5.33)),
        ("optimal-64-to-256", (4.19, 3.13, 5.61)),
        ("bootstrap-64-to-256", (9.09, 7.16, 11.56)),
        ("bootstrap-256-to-1024", (4.11, 3.54, 4.76)),
    ):
        factor = g2["mse_factors"][name]
        assert (factor["ratio"], factor["low"], factor["high"]) == pytest.approx(figures, abs=0.005)


# ------------------------------------------------------------------ post hoc description (not registered)
POSTHOC = "docs/HYBRID_BLIND_POSTHOC.json"
POSTHOC_COMMIT = "f9e6c47"


def _posthoc():
    return json.loads((ROOT / POSTHOC).read_text(encoding="utf-8"))


def _committed_bytes(path):
    """The bytes of a text file as committed, whatever the checkout did to its line endings: a
    Windows checkout with ``core.autocrlf`` turns LF into CRLF, and a hash on record is a hash of
    the committed bytes."""
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n")


def test_posthoc_file_is_labelled_exploratory_and_keeps_away_from_the_registered_seed():
    r, script = _posthoc(), _load_script("hybrid_blind_posthoc")
    assert r["status"] == script.STATUS == "exploratory, post hoc, not pre-registered"
    assert r["scope"] == PARTICLE_SCOPE and r["provenance"]["dirty"] is False
    assert r["provenance"]["git_head"].startswith(POSTHOC_COMMIT)
    assert r["provenance"]["sha256_registered_results"] == hashlib.sha256(_committed_bytes(RESULTS)).hexdigest()
    st = r["setting"]
    assert st["seed"] == script.SEED == 900039 != BASE_SEED
    assert (st["tail_sessions"], st["exact_sessions"], st["particle_sessions"]) == (2000, 400, 100)
    assert st["particle_numbers"] == [256, 1024, 4096] and st["readings"] == 200
    # the four settings looked at are the ones with the largest registered change after the lag
    change = [x["reference"]["mean_abs_change_after_lag"] for x in _stored()["campaigns"]["E"]["settings"]]
    largest = sorted(sorted(ALL, key=lambda i: -change[i])[:4])
    assert st["particle_settings"] == [_s(i) for i in largest] == ["s00", "s02", "s08", "s10"]
    source = (ROOT / "scripts" / "hybrid_blind_posthoc.py").read_text(encoding="utf-8")
    assert str(BASE_SEED) in source and 'base = results["setting"]["base_seed"]' in source  # only via the stored file


def test_posthoc_tails_are_the_registered_sessions():
    """The tail figures describe campaign D itself: the recomputed means are the stored ones."""
    r, d = _posthoc(), _stored()["campaigns"]["D"]["settings"]
    assert list(r["tails"]) == [_s(i) for i in ALL]
    for i in ALL:
        assert r["tails"][_s(i)]["mean"] == pytest.approx(d[i]["mse_current"]["optimal-16"], rel=1e-12)
    script = _load_script("hybrid_blind_posthoc")
    again = script.tails(_stored()["setting"]["settings"][6], BASE_SEED, 2000)  # from the current code
    stored = r["tails"]["s06"]
    assert again["mean"] == pytest.approx(stored["mean"], rel=1e-6)
    assert again["share_of_largest_session"] == pytest.approx(stored["share_of_largest_session"], rel=1e-6)


def test_posthoc_supports_the_statements_made_about_it():
    r = _posthoc()
    tails = r["tails"]
    share = {k: v["share_of_largest_session"] for k, v in tails.items()}
    assert [round(share[k], 2) for k in ("s06", "s09", "s11", "s05")] == [0.76, 0.38, 0.41, 0.24]
    assert sorted(share, key=share.get)[-3:] == ["s09", "s11", "s06"]  # the three settings H17 did not reject
    assert [float(f"{tails[k]['median']:.1g}") for k in ("s06", "s09", "s11")] == [3e-17, 2e-11, 9e-10]
    assert all(tails[k]["median"] < 1e-9 for k in ("s06", "s09", "s11"))
    assert tails["s05"]["share_of_largest_percent"] == pytest.approx(0.99, abs=0.005)

    cells = {k: v["cells"] for k, v in r["reference_particles"].items()}

    def change(setting):
        return [cells[setting][f"discrete-{n}"]["mean_abs_change_after_lag"]["mean"] for n in (256, 1024, 4096)]

    assert change("s00") == pytest.approx([0.038, 0.020, 0.0092], abs=5e-4)
    assert change("s08") == pytest.approx([0.053, 0.020, 0.0086], abs=5e-4)
    assert change("s02") == pytest.approx([0.013, 0.011, 0.0088], abs=5e-4)
    assert change("s10") == pytest.approx([0.081, 0.067, 0.060], abs=5e-4)
    best = cells["s00"]["discrete-4096"]["mean_abs_change_after_lag"]
    assert best["std_error"] == pytest.approx(0.0013, abs=5e-5) and best["low"] < 0.01 < best["high"]  # undecided
    final = [
        r["reference_particles"][k]["mean_abs_difference_of_final_estimates"]["discrete-1024-against-discrete-4096"]
        for k in ("s00", "s08", "s02", "s10")
    ]
    assert final == pytest.approx([0.018, 0.018, 0.004, 0.019], abs=5e-4)
    for k in cells:
        assert cells[k]["discrete-1024"]["collapsed_share"] == cells[k]["discrete-4096"]["collapsed_share"] == 0.0

    exact = r["exact_lag"]
    assert [k for k, v in exact.items() if v["checkable"]] == ["s00", "s02", "s03", "s06", "s07", "s08", "s11"]
    for k, mean, se, after in (("s00", 0.0075, 0.0009, 6), ("s02", 0.0086, 0.0010, 6), ("s08", 0.0075, 0.0008, 7)):
        iv = exact[k]["exact_mean_abs_change"]
        assert (iv["mean"], iv["std_error"]) == pytest.approx((mean, se), abs=5e-5)
        assert exact[k]["readings_after_lag"] == after
    assert all(exact[k]["exact_mean_abs_change"]["mean"] < 0.002 for k in ("s03", "s06", "s07", "s11"))
    for v in exact.values():
        if v["checkable"]:  # on these plans the particle reference is as good as exact
            assert v["reference_mean_abs_error_at_end"] < 3e-6
            assert v["reference_mean_abs_change"] == pytest.approx(v["exact_mean_abs_change"]["mean"], abs=3e-6)

    rho = r["ranks"]["spearman"]
    assert rho["ratio_optimal_256_over_discrete_64"]["noise_factor"] == pytest.approx(-0.86, abs=0.005)
    assert rho["ratio_optimal_256_over_discrete_64"]["short_plan_mse_discrete_16"] == pytest.approx(-0.91, abs=0.005)
    assert len(rho["mse_discrete_64"]) == 10  # ten descriptors were looked at


def test_posthoc_script_reruns_at_small_scale_and_its_ranks_are_reproduced():
    script = _load_script("hybrid_blind_posthoc")
    kw = {
        "tail_settings": (6,),
        "tail_sessions": 200,
        "exact_settings": (0, 1),
        "exact_sessions": 30,
        "particle_settings": (0,),
        "particle_sessions": 30,
        "particle_numbers": (16, 64),
        "repeat": 10,
    }
    a, b = script.run(**kw), script.run(**kw)
    a.pop("provenance"), b.pop("provenance")
    assert a == b and a["status"] == script.STATUS and a["setting"]["readings"] == 40
    assert list(a["tails"]) == ["s06"] and list(a["reference_particles"]) == ["s00"]
    assert a["exact_lag"]["s01"] == {"lag": 30, "readings": 18, "checkable": False}
    lagged = a["exact_lag"]["s00"]
    assert (lagged["lag"], lagged["readings"], lagged["readings_after_lag"]) == (11, 17, 6)
    assert lagged["reference_mean_abs_error_at_end"] < 1e-4 and lagged["exact_mean_abs_change"]["mean"] > 0.0
    # more particles: the ancestry estimate moves less after the lag (the effect the full run reports)
    small, large = (
        a["reference_particles"]["s00"]["cells"][f"discrete-{n}"]["mean_abs_change_after_lag"]["mean"] for n in (16, 64)
    )
    assert 0.0 < large < small
    # the rank correlations need no run: recomputed from the registered file they are the stored ones
    stored = _posthoc()["ranks"]
    assert a["ranks"]["settings"] == stored["settings"] == 12
    for figure, row in stored["spearman"].items():
        assert a["ranks"]["spearman"][figure] == pytest.approx(row, abs=1e-12)
    # helpers: plan prefix within the exact limit, rank correlation with ties
    assert script.exact_prefix(("fast", "reference"), 3) == ("fast", "reference") * 3
    assert script.exact_prefix(("fast", "fast", "precise", "reference"), 13)[-1] == "fast"
    assert len(script.exact_prefix(("fast", "fast", "precise", "reference"), 13)) == 17
    assert script.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert script.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert script.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)
    assert script.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
