"""R39: the registered noise ladder -- its verdicts, its settings, its provenance and its chain.

Six independent lines of evidence about ``docs/HYBRID_LADDER_RESULTS.json``:

* every verdict follows from the per-cell figures by the registered rules, re-applied here with
  code that shares nothing with the runner (own Holm procedure, own ranks, own pooling);
* the blocks stored next to each verdict are those same figures, and every stored interval and
  p-value agrees with its standard error or its counts (the sign test by an own exact binomial);
* the stored base settings are the eight rows the protocol printed before the run and the ones
  the runner draws today, and their digest is the registered one;
* two cells of campaign S are recomputed in full from the current package with the registered
  streams, and the first 40 sessions of one cell of campaign L (reference and ``discrete-64``);
* the run happened at the registration commit itself on a clean tree, and the files hashed into
  the results are the files of that commit (from git);
* the ``r39`` chain passes the fail-closed verifier, and every way of breaking the chain that is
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
from math import ceil, comb, erfc, exp, fsum, inf, prod, sqrt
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
PROTOCOL = "docs/HYBRID_LADDER_PROTOCOL.md"
RESULTS = "docs/HYBRID_LADDER_RESULTS.json"
RUNNER = "scripts/hybrid_ladder.py"
REGISTRATION = "1a5b21157d01da1f40b43888d945bcb542e3e8ea"
RESULTS_COMMIT = "b6718150463a712d633ef93b47eb9f245f3b9c5a"
REGISTERED_HASHES = {
    "sha256_protocol": PROTOCOL,
    "sha256_runner": RUNNER,
    "sha256_r38_runner": "scripts/hybrid_blind.py",
    "sha256_hybrid": "src/atomic_information_lab/hybrid.py",
    "sha256_paired": "src/atomic_information_lab/paired.py",
}
BASE_SEED = 3920261208
DIGEST = "02d27e1c30f0a552375f20b9090142f1b605c11ddf0f726606b0c395f65c4282"
IDS = [f"H{i}" for i in range(30, 42)]
BASES = (0, 1, 2, 3, 8, 9, 10, 11)
LEVELS = (0.5, 1.0, 2.0, 4.0, 8.0)
TOP = len(LEVELS) - 1
SESSIONS = {"L": 300, "L_subset": 40, "S": 1000}
L_CELLS = ("discrete-16", "discrete-64", "optimal-64", "optimal-256")
PAIRS = {
    "64": ("optimal-256", "discrete-64"),
    "16": ("optimal-64", "discrete-16"),
    "equal": ("optimal-64", "discrete-64"),
}
Z95 = 1.959963984540054
ACTIONS = {"f": "fast", "p": "precise", "r": "reference"}


def _stored():
    return json.loads((ROOT / RESULTS).read_text(encoding="utf-8"))


def _name(base, level):
    return f"s{base:02d}/x{LEVELS[level]:g}"


def _grid(cells):
    return {(c["base"], c["level"]): c for c in cells}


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


def _rank_correlation(xs, ys):
    """Spearman's coefficient as the Pearson correlation of average ranks (own ranking)."""

    def ranks(values):
        return [sum(w < v for w in values) + (sum(w == v for w in values) + 1) / 2.0 for v in values]

    rx, ry = ranks(xs), ranks(ys)
    mx, my = fsum(rx) / len(rx), fsum(ry) / len(ry)
    cov = fsum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    return cov / sqrt(fsum((a - mx) ** 2 for a in rx) * fsum((b - my) ** 2 for b in ry))


def _pooled(tests):
    tests = list(tests)
    return fsum(t["difference"] for t in tests) / sqrt(fsum(t["std_error"] ** 2 for t in tests))


def _ratio(cell, pair):
    sampled, discrete = PAIRS[pair]
    a, b = cell["cells"][sampled]["mse"], cell["cells"][discrete]["mse"]
    return inf if b == 0.0 else a / b


def _sides(grid, keys, pair, kind):
    """+1: the discrete filter is ahead and Holm rejects; -1: the sampled one; 0: no rejection."""
    tests = [grid[k]["pairs"][pair][kind] for k in keys]
    out = {}
    for k, t, rejected in zip(keys, tests, _holm([t["p_value"] for t in tests]), strict=True):
        if not rejected:
            out[k] = 0
        elif kind == "mse":
            out[k] = 1 if t["difference"] > 0 else -1
        else:
            out[k] = 1 if t["positive"] > t["negative"] else -1
    return out


def _figures(r):
    """The deciding figure and the verdict of every prediction, from the campaign figures alone."""
    grid = _grid(r["campaigns"]["L"]["cells"])
    short = r["campaigns"]["S"]["cells"]
    keys = sorted(grid)
    bases = sorted({b for b, _lv in keys})
    cells = len(keys)
    mean64, sign64, equal = (_sides(grid, keys, *a) for a in (("64", "mse"), ("64", "sign"), ("equal", "mse")))
    out = {}

    falling = []
    for b in bases:
        x = [_ratio(grid[b, lv], "64") for lv in range(5)]
        falling.append(x[0] > x[1] > x[2] and x[3] < x[2] and x[4] < x[2])
    out["H30"] = (all(falling), sum(falling))

    reversed_top = sum(mean64[b, TOP] == -1 for b in bases)
    out["H31"] = (reversed_top >= ceil(5 * len(bases) / 8), reversed_top)

    low = [(b, lv) for b in bases for lv in (0, 1)]
    ahead = sum(grid[k]["pairs"]["64"]["mse"]["difference"] > 0 and sign64[k] == 1 for k in low)
    out["H32"] = (ahead >= ceil(15 * len(low) / 16), ahead)

    positive, negative = sum(v == 1 for v in equal.values()), sum(v == -1 for v in equal.values())
    out["H33"] = (negative == 0 and positive >= ceil(17 * cells / 20), (positive, negative))

    rho = _rank_correlation(
        [grid[k]["cells"]["discrete-64"]["ess"] for k in keys],
        [min(_ratio(grid[k], "64"), sys.float_info.max) for k in keys],
    )
    out["H34"] = (rho <= -0.95, rho)

    for hid, pair, n, share in (("H35", "64", 64, (9, 10)), ("H36", "16", 16, (17, 20))):
        correct = 0
        for k in keys:
            predicted = grid[k]["cells"][f"discrete-{n}"]["ess"] < 9 * n / 16
            correct += predicted == (grid[k]["pairs"][pair]["mse"]["difference"] > 0)
        out[hid] = (correct >= ceil(share[0] * cells / share[1]), correct)

    zone_ok, zones = True, []
    for pair, n in (("64", 64), ("16", 16)):
        inside = [k for k in keys if grid[k]["cells"][f"discrete-{n}"]["ess"] <= n / 4]
        smallest = min((_ratio(grid[k], pair) for k in inside), default=inf)
        zones.append((len(inside), smallest))
        zone_ok = zone_ok and len(inside) >= ceil(cells / 5) and smallest >= 2.0
    out["H37"] = (zone_ok, tuple(zones))

    z_top = _pooled(grid[b, TOP]["pairs"]["16"]["brier"] for b in bases)
    z_low = _pooled(grid[b, 0]["pairs"]["16"]["brier"] for b in bases)
    out["H38"] = (z_top <= -4.0 and z_low >= 3.0, (z_top, z_low))

    subsets = [grid[b, TOP]["subset"] for b in bases]
    held = all(4.0 * s["mse_optimal_4096"] <= s["mse_optimal_256"] for s in subsets)
    out["H39"] = (held, min(s["mse_optimal_256"] / s["mse_optimal_4096"] for s in subsets))

    tests = [c["sign"] for c in short]
    closer = sum(
        rejected and t["positive"] > t["negative"]
        for t, rejected in zip(tests, _holm([t["p_value"] for t in tests]), strict=True)
    )
    out["H40"] = (closer == len(tests), closer)

    clashes = [k for k in keys if mean64[k] * sign64[k] == -1]
    out["H41"] = (not clashes, len(clashes))
    return out


def _derive(r):
    return {k: "CONFIRMED" if ok else "REFUTED" for k, (ok, _figure) in _figures(r).items()}


# ------------------------------------------------------------------ what the file holds
def test_results_carry_scope_setting_and_all_twelve_predictions():
    r = _stored()
    assert r["schema"] == "ail-hybrid-ladder-v1" and r["scope"] == PARTICLE_SCOPE
    assert r["status"].startswith("pre-registered") and "never run before" in r["status"]
    st, camp = r["setting"], r["campaigns"]
    assert st["base_seed"] == BASE_SEED and st["scale"] == 1.0 and st["sessions"] == SESSIONS
    assert st["base_indices"] == list(BASES) and st["levels"] == list(LEVELS)
    assert st["readings"] == {"short": 10, "long": 200} and st["level"] == 0.05
    assert st["l_cells"] == list(L_CELLS) and st["l_reference"] == "discrete-1024"
    assert st["l_extra"] == ["optimal-4096", "discrete-4096"] and st["s_cells"] == ["discrete-16", "optimal-16"]
    assert st["pairs"] == {k: list(v) for k, v in PAIRS.items()}
    order = [(b, lv) for b in BASES for lv in range(5)]
    for key, sessions in (("L", 300), ("S", 1000)):
        cells = camp[key]["cells"]
        assert [(c["base"], c["level"]) for c in cells] == order and len(cells) == 40
        assert [c["name"] for c in cells] == [_name(b, lv) for b, lv in order]
        assert [c["noise_factor"] for c in cells] == list(LEVELS) * 8
        assert {c["sessions"] for c in cells} == {sessions}
    for c in camp["L"]["cells"]:
        assert set(c["cells"]) == set(L_CELLS) and set(c["pairs"]) == set(PAIRS)
        assert c["reference"]["cell"] == "discrete-1024"
        assert ("subset" in c) == (c["level"] == TOP)
        if c["level"] == TOP:
            assert c["subset"]["sessions"] == 40
            assert set(c["subset"]) == {
                "sessions",
                "mse_optimal_256",
                "mse_discrete_64",
                "mse_optimal_4096",
                "mse_discrete_4096",
            }
    assert list(r["predictions"]) == IDS
    assert all(p["verdict"] in ("CONFIRMED", "REFUTED") for p in r["predictions"].values())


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
    values = list(_numbers(r["campaigns"])) + list(_numbers(r["predictions"])) + list(_numbers(r["diagnostic"]))
    assert len(values) >= 4000 and all(v == v and abs(v) != inf for v in values)
    text = (ROOT / RESULTS).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    # a figure may be absent only where a discrete filter made no error at all (a ratio without denominator)
    exact = sum(
        c["cells"][d]["mse"] == 0.0 for c in r["campaigns"]["L"]["cells"] for d in ("discrete-16", "discrete-64")
    )
    exact_short = sum(c["mse"]["discrete-16"] == 0.0 for c in r["campaigns"]["S"]["cells"])
    assert (text.count("null") == 0) == (exact + exact_short == 0)


def test_effective_numbers_of_components_lie_in_their_range():
    for c in _stored()["campaigns"]["L"]["cells"]:
        assert 1.0 <= c["cells"]["discrete-16"]["ess"] <= 32.0
        assert 1.0 <= c["cells"]["discrete-64"]["ess"] <= 128.0
        assert 1.0 <= c["reference"]["ess"] <= 2048.0
        assert 1.0 <= c["cells"]["optimal-64"]["ess"] <= 64.0
        assert 1.0 <= c["cells"]["optimal-256"]["ess"] <= 256.0


# ------------------------------------------------------------------ rules re-applied to the campaign figures
def test_every_verdict_follows_from_the_campaign_figures_by_the_registered_rules():
    r = _stored()
    assert _derive(r) == {k: v["verdict"] for k, v in r["predictions"].items()}


def test_blocks_next_to_the_verdicts_are_the_campaign_figures():
    r = _stored()
    p, figures = r["predictions"], _figures(r)
    grid = _grid(r["campaigns"]["L"]["cells"])
    keys = sorted(grid)
    names = {k: _name(*k) for k in keys}

    assert sum(p["H30"]["falls"].values()) == figures["H30"][1] and len(p["H30"]["falls"]) == 8
    for k in keys:
        stored, own = p["H30"]["ratios"][names[k]], _ratio(grid[k], "64")
        assert (stored is None and own == inf) or stored == pytest.approx(own, rel=1e-12)
    assert p["H31"]["negative_rejected_at_highest_level"] == figures["H31"][1] and p["H31"]["required"] == 5
    assert set(p["H31"]["tests"]) == {names[b, TOP] for b in BASES}
    assert p["H32"]["ahead_at_two_lowest_levels"] == figures["H32"][1] and p["H32"]["required"] == 15
    assert set(p["H32"]["tests"]) == {names[b, lv] for b in BASES for lv in (0, 1)}
    assert (p["H33"]["positive_rejected"], p["H33"]["negative_rejected"]) == figures["H33"][1]
    assert p["H33"]["required"] == 34 and set(p["H33"]["tests"]) == set(names.values())
    # the tests next to the verdicts are the per-cell tests plus the mark of Holm's procedure
    for hid, pair, kind, pick in (
        ("H31", "64", "mse", lambda t: t),
        ("H32", "64", "mse", lambda t: t["mse"]),
        ("H32", "64", "sign", lambda t: t["sign"]),
        ("H33", "equal", "mse", lambda t: t),
    ):
        sides = _sides(grid, keys, pair, kind)
        for k in keys:
            if names[k] not in p[hid]["tests"]:
                continue
            block = pick(p[hid]["tests"][names[k]])
            cell = grid[k]["pairs"][pair][kind]
            assert {key: block[key] for key in cell} == cell, (hid, names[k])
            assert block["holm_rejected"] == (sides[k] != 0), (hid, names[k])

    assert p["H34"]["rank_correlation"] == pytest.approx(figures["H34"][1], abs=1e-12) and p["H34"]["limit"] == -0.95
    for hid, n, required in (("H35", 64, 36), ("H36", 16, 34)):
        assert (p[hid]["correct"], p[hid]["required"], p[hid]["threshold"]) == (figures[hid][1], required, 9 * n / 16)
        assert len(p[hid]["wrong"]) == 40 - p[hid]["correct"] and set(p[hid]["wrong"]) <= set(names.values())
    assert p["H37"]["ratio_required"] == 2.0
    for (pair, n), (size, smallest) in zip((("64", 64), ("16", 16)), figures["H37"][1], strict=True):
        zone = p["H37"]["zones"][pair]
        assert (zone["limit"], zone["cells"], zone["required_cells"]) == (n / 4, size, 8)
        assert (zone["smallest_ratio"] is None and smallest == inf) or zone["smallest_ratio"] == pytest.approx(
            smallest, rel=1e-12
        )
        assert (not zone["below"]) == (smallest >= 2.0)
    assert (p["H38"]["pooled_z"]["top"], p["H38"]["pooled_z"]["low"]) == pytest.approx(figures["H38"][1], rel=1e-12)
    assert p["H38"]["limits"] == {"top": -4.0, "low": 3.0}
    assert p["H39"]["factor_required"] == 4.0 and set(p["H39"]["cells"]) == {names[b, TOP] for b in BASES}
    for b in BASES:
        block, subset = p["H39"]["cells"][names[b, TOP]], grid[b, TOP]["subset"]
        assert block == {"mse_optimal_256": subset["mse_optimal_256"], "mse_optimal_large": subset["mse_optimal_4096"]}
    assert p["H40"]["discrete_closer_and_rejected"] == figures["H40"][1] and p["H40"]["required"] == 40
    for c in r["campaigns"]["S"]["cells"]:
        block = p["H40"]["tests"][c["name"]]
        assert {key: block[key] for key in c["sign"]} == c["sign"]
    assert len(p["H41"]["contradictions"]) == figures["H41"][1]
    mean64, sign64 = _sides(grid, keys, "64", "mse"), _sides(grid, keys, "64", "sign")
    assert p["H41"]["sides"] == {names[k]: {"mse": mean64[k], "sign": sign64[k]} for k in keys}

    # the table printed for the reader is the same figures once more
    for k in keys:
        row, cell = r["diagnostic"][names[k]], grid[k]
        assert row["ess_discrete_64"] == cell["cells"]["discrete-64"]["ess"]
        assert row["ess_discrete_16"] == cell["cells"]["discrete-16"]["ess"]
        for key, pair in (("ratio_64", "64"), ("ratio_16", "16"), ("ratio_equal", "equal")):
            own = _ratio(cell, pair)
            assert (row[key] is None and own == inf) or row[key] == pytest.approx(own, rel=1e-12)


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


def _sign_p(positive, negative):
    """Exact two-sided sign test, written again: twice the smaller binomial tail, capped at 1."""
    m = positive + negative
    if m == 0:
        return 1.0
    tail = sum(comb(m, j) for j in range(min(positive, negative) + 1))
    return min(1.0, 2 * tail / 2**m)


def test_stored_intervals_and_p_values_are_consistent_with_their_standard_errors_and_counts():
    r = _stored()
    paired = list(_blocks(r["campaigns"], {"difference", "std_error", "low", "high", "p_value"}))
    assert len(paired) == 40 * 3 * 2 + 40  # three pairs, mean and Brier, in L; one test per cell in S
    for b in paired:
        assert b["low"] == pytest.approx(b["difference"] - Z95 * b["std_error"], abs=1e-12)
        assert b["high"] == pytest.approx(b["difference"] + Z95 * b["std_error"], abs=1e-12)
        if b["std_error"] > 0:
            assert b["p_value"] == pytest.approx(
                erfc(abs(b["difference"]) / b["std_error"] / sqrt(2)), rel=1e-9, abs=1e-300
            )
    ratios = [b for b in _blocks(r["campaigns"], {"ratio", "log_std_error", "low", "high"}) if b is not None]
    assert len(ratios) >= 100
    for b in ratios:
        assert b["low"] == pytest.approx(b["ratio"] * exp(-Z95 * b["log_std_error"]), rel=1e-12)
        assert b["high"] == pytest.approx(b["ratio"] * exp(Z95 * b["log_std_error"]), rel=1e-12)
    signs = list(_blocks(r["campaigns"], {"positive", "negative", "ties", "share", "p_value"}))
    assert len(signs) == 40 * 3 + 40
    for b in signs:
        m = b["positive"] + b["negative"]
        assert m + b["ties"] in (300, 1000) and b["share"] == (b["positive"] / m if m else 0.5)
        assert b["p_value"] == pytest.approx(_sign_p(b["positive"], b["negative"]), rel=1e-12, abs=0.0)
    # the ratio of a pair is the ratio of the two means of its cell
    for c in r["campaigns"]["L"]["cells"]:
        for pair in PAIRS:
            block = c["pairs"][pair]["ratio"]
            if block is not None:
                assert block["ratio"] == pytest.approx(_ratio(c, pair), rel=1e-12)
            sampled, discrete = PAIRS[pair]
            assert c["pairs"][pair]["mse"]["difference"] == pytest.approx(
                c["cells"][sampled]["mse"] - c["cells"][discrete]["mse"], rel=1e-9, abs=1e-18
            )
            assert c["pairs"][pair]["brier"]["difference"] == pytest.approx(
                c["cells"][sampled]["brier"] - c["cells"][discrete]["brier"], rel=1e-6, abs=1e-15
            )


# ------------------------------------------------------------------ the settings
def _protocol_bases():
    """The eight rows of the table of drawn base settings in the frozen part of the protocol."""
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    frozen = text[: text.index("\n## Deviations")]
    out = []
    for line in frozen.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 10 and cells[0].isdigit():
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
                    "short_plan": [ACTIONS[c] for c in cells[8].split()],
                    "long_cycle": [ACTIONS[c] for c in cells[9].split()],
                }
            )
    return out


def _load_script(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stored_base_settings_are_the_registered_ones():
    st = _stored()["setting"]
    bases = st["bases"]
    assert bases == _protocol_bases() and [b["index"] for b in bases] == list(BASES)
    design = {"levels": st["levels"], "bases": bases}
    digest = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == st["design_digest"] == DIGEST
    assert f"| design digest | {DIGEST} |" in (ROOT / PROTOCOL).read_text(encoding="utf-8")
    assert [b["anchored"] for b in bases] == [True] * 4 + [False] * 4
    for b in bases:
        assert ("reference" in b["short_plan"]) == ("reference" in b["long_cycle"]) == b["anchored"]
        assert "noise_factor" not in b and "lag" not in b
    runner = _load_script("hybrid_ladder")
    assert runner.draw_bases(BASE_SEED) == bases and runner.BASE_SEED == BASE_SEED


# ------------------------------------------------------------------ reproduction from the current code
def _model(base, level):
    actions = tuple(replace(a, noise_var=a.noise_var * LEVELS[level]) for a in DEFAULT_HYBRID_MODEL.actions)
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    return HybridModel(**{name: base[name] for name in names}, actions=actions)


@pytest.mark.parametrize(("index", "level"), [(0, 0), (9, 4)])
def test_campaign_s_cells_reproduce_from_the_current_code(index, level):
    """All 1000 registered sessions of two cells of campaign S: exact filter, ``discrete-16`` and
    ``optimal-16``.

    Written from the streams the runner declares (``(seed, 2, base, level, i)`` for sessions and
    ``(seed, 2, base, level, 1000 + k, i)`` for cell ``k``), not by calling the runner. Guards the
    stored figures against any later change of the package.
    """
    r = _stored()
    base = next(b for b in r["setting"]["bases"] if b["index"] == index)
    stored = _grid(r["campaigns"]["S"]["cells"])[index, level]
    model, plan = _model(base, level), tuple(base["short_plan"])
    kinds = ("discrete", "optimal")  # cells 0, 1
    sq = {k: [] for k in kinds}
    components = []
    for i in range(stored["sessions"]):
        s = simulate_session(model, plan, stream_seed(BASE_SEED, 2, index, level, i))
        exact = exact_filter(model, plan, s.readings)
        components.append(exact.components[-1])
        for k, kind in enumerate(kinds):
            t = particle_filter(
                model,
                plan,
                s.readings,
                particles=16,
                kind=kind,
                seed=stream_seed(BASE_SEED, 2, index, level, 1000 + k, i),
            )
            sq[kind].append((exact.current[-1] - t.current[-1]) ** 2)
    n = len(components)
    assert fsum(components) / n == pytest.approx(stored["exact_components"], rel=1e-12)
    for kind in kinds:
        assert fsum(sq[kind]) / n == pytest.approx(stored["mse"][f"{kind}-16"], rel=1e-6)
    positive = sum(o > d for o, d in zip(sq["optimal"], sq["discrete"], strict=True))
    negative = sum(o < d for o, d in zip(sq["optimal"], sq["discrete"], strict=True))
    assert (positive, negative, n - positive - negative) == (
        stored["sign"]["positive"],
        stored["sign"]["negative"],
        stored["sign"]["ties"],
    )


def test_campaign_l_first_forty_sessions_reproduce_from_the_current_code():
    """Base setting 2 at the highest level, the 40 sessions that also ran the large filters: the
    reference ``discrete-1024`` and ``discrete-64`` (streams ``(seed, 1, base, level, i)`` for
    sessions, ``(..., 999, i)`` for the reference, ``(..., 1000 + k, i)`` for cell ``k``). The
    other cells and the remaining 260 sessions are not recomputed here (minutes)."""
    r = _stored()
    index, level = 2, TOP
    base = next(b for b in r["setting"]["bases"] if b["index"] == index)
    stored = _grid(r["campaigns"]["L"]["cells"])[index, level]
    model, plan = _model(base, level), tuple(base["long_cycle"]) * 50
    assert len(plan) == 200
    total = []
    for i in range(stored["subset"]["sessions"]):
        s = simulate_session(model, plan, stream_seed(BASE_SEED, 1, index, level, i))
        ref = particle_filter(
            model,
            plan,
            s.readings,
            particles=1024,
            kind="discrete",
            seed=stream_seed(BASE_SEED, 1, index, level, 999, i),
        )
        t = particle_filter(
            model,
            plan,
            s.readings,
            particles=64,
            kind="discrete",
            seed=stream_seed(BASE_SEED, 1, index, level, 1001, i),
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
    not _git_has(REGISTRATION), reason="needs git history with the R39 registration (CI: fetch-depth 0)"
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
def test_verifier_passes_the_r39_chain():
    vp = _load_verifier()
    assert list(vp.CHAINS)[-1] == "r39"
    rep = vp.verify_chain(ROOT, "r39")
    assert rep["all_pass"], {k: v["pass"] for k, v in rep["checks"].items()}
    assert rep["registration_commit"] == REGISTRATION and not rep["not_checked"]
    c4 = rep["checks"]["C4_registered_code_unchanged_at_run"]
    assert set(c4["registered_files"]) == {
        PROTOCOL,
        RUNNER,
        "docs/HYBRID_LADDER_EXPLORATION.json",
        "scripts/verify_preregistration.py",
        "tests/test_r39_runner.py",
    }
    # the results commit is the registration commit plus the results file: no other file differs,
    # so the modules the registration did not touch (``hybrid.py``, ``paired.py``) are covered as well
    assert not c4["registered_files_changed"] and not c4["other_files_changed_before_results"]
    assert rep["checks"]["C2_results_added_in_a_descendant"]["results_commit"] == RESULTS_COMMIT
    c5 = rep["checks"]["C5_setting_matches_protocol"]
    assert c5["protocol"] == {
        "base_seed": BASE_SEED,
        "bases": 8,
        "anchored": 4,
        "levels": list(LEVELS),
        "sessions_l": 300,
        "sessions_l_subset": 40,
        "sessions_s": 1000,
        "readings_short": 10,
        "readings_long": 200,
        "design_digest": DIGEST,
    }
    assert c5["results"]["recomputed_digest"] == DIGEST
    assert vp.main(["--chain", "r39"]) == 0


def _frozen_protocol():
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")] + "\n## Deviations\n\n(none yet)\n"


def test_protocol_setting_parser_reads_the_frozen_part_only():
    vp = _load_verifier()
    proto = _frozen_protocol()
    assert vp.r39_protocol_setting(proto)["sessions_s"] == 1000
    assert vp.r39_protocol_setting(proto)["design_digest"] == DIGEST
    assert vp.r39_protocol_setting(proto)["levels"] == list(LEVELS)
    with pytest.raises(ValueError):
        vp.r39_protocol_setting(proto.replace("\n## Deviations", "\n## Changes"))
    with pytest.raises(ValueError):
        vp.r39_protocol_setting(proto.replace("| design digest |", "| digest |"))
    row = "| sessions campaign S, per cell | 1000 |\n"
    with pytest.raises(ValueError):  # a row repeated below the frozen part does not count
        vp.r39_protocol_setting(proto.replace(row, "") + "\n" + row)
    crlf = proto.replace("\n", "\r\n")
    assert vp.r39_protocol_setting(crlf) == vp.r39_protocol_setting(proto)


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


def _other_base(r):
    r["setting"]["bases"][3]["k01"] = 0.05


def _other_base_with_its_digest(r):
    _other_base(r)
    design = {"levels": r["setting"]["levels"], "bases": r["setting"]["bases"]}
    r["setting"]["design_digest"] = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _other_levels_with_their_digest(r):
    r["setting"]["levels"][4] = 16.0
    design = {"levels": r["setting"]["levels"], "bases": r["setting"]["bases"]}
    r["setting"]["design_digest"] = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _drop_subset(r):
    del r["campaigns"]["L"]["cells"][4]["subset"]


def _subset_at_a_lower_level(r):
    cells = r["campaigns"]["L"]["cells"]
    cells[3]["subset"] = cells[4]["subset"]


EDITS = {
    "other_seed": lambda r: r["setting"].update(base_seed=900391),
    "scaled_run": lambda r: r["setting"].update(scale=0.1),
    "fewer_sessions_in_one_cell": lambda r: r["campaigns"]["L"]["cells"][17].update(sessions=100),
    "fewer_short_sessions_in_one_cell": lambda r: r["campaigns"]["S"]["cells"][5].update(sessions=500),
    "fewer_large_filter_sessions": lambda r: r["campaigns"]["L"]["cells"][9]["subset"].update(sessions=20),
    "large_filters_missing_in_one_cell": _drop_subset,
    "large_filters_at_a_lower_level": _subset_at_a_lower_level,
    "cell_dropped_from_campaign": lambda r: r["campaigns"]["L"]["cells"].pop(),
    "cell_run_twice": lambda r: r["campaigns"]["S"]["cells"].append(r["campaigns"]["S"]["cells"][0]),
    "cell_at_another_noise": lambda r: r["campaigns"]["L"]["cells"][7].update(noise_factor=3.0),
    "other_base": _other_base,
    "other_base_with_its_digest": _other_base_with_its_digest,
    "other_levels_with_their_digest": _other_levels_with_their_digest,
    "base_moved_between_groups": lambda r: r["setting"]["bases"][4].update(anchored=True),
    "longer_short_plan": lambda r: r["setting"]["bases"][2]["short_plan"].append("fast"),
    "campaign_missing": lambda r: r["campaigns"].pop("S"),
    "prediction_missing": lambda r: r["predictions"].pop("H36"),
    "prediction_added": lambda r: r["predictions"].update(H42={"verdict": "CONFIRMED"}),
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
def test_r39_chain_negative_controls(tmp_path, broken):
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
        row = "| sessions campaign S, per cell | 1000 |"
        assert row in proto and "at least five of the eight" in proto
        steps = {
            "none": [first, {R: good}, outcome],
            "results_with_protocol": [{**first, R: good}],
            "frozen_edit": [
                first,
                {R: good},
                {P: proto.replace("at least five of the eight", "at least four of the eight", 1)},
            ],
            "protocol_row_edit": [first, {R: good, P: proto.replace(row, row.replace("1000", "100"))}],
            "runner_edit": [first, {R: good, S: "x = 2\n"}],
            "module_edit": [first, {M: "y = 2\n"}, {R: good}],
        }[broken]
    shas = _fabricate(tmp_path, steps)
    c = vp.CHAINS["r39"]
    rep = vp.verify(tmp_path, shas[0], "HEAD", c["protocol"], c["results"], c["setting"])
    failed = sorted(k for k, v in rep["checks"].items() if not v["pass"])
    if CONTROLS[broken] is None:
        assert rep["all_pass"] and not failed, {k: v for k, v in rep["checks"].items() if not v["pass"]}
    else:
        assert not rep["all_pass"] and CONTROLS[broken] in failed, failed


# ------------------------------------------------------------------ the outcome, as documented
VERDICTS = dict.fromkeys(IDS, "CONFIRMED")


def _stated_probabilities():
    """The probability stated for each prediction in the frozen part of the protocol."""
    out = {}
    for line in _frozen_protocol().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0] in IDS:
            out[cells[0]] = float(cells[3])
    return out


def _flat(path, start=None, end=None):
    """A document, or the part of it between two markers, with every run of white space as one blank."""
    text = (ROOT / path).read_text(encoding="utf-8")
    if start is not None:
        text = text[text.index(start) :]
    if end is not None:
        text = text[: text.index(end)]
    return " ".join(text.split())


def test_stored_verdicts_are_the_documented_ones_and_the_forecasts_are_scored():
    r = _stored()
    assert {k: v["verdict"] for k, v in r["predictions"].items()} == VERDICTS
    stated = _stated_probabilities()
    assert list(stated) == IDS and all(0.0 < v < 1.0 for v in stated.values())
    assert {k: v["stated_probability"] for k, v in r["predictions"].items()} == stated
    assert fsum(stated.values()) == pytest.approx(9.8, abs=1e-9)  # "expected 9.8 confirmations"
    brier = fsum((1.0 - v) ** 2 for v in stated.values()) / len(IDS)
    assert brier == pytest.approx(0.0421, abs=5e-5)  # documented as 0.042
    right = fsum(v * (1.0 - v) for v in stated.values()) / len(IDS)
    assert right == pytest.approx(0.14125, abs=1e-9)  # documented as 0.141
    assert r["forecast"] == pytest.approx(
        {"confirmed": 12, "expected": 9.8, "brier": brier, "brier_if_exactly_right": right}
    )
    assert prod(stated.values()) == pytest.approx(0.081, abs=5e-4)  # "a probability of 0.08" under independence
    assert min(stated, key=stated.get) == "H31" and stated["H31"] == 0.65
    outcome = _flat(PROTOCOL, "\n## Outcome")
    for h in IDS:
        assert f"| {h} | {stated[h]:.2f} | {VERDICTS[h]} |" in outcome


def _span(values, keys):
    xs = [values[k] for k in keys]
    return (min(xs), max(xs))


def _z(test):
    return test["difference"] / test["std_error"]


def _sig(x, digits):
    """``x`` rounded to that many significant digits, once: what a document may print for it."""
    return float(f"{x:.{digits - 1}e}")


def _printed(span, digits):
    return tuple(_sig(x, d) for x, d in zip(span, digits, strict=True))


def test_results_support_the_statements_made_about_them():
    """The figures quoted in README, FINDINGS (N-69 to N-74), CHANGELOG and the outcome section of the protocol.

    Ranges are compared after one rounding of the stored figure to the digits the documents print,
    so a figure rounded twice (2.847 -> 2.85 -> 2.9) fails here.
    """
    r = _stored()
    grid, short = _grid(r["campaigns"]["L"]["cells"]), _grid(r["campaigns"]["S"]["cells"])
    keys = sorted(grid)
    fig = _figures(r)
    at = {lv: [(b, lv) for b in BASES] for lv in range(5)}
    ratio = {pair: {k: _ratio(grid[k], pair) for k in keys} for pair in PAIRS}
    mean = {pair: _sides(grid, keys, pair, "mse") for pair in PAIRS}
    sign = {pair: _sides(grid, keys, pair, "sign") for pair in PAIRS}

    def counts(sides, lv):
        v = [sides[k] for k in at[lv]]
        return (v.count(1), v.count(-1), v.count(0))

    def named(ks):
        return sorted(_name(*k) for k in ks)

    # N-70: the ladder
    r64, r16, same = ratio["64"], ratio["16"], ratio["equal"]
    printed = (((42.0, 7.2e16), (2, 2)), ((2.8, 3.4e6), (2, 2)), ((0.73, 108.0), (2, 3)), ((0.47, 2.4), (2, 2)))
    assert [_printed(_span(r64, at[lv]), d) for lv, (_x, d) in enumerate(printed)] == [x for x, _d in printed]
    assert _printed(_span(r64, at[TOP]), (2, 3)) == (0.29, 1.06)
    assert [sum(r64[k] < 1 for k in at[lv]) for lv in range(5)] == [0, 0, 1, 5, 7]
    assert fig["H30"] == (True, 8) and all(r64[b, 4] < r64[b, 3] for b in BASES)  # also from level 4 to 8
    assert [counts(mean["64"], lv) for lv in range(5)] == [(8, 0, 0), (8, 0, 0), (7, 1, 0), (3, 5, 0), (0, 6, 2)]
    assert fig["H31"] == (True, 6)
    assert named(k for k in at[TOP] if mean["64"][k] == 0) == ["s03/x8", "s11/x8"]
    for b, figures, z in ((3, (1.06, 0.98, 1.15, 0.16), 1.4), (11, (0.99, 0.90, 1.08, 0.79), -0.3)):
        t = grid[b, TOP]["pairs"]["64"]
        got = (t["ratio"]["ratio"], t["ratio"]["low"], t["ratio"]["high"], t["mse"]["p_value"])
        assert tuple(round(v, 2) for v in got) == figures and round(_z(t["mse"]), 1) == z
    assert _printed(_span(r64, [k for k in at[TOP] if mean["64"][k] == -1]), (2, 2)) == (0.29, 0.70)
    low = at[0] + at[1]
    assert fig["H32"] == (True, 16)
    closer = {k: grid[k]["pairs"]["64"]["sign"]["positive"] for k in low}
    assert min(closer.values()) == 286 and _name(*min(closer, key=closer.get)) == "s09/x1"
    first = {b: next((lv for lv in range(5) if r64[b, lv] < 1), None) for b in BASES}
    assert first == {0: 3, 1: 3, 2: 4, 3: None, 8: 3, 9: 2, 10: 3, 11: 4}  # levels 2 / 4 / 8 / never
    printed = (
        ((5.7, 1.7e10), (2, 2)),
        ((1.03, 7.8e3), (3, 2)),
        ((0.40, 16.0), (2, 2)),
        ((0.21, 0.85), (2, 2)),
        ((0.14, 0.78), (2, 2)),
    )
    assert [_printed(_span(r16, at[lv]), d) for lv, (_x, d) in enumerate(printed)] == [x for x, _d in printed]
    assert [sum(r16[k] < 1 for k in at[lv]) for lv in range(5)] == [0, 0, 4, 8, 8]
    assert [counts(mean["16"], lv) for lv in range(5)] == [(8, 0, 0), (7, 0, 1), (2, 2, 4), (0, 5, 3), (0, 8, 0)]
    # README: "below 1 ... significantly in 0, 0, 1, 5 and 6" and "in 0, 0, 2, 5 and 8"
    assert [counts(mean["64"], lv)[1] for lv in range(5)] == [0, 0, 1, 5, 6]
    assert [counts(mean["16"], lv)[1] for lv in range(5)] == [0, 0, 2, 5, 8]
    assert all(v > 1 for v in same.values()) and fig["H33"] == (True, (39, 0))
    assert named(k for k in keys if mean["equal"][k] == 0) == ["s01/x8"]
    t = grid[1, TOP]["pairs"]["equal"]
    assert (round(t["ratio"]["ratio"], 2), round(t["mse"]["p_value"], 2)) == (1.04, 0.41)
    assert _printed(_span(same, at[TOP]), (3, 2)) == (1.04, 4.1)

    # N-71: the filter's own effective number of components
    ess = {n: {k: grid[k]["cells"][f"discrete-{n}"]["ess"] for k in keys} for n in (64, 16)}
    share = {n: {k: ess[n][k] / n for k in keys} for n in (64, 16)}
    assert _printed(_span(ess[64], keys), (2, 2)) == (1.4, 62.0)
    assert _printed(_span(ess[16], keys), (2, 2)) == (1.4, 17.0)
    assert round(fig["H34"][1], 3) == -0.983
    ahead, band, settled, zones = {}, {}, {}, {}
    for n, pair, hid, count, top, bottom in ((64, "64", "H35", 27, 35.6, 41.0), (16, "16", "H36", 20, 8.67, 9.11)):
        ahead[n] = [k for k in keys if grid[k]["pairs"][pair]["mse"]["difference"] > 0]
        behind = [k for k in keys if k not in ahead[n]]
        assert fig[hid] == (True, 40) and len(ahead[n]) == count
        band[n] = (max(share[n][k] for k in ahead[n]), min(share[n][k] for k in behind))
        assert _printed((band[n][0] * n, band[n][1] * n), (3, 3)) == (top, bottom)
        right = [
            sum((share[n][k] < limit) == (k in ahead[n]) for k in keys)  # the rule with another share of N
            for limit in (0.5, 9 / 16, 0.6)
        ]
        assert right == {64: [38, 40, 40], 16: [38, 40, 38]}[n]
        # the cases the Holm test settles, and the band of thresholds that separates those
        settled[n] = (
            max(share[n][k] for k in keys if mean[pair][k] == 1),
            min(share[n][k] for k in keys if mean[pair][k] == -1),
        )
        assert not [k for k in keys if mean[pair][k] != 0 and (share[n][k] < 9 / 16) != (mean[pair][k] == 1)]
        # README, "What follows for use": the two registered limits, with the counts of this run
        inside = [k for k in keys if share[n][k] <= 0.25]
        between = [k for k in keys if 0.25 < share[n][k] < 9 / 16]
        above = [k for k in keys if share[n][k] >= 9 / 16]
        assert len(inside) + len(between) + len(above) == 40
        assert all(ratio[pair][k] > 1 for k in inside + between) and all(ratio[pair][k] < 1 for k in above)
        zones[n] = (
            (len(inside), sum(mean[pair][k] == 1 for k in inside)),
            (len(between), sum(mean[pair][k] == 1 for k in between)),
            (len(above), sum(mean[pair][k] == -1 for k in above)),
        )
        open_above = [k for k in above if mean[pair][k] == 0]
        assert all(sign[pair][k] == 1 for k in open_above)  # "closer in a significant majority of the sessions"
        # a baseline: the noise level alone ("ahead up to level ..."), with its best cut-off
        by_level = [sum((k[1] <= cut) == (k in ahead[n]) for k in keys) for cut in range(-1, 5)]
        assert max(by_level) == {64: 35, 16: 36}[n] and by_level[{64: 3, 16: 2}[n]] == max(by_level)
    assert zones == {64: ((18, 18), (9, 8), (13, 12)), 16: ((10, 10), (10, 7), (20, 15))}  # 28/28, 19/15, 33/27
    assert tuple(round(v, 3) for v in band[64]) == (0.557, 0.640) and tuple(round(v, 3) for v in band[16]) == (
        0.542,
        0.569,
    )
    common = (max(band[64][0], band[16][0]), min(band[64][1], band[16][1]))
    assert common == (band[64][0], band[16][1]) and common[0] < 9 / 16 < common[1]
    assert round(common[1] - common[0], 4) == 0.0125  # "a common band of 0.0125 N"
    edge = {64: max(ahead[64], key=share[64].get), 16: min((k for k in keys if k not in ahead[16]), key=share[16].get)}
    assert (_name(*edge[64]), _name(*edge[16])) == ("s03/x8", "s10/x2")
    assert mean["64"][edge[64]] == 0 and mean["16"][edge[16]] == 0  # both edges are unsettled cells
    assert tuple(round(v, 3) for v in settled[64]) == (0.553, 0.640)
    assert tuple(round(v, 3) for v in settled[16]) == (0.469, 0.629)  # together: 0.553 N to 0.629 N
    unsettled = {n: named(k for k in keys if mean[pair][k] == 0) for n, pair in ((64, "64"), (16, "16"))}
    assert unsettled[64] == ["s03/x8", "s11/x8"]
    assert unsettled[16] == ["s01/x2", "s02/x4", "s03/x2", "s03/x4", "s09/x1", "s10/x2", "s11/x2", "s11/x4"]
    open_shares = [share[n][k] for n, pair in ((64, "64"), (16, "16")) for k in keys if mean[pair][k] == 0]
    assert len(open_shares) == 10 and (round(min(open_shares), 2), round(max(open_shares), 2)) == (0.41, 0.69)
    levels = [float(k[1]) for k in keys]
    assert round(_rank_correlation(levels, [r64[k] for k in keys]), 3) == -0.894
    assert fig["H37"][0] is True
    (zone64, least64), (zone16, least16) = fig["H37"][1]
    assert (zone64, zone16) == (18, 10) and (_sig(least64, 3), _sig(least16, 3)) == (6.07, 18.5)

    # N-72: without a reference; the reference at the highest level
    for pair, figures in (("16", (7.2, 6.1, -2.8, -13.2, -22.9)), ("64", (4.7, 6.0, 0.8, -2.7, -5.4))):
        pooled = [_pooled(grid[k]["pairs"][pair]["brier"] for k in at[lv]) for lv in range(5)]
        assert tuple(round(v, 1) for v in pooled) == figures
    assert (round(fig["H38"][1][0], 1), round(fig["H38"][1][1], 2)) == (-22.9, 7.23)
    for lv, reference, excess in (
        (TOP, 0.1241, (1.13e-2, 2.6e-3, 1.3e-3, 7e-4)),
        (0, 0.0333, (6.5e-5, 8.4e-4, 7.7e-7, 2.3e-4)),
    ):
        base = fsum(grid[k]["reference"]["brier"] for k in at[lv]) / len(BASES)
        assert round(base, 4) == reference
        got = [
            fsum(grid[k]["cells"][label]["brier"] for k in at[lv]) / len(BASES) - base
            for label in ("discrete-16", "optimal-64", "discrete-64", "optimal-256")
        ]
        digits = (3, 2, 2, 1) if lv == TOP else (2, 2, 2, 2)  # 0.0113, 0.0026, 0.0013, 0.0007
        assert _printed(got, digits) == excess
    subsets = [grid[k]["subset"] for k in at[TOP]]
    factors = [s["mse_optimal_256"] / s["mse_optimal_4096"] for s in subsets]
    assert fig["H39"][0] is True and _printed((min(factors), max(factors)), (3, 3)) == (5.95, 10.4)
    large = [s["mse_discrete_4096"] for s in subsets]
    assert _printed((min(large), max(large)), (2, 2)) == (2.7e-5, 1.4e-4)
    of_smaller = [
        s["mse_discrete_4096"] / min(grid[k]["cells"][c]["mse"] for c in PAIRS["64"])
        for k, s in zip(at[TOP], subsets, strict=True)
    ]
    assert (round(min(of_smaller), 2), round(max(of_smaller), 2)) == (0.04, 0.14)  # "4 % to 14 %"
    implied = [(16.0 - f) / (15.0 * f) for f in factors]  # share of the measured error of optimal-256
    direct = [s["mse_discrete_4096"] / s["mse_optimal_256"] for s in subsets]
    assert (round(min(implied), 3), round(max(implied), 3)) == (0.036, 0.112)
    assert (round(min(direct), 3), round(max(direct), 3)) == (0.041, 0.140)
    gap = [d / i for d, i in zip(direct, implied, strict=True)]
    assert (round(min(gap), 2), round(max(gap), 2)) == (1.09, 1.45)  # the same-family figure is the larger in all
    for b, of_error, of_difference in ((3, 0.04, 0.06), (11, 0.06, 0.01)):  # the two undecided cells of level 8
        i = BASES.index(b)
        assert round(direct[i], 2) == of_error and round(abs(r64[b, TOP] - 1.0), 2) == of_difference
    assert round(max(grid[k]["reference"]["ess"] for k in at[TOP])) == 898

    # N-73: the sign test on short plans, and the two tests near the reversal
    cells = [short[k] for k in keys]
    shares = {k: short[k]["sign"]["share"] for k in keys}
    between_means = {k: short[k]["factor_optimal_over_discrete"] for k in keys}
    on_mean = {k: short[k]["optimal_minus_discrete"] for k in keys}
    assert _span({k: short[k]["exact_components"] for k in keys}, keys) == (128.0, 2048.0)
    assert fig["H40"] == (True, 40) and not any(c["sign"]["ties"] for c in cells)
    assert _span(shares, keys) == (0.833, 1.0)
    assert _printed(_span(between_means, keys), (2, 2)) == (13.0, 2.6e7)
    assert all(_holm([on_mean[k]["p_value"] for k in keys])) and all(t["difference"] > 0 for t in on_mean.values())
    assert round(max(t["p_value"] for t in on_mean.values()), 4) == 0.0047
    for lv, span, factor, z, difference, spread in (
        (TOP, (0.833, 0.992), (13.0, 768.0), (12.7, 18.8), (8.7e-3, 1.5e-2), (1.7, 2.5)),
        (0, (0.993, 1.0), (1.5e3, 2.6e7), (2.8, 13.3), (1.8e-4, 7.0e-3), (2.4, 11.0)),
    ):
        assert _span(shares, at[lv]) == span
        assert _printed(_span(between_means, at[lv]), (2, 3 if lv == TOP else 2)) == factor
        assert tuple(round(v, 1) for v in _span({k: _z(on_mean[k]) for k in keys}, at[lv])) == z
        assert _printed(_span({k: on_mean[k]["difference"] for k in keys}, at[lv]), (2, 2)) == difference
        relative = {k: sqrt(short[k]["sessions"]) / _z(on_mean[k]) for k in keys}  # sd of the differences / mean
        assert _printed(_span(relative, at[lv]), (2, 2)) == spread
    assert all(on_mean[b, 0]["difference"] < on_mean[b, TOP]["difference"] for b in BASES)
    r38 = json.loads((ROOT / "docs/HYBRID_BLIND_RESULTS.json").read_text(encoding="utf-8"))
    failed = [int(k[1:]) for k, t in r38["predictions"]["H17"]["tests"].items() if not t["holm_rejected"]]
    noise = sorted(r38["setting"]["settings"][i]["noise_factor"] for i in failed)
    assert len(noise) == 3 and (round(noise[0], 2), round(noise[-1], 2)) == (0.53, 0.69)
    assert LEVELS[0] <= noise[0] and noise[-1] <= LEVELS[1]  # "a range the ladder covers"
    assert fig["H41"] == (True, 0)
    assert not [k for k in keys if mean["16"][k] * sign["16"][k] == -1]  # the other pair, not asked by H41
    t = grid[0, 3]["pairs"]["64"]
    assert (t["sign"]["positive"], sign["64"][0, 3], mean["64"][0, 3]) == (167, 0, -1)
    assert (round(t["ratio"]["ratio"], 2), round(_z(t["mse"]), 1)) == (0.84, -3.0)
    t = grid[11, TOP]["pairs"]["64"]
    assert (t["sign"]["positive"], sign["64"][11, TOP]) == (180, 1) and round(t["ratio"]["ratio"], 2) == 0.99
    split = {
        pair: [
            k
            for k in keys
            if (grid[k]["pairs"][pair]["sign"]["positive"] > grid[k]["pairs"][pair]["sign"]["negative"])
            != (grid[k]["pairs"][pair]["mse"]["difference"] > 0)
        ]
        for pair in ("64", "16")
    }
    assert named(split["64"]) == ["s00/x4", "s11/x8"]
    assert named(split["16"]) == ["s01/x2", "s02/x4", "s03/x4", "s10/x2", "s11/x4"]
    assert all(sign["16"][k] == 1 and mean["16"][k] == 0 for k in split["16"])
    for pair, (sampled, discrete) in PAIRS.items():  # post hoc: the discrete filter's errors are the more skewed
        for k in keys:
            c = grid[k]["cells"]
            assert c[sampled]["median"] / c[discrete]["median"] > ratio[pair][k], (pair, k)

    # N-74: the filter code the new suite checks is the code of the registered run
    code = (ROOT / REGISTERED_HASHES["sha256_hybrid"]).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(code).hexdigest() == r["provenance"]["sha256_hybrid"]
    probe = _load_script("mutation_probe")
    for name in ("M88_hybrid_discrete_ess_after_the_cut", "M89_hybrid_ess_inverse_largest_weight"):
        assert probe.MUTANTS[name][4] == {probe.ESS: "relation", probe.HYBRID: "survives"}
    assert len(probe.MUTANTS) >= 89  # 89 when R39 closed; later rounds add mutants (R40: M90-M95)

    # post hoc: at high noise the ratio orders the base settings by the drift variance of the offset
    drift = {b["index"]: b["bias_drift_var"] for b in r["setting"]["bases"]}
    by_drift = [_rank_correlation([drift[b] for b in BASES], [r64[b, lv] for b in BASES]) for lv in range(5)]
    assert tuple(round(v, 2) for v in by_drift) == (-0.43, -0.43, -0.40, -0.83, -0.95)

    # cost
    for pair, figures in (("64", (1.21, 1.47)), ("16", (1.08, 1.30))):
        sampled, discrete = PAIRS[pair]
        times = {
            k: grid[k]["cells"][sampled]["seconds_per_session"] / grid[k]["cells"][discrete]["seconds_per_session"]
            for k in keys
        }
        assert tuple(round(v, 2) for v in _span(times, keys)) == figures
    cpu = r["cpu_seconds_machine_dependent"]
    assert round((cpu["L"] + cpu["S"]) / 60.0) == 139 and int(cpu["L"] / 60.0) == 137

    # the exploration on the settings of R38, as the frozen protocol quotes it (pinned to the file elsewhere)
    frozen = _flat(PROTOCOL, None, "\n## Deviations")
    assert "| H31 | not met: negative and rejected at level 8 in 5 of 12, 8 required" in frozen
    assert frozen.count("| not met") == 1 and "96 sessions of L" in frozen

    # the documents say what was just computed
    ladder = "42 to 7.2e16 (level 0.5), 2.8 to 3.4e6 (level 1), 0.73 to 108 (level 2), 0.47 to 2.4 (level 4), "
    quoted = {
        "outcome": (
            _flat(PROTOCOL, "\n## Outcome"),
            (
                "Twelve of twelve predictions CONFIRMED",
                "expected 9.8 confirmations",
                "Brier score is 0.042",
                "would expect 0.141",
                "at least 286 of 300",
                "39 of 40 cells",
                "rank correlation -0.983",
                "at most 35.6",
                "at least 41.0",
                "at most 8.67",
                "at least 9.11",
                "18 cells, smallest `R64` 6.07",
                "10 cells, smallest `R16` 18.5",
                "pooled z -22.9 at level 8 (limit -4) and +7.23 at level 0.5",
                "between 5.95 and 10.4",
                "83.3 % to 100 %",
                ladder + "0.29 to 1.06 (level 8)",
                "below 1 in 0, 0, 1, 5 and 7",
                "5.7 to 1.7e10, 1.03 to 7.8e3, 0.40 to 16, 0.21 to 0.85, 0.14 to 0.78; below 1 in 0, 0, 4, 8 and 8",
                "between 1.04 and 4.1",
                "in two cells for N = 64 (`s03/x8`, `s11/x8`) and in eight for N = 16",
                "between 0.557 N and 0.640 N",
                "between 0.542 N and 0.569 N",
                "the common band is 0.0125 N wide",
                "between 0.553 N and 0.629 N",
                "classifies 35 (N = 64) and 36 (N = 16) of the 40 cells",
                "+4.7, +6.0, +0.8, -2.7, -5.4",
                "+6.1 (level 1), -2.8 (level 2), -13.2 (level 4)",
                "2.7e-5 to 1.4e-4",
                "reaches 898",
                "128 to 2048",
                "between 13 and 2.6e7",
                "1.21 to 1.47",
                "1.08 to 1.30",
                "139 CPU-minutes",
            ),
        ),
        "findings": (
            _flat("docs/FINDINGS.md", "\n## 13. R39", "\n## 14. Not checked"),
            (
                "expected 9.8 confirmations",
                "Brier score is 0.042",
                "would expect 0.141",
                "a probability of 0.08",
                "twelve predictions, twelve confirmed",
                ladder + "0.29 to 1.06 (level 8)",
                "below 1 in 0, 0, 1, 5 and 7",
                "8/0/0, 8/0/0, 7/1/0, 3/5/0, 0/6/2",
                "ratio of 1.06, interval 0.98 to 1.15",
                "0.99, 0.90 to 1.08",
                "at least 286 of 300",
                "at level 2 in base setting 9, at level 4 in settings 0, 1, 8 and 10, at level 8 in settings 2 and 11",
                "5.7 to 1.7e10, 1.03 to 7.8e3, 0.40 to 16, 0.21 to 0.85 and 0.14 to 0.78",
                "below 1 in 0, 0, 4, 8 and 8",
                "8/0/0, 7/0/1, 2/2/4, 0/5/3, 0/8/0",
                "`s01/x8`: 1.04, p = 0.41",
                "between 1.04 and 4.1",
                "from 1.4 to 62 for `N` = 64 and from 1.4 to 17 for `N` = 16",
                "−0.983",
                "ahead in 27 cells, all with `E_64` at most 35.6, behind in 13, all with at least 41.0",
                "20 cells ahead with at most 8.67, 20 behind with at least 9.11",
                "the 18 cells with `E_64` at most 16 have `R64` of at least 6.07",
                "the 10 cells with `E_16` at most 4 have `R16` of at least 18.5",
                "not settled in ten of the 80 cases",
                "between 0.41 `N` and 0.69 `N`",
                "between 0.553 `N` and 0.629 `N`",
                "between 0.557 `N` and 0.640 `N`",
                "between 0.542 `N` and 0.569 `N`",
                "a common band of 0.0125 `N`",
                "classify 38 and 40 cells (`N` = 64) and 38 and 38 (`N` = 16)",
                "right in 35 of 40 cells for `N` = 64",
                "in 36 of 40 for `N` = 16",
                "is −0.894",
                "+7.2, +6.1, −2.8, −13.2 and −22.9",
                "+4.7, +6.0, +0.8, −2.7, −5.4",
                "0.0113 (`discrete-16`), 0.0026 (`optimal-64`), 0.0013 (`discrete-64`) and 0.0007 (`optimal-256`)",
                "6.5e-5, 8.4e-4, 7.7e-7 and 2.3e-4 over 0.0333",
                "5.95 to 10.4",
                "2.7e-5 to 1.4e-4",
                "4 % to 14 %",
                "3.6 % to 11.2 %",
                "4.1 % to 14.0 %",
                "a factor of 1.09 to 1.45",
                "(z = +1.4 and −0.3)",
                "(4 % and 6 % of the error of `optimal-256`)",
                "(6 % and 1 %)",
                "ratios of 0.29 to 0.70",
                "83.3 % to 100 %",
                "between 13 and 2.6e7",
                "0.53 to 0.69",
                "from 83.3–99.2 % to 99.3–100 %",
                "from 13–768 to 1.5e3–2.6e7",
                "from 12.7–18.8 to 2.8–13.3",
                "p = 0.0047",
                "(1.8e-4 to 7.0e-3 against 8.7e-3 to 1.5e-2)",
                "2.4 to 11 times their mean at level 0.5 and 1.7 to 2.5 times at level 8",
                "167 of 300",
                "180 of 300",
                "rank correlation −0.95; −0.83 at level 4; −0.43 to −0.40",
                "(137 CPU-minutes)",
                "139 CPU-minutes",
                "1.21 to 1.47",
                "1.08 to 1.30",
                "from 0.553 `N` to 0.629 `N`",
                "classifies 35 and 36 of the 40 cells",
                "is 2.847 and had been written 2.9",
                "89 in total",
            ),
        ),
        "readme": (
            _flat("README.md", "\n### The hybrid line on a noise ladder", "\n## How it is verified"),
            (
                "**Twelve of twelve predictions were confirmed**",
                "5 of 12 base settings at 96 sessions, 8 required",
                "9.8 expected confirmations",
                "Brier score is 0.042",
                "would expect 0.141",
                "42 to 7.2e16 at level 0.5, 2.8 to 3.4e6 at level 1, 0.73 to 108 at level 2, "
                "0.47 to 2.4 at level 4 and 0.29 to 1.06 at level 8",
                "below 1 in 0, 0, 1, 5 and 7 of the eight base settings, significantly in 0, 0, 1, 5 and 6",
                "below 1 in 0, 0, 4, 8 and 8 base settings, significantly in 0, 0, 2, 5 and 8",
                "between 1.04 and 4.1 at level 8",
                "correlation −0.983",
                "right in 40 of 40 cells for `N` = 64 and in 40 of 40 for `N` = 16",
                "at least 6 (`N` = 64, 18 cells) and 18 (`N` = 16, 10 cells)",
                "In ten of the 80 cases the difference is not significant",
                "between 0.553 `N` and 0.629 `N`",
                "between 0.557 `N` and 0.569 `N`",
                "classify 38 and 40 cells for `N` = 64 and 38 and 38 for `N` = 16",
                "classifies 35 and 36 of the 40 cells",
                "+7.2 at level 0.5 and −22.9 at level 8",
                "`discrete-64` lies 0.0013 and `optimal-256` 0.0007 above the reference's Brier score of 0.124",
                "(0.0113 against 0.0026)",
                "6 to 10 times closer",
                "by 4 % to 14 % of the smaller candidate error",
                "ratios of 0.29 to 0.70",
                "83 % to 100 %",
                "1.5e3 to 2.6e7 at the lowest level, where its z falls to 2.8",
                "(two cells for `N` = 64, five for `N` = 16)",
                "significantly in all 28 cases",
                "ahead in all 19, significantly in 15",
                "the larger one in all 33, significantly in 27",
                "in the six others it was still closer in a significant majority of the sessions",
                "1.1 to 1.5 times as long",
            ),
        ),
        "changelog": (
            _flat("CHANGELOG.md", "### Added -- R39", "### Added -- R38"),
            (
                "twelve confirmed",
                "reversed at the highest level in six of eight base settings",
                "ten of the 80 differences are not significant",
                "between 0.553 `N` and 0.629 `N`",
                "classifies 35 and 36 of the 40 cells",
                "by 4 % to 14 % of the smaller candidate error",
                "is 2.8, not 2.9",
                "89 in total",
            ),
        ),
    }
    missing = {name: [q for q in phrases if q not in text] for name, (text, phrases) in quoted.items()}
    assert not any(missing.values()), missing
    stale = ("2.9 to 3.4e6", "0.012 `N`", "0.012 N", "eight of the 80")  # corrected after the second reading
    stale += ("cannot produce ratios", "does not explain ratios")  # withdrawn after the cross-family review (NR-01)
    for name, (text, _phrases) in quoted.items():
        assert not [s for s in stale if s in text], name
    for name in ("findings", "readme"):  # the restriction is stated where the reference is discussed
        assert "NR-01" in quoted[name][0], name
    readme = _flat("README.md")
    assert f"chain `r39` with {len(CONTROLS) - 1} fabricated broken histories" in readme
    assert "Mutants M85–M89." in readme and "findings N-69–N-74" in readme
