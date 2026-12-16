"""R40: the registered transfer test -- its verdicts, its settings, its provenance and its chain.

Independent lines of evidence about ``docs/HYBRID_TRANSFER_RESULTS.json``:

* every verdict follows from the per-cell figures by the registered rules, re-applied here with
  code that shares nothing with the runner or with the package's statistics: own Holm
  procedure, own exact sign-flip test (the two halves of the clusters enumerated separately and
  met in the middle), own Student t tail (numerical integration of the density), own pooling for
  the positive control;
* the blocks stored next to each verdict are those same figures, and every stored interval,
  ``z`` and p-value agrees with its standard error;
* the stored base settings are the twenty rows the protocol printed before the run and the ones
  the runner draws today, and their digest is the registered one;
* one cell of campaign S is recomputed in full from the current package with the registered
  streams (exact filter and all five filters), and the two filters with 32 components of one
  cell of campaign L (all 1000 sessions);
* the run happened at the registration commit itself on a clean tree, and the files hashed into
  the results are the files of that commit (from git);
* the ``r40`` chain passes the fail-closed verifier, and every way of breaking the chain that is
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
import platform
import shutil
import subprocess
import sys
from bisect import bisect_left, bisect_right
from dataclasses import replace
from math import erfc, exp, fsum, inf, lgamma, nextafter, pi, sqrt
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
PROTOCOL = "docs/HYBRID_TRANSFER_PROTOCOL.md"
RESULTS = "docs/HYBRID_TRANSFER_RESULTS.json"
RUNNER = "scripts/hybrid_transfer.py"
REGISTRATION = "73b049b20c3bca82b3a554c40a94166431a73233"
RESULTS_COMMIT = "7a0dbc3ff225683f6a520196b0246c7b505398f7"
REGISTERED_HASHES = {
    "sha256_protocol": PROTOCOL,
    "sha256_runner": RUNNER,
    "sha256_r38_runner": "scripts/hybrid_blind.py",
    "sha256_r39_runner": "scripts/hybrid_ladder.py",
    "sha256_hybrid": "src/atomic_information_lab/hybrid.py",
    "sha256_paired": "src/atomic_information_lab/paired.py",
}
BASE_SEED = 4020261215
DIGEST = "8fb67352be32bfac4e3eb47ec5fb783d878f7cb5e1eb7f96de557e766f91ee7a"
IDS = [f"H{i}" for i in range(42, 48)]
BASES = tuple(range(20))
INSIDE = tuple(range(10))
LEVELS = (0.35, 0.7, 1.4, 2.8, 5.6, 11.2)
SESSIONS = {"L": 1000, "S": 500}
FILTERS = ("discrete-32", "optimal-32", "optimal-128", "discrete-128", "optimal-512")
PAIRS = {
    "32": ("optimal-128", "discrete-32"),
    "128": ("optimal-512", "discrete-128"),
    "eq32": ("optimal-32", "discrete-32"),
    "eq128": ("optimal-128", "discrete-128"),
}
RULE = {"32": 32, "128": 128}  # pair -> N of its discrete filter
EQUAL = ("eq32", "eq128")
CLUSTER_TESTS = {"H42": ("ahead", 1), "H43": ("behind", -1), "H44": ("equal", 1), "H45": ("rule-over-baseline", 1)}
STATED = {"H42": 0.95, "H43": 0.80, "H44": 0.95, "H45": 0.85, "H46": 0.10, "H47": 0.85}
Z95 = 1.959963984540054
ACTIONS = {"f": "fast", "p": "precise", "r": "reference"}


def _stored():
    return json.loads((ROOT / RESULTS).read_text(encoding="utf-8"))


def _name(base, level):
    return f"s{base:02d}/x{LEVELS[level]:g}"


def _grid(cells):
    return {(c["base"], c["level"]): c for c in cells}


# ------------------------------------------------------------------ the rules, written out again
def _holm(p_values, alpha):
    """Holm's step-down procedure (not imported from the package)."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    rejected = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        rejected[i] = True
    return rejected


def _two_sided(z):
    return erfc(abs(z) / sqrt(2.0))


def _cell_z(test):
    """``z`` of a paired test: difference over standard error, 0 without spread (protocol)."""
    return test["difference"] / test["std_error"] if test["std_error"] > 0.0 else 0.0


def _cell_p(test):
    if test["std_error"] > 0.0:
        return _two_sided(test["difference"] / test["std_error"])
    return 1.0 if test["difference"] == 0.0 else 0.0


def _sign_flip_p(values):
    """Exact two-sided sign-flip p-value, by meeting in the middle (not the package's enumeration).

    The sums of all sign patterns of the first half and of the second half are formed separately;
    for each sum ``a`` of the first half the sums ``b`` of the second half with ``|a + b|`` at
    least the observed absolute sum are counted by bisection. Sums within ``1e-12`` of the sum of
    absolute values count as reached (the registered tolerance for rounding).
    """
    k = len(values)
    tolerance = 1e-12 * fsum(abs(v) for v in values)
    target = abs(fsum(values)) - tolerance
    if target <= 0.0:
        return 1.0

    def sums(part):
        out = [0.0]
        for v in part:
            out = [s + v for s in out] + [s - v for s in out]
        return out

    left, right = sums(values[: k // 2]), sorted(sums(values[k // 2 :]))
    hits = 0
    for a in left:  # |a + b| >= target  <=>  b >= target - a  or  b <= -target - a (disjoint)
        hits += len(right) - bisect_left(right, target - a) + bisect_right(right, -target - a)
    return hits / 2**k


def _t_two_sided(t, df):
    """Two-sided tail of Student's t by Simpson's rule on ``x = |t| / s``, ``s`` in (0, 1]."""
    a = abs(t)
    if a == 0.0:
        return 1.0
    c = exp(lgamma((df + 1) / 2.0) - lgamma(df / 2.0)) / sqrt(df * pi)

    def g(s):
        if s == 0.0:
            return 0.0
        x = a / s
        return c * (1.0 + x * x / df) ** (-(df + 1) / 2.0) * a / (s * s)

    n = 20000
    h = 1.0 / n
    total = g(0.0) + g(1.0)
    total += 4.0 * fsum(g((2 * i - 1) * h) for i in range(1, n // 2 + 1))
    total += 2.0 * fsum(g(2 * i * h) for i in range(1, n // 2))
    return 2.0 * total * h / 3.0


def _t_stat(values):
    k = len(values)
    mean = fsum(values) / k
    sd = sqrt(fsum((v - mean) ** 2 for v in values) / (k - 1))
    return mean / (sd / sqrt(k)), k - 1


def _rank_correlation(xs, ys):
    """Spearman's coefficient as the Pearson correlation of average ranks (own ranking)."""

    def ranks(values):
        return [sum(w < v for w in values) + (sum(w == v for w in values) + 1) / 2.0 for v in values]

    rx, ry = ranks(xs), ranks(ys)
    mx, my = fsum(rx) / len(rx), fsum(ry) / len(ry)
    cov = fsum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    return cov / sqrt(fsum((a - mx) ** 2 for a in rx) * fsum((b - my) ** 2 for b in ry))


def _pool(tests):
    """Mean of the cell means, its standard error from the cell standard errors, z and p."""
    k = len(tests)
    mean = fsum(t["mean"] for t in tests) / k
    se = sqrt(fsum(t["std_error"] ** 2 for t in tests)) / k
    z = mean / se if se > 0.0 else 0.0
    return mean, se, z, _two_sided(z)


def _rule(ess, n):
    """+1: discrete-N predicted ahead (``E_N < 9 N / 16``); -1 otherwise."""
    return 1 if ess < 9 * n / 16 else -1


def _baseline(noise_factor, n):
    """+1 iff ``noise factor < sqrt(N / 8)``."""
    return 1 if noise_factor < sqrt(n / 8) else -1


def _table(r):
    """Per cell and pair: ``z`` and the Holm-decided side; per cell and N: rule, baseline, zone."""
    grid = _grid(r["campaigns"]["L"]["cells"])
    keys = sorted(grid)
    table = {k: {} for k in keys}
    for pair in PAIRS:
        tests = [grid[k]["pairs"][pair]["brier"] for k in keys]
        rejected = _holm([_cell_p(t) for t in tests], 0.05)
        for k, t, rej in zip(keys, tests, rejected, strict=True):
            table[k][f"z_{pair}"] = _cell_z(t)
            table[k][f"decided_{pair}"] = (1 if t["difference"] > 0.0 else -1) if rej else 0
    for k in keys:
        for n in RULE.values():
            ess = grid[k]["cells"][f"discrete-{n}"]["ess"]
            table[k][f"ess_{n}"] = ess
            table[k][f"rule_{n}"] = _rule(ess, n)
            table[k][f"baseline_{n}"] = _baseline(LEVELS[k[1]], n)
            table[k][f"safe_{n}"] = ess <= n / 4
    return table


def _clusters(table):
    out = {}
    for b in BASES:
        rows = [table[b, lv] for lv in range(len(LEVELS))]
        v = {}
        for side, label in ((1, "ahead"), (-1, "behind")):
            zs = [row[f"z_{pair}"] for row in rows for pair, n in RULE.items() if row[f"rule_{n}"] == side]
            v[label] = fsum(zs) / len(zs) if zs else None
            for pair, n in RULE.items():
                one = [row[f"z_{pair}"] for row in rows if row[f"rule_{n}"] == side]
                v[f"{label}-{n}"] = fsum(one) / len(one) if one else None
        eq = [row[f"z_{pair}"] for row in rows for pair in EQUAL]
        v["equal"] = fsum(eq) / len(eq)
        terms = [
            (row[f"rule_{n}"] - row[f"baseline_{n}"]) / 2 * row[f"z_{pair}"] for row in rows for pair, n in RULE.items()
        ]
        disagree = any(row[f"rule_{n}"] != row[f"baseline_{n}"] for row in rows for n in RULE.values())
        v["rule-over-baseline"] = fsum(terms) / len(terms) if disagree else None
        out[b] = v
    return out


def _accuracy(rows, n, pair):
    decided = [row for row in rows if row[f"decided_{pair}"] != 0]
    shares, counts = [], {}
    for side, label in ((1, "ahead"), (-1, "behind")):
        group = [row for row in decided if row[f"decided_{pair}"] == side]
        right = sum(row[f"rule_{n}"] == side for row in group)
        counts[label] = (len(group), right)
        shares.append(right / len(group) if group else None)
    balanced = None if None in shares else (shares[0] + shares[1]) / 2.0
    return len(decided), counts, balanced


def _control(r):
    cells = _grid(r["campaigns"]["S"]["cells"])
    tests = {}
    for pair in PAIRS:
        for b in BASES:
            tests[f"s{b:02d}/{pair}"] = _pool([cells[b, lv][pair]["y_minus_t"] for lv in range(len(LEVELS))])
        tests[f"all/{pair}"] = _pool([c[pair]["y_minus_t"] for c in cells.values()])
    names = list(tests)
    rejected = _holm([tests[n][3] for n in names], 0.01)
    return tests, dict(zip(names, rejected, strict=True))


def _figures(r):
    """The deciding figures and the verdict of every prediction, from the campaign figures alone."""
    table = _table(r)
    clusters = _clusters(table)
    out = {}
    flips = {}
    for hid, (key, _sign) in CLUSTER_TESTS.items():
        values = [clusters[b][key] for b in BASES if clusters[b][key] is not None]
        flips[hid] = (values, _sign_flip_p(values))
    rejected = _holm([p for _v, p in flips.values()], 0.05)
    for (hid, (values, p)), rej in zip(flips.items(), rejected, strict=True):
        total = fsum(values)
        sign = (total > 0) - (total < 0)
        ok = rej and sign == CLUSTER_TESTS[hid][1] and len(values) >= 8
        out[hid] = (ok, {"clusters": len(values), "sum": total, "p_value": p, "holm_rejected": rej})
    rows = list(table.values())
    acc = {n: _accuracy(rows, n, pair) for pair, n in RULE.items()}
    ok = all(b is not None and b >= 0.9 and min(c["ahead"][0], c["behind"][0]) >= 3 for _d, c, b in acc.values())
    out["H46"] = (ok, acc)
    zone = [(k, n, pair) for k, row in table.items() for pair, n in RULE.items() if row[f"safe_{n}"]]
    behind = [(k, n) for k, n, pair in zone if table[k][f"decided_{pair}"] == -1]
    out["H47"] = (not behind and len(zone) >= 24, (len(zone), behind))
    tests, control_rejected = _control(r)
    return out, not any(control_rejected.values())


def _derive(r):
    figures, control_passed = _figures(r)
    verdicts = {k: "CONFIRMED" if ok else "REFUTED" for k, (ok, _f) in figures.items()}
    return verdicts if control_passed else dict.fromkeys(verdicts, "VOID"), verdicts


# ------------------------------------------------------------------ what the file holds
def test_results_carry_scope_setting_and_all_six_predictions():
    r = _stored()
    assert r["schema"] == "ail-hybrid-transfer-v1" and r["scope"] == PARTICLE_SCOPE
    assert r["status"].startswith("pre-registered") and "never run before" in r["status"]
    st, camp = r["setting"], r["campaigns"]
    assert st["base_seed"] == BASE_SEED and st["scale"] == 1.0 and st["sessions"] == SESSIONS
    assert st["levels"] == list(LEVELS) and st["readings"] == {"short": 12, "long": 100}
    assert st["filters"] == list(FILTERS) and st["pairs"] == {k: list(v) for k, v in PAIRS.items()}
    assert st["level"] == 0.05 and st["control_level"] == 0.01
    order = [(b, lv) for b in BASES for lv in range(len(LEVELS))]
    for key, sessions in SESSIONS.items():
        cells = camp[key]["cells"]
        assert [(c["base"], c["level"]) for c in cells] == order and len(cells) == 120
        assert [c["name"] for c in cells] == [_name(b, lv) for b, lv in order]
        assert [c["noise_factor"] for c in cells] == list(LEVELS) * 20
        assert {c["sessions"] for c in cells} == {sessions}
    for c in camp["L"]["cells"]:
        assert set(c["cells"]) == set(FILTERS) and set(c["pairs"]) == set(PAIRS)
        assert all(set(c["cells"][f]) == {"brier", "ess", "seconds_per_session"} for f in FILTERS)
    for c in camp["S"]["cells"]:
        assert set(c) == {"name", "base", "level", "noise_factor", "sessions", "exact_components", *PAIRS}
        assert all(set(c[pair]) == {"y", "t", "y_minus_t"} for pair in PAIRS)
    assert list(r["predictions"]) == IDS
    assert all(p["verdict"] in ("CONFIRMED", "REFUTED", "VOID") for p in r["predictions"].values())
    assert list(r["clusters"]) == [f"s{b:02d}" for b in BASES] and len(r["diagnostic"]) == 120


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
    values = [v for key in ("campaigns", "predictions", "diagnostic", "clusters", "control") for v in _numbers(r[key])]
    assert len(values) >= 10000 and all(v == v and abs(v) != inf for v in values)
    text = (ROOT / RESULTS).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text


def test_effective_numbers_of_components_lie_in_their_range():
    for c in _stored()["campaigns"]["L"]["cells"]:
        for f in FILTERS:
            kind, n = f.split("-")
            limit = 2 * int(n) if kind == "discrete" else int(n)
            assert 1.0 <= c["cells"][f]["ess"] <= limit, (c["name"], f)


# ------------------------------------------------------------------ rules re-applied to the campaign figures
def test_every_verdict_follows_from_the_campaign_figures_by_the_registered_rules():
    r = _stored()
    verdicts, without_control = _derive(r)
    assert verdicts == {k: v["verdict"] for k, v in r["predictions"].items()}
    for hid, p in r["predictions"].items():
        assert p.get("verdict_without_control", p["verdict"]) == without_control[hid]


def test_the_positive_control_is_the_campaign_s_figures():
    r = _stored()
    tests, rejected = _control(r)
    gate = r["control"]
    assert gate["level"] == 0.01 and len(gate["tests"]) == 84 and set(gate["tests"]) == set(tests)
    for name, (mean, se, z, p) in tests.items():
        block = gate["tests"][name]
        assert (block["mean"], block["std_error"], block["z"]) == pytest.approx((mean, se, z), rel=1e-12, abs=1e-15)
        assert block["p_value"] == pytest.approx(p, rel=1e-9, abs=1e-300)
        assert block["holm_rejected"] == rejected[name]
    assert gate["pass"] == (not any(rejected.values()))
    assert gate["largest_abs_z"] == pytest.approx(max(abs(t[2]) for t in tests.values()), rel=1e-12)


def test_blocks_next_to_the_verdicts_are_the_campaign_figures():
    r = _stored()
    p = r["predictions"]
    figures, _passed = _figures(r)
    table = _table(r)
    clusters = _clusters(table)

    for hid, (key, sign) in CLUSTER_TESTS.items():
        block, own = p[hid], figures[hid][1]
        assert block["cluster_value"] == key and block["predicted_sign"] == sign and block["required_clusters"] == 8
        assert block["clusters"] == own["clusters"] and block["holm_rejected"] == own["holm_rejected"]
        assert block["sum"] == pytest.approx(own["sum"], rel=1e-12, abs=1e-12)
        assert block["p_value"] == own["p_value"]  # an exact count over 2**k patterns
        values = [clusters[b][key] for b in BASES if clusters[b][key] is not None]
        t, df = _t_stat(values)
        assert block["t_test"]["df"] == df and block["t_test"]["t"] == pytest.approx(t, rel=1e-12)
        assert block["t_test"]["p_value"] == pytest.approx(_t_two_sided(t, df), rel=1e-6, abs=1e-14)
    t_rejected = _holm([p[h]["t_test"]["p_value"] for h in CLUSTER_TESTS], 0.05)
    assert [p[h]["t_test_holm_rejected"] for h in CLUSTER_TESTS] == t_rejected

    for n in RULE.values():
        decided, counts, balanced = figures["H46"][1][n]
        block = p["H46"]["accuracy"][str(n)]
        assert (block["decided"], block["undecided"]) == (decided, 120 - decided)
        for label in ("ahead", "behind"):
            assert (block[f"decided_{label}"], block[f"right_{label}"]) == counts[label]
        assert (block["balanced_accuracy"] is None and balanced is None) or block["balanced_accuracy"] == pytest.approx(
            balanced, rel=1e-12
        )
    assert p["H46"]["required_balanced_accuracy"] == 0.9 and p["H46"]["required_decided_per_side"] == 3
    zone, behind = figures["H47"][1]
    assert (p["H47"]["zone"], p["H47"]["required_zone"]) == (zone, 24)
    assert p["H47"]["decided_behind_in_zone"] == [f"{_name(*k)}/N{n}" for k, n in behind]

    # the cluster values and the per-cell table printed for the reader are the same figures again
    for b in BASES:
        stored = r["clusters"][f"s{b:02d}"]
        for key, value in clusters[b].items():
            assert (stored[key] is None and value is None) or stored[key] == pytest.approx(value, rel=1e-12, abs=1e-12)
    for k, row in table.items():
        stored = r["diagnostic"][_name(*k)]
        assert (stored["base"], stored["level"], stored["noise_factor"]) == (k[0], k[1], LEVELS[k[1]])
        for key, value in row.items():
            assert stored[key] == pytest.approx(value, rel=1e-12, abs=1e-15), (k, key)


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


def test_stored_intervals_z_and_p_values_are_consistent_with_their_standard_errors():
    r = _stored()
    paired = list(_blocks(r["campaigns"]["L"], {"difference", "std_error", "low", "high", "p_value", "z"}))
    assert len(paired) == 120 * len(PAIRS)
    for b in paired:
        assert b["low"] == pytest.approx(b["difference"] - Z95 * b["std_error"], abs=1e-12)
        assert b["high"] == pytest.approx(b["difference"] + Z95 * b["std_error"], abs=1e-12)
        assert b["z"] == pytest.approx(_cell_z(b), rel=1e-12)
        assert b["p_value"] == pytest.approx(_cell_p(b), rel=1e-9, abs=1e-300)
    for c in r["campaigns"]["L"]["cells"]:
        for pair, (sampled, discrete) in PAIRS.items():
            assert c["pairs"][pair]["brier"]["difference"] == pytest.approx(
                c["cells"][sampled]["brier"] - c["cells"][discrete]["brier"], rel=1e-6, abs=1e-15
            )
    means = list(_blocks(r["campaigns"]["S"], {"mean", "std_error", "z"}))
    assert len(means) == 120 * len(PAIRS) * 3
    for b in means:
        assert b["z"] == pytest.approx(b["mean"] / b["std_error"] if b["std_error"] > 0 else 0.0, rel=1e-12)
    for c in r["campaigns"]["S"]["cells"]:
        for pair in PAIRS:
            y, t, d = (c[pair][key]["mean"] for key in ("y", "t", "y_minus_t"))
            assert d == pytest.approx(y - t, rel=1e-9, abs=1e-15)


def test_described_figures_are_the_campaign_figures():
    r = _stored()
    rep, table = r["reported"], _table(r)
    clusters = _clusters(table)
    rows = list(table.values())
    for pair, n in RULE.items():
        assert rep["rank_correlation"][str(n)] == pytest.approx(
            _rank_correlation([row[f"ess_{n}"] / n for row in rows], [row[f"z_{pair}"] for row in rows]), abs=1e-12
        )
        for name, group in (("all", BASES), ("inside", INSIDE), ("outside", tuple(range(10, 20)))):
            rs = [table[b, lv] for b in group for lv in range(len(LEVELS))]
            block = rep["rule"][f"{n}/{name}"]
            assert block["cells"] == len(rs)
            assert block["point_side_right"] == sum((row[f"z_{pair}"] > 0) == (row[f"rule_{n}"] == 1) for row in rs)
            decided, counts, balanced = _accuracy(rs, n, pair)
            assert block["decided"] == decided and (block["decided_ahead"], block["right_ahead"]) == counts["ahead"]
            assert (block["decided_behind"], block["right_behind"]) == counts["behind"]
            base = rep["baseline"][f"{n}/{name}"]
            assert base["point_side_right"] == sum((row[f"z_{pair}"] > 0) == (row[f"baseline_{n}"] == 1) for row in rs)
        limit = 9 * n / 16
        assert rep["near_threshold"][str(n)] == sorted(
            _name(*k) for k, row in table.items() if abs(row[f"ess_{n}"] - limit) <= 0.05 * limit
        )
    signs = {"ahead": 1, "behind": -1, "equal": 1, "rule-over-baseline": 1}
    for key in ("ahead-32", "behind-32", "ahead-128", "behind-128"):
        values = [clusters[b][key] for b in BASES if clusters[b][key] is not None]
        block = rep["cluster_tests"][key]
        assert block["clusters"] == len(values) and block["p_value"] == _sign_flip_p(values)
        assert block["predicted_sign"] == signs[key.split("-")[0]]
    for name, group in (("inside", INSIDE), ("outside", tuple(range(10, 20)))):
        for key, sign in signs.items():
            values = [clusters[b][key] for b in group if clusters[b][key] is not None]
            block = rep["cluster_tests"][f"{key}/{name}"]
            assert block["clusters"] == len(values) and block["predicted_sign"] == sign
            assert block["p_value"] == (_sign_flip_p(values) if values else 1.0)
    cells = r["campaigns"]["L"]["cells"]
    for f in FILTERS:
        own = fsum(c["cells"][f]["seconds_per_session"] for c in cells) / len(cells)
        assert rep["seconds_per_session"][f] == pytest.approx(own, rel=1e-12)


# ------------------------------------------------------------------ the settings
def _protocol_bases():
    """The twenty rows of the table of drawn base settings in the frozen part of the protocol."""
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    frozen = text[: text.index("\n## Deviations")]
    out = []
    for line in frozen.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 12 and cells[0].isdigit():
            out.append(
                {
                    "index": int(cells[0]),
                    "stratum": cells[1],
                    "anchored": {"yes": True, "no": False}[cells[2]],
                    "k01": float(cells[3]),
                    "k10": float(cells[4]),
                    "prior_one": float(cells[5]),
                    "bias_prior_var": float(cells[6]),
                    "bias_drift_var": float(cells[7]),
                    "bias_ar": float(cells[8]),
                    "outside": int(cells[9]),
                    "short_plan": [ACTIONS[c] for c in cells[10].split()],
                    "long_cycle": [ACTIONS[c] for c in cells[11].split()],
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
    printed = _protocol_bases()
    assert [b["index"] for b in bases] == list(BASES) == [b["index"] for b in printed]
    for b, row in zip(bases, printed, strict=True):
        assert (b["stratum"], b["anchored"]) == (row["stratum"], row["anchored"])
        for key in ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar"):
            assert b[key] == row[key], (b["index"], key)  # drawn values are rounded to four digits
        assert (b["short_plan"], b["long_cycle"]) == (row["short_plan"], row["long_cycle"])
    design = {"levels": st["levels"], "bases": bases}
    digest = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == st["design_digest"] == DIGEST
    assert f"| design digest | {DIGEST} |" in (ROOT / PROTOCOL).read_text(encoding="utf-8")
    assert [b["stratum"] for b in bases] == ["inside"] * 10 + ["outside"] * 10
    assert [b["anchored"] for b in bases] == [i % 2 == 0 for i in BASES]
    runner = _load_script("hybrid_transfer")
    for b, row in zip(bases, printed, strict=True):
        assert ("reference" in b["short_plan"]) == ("reference" in b["long_cycle"]) == b["anchored"]
        assert len(b["short_plan"]) == 12 and len(b["long_cycle"]) == 5
        targets = [sum(a != "reference" for a in b[key]) for key in ("short_plan", "long_cycle")]
        assert targets[0] >= 6 and targets[1] >= 2
        assert runner.outside_count(b) == row["outside"]
        assert (row["outside"] == 0) == (b["stratum"] == "inside") and (b["stratum"] == "inside" or row["outside"] >= 2)
        assert "noise_factor" not in b
    assert runner.draw_bases(BASE_SEED) == bases and runner.BASE_SEED == BASE_SEED


# ------------------------------------------------------------------ reproduction from the current code
def _model(base, level):
    actions = tuple(replace(a, noise_var=a.noise_var * LEVELS[level]) for a in DEFAULT_HYBRID_MODEL.actions)
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    return HybridModel(**{name: base[name] for name in names}, actions=actions)


S_CELL = (13, 5)  # base setting 13 (outside, no reference readings) at the highest level
L_CELL = (6, 2)  # base setting 6 (inside, reference readings) at the middle level


def test_campaign_s_cell_reproduces_from_the_current_code():
    """All 500 registered sessions of one cell of campaign S: the exact filter and all five filters.

    Written from the streams the protocol declares (``(seed, 2, base, level, i)`` for sessions and
    ``(seed, 2, base, level, 1000 + k, i)`` for filter ``k``), not by calling the runner. Guards
    the stored figures of the positive control against any later change of the package.
    """
    r = _stored()
    index, level = S_CELL
    base = r["setting"]["bases"][index]
    stored = _grid(r["campaigns"]["S"]["cells"])[index, level]
    model, plan = _model(base, level), tuple(base["short_plan"])
    kinds = [(f.split("-")[0], int(f.split("-")[1])) for f in FILTERS]
    y = {pair: [] for pair in PAIRS}
    t = {pair: [] for pair in PAIRS}
    components = []
    for i in range(stored["sessions"]):
        s = simulate_session(model, plan, stream_seed(BASE_SEED, 2, index, level, i))
        exact = exact_filter(model, plan, s.readings)
        components.append(exact.components[-1])
        current = {}
        for k, (kind, n) in enumerate(kinds):
            seed = stream_seed(BASE_SEED, 2, index, level, 1000 + k, i)
            current[f"{kind}-{n}"] = particle_filter(model, plan, s.readings, particles=n, kind=kind, seed=seed).current
        for pair, (a, b) in PAIRS.items():
            for out, truth in ((y, s.states), (t, exact.current)):
                diffs = [(p - x) ** 2 - (q - x) ** 2 for p, q, x in zip(current[a], current[b], truth, strict=True)]
                out[pair].append(fsum(diffs) / len(diffs))
    n = len(components)
    assert fsum(components) / n == pytest.approx(stored["exact_components"], rel=1e-12)
    for pair in PAIRS:
        assert fsum(y[pair]) / n == pytest.approx(stored[pair]["y"]["mean"], rel=1e-9, abs=1e-15)
        assert fsum(t[pair]) / n == pytest.approx(stored[pair]["t"]["mean"], rel=1e-9, abs=1e-15)


# The registered run was on Linux with glibc. There the recomputation below agrees to 1e-9. On other
# platforms the readings can differ in their last bit (they are drawn by ``NormalDist.inv_cdf``, whose C
# implementation calls the platform's ``log``), and the discrete filter merges successors whose offset
# means are equal as floats: components that differ only in readings long past are a few ulps apart,
# and whether they merge then depends on rounding (``test_the_discrete_filter_merges_by_float_...``).
# A different merge changes the random truncation that follows, so a session continues as under
# another draw. On those platforms the cell is reproduced in distribution: within one standard error
# of its mean.
EXACT_PLATFORM = sys.platform == "linux" and platform.libc_ver()[0] == "glibc"


def _agrees(values, stored, exact, rel=1e-9):
    n = len(values)
    mean = fsum(values) / n
    if exact:
        return mean == pytest.approx(stored, rel=rel)
    se = sqrt(fsum((x - mean) ** 2 for x in values) / (n - 1) / n)
    return abs(mean - stored) <= se


def test_campaign_l_filters_with_32_components_reproduce_from_the_current_code():
    """All 1000 registered sessions of one cell of campaign L for ``discrete-32`` and ``optimal-32``
    (filters 0 and 1: streams ``(seed, 1, base, level, 1000 + k, i)``) and their pair ``eq32``;
    exact on the platform of the run, in distribution elsewhere (see ``EXACT_PLATFORM``).
    The three larger filters are not recomputed here (minutes)."""
    r = _stored()
    index, level = L_CELL
    base = r["setting"]["bases"][index]
    stored = _grid(r["campaigns"]["L"]["cells"])[index, level]
    model, plan = _model(base, level), tuple(base["long_cycle"]) * 20
    assert len(plan) == 100
    brier, ess = {"discrete": [], "optimal": []}, {"discrete": [], "optimal": []}
    for i in range(stored["sessions"]):
        s = simulate_session(model, plan, stream_seed(BASE_SEED, 1, index, level, i))
        for k, kind in enumerate(("discrete", "optimal")):
            seed = stream_seed(BASE_SEED, 1, index, level, 1000 + k, i)
            f = particle_filter(model, plan, s.readings, particles=32, kind=kind, seed=seed)
            brier[kind].append(fsum((q - x) ** 2 for q, x in zip(f.current, s.states, strict=True)) / len(plan))
            ess[kind].append(fsum(f.ess) / len(f.ess))
    n = stored["sessions"]
    for kind in ("discrete", "optimal"):
        cell = stored["cells"][f"{kind}-32"]
        assert _agrees(brier[kind], cell["brier"], EXACT_PLATFORM), kind
        assert _agrees(ess[kind], cell["ess"], EXACT_PLATFORM), kind
    d = [a - b for a, b in zip(brier["optimal"], brier["discrete"], strict=True)]
    pair = stored["pairs"]["eq32"]["brier"]
    assert _agrees(d, pair["difference"], EXACT_PLATFORM, rel=1e-6)
    if EXACT_PLATFORM:
        mean = fsum(d) / n
        se = sqrt(fsum((x - mean) ** 2 for x in d) / (n - 1) / n)
        assert pair["std_error"] == pytest.approx(se, rel=1e-6)


def test_the_discrete_filter_merges_by_float_equality_so_its_path_depends_on_the_last_bit():
    """Why the cell above is exact only on one platform. One ulp more in every reading leaves every
    weight within rounding, but it changes which successors are equal as floats and so which merge;
    the truncation that follows then differs, and so does the session. In session 90 of the cell,
    successors whose parents' offset means are one ulp apart merge at reading 51 (counted from 0), while three pairs of
    successors one or two ulps apart stay separate; the gap between two paths shrinks by
    ``bias_ar * (1 - gain)`` (0.43 here) per target reading. The sampled filters do not merge, and the
    same nudge leaves their path unchanged."""
    r = _stored()
    index, level = L_CELL
    base = r["setting"]["bases"][index]
    model, plan = _model(base, level), tuple(base["long_cycle"]) * 20
    changed = {"discrete": 0, "optimal": 0}
    for i in range(10):
        s = simulate_session(model, plan, stream_seed(BASE_SEED, 1, index, level, i))
        nudged = [nextafter(y, inf) for y in s.readings]
        for k, kind in enumerate(changed):
            seed = stream_seed(BASE_SEED, 1, index, level, 1000 + k, i)
            a = particle_filter(model, plan, s.readings, particles=32, kind=kind, seed=seed).current
            b = particle_filter(model, plan, nudged, particles=32, kind=kind, seed=seed).current
            changed[kind] += max(abs(x - y) for x, y in zip(a, b, strict=True)) > 1e-9
    assert changed["discrete"] >= 5 and changed["optimal"] == 0


# ------------------------------------------------------------------ registration chain (from git)
def _git(*args, repo=ROOT, check=False):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=check)


def _git_has(rev):
    if shutil.which("git") is None:
        return False
    return _git("cat-file", "-e", f"{rev}^{{commit}}").returncode == 0


needs_history = pytest.mark.skipif(
    not _git_has(REGISTRATION), reason="needs git history with the R40 registration (CI: fetch-depth 0)"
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
def test_verifier_passes_the_r40_chain():
    vp = _load_verifier()
    assert list(vp.CHAINS)[-1] == "r40"
    rep = vp.verify_chain(ROOT, "r40")
    assert rep["all_pass"], {k: v["pass"] for k, v in rep["checks"].items()}
    assert rep["registration_commit"] == REGISTRATION and not rep["not_checked"]
    c4 = rep["checks"]["C4_registered_code_unchanged_at_run"]
    assert set(c4["registered_files"]) == {
        "CHANGELOG.md",
        PROTOCOL,
        RUNNER,
        "docs/HYBRID_TRANSFER_EXPLORATION.json",
        "tests/test_r40_runner.py",
    }
    # the results commit is the registration commit plus the results file: no other file differs,
    # so the modules the registration did not touch (``hybrid.py``, ``paired.py``, the runners of
    # R38 and R39 it imports) are covered as well
    assert not c4["registered_files_changed"] and not c4["other_files_changed_before_results"]
    assert rep["checks"]["C2_results_added_in_a_descendant"]["results_commit"] == RESULTS_COMMIT
    c5 = rep["checks"]["C5_setting_matches_protocol"]
    assert c5["protocol"] == {
        "base_seed": BASE_SEED,
        "bases": 20,
        "inside": 10,
        "anchored": 10,
        "levels": list(LEVELS),
        "sessions_l": 1000,
        "sessions_s": 500,
        "readings_short": 12,
        "readings_long": 100,
        "design_digest": DIGEST,
    }
    assert c5["results"]["recomputed_digest"] == DIGEST
    assert vp.main(["--chain", "r40"]) == 0


def _frozen_protocol():
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")] + "\n## Deviations\n\n(none yet)\n"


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


def _redigest(r):
    design = {"levels": r["setting"]["levels"], "bases": r["setting"]["bases"]}
    r["setting"]["design_digest"] = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _other_base_with_its_digest(r):
    r["setting"]["bases"][3]["k01"] = 0.05
    _redigest(r)


def _other_levels_with_their_digest(r):
    r["setting"]["levels"][5] = 22.4
    _redigest(r)


def _strata_swapped_with_their_digest(r):
    bases = r["setting"]["bases"]
    bases[9]["stratum"], bases[10]["stratum"] = "outside", "inside"
    _redigest(r)


def _shorter_cycle_with_its_digest(r):
    r["setting"]["bases"][7]["long_cycle"].pop()
    _redigest(r)


EDITS = {
    "other_seed": lambda r: r["setting"].update(base_seed=900040),
    "scaled_run": lambda r: r["setting"].update(scale=0.25),
    "fewer_sessions_in_one_cell": lambda r: r["campaigns"]["L"]["cells"][17].update(sessions=125),
    "fewer_short_sessions_in_one_cell": lambda r: r["campaigns"]["S"]["cells"][5].update(sessions=250),
    "cell_dropped_from_campaign": lambda r: r["campaigns"]["L"]["cells"].pop(),
    "cell_run_twice": lambda r: r["campaigns"]["S"]["cells"].append(r["campaigns"]["S"]["cells"][0]),
    "cell_at_another_noise": lambda r: r["campaigns"]["L"]["cells"][7].update(noise_factor=3.0),
    "other_base": lambda r: r["setting"]["bases"][3].update(k01=0.05),
    "other_base_with_its_digest": _other_base_with_its_digest,
    "other_levels_with_their_digest": _other_levels_with_their_digest,
    "base_moved_between_groups": lambda r: r["setting"]["bases"][5].update(anchored=True),
    "base_moved_between_strata": lambda r: r["setting"]["bases"][4].update(stratum="outside"),
    "strata_swapped_with_their_digest": _strata_swapped_with_their_digest,
    "shorter_cycle_with_its_digest": _shorter_cycle_with_its_digest,
    "longer_short_plan": lambda r: r["setting"]["bases"][2]["short_plan"].append("fast"),
    "other_long_plan": lambda r: r["setting"]["readings"].update(long=120),
    "campaign_missing": lambda r: r["campaigns"].pop("S"),
    "prediction_missing": lambda r: r["predictions"].pop("H44"),
    "prediction_added": lambda r: r["predictions"].update(H48={"verdict": "CONFIRMED"}),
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
def test_r40_chain_negative_controls(tmp_path, broken):
    """A fabricated history with one defect each: the verifier must fail, and at the expected check."""
    vp = _load_verifier()
    proto = _frozen_protocol()
    res = _stored()
    good = json.dumps(res)
    P, R, S, M = PROTOCOL, RESULTS, RUNNER, "src/atomic_information_lab/paired.py"
    first = {P: proto, S: "x = 1\n", M: "y = 1\n"}
    outcome = {P: proto + "\n## Outcome\n\nok\n"}
    if broken in EDITS:
        edited = copy.deepcopy(res)
        EDITS[broken](edited)
        assert edited != res
        steps = [first, {R: json.dumps(edited)}, outcome]
    else:
        row = "| sessions campaign S, per cell | 500 |"
        rule = "at least eight base settings contribute"
        assert row in proto and rule in proto
        steps = {
            "none": [first, {R: good}, outcome],
            "results_with_protocol": [{**first, R: good}],
            "frozen_edit": [first, {R: good}, {P: proto.replace(rule, "at least seven base settings contribute", 1)}],
            "protocol_row_edit": [first, {R: good, P: proto.replace(row, row.replace("500", "50"))}],
            "runner_edit": [first, {R: good, S: "x = 2\n"}],
            "module_edit": [first, {M: "y = 2\n"}, {R: good}],
        }[broken]
    shas = _fabricate(tmp_path, steps)
    c = vp.CHAINS["r40"]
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
    assert r["control"]["pass"] is True
    assert {k: v["verdict"] for k, v in r["predictions"].items()} == VERDICTS
    assert not any("verdict_without_control" in v for v in r["predictions"].values())
    stated = _stated_probabilities()
    assert stated == STATED and {k: v["stated_probability"] for k, v in r["predictions"].items()} == stated
    expected = fsum(stated.values())
    brier = fsum((1.0 - v) ** 2 for v in stated.values()) / len(IDS)
    right = fsum(v * (1.0 - v) for v in stated.values()) / len(IDS)
    assert (expected, brier, right) == pytest.approx((4.5, 0.15, 0.1), abs=1e-12)
    assert (1.0 - stated["H46"]) ** 2 / len(IDS) == pytest.approx(0.135, abs=1e-12)  # "0.135 come from H46"
    assert r["forecast"] == pytest.approx(
        {"scored": 6, "confirmed": 6, "expected": expected, "brier": brier, "brier_if_exactly_right": right}
    )
    for path, start, end in (
        (PROTOCOL, "\n## Outcome", None),
        ("docs/FINDINGS.md", "\n## 14. R40", "\n## 15. Not checked"),
        ("README.md", "\n### The self-diagnosis rule on new ground", "\n## How it is verified"),
    ):
        text = _flat(path, start, end)
        assert "Brier score is 0.150" in text or "Brier score 0.150" in text, path
        assert "expected 4.5" in text or "expected the 4.5" in text or "expected 4.5 confirmations" in text, path
        assert "exactly right probabilities would expect 0.100" in text, path
    outcome = _flat(PROTOCOL, "\n## Outcome")
    for h in IDS:
        assert f"| {h} | CONFIRMED |" in outcome


def _sig(x, digits):
    """``x`` rounded to that many significant digits, once: what a document may print for it."""
    return float(f"{x:.{digits - 1}e}")


def test_results_support_the_statements_made_about_them():
    """The figures quoted in the outcome section of the protocol, in FINDINGS (N-75 to N-79) and in
    the README, recomputed here from the stored cell figures with the helpers above."""
    r = _stored()
    table = _table(r)
    clusters = _clusters(table)
    figures, passed = _figures(r)
    tests, _rejected = _control(r)
    keys = sorted(table)
    grid = _grid(r["campaigns"]["L"]["cells"])
    short = _grid(r["campaigns"]["S"]["cells"])
    protocol = _flat(PROTOCOL, "\n## Outcome")
    findings = _flat("docs/FINDINGS.md", "\n## 14. R40", "\n## 15. Not checked")
    readme = _flat("README.md", "\n### The self-diagnosis rule on new ground", "\n## How it is verified")

    def quoted(text, *phrases):
        for phrase in phrases:
            assert phrase in text, phrase

    # the control
    worst = max(tests, key=lambda n: abs(tests[n][2]))
    assert passed and worst == "s03/128" and round(tests[worst][2], 2) == 2.40 and round(tests[worst][3], 3) == 0.016
    pooled = [f"{tests[f'all/{p}'][2]:+.2f}".replace("-", "-") for p in PAIRS]
    assert pooled == ["+0.93", "-0.63", "+0.20", "+0.85"]
    quoted(protocol, "largest `|z|` is 2.40 (`s03/128`, p = 0.016)", "`z` = +0.93, -0.63, +0.20 and +0.85")
    quoted(findings, "largest `|z|` 2.40", "z = +0.93, −0.63, +0.20, +0.85")
    quoted(readme, "largest `|z|` 2.40")
    per_base = [tests[n][1] for n in tests if not n.startswith("all/")]
    assert len(per_base) == 80 and len(tests) == 84
    assert (_sig(min(per_base), 2), _sig(max(per_base), 2)) == (4.0e-5, 8.2e-4)
    quoted(findings, "80 per base setting and pair, with standard errors of 4.0e-5 to 8.2e-4, and 4 per pair")
    quoted(readme, "84 tests (80 per base setting and pair, 4 pooled)")

    # the four cluster tests
    p = r["predictions"]
    sums = {h: figures[h][1]["sum"] for h in CLUSTER_TESTS}
    assert [round(sums[h], 2) for h in CLUSTER_TESTS] == [56.06, -36.62, 136.29, 5.98]
    assert [figures[h][1]["clusters"] for h in CLUSTER_TESTS] == [20, 11, 20, 14]
    assert figures["H42"][1]["p_value"] == figures["H44"][1]["p_value"] == 2 / 2**20
    assert figures["H43"][1]["p_value"] == 6 / 2**11 and figures["H45"][1]["p_value"] == 264 / 2**14
    behind = {b: clusters[b]["behind"] for b in BASES if clusters[b]["behind"] is not None}
    assert [b for b, v in behind.items() if v > 0] == [1] and round(behind[1], 2) == 1.17
    delta = {b: clusters[b]["rule-over-baseline"] for b in BASES if clusters[b]["rule-over-baseline"] is not None}
    negative = {b: round(v, 2) for b, v in delta.items() if v < 0}
    assert negative == {5: -0.06, 15: -0.10, 16: -0.25, 19: -0.30}
    tt = {h: p[h]["t_test"] for h in CLUSTER_TESTS}
    assert [(round(tt[h]["t"], 2), tt[h]["df"]) for h in CLUSTER_TESTS] == [
        (11.34, 19),
        (-4.05, 10),
        (17.06, 19),
        (2.65, 13),
    ]
    assert [_sig(tt[h]["p_value"], 2) for h in CLUSTER_TESTS] == [6.7e-10, 0.0023, 5.6e-13, 0.020]
    quoted(
        protocol,
        "sum +56.06; sign-flip p = 2 / 2^20 = 1.9e-6; t = 11.3 (df 19), p = 6.7e-10",
        "ten negative (`s01`: +1.17); sum -36.62; p = 6 / 2^11 = 0.0029; t = -4.05 (df 10), p = 0.0023",
        "sum +136.29; p = 1.9e-6; t = 17.1 (df 19), p = 5.6e-13",
        "four negative (`s05` -0.06, `s15` -0.10, `s16` -0.25, `s19` -0.30); sum +5.98; p = 0.0161",
        "t = 2.65 (df 13), p = 0.020",
    )
    quoted(findings, "sum +56.1, p = 2 / 2^20", "sum −36.6, p = 0.0029", "sum +136.3", "sum +5.98, p = 0.0161")

    # H46 and H47
    acc = figures["H46"][1]
    assert acc[32] == (72, {"ahead": (54, 53), "behind": (18, 17)}, pytest.approx(26 / 27))
    assert acc[128] == (20, {"ahead": (17, 17), "behind": (3, 3)}, 1.0)
    assert round(acc[32][2], 3) == 0.963
    zone, behind_zone = figures["H47"][1]
    by_n = {n: sum(table[k][f"safe_{n}"] for k in keys) for n in RULE.values()}
    zone_z = {n: min(table[k][f"z_{pair}"] for k in keys if table[k][f"safe_{n}"]) for pair, n in RULE.items()}
    ahead_zone = sum(
        table[k][f"decided_{pair}"] == 1 for pair, n in RULE.items() for k in keys if table[k][f"safe_{n}"]
    )
    assert (zone, behind_zone, by_n, ahead_zone) == (148, [], {32: 63, 128: 85}, 64)
    assert (round(zone_z[32], 2), round(zone_z[128], 2)) == (0.31, -1.06)
    quoted(
        protocol,
        '72 of 120 cells decided, 54 "ahead" (53 as the rule says), 18 "behind" (17), balanced accuracy 0.963',
        '20 decided, 17 "ahead" (17), 3 "behind" (3), balanced accuracy 1.0',
        "148 of the 240 (cell, N) lie in the zone (63 for `N` = 32, 85 for `N` = 128)",
        "the smallest `z` in the zone is +0.31 (`N` = 32) and -1.06 (`N` = 128)",
    )

    # decided cells per level and pair
    def per_level(pair):
        out = []
        for lv in range(len(LEVELS)):
            sides = [table[b, lv][f"decided_{pair}"] for b in BASES]
            out.append(f"{sides.count(1)}/{sides.count(-1)}/{sides.count(0)}")
        return ", ".join(out)

    assert per_level("32") == "17/0/3, 15/0/5, 12/0/8, 7/1/12, 3/7/10, 0/10/10"
    assert per_level("128") == "4/0/16, 5/0/15, 6/0/14, 2/0/18, 0/0/20, 0/3/17"
    quoted(protocol, "pair `32` " + per_level("32"), "pair `128` " + per_level("128"))
    eq = {pair: [table[k][f"decided_{pair}"] for k in keys] for pair in EQUAL}
    assert [(v.count(1), v.count(-1), v.count(0)) for v in eq.values()] == [(111, 1, 8), (108, 0, 12)]
    odd = [k for k in keys if table[k]["decided_eq32"] == -1]
    assert odd == [(16, 5)] and round(table[16, 5]["z_eq32"], 2) == -2.86

    # the two exceptions and the thresholds on decided cells
    against = {
        n: [k for k in keys if table[k][f"decided_{pair}"] not in (0, table[k][f"rule_{n}"])]
        for pair, n in RULE.items()
    }
    assert against == {32: [(12, 3), (17, 5)], 128: []}
    for k, ratio, z in (((12, 3), 0.586, 4.18), ((17, 5), 0.428, -3.34)):
        assert round(table[k]["ess_32"] / 32, 3) == ratio and round(table[k]["z_32"], 2) == z
    assert abs(table[12, 3]["ess_32"] - 18.0) <= 0.05 * 18.0  # "within 5 % of the threshold"
    for pair, n in RULE.items():
        decided = [(table[k][f"ess_{n}"] / n, table[k][f"decided_{pair}"]) for k in keys if table[k][f"decided_{pair}"]]

        def right(c, decided=decided):
            return sum((e < c) == (d == 1) for e, d in decided)

        if n == 32:
            assert max(right(c / 1000) for c in range(1, 1000)) == 71
            assert [right(c / 1000) == 71 for c in (424, 425, 427, 428)] == [False, True, True, False]
            ahead = max(e for e, d in decided if d == 1 and e < 0.5)
            behind = min(e for e, d in decided if d == -1)
            assert (round(ahead, 4), round(behind, 4)) == (0.4247, 0.4277)
            assert (right(ahead), right(ahead + 1e-12), right(behind), right(behind + 1e-12)) == (70, 71, 71, 70)
            assert (right(0.5), right(9 / 16), right(0.6)) == (70, 70, 70)
        else:
            full = [c for c in range(1, 1000) if right(c / 1000) == 20]
            assert (min(full), max(full)) == (257, 653)

    # by stratum, point estimates, and the baseline among decided cells (post hoc)
    for pair, n in RULE.items():
        rows_in = [table[k] for k in keys if k[0] in INSIDE]
        rows_out = [table[k] for k in keys if k[0] not in INSIDE]
        got = [_accuracy(rows, n, pair)[:2] for rows in (rows_in, rows_out)]
        want = {
            32: [(36, {"ahead": (24, 24), "behind": (12, 12)}), (36, {"ahead": (30, 29), "behind": (6, 5)})],
            128: [(10, {"ahead": (9, 9), "behind": (1, 1)}), (10, {"ahead": (8, 8), "behind": (2, 2)})],
        }[n]
        assert got == want
        point = [
            sum((row[f"z_{pair}"] > 0) == (row[f"{w}_{n}"] == 1) for row in rows)
            for w in ("rule", "baseline")
            for rows in (list(table.values()), rows_in, rows_out)
        ]
        assert point == {32: [104, 53, 51, 95, 52, 43], 128: [108, 51, 57, 93, 46, 47]}[n]
        dec = [row for row in table.values() if row[f"decided_{pair}"]]
        base = [
            (
                sum(row[f"baseline_{n}"] == s for row in dec if row[f"decided_{pair}"] == s),
                sum(row[f"decided_{pair}"] == s for row in dec),
            )
            for s in (1, -1)
        ]
        assert base == {32: [(44, 54), (18, 18)], 128: [(17, 17), (3, 3)]}[n]
        dis = [row for row in table.values() if row[f"rule_{n}"] != row[f"baseline_{n}"]]
        assert all(row[f"rule_{n}"] == 1 for row in dis)
        summary = (
            len(dis),
            sum(row[f"z_{pair}"] > 0 for row in dis),
            sum(row[f"decided_{pair}"] != 0 for row in dis),
            sum(row[f"decided_{pair}"] == 1 for row in dis),
        )
        assert summary == {32: (33, 21, 10, 9), 128: (25, 20, 0, 0)}[n]
    assert round((44 / 54 + 1.0) / 2, 3) == 0.907
    quoted(protocol, 'right in 44 of the 54 "ahead" and in 18 of the 18 "behind", balanced accuracy 0.907')
    quoted(findings, "0.907 (`N` = 32; 44 of 54 and 18 of 18; inside 0.896, outside 0.917")
    for text in (protocol, findings):
        quoted(text, "any threshold above 0.4247 `N` up to 0.4277 `N`, gets 71")
    by_stratum = {}
    for name, members in (("inside", INSIDE), ("outside", [b for b in BASES if b not in INSIDE])):
        dec = [table[k] for k in keys if k[0] in members and table[k]["decided_32"]]
        for who in ("baseline", "rule"):
            got = [
                (
                    sum(row[f"{who}_32"] == s for row in dec if row["decided_32"] == s),
                    sum(row["decided_32"] == s for row in dec),
                )
                for s in (1, -1)
            ]
            by_stratum[name, who] = (got, round((got[0][0] / got[0][1] + got[1][0] / got[1][1]) / 2, 3))
    assert by_stratum == {
        ("inside", "baseline"): ([(19, 24), (12, 12)], 0.896),
        ("inside", "rule"): ([(24, 24), (12, 12)], 1.0),
        ("outside", "baseline"): ([(25, 30), (6, 6)], 0.917),
        ("outside", "rule"): ([(29, 30), (5, 6)], 0.9),
    }
    quoted(
        protocol,
        "inside 19 of 24 and 12 of 12, 0.896; outside 25 of 30 and 6 of 6, 0.917, above the rule's 0.900 "
        "there, though by count 31 of 36 against the rule's 34 of 36",
    )
    own = {}
    for side in (1, -1):
        values = []
        for b in BASES:
            zs = [
                table[b, lv][f"z_{pair}"]
                for lv in range(len(LEVELS))
                for pair, n in RULE.items()
                if table[b, lv][f"baseline_{n}"] == side
            ]
            if zs:
                values.append(fsum(zs) / len(zs))
        own[side] = (len(values), sum(v > 0 for v in values), round(fsum(values), 2), _sign_flip_p(values))
    assert own[1][:3] == (20, 20, 66.97) and own[1][3] == pytest.approx(2 / 2**20)
    assert own[-1][:3] == (20, 9, -14.14) and round(own[-1][3], 2) == 0.27
    quoted(protocol, "(sum +66.97, p = 2 / 2^20)", "negative in only 11 of 20 (sum -14.14, p = 0.27)")
    quoted(findings, "sum +66.97", "negative in only 11 of 20 (sum −14.14, p = 0.27)")
    quoted(readme, "p = 0.27")

    # described cluster tests, rank correlations, near the threshold
    rep = r["reported"]["cluster_tests"]
    assert [round(rep[k]["sum"], 2) for k in ("behind-32", "behind-128")] == [-45.16, -13.82]
    assert [rep[k]["clusters"] for k in ("ahead-32", "behind-32", "ahead-128", "behind-128")] == [20, 11, 20, 9]
    strata = {
        f"{key}/{s}": (rep[f"{key}/{s}"]["clusters"], _sig(rep[f"{key}/{s}"]["p_value"], 2))
        for s in ("inside", "outside")
        for key in ("ahead", "behind", "equal", "rule-over-baseline")
    }
    assert strata == {
        "ahead/inside": (10, 0.002),
        "behind/inside": (8, 0.023),
        "equal/inside": (10, 0.002),
        "rule-over-baseline/inside": (6, 0.062),
        "ahead/outside": (10, 0.002),
        "behind/outside": (3, 0.25),
        "equal/outside": (10, 0.002),
        "rule-over-baseline/outside": (8, 0.2),
    }
    assert rep["rule-over-baseline/inside"]["p_value"] == 4 / 64  # printed as 0.063
    quoted(protocol, "rule over baseline 6, p = 0.063", "`behind` 3, p = 0.25", "rule over baseline 8, p = 0.20")
    rho = r["reported"]["rank_correlation"]
    assert (round(rho["32"], 3), round(rho["128"], 3)) == (-0.764, -0.615)
    assert (round(rho["32"], 2), round(rho["128"], 2)) == (-0.76, -0.61)
    quoted(protocol, "-0.764 (`N` = 32) and -0.615 (`N` = 128)")
    quoted(findings, "Spearman between `E_N / N` and `z`: −0.76 and −0.61")
    near = r["reported"]["near_threshold"]
    assert near == {
        "32": ["s04/x11.2", "s05/x2.8", "s07/x2.8", "s12/x2.8", "s16/x5.6"],
        "128": ["s00/x5.6", "s02/x2.8", "s07/x5.6"],
    }

    # run times and campaign S
    sec = r["reported"]["seconds_per_session"]
    assert [round(sec[f], 4) for f in FILTERS] == [0.0078, 0.0030, 0.0103, 0.0268, 0.0392]
    assert (round(sec["optimal-128"] / sec["discrete-32"], 2), round(sec["optimal-512"] / sec["discrete-128"], 2)) == (
        1.32,
        1.46,
    )
    assert round(sec["discrete-32"] / sec["optimal-32"], 1) == round(sec["discrete-128"] / sec["optimal-128"], 1) == 2.6
    ratios, counted = [], []
    for pair in PAIRS:
        rs = sorted(
            abs(c[pair]["y"]["z"]) / abs(c[pair]["t"]["z"]) for c in short.values() if abs(c[pair]["t"]["z"]) > 2
        )
        mid = len(rs) // 2
        ratios.append(round(rs[mid] if len(rs) % 2 else (rs[mid - 1] + rs[mid]) / 2, 3))
        counted.append(len(rs))
        assert all(c[pair]["t"]["mean"] > 0 for c in short.values())
    assert counted == [119, 120, 120, 119] and ratios == [0.085, 0.05, 0.173, 0.082]
    zt = [abs(c[pair]["t"]["z"]) for c in short.values() for pair in PAIRS]
    assert (round(min(zt), 1), round(max(zt))) == (1.9, 34)
    comps = [c["exact_components"] for c in short.values()]
    assert (min(comps), max(comps)) == (128.0, 8192.0)

    # sizes (post hoc)
    for pair, n, printed in (
        ("32", 32, ([6.0e-4, 5.5e-4, 4.8e-4, 1.1e-4, -7.5e-4, -1.75e-3], [1.25, 0.99, 0.71, 0.13, -0.71, -1.39])),
        ("128", 128, (None, [0.32, None, None, None, None, -0.12])),
        ("eq32", 32, (None, [4.65, None, None, None, None, 1.96])),
        ("eq128", 128, (None, [1.26, None, None, None, None, 0.76])),
    ):
        diff = [fsum(grid[b, lv]["pairs"][pair]["brier"]["difference"] for b in BASES) / 20 for lv in range(6)]
        rel = [
            100
            * fsum(grid[b, lv]["pairs"][pair]["brier"]["difference"] for b in BASES)
            / fsum(grid[b, lv]["cells"][f"discrete-{n}"]["brier"] for b in BASES)
            for lv in range(6)
        ]
        if printed[0] is not None:
            assert [_sig(d, 2 if abs(d) < 1e-3 else 3) for d in diff] == printed[0]
        assert [round(x, 2) for x, want in zip(rel, printed[1], strict=True) if want is not None] == [
            w for w in printed[1] if w is not None
        ]
        if pair != "32":
            assert max(rel) == rel[0] and min(rel) == rel[-1]
        if pair in RULE:
            assert max(abs(x) for x in rel) < {"32": 1.4, "128": 0.33}[pair]
    quoted(protocol, "+1.25 %, +0.99 %, +0.71 %, +0.13 %, -0.71 % and -1.39 %", "between +0.32 % and -0.12 %")
    quoted(protocol, "from +4.65 % to +1.96 % (`eq32`) and from +1.26 % to +0.76 % (`eq128`)")
    quoted(findings, "from +4.65 % to +1.96 % (`eq32`) and from +1.26 % to +0.76 % (`eq128`)")
    corrected = findings.split("**Second reading, of the texts")[0]  # the record of the correction quotes it
    for text in (protocol, corrected, readme):
        assert "a hundredth" not in text
        quoted(text, "1.4 %")
    quoted(readme, "at equal `N` 0.8 % to 4.7 %")

    # undecided cells, the pilot comparison, CPU
    assert [sum(table[k][f"decided_{pair}"] == 0 for k in keys) for pair in RULE] == [48, 100]
    exploration = json.loads((ROOT / "docs/HYBRID_TRANSFER_EXPLORATION.json").read_text(encoding="utf-8"))
    pilot = exploration["pilot"]["predictions"]["H46"]["accuracy"]
    assert (pilot["32"]["decided"], pilot["128"]["decided"]) == (17, 1)
    cpu = r["cpu_seconds_machine_dependent"]
    assert (round(cpu["L"] / 60), round(cpu["S"] / 60), round((cpu["L"] + cpu["S"]) / 60)) == (175, 18, 193)
    quoted(protocol, "193 CPU-minutes by the runner's count (L 175, S 18)")
    quoted(findings, "193 CPU-minutes", "17 (`N` = 32) and 1 (`N` = 128)", "72 and 20 were")
    assert len(LEVELS) == 6 and all(b == 2 * a for a, b in zip(LEVELS, LEVELS[1:], strict=False))
    quoted(readme, "six noise factors from 0.35 to 11.2 (five doublings)")
    broken = [name for name, check in CONTROLS.items() if check is not None]
    assert len(broken) == 24 and len(CONTROLS) == 25
    quoted(
        _flat("README.md", "* **Transfer test of the hybrid line**"),
        "the chain `r40` with 24 fabricated broken histories",
    )
