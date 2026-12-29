"""R42: runner of the campaign "merging against sampling" -- design, rules, control, plumbing.

No test in this file runs a filter on a registered base setting. Decision rules are checked on
fabricated aggregates, the pipeline on pilot settings with shortened plans.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from math import log2
from pathlib import Path

import pytest

from atomic_information_lab.hybrid import HybridModel, exact_filter, simulate_session

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_MERGE_PROTOCOL.md"
LEVELS = (0.35, 0.7, 1.4, 2.8, 5.6, 11.2)
IDS = ["H52", "H53", "H54", "H55", "H56", "H57", "H58"]


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hm = _load("hybrid_merge_campaign")
hb, hc, ht = hm.hb, hm.hc, hm.ht


def _frozen() -> str:
    text = PROTOCOL.read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")]


# ------------------------------------------------------------------------------------- the design
def test_seeds_and_base_settings_are_new():
    seeds = {hm.BASE_SEED, hm.PILOT_SEED}
    old = {hc.BASE_SEED, hc.PILOT_SEED, ht.BASE_SEED, ht.PILOT_SEED, hb.BASE_SEED, ht.hl.BASE_SEED}
    assert len(seeds) == 2 and seeds.isdisjoint(old)
    drawn = [hc.draw_bases(s) for s in (hm.BASE_SEED, hm.PILOT_SEED, hc.BASE_SEED, hc.PILOT_SEED)]
    values = [b["k01"] * b["k10"] * b["bias_drift_var"] for group in drawn for b in group]
    assert len(set(values)) == len(values) == 4 * 64
    assert hm.LEVELS == LEVELS


def test_protocol_and_runner_state_the_same_setting():
    verifier = _load("verify_preregistration")
    bases = hc.draw_bases(hm.BASE_SEED)
    assert verifier.r42_protocol_setting(PROTOCOL.read_text(encoding="utf-8")) == {
        "base_seed": hm.BASE_SEED,
        "bases": len(bases),
        "anchored": sum(b["anchored"] for b in bases),
        "levels": list(LEVELS),
        "sessions_p": hm.SESSIONS["P"],
        "sessions_l": hm.SESSIONS["L"],
        "sessions_g": hm.SESSIONS["G"],
        "sessions_x": hm.SESSIONS["X"],
        "readings_short": 12,
        "readings_long": 100,
        "reference_width": hm.REFERENCE_WIDTH,
        "design_digest": hc.design_digest(bases),
    }


def test_protocol_lists_the_drawn_base_settings():
    rows = re.findall(r"^\| (\d+) \| (yes|no) \| (.+) \|\r?$", _frozen(), re.M)
    assert len(rows) == 64
    keys = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    for (index, anchored, rest), b in zip(rows, hc.draw_bases(hm.BASE_SEED), strict=True):
        cells = [x.strip() for x in rest.split("|")]
        assert int(index) == b["index"] and (anchored == "yes") is b["anchored"]
        assert [float(x) for x in cells[:6]] == [b[k] for k in keys]
        assert cells[6:] == [" ".join(x[0] for x in b[plan]) for plan in ("short_plan", "long_cycle")]


def test_protocol_and_runner_state_the_same_rules():
    rows = re.findall(r"^\| (H\d+) \| (.+?) \| (.+?) \| ([^|]+) \|\r?$", _frozen(), re.M)
    assert [r[0] for r in rows] == IDS == sorted(hm.FORECAST)
    assert {r[0]: float(r[3]) for r in rows} == hm.FORECAST
    assert sum(len(t) for t in hm.SIGN_TESTS.values()) == 13
    assert (hm.LEVEL, hm.CONTROL_LEVEL, hm.TOLERANCE, hm.GAIN, hm.ORDER) == (0.05, 0.01, 1e-6, 5.0, (3.5, 4.5))
    k = hm.MIN_CLUSTERS  # the smallest count that can reach Holm's first limit
    assert 2 * 0.5**k <= 0.05 / 13 < 2 * 0.5 ** (k - 1)
    text = " ".join(_frozen().split())
    for phrase in ("at least 5", "3.5 and 4.5", "1e-6", "at least 10 base settings", "level 0.01"):
        assert phrase in text


@pytest.mark.parametrize(
    "share, zone",
    [(0.0, "low"), (0.374, "low"), (0.375, "band"), (0.562, "band"), (0.5625, "middle"), (0.75, "high"), (2.0, "high")],
)
def test_zones_at_their_edges(share, zone):
    assert hm.zone_of(share) == zone


# ------------------------------------------------------------------------- the textbook filter
def test_one_gaussian_filter_is_exact_until_components_meet_twice():
    m = HybridModel(k01=0.2, k10=0.1, prior_one=0.4, bias_ar=0.9)
    plan = ("fast", "precise", "reference", "fast")
    ys = simulate_session(m, plan, 3).readings
    one, exact = hm.one_gaussian_filter(m, plan, ys), exact_filter(m, plan, ys)
    for name in ("current", "initial", "log_likelihood"):
        got, want = one[name], getattr(exact, name)
        assert got[:2] == pytest.approx(want[:2], abs=1e-13)
        assert got[3] != pytest.approx(want[3], abs=1e-9)
        assert got[3] == pytest.approx(want[3], abs=0.05)


def test_one_gaussian_filter_is_exact_for_a_known_offset():
    m = HybridModel(bias_prior_var=0.0, bias_drift_var=0.0)
    plan = ("fast", "precise", "reference") * 5
    ys = simulate_session(m, plan, 4).readings
    one, exact = hm.one_gaussian_filter(m, plan, ys), exact_filter(m, plan, ys)
    assert one["current"] == pytest.approx(exact.current, abs=1e-12)
    assert one["log_likelihood"] == pytest.approx(exact.log_likelihood, abs=1e-11)


# --------------------------------------------------------------------------------- decision rules
def _cell(base: int, level: int, zone: str = "low", difference: float = 1e-3, sessions=(10, 9, 1)) -> dict:
    """A fabricated aggregate in which every prediction holds as long as the arguments say so."""
    errors = {"discrete-128": 1e-3, "optimal-512": 2e-3, "one-gaussian": 1e-4, "discrete-32": 1e-2, "optimal-128": 1e-2}
    errors |= {"merged-w2": 16.0**2 * 1e-9, "merged-w1": 1e-9, "merged-w0.5": 1e-9 / 16.0**2}
    calm = {"mean": 0.0, "std_error": 1.0}
    rule = {
        str(n): {
            "pilot_ess": {"low": 0.2, "band": 0.5, "middle": 0.6, "high": 0.9}[zone] * n,
            "zone": zone,
            "difference": difference,
            "sessions_by_own_zone": {z: list(sessions) if z == zone else [0, 0, 0] for z in hm.ZONES},
        }
        for n in (32, 128)
    }
    return {
        "base": base,
        "level": level,
        "scores": {k: dict.fromkeys(("current", "initial", "log_likelihood", "seconds"), v) for k, v in errors.items()},
        "seconds_reference": 0.1,
        "calibration": dict(calm),
        "y_minus_t": {"32": dict(calm), "128": dict(calm)},
        "rule": rule,
    }


def _grid() -> list[dict]:
    """30 base settings: noise levels 0-2 "low", 3 "band", 4-5 "high"; every prediction holds."""
    out = []
    for b in range(30):
        for level in range(6):
            zone = ("low", "low", "low", "band", "high", "high")[level]
            sign = -1.0 if zone == "high" else 1.0
            out.append(_cell(b, level, zone, sign * 1e-3, (10, 1, 9) if sign < 0 else (10, 9, 1)))
    return out


FINE = [{"probability": 1e-8}]


def _verdicts(cells, grid=FINE, exact=FINE) -> dict:
    return {k: p["verdict"] for k, p in hm.decide(cells, grid, exact)["predictions"].items()}


def test_all_predictions_can_be_confirmed():
    assert _verdicts(_grid()) == dict.fromkeys(IDS, "CONFIRMED")
    d = hm.decide(_grid(), FINE, FINE)
    assert d["predictions"]["H53"]["order"]["median"] == pytest.approx(4.0)
    assert d["predictions"]["H52"]["log10_gain"]["discrete-128"]["median"] == pytest.approx(6.0)


def test_slices_count_the_cells_in_which_the_discrete_filter_is_closer():
    cells = _grid()
    for c in cells[3::12]:  # half of the cells in the band
        c["scores"]["optimal-128"]["current"] = 4.0 * c["scores"]["discrete-32"]["current"]
    s = hm.describe(cells)["slices"]
    assert s["32/0.5 to 0.5625"] == {"cells": 30, "discrete_closer": 15, "median_log2_ratio": 2.0}
    assert s["32/0 to 0.125"]["cells"] == 0 and s["32/0.125 to 0.25"]["cells"] == 90


def _broken(change) -> dict:
    cells = _grid()
    for c in cells:
        change(c)
    return _verdicts(cells)


def _set_error(name, value):
    return lambda c: c["scores"][name].update(current=value)


@pytest.mark.parametrize(
    "change, failing",
    [
        (_set_error("discrete-128", 1e-5), {"H52", "H54"}),  # gain 10**4 only; and the textbook filter loses
        (_set_error("optimal-512", 5e-5), {"H52", "H54"}),
        (_set_error("merged-w0.5", 1e-9 / 8.0**2), {"H53"}),  # third order
        (_set_error("merged-w0.5", 1e-9 / 32.0**2), {"H53"}),  # fifth order
        (_set_error("one-gaussian", 5e-3), {"H54"}),
        (lambda c: c["rule"]["128"].update(difference=-c["rule"]["128"]["difference"]), {"H55", "H56"}),
        (lambda c: c["rule"]["32"].update(difference=-abs(c["rule"]["32"]["difference"])), {"H55", "H57"}),
        (lambda c: c["rule"]["32"].update(difference=abs(c["rule"]["32"]["difference"])), {"H56"}),
        (lambda c: c["rule"]["32"]["sessions_by_own_zone"].update(high=[10, 9, 1]), {"H58"}),
        (lambda c: c["rule"]["128"]["sessions_by_own_zone"].update(low=[10, 5, 5]), {"H58"}),
    ],
)
def test_each_rule_can_refute(change, failing):
    verdicts = _broken(change)
    assert {k for k, v in verdicts.items() if v == "REFUTED"} == failing


def test_decided_against_and_not_decided_are_told_apart():
    def verdict(change):
        cells = _grid()
        change(cells)
        p = hm.decide(cells, FINE, FINE)["predictions"]["H57"]
        return p["verdict"], p["tests"]["cells/band/32"]

    def against(cells):
        for c in cells:
            c["rule"]["32"]["difference"] = -abs(c["rule"]["32"]["difference"])

    def undecided(cells):
        for c in cells:
            c["rule"]["32"]["difference"] = abs(c["rule"]["32"]["difference"]) * (-1) ** c["base"]

    results = [verdict(change) for change in (lambda cells: None, against, undecided)]
    assert [v for v, _t in results] == ["CONFIRMED", "REFUTED", "REFUTED"]
    assert [t["rejected_against_the_prediction"] for _v, t in results] == [False, True, False]
    assert results[0][1]["median"] > 0.0 > results[1][1]["median"]


def test_too_few_base_settings_confirm_nothing():
    cells = [c for c in _grid() if c["base"] < 9]
    assert {k for k, v in _verdicts(cells).items() if v == "CONFIRMED"} == {"H53"}  # no test, an interval


def test_a_failed_control_voids_every_verdict_and_keeps_it_on_record():
    for grid, exact in (([{"probability": 2e-6}], FINE), (FINE, [{"probability": 2e-6}])):
        d = hm.decide(_grid(), grid, exact)
        assert not d["control"]["pass"]
        assert {p["verdict"] for p in d["predictions"].values()} == {"VOID"}
        assert {p["verdict_without_control"] for p in d["predictions"].values()} == {"CONFIRMED"}
        assert ht.forecast_score(d["predictions"]) == {"scored": 0}
    for key in ("calibration", "y_minus_t"):
        cells = _grid()
        for c in cells:
            if c["level"] == 2:
                block = c[key] if key == "calibration" else c[key]["32"]
                block["mean"] = 1.0  # one standard error in each of 30 cells: z = sqrt(30)
        control = hm.decide(cells, FINE, FINE)["control"]
        assert not control["pass"] and sum(t["holm_rejected"] for t in control["tests"].values()) == 1


# -------------------------------------------------------------------------------------- pipeline
def _strip(node):
    """Without what depends on the machine."""
    if isinstance(node, dict):
        return {k: _strip(v) for k, v in node.items() if "seconds" not in k}
    return [_strip(v) for v in node] if isinstance(node, list) else node


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Six pilot settings, ten readings per long session, two sessions per cell; run twice, once resumed."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hc, "LONG_REPEAT", 2)
        bases = hc.draw_bases(hm.PILOT_SEED)[:6]
        sessions = {"P": 2, "L": 2, "G": 1, "X": 1}
        path = tmp_path_factory.mktemp("r42") / "a.journal"
        first = hm.run(hm.PILOT_SEED, sessions, path, 1, bases)
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[: len(lines) // 2]))
        second = hm.run(hm.PILOT_SEED, sessions, path, 1, bases)
        work = hm.work_list(bases, sessions, hm.PILOT_SEED)
    return first, second, work


def test_a_resumed_run_gives_the_same_numbers(small):
    first, second, _work = small
    assert _strip(first) == _strip(second)
    json.dumps(first, allow_nan=False)


def test_the_run_is_complete_and_its_control_passes(small):
    out, _again, work = small
    assert len(work) == 6 * 6 * 4
    assert {k: len(v["cells"]) for k, v in out["campaigns"].items()} == {"P": 36, "L": 36, "G": 36, "X": 36}
    assert list(out["predictions"]) == IDS
    assert out["control"]["largest_difference_to_grid"] <= hm.TOLERANCE
    assert out["control"]["largest_difference_to_exact"] <= hm.TOLERANCE
    assert len(out["control"]["tests"]) == 18
    assert out["status"].startswith("exploration")
    for c in out["campaigns"]["L"]["cells"]:
        assert set(c["scores"]) == set(out["setting"]["filters"])
        for n in ("32", "128"):
            assert sum(v[0] for v in c["rule"][n]["sessions_by_own_zone"].values()) == 2


def test_merged_filters_are_measured_against_the_point_mass_filter_too(small):
    out = small[0]
    mean = out["reported"]["mean_square_to_grid"]
    assert set(mean) == {"reference", "merged-w2", "merged-w1", "merged-w0.5"}
    assert mean["reference"] < 1e-14 and mean["reference"] <= mean["merged-w0.5"] <= mean["merged-w2"]


def test_a_file_changed_during_the_run_is_noticed(tmp_path, monkeypatch):
    states = iter(({"git_head": "a"}, {"git_head": "b"}))
    monkeypatch.setattr(hm, "provenance", lambda: next(states))
    monkeypatch.setattr(hm, "run_journalled", lambda *a: [])
    with pytest.raises(RuntimeError, match="changed during the run"):
        hm.run(hm.PILOT_SEED, {"P": 1}, tmp_path / "j", 1, hc.draw_bases(hm.PILOT_SEED)[:1])


def test_streams_never_meet():
    seen, count = set(), 0
    for campaign, filters in (("P", 2), ("L", 4), ("G", 0), ("X", 0)):
        for index in (0, 63):
            for level in (0, 5):
                for i in (0, 1, 99):
                    number = hm.CAMPAIGN[campaign]
                    seen.add(hm.stream_seed(1, number, index, level, i))
                    seen.update(hm.stream_seed(1, number, index, level, 1000 + k, i) for k in range(filters))
                    count += 1 + filters
    assert len(seen) == count


def test_the_identity_of_a_run_names_every_module_it_uses(small):
    names = set(hm.identity(1, {"P": 1})["digests"])
    source = "\n".join(p.read_text(encoding="utf-8") for p in hm._files().values())
    used = re.findall(r"^from \.(\w+) import", source, re.M) + re.findall(r"^import (hybrid_\w+) as", source, re.M)
    files = {p.stem for p in hm._files().values()}
    assert "hybrid_ladder" in used and set(used) <= files
    assert len(names) == len(files)


def test_command_line_refuses_an_empty_call_and_two_modes(tmp_path):
    for argv in ([], ["--settings", "--explore", str(tmp_path / "x.json")]):
        with pytest.raises(SystemExit):
            hm.main(argv)


def test_fabricated_grid_is_not_changed_by_a_decision():
    cells = _grid()
    before = copy.deepcopy(cells)
    hm.decide(cells, FINE, FINE)
    assert cells == before


# ------------------------------------------------------------------- the draft and the exploration
DRAFT = "9b802a2"  # second draft: runner and protocol before the exploration, not a registration
EXPLORATION = ROOT / "docs" / "HYBRID_MERGE_EXPLORATION.json"


def _at_draft(path: str) -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"{DRAFT}:{path}"], capture_output=True, check=False)
    if out.returncode != 0:
        pytest.skip(f"needs git history with {DRAFT}")
    return out.stdout.decode("utf-8")


def _statements(source: str) -> dict[str, str]:
    """Every top-level statement of a module, keyed by the name it binds (else by its text)."""
    out = {}
    for node in ast.parse(source).body:
        text = ast.dump(node)
        key = ast.dump(node.targets[0]) if isinstance(node, ast.Assign) else getattr(node, "name", text)
        out[key] = text
    return out


def test_the_runner_differs_from_its_draft_in_the_stated_probabilities_only():
    old = _statements(_at_draft("scripts/hybrid_merge_campaign.py"))
    new = _statements((ROOT / "scripts" / "hybrid_merge_campaign.py").read_text(encoding="utf-8"))
    assert list(old) == list(new)
    changed = [k for k in new if new[k] != old[k]]
    assert len(changed) == 1 and "FORECAST" in changed[0]


def test_the_rules_of_the_protocol_are_those_of_the_draft():
    def rows(text):
        return dict(re.findall(r"^\| (H\d\d) \| (.*) \| [0-9.]+ \|$", text, re.M))

    draft, now = _at_draft("docs/HYBRID_MERGE_PROTOCOL.md"), _frozen()
    assert rows(draft) == rows(now) and list(rows(now)) == IDS
    for section in (
        "## Why this run",
        "## Model, filters, scoring",
        "## Design: 64 base settings, six noise levels",
        "## Setting",
        "## Campaigns",
        "## The control",
        "## Changes since the first draft",
        "## Limits stated before the run",
    ):
        start = draft.index(section)
        assert draft[start : draft.index("\n## ", start + 3)] in now + "\n## ", section
    start = draft.index("## Predictions and decision rules")
    assert draft[start : draft.index("| ID | Prediction")] in now
    start = draft.index("What the outcomes would mean")
    assert draft[start : draft.index("\n## ", start)] in now


def test_exploration_used_pilot_settings_and_the_draft_runner():
    doc = json.loads(EXPLORATION.read_text(encoding="utf-8"))
    assert doc["schema"] == hm.SCHEMA and doc["status"].startswith("exploration")
    assert doc["setting"]["base_seed"] == hm.PILOT_SEED != hm.BASE_SEED
    assert doc["setting"]["bases"] == hc.draw_bases(hm.PILOT_SEED) and doc["setting"]["sessions"] == hm.EXPLORE
    assert doc["provenance"]["dirty"] is False and doc["provenance"]["git_head"].startswith(DRAFT)
    source = _at_draft("scripts/hybrid_merge_campaign.py")
    assert doc["provenance"]["sha256"]["runner"] == hashlib.sha256(source.encode("utf-8")).hexdigest()


def _figures(node, path: str = "") -> dict[str, float]:
    """Every value of nested dictionaries, keyed by its path."""
    if not isinstance(node, dict):
        return {path: node}
    return {k: v for key, child in node.items() for k, v in _figures(child, f"{path}/{key}").items()}


def test_protocol_quotes_the_exploration_as_stored():
    doc = json.loads(EXPLORATION.read_text(encoding="utf-8"))
    flat = re.sub(r"\s+", " ", _frozen())
    camp = {k: v["cells"] for k, v in doc["campaigns"].items()}
    d = hm.decide(camp["L"], camp["G"], camp["X"])  # the registered runner on the stored cells
    # up to the last digits: erfc comes from the C library of the platform (tests/_fuzzy_libm.py)
    assert _figures(d["control"]) == pytest.approx(_figures(doc["control"]), rel=1e-12, abs=1e-15)
    assert d["control"]["pass"] is doc["control"]["pass"] is True
    assert f"{d['control']['largest_difference_to_grid']:.1e}" == "1.1e-08"
    assert f"{d['control']['largest_difference_to_exact']:.1e}" == "5.5e-10"
    assert f"{max(abs(t['z']) for t in d['control']['tests'].values()):.2f}" == "2.15"
    p = d["predictions"]
    assert {h: p[h]["verdict"] for h in IDS} == {h: "REFUTED" if h == "H57" else "CONFIRMED" for h in IDS}
    for interval, text in (
        (p["H52"]["log10_gain"]["discrete-128"], "6.30 (5.66 to 6.60)"),
        (p["H52"]["log10_gain"]["optimal-512"], "6.86 (6.12 to 7.44)"),
        (p["H53"]["order"], "3.93 (3.73 to 4.02)"),
    ):
        assert f"{interval['median']:.2f} ({interval['low']:.2f} to {interval['high']:.2f})" == text and text in flat
    square = doc["reported"]["mean_square_to_grid"]
    assert f"{0.5 * log2(square['merged-w1'] / square['merged-w0.5']):.2f}" == "3.88"
    one = doc["reported"]["log10_gain"]["one-gaussian"]
    assert [f"{one[k]['median']:.2f}" for k in hm.BEST_SAMPLED] == ["1.75", "2.38"]
    counts = {name: (t["positive"], t["negative"]) for q in p.values() for name, t in q.get("tests", {}).items()}
    assert [counts[f"one/{k}"] for k in hm.BEST_SAMPLED] == [(57, 7), (64, 0)]
    assert [counts[f"cells/{k}"] for k in ("low/32", "low/128", "high/32", "high/128", "band/32")] == [
        (62, 0),
        (64, 0),
        (1, 24),
        (1, 17),
        (18, 8),
    ]
    assert [counts[f"sessions/{k}"] for k in ("low/32", "low/128", "high/32", "high/128")] == [
        (64, 0),
        (64, 0),
        (1, 34),
        (1, 23),
    ]
    assert f"{p['H57']['tests']['cells/band/32']['p_value']:.3f}" == "0.076"
    high = [p["H58"]["tests"][f"sessions/high/{n}"]["median"] for n in (32, 128)]
    assert [round(0.5 - m, 2) for m in high] == [0.81, 0.82]
    assert sum(hm.FORECAST.values()) == pytest.approx(5.99)
