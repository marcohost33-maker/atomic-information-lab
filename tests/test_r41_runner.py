"""R41: runner of the contest between rule and noise level -- design, selection, rules, plumbing.

No test in this file runs a filter on a registered base setting. The design is checked on the
parameters it draws, selection and decision rules on fabricated aggregates, and the whole pipeline
on pilot settings with shortened plans, of which only the structure is looked at.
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
from math import comb
from pathlib import Path

import pytest

from atomic_information_lab.paired import stream_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_CONTEST_PROTOCOL.md"
IDS = ["H48", "H49", "H50", "H51"]
LEVELS = (0.35, 0.7, 1.4, 2.8, 5.6, 11.2)
RANGES = {  # the ranges of R38, written out again (not imported)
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


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hc = _load("hybrid_contest")
ht, hb = hc.ht, hc.hb


def _frozen() -> str:
    text = PROTOCOL.read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")]


# ------------------------------------------------------------------------------------- the design
def test_every_base_setting_lies_outside_the_region_of_r38():
    for seed in (hc.BASE_SEED, hc.PILOT_SEED):
        bases = hc.draw_bases(seed)
        assert [b["index"] for b in bases] == list(range(64))
        for b in bases:
            assert b["stratum"] == "outside" and b["anchored"] is (b["index"] % 2 == 0)
            assert sum(not low <= b[k] <= high for k, (low, high) in RANGES.items()) >= 2
            assert all(low * 0.9999 <= b[k] <= high * 1.0001 for k, (low, high) in WIDE.items())
            assert b["bias_ar"] == 1.0 or 0.8 <= b["bias_ar"] <= 1.0
            assert len(b["short_plan"]) == 12 and len(b["long_cycle"]) == 5
            assert ("reference" in b["long_cycle"]) == b["anchored"]
            assert {k: v for k, v in b.items() if k != "index"} == {
                k: v for k, v in ht.draw_base(seed, b["index"] + 10).items() if k != "index"
            }


def test_seeds_and_base_settings_are_new():
    seeds = {hc.BASE_SEED, hc.PILOT_SEED}
    assert len(seeds) == 2 and seeds.isdisjoint({ht.BASE_SEED, ht.PILOT_SEED, hb.BASE_SEED, ht.hl.BASE_SEED})
    drawn = [hc.draw_bases(), hc.draw_bases(hc.PILOT_SEED), ht.draw_bases(), ht.draw_bases(ht.PILOT_SEED)]
    values = [b["k01"] * b["k10"] * b["bias_drift_var"] for group in drawn for b in group]
    assert len(set(values)) == len(values) == 64 + 64 + 20 + 20


def test_streams_of_campaigns_sessions_and_filters_never_meet():
    seen = set()
    for campaign, filters in (("P", 2), ("E32", 3), ("E128", 2), ("S", 5)):
        for index in (0, 63):
            for level in (0, 5):
                for i in (0, 1, 199):
                    own, seeds = hc._streams(hc.PILOT_SEED, campaign, index, level, i, filters)
                    seen.update([own, *seeds])
    assert len(seen) == (3 + 4 + 3 + 6) * 2 * 2 * 3
    assert hc._streams(7, "E32", 3, 1, 9, 1) == (stream_seed(7, 2, 3, 1, 9), [stream_seed(7, 2, 3, 1, 1000, 9)])


def _setting_table() -> dict:
    return {k.strip(): v.strip() for k, v in re.findall(r"^\| ([a-z][^|]+) \| ([^|]+) \|\r?$", _frozen(), re.M)}


def test_protocol_and_runner_state_the_same_setting():
    verifier = _load("verify_preregistration")
    bases = hc.draw_bases()
    assert verifier.r41_protocol_setting(PROTOCOL.read_text(encoding="utf-8")) == {
        "base_seed": hc.BASE_SEED,
        "bases": len(bases),
        "anchored": sum(b["anchored"] for b in bases),
        "levels": list(LEVELS),
        "sessions_p": hc.SESSIONS["P"],
        "sessions_e32": hc.SESSIONS["E32"],
        "sessions_e128": hc.SESSIONS["E128"],
        "sessions_s": hc.SESSIONS["S"],
        "readings_short": 12,
        "readings_long": 100,
        "design_digest": hc.design_digest(bases),
    }
    assert len(_setting_table()) >= 11


def test_protocol_lists_the_drawn_base_settings():
    rows = re.findall(r"^\| (\d+) \| (yes|no) \| (.+) \|\r?$", _frozen(), re.M)
    assert len(rows) == 64
    letters = {"fast": "f", "precise": "p", "reference": "r"}
    for (index, anchored, rest), b in zip(rows, hc.draw_bases(), strict=True):
        cells = [x.strip() for x in rest.split("|")]
        keys = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
        assert int(index) == b["index"] and (anchored == "yes") is b["anchored"]
        assert [float(x) for x in cells[:6]] == [b[k] for k in keys]
        assert cells[6:] == [
            str(sum(not low <= b[k] <= high for k, (low, high) in RANGES.items())),
            " ".join(letters[x] for x in b["short_plan"]),
            " ".join(letters[x] for x in b["long_cycle"]),
        ]


def _prediction_rows(text: str) -> dict:
    return {
        m[0]: tuple(x.strip() for x in m[1:])
        for m in re.findall(r"^\| (H\d+) \| (.+?) \| (sign test on .+?) \| ([^|]+) \|\r?$", text, re.M)
    }


def test_protocol_and_runner_state_the_same_rules():
    rows = _prediction_rows(_frozen())
    assert list(rows) == IDS == list(hc.TESTS) == list(hc.FORECAST)
    for hid, (role, n) in {"H48": ("contest", 32), "H49": ("contest", 128)}.items():
        assert hc.TESTS[hid] == (role, n)
    assert hc.TESTS["H50"] == ("behind", 32) and hc.TESTS["H51"] == ("band", 32)
    for hid, (_prediction, rule, _stated) in rows.items():
        role, n = hc.TESTS[hid]
        assert f"{role} cells of `N` = {n}" in rule and "at least 8 contributing" in rule
    assert (hc.LEVEL, hc.CONTROL_LEVEL, hc.MIN_CLUSTERS, hc.BAND) == (0.05, 0.01, 8, (3, 8))
    assert ht.THRESHOLD == (9, 16) and ht.BASELINE == 8


# ------------------------------------------------------------------------------ roles and selection
def test_roles_at_their_edges():
    r = hc.roles(18.0, 1.4, 32)  # the threshold itself is "behind"
    assert (r["rule"], r["baseline"], r["contest"], r["behind"], r["band"]) == (-1, 1, True, True, False)
    r = hc.roles(17.999, 1.4, 32)
    assert (r["rule"], r["contest"], r["behind"], r["band"]) == (1, False, False, True)
    assert hc.roles(12.0, 1.4, 32)["band"] and not hc.roles(11.999, 1.4, 32)["band"]
    assert hc.roles(5.0, 2.8, 32)["contest"] and not hc.roles(5.0, 2.8, 128)["contest"]
    assert hc.roles(72.0, 2.8, 128)["behind"] and not hc.roles(71.9, 2.8, 128)["behind"]
    assert hc.roles(48.0, 2.8, 128)["band"] and not hc.roles(47.9, 2.8, 128)["band"]


def test_selection_agrees_with_the_verifiers_own_and_drops_cells_without_a_role():
    pilot = []
    for b in range(4):
        for level, factor in enumerate(LEVELS):
            pilot.append(
                {
                    "base": b,
                    "level": level,
                    "noise_factor": factor,
                    "ess": {"32": 3.0 + 5.0 * level * b / 3 + b, "128": 10.0 + 9.0 * level * b},
                }
            )
    chosen = hc.select(pilot)
    verifier = _load("verify_preregistration")
    again = verifier._r41_selection(pilot)
    assert sorted([n, *key] for n in chosen for key in chosen[n]) == [row[:3] for row in again]
    assert all(chosen[n][base, level] == roles for n, base, level, _ess, roles in again)
    assert 0 < len(chosen[32]) < 24 and 0 < len(chosen[128]) < 24
    assert (0, 0) not in chosen[32]  # rule and baseline both say "ahead", far below the threshold
    assert (0, 5) in chosen[32] and chosen[32][0, 5]["contest"]


def test_control_cells_run_through_the_levels():
    cells = hc.control_cells(hc.draw_bases())
    assert [c[0] for c in cells] == list(range(64)) and [c[1] for c in cells[:7]] == [0, 1, 2, 3, 4, 5, 0]


# --------------------------------------------------------------------------------- decision rules
def _pair(difference: float) -> dict:
    return {"difference": difference, "std_error": 1e-4, "low": 0.0, "high": 0.0, "p_value": 0.5, "z": 0.0}


def _e_cell(base: int, n: int, difference: float, *names: str, level: int = 3, rule: int = 1) -> dict:
    labels = {32: ("discrete-32", "optimal-128", "optimal-96"), 128: ("discrete-128", "optimal-512")}[n]
    share = 0.2 if rule == 1 else 0.7
    pairs = {"rule": _pair(difference), **({"time": _pair(difference)} if n == 32 else {})}
    return {
        "name": hc.cell_name(base, level),
        "base": base,
        "level": level,
        "noise_factor": LEVELS[level],
        "n": n,
        "pilot_ess": share * n,
        "roles": {"rule": rule, "baseline": -rule, **{r: r in names for r in hc.ROLES}},
        "sessions": 100,
        "cells": {c: {"brier": 0.1, "ess": share * n, "seconds_per_session": 0.01} for c in labels},
        "pairs": pairs,
    }


def _s_cells(gap: float = 0.0) -> list[dict]:
    out = []
    for b in range(4):
        cell = {"name": f"s{b:02d}/x1.4", "base": b, "level": 2, "sessions": 100}
        for pair in ht.PAIRS:
            cell[pair] = {"y_minus_t": {"mean": gap, "std_error": 1.0, "z": gap}}
        out.append(cell)
    return out


def _good(k: int = 12) -> list[dict]:
    cells = []
    for b in range(k):
        cells.append(_e_cell(b, 32, 0.001, "contest"))
        cells.append(_e_cell(b, 128, 0.001, "contest"))
        cells.append(_e_cell(b, 32, -0.001, "behind", level=5, rule=-1))
        cells.append(_e_cell(b, 32, 0.001, "band", level=2))
    return cells


def _verdicts(cells, s_cells=None) -> dict:
    return {h: p["verdict"] for h, p in hc.decide(cells, s_cells or _s_cells())["predictions"].items()}


def test_fabricated_good_figures_confirm_everything():
    d = hc.decide(_good(), _s_cells())
    assert set(_verdicts(_good()).values()) == {"CONFIRMED"}
    for p in d["predictions"].values():
        assert (p["positive"], p["negative"], p["clusters"]) == (12, 0, 12)
        assert p["p_value"] == 2 / 2**12 and not p["rejected_against_the_rule"]
        assert p["median"]["value"] == pytest.approx(0.001)


def test_behind_cells_count_as_right_when_the_sampled_filter_is_ahead():
    """The value is rule side times difference: a negative difference on the "behind" side is a success."""
    values = hc.role_values(_good(), "behind", 32)
    assert set(values.values()) == {0.001} and len(values) == 12


def test_each_prediction_fails_on_its_own():
    for hid, (role, n) in hc.TESTS.items():
        cells = _good()
        for c in cells:
            if c["n"] == n and c["roles"][role]:
                c["pairs"]["rule"]["difference"] *= -1.0
        d = hc.decide(cells, _s_cells())["predictions"]
        assert [h for h in IDS if d[h]["verdict"] == "REFUTED"] == [hid]
        assert [h for h in IDS if d[h]["rejected_against_the_rule"]] == [hid]


def test_a_majority_that_the_sign_test_does_not_reject_is_refuted_without_counting_against_the_rule():
    cells = _good(14)
    for c in cells:
        if c["roles"]["contest"] and c["n"] == 32 and c["base"] < 4:
            c["pairs"]["rule"]["difference"] = -0.05  # large, but only its sign counts
    p = hc.decide(cells, _s_cells())["predictions"]["H48"]
    assert (p["positive"], p["negative"]) == (10, 4)
    assert (
        p["p_value"] == pytest.approx(2 * sum(comb(14, j) for j in range(5)) / 2**14) == pytest.approx(0.1795654296875)
    )
    assert p["verdict"] == "REFUTED" and not p["rejected_against_the_rule"]
    assert p["mean"] < 0 < p["median"]["value"]


def test_fewer_than_eight_contributing_base_settings_never_confirm():
    assert _verdicts(_good(7)) == dict.fromkeys(IDS, "REFUTED")
    assert _verdicts(_good(8)) == dict.fromkeys(IDS, "CONFIRMED")
    cells = [c for c in _good() if not c["roles"]["band"]]
    d = hc.decide(cells, _s_cells())["predictions"]
    assert d["H51"]["clusters"] == 0 and d["H51"]["p_value"] == 1.0 and d["H51"]["verdict"] == "REFUTED"
    assert d["H48"]["verdict"] == "CONFIRMED"


def test_several_cells_of_one_base_setting_are_one_value():
    cells = [_e_cell(0, 32, 0.003, "contest", level=3), _e_cell(0, 32, -0.001, "contest", level=4)]
    assert hc.role_values(cells, "contest", 32) == {"s00": pytest.approx(0.001)}


def test_a_failed_control_voids_every_verdict():
    d = hc.decide(_good(), _s_cells(gap=9.0))
    assert not d["control"]["pass"]
    assert {p["verdict"] for p in d["predictions"].values()} == {"VOID"}
    assert {p["verdict_without_control"] for p in d["predictions"].values()} == {"CONFIRMED"}
    assert len(d["control"]["tests"]) == 4 * 4 + 4


def test_the_number_of_control_tests_is_the_one_in_the_protocol():
    cells = [dict(_s_cells()[0], name=f"s{b:02d}/x", base=b) for b in range(64)]
    assert len(hc.control(cells)["tests"]) == 260 and "260 tests" in _frozen()


def test_described_figures_on_fabricated_cells():
    pilot = [{"base": b, "level": lv} for b in range(12) for lv in range(6)]
    out = hc.describe(_good(), pilot)
    value = out["value"]["32"]
    assert value["contest_cells"] == 12 and value["grid_cells"] == 72
    assert value["mean_gain_per_contest_cell"] == pytest.approx(0.001)
    assert value["mean_relative_gain_per_contest_cell"] == pytest.approx(0.01)
    assert value["mean_gain_per_grid_cell"] == pytest.approx(0.001 / 6)
    assert set(out["roles_not_tested"]) == {"behind/128", "band/128"}
    assert out["slices"]["32/9/16 to 3/4"] == {
        "cells": 12,
        "clusters": 12,
        "discrete_ahead": 0,
        "mean_difference": pytest.approx(-0.001),
    }
    assert out["pilot_against_evaluation"]["32"]["rule_side_changes"] == 0
    assert out["equal_run_time"]["contest"]["positive"] == 12


# --------------------------------------------------------------------------------------- plumbing
def test_work_units_cover_every_session_once():
    bases = hc.draw_bases(hc.PILOT_SEED)
    jobs = hc._jobs("E128", [(3, 5), (1, 0)], bases, 150, 1)
    assert [(j[1], j[2], j[3], j[4]) for j in jobs] == [
        (3, 5, 0, 60),
        (3, 5, 60, 120),
        (3, 5, 120, 150),
        (1, 0, 0, 60),
        (1, 0, 60, 120),
        (1, 0, 120, 150),
    ]
    assert hc._counts(1.0) == hc.SESSIONS and hc._counts(0.001) == hc.MINIMUM


def test_the_pilot_keeps_no_score():
    bases = hc.draw_bases(hc.PILOT_SEED)
    st = hc.cell_setting(bases[0], 2)
    row = hc.pilot_session(hb.model_of(st), st["short_plan"], 5, [6, 7])
    assert set(row) == {"32", "128"} and all(1.0 <= row[k] <= 2 * int(k) for k in row)


def test_whole_pipeline_on_pilot_settings_with_shortened_plans(monkeypatch):
    monkeypatch.setattr(hc, "N_BASES", 3)
    monkeypatch.setattr(hc, "LONG_REPEAT", 2)  # 10 readings
    out = hc.run(scale=0.001, jobs=1, base=hc.PILOT_SEED)
    again = copy.deepcopy(out)
    json.dumps(again)
    report = hc.structure_report(out)
    assert report["predictions"] == IDS and report["every_prediction_has_a_verdict"]
    assert report["non_finite_numbers"] == 0
    assert report["campaign_cells"]["P"] == 18 and report["campaign_cells"]["S"] == 3
    for word in ("CONFIRMED", "REFUTED", "VOID", "p_value", "difference"):
        assert word not in json.dumps(report)
    verifier = _load("verify_preregistration")
    got = verifier.r41_results_setting(out)
    assert got["evaluated"] == got["selected"] and got["design_digest"] == got["recomputed_digest"]


def test_command_line_refuses_what_would_unblind_or_mislabel(capsys):
    for argv in (
        ["--scale", "0.1"],
        ["--base-seed", "5"],
        ["--structure-only", "--base-seed", str(hc.BASE_SEED)],
        ["--structure-only", "--replay-r40"],
    ):
        with pytest.raises(SystemExit) as exc:
            hc.main(argv)
        assert exc.value.code == 2, argv
    capsys.readouterr()
    assert hc.main(["--settings"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["bases"] == hc.draw_bases() and shown["design_digest"] == hc.design_digest(shown["bases"])


# -------------------------------------------------- the post hoc reading of R40 the protocol rests on
def test_post_hoc_figures_of_r40_quoted_in_the_protocol():
    from atomic_information_lab.paired import holm, sign_test

    r40 = json.loads((ROOT / "docs" / "HYBRID_TRANSFER_RESULTS.json").read_text(encoding="utf-8"))
    p_values = []
    for key in ("ahead", "behind", "equal", "rule-over-baseline"):
        v = [c[key] for c in r40["clusters"].values() if c[key] is not None]
        p_values.append(sign_test(v, [0.0] * len(v)).p_value)
    assert [f"{p:.2g}" for p in p_values] == ["1.9e-06", "0.012", "1.9e-06", "0.18"]
    assert holm(p_values) == (True, True, True, False)
    cells = {c["name"]: c for c in r40["campaigns"]["L"]["cells"]}
    stratum = {b["index"]: b["stratum"] for b in r40["setting"]["bases"]}

    def count(n, role, outside=False):
        groups: dict = {}
        for name, row in r40["diagnostic"].items():
            if outside and stratum[row["base"]] != "outside":
                continue
            r = hc.roles(row[f"ess_{n}"], row["noise_factor"], n)
            if r[role]:
                d = cells[name]["pairs"][str(n)]["brier"]["difference"]
                groups.setdefault(row["base"], []).append(r["rule"] * d)
        return sum(sum(v) > 0 for v in groups.values()), len(groups)

    assert (count(128, "contest"), count(32, "contest"), count(32, "contest", True)) == ((12, 14), (7, 14), (3, 8))
    assert (count(32, "band"), count(32, "band", True)) == ((5, 13), (1, 6))
    flat = re.sub(r"\s+", " ", _frozen())
    assert "better than the baseline in 12 of 14 base settings, for `N` = 32 in 7 of 14" in flat
    assert "in 3 of 8" in flat and "5 of 13 base settings (1 of 6 outside" in flat and "p = 0.180" in flat


# ------------------------------------------------------------------- the draft and the exploration
DRAFT = "b85f36a"  # runner, protocol and exploration script before the exploration: not a registration
EXPLORATION = ROOT / "docs" / "HYBRID_CONTEST_EXPLORATION.json"
explore = _load("hybrid_contest_explore")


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
        if isinstance(node, ast.Assign):
            out[ast.dump(node.targets[0])] = text
        else:
            out[getattr(node, "name", text)] = text
    return out


def test_the_runner_differs_from_its_draft_in_the_stated_probabilities_only():
    old = _statements(_at_draft("scripts/hybrid_contest.py"))
    new = _statements((ROOT / "scripts" / "hybrid_contest.py").read_text(encoding="utf-8"))
    assert list(old) == list(new)
    changed = [k for k in new if new[k] != old[k]]
    assert len(changed) == 1 and "FORECAST" in changed[0]
    assert hc.FORECAST == {"H48": 0.95, "H49": 0.85, "H50": 0.93, "H51": 0.15}


def test_the_rules_of_the_protocol_are_those_of_the_draft():
    draft, now = _at_draft("docs/HYBRID_CONTEST_PROTOCOL.md").replace("\r\n", "\n"), _frozen().replace("\r\n", "\n")
    old_rows, rows = _prediction_rows(draft), _prediction_rows(now)
    assert {h: r[:2] for h, r in old_rows.items()} == {h: r[:2] for h, r in rows.items()} and len(rows) == 4
    assert {r[2] for r in old_rows.values()} == {"set after the exploration"}
    assert {h: float(r[2]) for h, r in rows.items()} == hc.FORECAST
    for section in (
        "## Why this run",
        "## What changes against R40, and why",
        "## Model, filters, scoring",
        "## Design: 64 base settings, six noise levels",
        "## Setting",
        "## Campaigns",
        "## The positive control",
        "## Cluster values and test",
        "## Limits stated before the run",
    ):
        start = draft.index(section)
        end = draft.index("\n## ", start + 3)
        assert draft[start:end] in now + "\n## ", section
    meaning = draft[draft.index("What the outcomes would mean") : draft.index("Reported without a prediction")]
    assert meaning in now


def test_exploration_is_labelled_uses_only_pilot_settings_and_the_draft_runner():
    doc = json.loads(EXPLORATION.read_text(encoding="utf-8"))
    assert doc["schema"] == explore.SCHEMA and doc["status"] == explore.STATUS
    assert doc["setting"]["seed"] == hc.PILOT_SEED != hc.BASE_SEED
    assert doc["setting"]["bases"] == hc.draw_bases(hc.PILOT_SEED)
    assert doc["setting"]["sessions"] == explore.COUNTS
    assert doc["provenance"]["dirty"] is False and doc["provenance"]["git_head"].startswith(DRAFT)
    source = _at_draft("scripts/hybrid_contest.py")
    assert doc["provenance"]["sha256_runner"] == hashlib.sha256(source.encode("utf-8")).hexdigest()


def test_protocol_quotes_the_exploration_as_stored():
    doc = json.loads(EXPLORATION.read_text(encoding="utf-8"))
    flat = re.sub(r"\s+", " ", _frozen())
    d = hc.decide(doc["campaigns"]["E"]["cells"], doc["campaigns"]["S"]["cells"])
    assert d["control"]["pass"] and f"{d['control']['largest_abs_z']:.2f}" == "2.72"
    p = d["predictions"]
    assert {h: p[h]["verdict"] for h in IDS} == {h: v["verdict"] for h, v in doc["pilot"]["predictions"].items()}
    for h, text in (("H48", "46 of 55"), ("H49", "45 of 56"), ("H50", "21 of 22"), ("H51", "15 of 26")):
        assert f"{p[h]['positive']} of {p[h]['positive'] + p[h]['negative']}" == text and text in flat
    assert [f"{p[h]['p_value']:.1e}" for h in IDS[:3]] == ["4.3e-07", "5.4e-06", "1.1e-05"]
    assert f"{p['H51']['p_value']:.2f}" == "0.56" and f"{p['H49']['median']['value']:.1e}" == "1.1e-04"
    equal = hc.describe(doc["campaigns"]["E"]["cells"], doc["campaigns"]["P"]["cells"])["equal_run_time"]
    assert [(equal[r]["positive"], equal[r]["clusters"]) for r in hc.ROLES] == [(52, 55), (20, 22), (23, 26)]
    assert "contest 52 of 55, behind 20 of 22, band 23 of 26 positive" in flat
    share = doc["projection"]["confirmed_share"]
    assert [round(100 * share[h], 1) for h in IDS] == [99.3, 70.1, 99.7, 8.8]
    assert set(doc["projection"]["rejected_against_the_rule_share"].values()) == {0.0}
