"""R44: runner of the campaign "estimating the hybrid model" -- design, rules, control, plumbing.

No test in this file estimates anything on a registered base setting. Decision rules are checked on
fabricated cells, the pipeline on pilot settings with shortened plans.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import random
import re
import subprocess
import sys
from math import exp, fsum, sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_FIT_PROTOCOL.md"
IDS = [f"H{i}" for i in range(59, 69)]


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fc = _load("hybrid_fit_campaign")
hb, hc, hf, hm, ht = fc.hb, fc.hc, fc.hf, fc.hm, fc.ht


# ------------------------------------------------------------------------------------- the design
def test_seeds_and_base_settings_are_new():
    seeds = {fc.BASE_SEED, fc.PILOT_SEED}
    old = {m.BASE_SEED for m in (hm, hc, ht, hb, ht.hl)} | {m.PILOT_SEED for m in (hm, hc, ht)}
    assert len(seeds) == 2 and seeds.isdisjoint(old)
    drawn = [hc.draw_bases(s) for s in (*seeds, hm.BASE_SEED, hm.PILOT_SEED, hc.BASE_SEED, hc.PILOT_SEED)]
    values = [b["k01"] * b["k10"] * b["bias_drift_var"] for group in drawn for b in group]
    assert len(set(values)) == len(values) == 6 * 64
    assert [hc.LEVELS[k] for k in fc.LEVELS] == [0.35, 1.4, 5.6]


def _readings_of(model, plan, count: int) -> list:
    return [fc.simulate_session(model, plan, fc.stream_seed(5, i)).readings for i in range(count)]


def _frozen() -> str:
    text = PROTOCOL.read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")]


def test_protocol_and_runner_state_the_same_setting():
    verifier = _load("verify_preregistration")
    bases = hc.draw_bases(fc.BASE_SEED)
    assert verifier.r44_protocol_setting(PROTOCOL.read_text(encoding="utf-8")) == {
        "base_seed": fc.BASE_SEED,
        "bases": len(bases),
        "anchored": sum(b["anchored"] for b in bases),
        "levels": [hc.LEVELS[k] for k in fc.LEVELS],
        "readings": fc.READINGS,
        "train": fc.TRAIN,
        "few": fc.FEW,
        "test": fc.TEST,
        "posterior": fc.POSTERIOR,
        "score": fc.SCORE,
        "planned": fc.PLANNED,
        "judge_width": fc.JUDGE_WIDTH,
        "prior_sd": fc.PRIOR_SD,
        "shift": fc.SHIFT,
        "design_digest": hc.design_digest(bases),
    }


def test_protocol_lists_the_drawn_base_settings():
    rows = re.findall(r"^\| (\d+) \| (yes|no) \| (.+) \|\r?$", _frozen(), re.M)
    assert len(rows) == 64
    keys = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    for (index, anchored, rest), b in zip(rows, hc.draw_bases(fc.BASE_SEED), strict=True):
        cells = [x.strip() for x in rest.split("|")]
        assert int(index) == b["index"] and (anchored == "yes") is b["anchored"]
        assert [float(x) for x in cells[:6]] == [b[k] for k in keys]
        assert cells[6:] == [" ".join(x[0] for x in b["long_cycle"])]


def test_protocol_and_runner_state_the_same_rules():
    rows = re.findall(r"^\| (H\d+) \| (.+?) \| (.+?) \| ([^|]+) \|\r?$", _frozen(), re.M)
    assert [r[0] for r in rows] == IDS == sorted(fc.FORECAST)
    assert {r[0]: float(r[3]) for r in rows} == fc.FORECAST
    rule = {r[0]: r[2] for r in rows}
    assert "more than 0.1 nats" in rule["H59"] and "is below -0.2" in rule["H59"]
    assert "at least 95 %" in rule["H59"] and rule["H60"].count("at least 95 %") == 2
    assert "at most 0.25 nats" in rule["H60"] and "is known and at most 0.005" in rule["H60"]
    assert [fc.SEARCH, fc.MOST, fc.LOST, fc.DIMENSION / fc.MANY, fc.KNOWN] == [0.1, 0.95, 0.25, 0.005, 0.3]
    for hid, limits in {"H62": fc.RISK, "H63": fc.SQUARE, "H64": fc.COVER}.items():
        assert f"between {limits[0]:g} and {limits[1]:g}" in rule[hid]
    assert all("sign test counts" in rule[hid] for hid in fc.SIGN_TESTS)
    text = " ".join(_frozen().split())
    for phrase in (
        "at family-wise level 0.01",
        "Holm family at level 0.05",
        "by at most 0.01 nats",
        "at least 8 base settings",
        "at least 30 of them",
        "where they are at most 0.3",
    ):
        assert phrase in text, phrase


def test_every_parameter_that_is_estimated_varies_and_the_others_are_known():
    bases = hc.draw_bases(fc.BASE_SEED)
    for name in fc.FREE:
        assert len({b[name] for b in bases}) > 60  # four digits: two of 64 may agree
    model = hb.model_of(hc.cell_setting(bases[2], 4))
    guess = fc.guess_of(model)
    assert guess.actions == model.actions and guess.bias_ar == model.bias_ar
    assert [getattr(guess, n) for n in fc.FREE] == [0.07, 0.045, 0.5, 0.25, 0.01]


def test_the_wrong_guess_is_off_by_the_stated_amount_in_every_parameter():
    model = hb.model_of(hc.cell_setting(hc.draw_bases(fc.PILOT_SEED)[0], 0))
    wrong = fc.wrong_guess_of(model, [1, -1, 1, -1, 1])
    assert wrong.k01 == pytest.approx(model.k01 * exp(2.0)) and wrong.k10 == pytest.approx(model.k10 * exp(-2.0))
    odds = model.prior_one / (1.0 - model.prior_one) * exp(2.0)
    assert wrong.prior_one == pytest.approx(odds / (1.0 + odds))
    assert wrong.bias_drift_var == pytest.approx(model.bias_drift_var * exp(2.0))
    assert wrong.actions == model.actions and wrong.bias_ar == model.bias_ar


# --------------------------------------------------------------------------------- decision rules
ARMS = ("merged", "one-gaussian", "linear", "few", "guess", "wrong-guess", "three", "nothing")


def _cell(base: int, level: int) -> dict:
    """A fabricated cell in which every prediction holds."""
    loss = dict.fromkeys(ARMS, 0.11) | {"linear": 0.4, "few": 0.35, "guess": 0.09, "wrong-guess": 0.1, "three": 0.3}
    truth = {"k01": 0.1, "k10": 0.02, "prior_one": 0.3, "bias_prior_var": 0.5, "bias_drift_var": 0.01}
    planned = 1.0  # of one session; 0.204 for 24 of them
    near = {n: hf._from_coordinate(n, hf._to_coordinate(n, v) - planned / sqrt(24)) for n, v in truth.items()}
    fit = {
        "values": near,
        "std_errors": dict.fromkeys(truth, 0.2),
        "at_edge": [],
        "converged": True,
        "reason": "converged",
        "iterations": 9,
        "log_likelihood": -100.0,
        "seconds": 1.0,
    }
    missed = "k10" if level == 0 and base % 4 else None  # 45 of 450 intervals: 95 %
    n = len(truth)
    return {
        "base": base,
        "level": level,
        "noise_factor": hc.LEVELS[level],
        "truth": truth,
        "fits": {a: copy.deepcopy(fit) for a in (*ARMS[:-1], "from-truth", "from-wrong-guess")},
        "lost_by_one_gaussian": 1e-3,
        "likelihood_ratio": {name: 5.0 if name == missed else 1.0 for name in truth},
        "wald": {name: {"low": 1e-9, "high": None, "open": False} for name in truth},
        "loss": {a: {"mean": v, "std_error": 0.01} for a, v in loss.items()},
        "posterior": {a: {"current": 0.01 * v, "written": v} for a, v in loss.items()},
        "truth_scores": {
            "information": [[4.0 if i == j else 0.0 for j in range(n)] for i in range(n)],
            "std_error_of_one_session": [planned] * n,
            "bias_square": 1e-4,
            "bias_square_std_error": 2e-5,
            "score": [{"mean": 0.0, "std_error": 0.1}] * n,
        },
        "found_with_prior": 0.0,
        "planned_at": {who: dict.fromkeys(truth, planned * f) for who, f in (("guess", 2.0), ("few", 1.0))},
        "judge_error": 1e-5,
    }


def _grid(bases: int = 32) -> list[dict]:
    return [_cell(b, level) for b in range(bases) for level in fc.LEVELS]


def _verdicts(cells) -> dict:
    return {k: p["verdict"] for k, p in fc.decide(cells)["predictions"].items()}


def _after(change, cells=None) -> dict:
    cells = _grid() if cells is None else cells
    for c in cells:
        change(c)
    return _verdicts(cells)


def test_all_predictions_can_be_confirmed():
    d = fc.decide(_grid())
    assert d["control"]["pass"] and len(d["control"]["tests"]) == 15
    assert {k: p["verdict"] for k, p in d["predictions"].items()} == dict.fromkeys(IDS, "CONFIRMED")
    p = d["predictions"]
    assert p["H62"]["loss_over_d_by_2n"]["mean"] == pytest.approx(2 * 24 * 0.11 / 5)
    assert p["H63"]["mean_square"]["mean"] == pytest.approx(1.0)
    assert p["H64"]["coverage"]["mean"] == pytest.approx(1.0 - 0.75 / 15)
    assert p["H60"]["lost_little"]["cells"] == 96
    assert list(p) == IDS == sorted(fc.FORECAST)


def _loss(arm, value):
    return lambda c: c["loss"][arm].update(mean=value)


def _fit(arm, **new):
    return lambda c: c["fits"][arm].update(**new)


def _some(change, one_in):
    """The change in every ``one_in``-th base setting only."""
    return lambda c: change(c) if c["base"] % one_in == 0 else None


@pytest.mark.parametrize(
    "change, failing",
    [
        (_some(_fit("from-truth", log_likelihood=-99.8), 16), {"H59"}),
        (_some(_fit("from-wrong-guess", log_likelihood=-99.8), 16), {"H59"}),
        (_some(_fit("merged", converged=False), 16), {"H59"}),
        (_some(lambda c: c["likelihood_ratio"].update(prior_one=-0.21), 16), {"H59"}),
        (_some(lambda c: c.update(found_with_prior=0.11), 16), {"H59"}),
        (_some(lambda c: c.update(lost_by_one_gaussian=0.3), 16), {"H60"}),
        (_some(lambda c: c["truth_scores"].update(bias_square=0.006), 16), {"H60"}),
        (_some(lambda c: c["truth_scores"].update(bias_square=None), 16), {"H60"}),  # unknown is not small
        (_loss("linear", 0.1), {"H61"}),
        (_loss("guess", 0.12), {"H65"}),
        (lambda c: c["posterior"]["guess"].update(written=0.12), {"H66"}),
        (_loss("wrong-guess", 0.12), {"H67"}),
        (_loss("three", 0.08), {"H68"}),
        (_loss("merged", 0.08 + 1e-6), {"H62", "H65", "H67"}),  # below d / (2 N) times 0.8, and no longer the worst
        (_loss("merged", 0.16), {"H62"}),
        (lambda c: c["truth_scores"].update(std_error_of_one_session=[0.8] * 5), {"H63"}),
        (lambda c: c["truth_scores"].update(std_error_of_one_session=[1.2] * 5), {"H63"}),
        (lambda c: c["likelihood_ratio"].update(k01=4.0), {"H64"}),
        (lambda c: c["likelihood_ratio"].update(k10=1.0), {"H64"}),  # 100 % is too much
    ],
)
def test_each_rule_can_refute(change, failing):
    assert {k for k, v in _after(change).items() if v == "REFUTED"} == failing


def test_rare_exceptions_are_allowed_where_the_rule_says_so():
    assert _after(_some(_fit("from-truth", log_likelihood=-99.8), 32))["H59"] == "CONFIRMED"  # 3 of 96
    assert _after(_some(lambda c: c.update(lost_by_one_gaussian=0.3), 32))["H60"] == "CONFIRMED"
    assert _after(_fit("from-truth", log_likelihood=-99.95))["H59"] == "CONFIRMED"


def test_planned_errors_count_only_where_they_are_small():
    cell = _cell(0, 0)
    cell["truth_scores"]["std_error_of_one_session"] = [1.0, 1.0, 2.0, None, 1.4]
    assert len(fc.planned_squares(cell)) == 3  # 0.204, 0.204, 0.286; not 0.408 and not None
    cell["truth_scores"]["std_error_of_one_session"] = [2.0, 1.0, 1.0, 1.0, 1.0]
    assert len(fc.planned_squares(cell)) == 2  # the start of a session does not count, however well it is known
    assert fc.planned_squares(cell, 0.5)[0] == pytest.approx(0.25)
    # a base setting without any such parameter is left out, not counted as zero
    cells = _grid()
    for c in cells[:3]:
        c["truth_scores"]["std_error_of_one_session"] = [None] * 5
    square = fc.decide(cells)["predictions"]["H63"]["mean_square"]
    assert square["base_settings"] == 31 and square["mean"] == pytest.approx(1.0)
    for c in cells[3:]:
        c["truth_scores"]["std_error_of_one_session"] = [None] * 5
    p = fc.decide(cells)["predictions"]["H63"]
    assert p["verdict"] == "REFUTED" and p["mean_square"]["mean"] is None


def test_decided_against_and_not_decided_are_told_apart():
    def outcome(change):
        cells = _grid()
        for c in cells:
            change(c)
        p = fc.decide(cells)["predictions"]["H65"]
        return p["verdict"], p["test"]["rejected_against_the_prediction"], p["test"]["median"] > 0.0

    assert outcome(lambda c: None) == ("CONFIRMED", False, True)
    assert outcome(_loss("guess", 0.12)) == ("REFUTED", True, False)
    assert outcome(_some(_loss("guess", 0.12), 2))[:2] == ("REFUTED", False)


def test_too_few_base_settings_confirm_no_test_and_no_interval():
    confirmed = {k for k, v in _verdicts(_grid(7)).items() if v == "CONFIRMED"}
    assert confirmed == {"H59", "H60"}  # shares of cells
    k = fc.MIN_CLUSTERS  # the smallest count that can reach Holm's first limit
    assert 2 * 0.5**k <= 0.05 / len(fc.SIGN_TESTS) < 2 * 0.5 ** (k - 1)


@pytest.mark.parametrize("what", ["judge", "score"])
def test_a_failed_control_voids_every_verdict_and_keeps_it_on_record(what):
    cells = _grid()
    if what == "judge":
        cells[5]["judge_error"] = 0.011
    else:
        for c in cells:
            if c["level"] == 2:
                c["truth_scores"]["score"] = [{"mean": 0.1, "std_error": 0.1}, *c["truth_scores"]["score"][1:]]
    d = fc.decide(cells)
    assert not d["control"]["pass"]
    assert sum(t["holm_rejected"] for t in d["control"]["tests"].values()) == (what == "score")
    assert {p["verdict"] for p in d["predictions"].values()} == {"VOID"}
    assert {p["verdict_without_control"] for p in d["predictions"].values()} == {"CONFIRMED"}
    assert ht.forecast_score(d["predictions"]) == {"scored": 0}


def test_a_decision_does_not_change_the_cells():
    cells = _grid()
    before = copy.deepcopy(cells)
    fc.decide(cells)
    fc.describe(cells)
    assert cells == before


# ------------------------------------------------------------------------------- parts of a cell
def test_a_search_stuck_beside_the_top_is_noticed():
    model = hb.model_of(hc.cell_setting(hc.draw_bases(fc.PILOT_SEED)[1], 2))
    train = [(("fast", "reference") * 5, simulate) for simulate in _readings_of(model, ("fast", "reference") * 5, 4)]
    wrong = fc.wrong_guess_of(model, [1, -1, 1, 1, -1])
    fit = hf.fit_hybrid(wrong, train, prior_sd=fc.PRIOR_SD)
    assert abs(fc.found_with_prior(model, wrong, fit, train)) < 0.01
    stuck = copy.copy(fit)
    object.__setattr__(stuck, "model", wrong)
    assert fc.found_with_prior(model, wrong, stuck, train) > 0.1


def test_the_square_of_a_mean_is_estimated_without_the_noise():
    rng = random.Random(8)
    metric = [[2.0, 0.5], [0.5, 1.0]]
    mean = [0.3, -0.2]
    want = 2.0 * 0.09 - 2 * 0.5 * 0.06 + 0.04
    got, errors = [], []
    for _ in range(300):
        vectors = [[m + rng.gauss(0.0, 1.0) for m in mean] for _ in range(20)]
        one = fc.squared_mean(vectors, metric)
        got.append(one["mean"])
        errors.append(one["std_error"])
    middle = fsum(got) / 300
    spread = sqrt(fsum((g - middle) ** 2 for g in got) / 299)
    assert abs(middle - want) < 4.0 * spread / sqrt(300)
    assert spread == pytest.approx(sqrt(fsum(e * e for e in errors) / 300), rel=0.25)
    # by hand: two vectors with one pair
    a, b = [1.0, 2.0], [3.0, -1.0]
    three = fc.squared_mean([a, b, [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])
    assert three["mean"] == pytest.approx((1.0 * 3.0 - 2.0 * 1.0) * 2 / 6)


def test_sessions_planned_over_needed():
    cells = _grid(4)
    out = fc.describe(cells)["sessions_planned_over_needed"]
    assert out["guess"]["k01"]["quantile_50"] == pytest.approx(4.0) and out["guess"]["k01"]["within_a_factor_of_2"] == 0
    assert out["few"]["k10"]["quantile_50"] == pytest.approx(1.0) and out["few"]["k10"]["cells"] == 12
    cells[0]["planned_at"]["few"]["k10"] = None
    assert fc.describe(cells)["sessions_planned_over_needed"]["few"]["k10"]["cells"] == 11


def test_a_planner_without_information_says_none():
    model = hb.model_of(hc.cell_setting(hc.draw_bases(fc.PILOT_SEED)[1], 2))
    got = fc.planned_errors(model, ("fast",) * 6, 3, ("k01", "bias_drift_var"))
    assert got["k01"] > 0.0 and got["prior_one"] is None and set(got) == set(fc.FREE)


def test_loss_and_posterior_error_vanish_at_the_truth_and_only_there():
    model = hb.model_of(hc.cell_setting(hc.draw_bases(fc.PILOT_SEED)[3], 2))
    plan = ("fast", "precise") * 8
    data = [(plan, fc.simulate_session(model, plan, s).readings) for s in range(6)]
    arms = {"same": model, "guess": fc.guess_of(model)}
    loss, posterior = fc.losses(model, arms, data), fc.posterior_errors(model, arms, data)
    assert loss["same"] == {"mean": 0.0, "std_error": 0.0} and posterior["same"] == {"current": 0.0, "written": 0.0}
    assert loss["guess"]["mean"] != 0.0 and posterior["guess"]["current"] > 0.0 < posterior["guess"]["written"]
    direct = [hf.hybrid_log_likelihood(model, [s], width=0.5) for s in data]
    direct = [a - hf.hybrid_log_likelihood(arms["guess"], [s], width=0.5) for a, s in zip(direct, data, strict=True)]
    assert loss["guess"]["mean"] == pytest.approx(fsum(direct) / 6, rel=1e-9)


def test_scores_at_the_truth_have_mean_zero_and_give_the_planned_errors(monkeypatch):
    monkeypatch.setattr(fc, "READINGS", 20)
    model = hb.model_of(hc.cell_setting(hc.draw_bases(fc.PILOT_SEED)[2], 2))
    plan = ("fast", "precise", "reference", "fast", "fast") * 4
    data = [(plan, fc.simulate_session(model, plan, s).readings) for s in range(60)]
    got = fc.scores_at_the_truth(model, data)
    for s in got["score"]:
        assert abs(s["mean"]) < 4.0 * s["std_error"]
    # the information made of the single readings agrees with the public planner on other sessions
    known = hf.session_information(model, plan, sessions=400, seed=5)
    for name, one in zip(fc.FREE, got["std_error_of_one_session"], strict=True):
        assert one == pytest.approx(known.std_error(name, 1), rel=0.5), name
    assert abs(got["bias_square"]) < 0.05 and got["bias_square_std_error"] > 0.0


# -------------------------------------------------------------------------------------- pipeline
def _strip(node):
    """Without what depends on the machine."""
    if isinstance(node, dict):
        return {k: _strip(v) for k, v in node.items() if "seconds" not in k}
    return [_strip(v) for v in node] if isinstance(node, list) else node


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Three pilot settings, ten readings per session, few sessions; run twice, once resumed."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hc, "LONG_REPEAT", 2)
        for name, value in {
            "READINGS": 10,
            "TRAIN": 12,
            "FEW": 6,
            "TEST": 8,
            "POSTERIOR": 3,
            "SCORE": 20,
            "PLANNED": 5,
        }.items():
            mp.setattr(fc, name, value)
        bases = hc.draw_bases(fc.PILOT_SEED)[:3]
        path = tmp_path_factory.mktemp("r44") / "a.journal"
        first = fc.run(fc.PILOT_SEED, bases, path)
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[: len(lines) // 2]))
        second = fc.run(fc.PILOT_SEED, bases, path)
    return first, second


def test_a_resumed_run_gives_the_same_numbers(small):
    first, second = small
    assert _strip(first) == _strip(second)
    json.dumps(first, allow_nan=False)


def test_the_run_is_complete(small):
    out = small[0]
    assert (fc.TRAIN, fc.FEW, fc.TEST, fc.READINGS) == (24, 8, 100, 100)  # the registered ones are back
    assert [(c["base"], c["level"]) for c in out["cells"]] == [(b, k) for b in range(3) for k in fc.LEVELS]
    assert list(out["predictions"]) == IDS and out["status"].startswith("exploration")
    assert out["control"]["largest_error_of_the_judge"] <= fc.TOLERANCE
    for c in out["cells"]:
        assert set(c["loss"]) == set(c["posterior"]) == set(ARMS)
        assert set(c["fits"]) == set(ARMS[:-1]) | {"from-truth", "from-wrong-guess"}
        assert set(c["signs"]) <= {-1, 1} and len(c["signs"]) == 5
        assert c["sessions"] == {
            "train": 12,
            "few": 6,
            "test": 8,
            "posterior": 3,
            "score": 20,
            "planned": 5,
            "readings": 10,
        }
        assert set(c["planned_at"]) == {"guess", "few"}
        assert c["fits"]["merged"]["log_likelihood"] >= c["log_likelihood_of_truth"] - 1e-3
        assert set(c["fits"]["three"]["values"]) == {"k01", "k10", "bias_drift_var"}


def test_a_file_changed_during_the_run_is_noticed(tmp_path, monkeypatch):
    states = iter(({"git_head": "a"}, {"git_head": "b"}))
    monkeypatch.setattr(fc, "provenance", lambda: next(states))
    monkeypatch.setattr(fc, "run_journalled", lambda *a: [])
    with pytest.raises(RuntimeError, match="changed during the run"):
        fc.run(fc.PILOT_SEED, hc.draw_bases(fc.PILOT_SEED)[:1], tmp_path / "j")


def test_streams_never_meet():
    seen, count = set(), 0
    for name in fc.STREAM:
        for index in (0, 63):
            for level in fc.LEVELS:
                for i in (0, 1, 199):
                    seen.add(fc.stream_seed(1, fc.STREAM[name], index, level, i))
                    count += 1
    assert len(seen) == count


def test_the_identity_of_a_run_names_every_module_it_uses():
    files = {p.stem for p in fc._files().values()}
    todo, used = list(fc._files().values()), set()
    for path in todo:
        source = path.read_text(encoding="utf-8")
        used |= set(re.findall(r"^\s*from \.(\w+) import", source, re.M))
        used |= set(re.findall(r"^import ((?:hybrid|run)_\w+) as", source, re.M))
        used |= set(re.findall(r"^from atomic_information_lab\.(\w+) import", source, re.M))
        used |= set(re.findall(r"^from (_\w+|run_journal) import", source, re.M)) - {"__future__"}
    assert "hybrid_ladder" in used and "hybrid_merge" in used and used <= files, used - files
    assert len(fc.identity(1, [])["digests"]) == len(files)


def test_command_line_refuses_an_empty_call_and_two_modes(tmp_path):
    for argv in ([], ["--settings", "--explore", str(tmp_path / "x.json")]):
        with pytest.raises(SystemExit):
            fc.main(argv)


def test_settings_mode_estimates_nothing(capsys, monkeypatch):
    monkeypatch.setattr(fc, "_work", None)
    assert fc.main(["--settings"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["bases"]) == 64 and out["design_digest"] == hc.design_digest(out["bases"])


# ------------------------------------------------------------------- the draft and the exploration
DRAFT = "1033ded"  # third draft: runner and protocol before the exploration, not a registration
EXPLORATION = ROOT / "docs" / "HYBRID_FIT_EXPLORATION.json"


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
    old = _statements(_at_draft("scripts/hybrid_fit_campaign.py"))
    new = _statements((ROOT / "scripts" / "hybrid_fit_campaign.py").read_text(encoding="utf-8"))
    assert list(old) == list(new)
    changed = [k for k in new if new[k] != old[k]]
    assert len(changed) == 1 and "FORECAST" in changed[0]


def test_the_rules_of_the_protocol_are_those_of_the_draft():
    def rows(text):
        return dict(re.findall(r"^\| (H\d\d) \| (.*) \| [0-9.]+ \|$", text, re.M))

    draft, now = _at_draft("docs/HYBRID_FIT_PROTOCOL.md"), _frozen()
    assert rows(draft) == rows(now) and list(rows(now)) == IDS
    for section in (
        "## Model, estimates, scoring",
        "## Design: 64 base settings, three noise levels",
        "## Setting",
        "## The control",
        "## Changes since the first draft",
        "## Changes since the second draft",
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
    assert doc["schema"] == fc.SCHEMA and doc["status"].startswith("exploration")
    assert doc["setting"]["base_seed"] == fc.PILOT_SEED != fc.BASE_SEED
    assert doc["setting"]["bases"] == hc.draw_bases(fc.PILOT_SEED)[: fc.EXPLORE_BASES]
    assert doc["provenance"]["dirty"] is False and doc["provenance"]["git_head"].startswith(DRAFT)
    for key, path in {
        "runner": "scripts/hybrid_fit_campaign.py",
        "hybrid_fit": "src/atomic_information_lab/hybrid_fit.py",
    }.items():
        digest = hashlib.sha256(_at_draft(path).encode("utf-8")).hexdigest()
        assert doc["provenance"]["sha256"][key] == digest, key
    # what estimated in the registered run is what was explored (the module may change after it)
    ran = json.loads((ROOT / "docs" / "HYBRID_FIT_RESULTS.json").read_text(encoding="utf-8"))
    assert ran["provenance"]["sha256"]["hybrid_fit"] == doc["provenance"]["sha256"]["hybrid_fit"]


def test_protocol_quotes_the_exploration_as_stored():
    doc = json.loads(EXPLORATION.read_text(encoding="utf-8"))
    flat = " ".join(_frozen().split())
    d = fc.decide(doc["cells"])  # the registered runner on the stored cells
    c, p = d["control"], d["predictions"]
    assert c["pass"] is doc["control"]["pass"] is True
    largest = max(abs(t["z"]) for t in c["tests"].values())
    assert (
        f"error of the judge {c['largest_error_of_the_judge']:.1e} nats, largest `|z|` of 15 tests {largest:.2f}"
        in flat
    )
    assert f"* H59: {p['H59']['search']['hits']} of 60 cells" in flat
    h60 = p["H60"]
    assert f"* H60: {h60['lost_little']['hits']} and {h60['bias_small']['hits']} of 60 cells" in flat
    for hid in fc.SIGN_TESTS:
        t = p[hid]["test"]
        means = f"mean {t['mean'][t['worse']]:.4f} against {t['mean'][t['better']]:.4f}"
        assert f"* {hid}: {t['as_predicted']} of 20 base settings, {means}" in flat, hid
    for hid, key in (("H62", "loss_over_d_by_2n"), ("H63", "mean_square"), ("H64", "coverage")):
        i = p[hid][key]
        assert f"* {hid}: {i['mean']:.3f} ({i['low']:.3f} to {i['high']:.3f})" in flat, hid
    assert f"expect {fsum(fc.FORECAST.values()):.2f} confirmed predictions of ten" in flat
