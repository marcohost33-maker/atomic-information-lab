"""R43: the stored planning figures (docs/HYBRID_PLANNING_RESULTS.json) and the statements made from them."""

import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

import _hybrid_plan_oracle as oracle
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script():
    name = "hybrid_planning"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


STORED = json.loads((ROOT / "docs" / "HYBRID_PLANNING_RESULTS.json").read_text(encoding="utf-8"))
CELLS = {(c["horizon"], c["offset_variance"], c["noise_factor"]): c for c in STORED["cells"]}


def test_the_grid_of_models_is_complete():
    hp = _script()
    want = {(h, v, f) for h in hp.HORIZONS for v in hp.OFFSET_VARIANCES for f in hp.NOISE_FACTORS}
    assert set(CELLS) == want and len(STORED["cells"]) == len(want) == 54
    assert STORED["scope"] == hp.HYBRID_PLAN_SCOPE and STORED["grids"] == hp.GRIDS


def test_derived_columns_follow_from_the_values():
    for c in STORED["cells"]:
        assert c["adaptivity"] == pytest.approx(1.0 - c["optimal"] / c["fixed"], abs=1e-12)
        assert c["price_of_greed"] == pytest.approx(c["greedy"] / c["optimal"] - 1.0, abs=1e-12)
        assert c["price_of_two_steps"] == pytest.approx(c["two_step"] / c["optimal"] - 1.0, abs=1e-12)
    assert STORED["largest_check"] == max(c["check"] for c in STORED["cells"])


def test_every_inequality_of_dynamic_programming_holds():
    for (h, v, f), c in CELLS.items():
        slack = 1e-9 + c["check"] * c["optimal"]
        assert c["optimal"] <= min(c["greedy"], c["two_step"], c["fixed"], STORED["loss_without_reading"]) + slack
        if h <= 2:
            assert c["two_step"] == pytest.approx(c["optimal"], abs=1e-9)
        if h == 1:
            assert c["greedy"] == pytest.approx(c["optimal"], abs=1e-9)
        if h > 1:
            assert c["optimal"] <= CELLS[h - 1, v, f]["optimal"] + slack


@pytest.mark.parametrize("offset_variance, noise_factor", [(0.25, 1.0), (4.0, 0.5), (1 / 64, 2.0)])
def test_stored_cells_reproduce(offset_variance, noise_factor):
    hp = _script()
    got = hp.figures(hp.model_of(offset_variance, noise_factor), 2, hp.GRIDS["fine"])
    want = CELLS[2, offset_variance, noise_factor]
    for key, value in got.items():
        assert want[key] == (pytest.approx(value, rel=1e-9) if isinstance(value, float) else value), key


def test_one_stored_fixed_plan_against_the_independent_integral():
    hp = _script()
    c, m = CELLS[2, 1.0, 1.0], hp.model_of(1.0, 1.0)
    names = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    actions = {a.name: (a.backaction, a.noise_var, a.reads_reference) for a in m.actions}
    params = {**{k: getattr(m, k) for k in names}, "actions": actions}
    energies = {a.name: a.energy for a in m.actions}
    want = oracle.fixed_plan_value(params, (0.5, 0.012, 0.0), energies, tuple(c["fixed_plan"]), (120, 120))
    assert c["fixed"] == pytest.approx(want, rel=1e-5)


# --------------------------------------------------------------------------- the texts say what the file says
def _range(horizon: int, variances, key: str) -> tuple[float, float]:
    values = [CELLS[horizon, v, f][key] for v in variances for f in (0.5, 1.0, 2.0)]
    return min(values), max(values)


SMALL, LARGE = (1 / 64, 1 / 16), (1.0, 4.0, 16.0)


def test_the_readme_table_is_the_file():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = text[text.index("### Planning in the hybrid model") : text.index("## How it is verified")]
    rows = [
        line.strip("| ").split(" | ") for line in text.splitlines() if line.startswith("| 1") or line.startswith("| 4")
    ]
    assert len(rows) == 6
    for row, variance in zip(rows, (1 / 64, 1 / 16, 0.25, 1.0, 4.0, 16.0), strict=True):
        c = CELLS[3, variance, 1.0]
        want = [f"{c['optimal']:.4f}", c["first_action"], *(f"{c[k]:.4f}" for k in ("greedy", "two_step", "fixed"))]
        assert row[1:] == want
        assert float(Fraction(row[0].split()[0])) == variance  # "1/64", "1/4 (default)", "16"


def test_statements_about_accuracy():
    checks = sorted(c["check"] for c in STORED["cells"])
    assert round(checks[-1], 3) == 0.017 and checks[-2] < 0.006


def test_statements_about_the_greedy_rule():
    for (h, v, _f), c in CELLS.items():
        assert c["greedy_first_action"] != "reference"
        if h == 2:
            assert (c["first_action"] == "reference") is (v >= 1.0)
        if v == 16.0:
            assert c["greedy_first_action"] == "stop" and c["greedy"] == 0.25 and c["greedy_readings"] == 0.0
    low, high = _range(2, (1.0, 4.0), "price_of_greed")
    assert (round(low, 3), round(high, 3)) == (0.013, 0.034)
    low, high = _range(2, (16.0,), "optimal")
    assert (round(low, 2), round(high, 2)) == (0.08, 0.16)


def test_statements_about_a_nearly_known_offset_and_doubled_noise():
    two, three = CELLS[2, 1 / 64, 2.0], CELLS[3, 1 / 64, 2.0]
    assert [c["greedy_first_action"] for c in (two, three)] == ["precise", "precise"]
    assert [round(c["price_of_greed"], 2) for c in (two, three)] == [0.17, 0.25]
    others = [c["price_of_greed"] for (_h, v, f), c in CELLS.items() if v < 16.0 and (v, f) != (1 / 64, 2.0)]
    assert max(others) < 0.035


def test_statements_about_three_readings():
    three = {(v, f): c for (h, v, f), c in CELLS.items() if h == 3}
    assert len(three) == 18 and all(c["first_action"] == "fast" for c in three.values())
    for (v, _f), c in three.items():
        assert (c["fixed_plan"] == ["fast", "reference", "fast"]) is (v >= 1 / 16)
        assert c["same_choices"]
    low, high = _range(3, LARGE, "price_of_two_steps")
    assert (round(low, 3), round(high, 3)) == (0.017, 0.029)
    assert _range(3, (*SMALL, 0.25), "price_of_two_steps")[1] < 1e-4


def test_statements_about_adaptivity():
    low, high = _range(3, (*SMALL, 0.25, *LARGE), "adaptivity")
    assert (round(low, 2), round(high, 2)) == (0.02, 0.20)
    assert _range(3, SMALL, "adaptivity")[0] > _range(3, (0.25, *LARGE), "adaptivity")[1]
    assert _range(2, LARGE, "adaptivity")[1] < 1e-3


def test_reading_first_beats_calibrating_first_with_three_readings():
    hp = _script()
    p = hp.HybridPlanner(hp.model_of(1.0, 1.0), **hp.GRIDS["coarse"])
    values = p.action_values(horizon=3)
    assert min(values, key=values.get) == "fast"
    assert values["reference"] / values["fast"] - 1.0 == pytest.approx(0.029, abs=5e-4)
