"""R42/R43: ``hybrid --kind merged`` and ``hybrid-plan`` -- happy paths and inputs that must fail with exit code 2."""

import json

import pytest

import atomic_information_lab as ail
from atomic_information_lab.__main__ import main


def _run(capsys, *argv):
    assert main(list(argv)) == 0
    return json.loads(capsys.readouterr().out)


def test_merged_kind_matches_the_library(capsys):
    argv = ("hybrid", "--plan", "fast,precise,reference", "--repeat", "20", "--kind", "merged", "--seed", "4")
    out = _run(capsys, *argv, "--width", "0.25")
    plan = ("fast", "precise", "reference") * 20
    trace = ail.merged_filter(
        ail.HybridModel(), plan, ail.simulate_session(ail.HybridModel(), plan, 4).readings, width=0.25
    )
    assert (out["kind"], out["scope"], out["particles"]) == ("merged", ail.MERGED_SCOPE, 0)
    assert out["estimate"]["current"] == pytest.approx(trace.current[-1], abs=1e-12)
    assert out["components"] == trace.components[-1]
    assert out == _run(capsys, *argv, "--width", "0.25")
    assert out["log_likelihood"] != _run(capsys, *argv, "--width", "2")["log_likelihood"]


def test_hybrid_plan_answers_what_to_do_next(capsys):
    out = _run(capsys, "hybrid-plan", "--horizon", "2", "--bias-prior-var", "16")
    assert out["next"] == "reference" and out["scope"] == ail.HYBRID_PLAN_SCOPE
    assert out["value"] == min(out["option_values"].values()) and set(out["option_values"]) == {
        "stop",
        "fast",
        "precise",
        "reference",
    }
    later = _run(capsys, "hybrid-plan", "--horizon", "1", "--history", "reference=0.3, fast=1.31", "--k01", "0.02")
    assert later["history"] == [["reference", 0.3], ["fast", 1.31]]
    assert later["belief"]["p_initial_one"] > 0.9


@pytest.mark.parametrize(
    "argv",
    [
        ["hybrid", "--plan", "fast", "--kind", "merged", "--width", "0"],
        ["hybrid-plan", "--horizon", "5"],
        ["hybrid-plan", "--horizon", "-1"],
        ["hybrid-plan", "--history", "fast"],
        ["hybrid-plan", "--history", "fast=nan"],
        ["hybrid-plan", "--history", "fast=one"],
        ["hybrid-plan", "--history", "slow=1.0"],
        ["hybrid-plan", "--alpha", "2"],
        ["hybrid-plan", "--step", "0"],
        ["hybrid-plan", "--bias-ar", "2"],
    ],
)
def test_invalid_values_exit_2(argv, capsys):
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and "horizon range" not in err


def test_public_names_are_exported():
    names = ("MERGED_SCOPE", "merged_filter", "merge_error", "error_bound", "component_limit")
    for name in (*names, "HYBRID_PLAN_SCOPE", "HybridBelief", "HybridPlanner"):
        assert name in ail.__all__ and hasattr(ail, name)
