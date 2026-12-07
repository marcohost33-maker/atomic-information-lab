"""R37: ``hybrid`` subcommand -- happy paths, scope labels and inputs that must fail with exit code 2."""

import json

import pytest

import atomic_information_lab as ail
from atomic_information_lab.__main__ import main
from atomic_information_lab.hybrid import HYBRID_SCOPE, PARTICLE_SCOPE, exact_filter, simulate_session

PLAN = "fast,fast,precise,reference"


def _run(capsys, *argv):
    assert main(["hybrid", *argv]) == 0
    return json.loads(capsys.readouterr().out)


def test_hybrid_default_is_the_discrete_filter(capsys):
    out = _run(capsys, "--plan", PLAN, "--repeat", "10", "--seed", "3")
    assert out["kind"] == "discrete" and out["particles"] == 256 and out["scope"] == PARTICLE_SCOPE
    assert out["readings"] == 40 and out["seed"] == 3
    assert set(out["simulated_truth"]) == {"initial", "current"}
    assert 0.0 <= out["estimate"]["current"] <= 1.0 and out["estimate"]["lag"] == 16
    assert out["predictive_check"]["n"] == 40 and out["predictive_check"]["reject"] in (True, False)
    assert out == _run(capsys, "--plan", PLAN, "--repeat", "10", "--seed", "3")  # reproducible


def test_hybrid_exact_matches_the_library_and_is_labelled_exact(capsys):
    out = _run(capsys, "--plan", PLAN, "--repeat", "2", "--kind", "exact", "--seed", "5", "--lag", "3")
    plan = tuple(PLAN.split(",")) * 2
    session = simulate_session(ail.HybridModel(), plan, 5)
    trace = exact_filter(ail.HybridModel(), plan, session.readings)
    assert out["scope"] == HYBRID_SCOPE and out["particles"] == 0 and out["resampling_steps"] == 0
    assert out["estimate"]["current"] == pytest.approx(trace.current[-1], abs=1e-12)
    assert out["estimate"]["initial_fixed_lag"] == pytest.approx(trace.initial[2], abs=1e-12)
    assert out["log_likelihood"] == pytest.approx(trace.log_likelihood[-1], abs=1e-12)
    assert out["predictive_check"] is None  # fewer than 30 readings: no check instead of a weak one
    assert out["simulated_truth"] == {"initial": session.initial, "current": session.states[-1]}


@pytest.mark.parametrize("kind", ["optimal", "bootstrap"])
def test_hybrid_sampled_kinds_and_model_options(capsys, kind):
    out = _run(
        capsys,
        *("--plan", PLAN, "--repeat", "8", "--kind", kind, "--particles", "64", "--seed", "2"),
        *("--k01", "0.2", "--k10", "0.3", "--prior-one", "0.3", "--bias-ar", "0.9", "--bias-drift-var", "0.04"),
    )
    assert out["kind"] == kind and out["particles"] == 64
    assert 1.0 <= out["effective_sample_size"]["min"] <= out["effective_sample_size"]["mean"] <= 64.0 + 1e-9


@pytest.mark.parametrize(
    "argv",
    [
        ["--plan", "fast,unknown"],
        ["--plan", ","],
        ["--plan", PLAN, "--repeat", "0"],
        ["--plan", PLAN, "--repeat", "100000"],
        ["--plan", PLAN, "--particles", "1"],
        ["--plan", PLAN, "--seed", "-1"],
        ["--plan", PLAN, "--lag", "0"],
        ["--plan", PLAN, "--prior-one", "1.5"],
        ["--plan", PLAN, "--bias-ar", "2"],
        ["--plan", PLAN, "--bias-prior-var", "-1"],
        ["--plan", "fast", "--repeat", "20", "--kind", "exact"],
    ],
)
def test_hybrid_invalid_values_exit_2(argv, capsys):
    assert main(["hybrid", *argv]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and "horizon range" not in err


@pytest.mark.parametrize("argv", [[], ["--plan", PLAN, "--kind", "residual"], ["--plan", PLAN, "--k01", "nan"]])
def test_hybrid_parser_rejects_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        main(["hybrid", *argv])
    assert exc.value.code == 2


def test_public_names_are_exported():
    for name in (
        "HYBRID_SCOPE",
        "PARTICLE_SCOPE",
        "HybridModel",
        "HybridSession",
        "HybridTrace",
        "simulate_session",
        "exact_filter",
        "particle_filter",
        "fixed_lag_initial",
        "PairedDifference",
        "PredictiveCheck",
        "paired_difference",
        "paired_brier",
        "holm",
        "predictive_check",
        "stream_seed",
    ):
        assert name in ail.__all__ and hasattr(ail, name)
