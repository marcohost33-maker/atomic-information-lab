"""R44: ``hybrid-fit`` and ``hybrid-sessions`` -- happy paths and inputs that must fail with exit code 2."""

import json

import pytest

import atomic_information_lab as ail
from atomic_information_lab.__main__ import main

PLAN = ("fast", "precise", "reference", "fast", "fast") * 4


def _run(capsys, *argv):
    assert main(list(argv)) == 0
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def recorded(tmp_path):
    data = [(PLAN, ail.simulate_session(ail.HybridModel(), PLAN, seed).readings) for seed in range(12)]
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps([{"plan": list(p), "readings": list(ys)} for p, ys in data]), encoding="utf-8")
    return str(path), data


def test_fit_matches_the_library(capsys, recorded):
    path, data = recorded
    out = _run(capsys, "hybrid-fit", "--sessions", path, "--free", "k01, bias_drift_var", "--k01", "0.2")
    f = ail.fit_hybrid(ail.HybridModel(k01=0.2), data, ("k01", "bias_drift_var"))
    assert out["estimates"] == f.values and out["converged"] and out["scope"] == ail.HYBRID_FIT_SCOPE
    assert (out["sessions"], out["readings"], out["at_edge"]) == (12, 240, [])
    interval = ail.likelihood_interval(f, data, "k01")
    assert (out["intervals"]["k01"]["low"], out["intervals"]["k01"]["high"]) == (interval.low, interval.high)
    assert interval.low < out["estimates"]["k01"] < interval.high
    assert out["std_errors_of_coordinates"]["k01"] == f.std_errors[0]


def test_fit_without_intervals_and_open_ends(capsys, recorded):
    path, _data = recorded
    argv = ("hybrid-fit", "--sessions", path, "--free", "bias_drift_var")
    assert _run(capsys, *argv, "--no-intervals")["intervals"] is None
    linear = _run(capsys, *argv, "--likelihood", "linear")
    assert linear["intervals"] is None and linear["std_errors_of_coordinates"] == {"bias_drift_var": None}


def test_an_open_upper_end_is_null_not_infinity(capsys, tmp_path):
    path = tmp_path / "one.json"
    path.write_text('[{"plan": ["fast"], "readings": [0.4]}]', encoding="utf-8")
    out = _run(capsys, "hybrid-fit", "--sessions", str(path), "--free", "k01", "--prior-one", "0.2")
    end = out["intervals"]["k01"]
    assert end["high"] is None and end["high_open"] and end["low"] == 0.0 and end["low_open"]


def test_a_guess_with_a_standard_deviation(capsys, recorded):
    path, data = recorded
    argv = ("hybrid-fit", "--sessions", path, "--free", "k01,prior_one", "--k01", "0.2")
    out = _run(capsys, *argv, "--prior-sd", "0.5")
    f = ail.fit_hybrid(ail.HybridModel(k01=0.2), data, ("k01", "prior_one"), prior_sd=0.5)
    assert out["estimates"] == f.values and out["prior_sd"] == 0.5
    interval = ail.wald_interval(f, "k01")
    got = out["intervals"]["k01"]
    assert (got["low"], got["high"], got["method"]) == (interval.low, interval.high, "wald")
    plain = _run(capsys, *argv)
    assert plain["prior_sd"] is None and plain["intervals"]["k01"]["method"] == "likelihood-ratio"
    assert plain["estimates"]["k01"] < out["estimates"]["k01"] < 0.2


def test_sessions_matches_the_library(capsys):
    argv = ("--plan", "fast,precise,reference,fast,fast", "--repeat", "4", "--target", "0.25", "--simulated", "30")
    out = _run(capsys, "hybrid-sessions", *argv)
    known = ail.session_information(ail.HybridModel(), PLAN, sessions=30)
    assert out["sessions"] == {n: known.sessions_for(n, 0.25) for n in known.free}
    assert out["fewest_possible"] == {"prior_one": 64, "bias_prior_var": 32}
    assert all(out["sessions"][n] >= 0.7 * least for n, least in out["fewest_possible"].items())
    assert out["readings_per_session"] == 20


@pytest.mark.parametrize(
    "content",
    ["{}", "[1]", '[{"plan": ["fast"]}]', '[{"plan": "fast", "readings": [1]}]', "[]", "no json"]
    + ['[{"plan": ["fast"], "readings": [NaN]}]', '[{"plan": ["none"], "readings": [1.0]}]'],
)
def test_bad_session_files_exit_2(content, capsys, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    assert main(["hybrid-fit", "--sessions", str(path)]) == 2
    assert capsys.readouterr().err.startswith("error:")


@pytest.mark.parametrize(
    "argv",
    [
        ["hybrid-fit", "--sessions", "does-not-exist.json"],
        ["hybrid-sessions", "--plan", ""],
        ["hybrid-sessions", "--plan", "fast", "--simulated", "0"],
        ["hybrid-sessions", "--plan", "fast", "--repeat", "0"],
        ["hybrid-sessions", "--plan", "fast", "--free", "k02"],
        ["hybrid-sessions", "--plan", "fast,fast", "--target", "0"],
        ["hybrid-sessions", "--plan", "fast,fast", "--free", "noise:reference"],
    ],
)
def test_invalid_values_exit_2(argv, capsys):
    assert main(argv) == 2
