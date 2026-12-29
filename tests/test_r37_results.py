"""R37: the registered campaign results, their reproduction and the exploratory long run.

Five independent lines of evidence about ``docs/HYBRID_RESULTS.json``:

* every verdict follows from the stored numbers by the registered rules, re-applied here with
  code that shares nothing with the runner (own Holm procedure, own normal tail);
* the three N = 16 cells of campaign A are recomputed from the current package with the
  registered seed (all 2000 sessions) and agree with the stored figures;
* a stored re-run of the unchanged runner at the registration commit itself has the same number
  in every field except the run times;
* the files hashed into the results are the files of the registration commit (from git);
* the ``r37`` chain passes the fail-closed verifier, and every way of breaking the chain that is
  tried here makes it fail.

The exploratory long run (``docs/HYBRID_LONG_RUN.json``, post hoc) is checked for its label, for
the statements the README makes about it, and by re-running its script at a small scale.
"""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from math import erfc, exp, fsum, sqrt
from pathlib import Path

import pytest

from atomic_information_lab.hybrid import (
    DEFAULT_HYBRID_MODEL,
    PARTICLE_SCOPE,
    exact_filter,
    particle_filter,
    simulate_session,
)
from atomic_information_lab.paired import stream_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/HYBRID_PROTOCOL.md"
RESULTS = "docs/HYBRID_RESULTS.json"
RUNNER = "scripts/hybrid_campaigns.py"
REGISTRATION = "4d37fd351c6a2eb8c318f4ecd284ef0257aca282"
RUN_COMMIT = "ba24cec25ff0c7825ea9acb3a685a798edfe2b79"
REGISTERED_HASHES = {
    "sha256_protocol": PROTOCOL,
    "sha256_runner": RUNNER,
    "sha256_hybrid": "src/atomic_information_lab/hybrid.py",
    "sha256_paired": "src/atomic_information_lab/paired.py",
}
VERDICTS = {f"H{i}": "CONFIRMED" for i in range(1, 17)}
CELLS = tuple(f"{kind}-{n}" for n in (16, 64, 256) for kind in ("bootstrap", "optimal", "discrete"))
Z95 = 1.959963984540054


def _stored():
    return json.loads((ROOT / RESULTS).read_text(encoding="utf-8"))


def _holm(p_values, alpha=0.05):
    """Holm's step-down procedure, written out again (not imported from the package)."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    rejected = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        rejected[i] = True
    return rejected


def _all_positive_and_rejected(tests):
    names = sorted(tests)
    rejected = _holm([tests[n]["p_value"] for n in names])
    return all(rejected) and all(tests[n]["difference"] > 0 for n in names)


def _paired_blocks(node):
    """Every stored paired difference (a dict with difference, std_error, low, high, p_value)."""
    if isinstance(node, dict):
        if {"difference", "std_error", "low", "high", "p_value"} <= set(node):
            yield node
        else:
            for child in node.values():
                yield from _paired_blocks(child)


# ------------------------------------------------------------------ shape and scope
def test_results_carry_scope_setting_and_all_sixteen_predictions():
    r = _stored()
    assert r["schema"] == "ail-hybrid-campaigns-v1" and r["scope"] == PARTICLE_SCOPE
    st = r["setting"]
    assert st["base_seed"] == 20261207 and st["scale"] == 1.0
    assert st["sessions"] == {"A": 2000, "B": 500, "C": 400}
    assert [r["campaigns"][c]["sessions"] for c in "ABC"] == [2000, 500, 400]
    assert [r["campaigns"][c]["readings"] for c in "ABC"] == [10, 200, 200]
    assert list(r["predictions"]) == [f"H{i}" for i in range(1, 17)]
    assert all(p["verdict"] in ("CONFIRMED", "REFUTED") for p in r["predictions"].values())
    assert set(r["campaigns"]["A"]["mse_current"]) == set(CELLS) == set(r["campaigns"]["B"]["cells"])


def test_stored_verdicts_are_the_documented_ones():
    assert {k: v["verdict"] for k, v in _stored()["predictions"].items()} == VERDICTS


# ------------------------------------------------------------------ rules re-applied to the stored numbers
def test_every_verdict_follows_from_the_stored_numbers_by_the_registered_rules():
    r = _stored()
    p, camp = r["predictions"], r["campaigns"]
    sampled = [c for c in CELLS if not c.startswith("discrete")]
    limit_h12 = 0.05 + 3 * sqrt(0.05 * 0.95 / 400)
    assert limit_h12 == pytest.approx(0.0827, abs=5e-5)

    # the families are exactly the ones the protocol names
    assert set(p["H1"]["tests"]) == {
        "optimal-minus-discrete-16",
        "optimal-minus-discrete-64",
        "optimal-minus-discrete-256",
        "bootstrap-minus-optimal-16",
    }
    assert set(p["H2"]["mse_factors"]) == {
        "bootstrap-16-to-64",
        "bootstrap-64-to-256",
        "optimal-16-to-64",
        "optimal-64-to-256",
    }
    assert set(p["H3"]["likelihood_ratio"]) == set(CELLS) == set(p["H4"]["identity_gap"])
    assert set(p["H5"]["ess_ratio"]) == set(sampled)
    assert set(p["H6"]["last_minus_second_quarter"]) == {c for c in CELLS if not c.endswith("-16")}
    assert (
        set(p["H7"]["tests"])
        == {"bootstrap-minus-optimal-16", "optimal-minus-discrete-16"}
        == set(p["H8"]["identity_gap"])
    )
    assert set(p["H9"]["tests"]) == {"bootstrap-64", "optimal-64"}
    assert set(p["H12"]["rejection_rates"]) == {"nominal-discrete-64", "nominal-optimal-256", "nominal-bootstrap-256"}
    assert set(p["H13"]["rejection_rates"]) == {"more_drift", "noise_x2", "jump_1.5"}
    assert set(p["H14"]["rejection_rates"]) == {"more_dynamics", "jump_0.5"}
    assert set(p["H15"]["nominal_minus_informed"]) == {"more_dynamics", "more_drift", "noise_x2"}

    h10 = p["H10"]["last_minus_lag"]
    h16 = p["H16"]["jumped_minus_unjumped"]
    derived = {
        "H1": _all_positive_and_rejected(p["H1"]["tests"]),
        "H2": all(f >= 2.5 for f in p["H2"]["mse_factors"].values()),
        "H3": all(abs(v["mean"] - 1.0) <= 3.5 * v["std_error"] for v in p["H3"]["likelihood_ratio"].values()),
        "H4": all(abs(v["mean"]) <= 3.5 * v["std_error"] for v in p["H4"]["identity_gap"].values()),
        "H5": all(0.8 <= v <= 1.25 for v in p["H5"]["ess_ratio"].values()),
        "H6": all(v["high"] < 0.01 for v in p["H6"]["last_minus_second_quarter"].values()),
        "H7": _all_positive_and_rejected(p["H7"]["tests"]),
        "H8": all(abs(v["mean"]) <= 3.5 * v["std_error"] for v in p["H8"]["identity_gap"].values()),
        "H9": _all_positive_and_rejected(p["H9"]["tests"]),
        "H10": -0.005 < h10["low"] and h10["high"] < 0.005,
        "H11": p["H11"]["mean_abs_change_after_lag"] < 0.002,
        "H12": all(v <= limit_h12 for v in p["H12"]["rejection_rates"].values()),
        "H13": all(v >= 0.8 for v in p["H13"]["rejection_rates"].values()),
        "H14": p["H14"]["rejection_rates"]["more_dynamics"] < 0.6 and p["H14"]["rejection_rates"]["jump_0.5"] < 0.2,
        "H15": _all_positive_and_rejected(p["H15"]["nominal_minus_informed"]),
        "H16": h16["difference"] > 0 and h16["p_value"] < 0.05,
    }
    assert {k: ("CONFIRMED" if ok else "REFUTED") for k, ok in derived.items()} == {
        k: v["verdict"] for k, v in p.items()
    }

    # the figures a rule reads are the figures the campaigns report
    mse = camp["A"]["mse_current"]
    for name, factor in p["H2"]["mse_factors"].items():
        kind, a, _, b = name.split("-")
        assert factor == pytest.approx(mse[f"{kind}-{a}"] / mse[f"{kind}-{b}"], rel=1e-12)
    cells = camp["B"]["cells"]
    for cell, ratio in p["H5"]["ess_ratio"].items():
        assert ratio == pytest.approx(cells[cell]["ess_last_quarter"] / cells[cell]["ess_first_quarter"], rel=1e-12)
    for name, rate in (p["H12"]["rejection_rates"] | p["H13"]["rejection_rates"] | p["H14"]["rejection_rates"]).items():
        assert rate == camp["C"]["rejection_rates"][name]
        assert rate * 400 == pytest.approx(round(rate * 400), abs=1e-9)  # a count of sessions
    for name, v in p["H8"]["identity_gap"].items():
        a, b = name.split("-minus-")
        b = b.replace("-16", "")
        assert v["mse_difference"] == pytest.approx(
            cells[f"{a}-16"]["mse_current_all"] - cells[f"{b}-16"]["mse_current_all"], rel=1e-9
        )
        # Brier difference = MSE difference + gap, sample by sample, so also in the means
        assert p["H7"]["tests"][name]["difference"] == pytest.approx(v["mse_difference"] + v["mean"], abs=1e-12)


def test_stored_intervals_and_p_values_are_consistent_with_their_standard_errors():
    blocks = list(_paired_blocks(_stored()))
    assert len(blocks) >= 30
    for b in blocks:
        assert b["low"] == pytest.approx(b["difference"] - Z95 * b["std_error"], abs=1e-12)
        assert b["high"] == pytest.approx(b["difference"] + Z95 * b["std_error"], abs=1e-12)
        if b["std_error"] > 0:
            assert b["p_value"] == pytest.approx(
                erfc(abs(b["difference"]) / b["std_error"] / sqrt(2)), rel=1e-9, abs=1e-300
            )


# ------------------------------------------------------------------ reproduction from the current code
def test_campaign_a_cells_with_sixteen_particles_reproduce_from_the_current_code():
    """All 2000 registered sessions of campaign A, exact filter and the three N = 16 filters.

    Written from the protocol (streams ``(base, 1, i)`` for sessions and ``(base, 1, 1000 + k, i)``
    for cell ``k``), not by calling the runner. Guards the stored figures against any later change
    of the package; campaigns B and C are not recomputed here (minutes, see FINDINGS).
    """
    r = _stored()
    base, plan = r["setting"]["base_seed"], tuple(r["setting"]["short_plan"])
    model = DEFAULT_HYBRID_MODEL
    kinds = ("bootstrap", "optimal", "discrete")  # cells 0, 1, 2
    sq = {k: [] for k in kinds}
    ratio = {k: [] for k in kinds}
    gap = {k: [] for k in kinds}
    for i in range(r["campaigns"]["A"]["sessions"]):
        s = simulate_session(model, plan, stream_seed(base, 1, i))
        exact = exact_filter(model, plan, s.readings)
        p, x = exact.current[-1], s.states[-1]
        for k, kind in enumerate(kinds):
            t = particle_filter(
                model, plan, s.readings, particles=16, kind=kind, seed=stream_seed(base, 1, 1000 + k, i)
            )
            q = t.current[-1]
            sq[kind].append((p - q) ** 2)
            ratio[kind].append(exp(t.log_likelihood[-1] - exact.log_likelihood[-1]))
            gap[kind].append((x - q) ** 2 - (x - p) ** 2 - (p - q) ** 2)
    n = len(sq["discrete"])
    for kind in kinds:
        cell = f"{kind}-16"
        assert fsum(sq[kind]) / n == pytest.approx(r["campaigns"]["A"]["mse_current"][cell], rel=1e-6)
        assert fsum(ratio[kind]) / n == pytest.approx(
            r["predictions"]["H3"]["likelihood_ratio"][cell]["mean"], rel=1e-6
        )
        assert fsum(gap[kind]) / n == pytest.approx(r["predictions"]["H4"]["identity_gap"][cell]["mean"], abs=1e-9)
    d = [a - b for a, b in zip(sq["optimal"], sq["discrete"], strict=True)]
    assert fsum(d) / n == pytest.approx(
        r["predictions"]["H1"]["tests"]["optimal-minus-discrete-16"]["difference"], rel=1e-6
    )


def _leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _leaves(value, f"{path}[{i}]")
    else:
        yield path, node


def test_run_at_the_registration_commit_gave_the_same_numbers():
    """The commit between registration and run (CLI, exports, mutants) changed no number: the
    unchanged runner at the registration commit itself reproduces every stored value."""
    registered_run = json.loads((ROOT / "docs" / "HYBRID_RESULTS_AT_REGISTRATION.json").read_text(encoding="utf-8"))
    stored = _stored()
    assert registered_run["provenance"]["git_head"] == REGISTRATION and registered_run["provenance"]["dirty"] is False
    for key in REGISTERED_HASHES:
        assert registered_run["provenance"][key] == stored["provenance"][key]
    machine = ("/provenance/", "/wall_seconds_machine_dependent/", "/timing_seconds_per_session/")
    a = {path: v for path, v in _leaves(stored) if not any(m in path for m in machine)}
    b = {path: v for path, v in _leaves(registered_run) if not any(m in path for m in machine)}
    assert len(a) >= 450 and a == b
    # and the excluded fields are exactly provenance and run times
    assert len(dict(_leaves(stored))) - len(a) == 8 + 3 + 10


# ------------------------------------------------------------------ exploratory long run (post hoc)
def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _long_run():
    return json.loads((ROOT / "docs" / "HYBRID_LONG_RUN.json").read_text(encoding="utf-8"))


def test_long_run_is_labelled_exploratory_and_uses_its_own_seed():
    r, script = _long_run(), _load_script("hybrid_long_run")
    assert r["status"] == script.STATUS == "exploratory, post hoc, not pre-registered"
    assert r["scope"] == PARTICLE_SCOPE and r["provenance"]["dirty"] is False
    st = r["setting"]
    assert st["base_seed"] == script.BASE_SEED != _stored()["setting"]["base_seed"]
    assert (st["sessions"], st["readings"], st["block"]) == (40, 2000, 200)
    assert st["cells"] == [f"{kind}-{n}" for kind, n in script.CELLS] and st["reference"] == "discrete-1024"


def test_long_run_supports_the_statements_made_about_it():
    r = _long_run()
    cells = r["cells"]
    for name, cell in cells.items():
        assert len(cell["mse_current_by_block"]) == len(cell["ess_by_block"]) == 10
        # no significant growth of the error between block 2 and block 10, for any filter
        trend = cell["last_block_minus_second_block"]
        assert trend["low"] < 0.0 < trend["high"], name
        # the fixed lag is closer to the reference than the ancestry estimate, for every filter
        assert cell["mse_initial_lag"] < cell["mse_initial_last"] / 10, name
    for name in ("optimal-256", "bootstrap-256"):
        ess = cells[name]["ess_by_block"]
        assert max(ess) / min(ess) < 1.02, name
    assert [
        cells[c]["initial_collapsed_share"] for c in ("discrete-64", "discrete-16", "optimal-256", "bootstrap-256")
    ] == (pytest.approx([0.35, 0.825, 0.7, 0.925]))
    sampled = min(min(cells[c]["mse_current_by_block"]) for c in ("optimal-256", "bootstrap-256"))
    assert max(cells["discrete-64"]["mse_current_by_block"]) < sampled / 20
    assert cells["bootstrap-256"]["loglik_error_mean"] < -2.0 and abs(cells["discrete-64"]["loglik_error_mean"]) < 0.01
    ref = r["reference"]
    assert ref["calibration"]["low"] < 0.0 < ref["calibration"]["high"]
    rates = [ref["check_rejection_rate"], *(cells[c]["check_rejection_rate"] for c in cells)]
    assert rates == pytest.approx([2 / 40, 3 / 40, 2 / 40, 2 / 40, 2 / 40])


def test_long_run_script_reruns_at_small_scale():
    script = _load_script("hybrid_long_run")
    kw = {
        "sessions": 30,
        "repeat": 20,
        "block": 20,
        "cells": (("discrete", 8), ("discrete", 32)),
        "reference": ("discrete", 128),
    }
    a, b = script.run(**kw), script.run(**kw)
    a.pop("provenance"), b.pop("provenance")
    assert a == b and a["status"] == script.STATUS and a["setting"]["readings"] == 80
    assert set(a["cells"]) == {"discrete-8", "discrete-32"}
    assert all(len(c["mse_current_by_block"]) == 4 for c in a["cells"].values())
    # plumbing: the error is measured against the reference and falls with the number of particles
    coarse, fine = (sum(a["cells"][c]["mse_current_by_block"]) for c in ("discrete-8", "discrete-32"))
    assert 0.0 < fine < coarse / 10
    with pytest.raises(ValueError):
        script.run(sessions=30, repeat=15, block=20)  # three blocks


# ------------------------------------------------------------------ registration chain (from git)
def _git(*args, repo=ROOT, check=False):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=check)


def _git_has(rev):
    if shutil.which("git") is None:
        return False
    return _git("cat-file", "-e", f"{rev}^{{commit}}").returncode == 0


needs_history = pytest.mark.skipif(
    not (_git_has(REGISTRATION) and _git_has(RUN_COMMIT)),
    reason="needs git history with the R37 registration (CI: fetch-depth 0)",
)


@needs_history
def test_results_were_produced_by_the_registered_files():
    """The run happened on a clean tree at a descendant of the registration commit in which every
    hashed file is still the registered one, and the protocol was only extended below its rules."""
    prov = _stored()["provenance"]
    assert prov["git_head"] == RUN_COMMIT and prov["dirty"] is False
    assert _git("merge-base", "--is-ancestor", REGISTRATION, RUN_COMMIT).returncode == 0

    def at(rev, path):
        return _git("show", f"{rev}:{path}", check=True).stdout

    for key, path in REGISTERED_HASHES.items():
        assert hashlib.sha256(at(REGISTRATION, path)).hexdigest() == prov[key], path
        assert at(RUN_COMMIT, path) == at(REGISTRATION, path), path
    # every module the runner loads, not only the hashed ones, is unchanged between the two commits
    changed = _git("diff", "--name-only", REGISTRATION, RUN_COMMIT, check=True).stdout.decode().split()
    package = [f for f in changed if f.startswith("src/")]
    assert sorted(package) == ["src/atomic_information_lab/__init__.py", "src/atomic_information_lab/__main__.py"]
    registered = at(REGISTRATION, PROTOCOL).decode("utf-8")
    assert (ROOT / PROTOCOL).read_text(encoding="utf-8").startswith(registered)
    for rev in (REGISTRATION, RUN_COMMIT):
        assert _git("cat-file", "-e", f"{rev}:{RESULTS}").returncode != 0


def _load_verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_preregistration", ROOT / "scripts" / "verify_preregistration.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_history
def test_verifier_passes_the_r37_chain_and_all_covers_it():
    vp = _load_verifier()
    assert list(vp.CHAINS) == ["r29", "r33", "r34", "r37", "r38", "r39", "r40", "r41", "r42", "r44", "r45", "r46"]
    rep = vp.verify_chain(ROOT, "r37")
    assert rep["all_pass"], {k: v["pass"] for k, v in rep["checks"].items()}
    assert rep["registration_commit"] == REGISTRATION and not rep["not_checked"]
    c4 = rep["checks"]["C4_registered_code_unchanged_at_run"]
    assert {RUNNER, PROTOCOL, *REGISTERED_HASHES.values(), "tests/_hybrid_oracle.py"} <= set(c4["registered_files"])
    assert not c4["registered_files_changed"]
    c5 = rep["checks"]["C5_setting_matches_protocol"]
    assert c5["protocol"] == {
        "base_seed": 20261207,
        "sessions_a": 2000,
        "sessions_b": 500,
        "sessions_c": 400,
        "readings_short": 10,
        "readings_long": 200,
        "lag": 16,
        "level": 0.05,
    }
    assert vp.main(["--chain", "r37"]) == 0


def test_protocol_setting_parser_reads_the_frozen_part_only():
    vp = _load_verifier()
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    assert vp.r37_protocol_setting(text)["sessions_b"] == 500
    with pytest.raises(ValueError):
        vp.r37_protocol_setting(text.replace("\n## Deviations", "\n## Changes"))
    with pytest.raises(ValueError):
        vp.r37_protocol_setting(text.replace("| fixed lag | 16 |", "| lag | 16 |"))
    # a row repeated below the frozen part does not count
    moved = text.replace("| fixed lag | 16 |\n", "") + "\n| fixed lag | 16 |\n"
    with pytest.raises(ValueError):
        vp.r37_protocol_setting(moved)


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


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_r37_chain_does_not_depend_on_the_line_endings_of_the_protocol(tmp_path):
    """A protocol committed with CRLF line endings (a Windows checkout without conversion) carries
    the same setting. Found by the Windows CI job: the first parser anchored its rows with ``$``."""
    vp = _load_verifier()
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    proto = text[: text.index("\n## Deviations")] + "\n## Deviations\n\n(none yet)\n"
    crlf = proto.replace("\n", "\r\n")
    assert "\r\n" in crlf and vp.r37_protocol_setting(crlf) == vp.r37_protocol_setting(proto)
    steps = [
        {PROTOCOL: crlf, RUNNER: "x = 1\r\n"},
        {RESULTS: json.dumps(_stored())},
        {PROTOCOL: crlf + "\r\n## Outcome\r\n\r\nok\r\n"},
    ]
    shas = _fabricate(tmp_path, steps)
    c = vp.CHAINS["r37"]
    rep = vp.verify(tmp_path, shas[0], "HEAD", c["protocol"], c["results"], c["setting"])
    assert rep["all_pass"], {k: v for k, v in rep["checks"].items() if not v["pass"]}


def _edited(results, **changes):
    out = json.loads(json.dumps(results))
    for dotted, value in changes.items():
        node = out
        *path, last = dotted.split("__")
        for key in path:
            node = node[key]
        if value is None:
            del node[last]
        else:
            node[last] = value
    return json.dumps(out)


CONTROLS = {
    "none": None,
    "results_with_protocol": "C1_protocol_registered_before_results",
    "frozen_edit": "C3_frozen_protocol_unchanged",
    "runner_edit": "C4_registered_code_unchanged_at_run",
    "module_edit": "C4_registered_code_unchanged_at_run",
    "other_seed": "C5_setting_matches_protocol",
    "scaled_run": "C5_setting_matches_protocol",
    "fewer_sessions_run": "C5_setting_matches_protocol",
    "prediction_missing": "C5_setting_matches_protocol",
    "protocol_row_edit": "C3_frozen_protocol_unchanged",
}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("broken", sorted(CONTROLS))
def test_r37_chain_negative_controls(tmp_path, broken):
    """A fabricated history with one defect each: the verifier must fail, and at the expected check."""
    vp = _load_verifier()
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    proto = text[: text.index("\n## Deviations")] + "\n## Deviations\n\n(none yet)\n"
    res = _stored()
    good = json.dumps(res)
    P, R, S, M = PROTOCOL, RESULTS, RUNNER, "src/atomic_information_lab/hybrid.py"
    first = {P: proto, S: "x = 1\n", M: "y = 1\n"}
    outcome = {P: proto + "\n## Outcome\n\nok\n"}
    steps = {
        "none": [first, {R: good}, outcome],
        "results_with_protocol": [{**first, R: good}],
        "frozen_edit": [first, {R: good}, {P: proto.replace("N >= 64", "N >= 256", 1)}],
        "runner_edit": [first, {R: good, S: "x = 2\n"}],
        "module_edit": [first, {M: "y = 2\n"}, {R: good}],
        "other_seed": [first, {R: _edited(res, setting__base_seed=900004)}],
        "scaled_run": [first, {R: _edited(res, setting__scale=0.08)}],
        "fewer_sessions_run": [first, {R: _edited(res, campaigns__B__sessions=40)}],
        "prediction_missing": [first, {R: _edited(res, predictions__H14=None)}],
        "protocol_row_edit": [
            first,
            {R: good, P: proto.replace("| sessions campaign B | 500 |", "| sessions campaign B | 40 |")},
        ],
    }[broken]
    shas = _fabricate(tmp_path, steps)
    c = vp.CHAINS["r37"]
    rep = vp.verify(tmp_path, shas[0], "HEAD", c["protocol"], c["results"], c["setting"])
    failed = sorted(k for k, v in rep["checks"].items() if not v["pass"])
    if CONTROLS[broken] is None:
        assert rep["all_pass"] and not failed, {k: v for k, v in rep["checks"].items() if not v["pass"]}
    else:
        assert not rep["all_pass"] and CONTROLS[broken] in failed, failed
