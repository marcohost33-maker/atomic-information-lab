"""R44: the registered run "estimating the hybrid model" -- verdicts, control, provenance, chain.

Independent lines of evidence about ``docs/HYBRID_FIT_RESULTS.json``:

* values per base setting, sign tests, Holm, intervals, shares, control and verdicts are derived again from the
  per-cell figures with code that shares nothing with the runner or with the package's statistics (exact rational
  arithmetic for the binomial tails);
* the stored base settings are the ones printed in the protocol before the run;
* one cell is recomputed from the registered streams, its likelihood ratios with another search;
* the run happened at the registration commit on a clean tree with its files (from git);
* the ``r44`` chain passes the fail-closed verifier and fails at C5 for every way of breaking it tried here.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from math import comb, erfc, fsum, isfinite, log, sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/HYBRID_FIT_PROTOCOL.md"
RESULTS = "docs/HYBRID_FIT_RESULTS.json"
REGISTRATION = "0" * 40
RESULTS_COMMIT = "0" * 40
MODULE = "src/atomic_information_lab"
FILES = {
    "protocol": PROTOCOL,
    "runner": "scripts/hybrid_fit_campaign.py",
    "r38_runner": "scripts/hybrid_blind.py",
    "r39_runner": "scripts/hybrid_ladder.py",
    "r40_runner": "scripts/hybrid_transfer.py",
    "r41_runner": "scripts/hybrid_contest.py",
    "r42_runner": "scripts/hybrid_merge_campaign.py",
    "journal": "scripts/run_journal.py",
    "point_mass_filter": "tests/_hybrid_grid.py",
    "estimation": f"{MODULE}/estimation.py",
    "gaussian": f"{MODULE}/gaussian.py",
    "hybrid": f"{MODULE}/hybrid.py",
    "hybrid_fit": f"{MODULE}/hybrid_fit.py",
    "hybrid_merge": f"{MODULE}/hybrid_merge.py",
    "identifiability": f"{MODULE}/identifiability.py",
    "likelihood_profile": f"{MODULE}/likelihood_profile.py",
    "model": f"{MODULE}/model.py",
    "paired": f"{MODULE}/paired.py",
}
SEED = 4420261228
NAMES = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var")
IDS = [f"H{i}" for i in range(59, 69)]
# this file is older than the results; without them there is nothing to check (the line goes with the outcome commit)
if not (ROOT / RESULTS).exists():
    pytest.skip("the registered run has not produced its results yet", allow_module_level=True)


def _stored() -> dict:
    return json.loads((ROOT / RESULTS).read_text(encoding="utf-8"))


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------- the rules, written again
def _sign_p(positive: int, negative: int) -> Fraction:
    m = positive + negative
    tail = sum(comb(m, j) for j in range(min(positive, negative) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**m))


def _holm(p_values: list, alpha) -> list[bool]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    out = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        out[i] = True
    return out


def _by_base(r: dict, value) -> dict[int, float]:
    """Mean of ``value(cell)`` over the cells of a base setting for which it is not None."""
    groups: dict[int, list[float]] = {}
    for c in r["cells"]:
        v = value(c)
        if v is not None:
            groups.setdefault(c["base"], []).append(v)
    return {b: fsum(v) / len(v) for b, v in groups.items()}


def _interval(values: dict[int, float]) -> tuple[float, float, float]:
    x = list(values.values())
    mean = fsum(x) / len(x)
    half = 1.959963984540054 * sqrt(fsum((v - mean) ** 2 for v in x) / (len(x) - 1) / len(x))
    return mean, mean - half, mean + half


def _coordinate(name: str, value: float) -> float:
    return log(value / (1.0 - value)) if name == "prior_one" else log(value)


def _loss(worse: str, better: str):
    return lambda c: c["loss"][worse]["mean"] - c["loss"][better]["mean"]


TESTS = {
    "H61": _loss("linear", "merged"),
    "H65": _loss("merged", "guess"),
    "H66": lambda c: c["posterior"]["merged"]["written"] - c["posterior"]["guess"]["written"],
    "H67": _loss("merged", "wrong-guess"),
    "H68": _loss("three", "guess"),
}


def _squares(c: dict) -> float | None:
    """Mean of ((estimate - truth) / planned standard error of 24 sessions)**2, rates and drift, error at most 0.3."""
    out = []
    for name, one in zip(NAMES, c["truth_scores"]["std_error_of_one_session"], strict=True):
        if name in ("k01", "k10", "bias_drift_var") and one is not None and one**2 <= 24 * 0.09:
            gap = _coordinate(name, c["fits"]["merged"]["values"][name]) - _coordinate(name, c["truth"][name])
            out.append(gap**2 * 24 / one**2)
    return fsum(out) / len(out) if out else None


def _control(r: dict) -> tuple[bool, float]:
    ps, largest = [], 0.0
    for level in (0, 2, 4):
        rows = [c["truth_scores"] for c in r["cells"] if c["level"] == level]
        assert len(rows) == 64
        for j in range(5):
            total = fsum(t["score"][j]["mean"] for t in rows)
            spread = sqrt(fsum(t["score"][j]["std_error"] ** 2 for t in rows))
            largest = max(largest, abs(total / spread))
            ps.append(erfc(abs(total / spread) / sqrt(2.0)))
    return max(c["judge_error"] for c in r["cells"]) <= 0.01 and not any(_holm(ps, 0.01)), largest


def _confirmed(r: dict) -> dict[str, bool]:
    cells, n = r["cells"], len(r["cells"])
    out = {}

    def enough(hits: int) -> bool:
        return 100 * hits >= 95 * n

    tops = [
        max(c["fits"][k]["log_likelihood"] for k in ("from-truth", "from-wrong-guess"))
        - c["fits"]["one-gaussian"]["log_likelihood"]
        for c in cells
    ]
    held = [min(c["likelihood_ratio"].values()) for c in cells]  # negative: a search with one value held got higher
    flags = [c["fits"]["merged"]["converged"] for c in cells]
    prior = [c["found_with_prior"] for c in cells]
    good = [t <= 0.1 and p <= 0.1 and h >= -0.2 and f for t, p, h, f in zip(tops, prior, held, flags, strict=True)]
    out["H59"] = enough(sum(good))
    out["H60"] = enough(sum(c["lost_by_one_gaussian"] <= 0.25 for c in cells)) and enough(
        sum(b is not None and b <= 0.005 for b in (c["truth_scores"]["bias_square"] for c in cells))
    )
    counts = {}
    for hid, value in TESTS.items():
        v = _by_base(r, value).values()
        counts[hid] = (sum(x > 0 for x in v), sum(x < 0 for x in v))
    rejected = _holm([_sign_p(*c) for c in counts.values()], Fraction(1, 20))
    for (hid, (up, down)), no in zip(counts.items(), rejected, strict=True):
        out[hid] = no and up > down and up + down >= 8
    for hid, value, low, high in (
        ("H62", lambda c: c["loss"]["merged"]["mean"] * 48 / 5, 0.8, 1.4),
        ("H63", _squares, 0.8, 1.5),
        ("H64", lambda c: sum(v <= 3.841458820694124 for v in c["likelihood_ratio"].values()) / 5, 0.92, 0.985),
    ):
        values = _by_base(r, value)
        _mean, a, b = _interval(values)
        out[hid] = len(values) >= 30 and low <= a and b <= high
    return dict(sorted(out.items()))


def test_every_verdict_follows_from_the_cells_by_the_registered_rules():
    r = _stored()
    passed, _largest = _control(r)
    assert passed is r["control"]["pass"]
    want = {hid: "VOID" if not passed else "CONFIRMED" if ok else "REFUTED" for hid, ok in _confirmed(r).items()}
    assert {hid: p["verdict"] for hid, p in r["predictions"].items()} == want
    assert list(want) == IDS


def test_the_stored_tests_and_intervals_are_those_of_the_cells():
    r = _stored()
    ps = []
    for hid, value in TESTS.items():
        t, v = r["predictions"][hid]["test"], sorted(_by_base(r, value).values())
        up, down = sum(x > 0 for x in v), sum(x < 0 for x in v)
        assert (t["base_settings"], t["as_predicted"], t["against"]) == (64, up, down)
        assert t["p_value"] == pytest.approx(float(_sign_p(up, down)), rel=1e-12)
        assert t["median"] == pytest.approx((v[31] + v[32]) / 2, rel=1e-9)
        ps.append(_sign_p(up, down))
        assert t["rejected_against_the_prediction"] is (t["holm_rejected"] and down > up and up + down >= 8)
    assert [r["predictions"][h]["test"]["holm_rejected"] for h in TESTS] == _holm(ps, Fraction(1, 20))
    for hid, key, value in (
        ("H62", "loss_over_d_by_2n", lambda c: c["loss"]["merged"]["mean"] * 48 / 5),
        ("H63", "mean_square", _squares),
        ("H64", "coverage", lambda c: sum(v <= 3.841458820694124 for v in c["likelihood_ratio"].values()) / 5),
    ):
        stored, own = r["predictions"][hid][key], _by_base(r, value)
        assert [stored[k] for k in ("mean", "low", "high")] == pytest.approx(_interval(own), rel=1e-9), hid
        assert stored["base_settings"] == len(own)


def test_forecast_score():
    r = _stored()
    ps = r["predictions"].values()
    if not r["control"]["pass"]:
        assert r["forecast"] == {"scored": 0}
        return
    brier = fsum((p["stated_probability"] - (p["verdict"] == "CONFIRMED")) ** 2 for p in ps) / len(ps)
    assert r["forecast"]["brier"] == pytest.approx(brier, rel=1e-12)


def test_no_figure_is_missing_or_not_a_number():
    def numbers(node):
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, list):
            for v in node:
                yield from numbers(v)
        elif isinstance(node, float):
            yield node

    assert all(isfinite(v) for v in numbers(_stored()))


def test_reported_means_are_those_of_the_cells():
    r = _stored()
    cells = r["cells"]
    for arm, stored in r["reported"]["arms"].items():
        assert stored["loss"] == pytest.approx(fsum(c["loss"][arm]["mean"] for c in cells) / 192, rel=1e-9)
        for column in ("current", "written"):
            want = fsum(c["posterior"][arm][column] for c in cells) / 192
            assert stored[column] == pytest.approx(want, rel=1e-9)
    for name, stored in r["reported"]["parameters"].items():
        hits = sum(c["likelihood_ratio"][name] <= 3.841458820694124 for c in cells)
        assert stored["covered_by_likelihood_ratio"]["hits"] == hits
        assert stored["at_edge"] == sum(name in c["fits"]["merged"]["at_edge"] for c in cells)


def test_the_estimates_are_no_worse_than_the_truth_on_their_own_sessions():
    for c in _stored()["cells"]:
        assert c["fits"]["merged"]["log_likelihood"] > c["log_likelihood_of_truth"] - 1e-3
        assert c["lost_by_one_gaussian"] > -1e-3


def test_one_cell_reproduces_from_the_current_code():
    """One cell with the registered streams; likelihood and posterior by the public filter, not by the module of R44."""
    fc = _load("hybrid_fit_campaign")
    r = _stored()
    index, level = 2, 4
    c = next(x for x in r["cells"] if (x["base"], x["level"]) == (index, level))
    st = fc.hc.cell_setting(r["setting"]["bases"][index], level)
    model, plan = fc.hb.model_of(st), tuple(st["long_cycle"] * 20)

    def draw(number: int, count: int) -> list:
        seeds = [fc.stream_seed(SEED, number, index, level, i) for i in range(count)]
        return [(plan, fc.simulate_session(model, plan, s).readings) for s in seeds]

    train = draw(1, 24)
    fit = fc.hf.fit_hybrid(fc.guess_of(model), train)
    stored = c["fits"]["merged"]
    assert fit.log_likelihood == pytest.approx(stored["log_likelihood"], abs=1e-3)
    for name in set(NAMES) - set(stored["at_edge"]):
        assert _coordinate(name, fit.values[name]) == pytest.approx(_coordinate(name, stored["values"][name]), abs=0.02)

    def by_the_filter(m, sessions) -> list:
        return [fc.merged_filter(m, p, ys, width=0.5) for p, ys in sessions]

    at_truth = fsum(t.log_likelihood[-1] for t in by_the_filter(model, train))
    assert at_truth == pytest.approx(c["log_likelihood_of_truth"], abs=0.01)
    test = draw(2, 100)
    estimate = fc.hf.with_parameters(model, stored["values"])
    truth, own = by_the_filter(model, test), by_the_filter(estimate, test)
    lost = fsum(a.log_likelihood[-1] - b.log_likelihood[-1] for a, b in zip(truth, own, strict=True)) / 100
    assert lost == pytest.approx(c["loss"]["merged"]["mean"], abs=1e-4)
    written = fsum((a.initial[-1] - b.initial[-1]) ** 2 for a, b in zip(truth[:30], own[:30], strict=True)) / 30
    assert written == pytest.approx(c["posterior"]["merged"]["written"], rel=0.02, abs=1e-6)


def test_the_wrong_guesses_are_those_of_the_registered_stream():
    fc = _load("hybrid_fit_campaign")
    for c in _stored()["cells"]:
        seeds = [fc.stream_seed(SEED, 5, c["base"], c["level"], j) for j in range(5)]
        assert c["signs"] == [1 if s % 2 else -1 for s in seeds]


def test_the_lasting_bias_of_one_cell_reproduces():
    """The bias of the one-Gaussian likelihood, written as a double sum over pairs of sessions."""
    fc = _load("hybrid_fit_campaign")
    r = _stored()
    index, level = 2, 4
    c = next(x for x in r["cells"] if (x["base"], x["level"]) == (index, level))["truth_scores"]
    st = fc.hc.cell_setting(r["setting"]["bases"][index], level)
    model, plan = fc.hb.model_of(st), tuple(st["long_cycle"] * 20)
    names, step, gaps, exact = list(NAMES), 0.02, [], []
    own = {n: _coordinate(n, getattr(model, n)) for n in names}
    for i in range(200):
        seed = fc.stream_seed(SEED, 3, index, level, i)
        data = [(plan, fc.simulate_session(model, plan, seed).readings)]
        rows = []
        for likelihood in ("merged", "one-gaussian"):
            row = []
            for n in names:
                ends = [
                    fc.hf.hybrid_log_likelihood(
                        fc.hf.with_parameters(model, {n: fc.hf._from_coordinate(n, own[n] + d)}),
                        data,
                        likelihood=likelihood,
                        width=0.5,
                    )
                    for d in (step, -step)
                ]
                row.append((ends[0] - ends[1]) / (2 * step))
            rows.append(row)
        exact.append(rows[0])
        gaps.append([b - a for a, b in zip(*rows, strict=True)])
    for j in range(5):
        assert fsum(s[j] for s in exact) / 200 == pytest.approx(c["score"][j]["mean"], abs=1e-6)
    # solve I x = g for every session, then average g_a . x_b over all pairs a != b
    solved = [fc._solve([list(row) for row in c["information"]], g) for g in gaps]
    pairs = fsum(
        x * y for a in range(200) for b in range(200) if a != b for x, y in zip(gaps[a], solved[b], strict=True)
    )
    assert pairs / (200 * 199) == pytest.approx(c["bias_square"], rel=1e-3, abs=1e-8)


def test_stored_base_settings_are_the_ones_printed_before_the_run():
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    number = r" ([^|]+) \|"
    rows = re.findall(r"^\| (\d+) \| (?:yes|no) \|" + number * 6, text, re.M)
    bases = _stored()["setting"]["bases"]
    assert len(rows) == len(bases) == 64
    for row, b in zip(rows, bases, strict=True):
        keys = ("index", "k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
        assert [float(x) for x in row] == [b[k] for k in keys]


# ------------------------------------------------------------------------- provenance and chain
def _git(*args: str, repo: Path = ROOT, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=check)


def _need_history() -> None:
    if _git("cat-file", "-e", f"{RESULTS_COMMIT}^{{commit}}").returncode != 0:
        pytest.skip("needs the full git history")


def test_results_were_produced_at_the_registration_commit_by_the_registered_files():
    _need_history()
    prov = _stored()["provenance"]
    assert prov["git_head"] == REGISTRATION and prov["dirty"] is False
    assert set(prov["sha256"]) == set(FILES)
    for key, path in FILES.items():
        blob = _git("show", f"{REGISTRATION}:{path}", check=True).stdout
        assert prov["sha256"][key] == hashlib.sha256(blob).hexdigest(), path
    assert _git("rev-parse", f"{RESULTS_COMMIT}^", check=True).stdout.decode().strip() == REGISTRATION
    changed = _git("diff", "--name-only", REGISTRATION, RESULTS_COMMIT, check=True).stdout.decode().split()
    assert changed == [RESULTS]
    assert _git("show", f"{RESULTS_COMMIT}:{RESULTS}", check=True).stdout == (ROOT / RESULTS).read_bytes()


def test_verifier_passes_the_r44_chain():
    _need_history()
    report = _load("verify_preregistration").verify_chain(ROOT, "r44")
    assert report["all_pass"], json.dumps(report["checks"], indent=1)
    assert report["registration_commit"] == REGISTRATION and report["not_checked"] == []


def _seed(r):
    r["setting"]["base_seed"] += 1


def _drop_cell(r):
    r["cells"].pop()


def _repeated_cell(r):
    r["cells"].append(copy.deepcopy(r["cells"][0]))


def _fewer_sessions(r):
    r["cells"][3]["sessions"]["train"] = 23


def _fewer_fresh_sessions(r):
    r["cells"][9]["sessions"]["test"] = 99


def _shorter_sessions(r):
    r["cells"][9]["sessions"]["readings"] = 95


def _other_base(r):
    r["setting"]["bases"][5]["k01"] *= 1.5


def _other_base_redigested(r):
    r["setting"]["bases"][5]["k01"] *= 1.5
    levels = [0.35, 0.7, 1.4, 2.8, 5.6, 11.2]
    text = json.dumps({"levels": levels, "bases": r["setting"]["bases"]}, sort_keys=True, separators=(",", ":"))
    r["setting"]["design_digest"] = hashlib.sha256(text.encode()).hexdigest()


def _other_truth(r):
    r["cells"][7]["truth"]["k10"] *= 1.01


def _other_noise(r):
    r["cells"][7]["noise_factor"] = 2.8


def _missing_arm(r):
    r["cells"][0]["loss"].pop("one-gaussian")


def _wider_judge(r):
    r["setting"]["judge_width"] = 2.0


def _tighter_prior(r):
    r["setting"]["prior_sd"] = 1.0


def _better_guess(r):
    r["setting"]["guess"]["k01"] = 0.1


def _known_start(r):
    r["setting"]["free"].remove("prior_one")


def _missing_prediction(r):
    r["predictions"].pop("H67")


def _other_forecast(r):
    r["predictions"]["H66"]["stated_probability"] = 0.01


def _test_level(r):
    r["setting"]["level"] = 0.1


def _wider_tolerance(r):
    r["control"]["tolerance"] = 0.1


def _dirty_tree(r):
    r["provenance"]["dirty"] = True


BREAKS = (
    _seed,
    _drop_cell,
    _repeated_cell,
    _fewer_sessions,
    _fewer_fresh_sessions,
    _shorter_sessions,
    _other_base,
    _other_base_redigested,
    _other_truth,
    _other_noise,
    _missing_arm,
    _wider_judge,
    _tighter_prior,
    _better_guess,
    _known_start,
    _missing_prediction,
    _other_forecast,
    _test_level,
    _wider_tolerance,
    _dirty_tree,
)


def _c5(results: dict) -> bool:
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    try:
        return _load("verify_preregistration")._c5_r44(text, json.dumps(results))["pass"]
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return False  # what the verifier makes of it


def test_the_stored_results_pass_c5():
    assert _c5(_stored())


@pytest.mark.parametrize("broken", BREAKS, ids=lambda f: f.__name__.strip("_"))
def test_every_change_of_the_setting_fails_c5(broken):
    r = _stored()
    broken(r)
    assert not _c5(r)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_changed_rule_or_results_in_the_registration_fail(tmp_path):
    text = (ROOT / RESULTS).read_text(encoding="utf-8")
    protocol = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    softer = protocol.replace("its estimate loses at most 0.25 nats", "its estimate loses at most 0.5 nats")
    assert softer != protocol
    v = _load("verify_preregistration")
    for case, first, later in (
        ("clean", {PROTOCOL: protocol}, protocol),
        ("rule", {PROTOCOL: protocol}, softer),
        ("early", {PROTOCOL: protocol, RESULTS: text}, protocol),
    ):
        repo = tmp_path / case
        (repo / "docs").mkdir(parents=True)
        _git("init", "-q", repo=repo, check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
            _git("config", key, value, repo=repo, check=True)
        for step in (first, {PROTOCOL: later, RESULTS: text}):
            for path, content in step.items():
                (repo / path).write_text(content, encoding="utf-8", newline="")
            _git("add", "-A", repo=repo, check=True)
            _git("commit", "-q", "--allow-empty", "-m", "step", repo=repo, check=True)
        pre = _git("rev-parse", "HEAD~1", repo=repo, check=True).stdout.decode().strip()
        report = v.verify(repo, pre, "HEAD", PROTOCOL, RESULTS, v._c5_r44)
        failed = {k[:2] for k, c in report["checks"].items() if not c["pass"]}
        assert failed == {"clean": set(), "rule": {"C3"}, "early": {"C1", "C2"}}[case] | (failed & {"C4", "C5"})
