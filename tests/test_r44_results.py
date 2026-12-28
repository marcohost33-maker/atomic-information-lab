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
REGISTRATION = "96a924e0469f5af493643f86c9ac04333eb3375c"
RESULTS_COMMIT = "ee3a4eab55c0b93dcf462c87e87d6970ac412e8d"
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


# --------------------------------------------------------------------- the figures quoted in the texts
def _flat(path: str, start: str, end: str | None = None) -> str:
    """The section from ``start`` to ``end`` with every run of white space as one blank."""
    text = (ROOT / path).read_text(encoding="utf-8")
    begin = text.index(start)
    return " ".join(text[begin : text.index(end, begin + 1) if end else len(text)].split())


def _texts() -> tuple[str, str, str]:
    return (
        _flat(PROTOCOL, "\n## Outcome"),
        _flat("docs/FINDINGS.md", "\n## 19. R44", "\n## 20. "),
        _flat("README.md", "\n### Estimating the hybrid model", "\n### "),
    )


def _short(x: float) -> str:
    """Two significant digits as the texts write them."""
    if abs(x) >= 0.001:
        return f"{x:.2f}" if abs(x) >= 0.1 else f"{x:.2g}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _percent(share: float) -> str:
    return f"{100 * share:.1f} %"


def _verdict_rows(r: dict) -> list[str]:
    rows = []
    for hid, p in r["predictions"].items():
        if hid == "H59":
            told = f"{p['search']['hits']} of 192 cells"
        elif hid == "H60":
            told = f"{p['lost_little']['hits']} of 192 cells; bias {p['bias_small']['hits']} of 192"
        elif "test" in p:
            t = p["test"]
            means = f"mean {t['mean'][t['worse']]:.4f} against {t['mean'][t['better']]:.4f}"
            told = f"{t['as_predicted']} to {t['against']}, p = {_short(t['p_value'])}; {means}"
        else:
            i = next(v for v in p.values() if isinstance(v, dict))
            told = f"{i['mean']:.3f} ({i['low']:.3f} to {i['high']:.3f})"
        rows.append(f"| {hid} | {p['stated_probability']:.2f} | {p['verdict']} | {told} |")
    return rows


def _arm_rows(r: dict) -> list[str]:
    rows = []
    for arm, v in r["reported"]["arms"].items():
        end = f"{v['cells_with_an_edge']} | {v['seconds']:.1f} |" if "seconds" in v else "| |"
        rows.append(
            f"| `{arm}` | {v['loss']:.3f} / {v['loss_median']:.3f} | {v['written']:.4f} | {v['current']:.4f} | {end}"
        )
    return rows


def _parameter_rows(r: dict) -> list[str]:
    rows = []
    for name, v in r["reported"]["parameters"].items():
        s = v["sessions_for_20_percent"]
        need = f"{s['median']:.0f} ({s['lower_quartile']:.0f} to {s['upper_quartile']:.0f})"
        ratio, wald = (_percent(v[f"covered_by_{k}"]["share"]) for k in ("likelihood_ratio", "wald"))
        rows.append(f"| `{name}` | {v['at_edge']} | {ratio} | {wald} | {v['wald_open']} | {need} |")
    return rows


def _plan_rows(r: dict) -> list[str]:
    rows = []
    for name in ("k01", "k10", "bias_drift_var"):
        cells = []
        for who in ("guess", "few"):
            q = r["reported"]["sessions_planned_over_needed"][who][name]
            spread = f"{q['quantile_50']:.2f} ({q['quantile_5']:.2f} to {q['quantile_95']:.2g})"
            cells.append(f"{spread} | {q['within_a_factor_of_2']} of {q['cells']}")
        rows.append(f"| `{name}` | {' | '.join(cells)} |")
    return rows


def test_the_tables_of_the_outcome_are_those_of_the_results():
    r = _stored()
    protocol, _findings, _readme = _texts()
    rows = _verdict_rows(r) + _arm_rows(r) + _parameter_rows(r) + _plan_rows(r)
    assert len(rows) == 10 + 8 + 5 + 3
    for row in rows:
        assert row in protocol, row


def test_control_and_forecast_in_the_texts():
    r = _stored()
    protocol, findings, _readme = _texts()
    c, f = r["control"], r["forecast"]
    largest = max(abs(t["z"]) for t in c["tests"].values())
    error = _short(c["largest_error_of_the_judge"])
    said = f"largest error of the judge {error} nats, largest `|z|` of 15 tests {largest:.2f}"
    assert said in protocol and said in findings
    assert f"expected {f['expected']:.2f} confirmations of ten; there are {f['confirmed']}" in protocol
    assert (
        f"Brier score is {f['brier']:.3f} ({f['brier_if_exactly_right']:.3f} would be expected "
        "if they were exactly right)" in protocol
    )


def _on_the_ridge(fit: dict) -> bool:
    """No standard error for either rate and neither named at an edge: how the registered version left the ridge."""
    return all(fit["std_errors"][n] is None and n not in fit["at_edge"] for n in ("k01", "k10"))


def _planned(cell: dict) -> list[float]:
    """Squared errors of ``merged`` in units of the planned standard error, where that is at most 0.3."""
    out = []
    for name, one in zip(NAMES, cell["truth_scores"]["std_error_of_one_session"], strict=True):
        if name in ("k01", "k10", "bias_drift_var") and one is not None and one / sqrt(24) <= 0.3:
            values = cell["fits"]["merged"]["values"][name], cell["truth"][name]
            out.append(((_coordinate(name, values[0]) - _coordinate(name, values[1])) * sqrt(24) / one) ** 2)
    return out


def test_the_post_hoc_figures_about_the_ridge():
    protocol, findings, readme = _texts()
    cells = _stored()["cells"]
    ridge = [c for c in cells if _on_the_ridge(c["fits"]["merged"])]
    assert [(c["base"], c["noise_factor"]) for c in ridge] == [(2, 1.4), (8, 5.6), (42, 5.6)]
    assert sum(_on_the_ridge(c["fits"]["few"]) for c in cells) == 4 and "in 4 of 192 with 8 sessions" in protocol
    assert not any(c["fits"][arm]["at_edge"] for c in cells for arm in ("guess", "wrong-guess"))
    worst = ridge[0]
    assert round(worst["fits"]["merged"]["values"]["k01"]) == 525 and round(worst["truth"]["k01"], 2) == 0.28
    squares = sorted(x for c in cells for x in _planned(c))
    assert (len(squares), round(squares[-1]), round(squares[-2])) == (450, 702, 12)
    inside = sum(x <= 1.96**2 for x in squares)
    assert inside == 427 and "427 of 450 estimates (94.9 %)" in protocol
    assert all("94.9 %" in text for text in (findings, readme))
    by_base: dict[int, list[float]] = {}
    for c in cells:
        if c not in ridge and (own := _planned(c)):
            by_base.setdefault(c["base"], []).append(fsum(own) / len(own))
    means = [fsum(v) / len(v) for v in by_base.values()]
    n, mean = len(means), fsum(means) / len(means)
    error = sqrt(fsum((m - mean) ** 2 for m in means) / (n - 1) / n)
    z = 1.959964  # the registered intervals are normal ones
    assert n == 64
    told = f"{mean:.3f} ({mean - z * error:.3f} to {mean + z * error:.3f})"
    assert told in protocol and told in findings


def test_the_current_module_names_the_rates_on_the_ridge_and_changes_no_estimate():
    """Base setting 8 at the highest level: the version registered called it converged and named ``prior_one`` only."""
    fc = _load("hybrid_fit_campaign")
    r = _stored()
    c = next(x for x in r["cells"] if (x["base"], x["noise_factor"]) == (8, 5.6))
    st = fc.hc.cell_setting(r["setting"]["bases"][8], c["level"])
    model, plan = fc.hb.model_of(st), tuple(st["long_cycle"] * 20)
    seeds = [fc.stream_seed(SEED, 1, 8, c["level"], i) for i in range(24)]
    train = [(plan, fc.simulate_session(model, plan, s).readings) for s in seeds]
    fit, stored = fc.hf.fit_hybrid(fc.guess_of(model), train), c["fits"]["merged"]
    assert fit.log_likelihood == pytest.approx(stored["log_likelihood"], abs=1e-3)
    assert stored["at_edge"] == ["prior_one"] and set(fit.at_edge) == {"k01", "k10", "prior_one"}
    ratio = fit.values["k01"] / fit.values["k10"]
    assert ratio == pytest.approx(stored["values"]["k01"] / stored["values"]["k10"], rel=0.02)
    assert fit.std_errors[:3] == (None, None, None) and None not in fit.std_errors[3:]


def test_the_figures_of_the_readme_table_and_of_the_plans():
    r = _stored()
    _protocol, findings, readme = _texts()
    arms = r["reported"]["arms"]
    order = ("merged", "guess", "wrong-guess", "three", "linear", "few", "nothing")
    rows = [f"| {arms[a]['loss']:.3f} | {arms[a]['written']:.4f} |" for a in order]
    places = [readme.index(row) for row in rows]
    assert places == sorted(places)
    p = r["predictions"]
    law, cover = p["H62"]["loss_over_d_by_2n"], p["H64"]["coverage"]
    for text in (findings, readme):
        assert f"{law['mean']:.3f} ({law['low']:.3f} to {law['high']:.3f}) times `d / (2N)`" in text
        assert _percent(cover["mean"]) in text
    planned = r["reported"]["sessions_planned_over_needed"]
    names = ("k01", "k10", "bias_drift_var")
    guess = [planned["guess"][n]["within_a_factor_of_2"] for n in names]
    few = [(planned["few"][n]["within_a_factor_of_2"], planned["few"][n]["cells"]) for n in names]
    assert guess == [54, 64, 63] and "in 54, 64 and 63 of 192 cells" in findings
    assert few == [(159, 188), (154, 178), (178, 184)] and "159 of 188, 154 of 178 and 178 of 184" in findings
    need = {n: round(v["sessions_for_20_percent"]["median"]) for n, v in r["reported"]["parameters"].items()}
    assert [need[n] for n in NAMES] == [33, 32, 534, 83, 5]
    lost = [c["lost_by_one_gaussian"] for c in r["cells"]]
    assert sum(x <= 0.25 for x in lost) == 188 and "in 188 of 192 cells" in findings
