"""R41: the registered contest between rule and noise level -- verdicts, settings, provenance, chain.

Independent lines of evidence about ``docs/HYBRID_CONTEST_RESULTS.json``:

* roles, cluster values, sign tests, Holm and verdicts are derived again from the per-cell figures
  with code that shares nothing with the runner or with the package's statistics (exact
  rational arithmetic for the binomial tails);
* the evaluated cells are the ones the pilot values select, and the blocks next to each verdict
  (share, median, mean) are the ones these cells give;
* the stored base settings are the ones printed in the protocol before the run;
* one selected cell is recomputed from all its sessions with the registered streams, the rest of the
  chain from git: the run happened at the registration commit on a clean tree with its files;
* the supplement (the rule against every noise cut-off) is the script whose digest was published
  before the results existed, and its figures are derived again here;
* the ``r41`` chain passes the fail-closed verifier and fails at the expected check for every way of
  breaking it that is tried here.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import platform
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from math import comb, erfc, fsum, isfinite, sqrt
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/HYBRID_CONTEST_PROTOCOL.md"
RESULTS = "docs/HYBRID_CONTEST_RESULTS.json"
RUNNER = "scripts/hybrid_contest.py"
REGISTRATION = "b9b597c78f60d9c3b80ece0473e41ed45816bfa8"
RESULTS_COMMIT = "824e18faa2a50bd0a6e7e571b7b4b5e7affaec5c"
HASHES = {
    "sha256_protocol": PROTOCOL,
    "sha256_runner": RUNNER,
    "sha256_r38_runner": "scripts/hybrid_blind.py",
    "sha256_r40_runner": "scripts/hybrid_transfer.py",
    "sha256_hybrid": "src/atomic_information_lab/hybrid.py",
    "sha256_paired": "src/atomic_information_lab/paired.py",
}
LEVELS = (0.35, 0.7, 1.4, 2.8, 5.6, 11.2)
SUPPLEMENT = "scripts/hybrid_contest_supplement.py"
# published in the description of pull request #15 at 05:56:39Z on 2026-12-22, while the run was computing
SUPPLEMENT_SHA256 = "c219864c16c60a63239c79c2942ecab80393a4db736d94fdc93611e09d52cf6b"
TESTS = {"H48": ("contest", 32), "H49": ("contest", 128), "H50": ("behind", 32), "H51": ("band", 32)}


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
def _roles(ess: float, factor: float, n: int) -> tuple[int, set[str]]:
    ahead = Fraction(ess) < Fraction(9 * n, 16)
    baseline = Fraction(factor) ** 2 * 8 < n
    names = set()
    if ahead != baseline:
        names.add("contest")
    if not ahead:
        names.add("behind")
    elif Fraction(ess) >= Fraction(3 * n, 8):
        names.add("band")
    return (1 if ahead else -1), names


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


def _values(r: dict, role: str, n: int, pair: str = "rule") -> dict[int, float]:
    pilot = {(c["base"], c["level"]): c["ess"][str(n)] for c in r["campaigns"]["P"]["cells"]}
    groups: dict[int, list[float]] = {}
    for c in r["campaigns"]["E"]["cells"]:
        if c["n"] != n:
            continue
        side, names = _roles(pilot[c["base"], c["level"]], LEVELS[c["level"]], n)
        if role in names:
            groups.setdefault(c["base"], []).append(side * c["pairs"][pair]["difference"])
    return {b: fsum(v) / len(v) for b, v in groups.items()}


def _control_passes(r: dict) -> tuple[bool, float]:
    ps, largest = [], 0.0
    for pair in ("32", "128", "eq32", "eq128"):
        blocks = [c[pair]["y_minus_t"] for c in r["campaigns"]["S"]["cells"]]
        tests = [(b["mean"], b["std_error"]) for b in blocks]
        k = len(tests)
        tests.append((fsum(m for m, _ in tests) / k, sqrt(fsum(s * s for _, s in tests)) / k))
        for mean, se in tests:
            z = abs(mean / se)
            largest = max(largest, z)
            ps.append(erfc(z / sqrt(2.0)))
    assert len(ps) == 260
    return not any(_holm(ps, 0.01)), largest


def test_every_verdict_follows_from_the_cells_by_the_registered_rules():
    r = _stored()
    passed, largest = _control_passes(r)
    assert passed is r["control"]["pass"] and largest == pytest.approx(r["control"]["largest_abs_z"], rel=1e-12)
    counts = {}
    for hid, (role, n) in TESTS.items():
        v = _values(r, role, n)
        counts[hid] = (sum(x > 0 for x in v.values()), sum(x < 0 for x in v.values()))
        stored = r["predictions"][hid]
        assert (stored["positive"], stored["negative"], stored["clusters"]) == (*counts[hid], len(v))
        assert {int(k[1:]): x for k, x in stored["values"].items()} == pytest.approx(v, rel=1e-12)
        assert stored["p_value"] == pytest.approx(float(_sign_p(*counts[hid])), rel=1e-12)
    rejected = dict(zip(TESTS, _holm([_sign_p(*c) for c in counts.values()], Fraction(1, 20)), strict=True))
    for hid, (positive, negative) in counts.items():
        ok = passed and rejected[hid] and positive > negative and positive + negative >= 8
        p = r["predictions"][hid]
        assert p["verdict"] == ("CONFIRMED" if ok else "REFUTED")
        assert p["holm_rejected"] is rejected[hid]
        assert p["rejected_against_the_rule"] is (rejected[hid] and negative > positive and positive + negative >= 8)


def test_share_median_and_mean_next_to_the_verdicts():
    r = _stored()
    for hid, (role, n) in TESTS.items():
        xs = sorted(_values(r, role, n).values())
        k = len(xs)
        p = r["predictions"][hid]
        assert p["mean"] == pytest.approx(fsum(xs) / k, rel=1e-12)
        rank = max(j for j in range(1, k // 2 + 1) if Fraction(2 * sum(comb(k, i) for i in range(j)), 2**k) <= 0.05)
        middle = xs[k // 2] if k % 2 else (xs[k // 2 - 1] + xs[k // 2]) / 2
        assert [p["median"][x] for x in ("value", "low", "high")] == pytest.approx([middle, xs[rank - 1], xs[k - rank]])
        positive = p["positive"]
        for end, tail in (("low", range(positive, k + 1)), ("high", range(positive + 1))):
            q = Fraction(p["share"][end])
            if 0 < q < 1:
                prob = sum(comb(k, j) * q**j * (1 - q) ** (k - j) for j in tail)
                assert float(prob) == pytest.approx(0.025, rel=1e-6)


def test_the_evaluation_ran_on_the_selected_cells_and_no_other():
    r = _stored()
    want = set()
    for c in r["campaigns"]["P"]["cells"]:
        for n in (32, 128):
            if _roles(c["ess"][str(n)], LEVELS[c["level"]], n)[1]:
                want.add((n, c["base"], c["level"]))
    cells = r["campaigns"]["E"]["cells"]
    assert {(c["n"], c["base"], c["level"]) for c in cells} == want and len(cells) == len(want)
    for c in cells:
        side, names = _roles(c["pilot_ess"], c["noise_factor"], c["n"])
        assert c["roles"]["rule"] == side and {x for x in ("contest", "behind", "band") if c["roles"][x]} == names
        n = c["n"]
        a, b = c["cells"][f"optimal-{4 * n}"]["brier"], c["cells"][f"discrete-{n}"]["brier"]
        assert c["pairs"]["rule"]["difference"] == pytest.approx(a - b, abs=1e-15)
        assert c["sessions"] == {32: 1000, 128: 600}[n]
    assert {(c["base"], c["level"]) for c in r["campaigns"]["S"]["cells"]} == {(i, i % 6) for i in range(64)}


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


def test_reported_value_of_the_rule_is_the_one_of_the_cells():
    r = _stored()
    for n in (32, 128):
        gains, shares = [], []
        for c in r["campaigns"]["E"]["cells"]:
            side, names = _roles(c["pilot_ess"], c["noise_factor"], c["n"])
            if c["n"] == n and "contest" in names:
                gains.append(side * c["pairs"]["rule"]["difference"])
                shares.append(gains[-1] / c["cells"][f"discrete-{n}"]["brier"])
        v = r["reported"]["value"][str(n)]
        assert v["contest_cells"] == len(gains) and v["grid_cells"] == 384
        assert v["mean_gain_per_contest_cell"] == pytest.approx(fsum(gains) / len(gains), rel=1e-12)
        assert v["mean_relative_gain_per_contest_cell"] == pytest.approx(fsum(shares) / len(shares), rel=1e-12)
        assert v["mean_gain_per_grid_cell"] == pytest.approx(fsum(gains) / 384, rel=1e-12)


@pytest.mark.skipif(platform.system() != "Linux", reason="the path of the discrete filter depends on the last bit")
def test_one_cell_reproduces_from_the_current_code():
    """All sessions of one cell of N = 32 with the registered streams, and its pilot value."""
    hc = _load("hybrid_contest")
    r = _stored()
    c = next(x for x in r["campaigns"]["E"]["cells"] if x["n"] == 32 and x["name"] == "s02/x2.8")
    st = hc.cell_setting(r["setting"]["bases"][c["base"]], c["level"])
    rows = hc._work(("E32", c["base"], c["level"], 0, 1000, 4120261222, st))[4]
    got = hc.aggregate_e(rows, 32)
    for label, cell in got["cells"].items():
        assert cell["brier"] == pytest.approx(c["cells"][label]["brier"], rel=1e-9), label
    assert got["pairs"]["rule"]["difference"] == pytest.approx(c["pairs"]["rule"]["difference"], rel=1e-7)
    pilot = hc._work(("P", c["base"], c["level"], 0, 60, 4120261222, st))[4]
    assert fsum(x["32"] for x in pilot) / 60 == pytest.approx(c["pilot_ess"], rel=1e-9)


def test_stored_base_settings_are_the_ones_printed_before_the_run():
    text = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| (?:yes|no) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", text, re.M)
    bases = _stored()["setting"]["bases"]
    assert len(rows) == len(bases) == 64
    for row, b in zip(rows, bases, strict=True):
        keys = ("index", "k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var")
        assert [float(x) for x in row] == [b[k] for k in keys]


# --------------------------------------------------------- supplement: every cut-off on the noise
def test_the_supplement_is_the_published_script_and_its_figures_follow_from_the_cells():
    text = (ROOT / SUPPLEMENT).read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SUPPLEMENT_SHA256
    r = _stored()
    got = _load("hybrid_contest_supplement").supplement(r)
    assert got["level_per_n"] == 0.025
    # limits on the squared noise factor: k**2 * N / 8 for k**2 = 1, 2, 4, 8, 16, infinity
    squares = {"1.000": 1, "1.414": 2, "2.000": 4, "2.828": 8, "4.000": 16, "always ahead": None}
    for n in (32, 128):
        holds = []
        for name, square in squares.items():
            groups: dict[int, list[float]] = {}
            for c in r["campaigns"]["E"]["cells"]:
                if c["n"] != n:
                    continue
                side = 1 if Fraction(c["pilot_ess"]) * 16 < 9 * n else -1
                factor = Fraction(str(LEVELS[c["level"]]))
                cut = 1 if square is None or factor**2 * 8 < square * n else -1
                if side != cut:
                    groups.setdefault(c["base"], []).append(side * c["pairs"]["rule"]["difference"])
            means = [fsum(v) / len(v) for v in groups.values()]
            positive, negative = sum(m > 0 for m in means), sum(m < 0 for m in means)
            row = got["particles"][str(n)]["cut_offs"][name]
            assert (row["positive"], row["negative"], row["clusters"]) == (positive, negative, len(means)), name
            p = _sign_p(positive, negative)
            assert row["p_value"] == pytest.approx(float(p), rel=1e-12)
            holds.append(p <= Fraction(1, 40) and positive > negative)
            assert row["holds"] is holds[-1]
        assert got["particles"][str(n)]["rule_beats_every_cut_off"] is all(holds)


def test_every_cell_on_which_rule_and_a_higher_cut_off_disagree_was_evaluated():
    r = _stored()
    ran = {(c["n"], c["base"], c["level"]) for c in r["campaigns"]["E"]["cells"]}
    for c in r["campaigns"]["P"]["cells"]:
        for n in (32, 128):
            side = c["ess"][str(n)] * 16 < 9 * n
            for square in (1, 2, 4, 8, 16, 10**9):
                if side != (c["noise_factor"] ** 2 * 8 < square * n):
                    assert (n, c["base"], c["level"]) in ran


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
    for key, path in HASHES.items():
        blob = _git("show", f"{REGISTRATION}:{path}", check=True).stdout
        assert prov[key] == hashlib.sha256(blob).hexdigest(), path
    assert _git("rev-parse", f"{RESULTS_COMMIT}^", check=True).stdout.decode().strip() == REGISTRATION
    changed = _git("diff", "--name-only", REGISTRATION, RESULTS_COMMIT, check=True).stdout.decode().split()
    assert changed == [RESULTS]
    assert _git("show", f"{RESULTS_COMMIT}:{RESULTS}", check=True).stdout == (ROOT / RESULTS).read_bytes()


def test_verifier_passes_the_r41_chain():
    _need_history()
    report = _load("verify_preregistration").verify_chain(ROOT, "r41")
    assert report["all_pass"], json.dumps(report["checks"], indent=1)
    assert report["registration_commit"] == REGISTRATION and report["not_checked"] == []


def _fabricate(tmp: Path, results: str, protocol_later: str | None = None, same_commit: bool = False):
    protocol = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    repo = tmp / "repo"
    (repo / "docs").mkdir(parents=True)
    _git("init", "-q", repo=repo, check=True)
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false")):
        _git("config", key, value, repo=repo, check=True)
    (repo / PROTOCOL).write_text(protocol, encoding="utf-8", newline="")
    if same_commit:
        (repo / RESULTS).write_text(results, encoding="utf-8", newline="")
    _git("add", "-A", repo=repo, check=True)
    _git("commit", "-q", "-m", "register", repo=repo, check=True)
    pre = _git("rev-parse", "HEAD", repo=repo, check=True).stdout.decode().strip()
    (repo / RESULTS).write_text(results, encoding="utf-8", newline="")
    if protocol_later is not None:
        (repo / PROTOCOL).write_text(protocol_later, encoding="utf-8", newline="")
    _git("add", "-A", repo=repo, check=True)
    _git("commit", "-q", "--allow-empty", "-m", "results", repo=repo, check=True)
    return repo, pre


def _redigest(r: dict) -> None:
    design = {"levels": r["setting"]["levels"], "bases": r["setting"]["bases"]}
    text = json.dumps(design, sort_keys=True, separators=(",", ":"))
    r["setting"]["design_digest"] = hashlib.sha256(text.encode()).hexdigest()


def _seed(r):
    r["setting"]["base_seed"] += 1


def _scale(r):
    r["setting"]["scale"] = 0.5


def _drop_cell(r):
    r["campaigns"]["E"]["cells"].pop()


def _extra_cell(r):
    have = {(c["n"], c["base"], c["level"]) for c in r["campaigns"]["E"]["cells"]}
    missing = next((32, b, lv) for b in range(64) for lv in range(6) if (32, b, lv) not in have)
    extra = copy.deepcopy(r["campaigns"]["E"]["cells"][0])
    extra.update(n=32, base=missing[1], level=missing[2], noise_factor=LEVELS[missing[2]])
    r["campaigns"]["E"]["cells"].append(extra)


def _moved_pilot(r):
    c = next(c for c in r["campaigns"]["P"]["cells"] if c["level"] == 0 and c["ess"]["32"] < 12)
    c["ess"]["32"] = 20.0


def _fewer_sessions(r):
    r["campaigns"]["E"]["cells"][3]["sessions"] = 999


def _pilot_hole(r):
    r["campaigns"]["P"]["cells"].pop(7)


def _other_base(r):
    r["setting"]["bases"][5]["k01"] *= 1.5


def _other_base_redigested(r):
    r["setting"]["bases"][5]["k01"] *= 1.5
    _redigest(r)


def _stratum(r):
    r["setting"]["bases"][5]["stratum"] = "inside"
    _redigest(r)


def _missing_prediction(r):
    r["predictions"].pop("H51")


def _swapped_role(r):
    roles = r["campaigns"]["E"]["cells"][0]["roles"]
    roles["contest"] = not roles["contest"]


def _flipped_side(r):
    r["campaigns"]["E"]["cells"][0]["roles"]["rule"] *= -1


def _other_pilot_value(r):
    r["campaigns"]["E"]["cells"][0]["pilot_ess"] = 1.0


def _other_filter(r):
    cells = r["campaigns"]["E"]["cells"][0]["cells"]
    cells["optimal-64"] = cells.pop("optimal-128")


def _test_level(r):
    r["setting"]["level"] = 0.1


def _dirty_tree(r):
    r["provenance"]["dirty"] = True


def _control_level(r):
    r["campaigns"]["S"]["cells"][4]["level"] = 0


BREAKS = (
    _seed,
    _scale,
    _drop_cell,
    _extra_cell,
    _moved_pilot,
    _fewer_sessions,
    _pilot_hole,
    _other_base,
    _other_base_redigested,
    _stratum,
    _missing_prediction,
    _control_level,
    _swapped_role,
    _flipped_side,
    _other_pilot_value,
    _other_filter,
    _test_level,
    _dirty_tree,
)


def _checks(repo: Path, pre: str) -> dict:
    v = _load("verify_preregistration")
    chain = v.CHAINS["r41"]
    report = v.verify(repo, pre, "HEAD", chain["protocol"], chain["results"], chain["setting"])
    return {k[:2]: c["pass"] for k, c in report["checks"].items()}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_fabricated_history_itself_passes(tmp_path):
    assert set(_checks(*_fabricate(tmp_path, (ROOT / RESULTS).read_text(encoding="utf-8"))).values()) == {True}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("broken", BREAKS, ids=lambda f: f.__name__.strip("_"))
def test_every_change_of_the_setting_fails_c5_alone(tmp_path, broken):
    r = _stored()
    broken(r)
    checks = _checks(*_fabricate(tmp_path, json.dumps(r)))
    assert [k for k, ok in checks.items() if not ok] == ["C5"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_changed_rule_and_results_in_the_registration_fail(tmp_path):
    text = (ROOT / RESULTS).read_text(encoding="utf-8")
    protocol = (ROOT / PROTOCOL).read_text(encoding="utf-8")
    later = protocol.replace("at least eight base settings", "at least five base settings")
    assert later != protocol
    assert not _checks(*_fabricate(tmp_path / "a", text, protocol_later=later))["C3"]
    checks = _checks(*_fabricate(tmp_path / "b", text, same_commit=True))
    assert not checks["C1"] and not checks["C2"]


# --------------------------------------------------------------------------- the texts say what the file says
def _flat(path: str, start: str, end: str | None = None) -> str:
    text = (ROOT / path).read_text(encoding="utf-8")
    text = text[text.index(start) :]
    return " ".join((text[: text.index(end)] if end else text).split())


def _texts() -> tuple[str, str, str]:
    return (
        _flat(PROTOCOL, "\n## Outcome"),
        _flat("docs/FINDINGS.md", "\n## 15. R41", "\n## 16. Not checked"),
        _flat("README.md", "\n### Rule against noise level", "\n## How it is verified"),
    )


def _short(x: float) -> str:
    """Two significant digits as the texts write them."""
    if abs(x) >= 0.001:
        return f"{x:.2f}" if abs(x) >= 0.1 else f"{x:.2g}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _counts(values: dict[int, float]) -> tuple[int, int, float]:
    positive, negative = sum(x > 0 for x in values.values()), sum(x < 0 for x in values.values())
    return positive, negative, float(_sign_p(positive, negative))


def test_the_verdicts_are_the_documented_ones():
    r = _stored()
    protocol, findings, readme = _texts()
    want = {"H48": (45, 10), "H49": (46, 9), "H50": (31, 0), "H51": (18, 12)}
    for hid, (positive, negative) in want.items():
        p = r["predictions"][hid]
        assert (p["positive"], p["negative"]) == (positive, negative)
        assert p["verdict"] == ("REFUTED" if hid == "H51" else "CONFIRMED")
        assert p["rejected_against_the_rule"] is False
        row = re.search(
            rf"\| {hid} \| ([\d.]+) \| ([^|]+) \| (\d+) / (\d+) \| (\S+) \| (.+?) \| (.+?) \| (.+?) \|", protocol
        )
        assert float(row[1]) == p["stated_probability"]
        assert row[2] == p["verdict"] + (", not against the rule" if hid == "H51" else "")
        assert (int(row[3]), int(row[4]), row[5]) == (positive, negative, _short(p["p_value"]))
        share, median = p["share"], p["median"]
        assert row[6] == f"{share['value']:.2f} ({share['low']:.2f} to {share['high']:.2f})"
        spread = [float(x) for x in re.findall(r"-?[\d.]+e-\d+", row[7])]
        assert spread == [float(f"{median[k]:.1e}") for k in ("value", "low", "high")]
        assert float(row[8]) == float(f"{p['mean']:.1e}")
        assert f"| {positive} of {positive + negative} | {_short(p['p_value'])} |" in readme
        assert f"{positive} of {positive + negative} base settings" in findings
    f = r["forecast"]
    assert f"expected {f['expected']:.2f} confirmations; their Brier score is {f['brier']:.3f}" in protocol
    assert f"({f['brier_if_exactly_right']:.3f} would be expected" in protocol
    assert f"largest `|z|` {r['control']['largest_abs_z']:.2f}" in protocol
    assert len(r["control"]["tests"]) == 260


def test_the_figures_of_the_supplement_in_the_texts():
    protocol, findings, readme = _texts()
    got = _load("hybrid_contest_supplement").supplement(_stored())["particles"]
    rows = {
        "the baseline of R40": ("1.000",),
        "1.41 and 2 times that": ("1.414", "2.000"),
        "2.83 and 4 times": ("2.828", "4.000"),
        "always": ("always ahead",),
    }
    for text, names in rows.items():
        line = next(x for x in (ROOT / PROTOCOL).read_text(encoding="utf-8").splitlines() if x[:1] == "|" and text in x)
        for name in names:
            for n in ("32", "128"):
                c = got[n]["cut_offs"][name]
                assert f"| {c['cells']}, {c['positive']} / {c['negative']}, {_short(c['p_value'])} |" in line, (name, n)
    assert got["32"]["rule_beats_every_cut_off"] and got["128"]["rule_beats_every_cut_off"]
    largest = [_short(got[n]["largest_p_value"]) for n in ("32", "128")]
    assert largest == ["8.2e-5", "0.0013"]
    assert "(largest p 8.2e-5 for `N` = 32 and 0.0013 for `N` = 128)" in findings and "(largest p 0.0013)" in readme


def test_figures_reported_without_a_prediction():
    r = _stored()
    protocol, findings, readme = _texts()
    b = _counts(_values(r, "behind", 128))
    d = _counts(_values(r, "band", 128))
    assert (
        f"`behind` {b[0]} of {b[0] + b[1]} positive, p = {_short(b[2])}; "
        f"`band` {d[0]} of {d[0] + d[1]}, p = {_short(d[2])}" in protocol
    )
    assert f"in {b[0]} of {b[0] + b[1]} for `N` = 128 (p = {_short(b[2])})" in findings
    contest, behind, band = (_counts(_values(r, role, 32, "time")) for role in ("contest", "behind", "band"))
    said = [f"{x[0]} of {x[0] + x[1]}" for x in (contest, behind, band)]
    assert (
        f"contest {said[0]} positive, p = {_short(contest[2])}; behind {said[1]}, p = {_short(behind[2])}; "
        f"band {said[2]}, p = {_short(band[2])}" in protocol
    )
    assert f"{said[0]} (contest), {said[1]} (behind) and {said[2]} (band)" in findings
    assert f"{said[0]}, {said[1]} and {said[2]} base settings" in readme
    seconds = r["reported"]["seconds_per_session"]
    assert [f"{seconds[x]:.4f}" for x in ("discrete-32", "optimal-96")] == ["0.0083", "0.0082"]
    cells = r["campaigns"]["E"]["cells"]
    slices, edges = [], (3 / 8, 1 / 2, 9 / 16, 3 / 4, 99)
    for n in (32, 128):
        for low, high in zip(edges, edges[1:], strict=False):
            groups: dict[int, list[float]] = {}
            for c in cells:
                if c["n"] == n and low <= c["pilot_ess"] / n < high:
                    groups.setdefault(c["base"], []).append(c["pairs"]["rule"]["difference"])
            slices.append((sum(fsum(x) > 0 for x in groups.values()), len(groups)))
    a = [f"{x} of {y}" for x, y in slices]
    assert (
        f"`3/8` to `1/2` {a[0]}, to `9/16` {a[1]}, to `3/4` {a[2]}, above {a[3]}; `N` = 128: {', '.join(a[4:])}."
        in protocol
    )
    gain = [r["reported"]["value"][n] for n in ("32", "128")]
    percent = [f"{100 * g['mean_relative_gain_per_contest_cell']:.2f} %" for g in gain]
    assert f"{_short(gain[0]['mean_gain_per_contest_cell'])} ({percent[0]} of the score)" in protocol
    assert f"{_short(gain[1]['mean_gain_per_contest_cell'])} ({percent[1]})" in protocol
    assert " and ".join(_short(g["mean_gain_per_grid_cell"]) for g in gain) + " per cell" in protocol
    for text in (findings, readme):
        assert f"{percent[0]} (`N` = 32) and {percent[1]} (`N` = 128)" in text
    change = [r["reported"]["pilot_against_evaluation"][n] for n in ("32", "128")]
    assert (
        "changes in "
        + " and ".join(
            f"{c['rule_side_changes']} of {c['cells']} (`N` = {n})" for c, n in zip(change, (32, 128), strict=True)
        )
        in protocol
    )
    assert f"of `E_N` is {max(c['largest_relative_difference'] for c in change):.2f}" in protocol


def test_post_hoc_figures():
    r = _stored()
    protocol, findings, _ = _texts()
    contest = _values(r, "contest", 32)
    parts = [_counts({b: x for b, x in contest.items() if b % 2 == odd}) for odd in (0, 1)]
    with_ref, without = (f"{x[0]} of {x[0] + x[1]}" for x in parts)
    for text in (protocol, findings):
        assert f"{with_ref} positive with them and {without} without (p = {parts[1][2]:.3f}" in text
    right, best, decided, against, constant = {}, {}, {}, {}, {}
    for n in (32, 128):
        cells = [c for c in r["campaigns"]["E"]["cells"] if c["n"] == n]
        ahead = [(c["pilot_ess"] / n, c["pairs"]["rule"]["difference"] > 0) for c in cells]

        def score(t, ahead=ahead):
            return sum((e < t) == a for e, a in ahead)

        right[n] = (score(9 / 16), len(cells))
        best[n] = max(score(e + 1e-12) for e, _ in ahead)
        chosen = [
            c
            for c, x in zip(
                cells, _holm([Fraction(c["pairs"]["rule"]["p_value"]) for c in cells], Fraction(1, 20)), strict=True
            )
            if x
        ]
        decided[n] = len(chosen)
        against[n] = [
            c["name"] for c in chosen if (c["pairs"]["rule"]["difference"] > 0) != (c["pilot_ess"] / n < 9 / 16)
        ]
        for where in ("contest", "all"):
            groups: dict[int, list[float]] = {}
            for c in cells:
                if c["roles"]["contest"] if where == "contest" else c["noise_factor"] ** 2 * 8 >= n:
                    groups.setdefault(c["base"], []).append(c["pairs"]["rule"]["difference"])
            constant[n, where] = _counts({b: fsum(v) for b, v in groups.items()})
        assert score(0.436 if n == 32 else 0.559) == best[n]
    assert right == {32: (179, 207), 128: (122, 149)} and best == {32: 184, 128: 123}
    assert decided == {32: 101, 128: 12}
    assert against == {32: ["s09/x11.2", "s24/x2.8", "s29/x1.4", "s57/x0.7"], 128: []}
    for text in (protocol, findings):
        assert "184 of 207" in text and "123 of 149" in text and " 179" in text and " 122" in text
        assert "near 0.436 `N`" in text and "near 0.559 `N`" in text
    assert "101 of 207" in protocol and "12 of 149" in protocol and "101 of 207" in findings and "12 of 149" in findings
    assert {k: v[:2] for k, v in constant.items()} == {
        (32, "contest"): (47, 8),
        (128, "contest"): (42, 13),
        (32, "all"): (30, 34),
        (128, "all"): (38, 26),
    }
    assert [f"{constant[n, 'all'][2]:.2f}" for n in (32, 128)] == ["0.71", "0.17"]
    for text in (protocol, findings):
        assert all(x in text for x in ("47 of 55", "42 of 55", "30 of 64", "38 of 64", "0.71", "0.17"))
    assert "120 of 127 and 87 of 98 cells" in findings
    for n, want in ((32, (120, 127)), (128, (87, 98))):
        rows = [
            c["pilot_ess"] / n < 9 / 16 for c in r["campaigns"]["E"]["cells"] if c["n"] == n and c["roles"]["contest"]
        ]
        assert (sum(rows), len(rows)) == want


def test_the_zones_of_the_advice_and_the_size_on_the_behind_side():
    r = _stored()
    protocol, findings, readme = _texts()
    cells = r["campaigns"]["E"]["cells"]
    zones: dict[tuple[int, str], tuple[int, int, float]] = {}
    for n in (32, 128):
        for name, low, high, side in (("low", 0, 3 / 8, 1), ("just above", 9 / 16, 3 / 4, -1), ("high", 3 / 4, 99, -1)):
            groups: dict[int, list[float]] = {}
            for c in cells:
                if c["n"] == n and low <= c["pilot_ess"] / n < high:
                    assert name != "low" or c["roles"]["contest"]
                    groups.setdefault(c["base"], []).append(side * c["pairs"]["rule"]["difference"])
            zones[n, name] = _counts({b: fsum(v) for b, v in groups.items()})
    said = {k: f"{v[0]} of {v[0] + v[1]}" for k, v in zones.items()}
    assert [f"{zones[n, 'just above'][2]:.2f}" for n in (32, 128)] == ["0.11", "0.30"]
    for text in (protocol, findings, readme):
        assert f"{said[32, 'low']} and {said[128, 'low']}" in text
        assert said[32, "high"] in text and said[128, "high"] in text
    for text in (protocol, findings):
        assert said[32, "just above"] in text and said[128, "just above"] in text and "0.11" in text and "0.30" in text
    saved = {n: [] for n in (32, 128)}
    for c in cells:
        if c["roles"]["behind"]:
            saved[c["n"]].append(-c["pairs"]["rule"]["difference"] / c["cells"][f"discrete-{c['n']}"]["brier"])
    mean = {n: 100 * fsum(v) / len(v) for n, v in saved.items()}
    assert (f"{mean[32]:.1f}", f"{mean[128]:.2f}") == ("1.6", "0.30")
    assert f"{100 * max(saved[32] + saved[128]):.1f}" == "8.1"
    for text in (protocol, findings, readme):
        assert "1.6 %" in text and "0.30 %" in text and "8.1 %" in text
    contest = {n: [c for c in cells if c["n"] == n and c["roles"]["contest"]] for n in (32, 128)}
    assert (len(contest[32]), len(contest[128])) == (127, 98)
    # the two filters of the contest cells are decided within the family of all evaluated cells per N
    for n, want in ((32, 45), (128, 1)):
        mine = [c for c in cells if c["n"] == n]
        out = _holm([Fraction(c["pairs"]["rule"]["p_value"]) for c in mine], Fraction(1, 20))
        assert sum(x and c["roles"]["contest"] for c, x in zip(mine, out, strict=True)) == want
    t = [r["predictions"][h]["t_test"]["p_value"] for h in TESTS]
    assert "p = 1.5e-6, 2.3e-7, 3.1e-9 and 0.046" in protocol
    assert [f"{x:.2g}" for x in t] == ["1.5e-06", "2.3e-07", "3.1e-09", "0.046"]


def test_lower_cut_offs_were_not_all_evaluated():
    """Why the supplement starts at the baseline of R40: below it, cells of the comparison are missing."""
    r = _stored()
    ran = {(c["n"], c["base"], c["level"]) for c in r["campaigns"]["E"]["cells"]}
    for n in (32, 128):
        differ = [
            (n, c["base"], c["level"]) in ran
            for c in r["campaigns"]["P"]["cells"]
            if (c["ess"][str(n)] * 16 < 9 * n) != (c["noise_factor"] ** 2 * 32 < n)
        ]
        assert 0 < sum(differ) < len(differ)
    assert "lower ones were not tested" in _texts()[0] and "lower ones were not tested" in _texts()[1]
    assert "Lower cut-offs were not tested" in _texts()[2]


def test_pilot_figures_quoted_in_the_deviations():
    r = json.loads((ROOT / "docs/HYBRID_CONTEST_EXPLORATION.json").read_text(encoding="utf-8"))
    text = _flat(PROTOCOL, "\n## Deviations", "\n## Outcome")
    got = _load("hybrid_contest_supplement").supplement(r)["particles"]
    assert [got[n]["rule_beats_every_cut_off"] for n in ("32", "128")] == [True, True]
    assert "(largest p 0.0013 and 0.019)" in text
    assert [f"{got[n]['largest_p_value']:.2g}" for n in ("32", "128")] == ["0.0013", "0.019"]
    for n, ahead, won in ((32, (135, 140), (45, 10)), (128, (93, 101), (41, 15))):
        contest = [c for c in r["campaigns"]["E"]["cells"] if c["n"] == n and c["roles"]["contest"]]
        assert (sum(c["pilot_ess"] / n < 9 / 16 for c in contest), len(contest)) == ahead
        groups: dict[int, list[float]] = {}
        for c in contest:
            groups.setdefault(c["base"], []).append(c["pairs"]["rule"]["difference"])
        assert _counts({b: fsum(v) for b, v in groups.items()})[:2] == won
        assert f"{ahead[0]} of {ahead[1]}" in text and f"{won[0]} of {sum(won)}" in text


def test_the_reading_of_r40_without_symmetry():
    """H45 of R40 with the exact sign test, from the stored cluster values."""
    r40 = json.loads((ROOT / "docs/HYBRID_TRANSFER_RESULTS.json").read_text(encoding="utf-8"))
    values = [x["rule-over-baseline"] for x in r40["clusters"].values() if x["rule-over-baseline"] is not None]
    positive, negative = sum(x > 0 for x in values), sum(x < 0 for x in values)
    assert (positive, negative) == (10, 4)
    assert f"{float(_sign_p(positive, negative)):.3f}" == "0.180"
    assert "p = 0.180" in _texts()[1] and "p = 0.180" in _texts()[2]
