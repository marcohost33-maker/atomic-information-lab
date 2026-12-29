"""The supplement to R45 (few readings, and the run once more): it follows from its cells, and the texts quote it."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from math import comb, fsum
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import hybrid_check_supplement as hs  # noqa: E402
from test_r45_results import _says, evaluate  # noqa: E402

DOC = json.loads((ROOT / "docs" / "HYBRID_CHECK_SUPPLEMENT.json").read_text(encoding="utf-8"))
SIZES = {80: 4, 160: 8, 480: 24, 800: 8}  # readings: sessions


def _rows(readings: int) -> list[dict]:
    return [c for c in DOC["cells"] if c["readings"] == readings]


def _hits(readings: int) -> dict[str, int | None]:
    rows = _rows(readings)
    known = rows[0]["p_simulated"] is not None
    return {
        "quick": sum(7 * min(c["nominal"].values()) <= 0.05 for c in rows),
        "simulated": sum(c["p_simulated"] <= 0.05 for c in rows) if known else None,
        "score_tests_alone": sum(c["nominal"]["assumption"] <= 0.05 for c in rows),
    }


def _exact(hits: int, n: int) -> tuple[float, float]:
    """95 % Clopper-Pearson interval by bisection of the binomial tails; for 0 < hits < n."""

    def at_most(k: int, p: float) -> float:
        return fsum(comb(n, i) * p**i * (1.0 - p) ** (n - i) for i in range(k + 1))

    ends = []
    for k, tail in ((hits - 1, 0.975), (hits, 0.025)):  # the tail falls in p
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2.0
            low, high = (middle, high) if at_most(k, middle) > tail else (low, middle)
        ends.append(low)
    return ends[0], ends[1]


def test_it_was_written_by_this_script_and_covers_every_laboratory_once():
    for name, digest in DOC["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    assert "the registered verdicts stand" in DOC["status"] and DOC["setting"]["seed"] == hs.SEED == 900052
    assert [(c["readings"], c["laboratory"]) for c in DOC["cells"]] == [(n, i) for n in SIZES for i in range(200)]
    assert all(c["sessions"] == SIZES[c["readings"]] for c in DOC["cells"])


def test_the_summary_follows_from_the_cells():
    assert [s["readings"] for s in DOC["summary"]] == list(SIZES)
    for s in DOC["summary"]:
        for name, hits in _hits(s["readings"]).items():
            if hits is None:
                assert s[name] is None
                continue
            got = s[name]
            assert (got["successes"], got["n"]) == (hits, 200)
            assert (got["low"], got["high"]) == pytest.approx(_exact(hits, 200), rel=1e-9)


@pytest.mark.parametrize("readings", [80, 480])
def test_a_laboratory_is_computed_again(readings):
    c = next(c for c in _rows(readings) if not c["at_edge"])
    again = hs._work([c["sessions"], 4, False, c["laboratory"]])
    assert again["p_quick"] == pytest.approx(c["p_quick"], rel=1e-4, abs=1e-6)
    assert again["at_edge"] == c["at_edge"]


# ------------------------------------------------------------------------------- the run once more
REGISTERED = json.loads((ROOT / "docs" / "HYBRID_CHECK_RESULTS.json").read_text(encoding="utf-8"))["cells"]
AGAIN = DOC["once_more"]


def _merged() -> list[dict]:
    return [{**old, **new} for old, new in zip(REGISTERED, AGAIN["cells"], strict=True)]


def test_the_run_once_more_has_the_same_cells_and_the_same_estimates():
    key = ("base", "level", "kind")
    for old, new in zip(REGISTERED, AGAIN["cells"], strict=True):
        assert [old[k] for k in key] == [new[k] for k in key] and len(new["simulated"]) == 19
        assert new["values"] == pytest.approx(old["values"], rel=1e-9)
        for name, m in new["measures"].items():
            if name != "assumption":  # the slopes are used for this one only
                assert m["nominal"] == pytest.approx(old["measures"][name]["nominal"], rel=1e-6, abs=1e-300)
    assert AGAIN["values_moved"] < 1e-9


def test_its_verdicts_follow_from_the_independent_evaluation():
    own = evaluate({"cells": _merged()})
    assert {h: v for h, (v, _figures) in own.items()} == {h: p["verdict"] for h, p in AGAIN["predictions"].items()}
    assert AGAIN["control"]["pass"]


def test_equal_score_tests_do_not_decide_the_verdict_on_naming():
    """With two instruments and estimated rates the score tests of the two back-actions are equal: a tie, not a name."""
    sure, tied, cells = 0, Counter(), 0
    for c, o in zip(AGAIN["cells"], REGISTERED, strict=True):
        if c["kind"] not in ("noise_common", "noise_rare", "backaction", "returning") or c["p_quick"] > 0.05:
            continue
        sizes = {n: abs(z) for n, z in c["score_tests"].items()}
        first = {n for n, v in sizes.items() if v >= max(sizes.values()) * (1.0 - 1e-9)}
        wrong = o["knowing"]["parameter"]
        cells, sure = cells + 1, sure + (first == {wrong})
        if len(first) > 1 and wrong in first:
            tied[c["kind"]] += 1
    hits, low, high = AGAIN["predictions"]["H75"]["named_right"]["hits"], *_exact(sure, cells)
    assert sure <= hits <= sure + tied.total() and set(tied) == {"backaction"} and low >= 0.75
    protocol = " ".join((ROOT / "docs" / "HYBRID_CHECK_PROTOCOL.md").read_text(encoding="utf-8").split())
    assert f"{hits} of {cells} in H75 is partly chance. In {tied.total()} cells with a wrong back-action" in protocol
    assert f"it is {sure} to {sure + tied.total()} of {cells}; the lower end, {100 * low:.1f} to " in protocol
    assert f"{100 * high:.1f} %, confirms the prediction" in protocol


def test_what_changed_is_listed():
    for check, says in (("p_quick", "quick"), ("p_simulated", "simulated")):
        changed = [
            (c["base"], c["level"], c["kind"])
            for c, o in zip(_merged(), REGISTERED, strict=True)
            if _says(c)[says] != _says(o)[says]
        ]
        assert changed == [(x["base"], x["level"], x["kind"]) for x in AGAIN["changed"][check]]
    for name, moved in AGAIN["score_tests_moved"].items():
        gaps = [
            abs(c["score_tests"][name] - o["score_tests"][name])
            for c, o in zip(AGAIN["cells"], REGISTERED, strict=True)
        ]
        assert (moved["largest"], moved["median"]) == pytest.approx((max(gaps), median(gaps)), abs=1e-12)


def test_the_note_of_the_command_line_quotes_the_file():
    source = (ROOT / "src" / "atomic_information_lab" / "__main__.py").read_text(encoding="utf-8")
    assert f"({_hits(80)['quick']} of 200 with 80 readings at level 0.05)" in source


def test_the_texts_quote_the_run_once_more():
    protocol = " ".join((ROOT / "docs" / "HYBRID_CHECK_PROTOCOL.md").read_text(encoding="utf-8").split())
    p = AGAIN["predictions"]
    assert {v["verdict"] for v in p.values()} == {"CONFIRMED"} and "give the same eight verdicts" in protocol
    changed = {k: len(v) for k, v in AGAIN["changed"].items()}
    assert f"differently in {changed['p_simulated']} cells, `quick` in {changed['p_quick']}." in protocol
    h70, h73 = p["H70"]["rejected"], p["H73"]["quick_minus_simulated"]
    assert f"| H69 | CONFIRMED | 8 of 192 | CONFIRMED | {p['H69']['rejected']['hits']} of 192 |" in protocol
    assert f"| CONFIRMED | {h70['mean']:.4f} ({h70['low']:.4f} to {h70['high']:.4f}) |" in protocol
    assert f"| CONFIRMED | {h73['mean']:.3f} ({h73['low']:.3f} to {h73['high']:.3f}) |" in protocol
    moved = AGAIN["score_tests_moved"]
    gaps = sorted(
        (abs(c["score_tests"][n] - o["score_tests"][n]), c["base"])
        for c, o in zip(AGAIN["cells"], REGISTERED, strict=True)
        for n in moved
        if n != "bias_ar"
    )
    (others, _), (odd, base) = gaps[-2:]
    said = (
        f"by up to {moved['bias_ar']['largest']:.2f} (median {moved['bias_ar']['median']:.4f}), every other one by at"
    )
    assert f"{said} most {others:.2f}," in protocol
    assert f"17 per reading (base setting {base}, {odd:.2f}), where the quotient" in protocol
    found = {k: sum(c["p_quick"] <= 0.05 for c in AGAIN["cells"] if (c["kind"] == "right") is k) for k in (True, False)}
    assert found[True] == 4 and f"so {found[False]} of 448 wrong laboratories instead of 270" in protocol


def test_the_texts_quote_the_supplement():
    protocol, findings, readme, changes = (
        " ".join((ROOT / p).read_text(encoding="utf-8").split())
        for p in ("docs/HYBRID_CHECK_PROTOCOL.md", "docs/FINDINGS.md", "README.md", "CHANGELOG.md")
    )
    for s in DOC["summary"]:
        shares = [s[k] for k in ("quick", "simulated", "score_tests_alone")]
        cells = [f"{v['successes']} ({100 * v['low']:.1f} to {100 * v['high']:.1f} %)" if v else "" for v in shares]
        edge = sum(bool(c["at_edge"]) for c in _rows(s["readings"]))
        assert " ".join(f"| {s['readings']} | {s['sessions']} | {' | '.join(cells)} | {edge} |".split()) in protocol
        assert s["simulated"] is None or s["simulated"]["low"] < 0.05 < s["simulated"]["high"]
    few, more, many = (_hits(n) for n in (80, 160, 480))
    simulated = [_hits(n)["simulated"] for n in SIZES if _hits(n)["simulated"] is not None]
    assert f"rejects {sum(simulated)} of {200 * len(simulated)} right laboratories with 80 to 480 readings" in findings
    assert DOC["summary"][0]["quick"]["low"] > 0.05 and DOC["summary"][1]["quick"]["low"] < 0.05
    assert f"it rejects {few['simulated']} at 0.05 and the quick one {few['quick']}; " in findings
    assert f"160 readings {more['simulated']} and {more['quick']}, with 480 {many['simulated']} and " in findings
    assert f"{many['quick']}. The score tests cause it: alone they reject {few['score_tests_alone']} of 200" in findings
    assert f"the quick check rejects {few['quick']}, the simulated one {few['simulated']} (exploratory" in readme
    assert f"rejects {few['quick']} of 200 right models, the simulated one {few['simulated']}." in changes
    # why: without the score tests nearly nobody is rejected, and the edge is mostly that of the start
    others = [min(v for k, v in c["nominal"].items() if k != "assumption") for c in _rows(80)]
    assert sum(7 * p <= 0.05 for p in others) <= 10
    for n in (80, 160):
        names = [e for c in _rows(n) for e in c["at_edge"]]
        assert max(set(names), key=names.count) == "prior_one"
