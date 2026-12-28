"""The post hoc supplement to R42: its summary follows from its cells, and the texts quote it correctly."""

from __future__ import annotations

import hashlib
import json
import sys
from math import comb, fsum
from pathlib import Path

import pytest

from atomic_information_lab import merged_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import hybrid_merge_supplement as hs  # noqa: E402
from test_r42_results import _interval, _short  # noqa: E402

DOC = json.loads((ROOT / "docs" / "HYBRID_MERGE_SUPPLEMENT.json").read_text(encoding="utf-8"))


def test_it_was_written_by_these_files_and_covers_every_cell_once():
    for name, digest in DOC["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    assert [(c["base"], c["level"]) for c in DOC["cells"]] == [(b, level) for b in range(64) for level in range(6)]
    registered = json.loads((ROOT / "docs" / "HYBRID_MERGE_RESULTS.json").read_text(encoding="utf-8"))["setting"]
    assert DOC["setting"]["design_digest"] == registered["design_digest"] and "no verdict" in DOC["status"]


def test_the_summary_follows_from_the_cells():
    for key, got in DOC["summary"].items():
        own, other = key.split("/")
        a, b = (
            [fsum(c["scores"][n]["current"] for c in DOC["cells"][6 * i : 6 * i + 6]) for i in range(64)]
            for n in (own, other)
        )
        wins = sum(x < y for x, y in zip(a, b, strict=True))
        assert (got["positive"], got["negative"]) == (wins, 64 - wins), key
        tail = 2 * sum(comb(64, k) for k in range(min(wins, 64 - wins) + 1)) / 2**64
        assert got["p_value"] == pytest.approx(min(1.0, tail), rel=1e-9)
        cells = [c for c in DOC["cells"] if c["scores"][own]["current"] < c["scores"][other]["current"]]
        assert got["cells_closer_by_level"] == [sum(c["level"] == level for c in cells) for level in range(6)]


def test_one_cell_is_reproduced():
    old = DOC["cells"][6 * 31 + 5]
    st = hs.hm.hc.cell_setting(hs.hm.hc.draw_bases(hs.hm.BASE_SEED)[31], 5)
    model, plan = hs.hm.hb.model_of(st), st["long_cycle"] * hs.hm.hc.LONG_REPEAT
    readings = hs.simulate_session(model, plan, hs.hm.stream_seed(hs.hm.BASE_SEED, hs.CAMPAIGN, 31, 5, 0)).readings
    reference = merged_filter(model, plan, readings, width=hs.hm.REFERENCE_WIDTH)
    for name, filtered in (
        ("merged-w1", merged_filter(model, plan, readings, width=1.0)),
        (hs.hm.ONE, hs.hm.one_gaussian_filter(model, plan, readings)),
    ):
        new = hs.hm._score(filtered, reference, 0.0)
        for column in ("current", "initial"):
            assert new[column] == pytest.approx(old["scores"][name][column], rel=1e-3), (name, column)


def test_the_texts_quote_the_supplement():
    protocol, findings, readme = (
        (ROOT / p).read_text(encoding="utf-8")
        for p in ("docs/HYBRID_MERGE_PROTOCOL.md", "docs/FINDINGS.md", "README.md")
    )
    s = DOC["summary"]
    for key, v in s.items():
        own, other = key.split("/")
        levels = ", ".join(map(str, v["cells_closer_by_level"]))
        row = (
            f"| `{own}` | `{other}` | {v['positive']} / {v['negative']} | {_short(v['p_value'])} | "
            f"{_interval(v['log10_gain'])} | {v['times_faster']:.0f} | {levels} |"
        )
        assert (row in protocol) == (own != "merged-w0.5"), key
    w, one, less = (
        s[k] for k in ("merged-w1/discrete-4096", "one-gaussian/discrete-4096", "one-gaussian/discrete-1024")
    )
    assert f"closer in {w['positive']} of 64 base settings and {w['times_faster']:.0f} times faster" in findings
    assert f"{less['positive']} of 64 base settings (p = {_short(less['p_value'])}, undecided)" in findings
    assert f"against `discrete-4096` in {one['positive']} of 64 (post hoc)" in findings
    behind = [64 - n for n in w["cells_closer_by_level"][:2]]
    assert f"closer than `width` = 1 in {behind[0]} and {behind[1]} of 64 cells" in readme
    assert f"takes {w['times_faster']:.0f} times as long" in readme and f"({one['positive']} of 64)" in readme
