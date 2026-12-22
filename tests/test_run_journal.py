"""The restart facility for registered campaigns (scripts/run_journal.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import hybrid_contest as hc  # noqa: E402
import run_journal as rj  # noqa: E402

IDENTITY = {"seed": 7, "runner": "abc", "python": "3.x"}


def unit(job):
    """A deterministic unit with floats that need all 17 digits, and a tuple."""
    a, b = job
    return {"z": a / 7 + b * 0.1, "a": (a, b), "tiny": 5e-324 * a}


class Killed(BaseException):
    pass


def killed_after(k, calls):
    def fn(job):
        if len(calls) == k:
            raise Killed
        calls.append(job)
        return unit(job)

    return fn


WORK = [(i, i * i) for i in range(9)]
PLAIN = json.loads(json.dumps([unit(j) for j in WORK]))


@pytest.mark.parametrize("k", [0, 1, 4, 8])
def test_a_killed_run_resumes_to_the_uninterrupted_result_and_repeats_nothing(tmp_path, k):
    path, first, second = tmp_path / "j", [], []
    with pytest.raises(Killed):
        rj.run_journalled(killed_after(k, first), WORK, path, IDENTITY)
    assert rj.progress(path) == (k, len(WORK))
    out = rj.run_journalled(killed_after(99, second), WORK, path, IDENTITY)
    assert json.dumps(out) == json.dumps(PLAIN)  # bit for bit, order of the keys included
    assert first + second == WORK


def test_fresh_and_resumed_results_have_the_same_types(tmp_path):
    fresh = rj.run_journalled(unit, WORK, tmp_path / "j", IDENTITY)
    read_back = rj.run_journalled(killed_after(0, []), WORK, tmp_path / "j", IDENTITY)
    assert fresh == read_back == PLAIN
    assert type(fresh[0]["a"]) is type(read_back[0]["a"]) is list


def test_parallel_equals_serial(tmp_path):
    assert rj.run_journalled(unit, WORK, tmp_path / "j", IDENTITY, jobs=2) == PLAIN
    assert rj.progress(tmp_path / "j") == (9, 9)


@pytest.mark.parametrize("cut", [1, 20, 66, 90])
def test_a_line_torn_by_the_kill_is_dropped_and_recomputed(tmp_path, cut):
    path, calls = tmp_path / "j", []
    rj.run_journalled(unit, WORK, path, IDENTITY)
    raw = path.read_bytes()
    last = len(raw.splitlines(keepends=True)[-1])
    assert cut < last
    path.write_bytes(raw[:-cut])
    assert rj.run_journalled(killed_after(99, calls), WORK, path, IDENTITY) == PLAIN
    assert len(calls) == 1
    assert path.read_bytes() == raw


def test_a_torn_long_line_leaves_nothing_behind_a_shorter_one(tmp_path):
    """Killed while a long line was written, killed again after a shorter one: still readable."""
    path, calls = tmp_path / "j", []
    work = [1, 500]

    def text(job):
        if calls:
            raise Killed
        calls.append(job)
        return "x" * job

    header = rj._line(rj._dumps(rj._header(work, IDENTITY)))
    path.write_bytes(header + rj._line('[1,"' + "x" * 500 + '"]')[:-9])
    with pytest.raises(Killed):
        rj.run_journalled(text, work, path, IDENTITY)
    assert rj.progress(path) == (1, 2)
    assert rj.run_journalled(lambda job: "x" * job, work, path, IDENTITY) == ["x", "x" * 500]


def test_every_line_is_forced_to_disk(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(rj.os, "fsync", synced.append)
    rj.run_journalled(unit, WORK, tmp_path / "j", IDENTITY)
    assert len(synced) == 1 + len(WORK)


def test_a_kill_during_the_very_first_line_starts_over(tmp_path):
    path = tmp_path / "j"
    path.write_bytes(b"0123abc")
    assert rj.progress(path) == (0, 0)
    assert rj.run_journalled(unit, WORK, path, IDENTITY) == PLAIN


@pytest.mark.parametrize("line", [0, 3, 9])
def test_an_altered_complete_line_is_an_error_even_at_the_end(tmp_path, line):
    path = tmp_path / "j"
    rj.run_journalled(unit, WORK, path, IDENTITY)
    lines = path.read_bytes().splitlines(keepends=True)
    lines[line] = lines[line].replace(b"0", b"1", 1) if b"0" in lines[line] else b"x" + lines[line]
    path.write_bytes(b"".join(lines))
    with pytest.raises(rj.JournalError, match=f"line {line + 1} is damaged"):
        rj.run_journalled(unit, WORK, path, IDENTITY)


def test_a_repeated_or_unknown_unit_is_an_error(tmp_path):
    path = tmp_path / "j"
    rj.run_journalled(unit, WORK, path, IDENTITY)
    raw = path.read_bytes()
    for body in ("[3,{}]", "[9,{}]", "[-1,{}]", "[true,{}]"):
        path.write_bytes(raw + rj._line(body))
        with pytest.raises(rj.JournalError, match="unknown or a repeat"):
            rj.run_journalled(unit, WORK, path, IDENTITY)


@pytest.mark.parametrize(
    ("work", "identity", "field"),
    [
        (WORK, {**IDENTITY, "seed": 8}, "identity"),
        (WORK, {**IDENTITY, "runner": "abd"}, "identity"),
        (WORK[::-1], IDENTITY, "work_digest"),
        (WORK[:-1], IDENTITY, "units, work_digest"),
    ],
)
def test_units_of_another_run_are_never_mixed_in(tmp_path, work, identity, field):
    path = tmp_path / "j"
    rj.run_journalled(unit, WORK, path, IDENTITY)
    before = path.read_bytes()
    with pytest.raises(rj.JournalError, match=field):
        rj.run_journalled(unit, work, path, identity)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), {1: 2}, [{"a": {2: 3}}]])
def test_results_json_cannot_hold_exactly_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        rj.run_journalled(lambda _job: bad, [0], tmp_path / "j", IDENTITY)


@pytest.mark.parametrize("jobs", [0, -1, True, 1.0])
def test_bad_arguments(tmp_path, jobs):
    with pytest.raises(ValueError):
        rj.run_journalled(unit, WORK, tmp_path / "j", IDENTITY, jobs=jobs)
    with pytest.raises(ValueError):
        rj.run_journalled(unit, WORK, tmp_path / "k", {})


def test_a_real_kill_of_the_process(tmp_path):
    """``os._exit`` in the third unit: no cleanup runs, as when the machine goes away."""
    code = (
        "import os, sys\n"
        f"sys.path[:0] = [{str(ROOT / 'scripts')!r}, {str(ROOT / 'tests')!r}, {str(ROOT / 'src')!r}]\n"
        "from test_run_journal import IDENTITY, WORK, unit\n"
        "import run_journal as rj\n"
        "fn = lambda job: os._exit(9) if job == WORK[3] else unit(job)\n"
        "rj.run_journalled(fn, WORK, sys.argv[1], IDENTITY)\n"
    )
    path = tmp_path / "j"
    assert subprocess.run([sys.executable, "-c", code, str(path)]).returncode == 9
    assert rj.progress(path) == (3, 9)
    assert rj.run_journalled(unit, WORK, path, IDENTITY) == PLAIN


def test_units_of_the_registered_campaign_survive_the_journal_bit_for_bit(tmp_path):
    """The work units of R41 (pilot settings, few sessions) return the same rows through a journal."""
    bases = hc.draw_bases(hc.PILOT_SEED)[:2]
    work = hc._jobs("P", [(b["index"], 0) for b in bases], bases, 1, hc.PILOT_SEED)
    direct = [hc._work(job)[4] for job in work]
    through = rj.run_journalled(hc._work, work, tmp_path / "j", {"seed": hc.PILOT_SEED})
    assert [r[4] for r in through] == json.loads(json.dumps(direct))


def test_write_atomic_replaces_whole_files_and_keeps_line_ends(tmp_path, monkeypatch):
    path = tmp_path / "r.json"
    rj.write_atomic(path, "old\n")
    assert path.read_bytes() == b"old\n"

    def fail(*_args):
        raise OSError("disk went away")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        rj.write_atomic(path, "new\n")
    assert path.read_bytes() == b"old\n"


def test_a_unit_with_another_order_of_its_keys_is_other_work(tmp_path):
    """``fn`` may iterate over a unit, so the order of its keys can change a result (Codex on pull request 15)."""
    path = tmp_path / "j"
    assert rj.run_journalled(list, [{"fast": 1, "precise": 2}], path, IDENTITY) == [["fast", "precise"]]
    with pytest.raises(rj.JournalError, match="work_digest"):
        rj.run_journalled(list, [{"precise": 2, "fast": 1}], path, IDENTITY)


def test_units_whose_keys_json_would_turn_into_strings_are_refused(tmp_path):
    path = tmp_path / "j"
    with pytest.raises(ValueError, match="string keys"):
        rj.run_journalled(list, [{1: "a"}], path, IDENTITY)
    assert not path.exists()


def test_the_order_of_the_identity_does_not_matter(tmp_path):
    path = tmp_path / "j"
    first = rj.run_journalled(unit, WORK, path, {"seed": 1, "code": "a"})
    assert rj.run_journalled(unit, WORK, path, {"code": "a", "seed": 1}) == first
