"""The test tools themselves: ``_fuzzy_libm`` (another math library) and the two guards of ``conftest.py``."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import _fuzzy_libm as fl  # noqa: E402


def test_results_move_by_at_most_one_unit_and_always_the_same_way():
    f = fl.fuzzy(math.exp, 8, seed=1)
    xs = [k / 64 for k in range(-640, 641) if k]
    steps = [round((f(x) - math.exp(x)) / math.ulp(math.exp(x))) for x in xs]
    assert set(steps) <= {-1, 0, 1} and all(steps.count(s) > len(xs) / 5 for s in (-1, 0, 1))
    assert [f(x) for x in xs] == [f(x) for x in xs]
    assert [f(x) for x in xs] != [fl.fuzzy(math.exp, 8, seed=2)(x) for x in xs]


def test_exact_results_stay_exact():
    assert fl.fuzzy(math.exp, 0)(0.0) == 1.0 and fl.fuzzy(math.log2, 1)(8.0) == 3.0
    assert fl.fuzzy(math.erfc, 2)(math.inf) == 0.0 and fl.fuzzy(math.log, 3)(1.0) == 0.0
    assert math.isnan(fl.fuzzy(math.exp, 4)(math.nan)) and "sqrt" not in fl.NAMES


def _pytest(folder: Path, text: str, *args: str, **env: str) -> subprocess.CompletedProcess:
    (folder / "test_sample.py").write_text(text, encoding="utf-8")
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("AIL_", "PYTEST_"))}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args, str(folder)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        cwd=folder,
        env={**clean, "PYTHONPATH": str(TESTS), **env},
        check=False,
    )


BITWISE = """
from math import erfc
STORED = {stored!r}
def test_bitwise():
    assert [erfc(k / 7) for k in range(1, 40)] == STORED
def test_with_tolerance():
    assert all(abs(erfc(k / 7) - s) <= 1e-12 * s for k, s in zip(range(1, 40), STORED))
"""


def test_a_bitwise_comparison_passes_here_and_fails_with_another_library(tmp_path):
    own = getattr(math.erfc, "__wrapped__", math.erfc)  # that of the platform, also if the plugin is loaded here
    text = BITWISE.format(stored=[own(k / 7) for k in range(1, 40)])
    assert _pytest(tmp_path, text).returncode == 0
    moved = _pytest(tmp_path, text, "-p", "_fuzzy_libm")
    assert moved.returncode == 1 and "1 failed, 1 passed" in moved.stdout and "test_bitwise" in moved.stdout


SKIPS = """
import pytest
def test_runs():
    pass
@pytest.mark.skipif(True, reason={reason!r})
def test_skips():
    pass
"""


@pytest.mark.parametrize(
    ("reason", "strict", "code"),
    [
        ("needs the full git history", "1", 1),
        ("needs the full git history", "0", 0),
        ("the path of the discrete filter depends on the last bit", "1", 0),
    ],
)
def test_an_unexpected_skip_fails_the_strict_session_only(tmp_path, reason, strict, code):
    shutil.copy(TESTS / "conftest.py", tmp_path)
    run = _pytest(tmp_path, SKIPS.format(reason=reason), AIL_NO_SKIPS=strict)
    assert run.returncode == code and "1 passed, 1 skipped" in run.stdout
    assert ("1 unexpected skip(s)" in run.stdout) is (code == 1)


def test_a_skipped_module_counts_too(tmp_path):
    shutil.copy(TESTS / "conftest.py", tmp_path)
    text = "import pytest\npytest.skip('no results yet', allow_module_level=True)\n"
    (tmp_path / "test_other.py").write_text("def test_runs():\n    pass\n", encoding="utf-8")
    run = _pytest(tmp_path, text, AIL_NO_SKIPS="1")
    assert run.returncode == 1 and "no results yet" in run.stdout


LEAK = """
import pytest
import settings
@pytest.fixture(scope="module")
def small():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "TRAIN", 12)
        mp.setitem(settings.LIMITS, "low", 0)
        {inside}
    {outside}
def test_with_small_numbers(small):
    assert small == 24
def test_registered_number():
    assert settings.TRAIN == 24
"""


@pytest.mark.parametrize(
    ("inside", "outside", "code"),
    [("yield 2 * settings.TRAIN", "pass", 1), ("out = 2 * settings.TRAIN", "return out", 0)],
)
def test_a_constant_left_changed_is_reported_at_the_test_that_did_it(tmp_path, inside, outside, code):
    """The defect of R44 in small. In the other order, or in two processes, the second test would pass."""
    shutil.copy(TESTS / "conftest.py", tmp_path)
    (tmp_path / "settings.py").write_text("TRAIN = 24\nLIMITS = {'low': 1}\nstate = 0\n", encoding="utf-8")
    text = LEAK.format(inside=inside, outside=outside)
    run = _pytest(tmp_path, text)
    assert run.returncode == code
    assert ("settings.TRAIN was 24 before this test and is 12 after it" in run.stdout) is (code == 1)
    assert ("ERROR test_sample.py::test_with_small_numbers" in run.stdout) is (code == 1)


def test_a_changed_entry_is_seen_and_a_restored_or_lower_case_one_is_not(tmp_path):
    shutil.copy(TESTS / "conftest.py", tmp_path)
    (tmp_path / "settings.py").write_text("TRAIN = 24\nLIMITS = {'low': 1}\nstate = 0\n", encoding="utf-8")
    text = """
import settings
def test_entry():
    settings.LIMITS["low"] = 0
def test_restored(monkeypatch):
    monkeypatch.setitem(settings.LIMITS, "low", 5)
    monkeypatch.setattr(settings, "TRAIN", 1)
def test_lower_case():
    settings.state = 1
"""
    run = _pytest(tmp_path, text)
    assert run.returncode == 1 and "3 passed, 1 error" in run.stdout
    assert "settings.LIMITS was {'low': 1} before this test and is {'low': 0} after it" in run.stdout
