"""Two guards of the test session.

**Constants stay as they are.** A test that leaves a module constant changed makes later tests of the same process check
something else, and whether that shows depends on the order and on how the tests are spread over processes. R44 was
registered with such a defect: a fixture of module scope had its ``yield`` inside the ``MonkeyPatch`` block, the tests
passed in four processes and failed in CI, in one. Every test is therefore followed by a comparison of the upper-case
names of all modules of this repository with their values before it; for a list, dict or set the entries count, not what
is inside them.

**Skips.** With ``AIL_NO_SKIPS=1`` (set in CI) a skipped test fails the session. Several tests skip themselves without
git, without the full history or without a results file. That is right for an sdist and wrong in CI, where a shallow
checkout would turn the evidence chains into a green run that checked nothing. The only skips allowed there are those of
``ALLOWED``.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_CONSTANT = re.compile(r"_*[A-Z][A-Z0-9_]*")
_BEFORE = pytest.StashKey[dict]()
ALLOWED = (
    "the path of the discrete filter depends on the last bit",  # not on Windows
    "the registered run has not produced its results yet",  # R45, until its outcome is committed
)


def _constants() -> dict:
    """Upper-case names of the loaded modules of this repository; containers as shallow copies."""
    out = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if not path or "site-packages" in path or not Path(path).is_relative_to(ROOT):
            continue
        for key, value in list(vars(module).items()):
            if _CONSTANT.fullmatch(key):
                out[name, id(module), key] = value.copy() if isinstance(value, dict | list | set) else value
    return out


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item):
    item.stash[_BEFORE] = _constants()
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item):
    result = yield  # whatever is torn down after this test has been
    now = _constants()
    for where, old in item.stash[_BEFORE].items():
        if where in now and now[where] is not old and now[where] != old:
            pytest.fail(f"{where[0]}.{where[2]} was {old!r:.80} before this test and is {now[where]!r:.80} after it")
    return result


def pytest_sessionfinish(session, exitstatus) -> None:
    if os.environ.get("AIL_NO_SKIPS") != "1":
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = reporter.stats.get("skipped", []) if reporter else []
    reasons = [r.longrepr[2] if isinstance(r.longrepr, tuple) else str(r.longrepr) for r in skipped]
    unexpected = [x for x in reasons if not any(text in x for text in ALLOWED)]
    if unexpected:
        reporter.write_line(f"\nAIL_NO_SKIPS: {len(unexpected)} unexpected skip(s): {sorted(set(unexpected))}")
        session.exitstatus = 1
