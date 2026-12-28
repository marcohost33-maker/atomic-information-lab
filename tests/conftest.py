"""With ``AIL_NO_SKIPS=1`` (set in CI) a skipped test fails the session.

Several tests skip themselves without git, without the full history or without a results file. That is right for
an sdist and wrong in CI, where a shallow checkout would turn the evidence chains into a green run that checked
nothing. The only skips allowed there are those of ``ALLOWED``.
"""

from __future__ import annotations

import os

ALLOWED = (
    "the path of the discrete filter depends on the last bit",  # not on Windows
    "the registered run has not produced its results yet",  # R44, until its outcome is committed
)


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
