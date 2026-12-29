"""Pytest plugin: another C math library, simulated on this machine.

``math.exp``, ``math.log``, ``math.erfc`` and their relatives come from the C library of the platform,
and two libraries may round the last digit differently: a test that compares recomputed figures with
stored ones bit for bit passed on glibc 2.39 and failed on Ubuntu 26.04 and on Windows. Locally such a test
is always green, so this plugin moves the results instead::

    PYTHONPATH=tests python -m pytest -p _fuzzy_libm tests/test_r42_runner.py

Every inexact result moves by -1, 0 or +1 unit in the last place, chosen by a hash of function, arguments and
``AIL_FUZZY_LIBM_SEED`` (default 1): like a real library it always gives the same answer to the same question.
Integers, infinities and NaN are left alone (``exp(0)`` is 1 everywhere), and so is ``sqrt``, which IEEE 754
rounds correctly. The idea is that of the "fuzzy libm" of Verificarlo. Out of reach: the operator ``**``,
modules that took their functions before the plugin was loaded (``random`` is patched by hand) and
processes started by a test.
"""

from __future__ import annotations

import functools
import math
import os
import random

NAMES = (
    "acos",
    "asin",
    "atan",
    "atan2",
    "cos",
    "cosh",
    "erf",
    "erfc",
    "exp",
    "expm1",
    "gamma",
    "lgamma",
    "log",
    "log10",
    "log1p",
    "log2",
    "pow",
    "sin",
    "sinh",
    "tan",
    "tanh",
)
SEED = int(os.environ.get("AIL_FUZZY_LIBM_SEED", "1"))


def fuzzy(function, number: int, seed: int = SEED):
    """``function`` with its inexact results moved by at most one unit in the last place."""

    @functools.wraps(function)
    def moved(*args):
        value = function(*args)
        if not math.isfinite(value) or value == int(value):
            return value
        step = hash((seed, number, *args)) % 3  # hashes of numbers are not salted
        return value if step == 0 else math.nextafter(value, math.inf if step == 1 else -math.inf)

    return moved


def install() -> None:
    for number, name in enumerate(NAMES):
        replacement = fuzzy(getattr(math, name), number)
        setattr(math, name, replacement)
        if hasattr(random, f"_{name}"):
            setattr(random, f"_{name}", replacement)


def pytest_configure(config) -> None:
    install()


def pytest_report_header(config) -> str:
    return f"fuzzy libm: results of {len(NAMES)} functions move by up to one unit in the last place (seed {SEED})"
