"""Cheap guard for scripts/mutation_probe.py (the probe itself runs as its own CI job).

Every mutant anchor must still occur exactly once in the current source, or
the probe would silently stop testing what it claims to test.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("probe", ROOT / "scripts" / "mutation_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize("mid", sorted(probe.MUTANTS))
def test_anchor_occurs_exactly_once(mid):
    rel, old, new, _, expected = probe.MUTANTS[mid]
    text = (ROOT / "src" / rel).read_text(encoding="utf-8")
    assert text.count(old) == 1
    assert old != new
    assert expected and all((ROOT / suite).is_file() for suite in expected)
    assert set(expected.values()) <= {"relation", "guard", "survives"}


def test_catalogue_contains_a_known_survivor_and_a_policy_only_mutant():
    """The probe documents limits, not only successes."""
    verdicts = {(m, s): v for m, row in probe.MUTANTS.items() for s, v in row[4].items()}
    assert verdicts[("M7_rates_swapped_everywhere", probe.METAMORPHIC)] == "survives"
    assert verdicts[("M7_rates_swapped_everywhere", probe.SIMULATION)] == "relation"
    assert verdicts[("M8_policy_looks_one_step_short", probe.CROSS)] == "relation"


def test_unknown_mutant_is_rejected():
    with pytest.raises(ValueError, match="unknown mutants"):
        probe.probe(["M99"])


@pytest.mark.parametrize(
    "message, verdict",
    [
        ("AssertionError: assert 0.1 == 0.2", "relation"),
        ("assert False", "relation"),
        ("Failed: DID NOT RAISE <class 'ValueError'>", "relation"),
        ("ValueError: belief must sum to one", "guard"),
        ("ArithmeticError: outcome probabilities do not sum to one", "guard"),
        ("ZeroDivisionError: float division by zero", "guard"),
        ("TypeError: unsupported operand", "crash"),
        ("collection failure", "crash"),
        ("", "crash"),
    ],
)
def test_failure_classification(message, verdict):
    assert probe.classify(message) == verdict


# ------------------------------------------------------------------ R36: sharded probe in CI
@pytest.mark.parametrize("n", [1, 2, 3, 4, 7])
def test_shards_are_disjoint_and_cover_the_catalogue(n):
    shards = [probe.shard(k, n) for k in range(1, n + 1)]
    flat = [m for s in shards for m in s]
    assert len(flat) == len(set(flat)) and set(flat) == set(probe.MUTANTS)
    assert shards == [probe.shard(k, n) for k in range(1, n + 1)]  # deterministic


def test_ci_shards_are_balanced():
    """No shard of the CI split carries more than 1.35 x the mean mutant cost."""
    n = 4
    loads = [sum(probe.mutant_cost(m) for m in probe.shard(k, n)) for k in range(1, n + 1)]
    assert max(loads) <= 1.35 * sum(loads) / n, loads


def test_every_suite_with_a_mutant_has_a_cost():
    suites = {s for row in probe.MUTANTS.values() for s in row[4]}
    assert suites <= set(probe.SUITE_COST), suites - set(probe.SUITE_COST)


@pytest.mark.parametrize("bad", [(0, 4), (5, 4), (1, 0), (True, 4)])
def test_invalid_shards_are_rejected(bad):
    with pytest.raises(ValueError):
        probe.shard(*bad)


def test_ci_workflow_runs_every_shard():
    import re

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    shards = re.search(r"shard: \[([^\]]*)\]", ci).group(1)
    n = int(re.search(r"--shard \$\{\{ matrix.shard \}\}/(\d+)", ci).group(1))
    assert [int(x) for x in shards.split(",")] == list(range(1, n + 1))


def test_readme_states_the_size_of_the_catalogue():
    """README said 'thirteen mutants' while the catalogue had grown to 56 (found in R36)."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{len(probe.MUTANTS)} mutants (" in readme
