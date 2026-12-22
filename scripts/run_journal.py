"""Restartable campaigns: a journal of finished work units, and an atomic result file.

The first attempt at the registered R41 run was lost when its machine restarted: the runner held
every finished unit in memory and wrote one file at the very end. Nothing was biased by that (no
figure had been written), but the computation was gone. This module is for the *next* runners;
``scripts/hybrid_contest.py`` was registered without it and stays as registered.

``run_journalled(fn, work, path, identity, jobs)`` is ``[fn(job) for job in work]`` with three
additions:

* every finished unit is appended to ``path`` as one line with a checksum and forced to disk, so a
  killed run loses only the units that were in flight,
* a second call with the same ``work`` and ``identity`` computes the missing units only and returns
  what the uninterrupted run returns. That holds because each unit derives its random streams from
  its own seed (``paired.stream_seed``): no generator state crosses a unit, so there is none to save,
* a journal whose ``identity`` or ``work`` differs is refused. ``identity`` must name everything
  that can change a number: seeds, session counts, digests of the runner and of the library, the
  Python version. A unit computed by other code must never be mixed in silently. The order of the keys
  counts in ``work`` (``fn`` may iterate over a unit), not in ``identity``; tuples count as lists.

Every result passes through JSON once, whether it was just computed or read back, so both routes give
the same types (tuples become lists) and the same floats (``repr`` round-trips binary64 exactly).
Results that JSON cannot hold exactly (NaN, infinities, non-string keys) are refused when written.

**Pre-registration.** A journal contains unpublished figures of an unfinished run. Do not open it: a
look at interim figures followed by a decision to stop or go on is optional stopping. ``progress``
reports counts only. Keep the file out of the repository, and delete it once the result is committed.

One process per journal: there is no lock. A torn or altered line is found by its checksum; only an
incomplete *last* line, the trace of a kill during a write, is repaired (dropped and recomputed).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SCHEMA = "ail-run-journal-v1"


class JournalError(RuntimeError):
    """The journal belongs to another run, or is damaged beyond its last line."""


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _string_keys(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _string_keys(v) for k, v in value.items())
    if isinstance(value, list | tuple):
        return all(_string_keys(v) for v in value)
    return True


def _canonical(value: Any) -> str:
    """JSON text of a unit or a result; refuses what would come back as something else."""
    if not _string_keys(value):
        raise ValueError("journalled units and results need string keys: JSON would turn others into strings")
    return json.dumps(value, separators=(",", ":"), allow_nan=False)  # keeps the order of the keys


def _line(body: str) -> bytes:
    return f"{_digest(body)} {body}\n".encode()


def _parse(raw: bytes) -> Any:
    """The content of one complete line; ``ValueError`` if it is torn or altered."""
    digest, _, body = raw.decode("utf-8").rstrip("\n").partition(" ")
    if not raw.endswith(b"\n") or digest != _digest(body):
        raise ValueError("checksum mismatch")
    return json.loads(body)


def _header(work: Sequence[Any], identity: Mapping[str, Any]) -> dict:
    if not _string_keys(identity) or not identity:
        raise ValueError("identity must be a non-empty mapping with string keys")
    return {
        "schema": SCHEMA,
        "identity": json.loads(_dumps(identity)),
        "units": len(work),
        "work_digest": _digest(_canonical(list(work))),  # ordered: fn may iterate over a unit
    }


def _read(path: Path, header: dict) -> tuple[dict[int, Any], int]:
    """Finished units by index, and the length in bytes of the intact part of the file."""
    lines = path.read_bytes().splitlines(keepends=True)
    done: dict[int, Any] = {}
    good = 0
    for number, raw in enumerate(lines):
        try:
            entry = _parse(raw)
        except ValueError as exc:
            if number == len(lines) - 1 and not raw.endswith(b"\n"):
                break  # killed during the write of this line
            raise JournalError(f"{path}: line {number + 1} is damaged ({exc})") from exc
        if number == 0:
            if entry != header:
                differs = sorted(k for k in header if not isinstance(entry, dict) or entry.get(k) != header[k])
                raise JournalError(f"{path}: written by another run (differs in {', '.join(differs)})")
        else:
            index, result = entry
            if type(index) is not int or not 0 <= index < header["units"] or index in done:
                raise JournalError(f"{path}: line {number + 1} names unit {index!r}, which is unknown or a repeat")
            done[index] = result
        good += len(raw)
    return done, good


def progress(path: Path) -> tuple[int, int]:
    """(finished units, all units) of a journal; shows no figure."""
    lines = Path(path).read_bytes().splitlines(keepends=True)
    if not lines or not lines[0].endswith(b"\n"):
        return 0, 0
    return sum(raw.endswith(b"\n") for raw in lines[1:]), _parse(lines[0])["units"]


def run_journalled(
    fn: Callable[[Any], Any],
    work: Sequence[Any],
    path: Path,
    identity: Mapping[str, Any],
    jobs: int = 1,
) -> list[Any]:
    """Results of ``fn`` over ``work`` in order, resuming from ``path`` if it exists."""
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    path = Path(path)
    header = _header(work, identity)
    done, good = _read(path, header) if path.exists() else ({}, 0)
    with open(path, "r+b" if path.exists() else "w+b") as journal:
        journal.truncate(good)
        journal.seek(good)

        def append(body: str) -> None:
            journal.write(_line(body))
            journal.flush()
            os.fsync(journal.fileno())

        def record(index: int, result: Any) -> None:
            body = _canonical(result)
            append(f"[{index},{body}]")
            done[index] = json.loads(body)

        if good == 0:
            append(_dumps(header))
        missing = [i for i in range(len(work)) if i not in done]
        if jobs == 1 or len(missing) < 2:
            for i in missing:
                record(i, fn(work[i]))
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                futures = {pool.submit(fn, work[i]): i for i in missing}
                try:
                    for future in as_completed(futures):
                        record(futures[future], future.result())
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
    return [done[i] for i in range(len(work))]


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` (UTF-8, line ends as given) so that ``path`` is either the old or the whole new file."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(part, path)
