"""Crash- and race-safe appends for result files written by parallel slurm arrays.

WHY THIS EXISTS
---------------
Every benchmark and diagnostic here is run as a slurm array where 10-16 tasks append
to ONE shared output file.  The naive pattern

    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)

is not safe for these files.  A write to a file opened in append mode is only atomic
up to the pipe buffer (typically 4 KiB), and these rows carry a full Fv sequence and a
mutation trajectory, so two tasks finishing at the same moment interleave mid-row.

This is not hypothetical: it silently destroyed two results in v6_holdout.csv and
v6_budget_grad10.csv, and left three fragment lines in v4_nocdr_tune.csv.  It is
especially nasty because ``pandas.read_csv`` does NOT raise on the damage -- it read
the corrupted v4 file as 753 rows instead of 750, with the fragments appearing as
extra rows whose numeric columns are all NaN and therefore silently skipped by
``mean``/``sum``.  In that case the tear happened to truncate the row; had it shifted
fields instead, values would have landed in the wrong columns and been averaged in
without any signal at all.

The fix is an exclusive advisory lock (``fcntl.flock``) held across the whole
read-decide-write cycle, with the header decided *under* the lock -- checking
``os.path.exists`` before opening is itself a race when two tasks start together.
Verified on this cluster's ceph mount: 240 concurrent processes writing long rows
produced 240 well-formed rows and exactly one header.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
from typing import Any, Iterable, Mapping


def _locked_append(path: str, emit) -> None:
    """Open ``path`` for append under an exclusive lock and hand the handle to ``emit``.

    ``emit(fh, is_empty)`` does the writing; ``is_empty`` is decided under the lock so
    exactly one process ever writes a header.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", newline="") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            emit(fh, fh.tell() == 0)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def append_csv_row(path: str, header: Iterable[str], row: Mapping[str, Any],
                   extrasaction: str = "ignore") -> None:
    """Append one dict row to a CSV, writing the header iff the file is empty."""
    header = list(header)

    def emit(fh, is_empty):
        w = csv.DictWriter(fh, fieldnames=header, extrasaction=extrasaction)
        if is_empty:
            w.writeheader()
        w.writerow(row)

    _locked_append(path, emit)


def append_csv_rows(path: str, header: Iterable[str], rows: Iterable[Mapping[str, Any]],
                    extrasaction: str = "ignore") -> int:
    """Append MANY dict rows under a SINGLE lock acquisition. Returns the row count.

    Calling ``append_csv_row`` in a loop is correct but pathologically slow when the file
    lives on a network mount and several array tasks are writing at once: each call
    reopens the file and takes an exclusive flock, so N rows from T tasks cost N*T lock
    round-trips over NFS. The AbMPNN pool run stalled exactly this way -- 14 concurrent
    tasks x 39 candidates each, tasks sitting in the write loop long after they had
    finished sampling, with only 5-6 of 39 rows landing per parent.

    One task's rows are one logical block, so take the lock once and write them together.
    """
    header = list(header)
    rows = list(rows)

    def emit(fh, is_empty):
        w = csv.DictWriter(fh, fieldnames=header, extrasaction=extrasaction)
        if is_empty:
            w.writeheader()
        w.writerows(rows)

    _locked_append(path, emit)
    return len(rows)


def append_jsonl(path: str, record: Any) -> None:
    """Append one JSON record as a line."""
    def emit(fh, _is_empty):
        fh.write(json.dumps(record) + "\n")

    _locked_append(path, emit)
