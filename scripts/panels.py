"""Canonical antibody panel definitions -- the single source of truth.

WHY THIS FILE EXISTS
--------------------
Panel sizes drifted across rounds (60 / 56 / 55 / 50 / 46 / 40 all appear in
older docs and figures) because three different things were being counted:

  * how many PDB *files* a run touched,
  * how many of those had a native TAP flag,
  * how many *distinct antibodies* those files actually represent.

The last one is the only defensible denominator.  The 50-row tuning panel
contains only **40 distinct Fv sequences**: seven groups of PDB entries are the
same antibody crystallised in different complexes, so their native sequence --
and therefore every TAP metric, every mutation the search can make, and every
flag it can clear -- is byte-identical.  Counting them separately silently
weights those antibodies 2x (one group 5x) in every panel total.

Verified by exact reconstruction: native Fv sequences were recovered from
``final_seq`` by undoing the recorded mutation trajectory in reverse, for all
50 tuning and all 55 holdout rows, with zero mismatches.  Deduplicating those
sequences reproduces exactly the same seven groups found independently by
grouping on (vh_len, vl_len, native PSH/PPC/PNC/SFvCSP), which is the signature
older scripts can cheaply use when sequences are not to hand.

THE RULE
--------
**Deduplicate by exact native Fv sequence.  Report n = distinct antibodies.**

  * TUNING  : 50 rows -> **40** distinct    (7 duplicate groups)
  * HOLDOUT : 55 rows -> **55** distinct    (clean)
  * T0      : 56 rows -> **47** distinct    (7 duplicate groups)

Representative = alphabetically first PDB ID in the group (case-insensitive),
so the choice is deterministic and stable across reruns.

Leakage between tuning and holdout is zero: no shared sequence, and no
cross-panel pair at >=90% identity.

THE T0 (INVERSE-FOLDING SAMPLING) PANEL.  T0 draws from the same structure pool
as TUNING and inherits the same duplicate groups (minus 4nco, absent here, so
the 5-way group is 4-way).  It is the 56 antibodies with 30 sampled draws from
ALL FOUR models -- fampnn's draws live in ``outputs/causal_{pdb}_psh167.csv``
under ``arm=pool``, the other three in ``outputs/cross_model_{pdb}_{model}.csv``.

Three different statistics get reported off this panel and they are NOT
interchangeable -- always say which one a number is:
  * ANY-OF-30  : does ANY of the 30 draws clear the flag?  An oracle/ceiling.
  * BEST-OF-30 : does the single draw selected by aggregate risk clear it?
                 This is what a pipeline would actually ship, and it is much
                 lower than the oracle -- e.g. ESM-IF PPC 100% vs 55%.
  * ARGMAX     : does the single greedy (temperature~0) decode clear it?
Per-antibody TAP for all three is in ``outputs/t0_rescored.csv``
(scripts/rescore_t0_panel.py); the per-draw scores are in the files above.
"""
from __future__ import annotations

import csv
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_PANEL_DIR = os.path.join(_HERE, os.pardir, "data")


def _load():
    with open(os.path.join(_PANEL_DIR, "panels.json")) as fh:
        return json.load(fh)


_P = _load()

#: Deduplicated panels -- use these as the denominator in every table.
TUNING = list(_P["tuning"]["representatives"])       # 40 distinct antibodies
HOLDOUT = list(_P["holdout"]["representatives"])     # 55 distinct antibodies
T0 = list(_P["t0"]["representatives"])               # 47 distinct antibodies

#: The 34-antibody evaluation panel used in the paper (tuning antibodies classical TAP could score).
with open(os.path.join(_PANEL_DIR, "paper_panel_34.txt")) as _fh:
    PAPER34 = [_l.strip() for _l in _fh if _l.strip()]

#: representative -> all PDB IDs sharing that native Fv sequence
TUNING_GROUPS = {k: list(v) for k, v in _P["tuning"]["groups"].items()}
HOLDOUT_GROUPS = {k: list(v) for k, v in _P["holdout"]["groups"].items()}
T0_GROUPS = {k: list(v) for k, v in _P["t0"]["groups"].items()}

#: any PDB ID -> its representative
TUNING_REP = {m: r for r, ms in TUNING_GROUPS.items() for m in ms}
HOLDOUT_REP = {m: r for r, ms in HOLDOUT_GROUPS.items() for m in ms}
T0_REP = {m: r for r, ms in T0_GROUPS.items() for m in ms}

_REPS = {"tuning": TUNING_REP, "holdout": HOLDOUT_REP, "t0": T0_REP}

#: representative -> native "VH|VL"
TUNING_SEQS = dict(_P["tuning"]["seqs"])
HOLDOUT_SEQS = dict(_P["holdout"]["seqs"])
T0_SEQS = dict(_P["t0"]["seqs"])


def dedupe(rows, pdb_key="pdb", panel="tuning", keep="first"):
    """Collapse rows to one per distinct antibody.

    Parameters
    ----------
    rows : iterable of mappings, each carrying a PDB ID under ``pdb_key``.
    panel : "tuning", "holdout" or "t0" -- which group table to resolve against.
    keep : "first" keeps the earliest row seen for each antibody.  Rows whose
        PDB ID is not in the panel are passed through unchanged (and warned
        about by the caller if that matters).

    Returns
    -------
    list of rows, one per distinct antibody, order preserved.
    """
    rep = _REPS[panel]
    seen, out = set(), []
    for r in rows:
        k = rep.get(r[pdb_key], r[pdb_key])
        if k in seen:
            continue
        seen.add(k)
        # RELABEL to the canonical representative.  Without this, two runs can keep
        # DIFFERENT PDB IDs for the SAME antibody -- run A keeps 3jcb, run B keeps
        # 3jcc -- because the surviving row is whichever the array task happened to
        # write first.  Both are correct n=40 panels, but joining them on `pdb`
        # silently drops those antibodies: across 15 arms the union was 46 IDs and
        # the intersection only 34, so paired comparisons were quietly losing 6
        # antibodies that were present in every run.  Copy so callers keep their row.
        r = dict(r)
        r[pdb_key] = k
        out.append(r)
    return out


def summary():
    lines = []
    for tag, reps, groups in (("tuning", TUNING, TUNING_GROUPS),
                              ("holdout", HOLDOUT, HOLDOUT_GROUPS),
                              ("t0", T0, T0_GROUPS)):
        n_rows = sum(len(v) for v in groups.values())
        lines.append(f"{tag:8s} rows={n_rows:3d}  distinct={len(reps):3d}")
        for r, ms in sorted(groups.items(), key=lambda x: -len(x[1])):
            if len(ms) > 1:
                lines.append(f"           dup n={len(ms)}: {', '.join(ms)}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(__doc__.strip().splitlines()[0])
    print()
    print(summary())
