#!/usr/bin/env python
"""Collect run_repair_batch.py's per-antibody JSON files into one CSV.

    python scripts/merge_repair_batch.py <out-dir> <merged.csv>

Prints the antibodies that errored, so a partial run is visible.
"""
import csv
import json
import sys
from pathlib import Path


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(p.read_text()) for p in sorted(src.glob("*.json"))]
    if not rows:
        sys.exit(f"no results in {src}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    errs = [r["pdb"] for r in rows if r.get("error")]
    print(f"{len(rows)} antibodies -> {dst}; {len(errs)} errors {errs if errs else ''}")


if __name__ == "__main__":
    main()
