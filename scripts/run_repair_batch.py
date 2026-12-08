#!/usr/bin/env python
"""Run GRCR (v4) or SCR (v7) over many antibodies with one FlashTAP instance.

The per-antibody scripts (benchmark_holdout.py, steering_v7.py) load FlashTAP in
every process, which costs 31-38 s per antibody before any search starts. On a
GPU the search itself takes seconds, so that load dominates. This driver loads
the model once and runs a shard of the panel through the same search functions
with the same configs as the published runs, so each antibody's search is
unchanged.

Each antibody writes one JSON file into --out-dir, by temp file plus rename.
A rerun skips antibodies whose file exists, so a requeued or resubmitted array
task resumes. merge_repair_batch.py collects the files into a CSV.

    python scripts/run_repair_batch.py --method grcr --region full --panel TUNING \
        --shard 0 --nshards 4 --device cuda --out-dir /path/to/runs/...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "scripts", REPO / "src"):
    sys.path.insert(0, str(p))

from steering_common import DEVICE, TAP_COLS, load_model_pair  # noqa: E402


def _pdb_list(args) -> list[str]:
    if args.pdbs:
        return [p for p in args.pdbs.split(",") if p]
    import panels
    return list(getattr(panels, args.panel))


def _natives(args) -> dict:
    """pdb -> 'VH|VL' from --natives-csv (columns pdb, native_seq), else {} (extract from PDB)."""
    if not args.natives_csv:
        return {}
    import csv
    return {r["pdb"]: r["native_seq"] for r in csv.DictReader(open(args.natives_csv))}


def _run_grcr(pdb, args, encoder, head, native) -> dict:
    from benchmark_holdout import bench_one
    return bench_one(pdb, "v4", Path(args.pdb_dir), all_flags=True,
                     exclude_cdr=(args.region == "framework"), desired_p=args.desired_p,
                     device=args.device, encoder=encoder, head=head, native_seq=native)


def _run_scr(pdb, args, encoder, head, native) -> dict:
    from benchmark_holdout import extract_native_seq
    from steering_v7 import V7Config, optimize_sequence_v7
    t0 = time.time()
    vh, vl = native.split("|") if native else extract_native_seq(Path(args.pdb_dir) / f"{pdb}.pdb")
    cfg = V7Config(desired_p=args.desired_p, n_restarts=args.n_restarts,
                   max_rounds=args.max_rounds)
    sol = optimize_sequence_v7(f"{vh}|{vl}", encoder=encoder, head=head, device=args.device,
                               exclude_cdr=(args.region == "framework"), cfg=cfg,
                               verbose=False)
    return {"pdb": pdb, "method": "v7", "desired_p": args.desired_p,
            "final_Pany": round(sol["p_any"], 5), "n_muts": len(sol["muts"]),
            "flags": int(sol["flags"]), "break_reason": sol["break_reason"],
            "calls": sol["calls"], "final_seq": sol["seq"],
            **{f"final_{c}": float(sol["scores"][i]) for i, c in enumerate(TAP_COLS)},
            "wall_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--method", required=True, choices=["grcr", "scr"])
    ap.add_argument("--region", required=True, choices=["framework", "full"])
    ap.add_argument("--panel", default="TUNING")
    ap.add_argument("--pdbs", default=None, help="comma list; overrides --panel")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pdb-dir", default=str(REPO / "external" / "liability_baselines"))
    ap.add_argument("--natives-csv", default=None,
                    help="start from these native sequences (columns pdb, native_seq) "
                         "instead of extracting them from the PDB files")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--desired_p", type=float, default=None,
                    help="stop once P_any falls below this; default is the paper's value, "
                         "0.1 for GRCR and 0.05 for SCR")
    ap.add_argument("--compile", action="store_true",
                    help="score candidates through torch.compile'd FlashTAP (GPU, ~1.8x; one-time "
                         "compile cost per process; scores differ from eager by <1e-3)")
    ap.add_argument("--stock-flashtap", action="store_true",
                    help="use FlashABB's own forward and featurisation instead of flashtap_fast "
                         "(the fast path is bit-identical; this flag exists to check that)")
    ap.add_argument("--n_restarts", type=int, default=4, help="SCR only")
    ap.add_argument("--max_rounds", type=int, default=32, help="SCR only")
    args = ap.parse_args()
    if args.desired_p is None:
        args.desired_p = 0.1 if args.method == "grcr" else 0.05

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for i, p in enumerate(_pdb_list(args)) if i % args.nshards == args.shard]
    todo = [p for p in todo if not (out_dir / f"{p}.json").exists()]
    print(f"shard {args.shard}/{args.nshards}: {len(todo)} antibodies to run on {args.device}",
          flush=True)
    if not todo:
        return

    t0 = time.time()
    encoder, head = load_model_pair(args.device)
    if not args.stock_flashtap:
        import flashtap_fast
        flashtap_fast.install(encoder)
    if args.compile:
        from steering_common import enable_compiled_scoring
        enable_compiled_scoring(encoder, head)
    load_s = round(time.time() - t0, 1)
    print(f"model load {load_s}s", flush=True)

    run = _run_grcr if args.method == "grcr" else _run_scr
    natives = _natives(args)
    for pdb in todo:
        try:
            row = run(pdb, args, encoder, head, natives.get(pdb))
        except Exception as e:  # one bad structure must not lose the rest of the shard
            row = {"pdb": pdb, "error": f"{type(e).__name__}: {e}"[:300]}
        row.update(method_name=args.method, region=args.region, device=args.device,
                   compiled=args.compile, fast_flashtap=not args.stock_flashtap,
                   model_load_s=load_s)
        tmp = out_dir / f".{pdb}.json.{os.getpid()}"
        tmp.write_text(json.dumps(row))
        tmp.rename(out_dir / f"{pdb}.json")
        print(f"{pdb}: {row.get('wall_s', 'ERR')}s n_muts={row.get('n_muts')} "
              f"{row.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
