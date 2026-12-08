"""Benchmark v3 steering across the 50-PDB liability-baseline panel (TEST-ONLY).

Runs the champion v3 config (k=50, n_pairs=12, n_triples=8, pair_min_gain=0.3,
desired_p=0.1, psh_target=167.64, CDRs allowed, no prune) on each baseline's
native Fv sequence, unchanged — no algorithm modification.  Records native vs
final metrics, mutation count, forward-call count and stop reason per antibody,
and appends one row to outputs/benchmark_v4_50.csv.

Usage (single PDB):
    conda run -n fampnn python scripts/benchmark_v4_50.py --pdb 1c12

Batch, parallel — see run_benchmark_v4_50.sh:
    python scripts/benchmark_v4_50.py --pdb <name> &   (6 at a time is safe on 44 cores)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from atomic_append import append_csv_row  # noqa: E402

from steering_common import (TAP_COLS, _CALIBRATOR_PATH, _run_tap,  # noqa: E402
                             load_model_pair)
from steering_v4_margin_objective import optimize_sequence_v4  # noqa: E402
from flash_abb.model.flag_calibrator import FlagCalibrator  # noqa: E402

PDB_DIR = REPO / "external" / "liability_baselines"
OUT_CSV = REPO / "outputs" / "benchmark_v4_50.csv"
LOG_DIR = REPO / "outputs" / "logs" / "bench50_v4"

CHAMPION = dict(k=200, n_pairs=12, n_triples=8, pair_min_gain=0.3,
                desired_p=0.1, psh_target=167.64, exclude_cdr=False,
                objective_kwargs=dict(psh_weight=4.0, drive=0.5))

HEADER = ["pdb", "vh_len", "vl_len",
          "native_PSH", "native_PPC", "native_PNC", "native_SFvCSP", "native_Pany",
          "final_PSH", "final_PPC", "final_PNC", "final_SFvCSP", "final_Pany",
          "n_muts", "n_fwd", "break_reason", "reached_psh_target",
          "trajectory", "final_seq", "wall_s", "error"]


def extract_native_seq(pdb_path: Path) -> tuple[str, str]:
    """Extract (vh, vl) from a PDB via the FAMPNN Fv-extraction pipeline
    (same path as tap_eval.py)."""
    from developable_design.data.fv_extract import extract_single_fv
    import fampnn.data.residue_constants as rc
    from fampnn.data.data import load_feats_from_pdb, pad_to_max_len, process_single_pdb

    device = "cpu"
    data = load_feats_from_pdb(str(pdb_path))
    single = process_single_pdb(data)
    kk = ["x", "aatype", "seq_mask", "missing_atom_mask",
          "residue_index", "chain_index", "interface_residue_mask"]
    max_len = single["x"].shape[0]
    padded = pad_to_max_len({k: single[k].unsqueeze(0) for k in kk}, max_len)
    batch = {k: padded[k].to(device) for k in kk}
    restypes = rc.restypes_with_x
    fv = extract_single_fv(batch, data, restypes, device=device)
    return fv["ref_seqs"][0]  # (vh, vl)


def bench_one(pdb_name: str) -> dict:
    pdb_path = PDB_DIR / f"{pdb_name}.pdb"
    t0 = time.time()
    vh, vl = extract_native_seq(pdb_path)
    seq = f"{vh}|{vl}"
    encoder, head = load_model_pair("cpu")
    calibrator = FlagCalibrator.load(_CALIBRATOR_PATH)

    # ── native baseline (first forward of the process: deterministic) ─────
    s0 = _run_tap(encoder, head, [seq], "cpu")[0]
    p0 = calibrator.predict_proba(s0.cpu().numpy()[None, :])[0]
    pany0 = float(1 - np.prod(1 - p0))

    # ── champion v3 steering (test-only) ──────────────────────────────────
    final_seq, applied, scores, flag_probs, n_fwd, br = optimize_sequence_v4(
        seq, **CHAMPION, device="cpu", max_steps=50, encoder=encoder, head=head)
    pany = float(1 - np.prod(1 - flag_probs))

    row = {"pdb": pdb_name,
           "vh_len": len(vh), "vl_len": len(vl),
           **{f"native_{c}": float(s0[i]) for i, c in enumerate(TAP_COLS)},
           "native_Pany": round(pany0, 4),
           **{f"final_{c}": float(scores[i]) for i, c in enumerate(TAP_COLS)},
           "final_Pany": round(pany, 4),
           "n_muts": len(applied), "n_fwd": n_fwd, "break_reason": br,
           "reached_psh_target": "yes" if (float(scores[0]) <= 167.64) else "no",
           "trajectory": "; ".join(
               f"{m['chain']}{m['position']} {m['original']}->{m['mutant']}" for m in applied),
           "final_seq": final_seq,
           "wall_s": round(time.time() - t0, 1)}
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdb", required=True, help="PDB basename, e.g. 1c12")
    args = p.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{args.pdb}.log"
    with open(log_path, "w") as logf:
        sys.stdout = logf  # capture the steering prints into the per-PDB log
        try:
            row = bench_one(args.pdb)
        except Exception as e:
            row = {"pdb": args.pdb, "error": f"{type(e).__name__}: {e}"[:200]}
        sys.stdout = sys.__stdout__

    append_csv_row(OUT_CSV, HEADER, row)
    if "error" in row:
        print(f"{args.pdb}: FAILED — {row['error']}", file=sys.stderr)
    else:
        print(f"{args.pdb}: native PSH {row['native_PSH']:.1f} -> final {row['final_PSH']:.1f} "
              f"| {row['n_muts']} muts / {row['n_fwd']} calls / {row['break_reason']} "
              f"({row['wall_s']}s)")


if __name__ == "__main__":
    main()
