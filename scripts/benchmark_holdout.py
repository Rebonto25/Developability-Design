"""Holdout benchmark: v1 (committed developability_steering) vs v4 (final) vs v5
(calibrated objective + anti-starvation search) on a leakage-free held-out panel
(external/holdout_pdbs/, manifest outputs/holdout_panel.csv).

Panel: random sample of curated SAbDab (all_structures.zip/raw), no liability
filter, PDB-id and >=90%-identity exclusions vs every prior run set.

Method fairness / reproducibility (per OPUS_ROUND2_HANDOFF R3-4):
  * ONE shared FlashTAP instance per process (first fetch is deterministic;
    a second fetch in the same process is flaky).  v4/v5 accept encoder=/head=;
    v1's committed script fetches per step, so we monkeypatch its module-level
    `fetch_tap` to return the shared instance — the v1 ALGORITHM is unchanged.
  * Native scores come from the same shared instance (deterministic first
    forward), so native/final are comparable.

Usage:
    conda run -n fampnn python scripts/benchmark_holdout.py --pdb 5cd3 --method v4
    conda run -n fampnn python scripts/benchmark_holdout.py --pdb 5cd3 --method v1
    # batch via run_benchmark_holdout.slurm (array over the panel manifest)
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

import developability_steering as v1mod  # noqa: E402
from benchmark_v4_50 import extract_native_seq  # noqa: E402
from steering_common import TAP_COLS, _CALIBRATOR_PATH, _run_tap, load_model_pair  # noqa: E402
from steering_v4_margin_objective import optimize_sequence_v4  # noqa: E402
from steering_v5 import optimize_sequence_v5  # noqa: E402
from flash_abb.model.flag_calibrator import FlagCalibrator  # noqa: E402

PDB_DIR = REPO / "external" / "holdout_pdbs"
LOG_DIR = REPO / "outputs" / "logs" / "holdout"
V1_CONFIG = dict(k=10, max_steps=50, psh_target=167.64, desired_p=0.1)
V4_CONFIG = dict(k=200, n_pairs=12, n_triples=8, pair_min_gain=0.3,
                 desired_p=0.1, psh_target=167.64, exclude_cdr=False,
                 objective_kwargs=dict(psh_weight=4.0, drive=0.5))
# v5 defaults after Round 3.6: the objective aims at the TAP amber boundary (C'),
# the search minimises the lexicographic validation metric — fewest amber/red
# flags, then fewest mutations (E) — and passenger mutations are pruned (F).
V5_CONFIG = dict(n_pos=240, aa_per_pos=2, n_pos_max=480,
                 n_pairs=12, n_triples=8, pair_min_gain=0.3,
                 tabu_tenure=3, max_muts_per_pos=3,
                 max_stalls=4, harm_cap=1.0,
                 stop_rule="flags", patience=6, prune=True,
                 desired_p=0.1, psh_target=167.64, exclude_cdr=False,
                 objective_kwargs=dict(psh_weight=0.5, target_amber=True,
                                       safety=0.10))
# "Remove all flags" mode: no PSH early stop; keep going until P(any) < desired_p
# (calibrator-clean on all four metrics) or no improving mutation / max_steps.
V1_ALLFLAGS = {**V1_CONFIG, "psh_target": None}
V4_ALLFLAGS = {**V4_CONFIG, "psh_target": None}
V5_ALLFLAGS = {**V5_CONFIG, "psh_target": None}

HEADER = ["pdb", "method", "vh_len", "vl_len",
          "native_PSH", "native_PPC", "native_PNC", "native_SFvCSP", "native_Pany",
          "final_PSH", "final_PPC", "final_PNC", "final_SFvCSP", "final_Pany",
          "n_muts", "n_muts_prepruned", "n_fwd", "break_reason", "reached_psh_target",
          "trajectory", "final_seq", "wall_s", "error"]


def _run_v1(seq: str, encoder, head, cfg: dict = V1_CONFIG, exclude_cdr: bool = False,
           device: str = "cpu"):
    """v1 algorithm with a SHARED model instance (monkeypatched fetch_tap)."""
    shared = (encoder, head)
    orig_fetch = v1mod.fetch_tap

    def _shared_fetch(device="cpu", random_init=False):
        return shared

    v1mod.fetch_tap = _shared_fetch
    n_fwd = {"n": 0}
    orig_run = v1mod._run_tap

    def _counted_run_tap(enc, hd, seqs, device):
        n_fwd["n"] += 1
        return orig_run(enc, hd, seqs, device)

    v1mod._run_tap = _counted_run_tap
    try:
        t0 = time.time()
        final_seq, applied, scores, flag_probs = v1mod.optimize_sequence(
            seq, desired_p=cfg["desired_p"], k=cfg["k"],
            device=device, max_steps=cfg["max_steps"],
            psh_target=cfg["psh_target"], exclude_cdr=exclude_cdr)
        wall = time.time() - t0
    finally:
        v1mod.fetch_tap = orig_fetch
        v1mod._run_tap = orig_run

    # v1 does 3 forwards per suggest round (baseline + gradient + verify batch);
    # _run_tap counts the verify batches only.
    n_rounds = len(applied) + 1
    n_fwd_total = n_fwd["n"] + 2 * n_rounds
    score_vec = np.array([[scores[c] for c in TAP_COLS]])
    any_p = float(1 - np.prod([1 - flag_probs[c] for c in TAP_COLS]))
    if cfg["psh_target"] is not None and float(scores["PSH"]) <= cfg["psh_target"]:
        br = "psh"
    elif any_p < cfg["desired_p"]:
        br = "any"
    elif len(applied) >= cfg["max_steps"]:
        br = "max_steps"
    else:
        br = "no_improvement"
    return (final_seq, applied, score_vec, flag_probs, n_fwd_total, br, wall)


def bench_one(pdb_name: str, method: str, pdb_dir: Path = PDB_DIR,
              all_flags: bool = False, exclude_cdr: bool = False,
              desired_p: float = None, device: str = "cpu",
              encoder=None, head=None, native_seq: str = None) -> dict:
    pdb_path = pdb_dir / f"{pdb_name}.pdb"
    t0 = time.time()
    vh, vl = native_seq.split("|") if native_seq else extract_native_seq(pdb_path)
    seq = f"{vh}|{vl}"

    if encoder is None or head is None:
        encoder, head = load_model_pair(device)
    calibrator = FlagCalibrator.load(_CALIBRATOR_PATH)

    s0 = _run_tap(encoder, head, [seq], device)[0]
    p0 = calibrator.predict_proba(s0.cpu().numpy()[None, :])[0]
    pany0 = float(1 - np.prod(1 - p0))

    v1_cfg = V1_ALLFLAGS if all_flags else V1_CONFIG
    v4_cfg = V4_ALLFLAGS if all_flags else V4_CONFIG
    if desired_p is not None:
        v1_cfg = {**v1_cfg, "desired_p": desired_p}
        v4_cfg = {**v4_cfg, "desired_p": desired_p}
        # v5 must also STOP on the calibrated probability, not the surrogate's flag
        # count: the default stop_rule="flags" never consults desired_p (it stops on
        # amber/red-clean or patience), so the p005 comparison would silently not
        # apply.  "calib" makes `elif current_any < desired_p` fire, which is exactly
        # the v1/v4 all-flags semantics this run is meant to test.
        v5_cfg = {**(V5_ALLFLAGS if all_flags else V5_CONFIG),
                  "desired_p": desired_p, "stop_rule": "calib"}
    else:
        v5_cfg = V5_ALLFLAGS if all_flags else V5_CONFIG
    extra: dict = {}

    if method == "v1":
        final_seq, applied, scores_np, flag_probs, n_fwd, br, wall = _run_v1(
            seq, encoder, head, cfg=v1_cfg, exclude_cdr=exclude_cdr, device=device)
        scores = scores_np
        # v1's optimize_sequence returns flag_probs as a {col: p} dict
        if isinstance(flag_probs, dict):
            flag_probs_arr = np.array([[flag_probs[c] for c in TAP_COLS]])
        else:
            flag_probs_arr = np.asarray(flag_probs)[None, :]
    elif method == "v4":
        v4_run_cfg = {**v4_cfg, "exclude_cdr": exclude_cdr}
        final_seq, applied, scores_t, flag_probs, n_fwd, br = optimize_sequence_v4(
            seq, **v4_run_cfg, device=device, max_steps=50, encoder=encoder, head=head)
        scores = scores_t.cpu().numpy()
        flag_probs_arr = np.asarray(flag_probs)[None, :]
        wall = time.time() - t0
    elif method == "v5":
        v5_run_cfg = {**v5_cfg, "exclude_cdr": exclude_cdr}
        (final_seq, applied, scores_t, flag_probs, n_fwd, br,
         n_pre) = optimize_sequence_v5(
            seq, **v5_run_cfg, device=device, max_steps=80, encoder=encoder, head=head)
        scores = scores_t.cpu().numpy()
        flag_probs_arr = np.asarray(flag_probs)[None, :]
        wall = time.time() - t0
        extra["n_muts_prepruned"] = n_pre
    else:
        raise ValueError(method)

    pany = float(1 - np.prod(1 - flag_probs_arr[0]))
    flat_scores = np.asarray(scores).reshape(-1, 4)[0]
    return {"pdb": pdb_name, "method": method,
            "vh_len": len(vh), "vl_len": len(vl),
            **{f"native_{c}": float(s0[i]) for i, c in enumerate(TAP_COLS)},
            "native_Pany": round(pany0, 4),
            **{f"final_{c}": float(flat_scores[i]) for i, c in enumerate(TAP_COLS)},
            "final_Pany": round(pany, 4),
            **extra,
            "n_muts": len(applied), "n_fwd": n_fwd, "break_reason": br,
            "reached_psh_target": "yes" if (float(flat_scores[0]) <= 167.64) else "no",
            "trajectory": "; ".join(
                f"{m['chain']}{m['position']} {m['original']}->{m['mutant']}" for m in applied),
            "final_seq": final_seq,
            "wall_s": round(wall, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdb", required=True)
    p.add_argument("--method", required=True, choices=["v1", "v4", "v5"])
    p.add_argument("--out", default=str(REPO / "outputs" / "holdout_bench.csv"))
    p.add_argument("--pdb-dir", default=str(PDB_DIR))
    p.add_argument("--all-flags", action="store_true",
                   help="Remove-all-flags mode: psh_target=None, keep going until "
                        "P(any) < desired_p or no-improvement/max_steps")
    p.add_argument("--desired_p", type=float, default=None,
                   help="override the P(any flag) stop threshold for v1/v4/v5 "
                        "(default 0.1). Lower = stop only once the calibrator is more "
                        "confident the design is clean, which buys margin against "
                        "surrogate error -- see docs/PAPER_CORRECTIONS.md.")
    p.add_argument("--no-cdr", action="store_true",
                   help="Framework-only steering: forbid mutations inside IMGT CDRs")
    p.add_argument("--device", default="cpu",
                   help="PyTorch device for FlashTAP (cpu / cuda). Default cpu matches every "
                        "published run; pass cuda explicitly to opt in (not yet validated for "
                        "bit-for-bit parity with the published CPU results).")
    args = p.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{args.pdb}_{args.method}.log"
    # buffering=1 (line-buffered) so per-round search prints flush live: v5/v6
    # print P(any)/flags every round, and a long run is otherwise invisible until
    # process exit.  Tail outputs/logs/holdout/{pdb}_{method}.log to watch it.
    with open(log_path, "w", buffering=1) as logf:
        sys.stdout = logf
        try:
            row = bench_one(args.pdb, args.method, Path(args.pdb_dir),
                            all_flags=args.all_flags, exclude_cdr=args.no_cdr,
                            desired_p=args.desired_p, device=args.device)
        except Exception as e:
            row = {"pdb": args.pdb, "method": args.method,
                   "error": f"{type(e).__name__}: {e}"[:200]}
        sys.stdout = sys.__stdout__

    out = Path(args.out)
    append_csv_row(out, HEADER, row)
    if "error" in row:
        print(f"{args.pdb} {args.method}: FAILED — {row['error']}", file=sys.stderr)
    else:
        print(f"{args.pdb} {args.method}: native PSH {row['native_PSH']:.1f} "
              f"-> final {row['final_PSH']:.1f} | {row['n_muts']} muts / {row['n_fwd']} calls "
              f"/ {row['break_reason']} ({row['wall_s']}s)")


if __name__ == "__main__":
    main()
