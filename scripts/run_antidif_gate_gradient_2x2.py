"""FlashTAP-guided AntiDIF inverse folding on one fixed backbone.

Runs one or more arms in a single process, so AntiDIF and FlashTAP load once. Each arm is defined
by two switches: the FlashTAP gradient (guidance) and an acceptance gate that reverts steps which
raise FlashTAP risk.

    unguided    gradient off, gate off
    grad_only   gradient on,  gate off    the guided arm reported in the paper
    guided      gradient on,  gate on
    gate_only   gradient off, gate on

Every arm draws the same seeds (torch.manual_seed(seed + draw)). Native CDRs are kept fixed unless
--full-seq is given. The script writes every draw; pick the final design per antibody downstream,
by minimum FlashTAP risk.

The paper's setting (argmax decoding, 30 seeds, guidance strength 0.5, no gate):

    python scripts/run_antidif_gate_gradient_2x2.py --backbone path/to/antibody.pdb \
        --decode argmax --arms unguided,grad_only --n-draws 30 --guidance-strength 0.5 \
        --out runs/antidif.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

# (arm name, guidance on, gate on)
ARMS = (
    ("unguided", False, False),
    ("guided", True, True),
    ("gate_only", False, True),
    ("grad_only", True, False),
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--n-draws", type=int, default=30,
                   help="draws per arm; 30 matches the published protocol")
    p.add_argument("--batch-size", type=int, default=30)
    p.add_argument("--guidance-strength", type=float, default=0.5)
    p.add_argument("--gradient-normalize", choices=["none", "rms"], default="rms")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--target-p-any", type=float, default=0.05)
    p.add_argument("--loss-temperature", type=float, default=5.0)
    p.add_argument("--acceptance-interval", type=int, default=30)
    p.add_argument("--acceptance-margin", type=float, default=1e-3)
    p.add_argument("--full-seq", action="store_true")
    # Tuning levers (see the plan / docs/generated_analysis/panel_discrepancy.md). Each default
    # is the identity, so omitting all of them reproduces the pre-lever arms exactly.
    p.add_argument("--guidance-start-frac", type=float, default=0.0,
                   help="A1: skip guidance for this fraction of the reverse schedule")
    p.add_argument("--strength-ramp", choices=["none", "up"], default="none", help="A1")
    p.add_argument("--max-logit-step", type=float, default=None,
                   help="A2: clamp the per-step logit displacement")
    p.add_argument("--top-k-positions", type=int, default=None,
                   help="A3: move only the k highest-salience free positions per step")
    p.add_argument("--metric-weights", default=None,
                   help="A4: comma-separated PSH,PPC,PNC,SFvCSP weights, e.g. 0.5,1,0.25,1")
    p.add_argument("--gate-mode", choices=["revert_all", "guard_green"], default="revert_all",
                   help="A6")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag-prefix", default="p1")
    p.add_argument("--arms", default=",".join(a for a, _, _ in ARMS),
                   help="comma-separated subset of: " + ", ".join(a for a, _, _ in ARMS))
    p.add_argument("--decode", default="sample", choices=["sample", "argmax"],
                   help="reverse-diffusion decode rule; 'sample' is the identity setting used by "
                        "every arm run before this option existed")
    p.add_argument("--arm-spec", action="append", default=None,
                   help="explicit arm as name:strength:gate[:overrides], repeatable. Overrides "
                        "--arms and --guidance-strength. `overrides` is a comma-separated list of "
                        "per-arm lever settings, so a whole lever grid runs in ONE process with "
                        "the model loaded once: start_frac, ramp, max_step, top_k, gate_mode, decode, and "
                        "mw (four |-separated metric weights). "
                        "e.g. --arm-spec A3:0.5:0:top_k=8,start_frac=0.3")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    return p


def main() -> int:
    args = build_parser().parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    t_start = time.time()
    if args.arm_spec:
        arms = []
        for spec in args.arm_spec:
            parts = spec.split(":")
            if len(parts) not in (3, 4):
                raise SystemExit(f"bad --arm-spec {spec!r}, want name:strength:gate[:overrides]")
            name, strength, gate = parts[0], float(parts[1]), bool(int(parts[2]))
            ov = {}
            if len(parts) == 4 and parts[3]:
                for item in parts[3].split(","):
                    k, _, v = item.partition("=")
                    ov[k.strip()] = v.strip()
            arms.append((name, strength, gate, ov))
        wanted = [a for a, _, _, _ in arms]
    else:
        arms = [(n, g, gt, {}) for n, g, gt in ARMS]
        wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
        unknown = set(wanted) - {a for a, _, _, _ in arms}
        if unknown:
            raise SystemExit(f"unknown arms: {sorted(unknown)}")

    import fampnn.data.residue_constants as rc
    from fampnn.data.data import load_feats_from_pdb, pad_to_max_len, process_single_pdb

    from developable_design.data.cdr_mask import cdr_preserve_mask_local
    from developable_design.data.fv_extract import extract_single_fv
    from developable_design.flashtap import FlashTAP
    from developable_design.flashtap.losses import TAP_COLS, developability_loss
    from developable_design.inverse_folding.antidif_adapter import AntiDIFAdapter
    from developable_design.inverse_folding.antidif_guidance import guided_antidif_sample_batch
    from germinal_tap.scoring import developable_tap_targets

    data = load_feats_from_pdb(args.backbone)
    single = process_single_pdb(data)
    keys = ["x", "aatype", "seq_mask", "missing_atom_mask",
            "residue_index", "chain_index", "interface_residue_mask"]
    padded = pad_to_max_len({k: single[k].unsqueeze(0) for k in keys}, single["x"].shape[0])
    batch0 = {k: padded[k].to(device) for k in keys}

    fv = extract_single_fv(batch0, data, rc.restypes_with_x, device=device)
    for w in fv["warnings"]:
        print("  " + w, flush=True)
    vh, vl = fv["ref_seqs"][0]
    native_seq = vh + vl
    backbone_coords = fv["backbone_coords"][0]
    n_h = fv["n_h"]
    pdb = Path(args.backbone).stem

    flat_targets = dict(developable_tap_targets(args.target_p_any))
    adapter = AntiDIFAdapter(checkpoint_path=args.checkpoint, device=str(device))
    flashtap = FlashTAP(device=str(device), random_init=False)
    if args.full_seq:
        cdr_mask = torch.ones(len(native_seq), dtype=torch.bool, device=device)
    else:
        cdr_mask = cdr_preserve_mask_local(vh, vl, device=device)

    # Native reference, so every downstream table can compute flags solved without a second pass.
    native_sc = flashtap.score([(vh, vl)], batch_size=1).tensor[0]
    print(f"[{pdb}] L={len(native_seq)} n_h={n_h} free={int(cdr_mask.sum())} "
          f"native " + " ".join(f"{c}={native_sc[j]:.3f}" for j, c in enumerate(TAP_COLS))
          + f"  setup={time.time()-t_start:.0f}s", flush=True)

    sys.path.insert(0, str(Path(__file__).parent))
    from atomic_append import append_csv_row

    metric_weights = None
    if args.metric_weights:
        vals = [float(x) for x in args.metric_weights.split(",")]
        if len(vals) != len(TAP_COLS):
            raise SystemExit(f"--metric-weights needs {len(TAP_COLS)} values for {TAP_COLS}")
        metric_weights = dict(zip(TAP_COLS, vals))

    def _mw(text):
        vals = [float(x) for x in text.split("|")]
        if len(vals) != len(TAP_COLS):
            raise SystemExit(f"metric weights need {len(TAP_COLS)} values for {TAP_COLS}")
        return dict(zip(TAP_COLS, vals))

    for arm, guided, gate, ov in arms:
        if arm not in wanted:
            continue
        if args.arm_spec:
            strength = float(guided)          # --arm-spec carries the strength itself
        else:
            strength = args.guidance_strength if guided else 0.0
        guided = strength > 0.0

        # Per-arm lever settings fall back to the command-line defaults, which are themselves the
        # identity -- so an arm that names no override behaves exactly as it did before levers.
        lv = {
            "guidance_start_frac": float(ov.get("start_frac", args.guidance_start_frac)),
            "strength_ramp": ov.get("ramp", args.strength_ramp),
            "max_logit_step": (float(ov["max_step"]) if "max_step" in ov
                               else args.max_logit_step),
            "top_k_positions": (int(ov["top_k"]) if "top_k" in ov else args.top_k_positions),
            "per_metric_weights": (_mw(ov["mw"]) if "mw" in ov else metric_weights),
            "gate_mode": ov.get("gate_mode", args.gate_mode),
            "decode": ov.get("decode", args.decode),
        }
        t_arm = time.time()
        remaining, draw_offset = args.n_draws, 0
        while remaining > 0:
            b = min(args.batch_size, remaining)
            # Identical seed per (arm, draw index) -> the arms are paired draw for draw.
            torch.manual_seed(args.seed + draw_offset)
            seqs = guided_antidif_sample_batch(
                adapter, flashtap, backbone_coords, native_seq, vh_len=n_h,
                targets=flat_targets, n_draws=b, guidance_strength=strength,
                gradient_normalize=args.gradient_normalize, temperature=args.temperature,
                loss_temperature=args.loss_temperature, cdr_mask=cdr_mask,
                acceptance_gate=gate, acceptance_interval=args.acceptance_interval,
                acceptance_margin=args.acceptance_margin,
                **lv,
            )
            for i, final_seq in enumerate(seqs):
                seq_vh, seq_vl = final_seq[:n_h], final_seq[n_h:]
                sc = flashtap.score([(seq_vh, seq_vl)], batch_size=1).tensor[0]
                risk = developability_loss(sc.unsqueeze(0), targets=flat_targets,
                                           reduction="none",
                                           temperature=args.loss_temperature)[0].item()
                mut_h = sum(1 for a, c in zip(seq_vh, vh) if a != c)
                mut_l = sum(1 for a, c in zip(seq_vl, vl) if a != c)
                row = {
                    "tag": f"{args.tag_prefix}_{arm}", "arm": arm, "pdb": pdb,
                    "seed": draw_offset + i, "rng_seed": args.seed,
                    "unguided": int(not guided), "guidance_strength": strength,
                    "acceptance_gate": int(gate),
                    "acceptance_interval": args.acceptance_interval,
                    # Levers recorded per row so an arm's configuration is recoverable from the
                    # data alone, without reference to the submitting script.
                    "guidance_start_frac": lv["guidance_start_frac"],
                    "strength_ramp": lv["strength_ramp"],
                    "max_logit_step": lv["max_logit_step"],
                    "top_k_positions": lv["top_k_positions"],
                    "metric_weights": ov.get("mw", args.metric_weights or ""),
                    "gate_mode": lv["gate_mode"],
                    "decode": lv["decode"],
                    "risk": risk,
                    "recovery": sum(1 for a, c in zip(final_seq, native_seq) if a == c) / len(native_seq),
                    # Reported as counts and percentages of each chain: a flag gain bought with
                    # heavy framework mutation is not the same result as one bought with two.
                    "n_mut_h": mut_h, "n_mut_l": mut_l, "n_mut_total": mut_h + mut_l,
                    "pct_mut_h": round(100.0 * mut_h / max(len(vh), 1), 3),
                    "pct_mut_l": round(100.0 * mut_l / max(len(vl), 1), 3),
                    "pct_mut_total": round(100.0 * (mut_h + mut_l) / len(native_seq), 3),
                    "seq_vh": seq_vh, "seq_vl": seq_vl,
                    **{c: sc[j].item() for j, c in enumerate(TAP_COLS)},
                    **{f"native_{c}": native_sc[j].item() for j, c in enumerate(TAP_COLS)},
                }
                append_csv_row(args.out, list(row.keys()), row)
            remaining -= b
            draw_offset += b
        dt = time.time() - t_arm
        print(f"[{pdb}] {arm:>9}: {args.n_draws} draws in {dt:.0f}s ({dt/args.n_draws:.2f}s/draw)",
              flush=True)

    print(f"[{pdb}] all arms done in {time.time()-t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
