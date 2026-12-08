#!/usr/bin/env python
"""v7: v6 machinery aimed at P(any) instead of the amber box.

WHY IT EXISTS
-------------
The amber-box cost and stop that v6 is built on cannot see past the TAP boundary:
`chebyshev()` is exactly zero once every metric is inside the box, so the search
halts the moment the surrogate reports zero amber/red flags -- measured margins as
thin as 0.0056 PSH units -- leaving P(any) anywhere up to ~0.5.  Classical-TAP
validation then shows v6 overfitting exactly there: 13 surrogate flags vs 48 real
(+35), the worst of any method, because the optimiser deliberately stops <0.01
units inside a boundary the surrogate has wrong.

The calibrated objective is the fix that v5 already used: J(s) = sum_b
w_b softplus(s_b a_b (v_b - t_b)) is never exactly zero, so there is always
gradient pointing further inside, and it is the same quantity a P(any) < desired_p
stop is really about.  This module is v6's measured machinery -- uniform scan,
joint batch selection under a linear model, best-of-K restarts, single-drop prune
-- with the cost, the stop, the batch-accept preference, and the prune gate all
re-keyed to the CALIBRATED probability:

    cost : chebyshev(v)                     -> J = make_calibrated_objective(...)
    stop : flag_count(cur) <= target_flags  -> P(any) < desired_p
    pick : smallest set that clears a flag  -> smallest set that lowers P(any)
    prune: drop if flag_count does not rise -> drop if P(any) does not rise

Everything else -- the scan, the linear-model joint selection loop, the
batch-size trialling {k/2, k, 2k}, verify-then-commit, restarts, and the prune
phase -- is unchanged from v6, so any difference in behaviour is attributable to
the retarget and nothing else.

A `on_progress` callback records (round, P(any), cost, n_muts, flags, wall_s)
after every accepted round, flushed to a CSV so a stuck or plateaud search is
visible live rather than only at the end.

Usage:
    python scripts/steering_v7.py --pdb 1c12 --desired_p 0.05 --exclude_cdr
"""
from __future__ import annotations

import argparse
import itertools
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from steering_common import (DEVICE, TAP_COLS, _CALIBRATOR_PATH, _apply_batch,  # noqa: E402
                             _apply_mutation, _cdr_positions_no_sep,
                             _gradient_improvement, _run_tap, load_model_pair)
from steering_v5 import flag_count  # noqa: E402 -- amber/red flags, reported only
from steering_v6 import AAS, _score  # noqa: E402 -- the measured-scan engine

AAS_LIMIT = len(AAS)


@dataclass
class V7Config:
    """Flags-vs-mutations tradeoff, now priced against P(any).

    `desired_p` is the only new knob: the search stops once the calibrator's
    raw P(any flag) drops below it.  Everything else mirrors v6's SteerConfig.
    """
    desired_p: float = 0.05
    mut_penalty: float = 0.01   # flags per mutation, for the best-of-K key
    max_mutations: int = 0      # hard cap; 0 = uncapped
    n_restarts: int = 4
    batch_k: int = 6
    scan_size: int = 600        # singles measured per round; >= space = exhaustive
    scan_bias: float = 0.0      # 0 = uniform sampling (v6 measured: gradient ranking
                                # loses to uniform at every budget; keep random)
    scan_mode: str = "random"   # "random" | "gradient" (retained as negative control)
    max_rounds: int = 32
    do_prune: bool = True

    def key(self, pany: float, n_muts: int) -> tuple:
        """Best-of-K key: fewest flags (P(any) < 0.05 counts as the "clean" state)
        first, then fewest mutations -- the validation metric the paper reports."""
        return (pany, n_muts)


# --- the calibrated objective, built once per process (module-level cache) -----
_CAL = None
_OBJ = None


def _load_calibrator():
    global _CAL, _OBJ
    if _CAL is None:
        from flash_abb.model.flag_calibrator import FlagCalibrator
        from calibrated_objective import make_calibrated_objective
        _CAL = FlagCalibrator.load(_CALIBRATOR_PATH)
        # Identical objective to v5's no-CDR champion: aim at the amber boundary
        # with a 0.10-margin-width safety push, psh_weight 0.5.  This isolates the
        # MACHINERY change (v6 scan+joint-batch+prune) from the objective change.
        _OBJ = make_calibrated_objective(_CAL, psh_weight=0.5,
                                         target_amber=True, safety=0.10)
    return _CAL, _OBJ


def cost(scores_np: np.ndarray) -> np.ndarray:
    """Calibrated J = sum_b w_b softplus(...); never exactly zero inside the box.

    This is the quantity batch selection and acceptance minimise.  It is smooth
    everywhere, so unlike v6's capped-Chebyshev it keeps pulling toward lower
    P(any) even once all metrics are safely inside the amber boundary.
    """
    _cal, obj = _load_calibrator()
    t = torch.as_tensor(np.asarray(scores_np, dtype=np.float32))
    return obj(t).detach().cpu().numpy()


def pany(scores_np: np.ndarray) -> np.ndarray:
    """Raw calibrated P(any flag) for the actual scores -- the HONEST stop metric.

    `cost` is a smooth weighted surrogate; this is the calibrator's own predicted
    probability, 1 - prod(1 - P(flag_i)).  The round loop and the progress log use
    THIS, never `cost`, so the reported number is the one the P(any)<desired_p
    claim refers to.
    """
    _cal, _ = _load_calibrator()
    p = _cal.predict_proba(np.asarray(scores_np).reshape(-1, 4))
    return 1.0 - np.prod(1.0 - p, axis=1)


def _select_batch(base: np.ndarray, deltas: np.ndarray, muts: list, k: int,
                  used_pos: set) -> list:
    """Greedy joint selection under the linear model, minimising calibrated J.

    Identical to v6's `_select_batch` except the per-candidate cost is `cost`
    (calibrated J) instead of `chebyshev`.  Adds one mutation at a time, scoring
    each against the FULL predicted vector so the choice adapts to whichever
    metric currently contributes most to P(any).  Distinct positions only.
    """
    chosen, cur, pos_taken = [], base.copy(), set(used_pos)
    for _ in range(k):
        cand = [j for j in range(len(muts)) if muts[j][3] not in pos_taken]
        if not cand:
            break
        pred = cur[None, :] + deltas[cand]
        c = cost(pred)
        best = int(np.argmin(c))
        if c[best] >= cost(cur[None, :])[0] - 1e-9 and chosen:
            break                      # no further predicted progress
        j = cand[best]
        chosen.append(j)
        cur = cur + deltas[j]
        pos_taken.add(muts[j][3])
    return chosen


def optimise_one(seq, encoder, head, cfg: "V7Config", exclude_cdr=True, seed=0,
                 device="cpu", verbose=True, on_progress=None,
                 admissible_positions=None):
    """One restart.  Returns dict(seq, muts, scores, p_any, flags, cost, calls).

    `on_progress(dict)` is called after every ACCEPTED round with
    {restart, round, p_any, cost, n_muts, flags, wall_s} so a long run can be
    tailed live (see the --progress_out smoke).

    `admissible_positions` gives an EXPLICIT set of no-sep indices the search may
    mutate, overriding the exclude_cdr rule. It exists for callers that edit a
    designer-defined subset rather than "framework" or "everything" -- e.g. the
    non-interface CDR positions AbMPNN itself redesigns at Germinal's redesign
    stage. Leaving it None reproduces the previous behaviour exactly, so every
    published v7 arm stays reproducible.
    """
    batch_k, scan_size, max_rounds = cfg.batch_k, cfg.scan_size, cfg.max_rounds
    rng = random.Random(seed)
    vh, vl = seq.split("|")
    L = len(vh) + len(vl)
    if admissible_positions is not None:
        admissible = sorted(i for i in admissible_positions if 0 <= i < L)
        if not admissible:
            raise ValueError(
                "admissible_positions is empty after clipping to the sequence length; "
                "v7 would have nothing to mutate"
            )
    else:
        cdr = _cdr_positions_no_sep(seq) if exclude_cdr else set()
        admissible = [i for i in range(L) if i not in cdr]

    cur_seq = seq
    pos_gain: dict = {}
    cur_scores, calls = _score(encoder, head, [seq], device)
    cur_scores = cur_scores[0]
    applied: list = []
    t0 = time.time()
    best = dict(seq=seq, muts=[], scores=cur_scores.copy(),
                p_any=float(pany(cur_scores[None, :])[0]),
                flags=flag_count(cur_scores),
                cost=float(cost(cur_scores[None, :])[0]))

    break_reason = "max_rounds"
    for rnd in range(max_rounds):
        cur_pa = float(pany(cur_scores[None, :])[0])
        if cur_pa < cfg.desired_p:
            print(f"  [seed {seed}] P(any)={cur_pa:.4f} < {cfg.desired_p} reached.")
            break_reason = "any"
            break
        if cfg.max_mutations and len(applied) >= cfg.max_mutations:
            if verbose:
                print(f"  [seed {seed}] mutation cap {cfg.max_mutations} reached")
            break_reason = "mut_cap"
            break
        nostrip = cur_seq.replace("|", "")

        def _label(i, aa):
            chain = "H" if i < len(vh) else "L"
            return (chain, (i + 1) if chain == "H" else (i - len(vh) + 1), aa, i)

        # --- scan: framework singles, MEASURED ---------------------------------
        space = len(admissible) * (len(AAS) - 1)
        if cfg.scan_mode == "gradient":
            # retained only as the negative control (v6 finding: at matched budget
            # gradient-ranked selection loses to a uniform draw at every scan_size)
            from steering_v6 import _grad_objective
            gi = _gradient_improvement(encoder, head, cur_seq, _grad_objective(),
                                       device)
            imp = gi["improvement"]
            alph = encoder.alphabet
            aa_to_tok = ({a: t for a, t in alph.aa_to_token.items()}
                         if hasattr(alph, "aa_to_token")
                         else {alph.token_to_aa[t]: t
                               for t in range(encoder.encoder.embed_tokens.weight.shape[0])})
            ranked = sorted(
                ((float(imp[i, aa_to_tok[aa]]), i, aa)
                 for i in admissible for aa in AAS if aa != nostrip[i]),
                key=lambda t: -t[0])
            muts = [_label(i, aa) for _s, i, aa in ranked[:min(scan_size, space)]]
            calls += 1                       # the backward pass
        elif scan_size >= space:
            muts = [_label(i, aa) for i in admissible
                    for aa in AAS if aa != nostrip[i]]
        else:
            weights = None
            if cfg.scan_bias > 0.0 and pos_gain:
                gmax = max(pos_gain.values()) or 1.0
                weights = [1.0 + cfg.scan_bias * pos_gain.get(i, 0.0) / gmax
                           for i in admissible]
            muts, seen = [], set()
            while len(muts) < scan_size:
                i = (rng.choices(admissible, weights)[0] if weights
                     else rng.choice(admissible))
                aa = rng.choice([a for a in AAS if a != nostrip[i]])
                if (i, aa) in seen:
                    continue
                seen.add((i, aa))
                muts.append(_label(i, aa))
        s_seqs = [_apply_mutation(cur_seq, c, p, a) for c, p, a, _ in muts]
        s_scores, c1 = _score(encoder, head, s_seqs, device)
        calls += c1
        deltas = s_scores - cur_scores[None, :]

        if cfg.scan_bias > 0.0:
            gains = cost(cur_scores[None, :])[0] - cost(s_scores)
            for i in list(pos_gain):
                pos_gain[i] *= 0.7
            for j, (_c, _p, _a, i) in enumerate(muts):
                pos_gain[i] = pos_gain.get(i, 0.0) + 0.3 * max(0.0, float(gains[j]))

        # --- joint selection under the linear model, several batch sizes --------
        cand_sets = []
        for k in {max(1, batch_k // 2), batch_k, batch_k * 2}:
            sel = _select_batch(cur_scores, deltas, muts, k, set())
            if sel:
                cand_sets.append(sel)
        cand_sets.append([int(np.argmin(cost(s_scores)))])   # best single fallback
        cand_seqs = [_apply_batch(cur_seq, [(muts[j][0], muts[j][1], muts[j][2])
                                            for j in s]) for s in cand_sets]
        v_scores, c2 = _score(encoder, head, cand_seqs, device)
        calls += c2

        # --- accept the best VERIFIED candidate (never trust the linear model) ---
        costs = cost(v_scores)
        cur_cost = cost(cur_scores[None, :])[0]
        v_pa = pany(v_scores)
        cur_pa_now = float(pany(cur_scores[None, :])[0])
        # Preference mirrors v6's "clears a flag" rule, re-keyed to P(any):
        #   1. any candidate that LOWERS P(any): take the one with the lowest P(any),
        #      fewest mutations among those;
        #   2. otherwise best verified cost improvement PER MUTATION (the linear
        #      model is only trustworthy to ~4-8 mutations).
        lowering = [t for t in range(len(cand_sets)) if v_pa[t] < cur_pa_now - 1e-6]
        if lowering:
            pick = min(lowering, key=lambda t: (v_pa[t], len(cand_sets[t])))
        else:
            eff = [(cur_cost - costs[t]) / len(cand_sets[t]) for t in range(len(cand_sets))]
            pick = int(np.argmax(eff))
        if costs[pick] >= cur_cost - 1e-6:
            if verbose:
                print(f"  [seed {seed}] round {rnd}: no verified improvement, stop")
            break_reason = "no_improve"
            break

        for j in cand_sets[pick]:
            c, p, a, i = muts[j]
            applied.append({"chain": c, "position": p, "mutant": a,
                            "original": cur_seq.replace('|', '')[i],
                            "no_sep_i": i, "step": len(applied) + 1,
                            "joint_scores": None, "actual_scores": None,
                            "round_base_psh": float(cur_scores[0]),
                            "joint_improvement": float(cur_cost - costs[pick])})
        cur_seq = cand_seqs[pick]
        cur_scores = v_scores[pick]
        new_key = cfg.key(float(v_pa[pick]), len(applied))
        if new_key < cfg.key(best["p_any"], len(best["muts"])):
            best = dict(seq=cur_seq, muts=list(applied), scores=cur_scores.copy(),
                        p_any=float(v_pa[pick]), flags=flag_count(cur_scores),
                        cost=float(costs[pick]))
        if verbose:
            print(f"  [seed {seed}] round {rnd}: +{len(cand_sets[pick])} muts "
                  f"(total {len(applied)})  P(any) {cur_pa_now:.4f}->{float(v_pa[pick]):.4f}  "
                  f"flags={flag_count(cur_scores)}  "
                  + " ".join(f"{c}={cur_scores[j]:.2f}" for j, c in enumerate(TAP_COLS)))
        if on_progress:
            on_progress({"restart": seed, "round": rnd, "p_any": round(float(v_pa[pick]), 5),
                         "cost": round(float(costs[pick]), 5), "n_muts": len(applied),
                         "flags": int(flag_count(cur_scores)),
                         "wall_s": round(time.time() - t0, 1)})

    best["break_reason"] = break_reason
    best["calls"] = calls
    if on_progress:
        on_progress({"restart": seed, "round": "final", "p_any": round(best["p_any"], 5),
                     "cost": round(best["cost"], 5), "n_muts": len(best["muts"]),
                     "flags": int(best["flags"]), "wall_s": round(time.time() - t0, 1),
                     "break_reason": break_reason})
    return best


def prune(seq, sol, encoder, head, device="cpu", verbose=True):
    """Phase 2: drop mutations that do not raise P(any) above the held value.

    Same single-drop backward search as v6's prune, re-keyed: a drop is accepted
    when the resulting P(any) is not above the current solution's P(any) (plus a
    small tolerance), so mutation economy holds the attained developability.
    """
    kept = list(sol["muts"])
    calls = 0
    base_pa = sol["p_any"]
    while True:
        progressed = False
        for d in (1,):
            if len(kept) <= d:
                break
            combos = list(itertools.combinations(range(len(kept)), d))
            subs = [[kept[i] for i in range(len(kept)) if i not in set(cb)]
                    for cb in combos]
            seqs = [_apply_batch(seq, [(m["chain"], m["position"], m["mutant"])
                                       for m in s]) for s in subs]
            sc, c = _score(encoder, head, seqs, device)
            calls += c
            pa = pany(sc)
            ok = [i for i in range(len(subs)) if pa[i] <= base_pa + 1e-9]
            if not ok:
                continue
            i = min(ok, key=lambda t: (pa[t], cost(sc[t][None, :])[0]))
            kept = subs[i]
            base_pa = min(base_pa, float(pa[i]))
            sol = dict(seq=seqs[i], muts=kept, scores=sc[i], p_any=float(pa[i]),
                       flags=flag_count(sc[i]), cost=float(cost(sc[i][None, :])[0]))
            progressed = True
            break                      # restart from d=1
        if not progressed:
            break
    if verbose:
        print(f"  prune: -> {len(kept)} mutations, P(any) {sol['p_any']:.4f} "
              f"({calls} calls)")
    sol["calls"] = calls
    return sol


def optimize_sequence_v7(seq, encoder=None, head=None, device=DEVICE,
                         exclude_cdr=True, cfg: "V7Config" = None,
                         seed0=0, verbose=True, on_progress=None,
                         admissible_positions=None):
    """Phase 1 ATTAIN: drive P(any) down under `cfg`'s budget.  Phase 2 MINIMISE:
    hold the attained P(any) and drop every mutation that is not holding it down.

    `admissible_positions` (see optimise_one) restricts the search to an explicit
    set of no-sep indices; None reproduces the exclude_cdr behaviour exactly."""
    cfg = cfg or V7Config()
    if encoder is None or head is None:
        encoder, head = load_model_pair(device)
    calls = 0
    sols = []
    for s in range(cfg.n_restarts):
        sol = optimise_one(seq, encoder, head, cfg, exclude_cdr=exclude_cdr,
                           seed=seed0 + s, device=device, verbose=verbose,
                           on_progress=on_progress,
                           admissible_positions=admissible_positions)
        calls += sol["calls"]
        sols.append(sol)
        if verbose:
            print(f"  restart {s}: P(any) {sol['p_any']:.4f} muts {len(sol['muts'])} "
                  f"flags {sol['flags']} ({sol['break_reason']})")
    best = min(sols, key=lambda d: cfg.key(d["p_any"], len(d["muts"])))
    if verbose:
        print(f"best-of-{cfg.n_restarts}: P(any) {best['p_any']:.4f} "
              f"muts {len(best['muts'])} flags {best['flags']}")
    if cfg.do_prune and len(best["muts"]) > 1:
        # prune() rebuilds the solution dict from scratch and drops break_reason;
        # keep the phase-1 stop reason (e.g. 'any') so main() can report why the
        # search stopped -- prune holds P(any), it does not change the stop cause.
        br = best.get("break_reason")
        best = prune(seq, best, encoder, head, device, verbose)
        calls += best["calls"]
        if br is not None:
            best["break_reason"] = br
    best["calls"] = calls
    best["config"] = asdict(cfg)
    return best


def _write_progress_csv(path: Path, row: dict):
    """Append one progress row, flushing so a long run is tailable live."""
    import csv
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["restart", "round", "p_any", "cost",
                                          "n_muts", "flags", "wall_s",
                                          "break_reason"])
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--pdb-dir", default=str(REPO / "external" / "liability_baselines"))
    ap.add_argument("--exclude_cdr", action="store_true")
    ap.add_argument("--desired_p", type=float, default=0.05)
    ap.add_argument("--scan_size", type=int, default=600)
    ap.add_argument("--batch_k", type=int, default=6)
    ap.add_argument("--n_restarts", type=int, default=4)
    ap.add_argument("--max_rounds", type=int, default=32)
    ap.add_argument("--no_prune", action="store_true")
    ap.add_argument("--out", default=str(REPO / "outputs" / "v7_pany.csv"))
    ap.add_argument("--progress_out", default=None,
                    help="CSV appended+flushed after every accepted round, so a "
                         "long run can be tailed live")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "scripts"))
    from benchmark_holdout import extract_native_seq
    vh, vl = extract_native_seq(Path(args.pdb_dir) / f"{args.pdb}.pdb")
    seq = f"{vh}|{vl}"
    print(f"v7 pdb={args.pdb} desired_p={args.desired_p} exclude_cdr={args.exclude_cdr} "
          f"seq_len={len(vh)}+{len(vl)}", flush=True)

    cfg = V7Config(desired_p=args.desired_p, scan_size=args.scan_size,
                   batch_k=args.batch_k, n_restarts=args.n_restarts,
                   max_rounds=args.max_rounds, do_prune=not args.no_prune)
    prog_path = Path(args.progress_out) if args.progress_out else None
    on_progress = (lambda row, _p=prog_path: _write_progress_csv(_p, row)
                   if _p else print(f"  PROGRESS {row}", flush=True))

    sol = optimize_sequence_v7(seq, exclude_cdr=args.exclude_cdr, cfg=cfg,
                               verbose=True, on_progress=on_progress)
    row = {"pdb": args.pdb, "method": "v7", "desired_p": args.desired_p,
           "final_Pany": round(sol["p_any"], 5), "n_muts": len(sol["muts"]),
           "flags": sol["flags"], "break_reason": sol["break_reason"],
           "calls": sol["calls"], "final_seq": sol["seq"],
           **{f"final_{c}": float(sol["scores"][i]) for i, c in enumerate(TAP_COLS)}}
    from atomic_append import append_csv_row
    # flock-protected append: header decided under the lock so 20 concurrent
    # array tasks never write duplicate headers or interleave mid-row.
    append_csv_row(str(args.out), list(row), row)
    print(f"done: P(any) {row['final_Pany']} muts {row['n_muts']} flags {row['flags']} "
          f"br={row['break_reason']}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
