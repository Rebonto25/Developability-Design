"""v4 — v3's verified-lookahead engine with the calibrator-MARGIN objective.

WHY v4 EXISTS (from the 50-PDB benchmark, job 91537): 7 unique antibodies
(3mlr/3mlu/3mlt/3q6g/5d9q/4tvp/6d0u) ran away in the WRONG direction — PSH
196-209 -> 311-368, SFvCSP -> +326...+490, PPC -> -2...-3, all within the
verified-improvement loop.  Root cause: the v1/v3 linear objective

    |PSH-139|/29 + PPC/4.22 + PNC/4.42 - SFvCSP/30.6

rewards UNBOUNDED movement in each metric's safe direction, even after the
metric is already safely past its calibrator P(flag)=0.5 crossing.  On those
antibodies PPC/SFvCSP saturate within a few rounds, so the remaining
"improvements" are ~100% PPC/SFvCSP chasing (verified honest — the objective
is unbounded, not the verification) and PSH/PNC crash into flag territory.

v4 objective (per candidate):  sum_i max(0, -margin_i)^2, where margins come
from the FlagCalibrator's own P(flag)=0.5 crossings (v2's `calibrator_crossings`
+ `compute_margins`; PSH two-sided band (lo, hi)).  Margin positive = safely
past the crossing => penalty 0 => ZERO reward for going deeper into safe
territory.  Margin negative (flagged side) => quadratic penalty, growing the
deeper the flag.  Only the flagged side can ever produce "improvements", so the
steering can never trade a flagged metric for an already-safe one.

Same engine as v3: fused score+gradient call, verified lookahead over
position-distinct singles/pairs/triples, commit smallest verified subset
beating every smaller one by > pair_min_gain, k-retry, landing rule, carried
scores.  Unchanged champion config: k=50, n_pairs=12, n_triples=8,
pair_min_gain=0.3, desired_p=0.1, psh_target=167.64, CDRs allowed.

Usage:
    conda run -n fampnn python scripts/steering_v4_margin_objective.py '<VH>|<VL>' \
        --desired_p 0.1 --psh_target 167.64 --k 50 --n_pairs 12 --n_triples 8 \
        --pair_min_gain 0.3 [--no_prune] [--exclude_cdr]
"""

import argparse
from typing import Optional

import numpy as np
import torch

from steering_common import (DEVICE, TAP_COLS, _CALIBRATOR_PATH, _apply_batch,
                             _apply_mutation, _cdr_positions_no_sep,
                             _gradient_improvement, _mut_str, _run_tap, _run_tap_chunked,
                             _print_scores_and_flags, load_model_pair)
from steering_v2_epistasis import calibrator_crossings, compute_margins
from flash_abb.model.flag_calibrator import FlagCalibrator


def make_margin_objective(calibrator: FlagCalibrator, drive: float = 0.5,
                          psh_weight: float = 4.0):
    """Per-candidate objective to minimise: weighted sum of squared (drive - margin)+.

    Margins (v2's compute_margins) are positive on the safe side of the
    calibrator's P(flag)=0.5 crossing.  Each metric contributes
    max(0, drive - margin)^2: a quadratic drive while the metric is within
    `drive` of the crossing (flagged side OR barely-safe), and EXACTLY ZERO
    once it is `drive` past the crossing.  This caps the reward — the v1
    linear objective's unbounded tails (which made 7/50 benchmark PDBs run
    away: PSH 196-209 -> 311-368 while SFvCSP -> +490) are gone — while still
    driving PSH below the psh_target stop: with drive=0.5 the PSH term stays
    active down to PSH = 170.45 - 29*0.5 = 155.95, i.e. through the 167.64
    target.  `psh_weight` keeps the PSH term dominant in the gradient
    prefilter ranking (otherwise PPC/PNC drives crowd PSH-lowering candidates
    out of the top-k pool, stalling e.g. 4ocw at ~180).
    """
    crossings = calibrator_crossings(calibrator)

    def obj(scores: torch.Tensor) -> torch.Tensor:
        m = compute_margins(scores, crossings)
        drive_psh = psh_weight * torch.relu(drive - m[:, 0]) ** 2
        others = torch.sum(torch.relu(drive - m[:, 1:]) ** 2, dim=-1)
        return drive_psh + others

    return obj


def optimize_sequence_v4(seq: str, desired_p: float, k: int = 200, n_pairs: int = 12,
                         n_triples: int = 8, device: str = DEVICE, max_steps: int = 50,
                         psh_target: Optional[float] = None, exclude_cdr: bool = False,
                         pair_min_gain: float = 0.3, encoder=None, head=None,
                         objective_kwargs: Optional[dict] = None,
                         admissible_positions: Optional[set] = None):
    """Verified-lookahead greedy (v3): v1's discipline, v2's parallelism.

    Per round: 2 forward calls; commits 1 mutation, or 2 iff the best verified
    pair beats the best verified single by > pair_min_gain (objective units),
    or 3 iff the best verified triple beats both by > pair_min_gain.

    `encoder`/`head` may be passed in (e.g. a benchmark harness scoring the
    native and steered sequence with the SAME model instance — a second
    fetch_tap in one process is NOT reproducible).

    Returns (final_seq, applied, final_scores, final_flag_probs, n_forward_calls,
             break_reason).
    """
    if encoder is None or head is None:
        encoder, head = load_model_pair(device)

    calibrator = FlagCalibrator.load(_CALIBRATOR_PATH)
    objective = make_margin_objective(calibrator, **(objective_kwargs or {}))
    alphabet = encoder.alphabet
    W = encoder.encoder.embed_tokens.weight.detach()
    V = W.shape[0]

    current = seq
    applied: list = []
    mutated_positions: set = set()
    n_fwd = 0
    scores = None
    flag_probs = None
    break_reason = 'none'

    # Fixed CDR mask from the initial sequence: anchoring to the native IMGT
    # numbering avoids frame drift mid-run (ANARCI can re-number a mutated
    # sequence such that a formerly-CDR residue becomes framework, and can even
    # refuse to number it at all).
    # ``cdr_positions`` is an EXCLUSION set (consulted at the candidate loop below).
    # ``admissible_positions``, when given, names the positions the search MAY touch and
    # is converted to its complement here, so callers editing a designer-defined subset --
    # e.g. the non-interface CDR positions AbMPNN redesigns at Germinal's redesign stage --
    # do not have to compute complements themselves. None reproduces the previous
    # behaviour exactly, so every published v4 arm stays reproducible.
    if admissible_positions is not None:
        _L = len(seq.replace("|", ""))
        _allowed = {i for i in admissible_positions if 0 <= i < _L}
        if not _allowed:
            raise ValueError(
                "admissible_positions is empty after clipping to the sequence length; "
                "v4 would have nothing to mutate"
            )
        cdr_positions = set(range(_L)) - _allowed
    else:
        cdr_positions = _cdr_positions_no_sep(seq) if exclude_cdr else set()

    gi = None
    for step in range(max_steps + 1):
        # Hard score of the CURRENT sequence: carried from the previous round's
        # verified commit (the verification batch scored the committed sequence
        # exactly), or from the first gradient pass — never a separate call.
        # The first iteration fuses score+gradient in ONE call; later iterations
        # run the gradient only after the (free) carried-score stop checks, so
        # no call is ever wasted on a stopping round.
        if gi is None and scores is None:
            gi = _gradient_improvement(encoder, head, current, objective, device,
                                       return_scores=True)
            scores = gi["scores"][0]
            n_fwd += 1

        baseline_obj = objective(scores.unsqueeze(0)).item()
        flag_probs = calibrator.predict_proba(scores.cpu().numpy()[None, :])[0]
        current_any = float(1 - np.prod(1 - flag_probs))
        scores_dict = {col: float(scores[j]) for j, col in enumerate(TAP_COLS)}

        label = "Initial" if step == 0 else f"After step {step}"
        print(f"\n{label}:  P(any)={current_any:.3f}  obj={baseline_obj:.4f}  "
              + "  ".join(f"{c}={scores_dict[c]:.2f}" for c in TAP_COLS))

        if current_any < desired_p:
            print(f"Target P(any) < {desired_p} reached.")
            break_reason = 'any'
            break
        if psh_target is not None and scores_dict['PSH'] <= psh_target:
            print(f"Target PSH <= {psh_target} reached (flag reversed).")
            break_reason = 'psh'
            break
        if step == max_steps:
            print(f"Reached max_steps={max_steps}.")
            break

        if gi is None:
            gi = _gradient_improvement(encoder, head, current, objective, device,
                                       return_scores=True)
            n_fwd += 1
        improvement = gi["improvement"]
        tok_no_sep = gi["tok_no_sep"]
        sep_pos = gi["sep_pos"]

        # ── pool: top-k predicted singles ──────────────────────────────────
        flat = improvement.flatten()
        top_flat = torch.topk(flat, k=k).indices
        singles = []
        for fidx in top_flat.tolist():
            pos, mut_tok = divmod(fidx, V)
            if not torch.isfinite(flat[fidx]):
                break
            if pos in cdr_positions or pos in mutated_positions:
                continue
            chain = 'H' if pos < sep_pos else 'L'
            pos_in_chain = (pos + 1) if chain == 'H' else (pos - sep_pos + 1)
            singles.append({
                'chain': chain, 'position': pos_in_chain,
                'mutant': alphabet.token_to_aa[mut_tok],
                'original': alphabet.token_to_aa[tok_no_sep[pos].item()],
                'no_sep_i': pos, 'predicted_improvement': flat[fidx].item(),
            })

        # ── pool: top-n predicted pairwise + triple combos of top singles ──
        # The top-k flat entries can hold several AA options at one position
        # (same pos, different mutants).  Pairs/triples need distinct
        # positions, so first collapse to the best AA per position, then
        # combine those — otherwise the combos silently collapse to zero
        # (the framework-only runs never formed a triple this way).
        by_pos = {}
        for m in singles:
            cur = by_pos.get(m['no_sep_i'])
            if cur is None or m['predicted_improvement'] > cur['predicted_improvement']:
                by_pos[m['no_sep_i']] = m
        distinct = sorted(by_pos.values(), key=lambda m: -m['predicted_improvement'])

        pairs = []
        seen = set()
        for i, a in enumerate(distinct[:max(3, n_pairs // 3)]):
            for b in distinct[i + 1: i + 1 + n_pairs]:
                key = frozenset({a['no_sep_i'], b['no_sep_i']})
                if len(key) == 2 and key not in seen:
                    seen.add(key)
                    pairs.append((a, b))
        pairs.sort(key=lambda ab: (ab[0]['predicted_improvement']
                                   + ab[1]['predicted_improvement']), reverse=True)
        pairs = pairs[:n_pairs]

        # Library-screening lookahead (Makowski et al., Cell Syst. 2023):
        # triples are what escape flat landscapes — v2's 5-mutation batches
        # succeeded where singles and pairs stall.  Verified in the same batch.
        triples = []
        tseen = set()
        top_six = distinct[:min(6, len(distinct))]
        for i, a in enumerate(top_six):
            for j, b in enumerate(top_six[i + 1:], i + 1):
                for c in top_six[j + 1:]:
                    key = frozenset({a['no_sep_i'], b['no_sep_i'], c['no_sep_i']})
                    if len(key) == 3 and key not in tseen:
                        tseen.add(key)
                        triples.append((a, b, c))
        triples.sort(key=lambda abc: sum(m['predicted_improvement'] for m in abc),
                     reverse=True)
        triples = triples[:n_triples]

        if not singles:
            print("No admissible single mutation. Stopping.")
            break

        # ── ONE batched verification call over singles + pairs + triples ───
        single_seqs = [_apply_mutation(current, m['chain'], m['position'], m['mutant'])
                       for m in singles]
        pair_seqs = [
            _apply_batch(current, [(a['chain'], a['position'], a['mutant']),
                                   (b['chain'], b['position'], b['mutant'])])
            for a, b in pairs
        ]
        triple_seqs = [
            _apply_batch(current, [(m['chain'], m['position'], m['mutant']) for m in abc])
            for abc in triples
        ]
        all_scores = _run_tap_chunked(encoder, head, single_seqs + pair_seqs + triple_seqs, device)
        n_fwd += 1

        n_single = len(singles)
        n_pair = len(pairs)
        single_imps = [baseline_obj - objective(s.unsqueeze(0)).item()
                       for s in all_scores[:n_single]]
        pair_imps = [baseline_obj - objective(s.unsqueeze(0)).item()
                     for s in all_scores[n_single:n_single + n_pair]]
        triple_imps = [baseline_obj - objective(s.unsqueeze(0)).item()
                       for s in all_scores[n_single + n_pair:]]
        for m, imp in zip(singles, single_imps):
            m['actual_improvement'] = imp
        single_imp_by_id = {id(m): imp for m, imp in zip(singles, single_imps)}

        best_si = int(np.argmax(single_imps))
        best_pi = int(np.argmax(pair_imps)) if pair_imps else -1
        best_ti = int(np.argmax(triple_imps)) if triple_imps else -1
        best_single = singles[best_si]
        best_single_scores = all_scores[best_si]
        imp1 = best_single['actual_improvement']
        imp2 = pair_imps[best_pi] if best_pi >= 0 else -float('inf')
        imp3 = triple_imps[best_ti] if best_ti >= 0 else -float('inf')
        best_pair = pairs[best_pi] if best_pi >= 0 else None
        best_triple = triples[best_ti] if best_ti >= 0 else None
        max_imp = max(imp1, imp2, imp3)

        # ── anti-stagnation: widen the pool once, then stop ────────────────
        if max_imp <= 0:
            if k < 50:
                print(f"No improving candidate at k={k}; retrying once with k=50.")
                k = 50
                continue
            print("No improving mutation found (k=50). Stopping.")
            break

        # ── decision: smallest verified subset within pair_min_gain of best ─
        # k = 1: best single; 2: best pair; 3: best triple.  A larger set is
        # only committed when it beats every smaller one by > pair_min_gain.
        # NOTE: the 2→3 escalation must be gated on k_choice==2 (a 1→3 jump
        # fires on imp2=-inf when no pairs exist and crashes on best_triple=None).
        k_choice = 1
        if imp1 < max_imp - pair_min_gain:
            k_choice = 2
        if k_choice == 2 and imp2 < max_imp - pair_min_gain:
            k_choice = 3
        # Landing rule: if the best verified single alone already crosses the
        # PSH target, never spend more mutations overshooting it.
        if k_choice >= 2 and psh_target is not None and best_single_scores[0] <= psh_target:
            print("    (larger set skipped: best single already crosses the PSH target)")
            k_choice = 1

        if k_choice == 1:
            chosen = [best_single]
            chosen_imp = imp1
            chosen_scores = best_single_scores
        elif k_choice == 2:
            chosen = list(best_pair)
            chosen_imp = imp2
            chosen_scores = all_scores[n_single + best_pi]
        else:
            chosen = list(best_triple)
            chosen_imp = imp3
            chosen_scores = all_scores[n_single + n_pair + best_ti]

        current = _apply_batch(current, [(m['chain'], m['position'], m['mutant'])
                                         for m in chosen])
        chosen_scores_dict = {col: float(chosen_scores[j]) for j, col in enumerate(TAP_COLS)}
        round_base_psh = scores_dict['PSH']
        for m in chosen:
            m['step'] = len(applied) + 1
            if len(chosen) == 1:
                m['actual_scores'] = chosen_scores_dict
                m['joint_scores'] = None
            else:
                m['actual_scores'] = None
                m['joint_scores'] = chosen_scores_dict
            m['round_base_psh'] = round_base_psh
            m['joint_improvement'] = chosen_imp
            applied.append(m)
            mutated_positions.add(m['no_sep_i'])
        if k_choice == 1:
            print(f"  → Applying {_mut_str(chosen[0])}  "
                  f"(improvement={chosen_imp:+.3f}  "
                  f"ΔPSH={chosen_scores_dict['PSH'] - scores_dict['PSH']:+.2f})")
        else:
            label = "Pair" if k_choice == 2 else "Triple"
            member_imps = ", ".join(f"{_mut_str(m)} {single_imp_by_id[id(m)]:+.3f}"
                                    for m in chosen)
            print(f"  → {label} verified: "
                  + " + ".join(_mut_str(m) for m in chosen)
                  + f"  (joint improvement={chosen_imp:+.3f}  "
                  f"ΔPSH={chosen_scores_dict['PSH'] - scores_dict['PSH']:+.2f}  "
                  f"[members {member_imps}])")
        if k_choice == 1 and best_pair is not None:
            ia = single_imp_by_id[id(best_pair[0])]
            ib = single_imp_by_id[id(best_pair[1])]
            print(f"    (best single {imp1:+.3f}; best pair "
                  f"{_mut_str(best_pair[0])}+{_mut_str(best_pair[1])} {imp2:+.3f} "
                  f"[members {ia:+.3f},{ib:+.3f}] — not taken)")
        if k_choice <= 2 and best_triple is not None:
            print(f"    (best triple "
                  + " + ".join(_mut_str(m) for m in best_triple)
                  + f" {imp3:+.3f} — not taken)")

        # The committed sequence's exact scores came from the verification
        # batch — carry them into the next round's stop check (zero calls).
        scores = chosen_scores
        gi = None
        flag_probs = calibrator.predict_proba(scores.cpu().numpy()[None, :])[0]
        chosen_dict = {col: float(scores[j]) for j, col in enumerate(TAP_COLS)}
        chosen_any = float(1 - np.prod(1 - flag_probs))
        if (psh_target is not None and chosen_dict['PSH'] <= psh_target) or chosen_any < desired_p:
            print(f"Target reached (verified in batch): PSH={chosen_dict['PSH']:.2f}, "
                  f"P(any)={chosen_any:.3f}.")
            break_reason = ('psh' if psh_target is not None
                            and chosen_dict['PSH'] <= psh_target else 'any')
            break

    return current, applied, scores, flag_probs, n_fwd, break_reason


def _prune_pass(encoder, head, calibrator, seq: str, applied: list, device: str,
                require: str, psh_target: Optional[float], desired_p: float,
                base_scores, prune_any_slack: float = 0.05, prune_obj_slack: float = 0.3):
    """Greedy ablation of 'passenger' mutations from a finished trajectory.

    Idea: greedy trajectories carry mutations whose removal is costless
    once the rest is in place — deconvolve them back to the minimal effective
    set.  Each round reverts EVERY still-applied mutation in ONE batched call
    and drops the least-harmful removal, subject to ALL of:
      * require='psh' → PSH <= psh_target still holds (the condition that fired)
      * require='any' → P(any) < desired_p still holds
      * P(any) of the pruned sequence stays within prune_any_slack of the
        unpruned P(any) (the stop condition must not be gamed by wrecking the
        other metrics)
      * objective stays within prune_obj_slack of the unpruned value
    Repeat until nothing more can be dropped.

    Returns (seq, kept, n_forward_calls).
    """
    current = seq
    kept = list(applied)
    n_calls = 0
    base_obj = objective(base_scores.unsqueeze(0)).item()
    base_any = float(1 - np.prod(1 - calibrator.predict_proba(
        base_scores.cpu().numpy()[None, :])[0]))
    while len(kept) > 1:
        cands = [_apply_mutation(current, m['chain'], m['position'], m['original'])
                 for m in kept]
        scores = _run_tap_chunked(encoder, head, cands, device)
        n_calls += 1
        best_i = -1
        best_obj = None
        for i, s in enumerate(scores):
            sdict = {col: float(s[j]) for j, col in enumerate(TAP_COLS)}
            p_any = float(1 - np.prod(1 - calibrator.predict_proba(
                s.cpu().numpy()[None, :])[0]))
            if require == 'psh' and sdict['PSH'] > psh_target:
                continue
            if require == 'any' and p_any >= desired_p:
                continue
            if p_any > base_any + prune_any_slack:
                continue
            obj = objective(s.unsqueeze(0)).item()
            if obj > base_obj + prune_obj_slack:
                continue
            if best_obj is None or obj < best_obj:
                best_i, best_obj = i, obj
        if best_i < 0:
            break
        dropped = kept.pop(best_i)
        current = _apply_mutation(current, dropped['chain'], dropped['position'],
                                  dropped['original'])
        print(f"  ✂ pruned {_mut_str(dropped)} (removed-sequence obj {best_obj:+.4f})")
    return current, kept, n_calls


def main():
    parser = argparse.ArgumentParser(
        description='v3: verified-lookahead greedy TAP steering (singles + '
                    'pairs + triples verified in one batch per round).')
    parser.add_argument('sequence', help='Antibody sequence as VH|VL (pipe-separated)')
    parser.add_argument('--k', type=int, default=30,
                        help='Number of gradient singles per round (anti-stagnation retries at 50)')
    parser.add_argument('--device', default=DEVICE, help='PyTorch device (cpu / cuda)')
    parser.add_argument('--desired_p', type=float, default=None,
                        help='Stop once P(any flag) < desired_p (required)')
    parser.add_argument('--max_steps', type=int, default=50,
                        help='Maximum optimization steps')
    parser.add_argument('--psh_target', type=str, default='167.64',
                        help='Stop once hard-scored PSH <= this (real TAP upper-amber boundary). '
                             'Pass "None" to disable early stop.')
    parser.add_argument('--exclude_cdr', action='store_true',
                        help='Forbid mutations inside IMGT CDRs (framework-only steering)')
    parser.add_argument('--n_pairs', type=int, default=12,
                        help='pairwise combos verified per round')
    parser.add_argument('--n_triples', type=int, default=8,
                        help='triple combos verified per round (library-screening lookahead)')
    parser.add_argument('--pair_min_gain', type=float, default=0.3,
                        help='commit a pair only if it beats the best single by this '
                             'objective gain (0.3 tuned on 4ocw: 11 muts vs 14 at 0.15)')
    parser.add_argument('--no_prune', action='store_true',
                        help='skip the passenger-mutation ablation pass at the end')
    args = parser.parse_args()

    if args.desired_p is None:
        parser.error('--v3 requires --desired_p')
    psh_target = None if str(args.psh_target).lower() == "none" else float(args.psh_target)

    print(f"Loading FlashTAP on {args.device}...")

    final_seq, applied, scores, flag_probs, n_fwd, break_reason = optimize_sequence_v4(
        args.sequence, args.desired_p, k=args.k, n_pairs=args.n_pairs,
        n_triples=args.n_triples, device=args.device, max_steps=args.max_steps,
        psh_target=psh_target, exclude_cdr=args.exclude_cdr,
        pair_min_gain=args.pair_min_gain)

    if (not args.no_prune and break_reason in ('psh', 'any') and len(applied) > 1):
        print(f"\n{'─' * 40}\nPruning passenger mutations (target: {break_reason})...")
        enc2, head2 = load_model_pair(device=args.device)
        cal2 = FlagCalibrator.load(_CALIBRATOR_PATH)
        final_seq, applied, prune_calls = _prune_pass(
            enc2, head2, cal2, final_seq, applied, args.device,
            require=break_reason, psh_target=psh_target,
            desired_p=args.desired_p, base_scores=scores)
        n_fwd += prune_calls + 1  # +1 for the final re-score below
        final_scores = _run_tap(enc2, head2, [final_seq], args.device)[0]
        flag_probs = cal2.predict_proba(final_scores.cpu().numpy()[None, :])[0]
        scores = final_scores

    print(f"\n{'─' * 60}")
    print(f"v3 complete — {len(applied)} mutation(s) applied, {n_fwd} forward calls:")
    scores_dict = {c: float(scores[j]) for j, c in enumerate(TAP_COLS)}
    for m in applied:
        line = f"  Step {m['step']:>2}: {_mut_str(m)}"
        if m['joint_scores'] is not None:
            line += ("  [pair] joint ΔPSH="
                     f"{m['joint_scores']['PSH'] - m['round_base_psh']:+.2f}")
        print(line)

    flag_probs_dict = {c: float(flag_probs[j]) for j, c in enumerate(TAP_COLS)}
    print("\nFinal TAP scores:")
    _print_scores_and_flags(scores_dict, flag_probs_dict)
    print(f"\nFinal sequence:\n{final_seq}")


if __name__ == '__main__':
    main()
