"""v5 — v4's verified-lookahead engine with a CALIBRATED objective + anti-starvation search.

Plan: docs/ROUND3_OPUS_PLAN.md.  v4 loses the no-CDR task not because it runs
out of steps but because the search STALLS: the margin objective is not the
stop criterion (P(any) is), so its soft-min barrier can zero out far from the
crossing and the single k->50 retry is not enough.  v5:

  A   calibrated objective: J = sum_b w_b * softplus(s_b a_b (v_b - c_b))
      where each branch is a monotone logistic surrogate of the FlagCalibrator's
      own isotonic P(flag) branch, fit so the sigmoid crosses p=0.5 at the
      calibrator crossing.  J is then the SAME quantity the all-flags stop
      criterion uses (-log(1 - P_hat(any))) and its gradient never vanishes on
      the safe side (no plateau -> the search cannot stall on a flat objective).
  B1  position-first pooling: rank all positions by their best predicted
      improvement, take the top n_pos, then the top aa_per_pos amino acids
      each.  The pool can no longer be a crowd of redundant options at one
      position while others starve.  Grows geometrically on stall.
  B2  tabu: a committed position is blocked for tabu_tenure rounds; each
      position mutates at most max_muts_per_pos times; seen amino acids are
      excluded (no reverts, no cycling).
  B3  stall escape: after the widened pool still finds nothing, commit the
      single with the largest (least-negative) verified improvement — an
      intentionally uphill move — for up to max_stalls rounds.  Only safe
      because B2 prevents the next round from undoing it.
  B4  do-no-harm: candidates that raise the flag probability of an already
      quiet metric (base P(flag) < harm_cap) above max(harm_cap, base) are
      excluded from the improving choice; only the stall fallback may take one.

  Returns the BEST snapshot ever seen (by P(any), then J), not the final
  current sequence — uphill wandering can never hurt the reported result.

  Same engine contract as v4: encoder/head may be passed in (the benchmark
  harness scores native + steered with the SAME model instance — a second
  fetch_tap in one process is NOT reproducible).

Usage:
    conda run -n fampnn python scripts/steering_v5.py '<VH>|<VL>' \
        --desired_p 0.1 --psh_target None --exclude_cdr \
        [--n_pos 120 --aa_per_pos 2 --n_pos_max 480 \
         --tabu_tenure 3 --max_muts_per_pos 2 --max_stalls 4 --harm_cap 0.25 \
         --psh_weight 1.0]
"""

import argparse
from typing import Optional

import numpy as np
import torch

from calibrated_objective import make_calibrated_objective
from steering_common import (DEVICE, TAP_COLS, _CALIBRATOR_PATH, _apply_batch,
                             _apply_mutation, _cdr_positions_no_sep,
                             _gradient_improvement, _mut_str,
                             _mutation_no_sep_i, _run_tap,
                             _print_scores_and_flags, load_model_pair)
from flash_abb.model.flag_calibrator import FlagCalibrator

# ── the VALIDATION metric ────────────────────────────────────────────────────
# TAP amber boundaries, in steering_common.TAP_COLS order (PSH, PPC, PNC, SFvCSP).
# A metric outside its (lo, hi) window is an amber-or-red flag; amber and red count
# the same (one bucket).  This is the quantity the whole search now minimises.
# PSH is two-sided: 110.11-168.06.  Raybould et al., PNAS 2019 (10.1073/pnas.1810576116).
_AMBER = [(110.11, 168.06), (None, 0.75), (None, 0.75), (-7.5, None)]


def flag_count(scores4) -> int:
    """Number of TAP metrics outside their amber boundary (0-4).  Lower is better."""
    n = 0
    for i, (lo, hi) in enumerate(_AMBER):
        v = float(scores4[i])
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            n += 1
    return n


def _prune_pass_v5(encoder, head, calibrator, objective, seq0, applied, device):
    """Greedily drop passenger mutations that do not raise the flag count.

    Each round rebuilds one sequence per still-droppable mutation and scores them
    all in ONE batched _run_tap call, then drops the single mutation whose removal
    gives the best (flag_count, p_any, obj) — accepted only if flag_count does not
    increase.  Repeats until nothing can be dropped.

    This is the mutation-economy half of the lexicographic objective: the search
    commits pairs/triples and uphill (stall-escape) moves, and a fraction of those
    are passengers by the time the run ends.  v4's version gated on P(any)/objective
    slack; those gates are wrong here because the metric is now the flag count.

    Returns (seq, applied, scores, flag_probs, n_fwd_used) or (None, ..., n_fwd_used)
    in the first slot when nothing could be dropped.
    """
    kept = list(applied)
    n_fwd = 0

    def _relabel(ms):
        """Repair each mutation's `original` after a drop.

        max_muts_per_pos > 1 means a position can be mutated twice (A->S->D).  If
        the first of those is pruned, the survivor still claims original='S' while
        the sequence actually goes A->D.  _apply_mutation overwrites blindly so the
        SEQUENCE is correct either way, but the trajectory string is written to the
        CSV and read back by the analyses, so relabel from the native.
        """
        running = seq0
        for m in ms:
            i = _mutation_no_sep_i(m['chain'], m['position'], running)
            m['original'] = running.replace('|', '')[i]
            running = _apply_mutation(running, m['chain'], m['position'], m['mutant'])

    def _build(ms):
        return _apply_batch(seq0, [(m['chain'], m['position'], m['mutant']) for m in ms])

    cur_scores = _run_tap(encoder, head, [_build(kept)], device)[0]
    n_fwd += 1
    cur_fc = flag_count(cur_scores)

    while len(kept) > 1:
        cands = [kept[:i] + kept[i + 1:] for i in range(len(kept))]
        cand_scores = _run_tap(encoder, head, [_build(c) for c in cands], device)
        n_fwd += 1
        cand_p = calibrator.predict_proba(cand_scores.cpu().numpy())
        best_i, best_key = None, None
        for i in range(len(cands)):
            fc = flag_count(cand_scores[i])
            if fc > cur_fc:                      # never trade a flag for a mutation
                continue
            p_any = float(1 - np.prod(1 - cand_p[i]))
            key = (fc, p_any, objective(cand_scores[i].unsqueeze(0)).item())
            if best_key is None or key < best_key:
                best_i, best_key = i, key
        if best_i is None:
            break
        dropped = kept[best_i]
        kept = cands[best_i]
        cur_scores = cand_scores[best_i]
        cur_fc = best_key[0]
        print(f"  ✂ pruned {_mut_str(dropped)} (flags={cur_fc}, {len(kept)} left)")

    if len(kept) == len(applied):
        return (None, None, None, None, n_fwd)   # nothing dropped; caller keeps its state
    _relabel(kept)
    for j, m in enumerate(kept, 1):              # renumber so trajectories stay readable
        m['step'] = j
    flags = calibrator.predict_proba(cur_scores.cpu().numpy()[None, :])[0]
    return (_build(kept), kept, cur_scores, flags, n_fwd)


def optimize_sequence_v5(
    seq, desired_p, device=DEVICE, max_steps=50, psh_target=None, exclude_cdr=False,
    # pooling (B1)
    n_pos=120, aa_per_pos=2, n_pos_max=480,
    # lookahead (unchanged from v4)
    n_pairs=12, n_triples=8, pair_min_gain=0.3,
    # tabu (B2)
    tabu_tenure=3, max_muts_per_pos=2,
    # stall escape (B3)
    max_stalls=4, widen_on_stall=True,
    # do-no-harm (B4) — default off: it cost 8 net flags in the Stage-1 grid
    # and prevented nothing (introduced was 1 either way).
    harm_cap=1.0,
    # lexicographic metric + stopping (Change E)
    stop_rule="flags", patience=6, patience_metric="flags", obj_tol=1e-3,
    # passenger-mutation pruning (Change F)
    prune=True,
    encoder=None, head=None, objective_kwargs=None,
):
    """Verified-lookahead greedy (v4 engine) with the calibrated objective.

    Optimises the LEXICOGRAPHIC validation metric in all-flags mode
    (psh_target=None): minimise the number of amber-or-red flags first, then the
    number of mutations.  Because n_muts is the second key element, the EARLIEST
    sequence achieving the minimum flag count wins — later rounds that add
    mutations without lowering the flag count can never displace it.

    stop_rule:
        "flags" (default) — stop at flag_count == 0 ('clean'), or after `patience`
                            rounds with no progress ('patience').
        "calib"           — legacy: stop at P(any) < desired_p ('any').

    patience_metric: what counts as "progress" for the patience counter.
        "flags"     — the lexicographic key must improve, i.e. an INTEGER flag count
                      must drop.  This is a very sparse signal: PSH typically needs
                      10-20 mutations to cross its boundary, so a small patience
                      budget kills those runs long before they get there (measured:
                      with patience=6, 48/50 runs exit on patience at a mean of 2.4
                      mutations and 14/50 return the native untouched).
        "objective" — the continuous objective must improve by more than `obj_tol`.
                      The run keeps going while it is still making real progress
                      toward a threshold and stops only when genuinely flat.  The
                      RETURNED sequence is unaffected: `best` is still keyed
                      lexicographically, so this changes only when we give up.
    obj_tol: minimum objective decrease that counts as progress under
        patience_metric="objective".
    prune:  run the passenger-mutation ablation on the winning snapshot.

    Returns (best_seq, best_applied, best_scores, best_flag_probs, n_fwd,
             break_reason).  `best_*` is the best snapshot ever seen, not the
    final current sequence.
    """
    if encoder is None or head is None:
        encoder, head = load_model_pair(device)

    calibrator = FlagCalibrator.load(_CALIBRATOR_PATH)
    objective = make_calibrated_objective(calibrator, **(objective_kwargs or {}))
    alphabet = encoder.alphabet
    V = encoder.encoder.embed_tokens.weight.shape[0]

    # aa -> token map (the plan's vocab-remap bridge; aa_to_token may or may
    # not exist on the tokenizer — build the inverse map once if it doesn't).
    if hasattr(alphabet, 'aa_to_token'):
        aa_to_tok = dict(alphabet.aa_to_token)
    else:
        aa_to_tok = {alphabet.token_to_aa[i]: i for i in range(V)}

    current = seq
    applied: list = []
    n_fwd = 0
    scores = None
    flag_probs = None
    break_reason = 'none'

    # Fixed CDR mask from the initial sequence: anchoring to the native IMGT
    # numbering avoids frame drift mid-run (see v4 rationale).
    cdr_positions = _cdr_positions_no_sep(seq) if exclude_cdr else set()

    # B2 state: seeded with the native amino acid at every position on entry,
    # so a revert is never proposed.
    tabu = {}        # no_sep_pos -> round index until which it is blocked
    n_muts_at = {}   # no_sep_pos -> count of mutations committed there
    seen_aa_at = {}  # no_sep_pos -> set of amino acids this position has held
    stalls = 0
    best = None      # dict(seq, applied, scores, flag_probs, key)

    stale = 0        # rounds since the last progress (Change E patience)
    best_obj = None  # best objective seen, for patience_metric="objective"

    def _key(cur_scores, n_muts, p_any, obj_value):
        if psh_target is not None:
            # PSH-focused mode is unchanged: reaching the PSH target is the goal,
            # ties broken on the objective.  (G3 no-regression.)
            return (max(float(cur_scores[0]) - psh_target, 0.0), p_any, obj_value)
        # All-flags mode — the lexicographic validation metric:
        #   1. fewest amber/red flags   2. fewest mutations   3./4. tie-breaks
        return (flag_count(cur_scores), n_muts, p_any, obj_value)

    def _update_best(cur_seq, cur_applied, cur_scores, cur_flags):
        """Record the snapshot if it strictly improves the key.  Returns True if so."""
        nonlocal best, stale, best_obj
        p_any = float(1 - np.prod(1 - cur_flags))
        obj_value = objective(cur_scores.unsqueeze(0)).item()
        key = _key(cur_scores, len(cur_applied), p_any, obj_value)
        improved = best is None or key < best['key']
        if improved:
            best = {'seq': cur_seq, 'applied': list(cur_applied),
                    'scores': cur_scores.clone(), 'flag_probs': cur_flags.copy(),
                    'key': key}
        # The patience counter is separate from the snapshot: what we RETURN is
        # always the lexicographic best, but what we count as "still making
        # progress" can be the continuous objective (see patience_metric).
        if patience_metric == "objective":
            progress = best_obj is None or obj_value < best_obj - obj_tol
            if progress:
                best_obj = obj_value
        else:
            progress = improved
        stale = 0 if progress else stale + 1
        return improved

    gi = None
    for step in range(max_steps + 1):
        # Carried-score stop checks — free (scores from the previous round's
        # verified commit, or from the first fused gradient call).
        if gi is None and scores is None:
            gi = _gradient_improvement(encoder, head, current, objective, device,
                                       return_scores=True)
            scores = gi["scores"][0]
            n_fwd += 1

        baseline_obj = objective(scores.unsqueeze(0)).item()
        flag_probs = calibrator.predict_proba(scores.cpu().numpy()[None, :])[0]
        current_any = float(1 - np.prod(1 - flag_probs))
        scores_dict = {col: float(scores[j]) for j, col in enumerate(TAP_COLS)}

        # Seed the snapshot with the native at step 0, so a run can never return
        # something worse than the sequence it started from.  Every later state is
        # recorded by the post-commit _update_best — calling it here too would
        # increment `stale` a second time per round and halve the patience budget.
        if step == 0:
            _update_best(current, applied, scores, flag_probs)
        cur_fc = flag_count(scores)

        label = "Initial" if step == 0 else f"After step {step}"
        print(f"\n{label}:  flags={cur_fc}  P(any)={current_any:.3f}  "
              f"muts={len(applied)}  obj={baseline_obj:.4f}  "
              + "  ".join(f"{c}={scores_dict[c]:.2f}" for c in TAP_COLS))

        if psh_target is not None and scores_dict['PSH'] <= psh_target:
            print(f"Target PSH <= {psh_target} reached (flag reversed).")
            break_reason = 'psh'
            break
        if stop_rule == "flags" and psh_target is None:
            if cur_fc == 0:
                print("All amber/red flags cleared.")
                break_reason = 'clean'
                break
            if stale >= patience:
                print(f"No improvement in {patience} rounds — stopping "
                      f"(best flags={best['key'][0]}, muts={best['key'][1]}).")
                break_reason = 'patience'
                break
        elif current_any < desired_p:
            print(f"Target P(any) < {desired_p} reached.")
            break_reason = 'any'
            break
        if step == max_steps:
            print(f"Reached max_steps={max_steps}.")
            break_reason = 'max_steps'
            break

        if gi is None:
            gi = _gradient_improvement(encoder, head, current, objective, device,
                                       return_scores=True)
            n_fwd += 1
        improvement = gi["improvement"].clone()   # (L-1, V), -inf on illegal
        tok_no_sep = gi["tok_no_sep"]
        sep_pos = gi["sep_pos"]

        # ── B1 pool construction: position-first ─────────────────────────────
        # hard-mask inadmissible positions
        for pos in cdr_positions:
            improvement[pos, :] = -torch.inf
        for pos, until in tabu.items():
            if step < until:
                improvement[pos, :] = -torch.inf
        for pos, cnt in n_muts_at.items():
            if cnt >= max_muts_per_pos:
                improvement[pos, :] = -torch.inf
        for pos, aas in seen_aa_at.items():
            for aa in aas:
                tok = aa_to_tok.get(aa)
                if tok is not None:
                    improvement[pos, tok] = -torch.inf

        pos_best, _ = improvement.max(dim=1)                 # (L-1,)
        order = torch.argsort(pos_best, descending=True)
        chosen_pos = [p for p in order.tolist() if torch.isfinite(pos_best[p])][:n_pos]

        singles = []
        for p in chosen_pos:
            top = torch.topk(improvement[p], k=min(aa_per_pos, 20)).indices
            for mut_tok in top.tolist():
                if not torch.isfinite(improvement[p, mut_tok]):
                    break
                chain = 'H' if p < sep_pos else 'L'
                pos_in_chain = (p + 1) if chain == 'H' else (p - sep_pos + 1)
                singles.append({
                    'chain': chain, 'position': pos_in_chain,
                    'mutant': alphabet.token_to_aa[mut_tok],
                    'original': alphabet.token_to_aa[tok_no_sep[p].item()],
                    'no_sep_i': p, 'predicted_improvement': improvement[p, mut_tok].item(),
                })

        # pairs/triples over `singles` collapsed to one entry per position
        # (first entry per position is that position's best amino acid)
        by_pos = {}
        for m in singles:
            by_pos.setdefault(m['no_sep_i'], m)
        distinct = [by_pos[p] for p in chosen_pos if p in by_pos]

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
            break_reason = 'no_candidates'
            break

        # ── ONE batched verification call over singles + pairs + triples ────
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
        all_scores = _run_tap(encoder, head, single_seqs + pair_seqs + triple_seqs, device)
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

        # ── B4 do-no-harm filter: quiet metrics must not be raised ──────────
        # base_p[i] < harm_cap -> metric i is quiet; a candidate that raises
        # it above max(harm_cap, base_p[i]) is harmful.  Harmful candidates
        # are -inf for the improving-move choice, but stay eligible for the
        # stall (uphill) move if nothing else exists.  harm_cap >= 1.0 is a
        # no-op.
        base_p = calibrator.predict_proba(scores.cpu().numpy()[None, :])[0]
        cand_p = calibrator.predict_proba(all_scores.cpu().numpy())
        harmful = np.zeros(len(all_scores), dtype=bool)
        for i in range(4):
            if base_p[i] < harm_cap:
                harmful |= cand_p[:, i] > max(harm_cap, base_p[i])

        single_imps_f = [-float('inf') if harmful[i] else v
                         for i, v in enumerate(single_imps)]
        pair_imps_f = [-float('inf') if harmful[n_single + i] else v
                       for i, v in enumerate(pair_imps)]
        triple_imps_f = [-float('inf') if harmful[n_single + n_pair + i] else v
                         for i, v in enumerate(triple_imps)]

        best_si = int(np.argmax(single_imps_f))
        best_pi = int(np.argmax(pair_imps_f)) if pair_imps_f else -1
        best_ti = int(np.argmax(triple_imps_f)) if triple_imps_f else -1
        best_single = singles[best_si]
        best_single_scores = all_scores[best_si]
        imp1 = best_single['actual_improvement'] if not harmful[best_si] else -float('inf')
        imp2 = pair_imps_f[best_pi] if best_pi >= 0 else -float('inf')
        imp3 = triple_imps_f[best_ti] if best_ti >= 0 else -float('inf')
        best_pair = pairs[best_pi] if best_pi >= 0 else None
        best_triple = triples[best_ti] if best_ti >= 0 else None
        max_imp = max(imp1, imp2, imp3)

        # ── B3 stall escape ─────────────────────────────────────────────────
        if max_imp <= 0:
            if widen_on_stall and n_pos < n_pos_max:
                n_pos = min(n_pos * 2, n_pos_max)
                gi = gi          # same gradient, wider pool: costs ONE verify call
                print(f"    (stall: widening pool to n_pos={n_pos})")
                continue         # do NOT clear gi
            stalls += 1
            if stalls > max_stalls:
                print("    stall_exhausted")
                break_reason = 'stall_exhausted'
                break
            # uphill move: commit the least-harmful single (largest, i.e.
            # least-negative, imp).  Only safe because of B2 — tabu blocks the
            # position next round, so the uphill move cannot be undone.
            si = int(np.argmax(single_imps))       # unfiltered imps
            chosen = [singles[si]]
            chosen_imp = single_imps[si]
            chosen_scores = all_scores[si]
            print(f"    (stall {stalls}/{max_stalls}: uphill "
                  f"{_mut_str(chosen[0])}, improvement={chosen_imp:+.3f})")
        else:
            stalls = 0

            # ── decision: v4's pair_min_gain landing rule ──────────────────
            k_choice = 1
            if imp1 < max_imp - pair_min_gain:
                k_choice = 2
            if k_choice == 2 and imp2 < max_imp - pair_min_gain:
                k_choice = 3
            # Landing rule: if the best verified single alone already crosses
            # the PSH target, never spend more mutations overshooting it.
            if (k_choice >= 2 and psh_target is not None
                    and best_single_scores[0] <= psh_target):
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
            # B2 tabu bookkeeping on commit
            tabu[m['no_sep_i']] = step + 1 + tabu_tenure
            n_muts_at[m['no_sep_i']] = n_muts_at.get(m['no_sep_i'], 0) + 1
            seen_aa_at.setdefault(m['no_sep_i'], set()).add(m['original'])
            seen_aa_at[m['no_sep_i']].add(m['mutant'])
        if len(chosen) == 1:
            print(f"  → Applying {_mut_str(chosen[0])}  "
                  f"(improvement={chosen_imp:+.3f}  "
                  f"ΔPSH={chosen_scores_dict['PSH'] - scores_dict['PSH']:+.2f})")
        else:
            label = "Pair" if len(chosen) == 2 else "Triple"
            member_imps = ", ".join(f"{_mut_str(m)} {single_imp_by_id[id(m)]:+.3f}"
                                    for m in chosen)
            print(f"  → {label} verified: "
                  + " + ".join(_mut_str(m) for m in chosen)
                  + f"  (joint improvement={chosen_imp:+.3f}  "
                  f"ΔPSH={chosen_scores_dict['PSH'] - scores_dict['PSH']:+.2f}  "
                  f"[members {member_imps}])")

        # Carried scores from the verified commit (zero calls next round).
        scores = chosen_scores
        gi = None
        flag_probs = calibrator.predict_proba(scores.cpu().numpy()[None, :])[0]
        chosen_dict = {col: float(scores[j]) for j, col in enumerate(TAP_COLS)}
        chosen_any = float(1 - np.prod(1 - flag_probs))
        _update_best(current, applied, scores, flag_probs)
        if psh_target is not None and chosen_dict['PSH'] <= psh_target:
            print(f"Target reached (verified in batch): PSH={chosen_dict['PSH']:.2f}.")
            break_reason = 'psh'
            break
        if stop_rule == "flags" and psh_target is None:
            if flag_count(scores) == 0:
                print("All amber/red flags cleared (verified in batch).")
                break_reason = 'clean'
                break
        elif chosen_any < desired_p:
            print(f"Target reached (verified in batch): P(any)={chosen_any:.3f}.")
            break_reason = 'any'
            break

    if best is None:
        # step-0 return (e.g. max_steps=0): clean native, zero mutations
        best = {'seq': current, 'applied': [], 'scores': scores, 'flag_probs': flag_probs}

    # ── Change F: drop passenger mutations from the winning snapshot ─────────
    # Runs INSIDE optimize_sequence_v5 because benchmark_holdout.py and
    # tune_v5_nocdr.py call this function directly and never touch main().
    n_muts_prepruned = len(best['applied'])
    if prune and len(best['applied']) > 1:
        print(f"\nPrune pass over {n_muts_prepruned} mutation(s):")
        pseq, papplied, pscores, pflags, pfwd = _prune_pass_v5(
            encoder, head, calibrator, objective, seq, best['applied'], device)
        n_fwd += pfwd
        if pseq is not None:
            best = {'seq': pseq, 'applied': papplied, 'scores': pscores,
                    'flag_probs': pflags, 'key': best['key']}
            print(f"  pruned {n_muts_prepruned} -> {len(papplied)} mutations")
        else:
            print("  nothing droppable")

    return (best['seq'], best['applied'], best['scores'], best['flag_probs'],
            n_fwd, break_reason, n_muts_prepruned)


def main():
    parser = argparse.ArgumentParser(
        description='v5: verified-lookahead greedy TAP steering with the '
                    'calibrated objective and anti-starvation search (B1 pool, '
                    'B2 tabu, B3 stall escape, B4 do-no-harm).')
    parser.add_argument('sequence', help='Antibody sequence as VH|VL (pipe-separated)')
    parser.add_argument('--device', default=DEVICE, help='PyTorch device (cpu / cuda)')
    parser.add_argument('--desired_p', type=float, default=None,
                        help='Stop once P(any flag) < desired_p (required)')
    parser.add_argument('--max_steps', type=int, default=50,
                        help='Maximum optimization steps')
    parser.add_argument('--psh_target', type=str, default='167.64',
                        help='Stop once hard-scored PSH <= this. Pass "None" to disable.')
    parser.add_argument('--exclude_cdr', action='store_true',
                        help='Forbid mutations inside IMGT CDRs (framework-only steering)')
    parser.add_argument('--n_pos', type=int, default=120,
                        help='positions pooled per round (B1)')
    parser.add_argument('--aa_per_pos', type=int, default=2,
                        help='top amino acids per pooled position (B1)')
    parser.add_argument('--n_pos_max', type=int, default=480,
                        help='n_pos cap after stall-driven widening (B3)')
    parser.add_argument('--tabu_tenure', type=int, default=3,
                        help='rounds a committed position stays blocked (B2)')
    parser.add_argument('--max_muts_per_pos', type=int, default=2,
                        help='lifetime mutation cap per position, 0 = off (B2)')
    parser.add_argument('--max_stalls', type=int, default=4,
                        help='uphill moves before giving up (B3)')
    parser.add_argument('--widen_on_stall', action='store_true', default=True,
                        help='double n_pos (up to n_pos_max) on a stalled round')
    parser.add_argument('--harm_cap', type=float, default=1.0,
                        help='flag-prob cap for do-no-harm (B4); >= 1.0 disables (default)')
    parser.add_argument('--psh_weight', type=float, default=0.5,
                        help='multiplier on the two PSH branches of the objective')
    parser.add_argument('--stop_rule', choices=['flags', 'calib'], default='flags',
                        help='"flags": stop at 0 amber/red flags or `patience` stale '
                             'rounds (the validation metric). "calib": legacy '
                             'P(any) < desired_p.')
    parser.add_argument('--patience', type=int, default=6,
                        help='rounds without progress before stopping')
    parser.add_argument('--patience_metric', choices=['flags', 'objective'],
                        default='flags',
                        help='what counts as progress for --patience: "flags" (an '
                             'integer flag count must drop -- sparse, stops early) or '
                             '"objective" (the continuous objective must improve)')
    parser.add_argument('--obj_tol', type=float, default=1e-3,
                        help='minimum objective decrease counting as progress '
                             'when --patience_metric objective')
    parser.add_argument('--no_target_amber', action='store_true',
                        help='aim the objective at the calibrator crossing instead of '
                             'the TAP amber boundary (pre-C behaviour)')
    parser.add_argument('--safety', type=float, default=0.10,
                        help='push past the amber boundary, in margin-width units')
    parser.add_argument('--n_pairs', type=int, default=12,
                        help='pairwise combos verified per round')
    parser.add_argument('--n_triples', type=int, default=8,
                        help='triple combos verified per round')
    parser.add_argument('--pair_min_gain', type=float, default=0.3,
                        help='commit a pair only if it beats the best single by this gain')
    parser.add_argument('--prune', dest='prune', action='store_true', default=True,
                        help='run the passenger-mutation ablation pass (default on)')
    parser.add_argument('--no_prune', dest='prune', action='store_false',
                        help='skip the passenger-mutation ablation pass')
    args = parser.parse_args()

    if args.desired_p is None:
        parser.error('--desired_p is required')
    psh_target = None if str(args.psh_target).lower() == "none" else float(args.psh_target)

    print(f"Loading FlashTAP on {args.device}...")

    (final_seq, applied, scores, flag_probs, n_fwd, break_reason,
     n_muts_prepruned) = optimize_sequence_v5(
        args.sequence, args.desired_p, device=args.device, max_steps=args.max_steps,
        psh_target=psh_target, exclude_cdr=args.exclude_cdr,
        n_pos=args.n_pos, aa_per_pos=args.aa_per_pos, n_pos_max=args.n_pos_max,
        tabu_tenure=args.tabu_tenure, max_muts_per_pos=args.max_muts_per_pos,
        max_stalls=args.max_stalls, widen_on_stall=args.widen_on_stall,
        harm_cap=args.harm_cap, n_pairs=args.n_pairs, n_triples=args.n_triples,
        pair_min_gain=args.pair_min_gain, stop_rule=args.stop_rule,
        patience=args.patience, patience_metric=args.patience_metric,
        obj_tol=args.obj_tol, prune=args.prune,
        objective_kwargs=dict(psh_weight=args.psh_weight,
                              target_amber=not args.no_target_amber,
                              safety=args.safety))

    print(f"\n{'─' * 60}")
    print(f"v5 complete — {len(applied)} mutation(s) applied "
          f"(pre-prune {n_muts_prepruned}), {n_fwd} forward calls, "
          f"break_reason={break_reason}")
    for m in applied:
        line = f"  Step {m['step']:>2}: {_mut_str(m)}"
        if m['joint_scores'] is not None:
            line += ("  [pair] joint ΔPSH="
                     f"{m['joint_scores']['PSH'] - m['round_base_psh']:+.2f}")
        print(line)

    scores_dict = {c: float(scores[j]) for j, c in enumerate(TAP_COLS)}
    flag_probs_dict = {c: float(flag_probs[j]) for j, c in enumerate(TAP_COLS)}
    print("\nFinal TAP scores (best snapshot):")
    _print_scores_and_flags(scores_dict, flag_probs_dict)
    print(f"\nAmber/red flags remaining: {flag_count(scores)}")
    print(f"\nFinal sequence:\n{final_seq}")


if __name__ == '__main__':
    main()