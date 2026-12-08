"""v2 — margin-based batch-greedy with spatial non-redundancy + bisection.

Design from the Claude Opus review (docs/PSH_STEERING_IMPROVEMENT_PROMPT.md):
per round hard-score + compute calibrator-derived margins; ONE backward pass
with a soft-min barrier objective (beta = beta0 + beta_step·round); vectorised
(L-1, V) ranking; verify a k_pool × batch_size pool of singles in ONE batched
call and re-rank by ACTUAL improvement; greedily pick ≤ batch_size with
≥ spatial_cutoff CA–CA separation; verify B singles + 1 combined mutant in ONE
call and accept only if near-additive, else bisect (O(log B) calls).

Results on 4ocw:
  - CDRs allowed:  25 muts / 74 calls / PSH 139.8 (worse than v1 per mutation)
  - CDR-locked:    v2 is the champion — PSH 202.9 in 13 muts / 43 calls

Usage:
    conda run -n fampnn python scripts/steering_v2_epistasis.py '<VH>|<VL>' \
        --batch_size 5 --budget 13 [--no_exclude_cdr]
"""

import argparse
from typing import Optional

import numpy as np
import torch

from steering_common import (DEVICE, TAP_COLS, _CALIBRATOR_PATH, _apply_batch,
                             _apply_mutation, _cdr_positions_no_sep, _gradient_improvement,
                             _run_tap, load_model_pair)
from flash_abb.model.flag_calibrator import FlagCalibrator

# Normalisation widths for the margins (distance from flag crossing to the
# "fully safe" side).  They only set the barrier's per-metric scale -- they never
# move a flag boundary, which comes from calibrator_crossings() below.
#
# NB: these are NOT the literature amber/red band widths, despite an earlier
# comment here saying so.  Against tap_flags.TAP_BOUNDARY_BANDS they are a mix:
#   PSH 29.0  ~ half the green band, (168.61-110.88)/2 = 28.87
#   PPC 4.22  ~ the red threshold 4.20   (amber/red width is 2.86)
#   PNC 4.42  ~ the red threshold 4.43   (amber/red width is 2.41)
#   SFvCSP 30.6 ~ near the amber/red width 29.66, but not equal
# They are kept as-is because only their relative scale matters, but do not
# describe them as amber/red widths.
_MARGIN_WIDTH = {"PSH": 29.0, "PPC": 4.22, "PNC": 4.42, "SFvCSP": 30.6}


def calibrator_crossings(calibrator: FlagCalibrator, n_iter: int = 200) -> dict:
    """P(flag)=0.5 score crossings per column, derived from the calibrator itself.

    These are the *empirical* flag boundaries of this FlashTAP surrogate — they do
    NOT coincide with the literature TAP thresholds (e.g. the PPC crossing here is
    ~1.4, not 4.22).  Margins must be built from these, or the barrier will misalign
    with the acceptance criterion (P(any flag)).

    PSH is two-sided (calibrator fits separate 'low'/'high' isotonic branches around
    the safe center), so it gets (low_crossing, high_crossing).
    """
    out: dict = {}

    def _bisect(pred, lo, hi):
        """Bisect a monotone P(flag)=f(value) for f=0.5. Direction-agnostic:
        works whether f increases or decreases with value, as long as the
        crossing lies inside [lo, hi]."""
        flo, fhi = pred(lo) - 0.5, pred(hi) - 0.5
        if flo * fhi >= 0:
            raise ValueError(f"no P(flag)=0.5 crossing in [{lo}, {hi}] (f(lo)={flo:.3f}, "
                             f"f(hi)={fhi:.3f})")
        for _ in range(n_iter):
            mid = (lo + hi) / 2
            fmid = pred(mid) - 0.5
            if abs(fmid) < 1e-12:
                return mid
            if fmid * fhi < 0:  # crossing in [mid, hi]
                lo = mid
            else:               # crossing in [lo, mid]
                hi = mid
        return (lo + hi) / 2

    for col in TAP_COLS:
        if col == 'PSH':
            low_cal = calibrator.calibrators['PSH']['low']
            high_cal = calibrator.calibrators['PSH']['high']
            # low branch flags when PSH is too LOW -> P decreases as value rises
            lo = _bisect(lambda v: low_cal.predict([v]), -500.0, 139.085)
            # high branch flags when PSH is too HIGH -> P increases as value rises
            hi = _bisect(lambda v: high_cal.predict([v]), 139.085, 500.0)
            out['PSH'] = (lo, hi)
        else:
            cal = calibrator.calibrators[col]
            if col in ('PPC', 'PNC'):
                # flags when the metric is too HIGH -> P increases with value
                out[col] = _bisect(lambda v: cal.predict([v]), -100.0, 100.0)
            else:  # SFvCSP: flags when too LOW -> P decreases as value rises
                out[col] = _bisect(lambda v: cal.predict([v]), -300.0, 300.0)
    return out


def compute_margins(scores: torch.Tensor, crossings: dict) -> torch.Tensor:
    """(B, 4) margins; positive = safe side of the calibrator's P(flag)=0.5 crossing.

    PSH is two-sided: margin = min((PSH-lo), (hi-PSH))/w  — safe inside the band.
    """
    psh_lo, psh_hi = crossings['PSH']
    m_psh = torch.minimum(scores[:, 0] - psh_lo, psh_hi - scores[:, 0]) / _MARGIN_WIDTH['PSH']
    m_ppc = (crossings['PPC'] - scores[:, 1]) / _MARGIN_WIDTH['PPC']
    m_pnc = (crossings['PNC'] - scores[:, 2]) / _MARGIN_WIDTH['PNC']
    m_sfc = (scores[:, 3] - crossings['SFvCSP']) / _MARGIN_WIDTH['SFvCSP']
    return torch.stack([m_psh, m_ppc, m_pnc, m_sfc], dim=-1)


def softmin_objective(margins: torch.Tensor, beta: float) -> torch.Tensor:
    """Soft-min barrier over margins, to MINIMISE.

    obj = logsumexp(-beta * margins)  →  -beta * min(margins)  as beta → inf, so
    minimising it drives the worst (smallest) margin up.  This is a log-sum-exp
    barrier: tiny when every margin is safely positive, dominated by the most
    binding flag when one is negative.  (Note: `-logsumexp(-beta*m)` would be a
    *max*-barrier — wrong direction.)
    """
    return torch.logsumexp(-beta * margins, dim=-1)


def _select_batch(improvement: torch.Tensor, tok_no_sep, sep_pos: int, alphabet,
                  ca, cdr_positions: set, batch_size: int, spatial_cutoff: float,
                  already_mutated: set = None) -> list:
    """Walk the ranked (L-1, V) improvement matrix down, accepting non-redundant positions.

    A candidate is accepted only if its position is not within `spatial_cutoff` Angstroms
    (CA-CA from the fold the gradient pass already computed) of an already-accepted
    position this round, not in a CDR, and not already mutated in an earlier round.
    Returns [(pos, mut_tok), ...].
    """
    if already_mutated is None:
        already_mutated = set()
    V = improvement.shape[1]
    order = torch.argsort(improvement.flatten(), descending=True)
    accepted = []
    accepted_pos = []
    for fidx in order.tolist():
        pos, mut_tok = divmod(fidx, V)
        imp = improvement[pos, mut_tok].item()
        if not torch.isfinite(torch.tensor(imp)):
            break
        if pos in cdr_positions or pos in already_mutated:
            continue
        if ca is not None and accepted_pos:
            dists = np.linalg.norm(ca[accepted_pos] - ca[pos], axis=1)
            if dists.min() < spatial_cutoff:
                continue
        accepted.append((pos, mut_tok))
        accepted_pos.append(pos)
        if len(accepted) >= batch_size:
            break
    return accepted


def _verify_round(encoder, head, seq: str, batch, objective_fn, device: str):
    """Verify B singles + 1 combined mutant in a single batched _run_tap call.

    batch: list of (chain, pos_in_chain, mutant_aa) applied to `seq`.
    Returns (combo_scores, single_scores) as (4,) / (B, 4) tensors.
    """
    combo_seq = _apply_batch(seq, batch)
    single_seqs = [_apply_mutation(seq, c, p, a) for c, p, a in batch]
    all_scores = _run_tap(encoder, head, single_seqs + [combo_seq], device)
    return all_scores[-1], all_scores[:-1]


def _try_batch(encoder, head, seq: str, batch, baseline_obj, objective_fn,
               device: str, tol: float = 0.3):
    """Apply `batch` if the combined mutant is near-additive, else bisect.

    Acceptance requires BOTH: the combined mutant actually improves the objective
    (combo_imp > 0) AND the combo improvement is near-additive in the singles
    (|combo_imp - sum| <= tol * max(|sum|, 1e-3)) — i.e. no bad interaction and no
    phantom gains.  Otherwise bisect into halves (same rule at each level).
    Returns (new_seq, applied_mutations, n_forward_calls).
    """
    combo_scores, single_scores = _verify_round(encoder, head, seq, batch, objective_fn, device)
    n_calls = 1
    combo_imp = baseline_obj - objective_fn(combo_scores.unsqueeze(0)).item()
    single_imps = [baseline_obj - objective_fn(s.unsqueeze(0)).item() for s in single_scores]
    sum_singles = sum(single_imps)

    if combo_imp > 0 and abs(combo_imp - sum_singles) <= tol * max(abs(sum_singles), 1e-3):
        return _apply_batch(seq, batch), batch, n_calls

    # sub-additive / interacting / non-improving: bisect (same rule recursively).
    if len(batch) == 1:
        return seq, [], n_calls  # single mutation itself does not improve the objective
    mid = len(batch) // 2
    applied = []
    cur = seq
    for half in (batch[:mid], batch[mid:]):
        cur, sub, half_calls = _try_batch(encoder, head, cur, half, baseline_obj,
                                          objective_fn, device, tol=tol)
        applied += sub
        n_calls += half_calls
    return cur, applied, n_calls


def optimize_sequence_v2(seq: str, batch_size: int = 5, budget: int = 8,
                         spatial_cutoff: float = 10.0, exclude_cdr: bool = True,
                         beta0: float = 2.0, beta_step: float = 1.0, slack: float = 0.0,
                         additivity_tol: float = 0.3, k_pool_factor: int = 5,
                         max_rounds: int = 50, device: str = DEVICE):
    """Batch-greedy margin-based steering (design from the Opus review).

    Per round:
      1. hard-score the current sequence; compute margins (calibrator-derived crossings)
      2. stop when all margins >= slack (slack default 0 == at/above P(flag)=0.5)
      3. ONE backward pass with the soft-min barrier objective at beta = beta0 + r
      4. vectorised (L-1, V) ranking; take the top k_pool candidates (CDR +
         already-mutated excluded) as the verification pool
      5. verify the pool singles in ONE batched forward call; re-rank by ACTUAL
         improvement (the linear ranking is only a prefilter), keep improvers
      6. greedily pick up to batch_size with a >= spatial_cutoff CA-CA separation
      7. verify the B singles + 1 combined mutant in ONE batched call; if the combo
         actually improves and is near-additive in the singles: apply the whole
         batch; else bisect (O(log B) batched calls)
    Stops at the first round with no accepted mutation, when the budget is exhausted,
    or when all margins clear slack.

    Returns (final_seq, applied, final_margins, crossings, n_forward_calls).
    """
    encoder, head = load_model_pair(device)

    calibrator = FlagCalibrator.load(_CALIBRATOR_PATH)
    crossings = calibrator_crossings(calibrator)
    alphabet = encoder.alphabet

    current = seq
    applied: list = []
    n_fwd = 0
    margins_t = None
    mutated_positions: set = set()

    def _obj_fn(scores: torch.Tensor) -> torch.Tensor:
        return softmin_objective(compute_margins(scores, crossings), beta)

    beta = beta0
    for r in range(max_rounds):
        beta = beta0 + beta_step * r

        tokens = alphabet([current], pad=True, w_extra_tkns=False).to(device)
        pad_mask = tokens.eq(alphabet.pad_token)
        sep_mask_bool = tokens != alphabet.sep_token
        pad_mask_no_sep = pad_mask[sep_mask_bool].view(1, tokens.shape[1] - 1)
        residue_mask = ~pad_mask_no_sep
        with torch.no_grad():
            emb = encoder([current], tokens, pad_mask, return_emb=True)
            scores = head(emb, residue_mask)
        n_fwd += 1
        margins_t = compute_margins(scores, crossings)
        margins = margins_t[0].tolist()
        flag_probs = calibrator.predict_proba(scores.cpu().numpy())[0]
        any_flag = float(1 - np.prod(1 - flag_probs))

        print(f"\nRound {r + 1}:  P(any)={any_flag:.3f}  "
              + "  ".join(f"{c}={v:.2f}" for c, v in zip(TAP_COLS, margins))
              + f"  (beta={beta:.1f})")

        if all(m >= slack for m in margins):
            print("All margins clear slack. Done.")
            break

        cdr_positions = _cdr_positions_no_sep(current) if exclude_cdr else set()
        gi = _gradient_improvement(encoder, head, current, _obj_fn, device)
        improvement = gi["improvement"]
        tok_no_sep = gi["tok_no_sep"]
        sep_pos = gi["sep_pos"]
        ca = gi["ca"]
        n_fwd += 1  # the gradient pass is one more encoder+head forward

        remaining = budget - len(applied)
        k_pool = k_pool_factor * min(batch_size, remaining)
        pool = _select_batch(improvement, tok_no_sep, sep_pos, alphabet, None,
                             cdr_positions, k_pool, 0.0,
                             already_mutated=mutated_positions)
        if not pool:
            print("No admissible mutation. Stopping.")
            break

        pool_muts = []
        pool_no_sep = []
        for pos, mut_tok in pool:
            chain = 'H' if pos < sep_pos else 'L'
            pos_in_chain = (pos + 1) if chain == 'H' else (pos - sep_pos + 1)
            pool_muts.append((chain, pos_in_chain, alphabet.token_to_aa[mut_tok]))
            pool_no_sep.append(pos)

        baseline_obj = float(_obj_fn(scores))
        # Verify the pool's singles in ONE batched call and re-rank by ACTUAL
        # improvement — the gradient ranking is only a coarse prefilter (v1's
        # "verify top-k, keep best actual", batched).  Keep only improvers.
        pool_scores = _run_tap(encoder, head,
                               [_apply_mutation(current, c, p, a) for c, p, a in pool_muts],
                               device)
        n_fwd += 1
        pool_imps = [baseline_obj - _obj_fn(s.unsqueeze(0)).item() for s in pool_scores]
        order = np.argsort(pool_imps)[::-1]

        batch = []
        batch_pos = []
        for idx in order:
            if pool_imps[idx] <= 0:
                continue
            pos = pool_no_sep[idx]
            if ca is not None and batch_pos:
                dists = np.linalg.norm(ca[batch_pos] - ca[pos], axis=1)
                if dists.min() < spatial_cutoff:
                    continue
            batch.append(pool_muts[idx])
            batch_pos.append(pos)
            if len(batch) >= min(batch_size, remaining):
                break
        if not batch:
            print(f"No verified-improving mutation (best pool actual "
                  f"{max(pool_imps):+.3f} <= 0). Stopping.")
            break

        new_seq, accepted, n_bt = _try_batch(encoder, head, current, batch,
                                             baseline_obj, objective_fn=_obj_fn,
                                             device=device, tol=additivity_tol)
        n_fwd += n_bt

        if not accepted:
            print("Batch rejected (no near-additive subset). Stopping.")
            break

        # per-mutation actual score deltas, in the order the batch is applied
        applied_here = []
        for c, p, a in accepted:
            _toks = alphabet([_apply_mutation(current, c, p, a)], pad=True,
                             w_extra_tkns=False).to(device)
            _pm = _toks.eq(alphabet.pad_token)
            _smb = _toks != alphabet.sep_token
            _pmn = _pm[_smb].view(1, _toks.shape[1] - 1)
            with torch.no_grad():
                _emb = encoder([_apply_mutation(current, c, p, a)], _toks, _pm,
                               return_emb=True)
                _sc = head(_emb, ~_pmn)[0]
            n_fwd += 1
            sep_i = (_toks[0] == alphabet.sep_token).nonzero(as_tuple=True)[0].item()
            no_sep_i = (p - 1) if c == 'H' else sep_i + (p - 1)
            applied_here.append({
                'chain': c, 'position': p,
                'original': alphabet.token_to_aa[gi["tok_no_sep"][no_sep_i].item()],
                'mutant': a,
                'no_sep_i': no_sep_i,
                'actual_scores': {col: float(_sc[j]) for j, col in enumerate(TAP_COLS)},
            })

        current = _apply_batch(current, accepted)
        for m in applied_here:
            m['step'] = len(applied) + 1
            applied.append(m)
            mutated_positions.add(m['no_sep_i'])
            print(f"  ✓ {m['chain']}{m['position']} {m['original']}→{m['mutant']}")

        print(f"  → round accepted {len(accepted)}/{len(batch)} mutations, "
              f"{len(applied)} total, {n_fwd} forward calls so far")
        if len(applied) >= budget:
            print(f"Budget ({budget}) exhausted.")
            break

    return current, applied, margins_t, crossings, n_fwd


def main():
    parser = argparse.ArgumentParser(
        description='v2: margin-based batch-greedy steering with spatial '
                    'non-redundancy and near-additivity bisection.')
    parser.add_argument('sequence', help='Antibody sequence as VH|VL (pipe-separated)')
    parser.add_argument('--device', default=DEVICE, help='PyTorch device (cpu / cuda)')
    parser.add_argument('--batch_size', type=int, default=5, help='mutations per round')
    parser.add_argument('--budget', type=int, default=8, help='max total mutations')
    parser.add_argument('--spatial_cutoff', type=float, default=10.0,
                        help='min CA-CA distance (A) between positions accepted in one round')
    parser.add_argument('--no_exclude_cdr', action='store_true',
                        help='allow mutations inside CDRs (default: excluded)')
    parser.add_argument('--beta0', type=float, default=2.0, help='initial barrier sharpness')
    parser.add_argument('--beta_step', type=float, default=1.0,
                        help='barrier sharpness added per round')
    parser.add_argument('--slack', type=float, default=0.0,
                        help='stop when all margins >= slack (0 == at P(flag)=0.5 crossing)')
    parser.add_argument('--k_pool', type=int, default=5,
                        help='verification pool = k_pool x batch_size (re-ranked by actual)')
    parser.add_argument('--max_rounds', type=int, default=50, help='max rounds')
    args = parser.parse_args()

    print(f"Loading FlashTAP on {args.device}...")

    final_seq, applied, margins, crossings, n_fwd = optimize_sequence_v2(
        args.sequence, batch_size=args.batch_size, budget=args.budget,
        spatial_cutoff=args.spatial_cutoff, exclude_cdr=not args.no_exclude_cdr,
        beta0=args.beta0, beta_step=args.beta_step, slack=args.slack,
        k_pool_factor=args.k_pool,
        max_rounds=args.max_rounds, device=args.device)

    print(f"\n{'─' * 60}")
    print(f"v2 complete — {len(applied)} mutation(s) applied, {n_fwd} forward calls:")
    for m in applied:
        print(f"  Step {m['step']:>2}: {m['chain']}{m['position']} "
              f"{m['original']}→{m['mutant']}")

    print("\nCalibrator crossings:", {k: (round(v[0], 2), round(v[1], 2)) if isinstance(v, tuple)
                                      else round(v, 2) for k, v in crossings.items()})
    enc2, head2 = load_model_pair(device=args.device)
    final_scores = _run_tap(enc2, head2, [final_seq], args.device)[0]
    final_scores_dict = {c: v for c, v in zip(TAP_COLS, final_scores.tolist())}
    print("\nFinal hard scores:", {c: round(v, 2) for c, v in final_scores_dict.items()})
    print(f"\nFinal sequence:\n{final_seq}")


if __name__ == '__main__':
    main()
