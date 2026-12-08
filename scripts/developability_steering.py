"""Gradient-based single-residue mutation suggester for TAP developability.

Uses one backward pass of FlashTAP to linearise the effect of every possible
point mutation, then verifies the top-k with actual forward passes.

Usage::

    python tap_fixer/suggest.py "VH_seq|VL_seq" [--k 10] [--device cuda]

The sequence must use the pipe character to separate heavy and light chains,
with no start/end tokens (e.g. "EVQLVES...|DIQMTQ...").
"""

import argparse
import os
from typing import Optional

import numpy as np
import torch

import flash_abb
from flash_abb.load_model import fetch_tap
from flash_abb.model.flag_calibrator import FlagCalibrator
from steering_common import _cdr_positions_no_sep

TAP_COLS = ['PSH', 'PPC', 'PNC', 'SFvCSP']
AA_TOKEN_IDS = set(range(1, 21))  # token IDs 1–20 are the 20 standard amino acids

# Objective normalisation: each term divided by scale from safe zone to red threshold.
#   PSH: safe centre 139.085, ±29 to inner amber boundary
#   PPC: red at 4.22
#   PNC: red at 4.42
#   SFvCSP: red at −30.6 (maximise, so negate)
PSH_CENTER = (110.11 + 168.06) / 2  # 139.085
_CALIBRATOR_PATH = os.path.join(os.path.dirname(flash_abb.__file__), 'weights', 'flag_calibrators.pkl')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def _objective(scores: torch.Tensor) -> torch.Tensor:
    """Scalar objective to minimise (lower → more developable)."""
    psh, ppc, pnc, sfvcsp = scores[:, 0], scores[:, 1], scores[:, 2], scores[:, 3]
    return ((psh - PSH_CENTER).abs() / 29.0 + ppc / 4.22 + pnc / 4.42 - sfvcsp / 30.6).sum()


def _apply_mutation(seq: str, chain: str, pos_in_chain: int, mutant_aa: str) -> str:
    """Return a new sequence string with one residue substituted."""
    sep_idx = seq.index('|')
    chars = list(seq)
    if chain == 'H':
        chars[pos_in_chain - 1] = mutant_aa
    else:
        # light chain position 1 is the first character after the '|'
        chars[sep_idx + pos_in_chain] = mutant_aa
    return ''.join(chars)


def _run_tap(encoder, head, seqs, device):
    """Batched FlashTAP forward pass; returns (batch, 4) score tensor."""
    alphabet = encoder.alphabet
    tokens = alphabet(seqs, pad=True, w_extra_tkns=False).to(device)
    pad_mask = tokens.eq(alphabet.pad_token)
    sep_mask_bool = tokens != alphabet.sep_token
    pad_mask_no_sep = pad_mask[sep_mask_bool].view(len(seqs), tokens.shape[1] - 1)
    residue_mask = ~pad_mask_no_sep
    with torch.no_grad():
        emb = encoder(seqs, tokens, pad_mask, return_emb=True)
        return head(emb, residue_mask)  # (batch, 4)


def suggest_mutations(seq: str, k: int = 10, device: str = DEVICE,
                      exclude_cdr: bool = False, cdr_positions: Optional[set] = None):
    """Suggest top-k single-residue mutations to improve TAP developability.

    Ranks all possible point mutations by a gradient-based linear approximation,
    then verifies the top-k with actual FlashTAP forward passes.

    Args:
        seq: antibody sequence in 'VH|VL' format (pipe-separated)
        k: number of top mutations to return
        device: torch device string
        cdr_positions: fixed set of no-sep indices (computed once from the
            initial sequence) to exclude when framework-only steering.

    Returns:
        (mutations, baseline_scores_dict, flag_probs_dict)
        Each mutation dict has keys: chain, position (1-indexed), original, mutant,
        predicted_improvement, actual_improvement, actual_scores (dict of TAP cols).
    """
    encoder, head = fetch_tap(device=device)
    encoder.eval()
    head.eval()
    encoder.requires_grad_(False)
    head.requires_grad_(False)

    calibrator = FlagCalibrator.load(_CALIBRATOR_PATH)
    alphabet = encoder.alphabet

    tokens = alphabet([seq], pad=True, w_extra_tkns=False).to(device)  # (1, L)
    pad_mask = tokens.eq(alphabet.pad_token)

    sep_pos = (tokens[0] == alphabet.sep_token).nonzero(as_tuple=True)[0].item()

    sep_mask_bool = tokens != alphabet.sep_token
    src_no_sep = tokens[sep_mask_bool].view(1, tokens.shape[1] - 1)
    pad_mask_no_sep = pad_mask[sep_mask_bool].view(1, tokens.shape[1] - 1)
    residue_mask = ~pad_mask_no_sep

    # ── Baseline ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        emb_base = encoder([seq], tokens, pad_mask, return_emb=True)
        baseline_scores = head(emb_base, residue_mask)  # (1, 4)

    flag_probs_arr = calibrator.predict_proba(baseline_scores.cpu().numpy())
    baseline_obj = _objective(baseline_scores).item()

    # ── Gradient via offset trick ─────────────────────────────────────────────
    # BERTCoords removes the sep token before calling StructureModule, so
    # encoder.encoder.embed_tokens sees (batch, L-1) tokens.  offset matches.
    embed_layer = encoder.encoder.embed_tokens
    embed_dim = embed_layer.weight.shape[1]
    seq_len_no_sep = tokens.shape[1] - 1

    offset = torch.zeros(1, seq_len_no_sep, embed_dim, device=device, requires_grad=True)

    def _add_offset(module, inp, out):
        return out + offset

    handle = embed_layer.register_forward_hook(_add_offset)
    with torch.enable_grad():
        emb = encoder([seq], tokens, pad_mask, return_emb=True)
        scores = head(emb, residue_mask)
        _objective(scores).backward()
    handle.remove()

    assert offset.grad is not None, "Gradient did not flow back to offset."

    grads = offset.grad[0].detach()   # (L-1, 128)
    W = embed_layer.weight.detach()   # (vocab_size, 128)
    tok_no_sep = src_no_sep[0].cpu()  # (L-1,)

    # ── Rank all point mutations by linear approximation ─────────────────────
    # CDR mask is passed in (computed once from the initial sequence) so the
    # frame never drifts mid-run: re-numbering the mutated sequence would shift
    # IMGT positions and could even fail (ANARCI refuses to number some mutated
    # frameworks), which is why we anchor to the native numbering.
    cdr_positions = cdr_positions if exclude_cdr else set()
    candidates = []
    for pos in range(seq_len_no_sep):
        if pos in cdr_positions:
            continue
        orig_tok = tok_no_sep[pos].item()
        if orig_tok not in AA_TOKEN_IDS:
            continue
        orig_emb = W[orig_tok]
        g = grads[pos]
        for mut_tok in AA_TOKEN_IDS:
            if mut_tok == orig_tok:
                continue
            delta = W[mut_tok] - orig_emb
            improvement = -(g * delta).sum().item()
            candidates.append((pos, orig_tok, mut_tok, improvement))

    candidates.sort(key=lambda c: -c[3])
    top_candidates = candidates[:k]

    # ── Forward-pass verification on top-k ───────────────────────────────────
    results = []
    for pos, orig_tok, mut_tok, pred_imp in top_candidates:
        chain = 'H' if pos < sep_pos else 'L'
        pos_in_chain = (pos + 1) if chain == 'H' else (pos - sep_pos + 1)
        results.append({
            'chain': chain,
            'position': pos_in_chain,
            'original': alphabet.token_to_aa[orig_tok],
            'mutant': alphabet.token_to_aa[mut_tok],
            'predicted_improvement': pred_imp,
        })

    mut_seqs = [
        _apply_mutation(seq, m['chain'], m['position'], m['mutant'])
        for m in results
    ]
    mut_scores = _run_tap(encoder, head, mut_seqs, device)  # (k, 4)

    mut_flag_probs = calibrator.predict_proba(mut_scores.cpu().numpy())  # (k, 4)

    for i, m in enumerate(results):
        s = mut_scores[i]
        actual_obj = _objective(s.unsqueeze(0)).item()
        m['actual_improvement'] = baseline_obj - actual_obj
        m['actual_scores'] = {col: s[j].item() for j, col in enumerate(TAP_COLS)}
        m['flag_probs'] = {col: float(mut_flag_probs[i, j]) for j, col in enumerate(TAP_COLS)}
        m['any_flag_prob'] = float(1 - np.prod(1 - mut_flag_probs[i]))

    results.sort(key=lambda m: m['any_flag_prob'])

    baseline_scores_dict = {col: baseline_scores[0, i].item() for i, col in enumerate(TAP_COLS)}
    flag_probs_dict = {col: float(flag_probs_arr[0, i]) for i, col in enumerate(TAP_COLS)}
    return results, baseline_scores_dict, flag_probs_dict


def _print_scores_and_flags(scores, flag_probs):
    any_flag = 1 - np.prod([1 - flag_probs[c] for c in TAP_COLS])
    for col in TAP_COLS:
        print(f"  {col:8s}  {scores[col]:8.3f}   P(flag)={flag_probs[col]:.3f}")
    print(f"  {'any':8s}           P(flag)={any_flag:.3f}")
    return any_flag


def _print_mutations_table(mutations, baseline_scores):
    hdr = (
        f"  {'#':>3}  {'mutation':<9}  {'pred':>7}  {'actual':>7}"
        f"  {'ΔPSH':>7}  {'ΔPPC':>6}  {'ΔPNC':>6}  {'ΔSFvC':>7}"
        f"  {'P(PSH)':>6}  {'P(PPC)':>6}  {'P(PNC)':>6}  {'P(SFC)':>6}  {'P(any)':>6}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for i, m in enumerate(mutations, 1):
        mutation_str = f"{m['chain']}{m['position']} {m['original']}→{m['mutant']}"
        dpsh = m['actual_scores']['PSH'] - baseline_scores['PSH']
        dppc = m['actual_scores']['PPC'] - baseline_scores['PPC']
        dpnc = m['actual_scores']['PNC'] - baseline_scores['PNC']
        dsfc = m['actual_scores']['SFvCSP'] - baseline_scores['SFvCSP']
        fp = m['flag_probs']
        print(
            f"  {i:>3}  {mutation_str:<9}  "
            f"{m['predicted_improvement']:>+7.3f}  {m['actual_improvement']:>+7.3f}"
            f"  {dpsh:>+7.2f}  {dppc:>+6.3f}  {dpnc:>+6.3f}  {dsfc:>+7.3f}"
            f"  {fp['PSH']:>6.3f}  {fp['PPC']:>6.3f}  {fp['PNC']:>6.3f}  {fp['SFvCSP']:>6.3f}"
            f"  {m['any_flag_prob']:>6.3f}"
        )


def optimize_sequence(seq: str, desired_p: float, k: int = 10, device: str = DEVICE,
                      max_steps: int = 50, psh_target: Optional[float] = None,
                      exclude_cdr: bool = False):
    """Greedy multi-step optimization: apply the best mutation at each step until done.

    At each step, the top-k candidates are scored by gradient and verified by forward
    pass; the one with the LARGEST actual objective improvement is applied (P(any flag)
    saturates at 1.0 for these liability structures, so it cannot gate progress).

    Stops when:
      * P(any flag) < desired_p, or
      * hard-scored PSH <= psh_target (flag reversed), or
      * no candidate mutation actually lowers the objective, or
      * max_steps reached.

    With exclude_cdr=True, mutations inside IMGT CDRs (number_fv / IMGT_CDR) are
    forbidden — framework-only steering.

    Returns:
        (final_seq, applied_mutations, final_scores, final_flag_probs)
    """
    current_seq = seq
    applied = []
    # Fixed CDR mask from the initial sequence (see suggest_mutations docstring):
    # anchoring to the native IMGT numbering avoids frame drift mid-run and the
    # ANARCI failures it causes.
    cdr_positions = _cdr_positions_no_sep(seq) if exclude_cdr else set()

    for step in range(max_steps + 1):
        mutations, scores, flag_probs = suggest_mutations(current_seq, k=k, device=device,
                                                          exclude_cdr=exclude_cdr,
                                                          cdr_positions=cdr_positions)
        current_any = 1 - np.prod([1 - flag_probs[c] for c in TAP_COLS])
        score_vec = torch.tensor([[scores[c] for c in TAP_COLS]])
        baseline_obj = _objective(score_vec).item()

        label = "Initial" if step == 0 else f"After step {step}"
        print(f"\n{label}:  P(any)={current_any:.3f}  obj={baseline_obj:.4f}  "
              + "  ".join(f"{col}={scores[col]:.2f}" for col in TAP_COLS))

        if current_any < desired_p:
            print(f"Target P(any) < {desired_p} reached.")
            break

        if psh_target is not None and scores['PSH'] <= psh_target:
            print(f"Target PSH <= {psh_target} reached (flag reversed).")
            break

        if step == max_steps:
            print(f"Reached max_steps={max_steps}.")
            break

        best = max(mutations, key=lambda m: m['actual_improvement'])
        if best['actual_improvement'] <= 0:
            print("No improving mutation found. Stopping.")
            break

        mut_str = f"{best['chain']}{best['position']} {best['original']}→{best['mutant']}"
        print(f"  → Applying {mut_str}  "
              f"(improvement={best['actual_improvement']:+.3f}  "
              f"ΔPSH={best['actual_scores']['PSH'] - scores['PSH']:+.2f}  "
              f"ΔPPC={best['actual_scores']['PPC'] - scores['PPC']:+.3f}  "
              f"ΔPNC={best['actual_scores']['PNC'] - scores['PNC']:+.3f}  "
              f"ΔSFvCSP={best['actual_scores']['SFvCSP'] - scores['SFvCSP']:+.3f})")

        current_seq = _apply_mutation(current_seq, best['chain'], best['position'], best['mutant'])
        applied.append({'step': step + 1, **best})

    return current_seq, applied, scores, flag_probs


def main():
    parser = argparse.ArgumentParser(
        description='Suggest TAP-improving single-residue mutations via gradient.')
    parser.add_argument('sequence', help='Antibody sequence as VH|VL (pipe-separated)')
    parser.add_argument('--k', type=int, default=10, help='Number of gradient candidates per step')
    parser.add_argument('--device', default=DEVICE, help='PyTorch device (cpu / cuda)')
    parser.add_argument('--desired_p', type=float, default=None,
                        help='Run multi-step optimization until P(any flag) < desired_p')
    parser.add_argument('--max_steps', type=int, default=50,
                        help='Maximum optimization steps (only used with --desired_p)')
    parser.add_argument('--psh_target', type=float, default=167.64,
                        help='Stop once hard-scored PSH <= this (real TAP upper-amber boundary). '
                             'Set to None to disable early stop.')
    parser.add_argument('--exclude_cdr', action='store_true',
                        help='Forbid mutations inside IMGT CDRs (framework-only steering)')
    args = parser.parse_args()

    print(f"Loading FlashTAP on {args.device}...")

    if args.desired_p is not None:
        psh_target = None if str(args.psh_target).lower() == "none" else args.psh_target
        final_seq, applied, scores, flag_probs = optimize_sequence(
            args.sequence, args.desired_p, args.k, args.device, args.max_steps,
            psh_target=psh_target, exclude_cdr=args.exclude_cdr)

        print(f"\n{'─' * 60}")
        print(f"Optimization complete — {len(applied)} mutation(s) applied:")
        for m in applied:
            print(f"  Step {m['step']:>2}: {m['chain']}{m['position']} {m['original']}→{m['mutant']}")

        print("\nFinal TAP scores:")
        _print_scores_and_flags(scores, flag_probs)
        print(f"\nFinal sequence:\n{final_seq}")

    else:
        mutations, scores, flag_probs = suggest_mutations(args.sequence, args.k, args.device)

        print("\nBaseline TAP scores:")
        _print_scores_and_flags(scores, flag_probs)

        print(f"\nTop {args.k} mutations ranked by P(any flag) — verified by forward pass:")
        _print_mutations_table(mutations, scores)


if __name__ == '__main__':
    main()
