"""Shared helpers for the steering algorithms (v1/v2/v3).

Common pieces: FlashTAP loading, objective, mutation plumbing, the fused
score+gradient pass, calibration, CDR masks.  Each versioned script
(`steering_v1_greedy.py`, `steering_v2_epistasis.py`,
`steering_v3_verified_lookahead.py`) defines ONLY its own search algorithm
and CLI and imports everything here.

Sequence format everywhere: ``VH|VL`` (pipe-separated, no start/end tokens).
"""

import os
from typing import Optional

import numpy as np
import torch

import flash_abb
from flash_abb.load_model import fetch_tap
from flash_abb.model.flag_calibrator import FlagCalibrator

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


def _mutation_no_sep_i(chain: str, pos_in_chain: int, seq: str) -> int:
    """Map a (chain, pos_in_chain) mutation to its no-sep token index (VH block then VL)."""
    vh_len = len(seq.split('|')[0])
    return (pos_in_chain - 1) if chain == 'H' else vh_len + (pos_in_chain - 1)


def _run_tap(encoder, head, seqs, device):
    """Batched FlashTAP forward pass; returns (batch, 4) score tensor."""
    alphabet = encoder.alphabet
    if getattr(encoder, "_fast_tokens", False):
        from flashtap_fast import fast_tokens
        tokens = fast_tokens(alphabet, seqs).to(device)
    else:
        tokens = alphabet(seqs, pad=True, w_extra_tkns=False).to(device)
    pad_mask = tokens.eq(alphabet.pad_token)
    sep_mask_bool = tokens != alphabet.sep_token
    pad_mask_no_sep = pad_mask[sep_mask_bool].view(len(seqs), tokens.shape[1] - 1)
    residue_mask = ~pad_mask_no_sep
    with torch.no_grad():
        compiled = getattr(encoder, "_tap_compiled", None)
        if compiled is not None:
            return _forward_compiled(encoder, compiled, seqs, tokens, residue_mask)
        emb = encoder(seqs, tokens, pad_mask, return_emb=True)
        return head(emb, residue_mask)  # (batch, 4)


def enable_compiled_scoring(encoder, head, dynamic=True):
    """Score through torch.compile'd copies of FlashTAP's three submodules.

    The compiled modules wrap the same parameters, so weights are shared. Only
    `_run_tap` (no-grad scoring) uses them; `_gradient_improvement` still runs the
    eager modules with its hooks, so GRCR's gradient ranking is untouched.
    Measured on an Ada RTX 6000: 2.04 -> 1.14 ms/seq, scores within 7e-4 PSH units
    of eager FP32 (flag calls identical on 1800 mutants).
    """
    encoder._tap_compiled = {
        "folder": torch.compile(encoder.folder.flabb.model, dynamic=dynamic),
        "ipa": torch.compile(encoder.encoder, dynamic=dynamic),
        "head": torch.compile(head, dynamic=dynamic),
    }


def _forward_compiled(encoder, compiled, seqs, tokens, residue_mask):
    """BERTCoords.forward(return_emb=True) + TAPHead, through the compiled submodules.

    Mirrors flash_abb 0.0.4's `pretrained.__call__` and `BERTCoords.forward` line for
    line; only the module calls differ.
    """
    if getattr(encoder, "_fast_tokens", False):
        from flashtap_fast import fast_featurize as featurize
    else:
        from flash_abb.model.flash_abb import featurize
    feats = featurize(seqs, encoder.folder.device)
    pred = compiled["folder"]({"single": feats["single"]}, feats["aatype"], feats["res_idx"],
                              feats["mask"])
    coords = pred["positions"][-1, ..., :4, :] / 10
    sep_mask = tokens != encoder.alphabet.sep_token
    src = tokens[sep_mask].view(tokens.shape[0], tokens.shape[1] - 1)
    src_emb, _rigids, _attn = compiled["ipa"](src, coords=coords, return_attn_weights=False)
    return compiled["head"](encoder.norm(src_emb), residue_mask)


def _gradient_improvement(encoder, head, seq: str, objective_fn, device: str,
                          return_scores: bool = False) -> dict:
    """One backward pass → vectorised (L-1, V) point-mutation improvement matrix.

    Adds a trainable offset to the token embeddings, backprops the objective through
    the frozen FlashTAP, and forms improvement[pos, m] = -(g.W[m] - g.W[orig]) with a
    single matmul.  Also captures the folder's fold coordinates (the gradient pass
    already runs the structure module, so the CA coords for a spatial filter are free).

    With return_scores=True the hard scores come from the same forward (frozen
    weights, zero offset ⇒ identical to a no_grad forward) — fusing the score and
    gradient calls is what lets v3 pay 2 forward calls per round instead of 3.

    Returns:
        dict with: improvement (L-1, V) tensor, tok_no_sep (L-1,) cpu, sep_pos (int),
        alphabet, ca (L-1, 3) cpu numpy (CA coords of the fold) or None,
        scores (1, 4) tensor or None (only with return_scores=True).
    """
    alphabet = encoder.alphabet
    tokens = alphabet([seq], pad=True, w_extra_tkns=False).to(device)  # (1, L)
    pad_mask = tokens.eq(alphabet.pad_token)
    sep_pos = (tokens[0] == alphabet.sep_token).nonzero(as_tuple=True)[0].item()
    sep_mask_bool = tokens != alphabet.sep_token
    src_no_sep = tokens[sep_mask_bool].view(1, tokens.shape[1] - 1)
    pad_mask_no_sep = pad_mask[sep_mask_bool].view(1, tokens.shape[1] - 1)
    residue_mask = ~pad_mask_no_sep

    embed_layer = encoder.encoder.embed_tokens
    embed_dim = embed_layer.weight.shape[1]
    seq_len_no_sep = tokens.shape[1] - 1

    offset = torch.zeros(1, seq_len_no_sep, embed_dim, device=device, requires_grad=True)

    def _add_offset(module, inp, out):
        return out + offset

    ca_ref = {"arr": None}

    def _capture_fold(module, inp, out):
        # out["positions"] is (n_layers, batch, L-1, n_atom, 3) Angstroms; params frozen so
        # the forward and backward calls both produce the same coordinates.
        pos = out["positions"].detach().float().cpu().numpy()
        ca_ref["arr"] = pos[-1, 0, :, 1, :]  # last layer, batch 0, CA (atom index 1)

    handle_off = embed_layer.register_forward_hook(_add_offset)
    handle_fold = encoder.folder.flabb.model.register_forward_hook(_capture_fold)
    try:
        with torch.enable_grad():
            emb = encoder([seq], tokens, pad_mask, return_emb=True)
            scores = head(emb, residue_mask)
            objective_fn(scores).backward()
    finally:
        handle_off.remove()
        handle_fold.remove()

    assert offset.grad is not None, "Gradient did not flow back to offset."

    grads = offset.grad[0].detach()   # (L-1, 128)
    W = embed_layer.weight.detach()   # (vocab_size, 128)
    tok_no_sep = src_no_sep[0].cpu()  # (L-1,)

    raw = grads @ W.T                                        # (L-1, V)
    orig_score = (grads * W[tok_no_sep]).sum(-1, keepdim=True)  # (L-1, 1)
    improvement = orig_score - raw                           # (L-1, V)
    non_aa = torch.tensor([t not in AA_TOKEN_IDS for t in range(W.shape[0])],
                          device=device, dtype=torch.bool)
    improvement[:, non_aa] = -torch.inf
    improvement[torch.arange(seq_len_no_sep, device=device), tok_no_sep] = -torch.inf
    pos_orig_non_aa = torch.tensor([t not in AA_TOKEN_IDS for t in tok_no_sep.tolist()],
                                   device=device, dtype=torch.bool)
    improvement[pos_orig_non_aa, :] = -torch.inf

    return {"improvement": improvement, "tok_no_sep": tok_no_sep, "sep_pos": sep_pos,
            "alphabet": alphabet, "ca": ca_ref["arr"],
            "scores": scores.detach() if return_scores else None}


def _default_chunk_size(device: str) -> int:
    """Device-appropriate batch size for a scoring call (throughput, not correctness).

    Measured on the production 6-core CPU allocation (2026-10-23): a single 600-sequence
    batch runs at ~178 ms/seq, a 600-sequence scan split into chunks of 8-16 runs at
    ~110-140 ms/seq (cache/memory-bandwidth saturation at large batch, not per-call
    overhead -- chunk=1 is worse again, ~227 ms/seq). An Ada RTX 6000 GPU shows the
    opposite shape: ~1.6-2.0 ms/seq flat from batch 50 to 600, so it keeps one batch.
    """
    return 16 if device == "cpu" else 2048


def _run_tap_chunked(encoder, head, seqs, device, chunk: Optional[int] = None):
    """Chunked `_run_tap`: identical scores, split into device-appropriate batches
    purely for CPU/GPU throughput. Same (batch, 4) tensor contract as `_run_tap`."""
    if chunk is None:
        chunk = _default_chunk_size(device)
    if len(seqs) <= chunk:
        return _run_tap(encoder, head, seqs, device)
    return torch.cat([_run_tap(encoder, head, seqs[i:i + chunk], device)
                      for i in range(0, len(seqs), chunk)], 0)


def _cdr_positions_no_sep(seq: str) -> set:
    """Set of no-sep indices (heavy 0..nH-1, then light) that fall inside IMGT CDRs."""
    from developable_design.data.numbering import cdr_mask_from_numbering, number_fv
    vh, vl = seq.split('|')
    num = number_fv(vh, vl)
    heavy = set(i for i, m in enumerate(cdr_mask_from_numbering(num, 'heavy')) if m)
    light = set(len(vh) + i for i, m in enumerate(cdr_mask_from_numbering(num, 'light')) if m)
    return heavy | light


def _apply_batch(seq: str, muts: list) -> str:
    """Apply a list of (chain, pos_in_chain, mutant_aa) mutations to seq."""
    for chain, pos, aa in muts:
        seq = _apply_mutation(seq, chain, pos, aa)
    return seq


def _mut_str(m: dict) -> str:
    return f"{m['chain']}{m['position']} {m['original']}→{m['mutant']}"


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


def load_model_pair(device: str = DEVICE):
    """Fetch + freeze FlashTAP (first fetch in a process is deterministic;
    a second fetch in the same process is NOT — see reproducibility note)."""
    encoder, head = fetch_tap(device=device)
    encoder.eval()
    head.eval()
    encoder.requires_grad_(False)
    head.requires_grad_(False)
    return encoder, head
