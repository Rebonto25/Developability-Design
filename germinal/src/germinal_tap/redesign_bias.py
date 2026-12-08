"""TAP bias for the AbMPNN redesign stage (re-ranking + CDR micro-refinement).

Germinal's redesign (``germinal.filters.redesign.get_abmpnn_sequences``)
samples CDR positions with AbMPNN, fixes framework + interface residues, and
returns the top candidates ranked by *AbMPNN log-likelihood only* — no
developability signal. This module adds the TAP signal after sampling, without
touching the AbMPNN worker:

1. Re-ranking: every unique candidate is scored hard-path with FlashTAP; the
   mixed score ``abmpnn_score - redesign_lambda * P(any TAP flag)`` replaces
   the raw AbMPNN score in the sort (lambda=0 == unchanged behaviour).
2. Gradient micro-refinement: for the top-``redesign_refine_k`` candidates, a
   short differentiable optimisation on the CDR rows only, minimising the same
   ``developability_loss`` against the *cofolded complex backbone* extracted
   from the trajectory PDB (fixed-backbone TAP, ``score_soft_on_backbone``).
   The refined version is kept only if it ACTUALLY reduces P(any flag) on the
   exact hard path — otherwise the original candidate survives. This is the
   honest, self-contained version of "TAP-gradient sampling bias": the MPNN
   distribution seeds the search; TAP gradients move the fixed CDR positions
   toward developable side-chains.

Caveats (documented in wrapper.py ``score_soft_on_backbone``): an external
backbone is off-distribution for FlashTAP; the acceptance gate (hard-path
improvement measured on the folded reference) protects against trusting it
blindly.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from germinal_tap.backbone import extract_fv_backbone, fv_string_from_full
from germinal_tap.config import TapConfig
from germinal_tap.head import AA_ORDER
from germinal_tap.scoring import default_tap_targets, developable_tap_targets

AA_INDEX = {a: i for i, a in enumerate(AA_ORDER)}

_REFINE_CACHE: Dict = {}


def _flashtap(cfg: TapConfig):
    """Shared FlashTAP instance (lazy; reused across calls)."""
    key = (cfg.tap_device, cfg.random_init)
    if key not in _REFINE_CACHE:
        from developable_design.flashtap import FlashTAP

        _REFINE_CACHE[key] = FlashTAP(device=cfg.tap_device, random_init=cfg.random_init)
    return _REFINE_CACHE[key]


def _cdr_rows_in_fv(
    cdr_positions: Sequence[Sequence[int]],
    vh_len: int,
    vl_len: int,
    vh_first: bool = True,
    linker_len: int = 0,
) -> np.ndarray:
    """CDR positions (design coordinates) -> bool mask over Fv soft rows.

    Fv soft rows are always VH-then-VL (the head's 'heavy|light' order),
    regardless of ``vh_first``.
    """
    L = vh_len + vl_len + linker_len
    mask = np.zeros(vh_len + vl_len, dtype=bool)
    for group in cdr_positions:
        for p in group:
            if vh_first:
                if 0 <= p < vh_len:
                    mask[p] = True
                elif p >= vh_len + linker_len:  # VL span (design coords)
                    row = p - linker_len
                    if row < vh_len + vl_len:
                        mask[row] = True
            else:
                if 0 <= p < vl_len:  # VL span first in design coords
                    mask[vh_len + p] = True
                elif p >= vl_len + linker_len:  # VH span
                    row = p - vl_len - linker_len
                    if 0 <= row < vh_len:
                        mask[row] = True
    if not mask.any():
        raise ValueError("no CDR positions mapped into the Fv — check cdr_positions layout")
    return mask


def _abmpnn_editable_positions(
    cdr_positions: Sequence[int],
    residues_to_fix: Optional[str],
    binder_chain: str = "B",
) -> Sequence[int]:
    """CDR design positions MINUS the ones AbMPNN froze.

    ``get_abmpnn_sequences`` fixes every non-CDR residue and, when
    ``mpnn_fix_interface`` is on, the interface CDR residues too -- so AbMPNN itself only ever
    edits non-interface CDR positions. Letting the FlashTAP gradient move the residues AbMPNN
    deliberately froze would overwrite the paratope, and any change in ipTM / i_pAE afterwards
    could not be attributed to developability rather than to us breaking the binding site.

    ``residues_to_fix`` is AbMPNN's own fixed-position string, e.g. ``"B12,B45,B103"``, in
    1-based PDB numbering on the binder chain; design positions are 0-based, hence the -1.
    Returns ``cdr_positions`` unchanged when the string is absent, so behaviour without the
    plumbing is the previous (all-CDR) one rather than an empty mask.
    """
    if not residues_to_fix:
        return cdr_positions
    fixed = set()
    for token in str(residues_to_fix).split(","):
        token = token.strip()
        if not token.startswith(binder_chain):
            continue                      # target-chain entries; not design coordinates
        try:
            fixed.add(int(token[len(binder_chain):]) - 1)
        except ValueError:
            continue
    return [p for p in cdr_positions if p not in fixed]


def _refine_candidate(
    flashtap,
    cfg: TapConfig,
    fv_seq: str,               # 'VH|VL' hard sequence
    backbone_coords: np.ndarray,  # (L_fv, 4, 3)
    cdr_mask: np.ndarray,         # (L_fv,) bool
    device: str,
) -> Dict:
    """Differentiable CDR refinement; returns diag + the (maybe refined) fv_seq."""
    L_fv = backbone_coords.shape[0]
    full = fv_seq.replace("|", "")
    assert len(full) == L_fv, f"{len(full)} != {L_fv}"

    # Relaxed column: logits biased toward the candidate's hard AAs (so the
    # CDR search starts AT the AbMPNN sample).
    row_to_aa = torch.tensor([AA_INDEX[a] for a in full], device=device)
    logits = torch.full((L_fv, 20), -3.0, device=device)
    logits = logits.scatter(1, row_to_aa.unsqueeze(-1), 6.0)
    logits = logits.requires_grad_(True)
    fixed = ~torch.tensor(cdr_mask, device=device)

    coords = torch.tensor(backbone_coords, device=device).unsqueeze(0)  # (1, L_fv, 4, 3)

    from developable_design.flashtap.losses import developability_loss
    from developable_design.inverse_folding.fampnn_adapter import remap_to_abtokenizer

    # Same target resolution as germinal_tap.head: an explicit tap_targets mapping wins,
    # otherwise fall back to the calibrated P(any flag) budget. developability_loss does
    # `c not in targets`, so passing None here raised TypeError and silently degraded
    # rerank_refine to plain re-ranking.
    if cfg.tap_targets:
        targets = dict(cfg.tap_targets)
    elif cfg.tap_target_p_any is not None:
        targets = dict(developable_tap_targets(cfg.tap_target_p_any))
    else:
        targets = dict(default_tap_targets())

    scores_before = flashtap.score([fv_seq])
    p_any_before = float(scores_before.any_flag_prob[0])

    best_loss = float("inf")
    best_soft = None
    grad_norms: List[float] = []
    for _ in range(cfg.redesign_refine_steps):
        soft20 = torch.softmax(logits / cfg.tap_temp, dim=-1)
        soft26 = remap_to_abtokenizer(soft20.unsqueeze(0))          # (1, L_fv, 26)
        scores = flashtap.score_soft_on_backbone(soft26, [fv_seq], coords)
        loss = developability_loss(
            scores, targets=targets, scales=flashtap.metric_scales
        )
        if float(loss) < best_loss:
            best_loss = float(loss)
            # Keep the 20-CLASS tensor. ``soft26`` lives in ABtokenizer space, but the
            # decode below indexes ``AA_ORDER`` (20 letters, FAMPNN order). Storing soft26
            # here made every candidate decode through a non-identity permutation, and
            # because FAMPNN_TO_AB maps leucine (10) -> 20, the ``aa >= 20`` guard fired on
            # essentially every candidate: 382/382 refinements silently returned unchanged.
            best_soft = soft20.detach().clone()
        loss.backward()
        with torch.no_grad():
            g = logits.grad
            g[fixed] = 0.0
            # Per-position L2 normalisation, exactly as the validated sampler does
            # (guidance.py:436, gradient_normalize="rms"). Without it the step size rides on
            # the raw gradient magnitude, and developability_loss is a sum of softplus hinges
            # whose gradient is ~0 wherever a metric is already inside green -- which is most
            # positions. 40 unnormalised steps at lr 0.1 then move the logits by almost
            # nothing, argmax returns the input sequence, and the refinement looks like a
            # no-op. Normalising makes every step a fixed-size move in the useful direction.
            if cfg.redesign_refine_normalize == "rms":
                g = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
            grad_norms.append(float(g.norm()))
            logits = (logits - cfg.redesign_refine_lr * g).clone().requires_grad_(True)

    assert best_soft is not None
    # ``best_soft`` is (L_fv, 20) in FAMPNN/AA_ORDER space -- NOT the (1, L_fv, 26)
    # ABtokenizer tensor that goes to the scorer.
    assert best_soft.shape == (L_fv, 20), (
        f"refinement decode expects 20-class logits in AA_ORDER space, got "
        f"{tuple(best_soft.shape)}; a 26-token tensor here silently corrupts every residue"
    )
    aa = best_soft.argmax(dim=-1).cpu().numpy()

    # Every key that downstream CSVs read is seeded here, so no return path can leave a
    # blank cell. A blank ``n_changed``/``p_any_after`` is what made a hard decode failure
    # look identical to "the gradient found no improvement" across all 382 candidates.
    diag = {
        "p_any_before": p_any_before,
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
        "best_loss": best_loss,
        "n_special_rows": 0,
        "n_changed": 0,
        "changed_rows": [],
        "n_changed_outside_mask": 0,
        "p_any_after": None,
        "outcome": "unset",
    }
    # ``aa`` indexes a 20-class distribution, so an out-of-range row is structurally
    # impossible. Fail loudly rather than returning "no refinement" -- the previous
    # silent early-return is exactly what hid the 26-vs-20 space bug for 382 candidates.
    assert int(aa.max(initial=0)) < 20, f"decoded residue index out of range: {aa.max()}"

    refined = "".join(AA_ORDER[a] for a in aa)
    refined_fv = f"{refined[:cfg.vh_len]}|{refined[cfg.vh_len:]}"

    # The gradient is zeroed outside ``cdr_mask``, so a change there would mean the mask
    # is not doing what the experiment claims. Record it, and refuse rather than let an
    # unattributable paratope edit through: any change in the Protenix binding metrics
    # must be traceable to the positions AbMPNN itself redesigns.
    plain_before = fv_seq.replace("|", "")
    changed = [i for i, (a_, b_) in enumerate(zip(plain_before, refined)) if a_ != b_]
    outside = [i for i in changed if not bool(cdr_mask[i])]
    diag["n_changed"] = len(changed)
    diag["changed_rows"] = changed
    diag["n_changed_outside_mask"] = len(outside)
    if outside:
        print(f"[germinal_tap] refinement changed {len(outside)} row(s) outside the CDR "
              f"mask ({outside[:8]}) — refusing this candidate", flush=True)
        diag["outcome"] = "refused_mask_violation"
        return diag, fv_seq
    scores_after = flashtap.score([refined_fv])
    p_any_after = float(scores_after.any_flag_prob[0])
    diag["p_any_after"] = p_any_after
    if not changed:
        # The gradient moved the logits but never crossed an argmax boundary.
        diag["outcome"] = "no_change"
        return diag, fv_seq
    # Keep the refined sequence only if it helps on the EXACT hard path.
    if p_any_after < p_any_before - 1e-3:
        diag["outcome"] = "kept"
        return diag, refined_fv
    diag["outcome"] = "rejected_no_improvement"
    return diag, fv_seq


def _full_length_from_fv(fv_seq: str, orig_full: str, cfg: TapConfig) -> str:
    """Re-insert the linker (and VL placement) around a refined Fv string."""
    lnk = len(orig_full) - cfg.vh_len - cfg.vl_len
    vh, vl = fv_seq.split("|")
    assert len(vh) == cfg.vh_len and len(vl) == cfg.vl_len
    linker = orig_full[cfg.vh_len : cfg.vh_len + lnk] if lnk > 0 else ""
    if cfg.vh_first:
        return vh + linker + vl
    return vl + linker + vh


def bias_abmpnn_results(
    abmpnn_sequences: List[Dict],
    run_settings: Dict,
    trajectory_pdb_af: str,
    cfg: TapConfig,
    residues_to_fix: Optional[str] = None,
) -> List[Dict]:
    """TAP re-ranking / refinement of AbMPNN candidates. Same schema as input.

    ``abmpnn_sequences`` is the unique, score-sorted list produced by
    ``get_abmpnn_sequences`` (BEFORE the ``max_mpnn_sequences`` truncation);
    the returned list preserves ``(seq, score, seqid)`` per candidate and adds
    ``tap_any_flag``, ``tap_scores`` (raw PSH PPC PNC SFvCSP) and, when
    refinement ran, ``tap_refine`` diagnostics.
    """
    vh_len, vl_len, vh_first = cfg.vh_len, cfg.vl_len, cfg.vh_first
    flashtap = _flashtap(cfg)

    scored = []
    for cand in abmpnn_sequences:
        seq = cand["seq"]
        try:
            fv_seq = fv_string_from_full(seq, vh_len, vl_len, vh_first)
            res = flashtap.score([fv_seq])
        except Exception as e:  # never let TAP kill the redesign
            print(f"[germinal_tap] TAP hard-scoring failed for a candidate: {e}")
            cand["tap_any_flag"] = 0.0
            cand["tap_scores"] = None
            scored.append((cand["score"], cand))
            continue
        p_any = float(res.any_flag_prob[0])
        cand["tap_any_flag"] = p_any
        cand["tap_scores"] = res.tensor.cpu().numpy().ravel().tolist()
        cand["_fv"] = fv_seq
        scored.append((cand["score"] - cfg.redesign_lambda * p_any, cand))

    scored.sort(key=lambda x: x[0])
    ordered = [c for _, c in scored]

    if cfg.redesign_refine_k > 0 and trajectory_pdb_af:
        try:
            coords, valid, _ = extract_fv_backbone(
                trajectory_pdb_af,
                binder_chain=run_settings.get("binder_chain", "B"),
                vh_len=vh_len,
                vl_len=vl_len,
                vh_first=vh_first,
            )
            if not valid.all():
                raise ValueError(
                    f"{int((~valid).sum())} Fv residues with missing backbone atoms "
                    f"in {trajectory_pdb_af} — refinement skipped"
                )
            cdr_pos = run_settings.get("cdr_positions", [])
            if cfg.redesign_respect_abmpnn_fixed:
                # Flatten, restrict to AbMPNN's editable set, then re-wrap as one group.
                flat = [p for group in cdr_pos for p in group] if (
                    cdr_pos and isinstance(cdr_pos[0], (list, tuple))) else list(cdr_pos)
                editable = _abmpnn_editable_positions(
                    flat, residues_to_fix, run_settings.get("binder_chain", "B"))
                print(f"[germinal_tap] gradient restricted to {len(editable)}/{len(flat)} CDR "
                      f"positions (the ones AbMPNN redesigns)", flush=True)
                cdr_pos = [editable]
            cdr_mask = _cdr_rows_in_fv(
                cdr_pos,
                vh_len, vl_len, vh_first,
                linker_len=len(ordered[0]["seq"]) - vh_len - vl_len if ordered else 0,
            )
            for cand in ordered[: cfg.redesign_refine_k]:
                if cand.get("_fv") is None:
                    continue
                try:
                    diag, kept_fv = _refine_candidate(
                        flashtap, cfg, cand["_fv"], coords.copy(), cdr_mask,
                        device=cfg.tap_device,
                    )
                    cand["tap_refine"] = diag
                    if kept_fv != cand["_fv"]:
                        cand["seq"] = _full_length_from_fv(kept_fv, cand["seq"], cfg)
                        cand["tap_refine"]["kept"] = True
                except Exception as e:
                    print(f"[germinal_tap] refinement failed for a candidate: {e}")
        except Exception as e:
            print(f"[germinal_tap] backbone extraction failed; refinement skipped: {e}")

    for cand in ordered:
        cand.pop("_fv", None)
    return ordered