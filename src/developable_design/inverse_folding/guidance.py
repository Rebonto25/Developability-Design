"""Developability-steered sequence optimisation on a fixed backbone.

Two tiers:
  - **Heuristic logit optimisation** (original ``developability_guided_sample``): takes ONE FAMPNN
    forward pass, does gradient descent on the detached logit tensor. Kept for backwards compatibility.
  - **In-sampler classifier guidance** (``guided_fampnn_sample``): injects ∇developability into each
    denoising step of FAMPNN's MAR sampler. This is the CORRECT method (Dhariwal & Nichol style).

Final sequences must always be hard-scored through the ordinary FlashTAP API.
"""
from __future__ import annotations

import os
from functools import partial
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from developable_design.flashtap.losses import developability_loss
from .fampnn_adapter import FAMPNNAdapter, relax_logits, remap_to_abtokenizer


# ======================================================================
#  Utils
# ======================================================================

def _kl_to_prior(logits: torch.Tensor, native_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """KL[q_τ(·|logits) ‖ p_IF(·|native_logits)], averaged over positions and batch."""
    log_q = F.log_softmax(logits / temperature, dim=-1)
    log_p = F.log_softmax(native_logits, dim=-1)
    return (log_q.exp() * (log_q - log_p)).sum(-1).mean()


def _extract_backbone_coords(
    coords: torch.Tensor,
    chain_encoding: torch.Tensor,
    seq_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract backbone N,CA,C,O from atom37 coords, ordered VH then VL (no sep).

    Parameters
    ----------
    coords : (B, N, 37, 3) atom37 from FAMPNN.
    chain_encoding : (B, N) — 0 = VH, 1 = VL.
    seq_mask : (B, N) — 1 for real, 0 for pad.

    Returns
    -------
    bb : (B, L_noSEP, 4, 3) N,CA,C,O in VH|VL order (no separator).
    """
    bb_atoms = coords[..., [0, 1, 2, 4], :]  # (B, N, 4, 3)
    B, N, _4, _3 = bb_atoms.shape
    device = coords.device

    # Get per-sample order — reorder so chain 0 (VH) comes before chain 1 (VL)
    out = []
    for b in range(B):
        mask = seq_mask[b].bool()
        ch = chain_encoding[b, mask]  # chain per position
        vh_idx = (ch == 0).nonzero(as_tuple=True)[0]
        vl_idx = (ch == 1).nonzero(as_tuple=True)[0]
        order = torch.cat([vh_idx, vl_idx])
        out.append(bb_atoms[b, mask][order])
    return torch.stack(out, dim=0)


def _build_soft_26_from_mar_state(
    seq_logits: torch.Tensor,
    aatype_t: torch.Tensor,
    unmasked_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Build a (B, N, 26) soft sequence from the current MAR state for FlashTAP scoring.

    For positions already decoded (seq_mlm_mask=1): hard one-hot of the committed AA.
    For positions still masked: softmax(seq_logits) over the 20 standard AA channels.

    The gradient only flows through masked positions, which is correct — already-committed
    positions contribute to developability context but aren't further optimised.
    """
    aa_logits = seq_logits[..., :20]                      # (B, N, 20) — exclude X
    probs = F.softmax(aa_logits / temperature, dim=-1)     # (B, N, 20)

    # Hard one-hot for unmasked positions only
    aatype_clamped = aatype_t.clamp(0, 19)
    hard = F.one_hot(aatype_clamped, num_classes=20).float()  # (B, N, 20)

    # Blend
    m = unmasked_mask.unsqueeze(-1).float()                # (B, N, 1)
    blended = (1 - m) * probs + m * hard                   # (B, N, 20)

    return remap_to_abtokenizer(blended)                   # (B, N, 26)


# ======================================================================
#  Original heuristic logit-optimisation guidance (backwards compat)
# ======================================================================

def developability_guided_sample(
    adapter: FAMPNNAdapter,
    coords: torch.Tensor,
    residue_index: torch.Tensor,
    chain_encoding: torch.Tensor,
    seq_mask: torch.Tensor,
    ref_seqs: list,
    targets: dict,
    strength: float = 1.0,
    steps: int = 3,
    temperature: float = 1.0,
    kl_weight: float = 1.0,
    design_mask: Optional[torch.Tensor] = None,
    n_samples: int = 4,
    max_logit_step: float = 0.5,
    anneal: bool = True,
    loss_temperature: float = 5.0,
    backbone_coords: Optional[torch.Tensor] = None,
    missing_atom_mask: Optional[torch.Tensor] = None,
    fv_mask: Optional[torch.Tensor] = None,
    fv_index: Optional[torch.Tensor] = None,
    aatype: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Heuristic relaxed-logit optimisation (backwards compatible). One forward, then GD.

    Parameters
    ----------
    fv_mask : (B, N) bool or None
        Mask selecting Fv positions (VH+VL) for developability scoring.
        When the model processes a full PDB (antigen + antibody), this selects
        only the antibody positions that align to ``ref_seqs`` and ``backbone_coords``.
        The logits for non-Fv positions are not scored but their gradient still flows
        through the shared encoder (they contribute context).
    """
    import fampnn.data.residue_constants as rc

    B, N = coords.shape[:2]
    device = coords.device

    if missing_atom_mask is None:
        missing_atom_mask = torch.zeros(B, N, 37, device=device)

    with torch.no_grad():
        raw_logits, _ = adapter.model.denoiser.seq_design_module(
            coords,
            torch.full((B, N), rc.restype_order_with_x["X"], device=device, dtype=torch.long)
            * seq_mask.long(),
            seq_mask,
            torch.ones(B, N, 37, device=device) * seq_mask.unsqueeze(-1),
            residue_index,
            chain_encoding,
        )
    # raw_logits is (B, N, 21) — slice to 20 AA channels, exclude X
    native_logits = raw_logits[..., :20].detach()  # (B, N, 20)

    logits = native_logits.clone().requires_grad_(True)

    # Explicit heavy-then-light order (see guided_fampnn_sample); derive from fv_mask if not given.
    if fv_index is None and fv_mask is not None:
        fv_index = fv_mask[0].nonzero(as_tuple=True)[0]

    for step in range(steps):
        tau = temperature * (1.0 - 0.5 * step / max(steps - 1, 1)) if anneal else temperature

        risk = logits.new_zeros(())
        for _ in range(max(n_samples, 1)):
            logits_for_score = logits[:, fv_index] if fv_index is not None else logits
            soft_20 = relax_logits(logits_for_score, mode="gumbel_softmax", temperature=tau, hard=True)
            soft_26 = remap_to_abtokenizer(soft_20)
            if backbone_coords is not None:
                s = adapter.flashtap.score_soft_on_backbone(soft_26, ref_seqs, backbone_coords)
            else:
                s = adapter.flashtap.score_soft(soft_26, ref_seqs)
            risk = risk + developability_loss(s, targets=targets, temperature=loss_temperature)
        risk = risk / max(n_samples, 1)

        loss = risk + kl_weight * _kl_to_prior(logits, native_logits, tau)
        grad = torch.autograd.grad(loss, logits, retain_graph=False)[0]

        with torch.no_grad():
            update = strength * grad
            update = update.clamp(-max_logit_step, max_logit_step)
            if fv_mask is not None:
                update = update * fv_mask.unsqueeze(-1).to(update.dtype)
            if design_mask is not None:
                update = update * design_mask.unsqueeze(-1).to(update.dtype)
            logits = (logits - update).detach().requires_grad_(True)

    result = logits.argmax(dim=-1)
    # Force CDR positions to native aatype (design_mask: True=framework, False=CDR)
    if design_mask is not None and aatype is not None:
        result = torch.where(design_mask, result, aatype)
    return result


# ======================================================================
#  Tier 1: In-sampler classifier guidance
# ======================================================================

def guided_fampnn_sample(
    model,
    flashtap,
    coords: torch.Tensor,
    aatype: torch.Tensor,
    seq_mask: torch.Tensor,
    missing_atom_mask: torch.Tensor,
    residue_index: torch.Tensor,
    chain_encoding: torch.Tensor,
    ref_seqs: Sequence[str],
    targets: Dict[str, float],
    timesteps: torch.Tensor,
    temperature: float = 0.1,
    seq_only: bool = False,
    repack_last: bool = False,
    guidance_strength: float = 0.0,
    guidance_start_step: int = 70,
    guidance_end_step: Optional[int] = None,
    guidance_interval: int = 1,
    guidance_mode: str = "gradient",
    value_k: int = 8,
    value_lambda: float = 1.0,
    gradient_normalize: str = "none",
    guided_temperature: Optional[float] = None,
    strength_ramp: str = "none",
    capture_margin_stats: bool = False,
    per_metric_weights: Optional[Dict[str, float]] = None,
    scd_inputs: Optional[Dict] = None,
    aatype_override_mask: Optional[torch.Tensor] = None,
    scn_override_mask: Optional[torch.Tensor] = None,
    backbone_coords: Optional[torch.Tensor] = None,
    fv_mask: Optional[torch.Tensor] = None,
    fv_index: Optional[torch.Tensor] = None,
    loss_temperature: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """Sample sequences from FAMPNN with in-sampler classifier guidance.

    Replicates ``SeqDenoiser.sample()`` but injects the developability gradient into
    ``seq_logits`` at each denoising step **before** sampling the amino-acid identities
    for newly-unmasked residues.

    Parameters
    ----------
    model : SeqDenoiser
        Loaded FAMPNN model (eval mode).
    flashtap : FlashTAP
        Loaded FlashTAP wrapper.
    backbone_coords : (B, L_noSEP, 4, 3) or None
        When provided, developability is scored against the REAL input backbone
        via ``score_soft_on_backbone`` (avoids re-folding each step).
        Must be in VH|VL order with no separator.
    guidance_strength : float
        Scale factor for the developability gradient (>0 activates guidance).
    guidance_start_step : int
        First denoising step at which to apply guidance (default 70 = last 30 steps
        of 100). Early steps unmask framework positions; later steps unmask CDRs.
    guidance_end_step : int or None
        Last denoising step (exclusive) at which to apply guidance. None = run to the end
        of the chain (old behaviour). Together with start_step this exposes the
        limited-interval window of Kynkäänniemi et al. (NeurIPS'24): guidance helps in a
        middle window and hurts at the extremes.
    guidance_mode : {"gradient", "value"}
        "gradient" = classifier guidance (backprop FlashTAP risk into logits; can saturate via
        argmax quantization). "value" = derivative-free SVDD selection: draw ``value_k``
        candidate sequences per guided step and resample one by ``exp(-risk/value_lambda)``.
    value_k, value_lambda : int, float
        Value-mode candidate count and Boltzmann temperature (lower lambda = greedier).
    gradient_normalize : {"none", "rms"}
        Diagnostic-only reparameterisation of the *applied* gradient (does NOT change the loss).
        "rms" = per-position L2 normalisation across the AA dimension ``g_i / (||g_i||_2 + 1e-6)``,
        then subtract the per-position AA-mean component (softmax is invariant to constant logit
        shifts, so that component can never affect sampling). This changes the effective step size
        per position and breaks the argmax-quantization staircase where the raw developability
        gradient is concentrated on a handful of (position, AA) entries.
    guided_temperature : float or None
        When set, ONLY the guided-step resampling multinomial (see the ``do_guide`` branches) uses
        this temperature; every other decoding step keeps decoding at ``temperature``. None = old
        behaviour (guided steps use the base temperature).
    strength_ramp : {"none", "up"}
        "up" linearly ramps the EFFECTIVE guidance strength from 0.25x to 1.0x of
        ``guidance_strength`` across the guided window [start, end): weaker early, stronger late.
        Only meaningful in gradient mode (value mode never reads the strength).
    capture_margin_stats : bool
        Record per-guided-step statistics for the argmax-quantization diagnostic: pre-perturbation
        logits, the applied gradient and the sampled AA at each Fv position still masked when the
        guided step fires. Collected into ``aux["guidance_stats"]`` (list of per-step dicts).
        Backward compatible (off by default).
    per_metric_weights : dict or None
        Per-metric multiplier on the developability loss (keys PSH/PPC/PNC/SFvCSP). E.g.
        ``{"PSH": 5.0}`` makes the PSH term dominate the guidance gradient. Default None = all 1.0.
    guidance_interval : int
        Apply guidance every N steps (default 1 = every step). Set to 5-10 to
        reduce compute; only affects steps where guidance is active.

    Returns
    -------
    x_denoised, aatype_denoised, aatype_logits, aux
        Same as ``SeqDenoiser.sample()`` but ``aatype_denoised`` was sampled from
        developability-perturbed logits. With ``capture_margin_stats=True``, ``aux`` additionally
        carries ``guidance_stats``: one dict per guided step with keys ``step`` (int), ``pos``
        (global indices of the Fv positions still masked at that step), ``logits`` (pre-
        perturbation logits (M, 21) at those positions), ``grad`` (the applied gradient (M, 21))
        and ``sampled`` (the sampled AA index (M,)).
    """
    import fampnn.data.residue_constants as rc
    import fampnn.sampling_utils as sampling_utils
    from fampnn.data.data import get_rc_tensor
    from einops import rearrange

    device = coords.device
    B, N = coords.shape[:2]

    if scd_inputs is None:
        scd_inputs = {}

    if aatype_override_mask is None:
        aatype_override_mask = torch.zeros((B, N), device=device, dtype=torch.long)
    if scn_override_mask is None:
        scn_override_mask = torch.zeros((B, N), device=device, dtype=torch.long)

    # --- Initialisation (same as SeqDenoiser.sample) ---
    S = timesteps.shape[1] - 1

    x0 = coords.clone()
    x0[:, :, rc.non_bb_idxs, :] = x0[:, :, rc.non_bb_idxs, :] * scn_override_mask[:, :, None, None]

    aatype_noised = torch.full_like(residue_index, fill_value=rc.restype_order_with_x["X"]) * seq_mask.long()
    aatype_noised = torch.where(aatype_override_mask == 1, aatype, aatype_noised)

    scd_inputs["aatype_override"] = aatype_noised
    scd_inputs["aatype_override_mask"] = aatype_override_mask

    aux_inputs = {"scd": scd_inputs}

    seq_mlm_mask = torch.zeros_like(seq_mask).float() + aatype_override_mask
    scn_mlm_mask = torch.zeros_like(seq_mask).float() + scn_override_mask
    aatype_decoding_order = sampling_utils.get_decoding_order(seq_mask=seq_mask)
    aux_inputs["lengths"] = seq_mask.sum(dim=-1)
    aux_inputs["temperature"] = temperature

    mask_update_fn = partial(sampling_utils.update_mlm_mask, aatype_decoding_order=aatype_decoding_order)

    denoiser_fn = partial(
        model.denoiser,
        residue_index=residue_index,
        seq_mask=seq_mask,
        missing_atom_mask=missing_atom_mask,
        chain_encoding=chain_encoding,
        aux_inputs=aux_inputs,
        is_sampling=True,
    )

    xt = x0
    aatype_t = aatype_noised
    seq_probs_t = torch.zeros((B, N, len(rc.restypes_with_x)), device=device)
    psce_t = torch.zeros((B, N, len(rc.non_bb_idxs)), device=device)

    num_partial = seq_mlm_mask.sum(dim=-1).long()
    timesteps_K = torch.ceil(
        timesteps * (aux_inputs["lengths"][:, None] - num_partial[:, None])
    ).long()
    timesteps_K += num_partial[:, None]

    traj_xt, traj_aatype_t, traj_psce_t = [], [], []
    traj_aatype_pred, traj_seq_logits = [], []

    # Explicit heavy-then-light order for Fv scoring. Boolean-mask indexing follows global position
    # order (light-first for some PDBs, e.g. 4FQQ), which misaligns soft_onehot vs backbone_coords.
    # Prefer fv_index; derive it from fv_mask only as a fallback (assumes heavy precedes light).
    if fv_index is None and fv_mask is not None:
        fv_index = fv_mask[0].nonzero(as_tuple=True)[0]

    # Limited-interval guidance (Kynkäänniemi et al., NeurIPS'24): guidance is harmful at high noise
    # and unnecessary at low noise, so restrict it to a window [start, end). Default end = S keeps the
    # old "start -> end of chain" behaviour (backward compatible). Value mode is derivative-free and
    # needs no gradient graph, so it activates on value_k>0 regardless of guidance_strength.
    end_step = guidance_end_step if guidance_end_step is not None else S
    if guidance_mode == "value":
        active = value_k > 0
    else:
        active = guidance_strength > 0
    do_guide = lambda step: active and guidance_start_step <= step < end_step and step % guidance_interval == 0

    # Guided-step resampling temperature. ``guided_temperature`` overrides ONLY the multinomial at
    # guided steps (both modes); all other decoding keeps aux_inputs["temperature"].
    tau_guided = aux_inputs.get("temperature", 1.0) if guided_temperature is None else guided_temperature
    margin_stats: list = []  # per-guided-step records when capture_margin_stats=True

    for i in range(S):
        K_next = timesteps_K[:, i + 1]

        # --- Denoiser forward (always no_grad to avoid OOM; denoiser graph is huge) ---
        with torch.no_grad():
            x1_pred, aatype_pred, aux_preds = denoiser_fn(
                xt, aatype_t, scn_mlm_mask=scn_mlm_mask
            )

        # --- Classifier guidance (gradient mode): perturb seq_logits toward developability ---
        if do_guide(i) and guidance_mode == "gradient":
            # Detach from denoiser graph and re-enable grad for FlashTAP scoring only
            seq_logits = aux_preds["seq_logits"].detach().requires_grad_(True)  # (B, N, 21)

            # Select only Fv positions for scoring, in explicit heavy-then-light order.
            if fv_index is not None:
                fv_logits = seq_logits[:, fv_index]         # (B, nFv, 21)
                fv_aatype_t = aatype_t[:, fv_index]         # (B, nFv)
                fv_unmasked = seq_mlm_mask[:, fv_index]     # (B, nFv)
            else:
                fv_logits = seq_logits
                fv_aatype_t = aatype_t
                fv_unmasked = seq_mlm_mask

            # Build soft sequence from Fv positions only
            soft_26 = _build_soft_26_from_mar_state(
                fv_logits, fv_aatype_t, fv_unmasked, temperature
            )

            # Score developability on the real backbone
            if backbone_coords is not None:
                scores = flashtap.score_soft_on_backbone(soft_26, ref_seqs, backbone_coords)
            else:
                scores = flashtap.score_soft(soft_26, ref_seqs)

            loss = developability_loss(scores, targets=targets, reduction="sum",
                                       per_metric_weights=per_metric_weights,
                                       temperature=loss_temperature)
            if os.environ.get("PSH_DEBUG"):
                print(f"    [guidance step {i}] loss={loss.item():.4f} "
                      f"pmw={per_metric_weights if per_metric_weights else 'None'}", flush=True)

            # Gradient on Fv logits only, but we need to scatter back to full logits
            grad_fv = torch.autograd.grad(
                loss, fv_logits, retain_graph=False, only_inputs=True
            )[0]

            # Scatter gradient back to full seq_logits (non-Fv positions get 0)
            with torch.no_grad():
                if gradient_normalize == "rms":
                    # Per-position L2 normalisation across the AA dimension, then drop the
                    # per-position AA mean (a constant logit shift that softmax ignores). This
                    # rescales each position's effective step size — the diagnostic that breaks
                    # the argmax-quantization staircase (raw gradient is concentrated on few
                    # (position, AA) entries, so strength only crosses flip thresholds).
                    gnorm = grad_fv.norm(dim=-1, keepdim=True)
                    grad_fv = grad_fv / (gnorm + 1e-6)
                    grad_fv = grad_fv - grad_fv.mean(dim=-1, keepdim=True)

                grad = torch.zeros_like(seq_logits)
                if fv_index is not None:
                    grad[:, fv_index] = grad_fv
                else:
                    grad = grad_fv

                if os.environ.get("PSH_DEBUG"):
                    print(f"    [guidance step {i}] grad_norm={grad.norm().item():.4e} "
                          f"unmasked_fv={(seq_mlm_mask[:, fv_index] if fv_index is not None else seq_mlm_mask).sum().item()}/"
                          f"{(seq_mlm_mask[:, fv_index] if fv_index is not None else seq_mlm_mask).numel()}", flush=True)

                # Strength ramp ("up"): effective strength linearly rises 0.25x -> 1.0x across the
                # guided window [start, end): weaker early (positions still flippy), stronger late.
                eff_strength = guidance_strength
                if strength_ramp == "up":
                    span = max(end_step - guidance_start_step, 1)
                    frac = (i - guidance_start_step) / span
                    eff_strength = guidance_strength * (0.25 + 0.75 * frac)

                # Snapshot pre-perturbation logits at masked Fv positions for the margin diagnostic.
                if capture_margin_stats:
                    pre_logits = seq_logits.detach()
                    masked_fv = (seq_mlm_mask[:, fv_index] == 0) if fv_index is not None else (seq_mlm_mask == 0)
                    ids = masked_fv.nonzero(as_tuple=False)          # (M, 2): [batch, local-Fv idx]
                    b_idx, j_idx = ids[:, 0], ids[:, 1]
                    n_off = seq_logits.shape[1]
                    margin_stats.append({
                        "step": i,
                        "pos": (fv_index[j_idx] + b_idx * n_off).detach().clone(),
                        "logits": pre_logits[:, fv_index][masked_fv].clone(),
                        "grad": grad[:, fv_index][masked_fv].clone(),
                        "sampled": None,
                    })

                # `developability_loss` is RISK (>=0, higher == worse). Reducing risk means
                # stepping DOWN its gradient: seq_logits <- seq_logits - strength * grad.
                # (The heuristic path `developability_guided_sample` uses the same `- update`
                # convention.) An earlier `+` here inverted the guidance, driving 3/4 TAP
                # metrics toward *worse* developability on GPU — see docs/VALIDATION.md.
                seq_logits = seq_logits - eff_strength * grad

            # Re-sample aatype_pred from perturbed logits
            seq_logits_masked = seq_logits.clone()
            seq_logits_masked[..., rc.restype_order_with_x["X"]] = -1e9

            tau = tau_guided
            if tau == 0.0:
                aatype_pred = seq_logits_masked.argmax(dim=-1)
                scaled_seq_probs = F.softmax(seq_logits_masked, dim=-1)
            else:
                scaled_logits = seq_logits_masked / tau
                scaled_seq_probs = F.softmax(scaled_logits, dim=-1)
                aatype_pred = torch.multinomial(
                    scaled_seq_probs.view(B * N, -1), num_samples=1
                ).view(B, N)

            if capture_margin_stats:
                margin_stats[-1]["sampled"] = aatype_pred[:, fv_index][masked_fv].clone()

            # Update aux_preds for the unmasking step below
            aux_preds["seq_logits"] = seq_logits
            aux_preds["seq_probs"] = F.softmax(seq_logits_masked, dim=-1)

        # --- Value-based guidance (SVDD, derivative-free; Li/Uehara et al., Yang et al.) ---
        #     Draw K candidate clean-sequence predictions from the model's (unperturbed) logits,
        #     hard-score each with FlashTAP, and resample ONE by exp(-risk/lambda). No gradient
        #     flows through the discrete choice, so this is immune to the argmax-quantization
        #     saturation that limits gradient guidance.
        elif do_guide(i) and guidance_mode == "value":
            assert B == 1, "value guidance mode currently supports batch size 1"
            seq_logits = aux_preds["seq_logits"]
            seq_logits_masked = seq_logits.clone()
            seq_logits_masked[..., rc.restype_order_with_x["X"]] = -1e9
            tau = max(tau_guided, 1e-6)
            probs = F.softmax(seq_logits_masked / tau, dim=-1)          # (B, N, 21)

            r20 = "ARNDCQEGHILKMFPSTWYV"
            n_h_val = len(ref_seqs[0][0])                               # VH length (heavy-then-light)
            cand_preds, cand_risks = [], []
            with torch.no_grad():
                for _k in range(value_k):
                    cand = torch.multinomial(probs.view(B * N, -1), num_samples=1).view(B, N)
                    fv_aa = cand[0][fv_index] if fv_index is not None else cand[0]
                    seq = "".join(r20[a] for a in fv_aa.tolist() if a < 20)
                    sc = flashtap.score([(seq[:n_h_val], seq[n_h_val:])], batch_size=1).tensor[0]
                    risk = developability_loss(sc.unsqueeze(0), targets=targets, reduction="none",
                                               per_metric_weights=per_metric_weights)[0]
                    cand_preds.append(cand)
                    cand_risks.append(risk)
                risks = torch.stack(cand_risks)                        # (K,)
                weights = F.softmax(-risks / max(value_lambda, 1e-6), dim=0)
                sel = torch.multinomial(weights, num_samples=1).item()
            aatype_pred = cand_preds[sel]
            aux_preds["seq_probs"] = probs                             # logits themselves unchanged

        # --- Update masks ---
        seq_mlm_mask_prev = seq_mlm_mask.clone()
        scn_mlm_mask_prev = scn_mlm_mask.clone()
        seq_mlm_mask = mask_update_fn(seq_mlm_mask, K=K_next)
        scn_mlm_mask = seq_mlm_mask.clone() if not seq_only else scn_override_mask

        # --- Unmask ---
        aatype_t = sampling_utils.unmask(aatype_t, aatype_pred, seq_mlm_mask_prev, seq_mlm_mask)
        xt = sampling_utils.unmask(xt, x1_pred, scn_mlm_mask_prev, scn_mlm_mask)
        seq_probs_t = sampling_utils.unmask(
            seq_probs_t, aux_preds["seq_probs"], seq_mlm_mask_prev, seq_mlm_mask
        )
        psce_t = sampling_utils.unmask(
            psce_t, aux_preds["scn_diffusion_aux"]["psce"], scn_mlm_mask_prev, scn_mlm_mask
        )

        # --- Sidechain confidence re-masking ---
        if (scd_inputs.get("psce_threshold") is not None) and (i != S - 1):
            atom_mask_scn = get_rc_tensor(rc.STANDARD_ATOM_MASK_WITH_X, aatype_t)[..., rc.non_bb_idxs]
            psce_t_per_res = (psce_t * atom_mask_scn).sum(dim=-1) / atom_mask_scn.sum(dim=-1).clamp(min=1)
            scn_mlm_mask = scn_mlm_mask * (psce_t_per_res <= scd_inputs["psce_threshold"]).float()
            xt[..., rc.non_bb_idxs, :] = (
                xt[..., rc.non_bb_idxs, :] * rearrange(scn_mlm_mask, "b n -> b n 1 1").float()
            )
            psce_t = psce_t * rearrange(scn_mlm_mask, "b n -> b n 1")

        # --- Save trajectory ---
        traj_xt.append(xt.cpu())
        traj_aatype_t.append(aatype_t.cpu())
        traj_psce_t.append(psce_t.cpu())
        traj_aatype_pred.append(aatype_pred.cpu())
        traj_seq_logits.append(aux_preds["seq_logits"].cpu())

    # --- Optional repack ---
    if repack_last:
        xt, _, aux_preds_pack = model.sidechain_pack(
            xt, aatype_t, seq_mask, missing_atom_mask, residue_index, chain_encoding,
            scn_override_mask, seq_mlm_mask, scd_inputs,
        )
        psce_t = aux_preds_pack["psce"]
        scn_mlm_mask = seq_mlm_mask.clone()

    aux = {
        "xt_traj": torch.stack(traj_xt, dim=1),
        "aatype_t_traj": torch.stack(traj_aatype_t, dim=1),
        "aatype_pred_traj": torch.stack(traj_aatype_pred, dim=1),
        "seq_probs": seq_probs_t,
        "psce": psce_t,
        "psce_t_traj": torch.stack(traj_psce_t, dim=1),
        "seq_logits_traj": torch.stack(traj_seq_logits, dim=1),
        "seq_mask": seq_mask,
    }
    if capture_margin_stats:
        aux["guidance_stats"] = margin_stats

    return xt, aatype_t, aux_preds["seq_logits"], aux


# ======================================================================
#  Unguided baseline
# ======================================================================

def unguided_sample(
    adapter: FAMPNNAdapter,
    coords: torch.Tensor,
    residue_index: torch.Tensor,
    chain_encoding: torch.Tensor,
    seq_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Unguided baseline (strength = 0). Run this as a PAIRED CONTROL in every batch."""
    import fampnn.data.residue_constants as rc

    B, N = coords.shape[:2]
    device = coords.device

    with torch.no_grad():
        raw_logits, _ = adapter.model.denoiser.seq_design_module(
            coords,
            torch.full((B, N), rc.restype_order_with_x["X"], device=device, dtype=torch.long)
            * seq_mask.long(),
            seq_mask,
            torch.ones(B, N, 37, device=device) * seq_mask.unsqueeze(-1),
            residue_index,
            chain_encoding,
        )
    # (B, N, 21) -> (B, N, 20) — exclude X channel
    return relax_logits(
        raw_logits[..., :20], mode="soft_onehot", temperature=temperature, hard=True
    ).argmax(dim=-1)


guided_sample_unguided = unguided_sample
