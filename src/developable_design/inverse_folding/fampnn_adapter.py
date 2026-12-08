"""FAMPNN <-> FlashTAP adapter (Phase 1) — the differentiable bridge.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import time

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Vocab remap: FAMPNN (20 AAs, alphabetical) -> ABtokenizer (26 vocab)
# ---------------------------------------------------------------------------
# FAMPNN's restypes (alphabetical order, from residue_constants.py):
#   A R N D C Q E G H I L K M F P S T W Y V
#   (0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19)
#
# ABtokenizer vocab (26, from flash_abb ABtokenizer):
#   < 0  M 1  R 2  H 3  K 4  D 5  E 6  S 7  T 8  N 9  Q 10
#   C 11  G 12  P 13  A 14  V 15  I 16  F 17  Y 18  W 19  L 20
#   -(pad) 21  > 22  * 23  X 24  | 25
#
# Build a scatter-index map that takes (B, L, 20) FAMPNN probs and
# produces (B, L, 26) in ABtokenizer order.

FAMPNN_TO_AB = torch.tensor(
    [
        14,  # A -> A
        2,   # R -> R
        9,   # N -> N
        5,   # D -> D
        11,  # C -> C
        10,  # Q -> Q
        6,   # E -> E
        12,  # G -> G
        3,   # H -> H
        16,  # I -> I
        20,  # L -> L
        4,   # K -> K
        1,   # M -> M
        17,  # F -> F
        13,  # P -> P
        7,   # S -> S
        8,   # T -> T
        19,  # W -> W
        18,  # Y -> Y
        15,  # V -> V
    ],
    dtype=torch.long,
)


def _remap_permutation(device: torch.device) -> torch.Tensor:
    """Return a (20, 26) permutation matrix that maps FAMPNN→ABtokenizer."""
    perm = torch.zeros(20, 26, device=device)
    perm[torch.arange(20, device=device), FAMPNN_TO_AB.to(device)] = 1.0
    return perm  # (20, 26)


def remap_to_abtokenizer(
    fampnn_probs: torch.Tensor,  # (B, L, 20) probabilities or soft one-hot in FAMPNN order
) -> torch.Tensor:               # (B, L, 26) in ABtokenizer order (special channels zero)
    """Remap a FAMPNN 20-class distribution into ABtokenizer's 26-vocab layout.

    Uses a sparse permutation matrix so that gradients flow correctly.
    The 6 special/pad channels (indices 0, 21-25) receive zero probability.
    """
    perm = _remap_permutation(fampnn_probs.device)
    return fampnn_probs @ perm  # (B, L, 20) @ (20, 26) -> (B, L, 26)


def relax_logits(
    logits: torch.Tensor,          # [B, L, 20]
    mode: str = "gumbel_softmax",  # "gumbel_softmax" | "soft_onehot"
    temperature: float = 1.0,
    hard: bool = False,            # straight-through: hard forward, soft backward
) -> torch.Tensor:
    """Convert generator logits into a differentiable soft sequence ``[B, L, 20]``.
    """
    if mode == "gumbel_softmax":
        return F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)
    if mode == "soft_onehot":
        soft = F.softmax(logits / temperature, dim=-1)
        if hard:
            idx = soft.argmax(dim=-1, keepdim=True)
            hard_oh = torch.zeros_like(soft).scatter_(-1, idx, 1.0)
            return hard_oh + (soft - soft.detach())
        return soft
    raise ValueError(f"unknown relaxation mode: {mode}")


class FAMPNNAdapter:
    """Wraps a loaded FAMPNN model and exposes a differentiable developability path.

    Responsibilities:
      * run FAMPNN on a fixed backbone to get logits,
      * relax logits to a soft sequence,
      * remap from FAMPNN's 20-vocab to ABtokenizer's 26-vocab order,
      * hand the soft sequence to :class:`FlashTAP.score_soft`.
    """

    def __init__(
        self,
        fampnn_model,
        flashtap,
        relaxation: str = "gumbel_softmax",
        temperature: float = 1.0,
    ):
        self.model = fampnn_model
        self.flashtap = flashtap
        self.relaxation = relaxation
        self.temperature = temperature

    def score_backbone(
        self,
        coords: torch.Tensor,          # (B, N, 37, 3) atom37 backbone coords
        residue_index: torch.Tensor,   # (B, N)
        chain_encoding: torch.Tensor,  # (B, N)
        seq_mask: torch.Tensor,        # (B, N)  1 for real residues, 0 for padding
        ref_seqs: list,                # reference 'heavy|light' strings for FlashTAP
        missing_atom_mask: Optional[torch.Tensor] = None,  # (B, N, 37)
    ) -> torch.Tensor:
        """Fixed-backbone forward pass -> differentiable FlashTAP scores ``(B, 4)``.

        Gradients flow from the developability scores back to FAMPNN's parameters
        (and thus to the generator logits). The backbone is provided in atom37
        format (N, CA, C, O, CB, ...).

        Parameters
        ----------
        coords : (B, N, 37, 3)
            Full-atom37 coordinates. Backbone atoms (N, CA, C, O) must be present;
            side-chain atoms can be zero (the model only uses backbone for the
            sequence-design path).
        residue_index : (B, N)
            1-indexed residue numbers.
        chain_encoding : (B, N)
            0 for VH, 1 for VL (or contiguous chains).
        seq_mask : (B, N)
            1 for real residues, 0 for padding.
        ref_seqs : list of (heavy, light) tuples or 'heavy|light' strings
            Used by FlashTAP to compute the fixed backbone structure (via the
            frozen folder). The sequence determines the geometry that the
            developability scores are evaluated on.
        missing_atom_mask : (B, N, 37) or None
            1 where atoms are missing (e.g. columns of the PDB not resolved).
            Zero-filled if None.
        """
        import fampnn.data.residue_constants as rc
        from fampnn.data.data import get_rc_tensor

        B, N = coords.shape[:2]
        device = coords.device

        if missing_atom_mask is None:
            missing_atom_mask = torch.zeros(B, N, 37, device=device)

        # Build the inputs FAMPNN's FAEncoder expects.
        # aatype_noised: all masked as X (index 20 = restype_order_with_x["X"])
        aatype_noised = torch.full(
            (B, N), fill_value=rc.restype_order_with_x["X"], device=device, dtype=torch.long
        )
        aatype_noised = aatype_noised * seq_mask.long()

        # atom_mask_noised: which atoms are present. Only backbone atoms
        # (N, CA, C, O) are known; side chains are masked out.
        atom_mask_noised = get_rc_tensor(rc.STANDARD_ATOM_MASK_WITH_X, aatype_noised)
        atom_mask_noised = atom_mask_noised * seq_mask.unsqueeze(-1)
        atom_mask_noised = atom_mask_noised * (1 - missing_atom_mask)

        # Forward through FAMPNN's sequence-design module.
        # VERIFIED against fampnn source: seq_design_module lives on SeqDenoiser.denoiser
        # (FAMPNNDenoiser), NOT on SeqDenoiser directly. Signature (verified):
        #   seq_design_module(x, aatype, seq_mask, atom_mask_noised, residue_index, chain_index)
        #   -> (seq_logits, _).  Positional order below matches.
        self.model.eval()
        logits, _ = self.model.denoiser.seq_design_module(
            coords,
            aatype_noised,
            seq_mask,
            atom_mask_noised,
            residue_index,
            chain_encoding,
        )  # logits: (B, N, 20)

        # Relax to differentiable soft sequence
        soft_20 = relax_logits(
            logits, mode=self.relaxation, temperature=self.temperature, hard=True
        )  # (B, N, 20) in FAMPNN order

        # Remap to ABtokenizer 26-vocab layout
        soft_26 = remap_to_abtokenizer(soft_20)  # (B, N, 26)

        # Score through FlashTAP's differentiable path
        scores = self.flashtap.score_soft(soft_26, ref_seqs)  # (B, 4)
        return scores

    def score_and_loss(
        self,
        coords: torch.Tensor,
        residue_index: torch.Tensor,
        chain_encoding: torch.Tensor,
        seq_mask: torch.Tensor,
        ref_seqs: list,
        targets: dict,
        developability_weight: float = 1.0,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convenience: forward through FAMPNN + FlashTAP + loss.

        Returns ``(scores, loss)`` where ``loss`` is a scalar suitable for
        ``loss.backward()`` to populate FAMPNN parameter gradients.
        """
        from developable_design.flashtap.losses import developability_loss

        scores = self.score_backbone(
            coords, residue_index, chain_encoding, seq_mask, ref_seqs, **kwargs
        )
        loss = developability_loss(scores, targets=targets)
        return scores, developability_weight * loss


# ======================================================================
#  Tier-0 sampling interface (same pattern as esmif/proteinmpnn/antifold)
# ======================================================================

_sample_cache: dict = {"model": None, "device": None}


def _load_fampnn_for_sampling(
    checkpoint_path: str | None = None,
    device: str = "cuda",
) -> tuple:
    """Load FAMPNN SeqDenoiser (for Tier-0 sampling, NOT the differentiable adapter)."""
    if _sample_cache["model"] is not None:
        if _sample_cache["device"] != device:
            _sample_cache["model"] = _sample_cache["model"].to(device)
            _sample_cache["device"] = device
        return _sample_cache["model"]

    import fampnn as _fp
    from fampnn.model.sd_model import SeqDenoiser

    ckpt_path = checkpoint_path or str(
        Path(_fp.__path__[0]).parent / "weights" / "fampnn_0_3.pt"
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = SeqDenoiser(ckpt["model_cfg"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    _sample_cache["model"] = model
    _sample_cache["device"] = device
    return model


def sample_fampnn(
    pdb_path: str,
    n_samples: int = 30,
    temperature: float = 1.0,
    batch_size: int = 8,
    device: str = "cuda",
    denoising_steps: int = 50,
    guidance_start_step: int = 10,
    guidance_interval: int = 5,
    lock_cdr: bool = False,
) -> list[tuple[str, str]]:
    """Sample n antibody Fv sequences using FAMPNN (unguided Tier-0).

    Parameters
    ----------
    pdb_path :
        Path to a PDB file containing an Fv (VH + VL chains).
    n_samples :
        Number of (VH, VL) pairs to generate.
    temperature :
        Sampling temperature (higher = more diverse).
    batch_size :
        Not used; kept for API compatibility.
    device :
        Torch device.
    denoising_steps, guidance_start_step, guidance_interval :
        FAMPNN sampling parameters (same defaults as causal_baseline.py).
    lock_cdr :
        If True, hold CDR positions at their native amino acids (framework-only
        sampling).  Uses the same aatype_override mechanism as
        framework_only_tier0.py.

    Returns
    -------
    list of (vh_seq, vl_seq) tuples in standard 20-AA one-letter codes.
    """
    import fampnn.data.residue_constants as rc
    from fampnn.data.data import load_feats_from_pdb, pad_to_max_len, process_single_pdb
    from fampnn.model.sd_model import SeqDenoiser
    from fampnn import sampling_utils
    from developable_design.data.fv_extract import extract_single_fv
    from developable_design.inverse_folding.guidance import guided_fampnn_sample

    model = _load_fampnn_for_sampling(device=device)

    # Load and extract Fv
    data = load_feats_from_pdb(pdb_path)
    single = process_single_pdb(data)
    kk = ["x", "aatype", "seq_mask", "missing_atom_mask",
          "residue_index", "chain_index", "interface_residue_mask"]
    max_len = single["x"].shape[0]
    padded = pad_to_max_len({k: single[k].unsqueeze(0) for k in kk}, max_len)
    batch = {k: padded[k].to(device) for k in kk}
    restypes = rc.restypes_with_x
    fv = extract_single_fv(batch, data, restypes, device=device)
    ref_seqs = fv["ref_seqs"]
    fv_mask = fv["fv_mask"]
    fv_index = fv["fv_index"]
    backbone_coords = fv["backbone_coords"]
    n_h = fv["n_h"]

    # Optional CDR lock: 1 at CDR positions (native aatype committed, never
    # re-sampled), 0 at framework (free).  Same mechanism as framework_only_tier0.py.
    aatype_override = None
    if lock_cdr:
        from developable_design.data.cdr_mask import build_aatype_override_for_cdr
        aatype_override = build_aatype_override_for_cdr(
            ref_seqs[0][0], ref_seqs[0][1], fv_index, device,
            n_total=batch["x"].shape[1])

    # Set up timesteps
    t_seq = sampling_utils.get_timesteps_from_schedule("linear", denoising_steps, 0.0, 1.0)
    timesteps = t_seq[None].expand(1, -1).to(device)

    scn_steps = max(denoising_steps // 2, 10)
    t_scd = sampling_utils.get_timesteps_from_schedule("linear", scn_steps, 0.0, 1.0)
    scd_inputs = {
        "num_steps": scn_steps,
        "timesteps": t_scd[None].expand(1, -1).to(device),
        "step_scale": 1.5,
        "churn_cfg": {"s_churn": 0, "s_noise": 1.0, "s_t_min": 0.01,
                      "s_t_max": 50.0, "num_steps": scn_steps},
    }

    r20 = list("ARNDCQEGHILKMFPSTWYV")
    dummy_targets = {"PSH": 167.0, "PPC": 0.75, "PNC": 0.75, "SFvCSP": -7.5}
    # We need a FlashTAP instance even for unguided sampling (guided_fampnn_sample expects it)
    # but with strength=0 it won't use gradients
    from developable_design.flashtap import FlashTAP
    flashtap_stub = FlashTAP(device=device, random_init=True)

    results = []
    _t_start = time.time()
    for k in range(n_samples):
        _t0 = time.time()
        torch.manual_seed(3000 + k)
        torch.set_grad_enabled(False)
        _, aatype_denoised, _, _ = guided_fampnn_sample(
            model, flashtap_stub,
            coords=batch["x"], aatype=batch["aatype"], seq_mask=batch["seq_mask"],
            missing_atom_mask=batch["missing_atom_mask"],
            residue_index=batch["residue_index"],
            chain_encoding=batch["chain_index"],
            ref_seqs=ref_seqs, targets=dummy_targets,
            timesteps=timesteps, temperature=temperature,
            seq_only=True, repack_last=False,
            guidance_strength=0.0,  # unguided
            guidance_start_step=guidance_start_step,
            guidance_end_step=None,
            guidance_interval=guidance_interval,
            guidance_mode="gradient",
            scd_inputs=scd_inputs, backbone_coords=backbone_coords,
            fv_mask=fv_mask.to(device), fv_index=fv_index,
            aatype_override_mask=aatype_override,
        )
        fv_aa = aatype_denoised[0][fv_index]
        seq_full = "".join(r20[a] for a in fv_aa.cpu().tolist() if a < 20)
        seq_vh, seq_vl = seq_full[:n_h], seq_full[n_h:]
        results.append((seq_vh, seq_vl))
        elapsed = time.time() - _t_start
        eta = elapsed / (k + 1) * (n_samples - k - 1)
        print(f"    sample {k + 1}/{n_samples} ({time.time() - _t0:.1f}s, "
              f"elapsed {elapsed:.0f}s, eta {eta:.0f}s)", flush=True)

    return results
