"""FlashTAP developability head for the germinal AF2 design loop.

Mirrors the AbLang/IgLM head (``colabdesign/custom_ablang.CustomAbLang.
get_ablm_grad``) but for FlashTAP's differentiable TAP: the AF2 sequence logits
``(1, L, 20)`` in colabdesign alphabetical AA order are relaxed to a
differentiable soft sequence in ABtokenizer order, scored with the frozen
FlashTAP surrogate, and the gradient of a developability loss w.r.t. the logits
is returned to the JAX loop as a numpy array shaped exactly like the AF2
sequence gradient.

Alignment invariants (AGENTS.md, verified against flash_abb source):

* The design logits use colabdesign alphabetical order
  ``A R N D C Q E G H I L K M F P S T W Y V`` — identical to FAMPNN's
  restypes — so the existing 20->26 permutation
  (``developable_design.inverse_folding.fampnn_adapter.FAMPNN_TO_AB``) applies
  unchanged.
* ``score_soft`` expects ``(B, L_noSEP, 26)`` aligned to the separator-removed
  sequence. ``_tokenize`` uses ``w_extra_tkns=False``: no BOS/EOS, one ``|``
  separator. A single scFv therefore yields ``L_noSEP = vh_len + vl_len`` rows
  with NO extra separator row (same layout ``reference_onehot`` produces); the
  ``|`` appears only inside the reference string.
* The scFv design may contain a linker between VH and VL
  (``L_full - vh_len - vl_len`` residues). FlashTAP must never see it: the VH
  and VL slices are concatenated into the Fv-length soft sequence, and the
  gradient returned to the loop has ZERO rows on linker positions — the exact
  convention ``CustomAbLang.get_ablm_grad`` uses for scFv.
* FlashTAP weights are frozen and stay in eval() mode (never trained).

Geometry of the reference (self-consistent fold): the reference sequence is the
current argmax re-assembled as ``VH|VL`` and refreshed every
``tap_refold_every`` steps (and always on the first call / after ``reset()``).
This is option (iii) from wrapper.py's ``score_soft_on_backbone`` docstring —
the fold tracks the design, stays in-distribution with FlashTAP training, and
needs no explicit backbone coordinates in the hallucination loop.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch

from germinal_tap.config import TapConfig
from germinal_tap.scoring import default_tap_targets, developable_tap_targets

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"  # colabdesign alphabetic order (== FAMPNN)

_HEAD_CACHE: Dict[str, "FlashTAPHead"] = {}


def _seq_piece_to_string(seq: np.ndarray, length: int, offset: int = 0) -> str:
    """Map a ``(length,)`` AA-index array (colabdesign order) to a string."""
    return "".join(AA_ORDER[int(seq[i])] for i in range(offset, offset + length))


class FlashTAPHead:
    """Attaches to ``af_model.tap_model``; ``step()`` calls :meth:`get_tap_grad`.

    One instance per (device, random_init) is shared across all trajectories in
    the process (module-level cache), exactly like ``af_model`` is cached in
    ``germinal.germinal_design``. Call :meth:`reset` at the start of every
    trajectory to clear the reference-sequence state.
    """

    def __init__(self, cfg: TapConfig):
        self.cfg = cfg
        if cfg.tap_device == "cuda" and not torch.cuda.is_available():
            cfg.tap_device = "cpu"  # documented fallback
        self.device = cfg.tap_device

        # Imported lazily: flash_abb is heavy to import on CPU-only boxes.
        from developable_design.flashtap import FlashTAP

        self._flashtap = FlashTAP(device=self.device, random_init=cfg.random_init)
        # Freeze: the surrogate must never be trained (AGENTS.md invariant).
        # FlashTAP is a wrapper over flash_abb's encoder + TAP head (nn.Modules).
        for module in (self._flashtap.encoder, self._flashtap.head):
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)

        if cfg.tap_targets is not None:
            missing = {"PSH", "PPC", "PNC", "SFvCSP"} - set(cfg.tap_targets)
            if missing:
                raise ValueError(f"tap_targets missing metrics: {sorted(missing)}")
            self._targets = dict(cfg.tap_targets)
        elif cfg.tap_target_p_any is not None:
            # Joint P(any flag) <= tap_target_p_any budget, equal split per metric —
            # strictly stricter than the 0.5 crossings so the gradient is live on
            # sequences already inside the P(flag)=0.5 envelope.
            self._targets = dict(developable_tap_targets(cfg.tap_target_p_any))
        else:
            self._targets = dict(default_tap_targets())

        self._ref_seq: Optional[str] = None
        self._steps = 0

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Clear per-trajectory state (call once per ``prep_inputs``)."""
        self._ref_seq = None
        self._steps = 0

    def reference_sequence(self) -> Optional[str]:
        return self._ref_seq

    # ------------------------------------------------------------------ layout
    def _chain_slices(self, L_full: int):
        """Return ``(vh_slice, vl_slice, linker_len)`` for the configured layout."""
        cfg = self.cfg
        if cfg.chains == "vhh":
            return slice(0, L_full), slice(0, 0), 0
        lnk = L_full - cfg.vh_len - cfg.vl_len
        if lnk < 0:
            raise ValueError(
                f"design length {L_full} < vh_len+vl_len {cfg.vh_len + cfg.vl_len}; "
                "check vh_len/vl_len against the germinal config"
            )
        if cfg.vh_first:
            return slice(0, cfg.vh_len), slice(cfg.vh_len + lnk, L_full), lnk
        return slice(0, cfg.vl_len), slice(cfg.vl_len + lnk, L_full), lnk

    # -------------------------------------------------------------- reference
    def _refresh_ref(self, logits: np.ndarray, force: bool = False) -> None:
        """Recompute the self-consistent fold reference from the current argmax."""
        if self._ref_seq is not None and not force and self._steps % self.cfg.tap_refold_every != 0:
            return
        hard = np.asarray(logits).argmax(-1)  # (1, L)
        vh_s, vl_s, _ = self._chain_slices(hard.shape[-1])
        vh_piece = hard[0, vh_s]
        if self.cfg.chains == "vhh":
            # flash_abb parses refs as (heavy, light) pairs — a single VHH is
            # 'vh|' with an EMPTY light side (needed for _tokenize alignment).
            self._ref_seq = _seq_piece_to_string(vh_piece, vh_piece.size) + "|"
        else:
            vl_piece = hard[0, vl_s]
            self._ref_seq = (
                _seq_piece_to_string(vh_piece, vh_piece.size)
                + "|"
                + _seq_piece_to_string(vl_piece, vl_piece.size)
            )

    # ------------------------------------------------------------------ main
    def get_tap_grad(
        self, seq: Dict[str, np.ndarray], step: Optional[int] = None
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Differentiable TAP gradient, mirroring ``CustomAbLang.get_ablm_grad``.

        Parameters
        ----------
        seq:
            ``aux["seq"]`` from the colabdesign loop — a dict with a
            ``"logits"`` key holding ``(1, L, 20)`` in colabdesign AA order.
        step:
            The current ``iter`` of the design loop (used for the refold
            cadence); None -> internal counter.

        Returns
        -------
        ``(grad, loss, tap_scores)``:
            * ``grad``: ``(1, L, 20)`` numpy in colabdesign AA order, zero rows
              on linker positions (scFv) — same shape as ``aux["grad"]["seq"]``.
            * ``loss``: scalar developability loss (float, for logging).
            * ``tap_scores``: raw ``(1, 4)`` numpy ``PSH PPC PNC SFvCSP``.
        """
        logits = np.asarray(seq["logits"], dtype=np.float32)  # (1, L, 20)
        if logits.ndim != 3:
            raise ValueError(f"expected (1, L, 20) logits, got {logits.shape}")
        L = logits.shape[1]

        self._steps = step if step is not None else self._steps + 1
        self._refresh_ref(logits)
        assert self._ref_seq is not None

        L = logits.shape[1]
        vh_s, vl_s, lnk = self._chain_slices(L)
        t = torch.tensor(logits, dtype=torch.float32, device=self.device, requires_grad=True)

        soft26, scores, loss = self._build_graph(t, vh_s, vl_s)

        tap_grad = torch.autograd.grad(loss, t)[0].detach().cpu().numpy()  # (1, L, 20)

        # Zero the linker rows (scFv) — same convention as the 2-way AbLang head.
        # Rows keep the DESIGN positions (autograd w.r.t. t); only the linker
        # span is blanked.
        if lnk > 0:
            if self.cfg.vh_first:
                tap_grad[:, vh_s.stop : vh_s.stop + lnk] = 0.0
            else:
                tap_grad[:, vl_s.stop : vl_s.stop + lnk] = 0.0

        scores_np = scores.detach().cpu().numpy()
        return tap_grad, float(loss), scores_np

    # ------------------------------------------------------------------ graph
    def _build_graph(self, t: torch.Tensor, vh_s: slice, vl_s: slice):
        """The differentiable developability graph shared with the gradcheck.

        Parameters
        ----------
        t:
            ``(1, L, 20)`` design logits (leaf, requires_grad) in colabdesign
            AA order.
        vh_s, vl_s:
            Chain slices of the design (from :meth:`_chain_slices`).

        Returns
        -------
        ``(soft26, scores, loss)``:
            * ``soft26``: ``(1, L_fv, 26)`` ABtokenizer soft sequence
              (linker dropped; ``|`` sep only inside the reference string);
            * ``scores``: raw ``(1, 4)`` FlashTAP scores;
            * ``loss``: the scalar developability loss.
        """
        # Relax logits -> soft distribution over the alphabet (mirrors ablM temp).
        soft = torch.softmax(t / self.cfg.tap_temp, dim=-1)  # (1, L, 20)

        # Drop the linker, assemble the Fv in 'heavy|light' order.
        vh = soft[:, vh_s]                                   # (1, vh_len, 20)
        vl = soft[:, vl_s]                                   # (1, vl_len, 20)
        fv = torch.cat([vh, vl], dim=1) if self.cfg.chains == "scfv" else vh

        # 20 (colabdesign) -> 26 (ABtokenizer); special channels end up zero.
        from developable_design.inverse_folding.fampnn_adapter import remap_to_abtokenizer

        soft26 = remap_to_abtokenizer(fv)                    # (1, L_fv, 26)

        scores = self._flashtap.score_soft(soft26, [self._ref_seq])  # (1, 4)

        from developable_design.flashtap.losses import developability_loss

        loss = developability_loss(
            scores,
            targets=self._targets,
            per_metric_weights=dict(self.cfg.tap_weights),
            temperature=self.cfg.tap_temperature,
            normalize=self.cfg.tap_normalize,
            scales=self._flashtap.metric_scales,  # the network's OWN training scales
        )
        return soft26, scores, loss


def get_shared_head(cfg: TapConfig) -> FlashTAPHead:
    """Module-level cache so several trajectories reuse one loaded FlashTAP."""
    key = (cfg.tap_device, cfg.random_init)
    if key not in _HEAD_CACHE:
        _HEAD_CACHE[key] = FlashTAPHead(cfg)
    return _HEAD_CACHE[key]