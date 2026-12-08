"""FlashTAP wrapper (Phase 0) — backend-agnostic developability scoring, two paths.

Grounded in the real ``flash_abb`` internals (verified against the cloned source):

    pretrained_tap.encoder  == BERTCoords (seq2struct2seq)   # structure-aware seq encoder
    pretrained_tap.head     == TAPHead                       # MLP + masked sum-pool -> (B, 4)
    encoder.encoder         == StructureModule (IPA)         # embeds tokens via nn.Embedding

The hard path (:meth:`score`) wraps ``pretrained_tap.__call__``: tokenise 'heavy|light' strings,
run ``encoder -> head`` under ``no_grad``. Fast, exact, non-differentiable — for validation/ranking.

The soft path (:meth:`score_soft`) is the developability *head* for a generator. FlashTAP's encoder
routes a sequence two ways:

  * structure: ``coords = encoder.folder(strings).bb_coords`` — the FlashABB folder (frozen),
  * sequence:  ``StructureModule.embed_tokens(token_ids)`` -> IPA attends over ``coords``.

For a *fixed backbone* (the inverse-folding setting) we hold ``coords`` constant and differentiate
only the sequence route. We do that by leaving everything intact but temporarily swapping the single
``embed_tokens`` lookup for ``soft_onehot @ embed_tokens.weight`` — so masks and coords are computed
from the real reference tokens while the embedding (and its gradient) comes from the soft sequence.
FlashTAP's weights stay frozen; the graph still flows to the soft input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import torch

TAP_COLS: Tuple[str, ...] = ("PSH", "PPC", "PNC", "SFvCSP")

# heavy|light strings, or (heavy, light) tuples.
SeqInput = Union[str, Tuple[str, str]]


@dataclass
class DevelopabilityScores:
    """Result of a hard scoring pass. ``tensor`` is ``(B, 4)`` in ``TAP_COLS`` order."""

    tensor: torch.Tensor
    flag_probs: Optional[List[dict]] = None      # calibrated P(flag) per metric (non-differentiable)
    any_flag_prob: Optional[List[float]] = None  # calibrated P(any flag) per antibody
    cols: Tuple[str, ...] = TAP_COLS

    def as_dicts(self) -> List[dict]:
        return [{c: float(v) for c, v in zip(self.cols, row)} for row in self.tensor]


def _to_pipe(seq: SeqInput) -> str:
    """Normalise a sequence input to FlashABB's ``'heavy|light'`` string form."""
    if isinstance(seq, tuple):
        heavy, light = seq
        return f"{heavy}|{light}" if light else heavy
    return seq


class FlashTAP:
    """Wrapper over ``flash_abb.pretrained_tap`` exposing hard + differentiable scoring.

    Parameters
    ----------
    device: torch device string.
    random_init: pass-through to ``pretrained_tap`` (untrained weights; calibrator disabled) — for
        smoke-testing shapes without trained weights.
    """

    def __init__(self, device: str = "cuda", random_init: bool = False):
        try:
            from flash_abb import pretrained_tap
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise ImportError(
                "flash_abb is not installed. Install from the cloned repo: "
                "`pip install ./external/FlashABB` (or `pip install flash-abb`)."
            ) from exc

        self.device = device
        self._tap = pretrained_tap(random_init=random_init, device=device)
        self.encoder = self._tap.encoder          # BERTCoords
        self.head = self._tap.head                # TAPHead
        self.alphabet = self._tap.alphabet        # ABtokenizer
        self.vocab_size = len(self.alphabet.aa_to_token)  # 26

    @property
    def metric_scales(self) -> dict:
        """The model's OWN per-metric standard deviations (``TAPHead.tgt_std``).

        FlashTAP regresses in standardised space and only de-standardises at the last step
        (``summed * tgt_std + tgt_mean``). These are therefore the exact scales the network was
        trained in — preferable to the empirically-measured ``losses.METRIC_SCALE`` because they
        ship with the checkpoint and stay correct if the checkpoint changes.

        Pass to the loss as ``developability_loss(..., scales=flashtap.metric_scales)`` to optimise
        in the network's native units.
        """
        return {c: float(v) for c, v in zip(TAP_COLS, self.head.tgt_std)}

    @property
    def metric_means(self) -> dict:
        """The model's per-metric training means (``TAPHead.tgt_mean``) — useful for z-scoring."""
        return {c: float(v) for c, v in zip(TAP_COLS, self.head.tgt_mean)}

    # ------------------------------------------------------------------ hard path
    @torch.no_grad()
    def score(self, seqs: Sequence[SeqInput], batch_size: int = 50) -> DevelopabilityScores:
        """Non-differentiable scoring for validation / ranking. Accepts 'H|L' strings or (H, L) tuples."""
        pipe_seqs = [_to_pipe(s) for s in seqs]
        result = self._tap(pipe_seqs, batch_size=batch_size)  # flash_abb TAPResult
        return DevelopabilityScores(
            tensor=result.tensor,
            flag_probs=result.flag_probs,
            any_flag_prob=result.any_flag_prob,
        )

    # ------------------------------------------------------------------ soft path
    def reference_onehot(self, seqs: Sequence[SeqInput]) -> torch.Tensor:
        """Build a hard one-hot ``(B, L_noSEP, vocab)`` aligned to the separator-removed sequence.

        This is the layout ``score_soft`` expects, and a natural initialisation point for
        gradient-based optimisation (relax it, then optimise the amino-acid channels).
        """
        import torch.nn.functional as F
        from flash_abb.pretrained_tap import _tokenize

        tokens = _tokenize([_to_pipe(s) for s in seqs], self.alphabet, self.device)  # (B, L_full)
        ids_no_sep = self._strip_sep(tokens)                                          # (B, L_noSEP)
        return F.one_hot(ids_no_sep, self.vocab_size).float()

    def _strip_sep(self, tokens: torch.Tensor) -> torch.Tensor:
        """Drop the single '|' separator per row, matching BERTCoords' internal reshape."""
        sep_mask = tokens != self.alphabet.sep_token
        shape = list(tokens.shape)
        shape[1] -= 1
        return tokens[sep_mask].view(shape)

    def score_soft(self, soft_onehot: torch.Tensor, ref_seqs: Sequence[SeqInput]) -> torch.Tensor:
        """Differentiable scoring. Returns ``(B, 4)``; gradients flow back to ``soft_onehot``.

        Parameters
        ----------
        soft_onehot: ``(B, L_noSEP, vocab)`` distribution over the amino-acid vocabulary, aligned to
            the separator-removed sequence (see :meth:`reference_onehot`). Special-token channels
            (pad/start/end) should be hard; only the amino-acid channels you optimise need be soft.
        ref_seqs: the reference 'heavy|light' sequences. They define the FIXED backbone (via the
            frozen folder) and the residue/padding mask — i.e. the structure the sequence is
            designed for. Use the current design's sequence here in an optimisation loop.
        """
        from flash_abb.pretrained_tap import _emb_and_mask, _tokenize

        if soft_onehot.shape[-1] != self.vocab_size:
            raise ValueError(
                f"soft_onehot last dim must equal vocab_size={self.vocab_size}, got {soft_onehot.shape[-1]}"
            )

        weight = self.encoder.encoder.embed_tokens.weight            # (vocab, embed_dim=128)
        soft_emb = soft_onehot.to(weight.dtype).to(weight.device) @ weight  # (B, L_noSEP, 128)

        pipe = [_to_pipe(s) for s in ref_seqs]
        tokens = _tokenize(pipe, self.alphabet, self.device)         # (B, L_full), real ids

        # Swap the single embedding lookup for our soft embedding, keep masks/coords from real tokens.
        struct_module = self.encoder.encoder
        struct_module.embed_tokens.forward = lambda *args, **kwargs: soft_emb
        try:
            emb, mask = _emb_and_mask(self.encoder, pipe, tokens, self.alphabet, self.device)
        finally:
            # Remove the instance-level override, reverting to nn.Embedding's bound method.
            try:
                del struct_module.embed_tokens.forward
            except AttributeError:  # pragma: no cover
                pass

        return self.head(emb, mask)                                  # (B, 4), differentiable

    def score_soft_on_backbone(
        self,
        soft_onehot: torch.Tensor,          # (B, L_noSEP, vocab)
        ref_seqs: Sequence[SeqInput],       # still needed for tokenisation/masking
        backbone_coords: torch.Tensor,      # (B, L_noSEP, 4, 3) Angstroms, atom order (N, CA, C, O)
    ) -> torch.Tensor:
        """Differentiable scoring against an EXPLICIT backbone instead of the folded reference.

        Why this exists
        ---------------
        :meth:`score_soft` evaluates developability on ``FlashABB.fold(ref_seqs)`` — the *predicted*
        structure of the reference sequence, NOT the backbone you are designing for. For
        fixed-backbone design against a given PDB that is the wrong geometry. This method injects
        the real coordinates by temporarily replacing the encoder's folder.

        ⚠️ CALIBRATION CAVEAT — READ BEFORE TRUSTING THE OUTPUT
        FlashTAP was trained exclusively on pairs ``(s, FlashABB.fold(s))``, i.e. coordinates that
        are *consistent with the sequence*. Holding an external backbone fixed while the sequence
        varies produces ``(s, B)`` pairs that never occur in training, so this path can be MORE
        off-distribution than the folded-reference approximation, not less. Whether it is better is
        an EMPIRICAL question — run ``scripts/validate_gradient.py backbone-conditioning`` (checks
        the scores actually respond to the supplied backbone and are invariant to rigid motion) and
        compare against hard TAP before relying on it.

        The three options for the geometry, none obviously correct:
          (i)  fold(reference), fixed          -- :meth:`score_soft` (in-distribution, wrong backbone)
          (ii) external B, fixed               -- this method (right backbone, off-distribution)
          (iii) fold(s) recomputed periodically -- in-distribution and tracks the design, but not
                fixed-backbone and non-differentiable through the fold (needs periodic re-folding).

        ``backbone_coords`` must align to the SEPARATOR-REMOVED sequence (same ``L_noSEP`` as
        ``soft_onehot``), in Angstroms; the encoder internally rescales by 1/10.
        """
        if backbone_coords.shape[:2] != soft_onehot.shape[:2]:
            raise ValueError(
                f"backbone_coords {tuple(backbone_coords.shape[:2])} must align to soft_onehot "
                f"{tuple(soft_onehot.shape[:2])} (B, L_noSEP)"
            )

        class _FixedFold:
            """Stands in for the FlashABB folder, returning the supplied geometry."""

            def __init__(self, bb: torch.Tensor):
                self.bb_coords = bb

        encoder = self.encoder
        original_folder = encoder.folder
        # BERTCoords.forward does `coords = self.folder(src_seq).bb_coords / 10`, and the real
        # folder emits Angstroms -- so a caller supplying Angstroms must be passed through
        # UNSCALED to land in the same units the folded path produces. The original code
        # pre-multiplied by 10 here to "compensate" for that division; that inverted the logic
        # and handed the encoder coordinates 10x too large, which pushes every residue outside
        # the patch-detection cutoff. The symptom was silent and severe: PPC/PNC collapsed to
        # ~0.02/0.07 on native antibodies whose true values are ~1.72/2.09, i.e. the charge
        # patch metrics measured nothing at all, while PSH kept a plausible mean but lost all
        # ranking power. Every gradient-guidance run predating this fix descended that function.
        # `validate_gradient.py backbone-conditioning` masked the bug by pre-dividing its input
        # by 10 before calling, so the round trip cancelled and the check passed (7.6e-05).
        # Verified after the fix: injecting the folder's own coords reproduces score_soft to
        # 3.05e-05, and a real crystal backbone lands within 2.4 of the folded score.
        encoder.folder = lambda *args, **kwargs: _FixedFold(backbone_coords)
        try:
            return self.score_soft(soft_onehot, ref_seqs)
        finally:
            encoder.folder = original_folder
