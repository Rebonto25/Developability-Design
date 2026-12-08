"""Developability risk from FlashTAP raw scores.

FlashTAP's differentiable output is the raw score tensor ``(B, 4)`` in column order
``('PSH', 'PPC', 'PNC', 'SFvCSP')``. The calibrated flag probabilities come from a pickled sklearn
``FlagCalibrator`` and are **not** differentiable — reporting only. The training signal is built here
from the raw scores.

Design: a *soft hinge* per metric, evaluated in units of the metric's standard deviation. Zero
penalty on the developable side of the target; smoothly increasing past it. Smoothness matters — a
hard indicator has zero gradient almost everywhere and cannot steer a generator.

WHY NORMALISATION IS NOT OPTIONAL
---------------------------------
The four metrics live on wildly different scales. From the OAS agreement study
(``docs/phase0_report.md``, n=10k):

    PSH    154.7 ± 17.1
    PPC      0.390 ± 0.559
    PNC      0.357 ± 0.600
    SFvCSP   3.44  ± 5.97

Summing hinges on *raw* values therefore weights PSH roughly 30x more than PPC/PNC per standard
deviation — the summed loss is effectively PSH-only, and `per_metric_weights` of 1.0 are a fiction.
``normalize=True`` (default) divides each metric's margin by its scale so the terms are
commensurate and `per_metric_weights` mean what they say.

Directionality (which side is the liability), from the TAP guidelines:
    PSH  (patches of surface hydrophobicity) : higher is worse  -> penalise ABOVE target
    PPC  (patches of positive charge)        : higher is worse  -> penalise ABOVE target
    PNC  (patches of negative charge)        : higher is worse  -> penalise ABOVE target
    SFvCSP (Fv charge symmetry parameter)    : lower is worse   -> penalise BELOW target

Two-sided risk is *supported* via ``bounds`` but OFF by default: whether an unusually LOW PSH is a
developability liability is not established by TAP or by the OAS distribution. Turn it on only with
evidence.

``total CDR length`` (the 5th TAP guideline) is not predicted by FlashTAP. NOTE: under
**fixed-backbone** design the residue count is fixed, so CDR length is a constant — report it, but do
not put it in the optimisation objective (it contributes no useful gradient).
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# Raw-score column order emitted by FlashTAP's TAP head.
TAP_COLS: Tuple[str, ...] = ("PSH", "PPC", "PNC", "SFvCSP")

# +1.0 -> "higher is worse" (penalise above target); -1.0 -> "lower is worse" (penalise below).
_DIRECTION: Mapping[str, float] = {"PSH": 1.0, "PPC": 1.0, "PNC": 1.0, "SFvCSP": -1.0}

# Per-metric scale (standard deviation) used to make the four risks commensurate.
# Source: FlashTAP scores over 10k OAS paired antibodies — docs/phase0_report.md.
METRIC_SCALE: Mapping[str, float] = {"PSH": 17.1, "PPC": 0.559, "PNC": 0.600, "SFvCSP": 5.97}


def _soft_hinge(margin: torch.Tensor, temperature: float) -> torch.Tensor:
    """Smooth one-sided hinge on an already-signed, already-scaled margin (>0 == liability)."""
    return F.softplus(temperature * margin) / temperature


def developability_loss(
    scores: torch.Tensor,                          # (B, 4) raw FlashTAP scores, order == cols
    targets: Mapping[str, float],                  # developable-side target per metric
    per_metric_weights: Optional[Mapping[str, float]] = None,
    temperature: float = 5.0,
    cols: Sequence[str] = TAP_COLS,
    normalize: bool = True,                        # divide margins by METRIC_SCALE (see module doc)
    scales: Optional[Mapping[str, float]] = None,  # override METRIC_SCALE
    bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
    cdr_length: Optional[torch.Tensor] = None,     # (B,) — constant under fixed-backbone design
    cdr_length_bounds: Optional[Tuple[float, float]] = None,
    cdr_length_weight: float = 1.0,
    reduction: str = "mean",                       # "mean" | "sum" | "none"
) -> torch.Tensor:
    """Differentiable developability risk. Lower is more developable.

    Parameters
    ----------
    normalize / scales:
        When True (default) each metric's margin is divided by its standard deviation so the four
        risks are commensurate. See the module docstring — without this the sum is PSH-dominated.
    bounds:
        Optional per-metric ``(lower, upper)`` for TWO-SIDED risk; ``None`` on a side disables it.
        Overrides the one-sided ``targets`` behaviour for that metric. Off by default.
    """
    if scores.shape[-1] != len(cols):
        raise ValueError(f"expected scores[..., {len(cols)}] for cols={tuple(cols)}, got {tuple(scores.shape)}")

    weights = {c: 1.0 for c in cols}
    if per_metric_weights:
        weights.update(per_metric_weights)

    scale_map = dict(METRIC_SCALE)
    if scales:
        scale_map.update(scales)

    per_metric = []
    for i, c in enumerate(cols):
        value = scores[..., i]
        s = float(scale_map.get(c, 1.0)) if normalize else 1.0
        if s <= 0:
            raise ValueError(f"scale for {c!r} must be > 0, got {s}")

        two_sided = bounds.get(c) if bounds else None
        if two_sided is not None:
            lo, hi = two_sided
            pen = value.new_zeros(value.shape)
            if lo is not None:
                pen = pen + _soft_hinge((lo - value) / s, temperature)
            if hi is not None:
                pen = pen + _soft_hinge((value - hi) / s, temperature)
        else:
            if c not in targets:
                raise KeyError(f"no target provided for metric {c!r}")
            margin = _DIRECTION[c] * (value - float(targets[c])) / s
            pen = _soft_hinge(margin, temperature)

        per_metric.append(weights[c] * pen)

    total = torch.stack(per_metric, dim=-1).sum(dim=-1)  # (B,)

    if cdr_length is not None and cdr_length_bounds is not None:
        # Only meaningful for VARIABLE-length design. Under fixed-backbone design this is a
        # constant and contributes no gradient — report CDR length instead of optimising it.
        lo, hi = cdr_length_bounds
        cl = cdr_length.to(dtype=total.dtype, device=total.device)
        total = total + cdr_length_weight * (
            _soft_hinge(lo - cl, temperature) + _soft_hinge(cl - hi, temperature)
        )

    if reduction == "mean":
        return total.mean()
    if reduction == "sum":
        return total.sum()
    if reduction == "none":
        return total
    raise ValueError(f"unknown reduction: {reduction!r}")
