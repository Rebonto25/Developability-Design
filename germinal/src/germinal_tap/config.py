"""FlashTAP head configuration for germinal design runs.

The scale ramp deliberately mirrors the AbLang/IgLM head (``ablm_scale``) so the
TAP contribution follows the same 4-stage convention:

    tap_scale: [logits_start, logits_target, soft/hard value, semigreedy value]

In ``design()`` the ramp copies the ``_ablm_scale`` logic verbatim:
``_tap_scale = max(tap_scale[stage] * max((i+1)/iters, soft), min_tap_scale)``.

Defaults are conservative: mid-schedule TAP strength below the ablM strength, a
self-consistent fold refresh every ``tap_refold_every`` steps (per
``design_pssm_semigreedy``-era practise; see REPO_STUDY geometry section), and
targets auto-derived from the TAP flag calibrators (50% flag-probability
crossing) unless ``tap_targets`` is given explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Tuple

# Per-metric weights applied inside developability_loss (PSH, PPC, PNC, SFvCSP).
DEFAULT_METRIC_WEIGHTS: Mapping[str, float] = {
    "PSH": 1.0,
    "PPC": 1.0,
    "PNC": 1.0,
    "SFvCSP": 1.0,
}

VALID_MERGES = ("pcgrad", "mgda", "scale")

# Reference-sequence refresh cadence for the self-consistent fold (steps).
DEFAULT_REFOLD_EVERY = 10


@dataclass
class TapConfig:
    """Everything the FlashTAP head needs, defaulted for the scFv_PDL1 use case.

    Attributes
    ----------
    enabled:
        Master switch. The germinal CLOI only constructs the head when this is
        True (plus ``af_model.tap_model`` is only attached then).
    chains:
        ``"scfv"`` (VH|VL, linker allowed) or ``"vhh"`` (single chain, no sep).
    vh_len / vl_len / vh_first:
        Chain layout of the *design sequence* (colabdesign binder). The linker,
        if any, is ``total_len - vh_len - vl_len`` residues and is EXCLUDED from
        FlashTAP scoring (its gradient rows are returned as zeros).
    tap_scale:
        4-entry ramp; see module docstring.
    tap_temp:
        Softmax temperature on the sequence logits (mirrors ``ablm_temp``).
    tap_refold_every:
        Steps between recomputing the reference sequence (self-consistent fold).
    tap_merge:
        How [AF2, AbLang/IgLM, FlashTAP] gradients are combined:
        ``"pcgrad"`` 3-way pairwise projection (default), ``"mgda"`` (cvxopt),
        ``"scale"`` hierarchical sum on top of the existing 2-way merge.
    tap_targets:
        Raw-score developable-side target per metric. None -> auto targets:
        ``tap_target_p_any`` (default 0.05) -> raw crossings where each
        metric's calibrator reaches P(flag) = 1-(1-p_any)**(1/4) (equal split,
        so four metrics at their crossings jointly give P(any flag) = p_any);
        ``tap_target_p_any=None`` -> legacy P(flag)=0.5 crossings, red_only-aware.
    tap_weights:
        Per-metric weight inside developability_loss.
    tap_temperature:
        Soft-hinge sharpness passed to developability_loss.
    tap_normalize:
        Z-normalise margins by per-metric std (developability_loss default).
    tap_device:
        Torch device for FlashTAP (default "cuda", fall back "cpu" on OOM).
    random_init:
        Unit-test / gradcheck only — untrained weights, no calibrator.
    """

    enabled: bool = True
    chains: str = "scfv"                       # "scfv" | "vhh"
    vh_len: int = 120
    vl_len: int = 107
    vh_first: bool = True
    tap_scale: Sequence[float] = (0.0, 0.15, 0.3, 1.0)
    tap_temp: float = 0.6
    tap_refold_every: int = DEFAULT_REFOLD_EVERY
    tap_merge: str = "pcgrad"
    tap_targets: Optional[Mapping[str, float]] = None
    tap_target_p_any: Optional[float] = 0.05   # None -> P(flag)=0.5 crossings
    tap_weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_METRIC_WEIGHTS))
    tap_temperature: float = 5.0
    tap_normalize: bool = True
    tap_device: str = "cuda"
    random_init: bool = False

    # -- redesign-side knobs (used by germinal_tap.redesign_bias) ------------
    redesign_bias: bool = False                # re-rank + refine AbMPNN candidates
    redesign_lambda: float = 0.5               # weight of P(any flag) in mixed score
    redesign_refine_k: int = 4                 # top-k candidates to refine
    redesign_refine_steps: int = 40            # gradient steps per candidate
    redesign_refine_lr: float = 0.1
    redesign_cdr_only: bool = True
    # "rms" matches the validated sampler (guidance.py); "none" reproduces the original
    # unnormalised behaviour for ablation.
    redesign_refine_normalize: str = "rms"
    # Restrict the refinement gradient to the CDR positions AbMPNN actually redesigns, i.e.
    # excluding the interface residues it fixes under mpnn_fix_interface. Without this the
    # gradient rewrites the paratope and any change in the Protenix binding metrics afterwards
    # is unattributable. Set false only to ablate that choice deliberately.
    redesign_respect_abmpnn_fixed: bool = True             # restrict refinement to CDR positions

    def __post_init__(self) -> None:
        if self.chains not in ("scfv", "vhh"):
            raise ValueError(f"chains must be 'scfv' or 'vhh', got {self.chains!r}")
        if len(self.tap_scale) != 4:
            raise ValueError(f"tap_scale must have 4 entries, got {len(self.tap_scale)}")
        if self.tap_merge not in VALID_MERGES:
            raise ValueError(f"tap_merge must be one of {VALID_MERGES}, got {self.tap_merge!r}")
        if self.tap_temp <= 0:
            raise ValueError(f"tap_temp must be > 0, got {self.tap_temp}")
        if self.tap_refold_every < 1:
            raise ValueError(f"tap_refold_every must be >= 1, got {self.tap_refold_every}")
        missing = set(self.tap_weights) - set(DEFAULT_METRIC_WEIGHTS)
        if missing:
            raise ValueError(f"unknown metrics in tap_weights: {sorted(missing)}")
        if self.tap_target_p_any is not None and not 0.0 < self.tap_target_p_any < 1.0:
            raise ValueError(
                f"tap_target_p_any must be in (0, 1) or None, got {self.tap_target_p_any}"
            )

    @classmethod
    def from_dict(cls, d: Mapping, **overrides) -> "TapConfig":
        """Build from a germinal config dict; unknown keys raise, overrides win."""
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown TapConfig key(s): {sorted(unknown)}")
        kwargs = {k: v for k, v in d.items() if k in known}
        kwargs.update(overrides)
        return cls(**kwargs)