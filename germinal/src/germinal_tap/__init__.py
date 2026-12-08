"""germinal_tap: FlashTAP as a differentiable developability head for germinal.

This package attaches a frozen FlashTAP surrogate to the germinal / colabdesign
AF2 hallucination loop so that the *developability* of the evolving sequence can
steer the gradient descent from the start (in-loop), and re-ranks / refines
AbMPNN redesign candidates at the filter stage.

Layering:

* ``config.py``        — TapConfig, mirroring the ablM config keys (ablm_*).
* ``merge.py``         — 3-way gradient merging for [AF2, AbLang/IgLM, FlashTAP].
* ``scoring.py``       — default developability targets (from the TAP flag
                         calibrators) and flag probabilities for reporting/filters.
* ``head.py``          — FlashTAPHead: the per-step gradient head attached to
                         ``af_model.tap_model``, called inside ``step()``.
* ``backbone.py``      — Fv-backbone extraction (chain + linker handling) for the
                         redesign-side, fixed-backbone optimisation.
* ``redesign_bias.py`` — TAP re-ranking and CDR micro-refinement of AbMPNN
                         candidate sequences.

Non-negotiables (AGENTS.md): FlashTAP weights stay frozen and in eval() mode
everywhere; the soft path must be built with the 20->26 alphabet remap
(``developable_design.inverse_folding.fampnn_adapter``); the gradient is returned
in colabdesign alphabetic AA order at the FULL design length with zero rows on
any linker residues (same convention as the AbLang head).
"""
from germinal_tap.config import TapConfig
from germinal_tap.head import FlashTAPHead

__all__ = ["TapConfig", "FlashTAPHead"]