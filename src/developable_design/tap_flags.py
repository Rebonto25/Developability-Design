"""Canonical current TAP flag definitions shared by all reporting code.

FlashTAP predicts TAP metric values; it does not define a second set of raw-score
flag thresholds.  Whenever this project reports a discrete flag from a FlashTAP
prediction, it must therefore apply the same current classical-TAP thresholds used
for a real-TAP value.  Keeping this lightweight module independent of FlashABB makes
the rule usable by CSV-only analysis jobs.
"""
from __future__ import annotations

from typing import Final

TAP_COLS: Final = ("PSH", "PPC", "PNC", "SFvCSP")

# (green/flag boundary, adjacent amber-zone width).  PSH is two-sided.
# Source: the current classical TAP implementation used by the SAbBox scoring
# container and mirrored previously in scripts/score_flashtap_manifest.py.
TAP_BOUNDARY_BANDS: Final = {
    "PSH": ((110.88, 110.88 - 95.82), (168.61, 204.59 - 168.61)),
    "PPC": ((1.34, 4.20 - 1.34),),
    "PNC": ((2.02, 4.43 - 2.02),),
    "SFvCSP": ((-6.04, -6.04 - (-35.70)),),
}

CANONICAL_THRESHOLD_TEXT: Final = (
    "current classical-TAP thresholds applied to both real-TAP and FlashTAP values: "
    "PSH green between 110.88 and 168.61 (red below 95.82 or above 204.59); "
    "PPC green below 1.34 (red above 4.20); PNC green below 2.02 "
    "(red above 4.43); SFvCSP green above -6.04 (red below -35.70)"
)


def assign_tap_flag(metric: str, value: float) -> str:
    """Return the canonical current classical-TAP green/amber/red label."""
    if metric == "PSH":
        if value < 95.82 or value > 204.59:
            return "red"
        if value <= 110.88 or value >= 168.61:
            return "amber"
        return "green"
    if metric == "PPC":
        return "red" if value > 4.20 else "amber" if value >= 1.34 else "green"
    if metric == "PNC":
        return "red" if value > 4.43 else "amber" if value >= 2.02 else "green"
    if metric == "SFvCSP":
        return "red" if value < -35.70 else "amber" if value <= -6.04 else "green"
    raise ValueError(f"unknown TAP metric: {metric}")


def is_tap_flagged(metric: str, value: float) -> bool:
    """Return whether a value is amber or red under canonical current TAP."""
    return assign_tap_flag(metric, value) != "green"
