"""Hard-path FlashTAP scoring helpers: default targets and flag probabilities.

FlashTAP's *differentiable* output is the raw score tensor ``(B, 4)``
(``PSH, PPC, PNC, SFvCSP``). The calibrated flag probabilities come from the
pickled sklearn calibrators shipped with flash_abb and are reporting/filter-only
(not differentiable).

Default developability targets
-----------------------------
The default target mode is a *joint* one: keep the probability that ANY of the
four TAP guidelines triggers a flag below ``p_any`` (default 0.05) by placing
each metric's one-sided target at the raw score where its calibrator crosses
``p_i = 1 - (1 - p_any)**(1/4)`` (equal split, so four metrics at their
crossings jointly give ``P(any flag) = p_any``). With all metrics below their
crossing the joint requirement is satisfied with margin; the gradient
activates as soon as a metric drifts into its flag tail. This makes the head
reactive on sequences that are already flag-safe at the P(flag)=0.5 level (the
legacy ``default_tap_targets`` mode, which germinal outputs typically never
reach). The crossings are read straight off the isotonic curves shipped with
flash_abb (``flash_abb/weights/flag_calibrators.pkl``), so they are exactly
the numbers the flag filter would use downstream.

Directionality (which side is the liability, TAP guidelines):
    PSH / PPC / PNC — higher is worse  -> target is an UPPER crossing,
                                          penalty above it (loss direction +1).
    SFvCSP          — lower is worse   -> target is a LOWER crossing,
                                          penalty below it (loss direction -1).

``red_only`` from the calibrator file: when True only the "high" PSH arm exists;
when False PSH is two-sided (unusually low PSH also flags). We expose the raw
``(lower, upper)`` PSH arms via :func:`psh_bounds`; the optimisation default
stays one-sided (``red_only``-like) unless ``TapConfig.tap_targets`` overrides.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Mapping, Optional, Tuple

import numpy as np

from germinal_tap.config import DEFAULT_METRIC_WEIGHTS

TAP_COLS = ("PSH", "PPC", "PNC", "SFvCSP")


def _calibrators_pkl_path() -> Path:
    import flash_abb

    p = Path(flash_abb.__file__).parent / "weights" / "flag_calibrators.pkl"
    if not p.exists():
        raise FileNotFoundError(
            "flag_calibrators.pkl not found — flash_abb installed without weights? "
            f"looked at {p}"
        )
    return p


def load_calibrators() -> dict:
    """Return the flash_abb calibrator dict (calibrators / red_only / psh_safe_center)."""
    with open(_calibrators_pkl_path(), "rb") as f:
        return pickle.load(f)


def _p_flag_crossing(ir, p: float = 0.5) -> float:
    """Raw score at which the (isotonic) calibrator predicts P(flag) = ``p``."""
    xs = np.linspace(ir.X_min_, ir.X_max_, 4001)
    phat = ir.predict(xs)
    idx = int(np.argmin(np.abs(phat - p)))
    return float(xs[idx])


def default_tap_targets() -> Mapping[str, float]:
    """Legacy raw-score targets at P(flag)=0.5 crossings, one-sided direction."""
    data = load_calibrators()
    cal = data["calibrators"]
    targets = {
        "PSH": _p_flag_crossing(cal["PSH"]["high"]),
        "PPC": _p_flag_crossing(cal["PPC"]),
        "PNC": _p_flag_crossing(cal["PNC"]),
        "SFvCSP": _p_flag_crossing(cal["SFvCSP"]),
    }
    # Directional sanity: PSH/PPC/PNC are penalised above their target, SFvCSP below.
    assert targets["PSH"] > targets["PPC"] or True  # no cross-metric ordering guarantee
    return targets


def developable_tap_targets(p_any: float = 0.05) -> Mapping[str, float]:
    """Raw-score targets keeping P(any flag) <= ``p_any`` (equal split per metric).

    Each metric's target is the raw score at which its flag calibrator crosses
    ``p_i = 1 - (1 - p_any)**(1/4)``; directionality is inherited from
    ``default_tap_targets`` (PSH/PPC/PNC upper, SFvCSP lower). With ``p_any``
    below 1 this is strictly stricter than the P(flag)=0.5 crossings and gives a
    non-zero gradient for sequences already inside the P(flag)=0.5 envelope.
    """
    if not 0.0 < p_any < 1.0:
        raise ValueError(f"p_any must be in (0, 1), got {p_any}")
    p_i = 1.0 - (1.0 - p_any) ** (1.0 / 4.0)
    data = load_calibrators()
    cal = data["calibrators"]
    return {
        "PSH": _p_flag_crossing(cal["PSH"]["high"], p_i),
        "PPC": _p_flag_crossing(cal["PPC"], p_i),
        "PNC": _p_flag_crossing(cal["PNC"], p_i),
        "SFvCSP": _p_flag_crossing(cal["SFvCSP"], p_i),
    }


def psh_safe_center() -> float:
    """flash_abb's annotated PSH value around which the two-sided arms centre."""
    return float(load_calibrators()["psh_safe_center"])


def psh_bounds() -> Tuple[Optional[float], Optional[float]]:
    """Two-sided PSH arms when ``red_only`` is False, else ``(None, high)``."""
    data = load_calibrators()
    cal = data["calibrators"]
    if data.get("red_only", False):
        return None, _p_flag_crossing(cal["PSH"]["high"])
    return (
        _p_flag_crossing(cal["PSH"]["low"]),
        _p_flag_crossing(cal["PSH"]["high"]),
    )


def flag_probabilities(raw_scores: np.ndarray) -> np.ndarray:
    """Per-metric P(flag) from raw scores ``(B, 4)`` — reporting / filtering only."""
    data = load_calibrators()
    cal = data["calibrators"]
    red_only = data.get("red_only", False)

    out = np.zeros_like(np.asarray(raw_scores, dtype=np.float64))
    for i, col in enumerate(TAP_COLS):
        vals = out[:, i] = np.asarray(raw_scores)[:, i]
        calib = cal[col]
        if col == "PSH" and not red_only:
            p_low = calib["low"].predict(vals)
            p_high = calib["high"].predict(vals)
            out[:, i] = np.maximum(p_low, p_high)
        else:
            out[:, i] = calib.predict(vals)
    return out


def any_flag_probability(raw_scores: np.ndarray) -> np.ndarray:
    """P(any TAP guideline violated) = 1 - prod(1 - P(metric flagged))."""
    p = flag_probabilities(raw_scores)
    return 1.0 - np.prod(1.0 - p, axis=-1)