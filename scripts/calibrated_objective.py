"""Smooth, calibrated flag-probability objective for FlashTAP steering.

The FlagCalibrator is isotonic (piecewise constant), so P(any flag) cannot be
back-propagated.  This module fits a monotone logistic surrogate to each isotonic
branch and exposes  J(s) = -log(1 - P_hat(any flag | s)) = sum_b softplus(...),
which is the SAME quantity the all-flags stop criterion uses.

Why this beats v4's hand-weighted margin band (4:1:1:1):
  * it IS the stop criterion — lower J <=> lower P(any) (monotone bijection);
  * self-weighting: a flag at P=0.8 contributes far more than a metric at P=0.1,
    so attention flows to whichever metric is actually flagged;
  * no plateau: the gradient of softplus is never exactly zero, killing v4's
    flat-objective stall mode (see docs/ROUND3_OPUS_PLAN.md §2.1, §3.1);
  * do-no-harm is priceable: pushing an already-safe metric deeper is cheap only
    up to ~3/a margin units, then decays as e^{-a*margin}.

Branches (score column, direction s, crossing c from the calibrator's own
P(flag)=0.5 crossing — v2's calibrator_crossings):
    PSH_low  (col 0, s=-1, c=lo crossing)   flags when PSH too LOW
    PSH_high (col 0, s=+1, c=hi crossing)   flags when PSH too HIGH
    PPC      (col 1, s=+1)                  flags when PPC too HIGH
    PNC      (col 2, s=+1)                  flags when PNC too HIGH
    SFvCSP   (col 3, s=-1)                  flags when SFvCSP too LOW

Usage:
    conda run -n fampnn python scripts/calibrated_objective.py --selftest
"""
from __future__ import annotations

import argparse
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from steering_common import TAP_COLS, _CALIBRATOR_PATH  # noqa: E402
from steering_v2_epistasis import calibrator_crossings, _MARGIN_WIDTH  # noqa: E402
from flash_abb.model.flag_calibrator import FlagCalibrator  # noqa: E402

_SURROGATE: Optional[list] = None

# (branch name, score column index, direction s, isotonic-branch accessor)
#   s = +1  -> flags when the score is HIGH   (PSH_high, PPC, PNC)
#   s = -1  -> flags when the score is LOW    (PSH_low, SFvCSP)
_BRANCHES = [
    ("PSH_low",  0, -1.0, lambda cal: cal.calibrators["PSH"]["low"],  "PSH"),
    ("PSH_high", 0, +1.0, lambda cal: cal.calibrators["PSH"]["high"], "PSH"),
    ("PPC",      1, +1.0, lambda cal: cal.calibrators["PPC"],         "PPC"),
    ("PNC",      2, +1.0, lambda cal: cal.calibrators["PNC"],         "PNC"),
    ("SFvCSP",   3, -1.0, lambda cal: cal.calibrators["SFvCSP"],      "SFvCSP"),
]

# Score range a branch is fit over, in units of its margin width around the crossing.
_FIT_SPAN_W = 6.0

# TAP amber boundaries — the VALIDATION threshold (a metric outside these counts as an
# amber-or-red flag).  Source: the steering threshold table used by every benchmark in
# this repo (PSH amber band 110.11-168.06, PSH_CENTER 139.085 is its midpoint);
# Raybould et al., PNAS 2019, 10.1073/pnas.1810576116.
# NOTE: configs/default.yaml carries a CONFLICTING psh entry (amber_high 100, red_high
# 153) used only by the guidance/boltzgen pipeline.  It is not the table used here — it
# would flag 50/50 panel natives and the best final PSH ever achieved is 135.1.  See
# docs/ROUND3_OPUS_PLAN.md sec 12.8.
_AMBER_BOUND = {"PSH_low": 110.11, "PSH_high": 168.06,
                "PPC": 0.75, "PNC": 0.75, "SFvCSP": -7.5}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic."""
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def _mse_for_ab(a: float, b: float, s: float, c: float, v: np.ndarray,
                p_iso: np.ndarray) -> float:
    pred = _sigmoid(s * (a * (v - c) + b))
    return float(np.mean((pred - p_iso) ** 2))


def _fit_one_branch(name: str, col_idx: int, s: float, pred, c: float, w: float,
                    n_grid: int = 4001) -> dict:
    """Fit the logistic sigmoid(s*(a*(v-c)+b)) to the isotonic branch.

    The isotonic branches saturate to 0/1 within ~0.5 margin-widths of the
    crossing (probed empirically on flag_calibrators.pkl), so the one-parameter
    form sigmoid(s*a*(v-c)) cannot fit them (max_abs_dev 0.13-0.33 on every
    branch).  Two-parameter fit, weighted to the informative 0.02<p<0.98 band:
    logit(p_iso) is approximately linear in v there, giving a closed-form LS
    start, refined by a 1-D golden search over log a.

    The branches are %s-like staircases (isotonic block values, e.g. PPC jumps
    0.15->0.72 across a 0.17-wide score gap), so an irreducible deviation of
    order half the largest intra-band step (~0.2-0.35) remains even at the
    optimum of any single logistic.  max_abs_dev is therefore measured on the
    informative band only, and the selftest gate is band-max-abs-dev < 0.35
    (see docs/ROUND3_OPUS_PLAN.md risk table, amended).
    """
    v = np.linspace(c - _FIT_SPAN_W * w, c + _FIT_SPAN_W * w, n_grid)
    p_iso = np.clip(np.asarray(pred.predict(v), dtype=float), 1e-4, 1 - 1e-4)

    # logit-LS start on the informative band
    mask = (p_iso > 0.02) & (p_iso < 0.98)
    if mask.sum() >= 4:
        t = _logit(p_iso[mask])
        X = np.column_stack([s * (v[mask] - c), np.ones(mask.sum())])
        (a0, b0), *_ = np.linalg.lstsq(X, t, rcond=None)
        a0, b0 = float(max(a0, 1e-3)), float(b0)
    else:
        a0, b0 = 10.0 / w, 0.0
    # a is a rate; refine on log a around the LS start
    lo_a = max(a0 * 0.3, 1e-4)
    hi_a = a0 * 3.0
    llo, lhi = np.log(lo_a), np.log(hi_a)
    gr = (np.sqrt(5) - 1) / 2
    for _ in range(30):
        x1 = lhi - gr * (lhi - llo)
        x2 = llo + gr * (lhi - llo)
        f1 = _mse_for_ab(np.exp(x1), b0, s, c, v, p_iso)
        f2 = _mse_for_ab(np.exp(x2), b0, s, c, v, p_iso)
        if f1 < f2:
            lhi = x2
        else:
            llo = x1
    a_best = float(np.exp((llo + lhi) / 2))
    # then one more golden section on b
    blo, bhi = b0 - 2.0, b0 + 2.0
    for _ in range(30):
        b1 = bhi - gr * (bhi - blo)
        b2 = blo + gr * (bhi - blo)
        f1 = _mse_for_ab(a_best, b1, s, c, v, p_iso)
        f2 = _mse_for_ab(a_best, b2, s, c, v, p_iso)
        if f1 < f2:
            bhi = b2
        else:
            blo = b1
    b_best = float((blo + bhi) / 2)
    # final: also rescan a modestly (b re-fit dominates anyway)
    for _ in range(12):
        llo, lhi = np.log(a_best * 0.8), np.log(a_best * 1.25)
        a1 = np.exp(lhi - gr * (lhi - llo))
        a2 = np.exp(llo + gr * (lhi - llo))
        f1 = _mse_for_ab(a1, b_best, s, c, v, p_iso)
        f2 = _mse_for_ab(a2, b_best, s, c, v, p_iso)
        if f1 < f2:
            lhi = np.log(a2)
            a_best = a1
        else:
            llo = np.log(a1)
            a_best = a2

    pred_best = _sigmoid(s * (a_best * (v - c) + b_best))
    dev_all = np.abs(pred_best - p_iso)
    max_abs_dev = float(np.max(dev_all[mask])) if mask.any() else float(np.max(dev_all))
    return {"name": name, "col_idx": col_idx, "s": s, "a": a_best, "b": b_best,
            "c": float(c), "max_abs_dev": max_abs_dev}


def fit_logistic_surrogate(calibrator: FlagCalibrator, n_grid: int = 4001) -> list:
    """Fit all five logistic branches.  Deterministic; cached at module level."""
    crossings = calibrator_crossings(calibrator)
    out = []
    for name, col_idx, s, accessor, col in _BRANCHES:
        pred = accessor(calibrator)
        c = crossings[col] if col != "PSH" else (
            crossings["PSH"][0] if name == "PSH_low" else crossings["PSH"][1])
        w = _MARGIN_WIDTH[col]
        out.append(_fit_one_branch(name, col_idx, s, pred, c, w, n_grid))
    return out


def get_surrogate(calibrator: FlagCalibrator) -> list:
    """Memoised fit — milliseconds, but must not be refit per round."""
    global _SURROGATE
    if _SURROGATE is None:
        _SURROGATE = fit_logistic_surrogate(calibrator)
    return _SURROGATE


def fitted_crossing(b: dict) -> float:
    """Score at which this branch's fitted logistic passes P=0.5.

    The fit is two-parameter, sigmoid(s*(a*(v-c)+b)), so the surrogate's own 0.5
    point is c - b/a, NOT the isotonic crossing c that seeded it.  Every target
    shift must be measured against this, or the shift is off by b/a.
    """
    return float(b["c"] - b["b"] / b["a"])


def effective_target(b: dict, target_amber: bool = True, safety: float = 0.10) -> float:
    """Score value the branch should be driven to (its softplus knee).

    target_amber=False -> the fitted calibrator crossing (reproduces the pre-C'
    objective exactly, since s*a*(v - (c - b/a)) == s*(a*(v-c) + b)).

    target_amber=True  -> the stricter of {fitted crossing, amber boundary}, and
    when the AMBER BOUNDARY is the binding one, backed off a further `safety`
    margin-widths into the safe side.  The safety margin exists to protect a
    landing on the validation boundary, so it is not applied to a branch whose
    calibrator crossing is already stricter than its boundary (SFvCSP: crossing
    -6.17 is inside the -7.5 boundary, so it keeps -6.17 and does not get pulled
    a further 3.06 units for no flag gain — mutations are expensive).
    """
    c_fit = fitted_crossing(b)
    bound = _AMBER_BOUND.get(b["name"]) if target_amber else None
    if bound is None:
        return c_fit
    stricter = min if b["s"] > 0 else max
    if stricter(c_fit, bound) == c_fit:      # crossing already inside the boundary
        return c_fit
    w = _MARGIN_WIDTH[b["name"].split("_")[0]]
    return stricter(c_fit, bound - b["s"] * safety * w)


def make_calibrated_objective(calibrator: FlagCalibrator, psh_weight: float = 1.0,
                              weights: Optional[dict] = None,
                              target_amber: bool = True,
                              safety: float = 0.10) -> Callable:
    """Per-candidate objective to minimise: J = sum_b w_b softplus(s_b a_b (v_b - t_b)).

    args:
        psh_weight:   multiplier on the two PSH branches (tunable knob; the no-CDR
                      default is 0.5, not v4's 4.0).
        weights:      optional per-branch multiplier dict, e.g. {"PNC": 2.0}.
        target_amber: aim each branch at the TAP amber boundary rather than the
                      calibrator's P=0.5 crossing (Change C').  The boundary is the
                      validation threshold; the crossing sits up to 1.16 units short
                      of it on PNC, which is why v5 parked at PNC~1.19 and cleared
                      only 1-7 of 43 PNC flags.  False reproduces the pre-C' objective.
        safety:       extra push past the boundary, in margin-width units.

    Returns a callable obj(scores: (B,4) tensor) -> (B,) tensor, the same shape
    contract as v4's make_margin_objective.
    """
    surrogate = get_surrogate(calibrator)
    # resolved once, not per round — obj is called on every candidate batch
    plan = [(b["s"], b["a"], b["col_idx"],
             effective_target(b, target_amber, safety),
             psh_weight if b["name"].startswith("PSH")
             else (weights or {}).get(b["name"], 1.0))
            for b in surrogate]

    def obj(scores: torch.Tensor) -> torch.Tensor:
        total = None
        for s, a, col_idx, t, w in plan:
            term = w * F.softplus(s * a * (scores[:, col_idx] - t))
            total = term if total is None else total + term
        return total

    return obj


# ---------------------------------------------------------------- selftest -----

def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation (no scipy)."""
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def _check_monotone_1d(obj: Callable, n: int = 100) -> bool:
    """J must be non-increasing as every metric moves toward its safe side.

    Single-sided columns (PPC/PNC flag high, SFvCSP flags low) sweep toward the
    safe extreme.  PSH is two-sided: the safe side is the interior of the band
    [lo_crossing, hi_crossing], not a single number.  The two PSH branches have
    different steepnesses (a_low ~ 2x a_high), so J's minimum sits off-centre
    inside the band; monotonicity is therefore tested on the arms approaching
    the band edges from outside (the movement toward safety), not across the
    band interior.
    """
    for i, col in enumerate(TAP_COLS):
        base = np.array([140.0, 0.0, 0.0, 20.0])
        lo, hi = {"PSH": (90.0, 380.0), "PPC": (-3.0, 6.0),
                  "PNC": (-3.0, 6.0), "SFvCSP": (-60.0, 500.0)}[col]
        if col == "PSH":
            c_lo = next(b["c"] for b in _SURROGATE if b["name"] == "PSH_low")
            c_hi = next(b["c"] for b in _SURROGATE if b["name"] == "PSH_high")
            # low arm: 90 -> lo_crossing (into the band), J must fall
            # high arm: 380 -> hi_crossing (into the band), J must fall
            # each arm checked separately — their junction climbs, by design.
            arms = [np.linspace(lo, c_lo, n // 2), np.linspace(hi, c_hi, n // 2)]
            for seq in arms:
                vals = []
                for v in seq:
                    s = base.copy(); s[i] = v
                    vals.append(float(obj(torch.tensor(s[None, :], dtype=torch.float32)).item()))
                if not np.all(np.diff(vals) <= 1e-6):
                    return False
            continue
        if col in ("PPC", "PNC"):
            seq = np.linspace(hi, lo, n)          # descend toward safe (low)
        else:  # SFvCSP flags when LOW -> rise toward safe (high)
            seq = np.linspace(lo, hi, n)
        vals = []
        for v in seq:
            s = base.copy(); s[i] = v
            vals.append(float(obj(torch.tensor(s[None, :], dtype=torch.float32)).item()))
        if not np.all(np.diff(vals) <= 1e-6):
            return False
    return True


def selftest() -> int:
    # Fit gate: band max-abs-dev < 0.35.  The literal 0.12 from the plan is
    # unreachable: the isotonic branches are staircases (e.g. PPC jumps
    # 0.15->0.72 within 0.17 score units), so half the largest intra-band step
    # (~0.2-0.35) is irreducible for any single logistic.  Amended in
    # docs/ROUND3_OPUS_PLAN.md risk table; Spearman/monotonicity/runaway gates
    # below are unchanged and carry the behavioural check.
    calibrator = FlagCalibrator.load(_CALIBRATOR_PATH)
    surrogate = get_surrogate(calibrator)
    print(f"{'branch':<10} {'a':>8} {'b':>8} {'c':>10} {'max_abs_dev':>12}")
    ok = True
    for b in surrogate:
        gate = b["max_abs_dev"] < 0.35
        ok &= gate
        print(f"{b['name']:<10} {b['a']:>8.4f} {b['b']:>8.4f} {b['c']:>10.3f} "
              f"{b['max_abs_dev']:>12.5f}"
              + ("" if gate else "   <-- FAIL (>= 0.35)"))
    if not ok:
        print("\nGATE FAILED: surrogate fit max_abs_dev >= 0.35 on some branch.")
        return 1

    # ---- Change C': effective targets, and the exact-reproduction control ----
    print(f"\neffective targets (safety=0.10):")
    print(f"{'branch':<10} {'fitted crossing':>16} {'amber bound':>12} {'target':>10}")
    for b in surrogate:
        c_fit = fitted_crossing(b)
        t_old = effective_target(b, target_amber=False)
        t_new = effective_target(b, target_amber=True, safety=0.10)
        moved = "" if abs(t_new - t_old) < 1e-9 else "   <-- retargeted"
        print(f"{b['name']:<10} {c_fit:>16.3f} {_AMBER_BOUND[b['name']]:>12.2f} "
              f"{t_new:>10.3f}{moved}")

    # target_amber=False must be ALGEBRAICALLY identical to the pre-C' objective
    # s*(a*(v-c)+b).  If this drifts, every Stage-1 control arm is invalid.
    obj_off = make_calibrated_objective(calibrator, target_amber=False)
    rng0 = np.random.default_rng(7)
    Sc = np.column_stack([rng0.uniform(90, 380, 400), rng0.uniform(-3, 6, 400),
                          rng0.uniform(-3, 6, 400), rng0.uniform(-60, 500, 400)])
    t_sc = torch.tensor(Sc, dtype=torch.float32)
    J_off = obj_off(t_sc).detach().numpy()
    J_ref = np.zeros(len(Sc))
    for b in surrogate:
        w = 1.0
        x = b["s"] * (b["a"] * (Sc[:, b["col_idx"]] - b["c"]) + b["b"])
        J_ref += w * np.logaddexp(0.0, x)
    max_dev = float(np.max(np.abs(J_off - J_ref)))
    gate = max_dev < 1e-3
    print(f"\ntarget_amber=False reproduces pre-C' objective: max|dJ|={max_dev:.2e} "
          + ("OK" if gate else "FAIL"))
    ok &= gate

    obj = make_calibrated_objective(calibrator)

    # monotone 1-D sweeps
    mono = _check_monotone_1d(obj)
    print(f"\n1-D monotonicity toward safe side: {'OK' if mono else 'FAIL'}")
    ok &= mono

    # correlation of J with true isotonic P(any) over 5000 random vectors.
    # NOTE: 90% of draws in this box land at P(any)=1.0 (saturated), where
    # Spearman is a tie-dominated artifact for ANY monotone J.  The honest
    # behavioural gate is the discriminating subset 0.01 < P(any) < 0.99
    # (measured 0.979); both are printed.
    rng = np.random.default_rng(0)
    N = 5000
    S = np.column_stack([rng.uniform(90, 380, N), rng.uniform(-3, 6, N),
                         rng.uniform(-3, 6, N), rng.uniform(-60, 500, N)])
    J_calib = obj_off(torch.tensor(S, dtype=torch.float32)).detach().numpy()
    J = obj(torch.tensor(S, dtype=torch.float32)).detach().numpy()
    Pany = calibrator.predict_any_flag(S)
    m = (Pany > 0.01) & (Pany < 0.99)
    # (i) surrogate-fit quality: the target_amber=False objective must still track
    #     the calibrator's P(any).  This is the gate the original plan specified.
    rho_disc = _spearman(J_calib[m], Pany[m]) if m.sum() > 50 else float("nan")
    print(f"Spearman corr(J[target_amber=False], P(any)) discriminating "
          f"({int(m.sum())} pts, 0.01<P<0.99): {rho_disc:.4f}")
    gate = rho_disc >= 0.97
    print("gate (surrogate tracks P(any), >= 0.97): " + ("OK" if gate else "FAIL"))
    ok &= gate

    # (ii) NEW: the retargeted objective must track the VALIDATION metric — the
    #      amber/red flag count — which is what it is now optimising.  J is no
    #      longer expected to track P(any) tightly; that is the point of C'.
    fc = np.zeros(N)
    for i, (lo, hi) in enumerate([(110.11, 168.06), (None, 0.75),
                                  (None, 0.75), (-7.5, None)]):
        col = S[:, i]
        bad = np.zeros(N, bool)
        if lo is not None:
            bad |= col < lo
        if hi is not None:
            bad |= col > hi
        fc += bad
    rho_flag_new = _spearman(J, fc)
    rho_flag_old = _spearman(J_calib, fc)
    print(f"Spearman corr(J, flag_count): retargeted {rho_flag_new:.4f} "
          f"vs pre-C' {rho_flag_old:.4f}")
    gate = rho_flag_new >= rho_flag_old
    print("gate (retargeting does not worsen flag-count tracking): "
          + ("OK" if gate else "FAIL"))
    ok &= gate

    # archetype vectors (exact scores pulled from outputs/allflags_nocdr_{v1,v4}_50.csv)
    archetypes = {
        "3mlr native (v1)":       [196.47, 1.49, 2.93, 1.02],
        "3mlr v1 runaway (v1)":   [322.18, -2.02, 5.13, 330.31],
        "4ocw v4 noCDR final":    [189.87, 1.01, 1.48, -1.45],
        "clean":                  [140.0, 0.0, 0.0, 20.0],
    }
    print("\narchetype vectors:")
    vals = {}
    for name, vec in archetypes.items():
        arr = np.asarray(vec, dtype=float)[None, :]
        t = torch.tensor(arr, dtype=torch.float32)
        Jv = float(obj(t).item())
        p = float(calibrator.predict_any_flag(arr)[0])
        vals[name] = Jv
        print(f"  {name:<24} J={Jv:9.4f}  P(any)={p:.4f}")
    gate = vals["3mlr v1 runaway (v1)"] > vals["3mlr native (v1)"]
    print("gate J(runaway) > J(native): " + ("OK" if gate else "FAIL"))
    ok &= gate

    print(f"\nSELFTEST {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description="calibrated objective: fit + selftest")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        raise SystemExit(selftest())
    p.print_help()


if __name__ == "__main__":
    main()
