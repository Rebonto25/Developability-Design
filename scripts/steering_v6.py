#!/usr/bin/env python
"""v6: scan -> joint minimax selection -> batch apply -> rescan, with restarts.

Designed against measured landscape properties (scripts/diag_search_landscape.py,
scripts/diag_metric_additivity.py), all on the framework-only task:

  1. Improving single moves are ABUNDANT: 55% of 3401 framework singles lower the
     objective on 4ocw.  Pool quality is therefore not the bottleneck -- the pool the
     old optimiser built already captured 99% of the best single's improvement even
     though the gradient ranks singles terribly (Spearman 0.159, true best at rank
     106).  => Stop paying for gradient calls to rank singles; sample the scan
     instead, and spend the budget on picking sets well.

  2. NO single mutation lowers the flag count (0/3401 on 4ocw).  Flags fall only to
     COORDINATED sets.  => One-at-a-time greedy on a scalar objective is the wrong
     move generator.

  3. Metric deltas ADD for small sets and SATURATE for large ones: pair R^2 0.67-0.99
     with slope ~0.9, quad R^2 down to -0.39 with slope 0.44 (worst on PSH/PNC).
     => A linear model over one scan is trustworthy for ~4-8 mutations at a time,
     not for 30.  Select a batch jointly, apply it, then RE-SCAN (re-linearise).

  4. Runs are strongly complementary: across 28 framework-only runs, 115/134 native
     flags were cleared by SOME run, but the best single run leaves 60.  Best-of-K
     restarts recovers 60 -> ~45 (K=16).  => restarts.

     A MERGE step (union complementary restart solutions) was built on this same
     observation and has been REMOVED: measured, it lowered the flag count on 0 of 62
     antibodies, was worse on 22, and changed the outcome on 1 of 10 in the controlled
     ablation.  Restart solutions overlap in the positions that matter, so their union
     is not complementary in practice.  Prune repairs the damage, which is why the
     final numbers never revealed it.

MEASURED DEAD ENDS, kept out of the code so they are not rebuilt:
  * merge (above).
  * pair-dropping in prune (`max_drop=2`): 0/10 antibodies changed.
  * gradient-ranked candidate selection: see scan_mode below -- loses to a uniform
    draw at EVERY measurement budget from 10 to 600 candidates per round.

Objective is CHEBYSHEV (minimax) on normalised constraint violation, not a sum:
a sum lets one metric be traded away for another, which is exactly how earlier
versions introduced SFvCSP flags while chasing PSH.  Minimax cannot.

Usage:
    python scripts/steering_v6.py --pdb 4ocw --exclude_cdr
"""
from __future__ import annotations

import argparse
import itertools
import random
from dataclasses import dataclass, asdict
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from steering_common import (DEVICE, TAP_COLS, _CALIBRATOR_PATH, _apply_batch,  # noqa: E402
                             _apply_mutation, _cdr_positions_no_sep,
                             _default_chunk_size, _gradient_improvement, _mut_str,
                             _run_tap, _run_tap_chunked, load_model_pair)
from steering_v5 import flag_count, _AMBER  # noqa: E402
from atomic_append import append_csv_row  # noqa: E402

AAS = list("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class SteerConfig:
    """The flags-vs-mutations tradeoff, made explicit.

    The objective is  soft_flag_count(scores) + mut_penalty * n_mutations.

    `mut_penalty` is denominated in FLAGS PER MUTATION, so it reads directly as
    "how many mutations am I willing to spend to clear one flag":
        0.100 -> up to  10 mutations per flag   (very frugal)
        0.020 -> up to  50                      (balanced)
        0.010 -> up to 100 (default)            (flag-hungry; clearing dominates)
        0.000 -> unlimited                      (pure flag minimisation)

    Why not lexicographic (flags, then mutations)?  Measured: it makes "do nothing"
    optimal whenever the flag count cannot be reduced, so v5 s2base returned the
    NATIVE SEQUENCE UNCHANGED on 14/50 antibodies (28%) and thereby reported a
    flattering 2.4 mean mutations while clearing almost nothing.  A soft flag count
    plus a linear mutation price cannot do that: partial progress toward a boundary
    still lowers the score, so the search keeps working, and pointless mutations
    still cost.  Mutations are then minimised properly in the prune phase, which
    drops any mutation that is not holding a flag down.
    """
    target_flags: int = 0          # stop as soon as this many flags remain
    mut_penalty: float = 0.01      # flags per mutation (see above)
    max_mutations: int = 0         # hard cap; 0 = uncapped
    n_restarts: int = 4
    batch_k: int = 6
    scan_size: int = 600           # singles measured per round; >= the space = exhaustive
    scan_bias: float = 0.0         # 0 = uniform sampling; >0 favours positions that
                                   # MEASURED well in earlier rounds (see optimise_one)
    scan_mode: str = "random"      # "random" | "gradient". KEEP THIS "random".
                                   # "gradient" is retained ONLY as the negative
                                   # control that produced the finding: at matched
                                   # budget it loses to a uniform draw at every
                                   # scan_size tested (10/25/50/100/300/600 ->
                                   # 22v20, 21v14, 17v12, 12v10, 9v7, 8v6 flags).
                                   # A deterministic ranker re-proposes the same
                                   # candidates and stalls; see optimise_one.
    max_rounds: int = 16
    stop_on_safe: bool = False     # stop/select on the safety-inset box, not the true
                                   # amber box -- see safe_flag_count()
    do_prune: bool = True          # phase 2: minimise mutations at fixed flag count
    subset_audit: bool = False     # instrumentation only; see _minimal_clearing_subset

    def score(self, cost: float, n_muts: int) -> float:
        return float(cost) + self.mut_penalty * n_muts

# normalisation for the minimax objective: how far outside the box counts as "1".
# TAP margin widths, as used since v2.
_W = {"PSH": 29.0, "PPC": 4.22, "PNC": 4.42, "SFvCSP": 30.6}
_WV = np.array([_W[c] for c in TAP_COLS])
_LO = np.array([(-np.inf if lo is None else lo) for lo, _hi in _AMBER])
_HI = np.array([(np.inf if hi is None else hi) for _lo, hi in _AMBER])
# aim slightly INSIDE the box so surrogate noise does not leave us on the boundary
_SAFETY = 0.02
# width (in margin-widths) of the band over which the soft flag count ramps 0->1
_EPS = 0.15


# FlashTAP FlagCalibrator P(flag)=0.5 crossings, i.e. where the SURROGATE thinks the
# flag boundary is.  These are what v1/v4/v5 objectives aim at; they do not coincide
# with the TAP amber boundaries the design is SCORED against, which is the mismatch
# diagnosed in the paper (PNC crossing 1.910 vs amber 0.75).
_CROSS_LO = np.array([109.127890625, -np.inf, -np.inf, -6.166828801724145])
_CROSS_HI = np.array([170.45358886718753, 1.220703125, 1.9097654658119634, np.inf])


def set_objective_target(target: str = "amber") -> None:
    """Aim the cost at the TAP amber boundary (default) or the calibrator crossing.

    This exists to ISOLATE the retarget.  v6 changed several things at once relative to
    v5 -- batching, pruning, the capped Chebyshev cost AND the target -- so the paper
    cannot attribute its gain to the threshold fix without running v6 with only the
    target reverted.  "calibrator" does exactly that, leaving everything else v6.
    """
    global _LO, _HI
    if target == "calibrator":
        _LO, _HI = _CROSS_LO.copy(), _CROSS_HI.copy()
    elif target == "amber":
        _LO = np.array([(-np.inf if lo is None else lo) for lo, _hi in _AMBER])
        _HI = np.array([(np.inf if hi is None else hi) for _lo, hi in _AMBER])
    else:
        raise ValueError(target)


def set_margins(safety: float = None, eps: float = None) -> None:
    """Override the cost-shaping constants (see --safety / --eps).

    Both were hardcoded and never swept.  They are module-level because
    ``violations``/``chebyshev`` are called from several places that do not carry a
    config; setting them once in ``main`` before any search starts keeps that.
    """
    global _SAFETY, _EPS
    if safety is not None:
        _SAFETY = float(safety)
        # FEASIBILITY GUARD.  PPC and PNC are non-negative quantities bounded above at
        # 0.75, with margin widths 4.22 and 4.42.  The inset target is
        # 0.75 - safety*width, which goes NEGATIVE at safety >= 0.178 (PPC) and
        # >= 0.170 (PNC) -- i.e. unreachable by any sequence.  A search aimed there can
        # never satisfy the metric, so with --stop_on_safe it runs to max_rounds and
        # burns mutations chasing an impossible target.  Warn loudly rather than fail,
        # since PSH/SFvCSP remain perfectly feasible and someone may want that.
        for name, w, hi in (("PPC", _W["PPC"], 0.75), ("PNC", _W["PNC"], 0.75)):
            tgt = hi - _SAFETY * w
            if tgt <= 0.0:
                print(f"  WARNING: safety={_SAFETY} puts the {name} target at {tgt:.3f} "
                      f"(<= 0, unreachable). Max useful safety for {name} is "
                      f"{hi / w:.3f}.")
    if eps is not None:
        _EPS = float(eps)


def violations(v: np.ndarray) -> np.ndarray:
    """Per-metric normalised constraint violation; 0 when inside the amber box."""
    v = np.atleast_2d(v)
    lo_pen = np.maximum(0.0, (_LO + _SAFETY * _WV) - v) / _WV
    hi_pen = np.maximum(0.0, v - (_HI - _SAFETY * _WV)) / _WV
    return np.maximum(lo_pen, hi_pen)


def safe_flag_count(v: np.ndarray) -> int:
    """Flags counted against the SAFETY-INSET box rather than the true amber box.

    Why this exists.  `_SAFETY` shifts the *cost target* inside the boundary, but on
    its own it can never buy margin, because both places that decide when to stop key
    on the TRUE boundary: the round loop exits at `flag_count <= target_flags`, and
    batch selection prefers any candidate that lowers `flag_count`.  So the search
    halts the moment the real flag count hits zero, leaving solutions sitting on the
    line -- measured margins as thin as 0.0056 PSH units against a 168.06 boundary.

    Substituting this counter for `flag_count` in those two places makes the search
    run against tightened boundaries while results are still SCORED against the real
    ones.  At _SAFETY=0 it is identical to `flag_count`.
    """
    return int((violations(np.atleast_2d(v))[0] > 0).sum())


def chebyshev(v: np.ndarray) -> np.ndarray:
    """Cost aligned with the FLAG COUNT, not with violation magnitude.

    Pure minimax fails here: it minimises the single worst violation, so while PSH
    sits at violation 1.45 there is no pressure at all against pushing SFvCSP from
    inside the box to violation 0.19 -- which is a new flag.  Measured on 4ocw: the
    first minimax batch fixed PPC and PSH but drove SFvCSP +1.68 -> -13.30.

    So the integer part is the number of violated metrics (clearing one is always
    worth more than any magnitude gain, and introducing one always costs more), and
    the fractional part is a bounded measure of how far outside the box we still are,
    to give the search a gradient inside each integer level.
    """
    x = violations(v)
    # Per-metric contribution CAPPED at 1: a metric one margin-width or more outside
    # the box already costs a full flag, so pushing it from 2.1 to 1.9 earns nothing,
    # while a metric just outside is worth chasing.  The sum is then a smooth
    # relaxation of the flag count itself (0 inside, 1 fully outside).
    #
    # This matters: on 4ocw the best prior run reached 1 flag in 8 mutations by
    # ABANDONING PSH (228, hopeless framework-only) and clearing PPC and PNC instead.
    # A max-violation cost does the opposite -- it spends every mutation on PSH
    # because PSH is the largest violation -- and lands on 3 flags.  Capping makes
    # "clear the achievable metrics first" the optimal play, which is what the flag
    # count actually rewards.  A small residual slope past 1 keeps a hopeless metric
    # from being entirely invisible.
    # `_EPS` sets how sharply this approximates the true flag count.  Normalising by
    # margin width alone is far too soft: a PPC of 1.24 against a 0.75 boundary is
    # only 0.14 margin-widths out, yet it is a FULL flag, so an uncapped cost treats
    # two real flags as worth less than a small PSH nudge.  Dividing by _EPS first
    # means any violation beyond ~0.15 margin-widths already costs ~1, and the
    # gradient lives where it is useful: just outside the boundary.
    capped = np.minimum(x / _EPS, 1.0) + 0.05 * np.maximum(0.0, x - _EPS)
    return capped.sum(axis=1)


def _score(encoder, head, seqs, device, chunk=None):
    """Batched FlashTAP scoring; chunk size defaults to a device-appropriate one
    (see `_default_chunk_size`) rather than a single fixed value, since CPU and GPU
    have opposite throughput shapes -- same scores either way."""
    eff_chunk = chunk if chunk is not None else _default_chunk_size(device)
    scores = _run_tap_chunked(encoder, head, seqs, device, chunk=chunk)
    return scores.cpu().numpy(), int(np.ceil(len(seqs) / eff_chunk))


def _select_batch(base: np.ndarray, deltas: np.ndarray, muts: list, k: int,
                  used_pos: set) -> list:
    """Greedy joint selection under the linear model, minimising Chebyshev violation.

    Adds one mutation at a time but scores each candidate by its effect on the FULL
    predicted vector, so the choice is made against whichever metric is currently
    worst rather than against a fixed weighting.  Distinct positions only (the
    linear model has nothing to say about two changes at one site).
    """
    chosen, cur, pos_taken = [], base.copy(), set(used_pos)
    for _ in range(k):
        cand = [j for j in range(len(muts)) if muts[j][3] not in pos_taken]
        if not cand:
            break
        pred = cur[None, :] + deltas[cand]
        cost = chebyshev(pred)
        best = int(np.argmin(cost))
        if cost[best] >= chebyshev(cur[None, :])[0] - 1e-9 and chosen:
            break                      # no further predicted progress
        j = cand[best]
        chosen.append(j)
        cur = cur + deltas[j]
        pos_taken.add(muts[j][3])
    return chosen


_GRAD_OBJ = None


def _grad_objective():
    """Differentiable objective used ONLY to produce the gradient prefilter ranking
    under scan_mode='gradient'.  The search proper never touches it -- batch
    selection always runs on MEASURED deltas under `chebyshev`.  Built lazily and
    cached so the calibrator is loaded at most once per process.

    Matches what v1/v5 differentiate through, so the comparison is against the
    gradient as those versions actually use it, not a strawman.
    """
    global _GRAD_OBJ
    if _GRAD_OBJ is None:
        from calibrated_objective import make_calibrated_objective
        from flash_abb.model.flag_calibrator import FlagCalibrator
        _GRAD_OBJ = make_calibrated_objective(
            FlagCalibrator.load(_CALIBRATOR_PATH), psh_weight=0.5,
            target_amber=True, safety=0.10)
    return _GRAD_OBJ


def _minimal_clearing_subset(encoder, head, base_seq, muts, sel, target_fc, device,
                             max_exhaustive=6):
    """AUDIT ONLY -- never influences the search.  Smallest subset of `sel` that
    still reaches flag count <= `target_fc`.

    Motivation: the accepted-batch statistics credit an entire k-mutation batch for
    any flag drop that follows it, which cannot distinguish "3 mutations were needed"
    from "1 was needed and 2 rode along".  Since the prune phase shows 65% of all
    mutations are droppable at no flag cost, that distinction is not a detail -- it
    decides whether v6's joint batch selection is load-bearing at all, or whether the
    method really wins on the reshaped objective plus prune.

    Exhaustive over sizes 1..k-1 for k <= max_exhaustive (63 sequences at k=6, i.e.
    noise against the ~162 calls a run already spends).  Above that, greedy backward
    elimination, which returns an UPPER bound on the minimal size.

    Returns (minimal_size, n_calls).
    """
    k = len(sel)
    tup = [(muts[j][0], muts[j][1], muts[j][2]) for j in sel]
    calls = 0
    if k <= max_exhaustive:
        for size in range(1, k):
            subs = list(itertools.combinations(range(k), size))
            seqs = [_apply_batch(base_seq, [tup[t] for t in s]) for s in subs]
            sc, c = _score(encoder, head, seqs, device)
            calls += c
            for i in range(len(subs)):
                if flag_count(sc[i]) <= target_fc:
                    return size, calls
        return k, calls
    # greedy backward elimination for large batches
    kept = list(range(k))
    while len(kept) > 1:
        subs = [kept[:i] + kept[i + 1:] for i in range(len(kept))]
        seqs = [_apply_batch(base_seq, [tup[t] for t in s]) for s in subs]
        sc, c = _score(encoder, head, seqs, device)
        calls += c
        ok = [i for i in range(len(subs)) if flag_count(sc[i]) <= target_fc]
        if not ok:
            break
        kept = subs[min(ok, key=lambda t: chebyshev(sc[t][None, :])[0])]
    return len(kept), calls


def optimise_one(seq, encoder, head, cfg: "SteerConfig", exclude_cdr=True, seed=0,
                 device="cpu", verbose=True):
    """One restart.  Returns dict(seq, muts, scores, flags, calls)."""
    batch_k, scan_size, max_rounds = cfg.batch_k, cfg.scan_size, cfg.max_rounds
    rng = random.Random(seed)
    vh, vl = seq.split("|")
    L = len(vh) + len(vl)
    cdr = _cdr_positions_no_sep(seq) if exclude_cdr else set()
    admissible = [i for i in range(L) if i not in cdr]

    cur_seq = seq
    audit_calls = 0
    pos_gain: dict = {}            # position -> EMA of measured gain (scan_bias only)
    cur_scores, calls = _score(encoder, head, [seq], device)
    cur_scores = cur_scores[0]
    applied: list = []
    best = dict(seq=seq, muts=[], scores=cur_scores.copy(),
                flags=flag_count(cur_scores),
                key=cfg.score(chebyshev(cur_scores[None, :])[0], 0))

    # Which counter drives the STOP and the batch preference.  Default is the true
    # amber boundary (reproduces every result before this flag existed); with
    # --stop_on_safe it is the safety-inset box, so the search keeps going until it
    # has real margin instead of stopping on the line.  Reporting always uses the
    # true `flag_count`.
    fcount = safe_flag_count if cfg.stop_on_safe else flag_count

    for rnd in range(max_rounds):
        if fcount(cur_scores) <= cfg.target_flags:
            break
        if cfg.max_mutations and len(applied) >= cfg.max_mutations:
            if verbose:
                print(f"  [seed {seed}] mutation cap {cfg.max_mutations} reached")
            break
        nostrip = cur_seq.replace("|", "")

        def _label(i, aa):
            chain = "H" if i < len(vh) else "L"
            return (chain, (i + 1) if chain == "H" else (i - len(vh) + 1), aa, i)

        # --- scan: framework singles, MEASURED (the gradient's predicted ranking was
        #     useless -- Spearman 0.07-0.26 -- so we score candidates instead) -------
        space = len(admissible) * (len(AAS) - 1)
        if cfg.scan_mode == "gradient":
            # THE PREFILTER COMPARISON.  v1's premise is that FlashTAP's gradients
            # let one backward pass rank every point mutation, so the expensive
            # scoring budget can be spent on the most promising ones.  Here that
            # premise is tested at MATCHED cost: both modes MEASURE exactly
            # scan_size candidates and select the batch identically from those
            # measurements -- only the choice of WHICH to measure differs
            # (gradient's predicted top-k vs a uniform random draw).  The gradient
            # needs a differentiable objective, so it uses the calibrated surrogate
            # exactly as v1 does; selection still runs on the measured deltas.
            gi = _gradient_improvement(encoder, head, cur_seq, _grad_objective(),
                                       device)
            imp = gi["improvement"]
            alph = encoder.alphabet
            aa_to_tok = ({a: t for a, t in alph.aa_to_token.items()}
                         if hasattr(alph, "aa_to_token")
                         else {alph.token_to_aa[t]: t
                               for t in range(encoder.encoder.embed_tokens.weight.shape[0])})
            ranked = sorted(
                ((float(imp[i, aa_to_tok[aa]]), i, aa)
                 for i in admissible for aa in AAS if aa != nostrip[i]),
                key=lambda t: -t[0])
            muts = [_label(i, aa) for _s, i, aa in ranked[:min(scan_size, space)]]
            calls += 1                       # the backward pass
        elif scan_size >= space:
            # exhaustive; sampling with dedup would take coupon-collector time to
            # cover the space and never terminate if scan_size exceeded it
            muts = [_label(i, aa) for i in admissible
                    for aa in AAS if aa != nostrip[i]]
        else:
            # Position sampler.  Uniform by default.  With scan_bias > 0, positions
            # that produced real measured gains in earlier rounds are drawn more
            # often -- this is NOT the gradient coming back: those were predictions,
            # these are measurements from previous scans.  The +1.0 floor keeps every
            # position reachable, so the sampler can never collapse onto a subset.
            weights = None
            if cfg.scan_bias > 0.0 and pos_gain:
                gmax = max(pos_gain.values()) or 1.0
                weights = [1.0 + cfg.scan_bias * pos_gain.get(i, 0.0) / gmax
                           for i in admissible]
            muts, seen = [], set()
            while len(muts) < scan_size:
                i = (rng.choices(admissible, weights)[0] if weights
                     else rng.choice(admissible))
                aa = rng.choice([a for a in AAS if a != nostrip[i]])
                if (i, aa) in seen:
                    continue
                seen.add((i, aa))
                muts.append(_label(i, aa))
        s_seqs = [_apply_mutation(cur_seq, c, p, a) for c, p, a, _ in muts]
        s_scores, c1 = _score(encoder, head, s_seqs, device)
        calls += c1
        deltas = s_scores - cur_scores[None, :]

        if cfg.scan_bias > 0.0:
            # exponential moving average of the best measured single-move gain per
            # position; decay everything so stale winners fade
            gains = chebyshev(cur_scores[None, :])[0] - chebyshev(s_scores)
            for i in list(pos_gain):
                pos_gain[i] *= 0.7
            for j, (_c, _p, _a, i) in enumerate(muts):
                pos_gain[i] = pos_gain.get(i, 0.0) + 0.3 * max(0.0, float(gains[j]))

        # --- joint selection under the linear model, several batch sizes ---
        cand_sets = []
        for k in {max(1, batch_k // 2), batch_k, batch_k * 2}:
            sel = _select_batch(cur_scores, deltas, muts, k, set())
            if sel:
                cand_sets.append(sel)
        # plus the single best verified move, as a safe fallback
        cand_sets.append([int(np.argmin(chebyshev(s_scores)))])
        cand_seqs = [_apply_batch(cur_seq, [(muts[j][0], muts[j][1], muts[j][2])
                                            for j in s]) for s in cand_sets]
        v_scores, c2 = _score(encoder, head, cand_seqs, device)
        calls += c2

        # --- accept the best VERIFIED candidate (never trust the linear model) ---
        costs = chebyshev(v_scores)
        cur_cost = chebyshev(cur_scores[None, :])[0]
        # Prefer the SMALLEST candidate set that comes within `set_tol` of the best
        # cost.  The linear model is only trustworthy to ~4-8 mutations, and the
        # metric is (flags, mutations), so a 12-mutation batch has to clearly beat a
        # 3-mutation one to be worth taking.
        # Selection follows the validation metric, not the scalar cost:
        #   1. if any candidate CLEARS a flag, take the one with fewest mutations
        #      among those (flags first, then mutations);
        #   2. otherwise take the best cost improvement PER MUTATION, so we do not
        #      pay 12 mutations for what 3 would buy.
        cur_fc = fcount(cur_scores)
        fcs = [fcount(v_scores[t]) for t in range(len(cand_sets))]
        clearing = [t for t in range(len(cand_sets)) if fcs[t] < cur_fc]
        if clearing:
            pick = min(clearing, key=lambda t: (fcs[t], len(cand_sets[t])))
        else:
            eff = [(cur_cost - costs[t]) / len(cand_sets[t]) for t in range(len(cand_sets))]
            pick = int(np.argmax(eff))
        if costs[pick] >= cur_cost - 1e-6:
            if verbose:
                print(f"  [seed {seed}] round {rnd}: no verified improvement, stop")
            break
        # --- audit: was the whole batch actually needed? (no effect on the search) ---
        if cfg.subset_audit and len(cand_sets[pick]) > 1 and fcs[pick] < cur_fc:
            msize, acalls = _minimal_clearing_subset(
                encoder, head, cur_seq, muts, cand_sets[pick], fcs[pick], device)
            audit_calls += acalls
            print(f"  AUDIT seed={seed} round={rnd} k={len(cand_sets[pick])} "
                  f"minimal={msize} fc {cur_fc}->{fcs[pick]}")
        for j in cand_sets[pick]:
            c, p, a, i = muts[j]
            applied.append({"chain": c, "position": p, "mutant": a,
                            "original": cur_seq.replace('|', '')[i],
                            "no_sep_i": i, "step": len(applied) + 1,
                            "joint_scores": None, "actual_scores": None,
                            "round_base_psh": float(cur_scores[0]),
                            "joint_improvement": float(cur_cost - costs[pick])})
        cur_seq = cand_seqs[pick]
        cur_scores = v_scores[pick]
        key = cfg.score(costs[pick], len(applied))
        if key < best["key"]:
            best = dict(seq=cur_seq, muts=list(applied), scores=cur_scores.copy(),
                        flags=flag_count(cur_scores), key=key)
        if verbose:
            print(f"  [seed {seed}] round {rnd}: +{len(cand_sets[pick])} muts "
                  f"(total {len(applied)})  cost {cur_cost:.3f}->{costs[pick]:.3f}  "
                  f"flags={flag_count(cur_scores)}  "
                  + " ".join(f"{c}={cur_scores[j]:.2f}" for j, c in enumerate(TAP_COLS)))
    best["calls"] = calls
    best["audit_calls"] = audit_calls   # kept out of `calls` so n_fwd stays comparable
    return best


def prune(seq, sol, encoder, head, device="cpu", verbose=True):
    """Drop mutations that do not raise the flag count (mutation economy).

    Drops are SINGLE only.  Pair-dropping was implemented and measured on the
    hypothesis that a search which greedily repairs its own damage manufactures
    COMPENSATING SETS -- pairs where removing either alone re-flags a metric but
    removing both is safe.  It does not: `prune_max_drop=2` changed the outcome on
    0 of 10 antibodies (identical flags AND identical mutation counts), so the
    structure it was built for does not occur in practice.  Removed rather than
    left as a dormant option.
    """
    kept = list(sol["muts"])
    calls = 0
    base_fc = sol["flags"]
    while True:
        progressed = False
        for d in (1,):
            if len(kept) <= d:
                break
            combos = list(itertools.combinations(range(len(kept)), d))
            subs = [[kept[i] for i in range(len(kept)) if i not in set(cb)]
                    for cb in combos]
            seqs = [_apply_batch(seq, [(m["chain"], m["position"], m["mutant"])
                                       for m in s]) for s in subs]
            sc, c = _score(encoder, head, seqs, device)
            calls += c
            fcs = [flag_count(sc[i]) for i in range(len(subs))]
            ok = [i for i in range(len(subs)) if fcs[i] <= base_fc]
            if not ok:
                continue
            i = min(ok, key=lambda t: (fcs[t], chebyshev(sc[t][None, :])[0]))
            kept = subs[i]
            # tighten the bar if we actually improved, so a later drop cannot
            # trade the gain back away
            base_fc = min(base_fc, fcs[i])
            sol = dict(seq=seqs[i], muts=kept, scores=sc[i], flags=fcs[i],
                       key=chebyshev(sc[i][None, :])[0])
            progressed = True
            break                      # restart from d=1
        if not progressed:
            break
    if verbose:
        print(f"  prune: -> {len(kept)} mutations, flags {sol['flags']} "
              f"({calls} calls)")
    sol["calls"] = calls
    return sol


def optimize_sequence_v6(seq, encoder=None, head=None, device=DEVICE,
                         exclude_cdr=True, cfg: "SteerConfig" = None,
                         seed0=0, verbose=True):
    """Phase 1 ATTAIN: drive the flag count down under `cfg`'s explicit price on
    mutations.  Phase 2 MINIMISE: hold the attained flag count and drop every
    mutation that is not holding it down."""
    cfg = cfg or SteerConfig()
    if encoder is None or head is None:
        encoder, head = load_model_pair(device)
    calls = 0
    sols = []
    for s in range(cfg.n_restarts):
        sol = optimise_one(seq, encoder, head, cfg, exclude_cdr=exclude_cdr,
                           seed=seed0 + s, device=device, verbose=verbose)
        calls += sol["calls"]
        sols.append(sol)
        if verbose:
            print(f"  restart {s}: flags {sol['flags']} muts {len(sol['muts'])}")
    best = min(sols, key=lambda d: d["key"])
    if verbose:
        print(f"best-of-{cfg.n_restarts}: flags {best['flags']} muts {len(best['muts'])}")
    if cfg.do_prune and len(best["muts"]) > 1:
        best = prune(seq, best, encoder, head, device, verbose)
        calls += best["calls"]
    best["calls"] = calls
    best["config"] = asdict(cfg)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--pdb-dir", default=str(REPO / "external" / "liability_baselines"))
    ap.add_argument("--exclude_cdr", action="store_true")
    # --- the tradeoff you actually care about -------------------------------
    ap.add_argument("--target_flags", type=int, default=0,
                    help="stop once this many amber/red flags remain (default 0)")
    ap.add_argument("--safety", type=float, default=None,
                    help="how far INSIDE the amber box to aim, in margin-widths "
                         "(default 0.02). 1 margin-width = 29.0 PSH, 4.22 PPC, "
                         "4.42 PNC, 30.6 SFvCSP units. On its own this only reshapes "
                         "the cost -- pair it with --stop_on_safe to actually gain "
                         "margin, since otherwise the search stops on the true "
                         "boundary regardless.")
    ap.add_argument("--eps", type=float, default=None,
                    help="width (margin-widths) over which the soft flag count ramps "
                         "0->1 (default 0.15)")
    ap.add_argument("--objective_target", choices=["amber", "calibrator"],
                    default="amber",
                    help="what the cost aims at. 'amber' (default) = the TAP boundary "
                         "the design is scored against; 'calibrator' = the surrogate's "
                         "P(flag)=0.5 crossing, as v1/v4/v5 use. The latter is the "
                         "ablation isolating the retarget -- see set_objective_target().")
    ap.add_argument("--stop_on_safe", action="store_true",
                    help="stop and select on the safety-inset box instead of the true "
                         "amber box, so solutions finish with margin rather than "
                         "sitting on the boundary. Results are still SCORED against "
                         "the true boundary.")
    ap.add_argument("--mut_penalty", type=float, default=0.01,
                    help="price of a mutation in FLAGS. 0.01 = spend up to 100 "
                         "mutations to clear one flag (default); 0.02 = up to 50; "
                         "0.1 = up to 10; 0 = unlimited")
    ap.add_argument("--max_mutations", type=int, default=0,
                    help="hard cap on mutations, 0 = uncapped")
    # --- search budget -------------------------------------------------------
    ap.add_argument("--n_restarts", type=int, default=4)
    ap.add_argument("--batch_k", type=int, default=6)
    ap.add_argument("--scan_size", type=int, default=600,
                    help="singles measured per round; >= the whole mutation space "
                         "(n_framework x 19) switches to an exhaustive scan")
    ap.add_argument("--scan_bias", type=float, default=0.0,
                    help="0 = uniform position sampling (default); >0 favours "
                         "positions that measured well in earlier rounds")
    ap.add_argument("--scan_mode", choices=["random", "gradient"], default="random",
                    help="how the scan_size candidates to MEASURE are chosen. "
                         "'gradient' spends one backward pass to rank every point "
                         "mutation and measures the predicted top-k, as v1 does; "
                         "'random' draws them uniformly. Matched measurement budget.")
    ap.add_argument("--max_rounds", type=int, default=16)
    ap.add_argument("--no_prune", action="store_true",
                    help="skip phase 2 (mutation minimisation at fixed flag count)")
    ap.add_argument("--subset_audit", action="store_true",
                    help="instrumentation: for every accepted batch that clears a "
                         "flag, report the SMALLEST subset of it that would have "
                         "cleared the same flag. Does not change the search.")
    ap.add_argument("--config", default="",
                    help="JSON file with any of the above SteerConfig fields; "
                         "explicit CLI flags win")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = SteerConfig(target_flags=args.target_flags, mut_penalty=args.mut_penalty,
                      max_mutations=args.max_mutations, n_restarts=args.n_restarts,
                      batch_k=args.batch_k, scan_size=args.scan_size,
                      scan_bias=args.scan_bias, scan_mode=args.scan_mode,
                      max_rounds=args.max_rounds,
                      do_prune=not args.no_prune, subset_audit=args.subset_audit,
                      stop_on_safe=args.stop_on_safe)
    # must happen before ANY search runs -- violations()/chebyshev() read these globals
    set_objective_target(args.objective_target)
    set_margins(safety=args.safety, eps=args.eps)
    if args.config:
        import json
        given = {a.lstrip("-") for a in sys.argv if a.startswith("--")}
        for k, v in json.load(open(args.config)).items():
            if hasattr(cfg, k) and k not in given:
                setattr(cfg, k, v)
    print(f"config: {asdict(cfg)}")

    from benchmark_v4_50 import extract_native_seq
    vh, vl = extract_native_seq(Path(args.pdb_dir) / f"{args.pdb}.pdb")
    seq = f"{vh}|{vl}"
    encoder, head = load_model_pair("cpu")
    nat, _ = _score(encoder, head, [seq], "cpu")
    t0 = time.time()
    print(f"{args.pdb}: native flags={flag_count(nat[0])}  "
          + " ".join(f"{c}={nat[0][j]:.2f}" for j, c in enumerate(TAP_COLS)))
    best = optimize_sequence_v6(seq, encoder, head, "cpu",
                                exclude_cdr=args.exclude_cdr, cfg=cfg)
    print(f"\nv6 {args.pdb}: flags {flag_count(nat[0])} -> {best['flags']}  "
          f"muts {len(best['muts'])}  calls {best['calls']}  "
          f"{time.time()-t0:.0f}s")
    print("  " + " ".join(f"{c}={best['scores'][j]:.2f}" for j, c in enumerate(TAP_COLS)))
    if args.out:
        # Array tasks append to ONE csv concurrently and rows carry a long trajectory
        # string, so an unlocked append can interleave mid-row.  See
        # scripts/atomic_append.py -- this silently destroyed results before it existed.
        append_csv_row(
            args.out,
            ["pdb", "native_flags", "final_flags", "n_muts", "n_fwd", "wall_s"]
            + [f"native_{c}" for c in TAP_COLS]
            + [f"final_{c}" for c in TAP_COLS] + ["trajectory", "final_seq"],
            dict(zip(
                ["pdb", "native_flags", "final_flags", "n_muts", "n_fwd", "wall_s"]
                + [f"native_{c}" for c in TAP_COLS]
                + [f"final_{c}" for c in TAP_COLS] + ["trajectory", "final_seq"],
                [args.pdb, flag_count(nat[0]), best["flags"], len(best["muts"]),
                 best["calls"], round(time.time() - t0, 1)]
                + [float(nat[0][j]) for j in range(4)]
                + [float(best["scores"][j]) for j in range(4)]
                + ["; ".join(_mut_str(m) for m in best["muts"]), best["seq"]])))


if __name__ == "__main__":
    main()
