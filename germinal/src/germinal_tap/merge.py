"""Gradient merging for the three-way [AF2, AbLang/IgLM, FlashTAP] objective.

``mgda`` (cvxopt) is generic for any number of tasks and is reused from the
vendored colabdesign via the existing import in ``af/design.py`` — no copy
here. ``pcgrad`` upstream is strictly 2-gradient; the 3-way extension connects
each gradient to every other one with the same pairwise projection used by the
2-way version (Yu et al., arXiv:2001.06782), i.e. *sequential* PCGrad:

    1.  for each task i, project g_i against EVERY other task j
        with cos(g_i, g_j) < 0 by removing g_i's component along g_j;
    2.  sum the de-conflicted gradients.

This preserves the germinal convention: the merged gradient is returned in the
same np-array shape the caller handed in.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def _ensure_1d(g: np.ndarray) -> np.ndarray:
    return np.asarray(g, dtype=np.float64).reshape(-1)


def pcgrad_multi(grad_list: Sequence[np.ndarray]) -> np.ndarray:
    """PCGrad deconfliction for >2 gradients.

    Parameters
    ----------
    grad_list:
        Sequence of gradients, each shaped like the design gradient
        (e.g. ``(1, L, 20)`` or ``(L, 20)``). All must have the same size.

    Returns
    -------
    Combined gradient with the shape of the first element.
    """
    if len(grad_list) < 2:
        raise ValueError("pcgrad_multi needs at least 2 gradients")

    shape = np.asarray(grad_list[0]).shape
    gs = [np.asarray(g, dtype=np.float64).copy() for g in grad_list]
    for g in gs:
        if g.shape != shape:
            raise ValueError(f"gradient shape mismatch: {shape} vs {g.shape}")

    for i in range(len(gs)):
        for j in range(len(gs)):
            if i == j:
                continue
            dot = float(np.dot(_ensure_1d(gs[i]), _ensure_1d(gs[j])))
            if dot < 0:  # projections only happen between conflicting gradients
                norm2 = float(np.dot(_ensure_1d(gs[j]), _ensure_1d(gs[j]))) + 1e-8
                gs[i] = gs[i] - (dot / norm2) * gs[j]

    combined = sum(gs)
    return combined.reshape(shape)


def cosine_similarity(g1: np.ndarray, g2: np.ndarray) -> float:
    """Cosine between two (possibly arbitrarily shaped) gradients."""
    a, b = _ensure_1d(g1), _ensure_1d(g2)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)