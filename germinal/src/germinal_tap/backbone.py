"""Fv backbone extraction from germinal trajectory PDBs (for fixed-backbone TAP).

The cofolded complex PDB written by colabdesign/germinal contains the binder
chain (default ``B``) with the FULL design sequence — for scFv that includes
the VH-VL linker (``total_len - vh_len - vl_len`` residues) that FlashTAP must
never see. This module extracts, per residue, the backbone atoms ``N, CA, C, O``
of exactly the Fv residues (VH + VL, linker dropped) in the *same order* the
head's soft sequence uses (VH then VL), and renumbers them 0..L_fv-1 so the
arrays feed directly into ``score_soft_on_backbone``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

BACKBONE_ATOMS = ("N", "CA", "C", "O")


def extract_fv_backbone(
    pdb_path: str,
    binder_chain: str = "B",
    vh_len: int = 120,
    vl_len: int = 107,
    vh_first: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Backbone coords for the Fv part of the binder chain.

    Parameters
    ----------
    pdb_path:
        Germinal trajectory / cofolded complex PDB (chains A target, B binder).
    binder_chain:
        Chain id of the binder in the PDB.
    vh_len, vl_len, vh_first:
        Same layout convention as the design config.

    Returns
    -------
    ``(coords, valid_mask, n_kept)``:
        * ``coords``: ``(L_fv, 4, 3)`` float32 Ångström (N, CA, C, O per residue),
          rows in the head's soft-sequence order (VH then VL, linker dropped).
        * ``valid_mask``: ``(L_fv,)`` bool — residues with all 4 backbone atoms.
        * ``n_kept``: residues of the binder chain actually present in the PDB.
    """
    pdb_path = str(pdb_path)
    from Bio.PDB import PDBParser

    struct = PDBParser(QUIET=True).get_structure("traj", pdb_path)
    chain = None
    for chain_ in struct[0]:
        if chain_.id == binder_chain:
            chain = chain_
            break
    if chain is None:
        raise ValueError(f"chain {binder_chain!r} not found in {pdb_path}")

    residues = [r for r in chain if "CA" in r]
    n_kept = len(residues)
    # scFv binders carry a linker between the two domains, so the chain is
    # vh_len + linker_len + vl_len residues, NOT vh_len + vl_len. This used to be a hard
    # equality check, which raised on every scFv design and -- because bias_abmpnn_results
    # catches the exception and only prints -- silently downgraded gradient refinement to
    # re-ranking. Infer the linker instead and drop its rows.
    linker_len = n_kept - vh_len - vl_len
    if linker_len < 0:
        raise ValueError(
            f"binder chain {binder_chain!r} has {n_kept} residues, fewer than "
            f"vh_len+vl_len={vh_len + vl_len} in {pdb_path} "
            f"(wrong binder_chain/vh_len/vl_len?)"
        )

    # Output rows are always VH-then-VL (the head's 'heavy|light' order); the PDB is in design
    # order, which is VH-linker-VL or VL-linker-VH depending on vh_first.
    if vh_first:
        vh_rows = list(range(0, vh_len))
        vl_rows = list(range(vh_len + linker_len, n_kept))
    else:
        vl_rows = list(range(0, vl_len))
        vh_rows = list(range(vl_len + linker_len, n_kept))
    order = vh_rows + vl_rows
    assert len(order) == vh_len + vl_len, (len(order), vh_len, vl_len, linker_len)

    coords = np.zeros((vl_len + vh_len, 4, 3), dtype=np.float32)
    valid = np.zeros(vl_len + vh_len, dtype=bool)
    for i, r_idx in enumerate(order):
        r = residues[r_idx]
        for j, an in enumerate(BACKBONE_ATOMS):
            if an in r:
                coords[i, j] = r[an].coord
        valid[i] = all(an in r for an in BACKBONE_ATOMS)
    return coords, valid, n_kept


def fv_string_from_full(seq: str, vh_len: int, vl_len: int, vh_first: bool = True) -> str:
    """Strip the linker from a design-length sequence -> 'VH|VL' for FlashTAP."""
    if "|" in seq:
        seq = seq.replace("|", "")
    L = len(seq)
    lnk = L - vh_len - vl_len
    if lnk < 0:
        raise ValueError(f"sequence length {L} < vh_len+vl_len {vh_len + vl_len}")
    if vh_first:
        return seq[:vh_len] + "|" + seq[vh_len + lnk :]
    vl = seq[:vl_len]
    vh = seq[vl_len + lnk :]
    return vh + "|" + vl