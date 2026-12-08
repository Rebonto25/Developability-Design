"""IMGT numbering, CDR annotation, and total-CDR-length (Phase 0).

TAP is defined on antibody Fv regions, so upstream code needs a per-residue region label and a CDR
mask. This wraps ANARCI (IMGT scheme). ``total_cdr_length`` reproduces the 5th classic TAP guideline
that FlashTAP does not predict — it is deterministic given the numbering, so it is computed here
rather than learned.

FlashABB expects the ``'heavy|light'`` pipe format; the masks produced here align to the concatenated
Fv so they can index a soft sequence used with ``FlashTAP.score_soft``.
"""
from __future__ import annotations

from typing import List, Optional, Tuple, TypedDict

# IMGT CDR position ranges (inclusive), standard definition.
IMGT_CDR: dict[str, Tuple[int, int]] = {"CDR1": (27, 38), "CDR2": (56, 65), "CDR3": (105, 117)}


class Residue(TypedDict):
    pos: int          # IMGT position number
    ins: str          # insertion code ('' if none)
    aa: str           # one-letter amino acid
    region: Optional[str]  # 'CDR1'/'CDR2'/'CDR3' or None (framework)


def _region_for(pos: int) -> Optional[str]:
    for name, (lo, hi) in IMGT_CDR.items():
        if lo <= pos <= hi:
            return name
    return None


def _number_chain(seq: str, scheme: str = "imgt") -> List[Residue]:
    """Number a single chain with ANARCI and label CDR vs. framework per residue."""
    try:
        from anarci import anarci
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise ImportError(
            "ANARCI is required for numbering. Install via `conda install -c bioconda anarci` "
            "or `pip install anarci`."
        ) from exc

    numbering, _details, _hits = anarci([("query", seq)], scheme=scheme, output=False)
    domains = numbering[0]
    if not domains:  # ANARCI returns None/empty when it cannot number (not an antibody V domain)
        raise ValueError("ANARCI could not number the sequence as an antibody variable domain.")

    residues: List[Residue] = []
    domain_numbering = domains[0][0]  # list of ((pos, ins), aa)
    for (pos, ins), aa in domain_numbering:
        if aa == "-":  # gap in the numbering scheme, no residue present
            continue
        residues.append(Residue(pos=pos, ins=ins.strip(), aa=aa, region=_region_for(pos)))
    return residues


def number_fv(heavy_seq: str, light_seq: Optional[str] = None, scheme: str = "imgt") -> dict:
    """Number a paired Fv (VH + VL) or a single-domain VHH (``light_seq=None``).

    Returns ``{'scheme', 'heavy': [Residue...], 'light': [Residue...] | None, 'total_cdr_length'}``.
    """
    out = {
        "scheme": scheme,
        "heavy": _number_chain(heavy_seq, scheme),
        "light": _number_chain(light_seq, scheme) if light_seq else None,
    }
    out["total_cdr_length"] = total_cdr_length(out)
    return out


def total_cdr_length(numbering: dict) -> int:
    """Sum of CDR residues across both chains (the 5th TAP guideline)."""
    n = 0
    for chain in ("heavy", "light"):
        residues = numbering.get(chain)
        if residues:
            n += sum(1 for r in residues if r["region"] is not None)
    return n


def cdr_mask_from_numbering(numbering: dict, chain: str = "heavy") -> List[bool]:
    """Boolean CDR mask for one chain (True at CDR positions), aligned to that chain's residues."""
    residues = numbering[chain]
    if residues is None:
        return []
    return [r["region"] is not None for r in residues]
