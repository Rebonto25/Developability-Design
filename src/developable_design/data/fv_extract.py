"""Extract a single paired Fv (variable domains only) from a loaded FAMPNN structure.

Raw RCSB antibody structures are full **Fab + antigen** complexes: the H/L chains carry constant
domains (VH+CH1 / VL+CL, ~210–240 aa) and there may be several Fab copies plus antigen chains. FlashTAP
is **Fv-specific** (trained on ~110–130-aa paired variable domains); feeding it a full Fab produces
out-of-distribution scores (PSH 2–8× the normal 120–180 range). This module trims to the variable
domain with ANARCI and selects a single Fab copy, so downstream FlashTAP scoring is in-distribution.

Returns everything the guidance/scoring path needs, already aligned to the trimmed VH|VL order:
``ref_seqs`` (one 'heavy|light' pair), ``fv_mask`` (B, N) over the kept V-domain positions,
``backbone_coords`` (1, L_fv, 4, 3) N/CA/C/O, and ``n_h`` (VH length).
"""
from __future__ import annotations

from typing import Optional

import torch


def _vdomain_span(seq: str) -> Optional[tuple[int, int, str]]:
    """(start, end, chain_type) of the variable domain in ``seq`` via ANARCI IMGT, or None."""
    from anarci import anarci
    numbering, details, _ = anarci([("q", seq)], scheme="imgt", output=False)
    if numbering[0] is None:
        return None
    _aln, start, end = numbering[0][0]           # first domain; 0-based inclusive indices
    ctype = details[0][0].get("chain_type", "?")  # 'H' | 'K' | 'L'
    return start, end, ctype


def _vdomain_ca_centroid(batch, pos):
    """CA centroid (3,) of the residue positions ``pos`` from the loaded structure."""
    return batch["x"][0, pos][:, 1, :].mean(dim=0)


def _repair_light_pairing(batch, data, restypes, chain_positions, h_idx, h_letter, h_keep,
                          l_letter, l_idx, warns, pair_threshold: float = 30.0):
    """Re-pair the light chain by physical proximity to the heavy.

    Multi-copy antibody PDBs contain several Fab copies in the crystal. The chains *literally*
    named 'H'/'L' may belong to DIFFERENT copies: `extract_single_fv` then stitches a heavy from
    copy 1 to a light from copy 2 — two chains that never touch — which corrupts any downstream
    structural comparison (e.g. RMSD-vs-PDB reference backbones produce 20-40 Å "floors").
    Design/developability are unaffected (FlashTAP scores sequences, FAMPNN conditions on the full
    lattice), but RMSD references must be physically paired.

    This picks, among all chains ANARCI types as light (K/L), the one whose V-domain CA centroid
    is closest to the heavy's, and switches to it when the current light is far (> pair_threshold Å).
    """
    h_cen = _vdomain_ca_centroid(batch, h_keep)

    best = None  # (dist, letter, idx, keep)
    l_keep_cur = None
    for letter, idx in sorted(data.get("chain_id_mapping", {}).items(), key=lambda x: x[1]):
        pos = chain_positions(idx)
        if len(pos) == 0:
            continue
        seq = "".join(restypes[a] for a in batch["aatype"][0, pos].tolist())
        span = _vdomain_span(seq)
        if span is None or span[2] not in ("K", "L"):
            continue
        keep = pos[span[0]:span[1] + 1]
        dist = float((_vdomain_ca_centroid(batch, keep) - h_cen).norm())
        if letter == l_letter and idx == l_idx:
            l_keep_cur = (dist, letter, idx, keep)
        if best is None or dist < best[0]:
            best = (dist, letter, idx, keep)

    if best is None:
        return l_letter, l_idx, l_keep_cur and l_keep_cur[3] or None

    cur_dist = l_keep_cur[0] if l_keep_cur else float("inf")
    if cur_dist > pair_threshold and best[0] < cur_dist:
        warns.append(f"re-paired light: '{l_letter}' is {cur_dist:.0f}A from heavy (other crystal copy); "
                     f"using chain '{best[1]}' ({best[0]:.0f}A) instead.")
        return best[1], best[2], best[3]
    return l_letter, l_idx, l_keep_cur[3] if l_keep_cur else None


def extract_single_fv(
    batch: dict,
    data: dict,
    restypes,
    device: Optional[torch.device] = None,
    heavy_label: str = "H",
    light_label: str = "L",
    pair_by_proximity: bool = True,
):
    """Trim a loaded (padded, B=1) FAMPNN ``batch`` to one paired Fv.

    Parameters
    ----------
    batch : dict of padded tensors (keys incl. 'x','aatype','seq_mask','chain_index'), B=1.
    data  : the dict from ``load_feats_from_pdb`` (must contain 'chain_id_mapping').
    restypes : ``rc.restypes_with_x`` (index → 1-letter AA).
    pair_by_proximity : when True (default), verify the chosen H/L chains are the physically
        paired Fab copy (V-domain CA centroids near each other) and re-pair by proximity
        otherwise. Required for correct structural references on multi-copy PDBs.

    Returns
    -------
    dict with: ref_seqs, fv_mask (1,N bool), backbone_coords (1,L,4,3), n_h, n_l, heavy_letter,
    light_letter, and 'warnings' (list[str]).
    """
    device = device or batch["x"].device
    cmap = data.get("chain_id_mapping", {})
    chain_index = batch["chain_index"][0]
    aatype = batch["aatype"][0]
    seq_mask = batch["seq_mask"][0].bool()
    warns: list[str] = []

    def chain_positions(letter_idx: int) -> torch.Tensor:
        # global positions (in tensor order) belonging to this chain, real residues only
        return ((chain_index == letter_idx) & seq_mask).nonzero(as_tuple=True)[0]

    # Prefer the canonical 'H'/'L' single copy; else fall back to ANARCI chain_type over all chains.
    def resolve(label, want_types):
        if label in cmap:
            return label, cmap[label]
        # fallback: first chain ANARCI calls the right type
        for letter, idx in sorted(cmap.items(), key=lambda x: x[1]):
            pos = chain_positions(idx)
            if len(pos) == 0:
                continue
            seq = "".join(restypes[a] for a in aatype[pos].tolist())
            span = _vdomain_span(seq)
            if span and span[2] in want_types:
                warns.append(f"'{label}' chain not labelled; using chain '{letter}' (ANARCI type {span[2]}).")
                return letter, idx
        raise ValueError(f"no chain resolvable for {label!r} (types {want_types}) in {cmap}")

    h_letter, h_idx = resolve(heavy_label, {"H"})

    h_pos = chain_positions(h_idx)                       # global positions of heavy chain
    h_span = _vdomain_span("".join(restypes[a] for a in aatype[h_pos].tolist()))
    if h_span is None:
        raise ValueError(f"chain 'H' (idx {h_idx}) has no antibody V-domain (antigen?)")
    keep_h = h_pos[h_span[0]:h_span[1] + 1]
    if len(h_pos) - len(keep_h) > 5:
        warns.append(f"H: trimmed {len(h_pos)}→{len(keep_h)} aa (removed constant domain).")

    l_letter, l_idx = resolve(light_label, {"K", "L"})
    if pair_by_proximity:
        l_letter, l_idx, keep_l = _repair_light_pairing(
            batch, data, restypes, chain_positions, h_idx, h_letter, keep_h, l_letter, l_idx, warns)
    else:
        keep_l = None

    if keep_l is None:
        l_pos = chain_positions(l_idx)                   # global positions of light chain
        l_span = _vdomain_span("".join(restypes[a] for a in aatype[l_pos].tolist()))
        if l_span is None:
            raise ValueError(f"chain 'L' (idx {l_idx}) has no antibody V-domain (antigen?)")
        keep_l = l_pos[l_span[0]:l_span[1] + 1]
        if len(l_pos) - len(keep_l) > 5:
            warns.append(f"L: trimmed {len(l_pos)}→{len(keep_l)} aa (removed constant domain).")
    n_h, n_l = int(len(keep_h)), int(len(keep_l))
    if not (90 <= n_h <= 140 and 90 <= n_l <= 130):
        warns.append(f"⚠️ unusual Fv lengths VH={n_h} VL={n_l} (expected ~110-130/100-115).")

    heavy_seq = "".join(restypes[a] for a in aatype[keep_h].tolist())
    light_seq = "".join(restypes[a] for a in aatype[keep_l].tolist())

    N = batch["x"].shape[1]
    fv_mask = torch.zeros(1, N, dtype=torch.bool, device=device)
    fv_mask[0, keep_h] = True
    fv_mask[0, keep_l] = True
    # Explicit heavy-then-light order. Boolean-mask indexing follows GLOBAL position order, which is
    # light-first for some PDBs (e.g. 4FQQ) and would misalign soft_onehot vs backbone_coords/ref_seqs.
    # Downstream scoring must gather with this index, not the boolean mask.
    fv_index = torch.cat([keep_h, keep_l]).to(device)

    # Backbone N,CA,C,O in VH|VL order (atom37 indices 0,1,2,4), aligned to ref_seqs / fv order.
    bb_vh = batch["x"][0, keep_h][:, [0, 1, 2, 4], :]
    bb_vl = batch["x"][0, keep_l][:, [0, 1, 2, 4], :]
    backbone_coords = torch.cat([bb_vh, bb_vl], dim=0).unsqueeze(0).to(device)

    return {
        "ref_seqs": [(heavy_seq, light_seq)],
        "fv_mask": fv_mask,
        "fv_index": fv_index,
        "backbone_coords": backbone_coords,
        "n_h": n_h,
        "n_l": n_l,
        "heavy_letter": h_letter,
        "light_letter": l_letter,
        "warnings": warns,
    }
