"""Build CDR-preserving masks for antibody sequence design.

When ``--preserve-cdrs`` is active, CDR residues keep their native identity
throughout denoising and only framework positions are optimised by the
developability gradient.
"""
from __future__ import annotations

import torch

from developable_design.data.numbering import number_fv


def _cdr_local_indices(vh: str, vl: str) -> set[int]:
    """0-based indices into the concatenated heavy-then-light Fv sequence that are CDR."""
    numbering = number_fv(vh, vl)
    cdr_indices: set[int] = set()
    offset = 0
    for chain in ("heavy", "light"):
        residues = numbering[chain]
        if residues is None:
            continue
        for i, r in enumerate(residues):
            if r["region"] is not None:
                cdr_indices.add(offset + i)
        offset += len(residues)
    return cdr_indices


def cdr_preserve_mask_local(
    vh: str,
    vl: str,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask over an *unpadded* heavy-then-light Fv sequence (length len(vh)+len(vl)).

    True at framework positions (optimisable), False at CDR (locked). Unlike
    :func:`cdr_preserve_mask`, this does not need ``fv_index``/batch padding — it is for
    adapters (e.g. AntiDIF) whose batch contains only the Fv residues, in heavy-then-light
    order, with no padding.
    """
    cdr_indices = _cdr_local_indices(vh, vl)
    n_total = len(vh) + len(vl)
    mask = torch.ones(n_total, dtype=torch.bool, device=device)
    for idx in cdr_indices:
        mask[idx] = False
    return mask


def cdr_preserve_mask(
    vh: str,
    vl: str,
    fv_index: torch.Tensor,
    device: torch.device,
    n_total: int | None = None,
) -> torch.Tensor:
    """Boolean mask: True at framework positions (optimisable), False at CDR (locked).

    Parameters
    ----------
    vh, vl : str
        Native VH and VL amino-acid sequences (one-letter).
    fv_index : (L_fv,) long tensor
        Global indices of the Fv residues in heavy-then-light order
        (from ``extract_single_fv``).
    device : torch.device
    n_total : int, optional
        Total padded sequence length (batch dim N).  If ``None``, uses
        ``fv_index.max() + 1`` which is correct for pure-Fv PDBs but
        may be too short for multi-chain / padded batches.

    Returns
    -------
    mask : (n_total,) bool tensor
        True at framework positions that are free to change; False at CDR
        positions that must stay at their native identity.  Non-Fv positions
        are False (not design targets).
    """
    cdr_indices = _cdr_local_indices(vh, vl)
    if n_total is None:
        n_total = int(fv_index.max()) + 1 if len(fv_index) > 0 else 0
    mask = torch.zeros(n_total, dtype=torch.bool, device=device)

    for local_idx in range(len(vh) + len(vl)):
        if local_idx not in cdr_indices:
            global_idx = int(fv_index[local_idx].item())
            mask[global_idx] = True

    return mask


def build_aatype_override_for_cdr(
    vh: str,
    vl: str,
    fv_index: torch.Tensor,
    device: torch.device,
    n_total: int | None = None,
) -> torch.Tensor:
    """Aatype-override tensor for ``guided_fampnn_sample``.

    Returns a ``(n_total,)`` long tensor where:
    - 1 at CDR positions (locked to native aatype, never re-sampled)
    - 0 at framework positions (free to change)

    This is the inverse of :func:`cdr_preserve_mask` — it feeds into
    ``aatype_override_mask`` of ``guided_fampnn_sample``, which locks
    positions where the value is 1.

    Parameters
    ----------
    n_total : int, optional
        Total padded sequence length.  If ``None``, uses
        ``fv_index.max() + 1`` (safe for pure-Fv PDBs only).
    """
    cdr_indices = _cdr_local_indices(vh, vl)
    if n_total is None:
        n_total = int(fv_index.max()) + 1 if len(fv_index) > 0 else 0
    override = torch.zeros(n_total, dtype=torch.long, device=device)

    for local_idx in range(len(vh) + len(vl)):
        if local_idx in cdr_indices:
            global_idx = int(fv_index[local_idx].item())
            override[global_idx] = 1

    return override
