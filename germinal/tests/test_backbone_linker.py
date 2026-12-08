"""extract_fv_backbone must handle the scFv linker.

Germinal's scFv binder chain is VH + linker + VL (120 + 15 + 107 = 242 residues), but the
function used to require exactly vh_len + vl_len. Because `bias_abmpnn_results` catches the
resulting exception and only prints, gradient refinement silently degraded to plain re-ranking
on every scFv design -- the `rerank_refine` arm would have been a duplicate of `rerank`.
"""
from __future__ import annotations

import numpy as np
import pytest

from germinal_tap.backbone import extract_fv_backbone


def _write_chain(path, n_res, chain_id="B"):
    """Minimal PDB with `n_res` residues, each with N/CA/C/O, so coordinates are identifiable."""
    lines, serial = [], 1
    for i in range(n_res):
        for atom in ("N", "CA", "C", "O"):
            # x encodes the residue index so row provenance is checkable after reordering.
            lines.append(
                f"ATOM  {serial:5d}  {atom:<3s} GLY {chain_id}{i + 1:4d}    "
                f"{float(i):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           "
                f"{atom[0]}\n"
            )
            serial += 1
    lines.append("END\n")
    path.write_text("".join(lines))
    return str(path)


def test_scfv_linker_is_inferred_and_dropped(tmp_path):
    vh, link, vl = 120, 15, 107
    pdb = _write_chain(tmp_path / "scfv.pdb", vh + link + vl)
    coords, valid, n_kept = extract_fv_backbone(pdb, "B", vh_len=vh, vl_len=vl, vh_first=True)
    assert n_kept == vh + link + vl
    assert coords.shape == (vh + vl, 4, 3)
    assert valid.all()
    # Rows must be VH 0..119 then VL 135..241 -- the linker rows 120..134 dropped, not shifted.
    got = coords[:, 1, 0]                                   # CA x == residue index
    assert np.allclose(got[:vh], np.arange(vh))
    assert np.allclose(got[vh:], np.arange(vh + link, vh + link + vl))


def test_no_linker_still_works(tmp_path):
    """A chain with exactly vh_len+vl_len residues (linker already stripped) is unchanged."""
    vh, vl = 10, 8
    pdb = _write_chain(tmp_path / "fv.pdb", vh + vl)
    coords, valid, n_kept = extract_fv_backbone(pdb, "B", vh_len=vh, vl_len=vl, vh_first=True)
    assert n_kept == vh + vl and coords.shape == (vh + vl, 4, 3)
    assert np.allclose(coords[:, 1, 0], np.arange(vh + vl))


def test_vl_first_layout(tmp_path):
    """vh_first=False: chain is VL-linker-VH, output rows must still be VH then VL."""
    vh, link, vl = 6, 3, 5
    pdb = _write_chain(tmp_path / "vlfirst.pdb", vl + link + vh)
    coords, _, _ = extract_fv_backbone(pdb, "B", vh_len=vh, vl_len=vl, vh_first=False)
    got = coords[:, 1, 0]
    assert np.allclose(got[:vh], np.arange(vl + link, vl + link + vh))   # VH block
    assert np.allclose(got[vh:], np.arange(vl))                          # VL block


def test_too_short_chain_still_raises(tmp_path):
    pdb = _write_chain(tmp_path / "short.pdb", 5)
    with pytest.raises(ValueError, match="fewer than"):
        extract_fv_backbone(pdb, "B", vh_len=10, vl_len=8)
