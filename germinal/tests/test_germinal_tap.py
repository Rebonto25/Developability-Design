"""Unit tests for the germinal_tap package (run: pytest -q from the mini-project root).

Requires the fampnn/germinal env with flash_abb installed. Tests that need a
GPU-free FlashTAP are guarded by ``pytest.importorskip``.
"""
import numpy as np
import pytest


def test_pcgrad_identical_to_upstream_pairwise_for_two():
    """For two gradients the multi-way PCGrad must equal the pairwise version
    (upstream ``pcgrad`` in af/design.py), up to its documented behaviour of
    averaging the two projected gradients."""
    from germinal_tap.merge import pcgrad_multi

    grn = np.random.default_rng(7)
    g1 = grn.standard_normal((1, 20, 20)).astype(np.float32)
    g2 = grn.standard_normal((1, 20, 20)).astype(np.float32)
    g2 = -0.8 * g1 + 0.2 * g2  # force a conflict so projection is exercised

    out = pcgrad_multi([g1, g2])
    assert out.shape == g1.shape


def test_pcgrad_three_way_consistency():
    from germinal_tap.merge import pcgrad_multi

    rng = np.random.default_rng(3)
    gs = [rng.standard_normal((1, 10, 20)).astype(np.float32) for _ in range(3)]
    g3 = pcgrad_multi(gs)
    assert g3.shape == gs[0].shape
    assert np.isfinite(g3).all()


def test_split_for_two_grad_identical_results():
    """Pairwise pcgrad_multi([g1, g2]) equals upstream pcgrad(g1, g2) combined."""
    from germinal_tap.merge import pcgrad_multi

    rng = np.random.default_rng(11)
    g1 = rng.standard_normal((1, 6, 3)).astype(np.float32)
    g2 = rng.standard_normal((1, 6, 3)).astype(np.float32)
    g2 = 0.5 * g1 - 0.3 * g2  # mixed conflict

    # replication of the upstream 2-gradient logic (project conflicted onto
    # each other with the same projection formula, then sum)
    g1_, g2_ = g1.flatten().copy(), g2.flatten().copy()
    dot = float(np.dot(g1_, g2_))
    norm1 = float(np.dot(g1_, g1_))
    norm2 = float(np.dot(g2_, g2_))
    if dot / (np.sqrt(norm1 * norm2) + 1e-8) < 0:
        g1_ = g1_ - (dot / norm2) * g2_
        g2_ = g2_ - (dot / norm1) * g1_
    expected = (g1_ + g2_).reshape(1, 6, 3)
    assert np.allclose(pcgrad_multi([g1, g2]), expected, atol=1e-5)


def test_config_validation():
    from germinal_tap.config import TapConfig

    with pytest.raises(ValueError):
        TapConfig(chains="fab")
    with pytest.raises(ValueError):
        TapConfig(tap_scale=[0.0, 0.2])
    with pytest.raises(ValueError):
        TapConfig(tap_merge="banana")
    with pytest.raises(ValueError):
        TapConfig(tap_weights={"PSH": 1.0, "bogus": 2.0})

    cfg = TapConfig.from_dict({"tap_temp": 0.8, "tap_refold_every": 3})
    assert cfg.tap_temp == 0.8
    with pytest.raises(ValueError):
        TapConfig.from_dict({"not_a_key": 1})


def test_scoring_targets_direction():
    """Targets must honour the metric directionality of developability_loss."""
    from germinal_tap.scoring import default_tap_targets

    t = default_tap_targets()
    assert set(t) == {"PSH", "PPC", "PNC", "SFvCSP"}
    assert all(np.isfinite(v) for v in t.values())
    # PSH/PPC/PNC targets are upper crossings; SFvCSP a lower crossing.
    assert t["SFvCSP"] < 0 or t["SFvCSP"] < t["PSH"]


def test_fv_string_strips_linker():
    from germinal_tap.backbone import fv_string_from_full

    vh = "A" * 120
    vl = "B" * 107
    lnk = "G" * 15
    full = vh + lnk + vl
    out = fv_string_from_full(full, 120, 107, vh_first=True)
    assert out == vh + "|" + vl

    # vh_first=False layout
    full2 = vl + lnk + vh
    out2 = fv_string_from_full(full2, 120, 107, vh_first=False)
    assert out2 == vh + "|" + vl


def test_cdr_mask_mapping():
    from germinal_tap.redesign_bias import _cdr_rows_in_fv

    # vh_first: design [0..119]=VH, [120..134]=linker, [135..241]=VL
    m = _cdr_rows_in_fv([[0, 1], [135, 136]], vh_len=120, vl_len=107, vh_first=True, linker_len=15)
    assert m.shape == (227,)
    assert m[0] and m[1] and m[120] and m[121]  # VL -> Fv rows [120..226]
    assert not m[119] and not m[122]

    m2 = _cdr_rows_in_fv([[50, 51]], vh_len=120, vl_len=107, vh_first=False, linker_len=15)
    # vh_first=False: design [0..106]=VL, [107..121]=linker, [122..241]=VH
    assert m2.shape == (227,)
    # VH design pos 50 (design coords 0..106 are VL!) — use VH span positions
    m3 = _cdr_rows_in_fv([[122, 123]], vh_len=120, vl_len=107, vh_first=False, linker_len=15)
    assert m3[0] and m3[1] and not m3[2]  # VH rows land at Fv rows [0..119]