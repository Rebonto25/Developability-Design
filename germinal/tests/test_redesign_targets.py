"""Regression tests for target resolution inside the AbMPNN redesign refinement.

`developability_loss` does `if c not in targets`, so a `None` targets mapping raises
`TypeError: argument of type 'NoneType' is not iterable`. `_refine_candidate` catches and
prints that, which silently degrades the `rerank_refine` arm into plain `rerank` — the
experiment would then compare an arm against itself.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from germinal_tap.config import TapConfig
from germinal_tap.scoring import default_tap_targets, developable_tap_targets

METRICS = ("PSH", "PPC", "PNC", "SFvCSP")


def _resolve(cfg: TapConfig):
    """Mirror of the block in redesign_bias._refine_candidate."""
    if cfg.tap_targets:
        return dict(cfg.tap_targets)
    if cfg.tap_target_p_any is not None:
        return dict(developable_tap_targets(cfg.tap_target_p_any))
    return dict(default_tap_targets())


def test_default_config_resolves_to_calibrated_targets():
    cfg = TapConfig()
    assert cfg.tap_targets is None  # the state that used to break refinement
    targets = _resolve(cfg)
    assert set(targets) >= set(METRICS)
    assert targets == dict(developable_tap_targets(0.05))


def test_explicit_targets_win():
    explicit = {"PSH": 100.0, "PPC": 0.75, "PNC": 0.75, "SFvCSP": -7.5}
    cfg = TapConfig(tap_targets=explicit)
    assert _resolve(cfg) == explicit


def test_no_budget_falls_back_to_default_crossings():
    cfg = TapConfig(tap_target_p_any=None)
    assert _resolve(cfg) == dict(default_tap_targets())


def test_refine_block_uses_the_same_resolution_as_the_head():
    """Guard against the two paths drifting apart."""
    src = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src/germinal_tap/redesign_bias.py"
    ).read_text()
    assert "developable_tap_targets(cfg.tap_target_p_any)" in src
    assert "targets = dict(cfg.tap_targets) if cfg.tap_targets else None" not in src


def test_loss_rejects_none_targets():
    """The failure mode this guards, stated explicitly."""
    from developable_design.flashtap.losses import developability_loss

    scores = torch.zeros(1, 4)
    with pytest.raises(TypeError):
        developability_loss(scores, targets=None)


def test_refinement_records_and_refuses_out_of_mask_changes():
    """The mask restriction is what makes a binding-metric change attributable."""
    src = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src/germinal_tap/redesign_bias.py"
    ).read_text()
    assert "n_changed_outside_mask" in src
    assert "refusing this candidate" in src


# --- 26-vs-20 token space in the refinement decode -------------------------------
#
# _refine_candidate optimises relaxed logits in FAMPNN's 20-class space, scores them in
# ABtokenizer's 26-token space, and then decodes the best iterate back to letters. It used
# to store the 26-token tensor and decode it against AA_ORDER (20 letters). Because
# FAMPNN_TO_AB is a non-identity permutation that sends leucine (10) to 20, every candidate
# containing a leucine tripped the `aa >= 20` guard and returned unrefined -- 382/382
# refinements in the abmpnn116 run came back with empty diagnostics for this reason.

def test_fampnn_to_ab_is_a_non_identity_permutation_that_escapes_20():
    """The property that made the 26-vs-20 mix-up silent rather than loud."""
    from developable_design.inverse_folding.fampnn_adapter import FAMPNN_TO_AB

    idx = FAMPNN_TO_AB.tolist()
    assert len(idx) == 20 and len(set(idx)) == 20, "must be injective"
    assert any(v >= 20 for v in idx), (
        "at least one AA maps outside 0..19 -- this is what tripped the guard"
    )
    assert idx != list(range(20)), (
        "non-identity: decoding 26-space indices against AA_ORDER corrupts residues"
    )
    from germinal_tap.head import AA_ORDER
    # Leucine specifically, because it is common in CDRs and so hit nearly every candidate.
    assert idx[AA_ORDER.index("L")] >= 20


def test_remap_to_abtokenizer_roundtrips_hard_one_hots():
    """A hard 20-class one-hot must survive remap + argmax back through FAMPNN_TO_AB.

    This is the invariant the decode has to respect: argmax in 26-space is NOT the same
    index as argmax in 20-space, so the two must never be interchanged.
    """
    import torch
    from developable_design.inverse_folding.fampnn_adapter import (
        FAMPNN_TO_AB, remap_to_abtokenizer,
    )

    onehot20 = torch.eye(20).unsqueeze(0)              # (1, 20, 20): row i == AA i
    soft26 = remap_to_abtokenizer(onehot20)            # (1, 20, 26)

    ab_idx = soft26[0].argmax(dim=-1)
    assert torch.equal(ab_idx, FAMPNN_TO_AB), "26-space argmax must equal the permutation"

    fampnn_idx = onehot20[0].argmax(dim=-1)
    assert torch.equal(fampnn_idx, torch.arange(20))
    assert not torch.equal(ab_idx, fampnn_idx), (
        "the two spaces disagree -- decoding one as the other is the bug under test"
    )


def test_refine_decode_uses_twenty_class_space():
    """The decode in _refine_candidate must read a (L, 20) tensor, not (1, L, 26).

    Guards the specific line that regressed: `best_soft = soft20...` rather than `soft26`.
    """
    import inspect
    from germinal_tap import redesign_bias

    src = inspect.getsource(redesign_bias._refine_candidate)
    assert "best_soft = soft20" in src, (
        "best_soft must hold the 20-class tensor that AA_ORDER indexes"
    )
    assert "best_soft = soft26" not in src, (
        "storing the ABtokenizer tensor here silently corrupts every decoded residue"
    )
    # The shape assertion must be present so a future space swap fails loudly.
    assert "best_soft.shape == (L_fv, 20)" in src


def test_refine_diag_seeds_every_downstream_field():
    """No return path may leave n_changed / p_any_after / outcome unset.

    A blank cell made a hard decode failure indistinguishable from "no improvement found".
    """
    import inspect
    from germinal_tap import redesign_bias

    src = inspect.getsource(redesign_bias._refine_candidate)
    head = src.split("refined = ")[0]  # the diag literal, before any conditional return
    for key in ('"n_changed"', '"p_any_after"', '"outcome"', '"n_changed_outside_mask"'):
        assert key in head, f"{key} must be seeded in the initial diag dict"
    for outcome in ("kept", "rejected_no_improvement", "refused_mask_violation", "no_change"):
        assert f'"{outcome}"' in src, f"missing explicit outcome: {outcome}"
