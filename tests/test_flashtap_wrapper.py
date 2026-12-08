"""Contract tests for the Phase 0 developability signal.

These pin the requirements the implementation must satisfy. The loss/relaxation tests are pure
torch and run without flash_abb; the end-to-end soft-scoring test is xfail until the encoder
injection hook is wired (see wrapper._soft_per_residue_emb).
"""
import pytest
import torch

from developable_design.flashtap.losses import TAP_COLS, developability_loss
from developable_design.inverse_folding.fampnn_adapter import relax_logits

# Developable-side targets (TAP amber thresholds — Raybould et al., PNAS 2019).
_TARGETS = {"PSH": 100.0, "PPC": 0.75, "PNC": 0.75, "SFvCSP": -7.5}


def test_relax_logits_is_differentiable():
    """The relaxation that feeds FlashTAP must preserve gradients to the logits."""
    logits = torch.randn(2, 10, 26, requires_grad=True)
    soft = relax_logits(logits, mode="soft_onehot", temperature=1.0)
    assert soft.shape == (2, 10, 26)
    soft.sum().backward()
    assert logits.grad is not None, "gradient must flow back to logits"


def test_relax_logits_straight_through_is_onehot_forward():
    """Straight-through mode is one-hot in the forward pass but still differentiable."""
    logits = torch.randn(1, 5, 26, requires_grad=True)
    soft = relax_logits(logits, mode="soft_onehot", temperature=1.0, hard=True)
    assert torch.allclose(soft.sum(-1), torch.ones(1, 5))
    assert torch.allclose(soft.max(-1).values, torch.ones(1, 5))
    soft.sum().backward()
    assert logits.grad is not None


def test_developability_loss_is_differentiable_and_correctly_signed():
    """Loss must decrease as scores move toward the developable side of each target.

    PSH/PPC/PNC: higher is worse -> loss increases with the score -> positive gradient.
    SFvCSP:      lower is worse  -> loss decreases with the score -> negative gradient.
    """
    scores = torch.tensor([[150.0, 3.0, 3.0, -10.0]], requires_grad=True)  # all in the liability zone
    loss = developability_loss(scores, targets=_TARGETS, temperature=1.0)
    loss.backward()
    g = scores.grad[0]
    assert g[TAP_COLS.index("PSH")] > 0
    assert g[TAP_COLS.index("PPC")] > 0
    assert g[TAP_COLS.index("PNC")] > 0
    assert g[TAP_COLS.index("SFvCSP")] < 0


def test_developability_loss_zero_when_developable():
    """A comfortably developable antibody incurs ~no penalty."""
    scores = torch.tensor([[50.0, 0.0, 0.0, 30.0]])  # well on the good side of every target
    loss = developability_loss(scores, targets=_TARGETS, temperature=5.0)
    assert loss.item() < 1e-2


# ---------------------------------------------------------------------------
# Vocab remap tests (T5a)
# ---------------------------------------------------------------------------

_FAMPNN_AA = list("ARNDCQEGHILKMFPSTWYV")
_AB_AA = "<MRHKDESTNQC GPAVIF YWL -  >*X|"  # indices 0-25

def test_remap_to_abtokenizer_roundtrip():
    """A known sequence remapped via argmax should give correct ABtokenizer tokens."""
    from developable_design.inverse_folding.fampnn_adapter import remap_to_abtokenizer, FAMPNN_TO_AB

    # Build a (1, 5, 20) one-hot for a known FAMPNN sequence "ACDEF"
    fampnn_seq = "ACDEF"
    onehot_20 = torch.zeros(1, 5, 20)
    for i, aa in enumerate(fampnn_seq):
        onehot_20[0, i, _FAMPNN_AA.index(aa)] = 1.0

    # Remap
    remapped = remap_to_abtokenizer(onehot_20)  # (1, 5, 26)
    ab_tokens = remapped.argmax(dim=-1)  # (1, 5)

    # Verify each AA maps to the correct ABtokenizer index
    # A(14) C(11) D(5) E(6) F(17)
    expected = [14, 11, 5, 6, 17]
    for i, exp in enumerate(expected):
        assert ab_tokens[0, i].item() == exp, f"pos {i}: expected {exp} got {ab_tokens[0,i].item()}"

    # Special channels must be zero
    for ch in [0, 21, 22, 23, 24, 25]:
        assert remapped[0, :, ch].sum().item() == 0.0, f"special channel {ch} should be zero"


def test_remap_to_abtokenizer_all_20():
    """Every FAMPNN AA maps to a unique valid ABtokenizer index (no collisions)."""
    from developable_design.inverse_folding.fampnn_adapter import remap_to_abtokenizer

    onehot = torch.eye(20).unsqueeze(0)  # (1, 20, 20)
    remapped = remap_to_abtokenizer(onehot)
    ab_indices = remapped.argmax(dim=-1).squeeze(0)  # (20,)

    # All 20 must be distinct and in [1, 20] (standard AA range)
    assert len(set(ab_indices.tolist())) == 20
    for idx in ab_indices.tolist():
        assert 1 <= idx <= 20, f"AB index {idx} outside standard AA range [1,20]"


def test_remap_to_abtokenizer_gradient_flows():
    """Gradient must flow through the remap."""
    from developable_design.inverse_folding.fampnn_adapter import remap_to_abtokenizer

    # Other code paths call torch.set_grad_enabled(False) globally; do not inherit that here.
    with torch.enable_grad():
        logits = torch.randn(1, 5, 20, requires_grad=True)
        probs = logits.softmax(dim=-1)  # non-leaf; gradient traced via logits
        remapped = remap_to_abtokenizer(probs)
        remapped.sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# FAMPNNAdapter integration test (T5b)
# ---------------------------------------------------------------------------

@pytest.mark.skip(reason="FAMPNN not installed — clone from github.com/richardshuai/fampnn and pip install -e .")
def test_adapter_end_to_end_gradient():
    """Full differentiable path: FAMPNN → relax → remap → FlashTAP → loss → grad.

    Requires both FAMPNN and flash_abb to be installed.
    """
    import fampnn
    import fampnn.data.residue_constants as rc
    from developable_design.flashtap import FlashTAP, developability_loss
    from developable_design.inverse_folding.fampnn_adapter import FAMPNNAdapter

    # Placeholder — actual test would load a FAMPNN model, prepare backbone
    # coordinates from a PDB, and verify gradients flow end-to-end.
    raise NotImplementedError("Adapter integration test — run once FAMPNN is installed.")


def test_score_soft_gradient_reaches_soft_sequence():
    """End-to-end: developability_loss(FlashTAP.score_soft(...)) must have a grad on the soft sequence.

    Requires flash_abb + weights installed; skipped otherwise. random_init avoids needing trained
    weights — it only exercises the differentiable wiring, not score accuracy.
    """
    pytest.importorskip("flash_abb")
    from developable_design.flashtap import FlashTAP

    ref = [("EVQLLESGGEVKKPGASVKVSCRASGYTFRNYGLTWVRQAPGQGLEWMGWISAYNGNTNYAQKFQGRVTLTTDT"
            "STSTAYMELRSLRSDDTAVYFCARDVPGHGAAFMDVWGTGTTVTVSS",
            "DIQLTQSPLSLPVTLGQPASISCRSSQSLEASDTNIYLSWFQQRPGQSPRRLIYKISNRDSGVPDRFSGSGSGT"
            "HFTLRISRVEADDVAVYYCMQGTHWPPAFGQGTKVDIK")]
    flashtap = FlashTAP(device="cpu", random_init=True)
    soft = flashtap.reference_onehot(ref).clone().requires_grad_(True)
    scores = flashtap.score_soft(soft, ref)
    assert scores.shape == (1, 4)
    developability_loss(scores, targets=_TARGETS).backward()
    assert soft.grad is not None and soft.grad.abs().sum() > 0


def _trained_flashtap():
    """A CPU FlashTAP with REAL weights, or skip.

    ``random_init=True`` is useless here: an untrained encoder is completely insensitive to the
    injected geometry (verified — scaling the coordinates by 10 moves the scores by exactly 0.0),
    so a random-init version of the tests below would pass no matter how broken the units are.
    """
    pytest.importorskip("flash_abb")
    from developable_design.flashtap import FlashTAP

    try:
        return FlashTAP(device="cpu", random_init=False)
    except Exception as exc:  # pragma: no cover - weights not present in this env
        pytest.skip(f"trained FlashTAP weights unavailable: {exc}")


def test_score_soft_on_backbone_takes_angstroms_unscaled():
    """Regression: `score_soft_on_backbone` must consume Angstroms with NO rescaling.

    `BERTCoords.forward` divides by 10 internally, and the folder already emits Angstroms, so a
    caller supplying Angstroms must be passed through untouched. The original implementation
    pre-multiplied by 10 to "compensate" for that division — inverting the logic and handing the
    encoder coordinates 10x too large, which pushes every residue outside the patch-detection
    cutoff. It was silent and severe (PPC/PNC collapsed to ~0 on natives) and survived five weeks
    because the only check pre-divided its own input by 10, cancelling the error.

    So the assertion is deliberately made at the call boundary: pass the folder's own geometry in
    its native units and require exact agreement with `score_soft`. Any rescaling reintroduced on
    either side of the boundary breaks this.
    """
    ft = _trained_flashtap()
    heavy = ("EVQLLESGGEVKKPGASVKVSCRASGYTFRNYGLTWVRQAPGQGLEWMGWISAYNGNTNYAQKFQGRVTLTTDT"
             "STSTAYMELRSLRSDDTAVYFCARDVPGHGAAFMDVWGTGTTVTVSS")
    light = ("DIQLTQSPLSLPVTLGQPASISCRSSQSLEASDTNIYLSWFQQRPGQSPRRLIYKISNRDSGVPDRFSGSGSGT"
             "HFTLRISRVEADDVAVYYCMQGTHWPPAFGQGTKVDIK")
    ref = [(heavy, light)]
    onehot = ft.reference_onehot(ref)

    with torch.no_grad():
        coords = ft.encoder.folder([f"{heavy}|{light}"]).bb_coords   # (1, L, 4, 3), Angstroms

        # Sanity-check the units of the fixture itself: real backbones have ~3.8 A between
        # consecutive CA atoms. If this drifts the test above would be asserting the wrong contract.
        ca_ca = (coords[0, 1:, 1] - coords[0, :-1, 1]).norm(dim=-1).median()
        assert 3.5 < float(ca_ca) < 4.1, f"folder geometry is not in Angstroms (CA-CA {ca_ca:.2f})"

        implicit = ft.score_soft(onehot, ref)
        injected = ft.score_soft_on_backbone(onehot, ref, coords)
        scaled = ft.score_soft_on_backbone(onehot, ref, coords * 10.0)

    assert float((implicit - injected).abs().max()) < 1e-3, (
        "injecting the folder's own coordinates must reproduce score_soft"
    )
    # The converse: scores must actually depend on the scale of the supplied geometry. This is what
    # makes the equality above meaningful rather than vacuous (see _trained_flashtap).
    assert float((implicit - scaled).abs().max()) > 1.0, (
        "scores are insensitive to coordinate scale — the equality check proves nothing"
    )


def test_score_soft_on_backbone_is_se3_invariant():
    """TAP scores depend on shape, not pose: rigid motion of the backbone must not move them."""
    ft = _trained_flashtap()
    heavy = ("EVQLLESGGEVKKPGASVKVSCRASGYTFRNYGLTWVRQAPGQGLEWMGWISAYNGNTNYAQKFQGRVTLTTDT"
             "STSTAYMELRSLRSDDTAVYFCARDVPGHGAAFMDVWGTGTTVTVSS")
    light = ("DIQLTQSPLSLPVTLGQPASISCRSSQSLEASDTNIYLSWFQQRPGQSPRRLIYKISNRDSGVPDRFSGSGSGT"
             "HFTLRISRVEADDVAVYYCMQGTHWPPAFGQGTKVDIK")
    ref = [(heavy, light)]
    onehot = ft.reference_onehot(ref)

    torch.manual_seed(0)
    with torch.no_grad():
        coords = ft.encoder.folder([f"{heavy}|{light}"]).bb_coords
        rot, _ = torch.linalg.qr(torch.randn(3, 3, dtype=coords.dtype))
        moved = coords @ rot.T + torch.tensor([5.0, -3.0, 2.0], dtype=coords.dtype)
        base = ft.score_soft_on_backbone(onehot, ref, coords)
        after = ft.score_soft_on_backbone(onehot, ref, moved)

    assert float((base - after).abs().max()) < 1e-2


# ---------------------------------------------------------------- guidance lever identity
# Each tuning lever added to guided_antidif_sample_batch must be a no-op at its default, so an
# unset lever cannot silently change arms that were run before it existed. These tests pin the
# *update arithmetic* rather than running the sampler (which needs a GPU and a checkpoint): the
# levers all act on the same few lines, and the arithmetic is where an identity break would hide.

def _guided_update(grad, strength, framework_mask, *, max_logit_step=None,
                   top_k_positions=None, gradient_normalize="rms"):
    """Mirror of the update block in antidif_guidance.guided_antidif_sample_batch."""
    N, L, A = grad.shape
    flat = grad.reshape(N * L, A)
    fw = framework_mask.reshape(N * L)

    keep_mask = None
    if top_k_positions is not None:
        salience = flat.norm(dim=-1).view(N, L)
        salience = salience.masked_fill(~framework_mask.view(N, L), float("-inf"))
        k = min(top_k_positions, int(framework_mask.view(N, L)[0].sum()))
        idx = salience.topk(k, dim=-1).indices
        keep = torch.zeros_like(salience, dtype=torch.bool)
        keep.scatter_(1, idx, True)
        keep_mask = keep.view(N * L)

    g = flat
    if gradient_normalize == "rms":
        g = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        g = g - g.mean(dim=-1, keepdim=True)
    update = strength * g
    if max_logit_step is not None:
        update = update.clamp(-max_logit_step, max_logit_step)
    if keep_mask is not None:
        update = torch.where(keep_mask.unsqueeze(-1), update, torch.zeros_like(update))
    return torch.where(fw.unsqueeze(-1), update, torch.zeros_like(update))


def test_lever_defaults_are_identity():
    """With every lever unset the update is exactly the original strength * normalised gradient."""
    torch.manual_seed(0)
    N, L, A = 3, 12, 20
    grad = torch.randn(N, L, A)
    fw = torch.ones(N, L, dtype=torch.bool)
    fw[:, :2] = False                                   # some CDR (locked) positions

    base = _guided_update(grad, 0.5, fw)
    flat = grad.reshape(N * L, A)
    g = flat / (flat.norm(dim=-1, keepdim=True) + 1e-6)
    g = g - g.mean(dim=-1, keepdim=True)
    expected = torch.where(fw.reshape(N * L).unsqueeze(-1), 0.5 * g, torch.zeros_like(g))
    assert torch.allclose(base, expected, atol=1e-6)
    # Locked positions never move, lever or no lever.
    assert base.view(N, L, A)[:, :2].abs().max() == 0.0


def test_top_k_positions_limits_how_many_residues_move():
    """A3: the position budget must bind, and must respect the CDR lock."""
    torch.manual_seed(0)
    N, L, A = 2, 16, 20
    grad = torch.randn(N, L, A)
    fw = torch.ones(N, L, dtype=torch.bool)
    fw[:, :4] = False
    n_free = int(fw[0].sum())

    full = _guided_update(grad, 0.5, fw)
    moved_full = (full.view(N, L, A).abs().sum(-1) > 0).sum(-1)
    assert int(moved_full[0]) == n_free

    for k in (1, 3, 7):
        upd = _guided_update(grad, 0.5, fw, top_k_positions=k)
        moved = (upd.view(N, L, A).abs().sum(-1) > 0).sum(-1)
        assert int(moved[0]) == k, f"top-{k} moved {int(moved[0])} positions"
        assert upd.view(N, L, A)[:, :4].abs().max() == 0.0
    # A budget at or above the free-position count is the identity.
    assert torch.allclose(_guided_update(grad, 0.5, fw, top_k_positions=n_free), full, atol=1e-6)


def test_max_logit_step_bounds_the_update():
    """A2: the trust region must actually bind, and be the identity when slack."""
    torch.manual_seed(0)
    grad = torch.randn(2, 10, 20)
    fw = torch.ones(2, 10, dtype=torch.bool)
    tight = _guided_update(grad, 5.0, fw, max_logit_step=0.01)
    assert tight.abs().max() <= 0.01 + 1e-6
    slack = _guided_update(grad, 0.5, fw, max_logit_step=100.0)
    assert torch.allclose(slack, _guided_update(grad, 0.5, fw), atol=1e-6)


def test_strength_zero_produces_no_update():
    """The unguided arm must be bit-identical to no perturbation at all."""
    torch.manual_seed(0)
    grad = torch.randn(2, 10, 20)
    fw = torch.ones(2, 10, dtype=torch.bool)
    assert _guided_update(grad, 0.0, fw).abs().max() == 0.0


# ---------------------------------------------------------------------------------------------
# Decode rule (argmax setting). Guidance is applied identically under both rules; only the draw
# at the end of each reverse-diffusion step differs. "sample" must stay the default so that every
# arm run before this option existed is bit-for-bit unaffected -- the same identity-setting
# discipline the tuning levers above are held to.
# ---------------------------------------------------------------------------------------------
import inspect  # noqa: E402

import pytest  # noqa: E402

from developable_design.inverse_folding.antidif_guidance import (  # noqa: E402
    _decode_step,
    guided_antidif_sample,
    guided_antidif_sample_batch,
)


class _RecordingAdapter:
    """Stands in for AntiDIFAdapter, recording which decode method the dispatcher chose."""

    def __init__(self):
        self.calls = []

    def denoise_from_logits(self, batch, t, logits):
        self.calls.append("sample")
        return torch.zeros_like(logits)

    def denoise_from_logits_argmax(self, batch, t, logits):
        self.calls.append("argmax")
        return torch.ones_like(logits)


def test_decode_defaults_to_sample_in_both_samplers():
    """The identity setting. If this ever flips, every previously-run arm silently changes."""
    for fn in (guided_antidif_sample_batch, guided_antidif_sample):
        default = inspect.signature(fn).parameters["decode"].default
        assert default == "sample", f"{fn.__name__} decode default is {default!r}, not 'sample'"


def test_decode_step_dispatches_on_the_rule():
    logits = torch.randn(4, 20)
    a = _RecordingAdapter()
    out_s = _decode_step(a, None, 0, logits, "sample")
    out_a = _decode_step(a, None, 0, logits, "argmax")
    assert a.calls == ["sample", "argmax"]
    # Both rules must return the same shape, since the gate and read-out are shared downstream.
    assert out_s.shape == out_a.shape == logits.shape


def test_decode_step_rejects_unknown_rule():
    with pytest.raises(ValueError, match="decode must be"):
        _decode_step(_RecordingAdapter(), None, 0, torch.randn(2, 20), "greedy")


def test_argmax_decode_is_deterministic():
    """The point of the argmax setting: no Gumbel noise on any of the 150 reverse steps.

    Exercises the REAL ``AntiDIFAdapter.denoise_from_logits_argmax`` against a stub model, so it
    checks the actual posterior-mode path (argmax + one_hot, no sampling call) without needing the
    checkpoint. End-to-end reproducibility of a full argmax arm is verified separately in the
    experiment itself, by re-running the unguided argmax arm and comparing sequences.
    """
    try:
        from developable_design.inverse_folding.antidif_adapter import AntiDIFAdapter
    except Exception as exc:                                  # pragma: no cover - env-dependent
        pytest.skip(f"AntiDIF not importable: {exc}")

    n_cat, n_rows = 20, 12

    class _StubModel:
        config = type("cfg", (), {"num_categories": n_cat})()

        def p_pred(self, t, f_t, eps_pred):
            # Deterministic function of the inputs, shaped like the real posterior (rows, cats).
            return torch.softmax(eps_pred + f_t, dim=1)

    stub = type("stub", (), {"device": "cpu", "model": _StubModel()})()
    batch = type("batch", (), {"features_t": torch.randn(n_rows, n_cat)})()
    logits = torch.randn(n_rows, n_cat)

    first = AntiDIFAdapter.denoise_from_logits_argmax(stub, batch, 5, logits)
    second = AntiDIFAdapter.denoise_from_logits_argmax(stub, batch, 5, logits)
    assert torch.equal(first, second), "argmax decode is not deterministic"
    # It must be a hard one-hot over the category axis, like the sampled path's return value.
    assert first.shape == (n_rows, n_cat)
    assert torch.equal(first.sum(dim=1), torch.ones(n_rows))
