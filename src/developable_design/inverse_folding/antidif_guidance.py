"""CDR-locked, framework-guided AntiDIF sampling with a hard-path acceptance gate.

Supersedes ``guidance.py::guided_fampnn_sample`` for the developability-guidance use case:
FAMPNN's masked-autoregressive decoding permanently commits each position's identity as soon
as it's decoded, so a FlashTAP gradient injected late in denoising can no longer reach early
positions — this showed no useful dose-response (worse than unguided at n=40 surrogate risk,
see docs/GUIDANCE_EQBENCH.md). AntiDIF is a discrete-diffusion model: ALL positions are
re-estimated at every denoising step, so a gradient at any step reaches every framework
position, not just currently-uncommitted ones (verified end-to-end in
``external/AntiDIF/smoke_test_adapter.py``).

The other change from the FAMPNN version: FAMPNN gradient guidance was significantly *worse*
than unguided on soft-surrogate risk but trended better on real (hard, classical) TAP
re-scoring of the same panel -- a surrogate/real-TAP calibration gap. Rather than trust the
soft loss for the whole trajectory, this loop periodically decodes the HARD sequence and only
keeps a guided update if it improves the real (non-differentiable) ``FlashTAP.score()`` P(any
flag) versus the last accepted state -- otherwise it reverts. This mirrors
``germinal-developability/src/germinal_tap/redesign_bias.py::_refine_candidate``, the one
place in this codebase where TAP-gradient guidance is known to help.

CDR conditioning is noise-matched (RePaint-style), not a hard clamp to the clean sequence.
An earlier version hard-clamped CDR positions to their clean (t=0) native identity at every
intermediate noisy step; this produced garbage even fully unguided (p_any=1.0, PSH~550-660 on
5IGX) because the model never saw states like that during training -- every position is
supposed to share the SAME noise level at a given t. Confirmed by ablation: AntiDIF's own
``model.sample()`` and this module's ``step_logits``/``denoise_from_logits`` split both
reproduce near-native quality (~98% recovery, PSH~140, p_any~0.01) when nothing is hard-locked
mid-trajectory (see ``external/AntiDIF/diag_native_sample.py``,
``external/AntiDIF/diag_split_nocdr.py``). The fix: at each step, forward-noise the native CDR
identity to the CURRENT timestep's noise level (``adapter.noise_sequence``) instead of using
the clean value, so CDR positions stay statistically consistent with the framework positions
around them. Only the FINAL output is hard-snapped to native CDR identity (by the last step,
t=1, the noised value is already ~clean; the snap just guarantees exactness). Hard-path
acceptance-gate checks mid-trajectory build their candidate sequence the same way: native at
CDR, argmax(features_t) at framework -- never read CDR identity off the (noise-matched, not
exact) diffusion state.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from developable_design.data.cdr_mask import cdr_preserve_mask_local
from developable_design.flashtap.losses import TAP_COLS, developability_loss
from .antidif_adapter import ANTIDIF_ALPHABET, AntiDIFAdapter, remap_to_abtokenizer

_AA_TO_IDX = {aa: i for i, aa in enumerate(ANTIDIF_ALPHABET)}


def _seq_to_onehot(seq: str, device: torch.device) -> torch.Tensor:
    idx = torch.tensor([_AA_TO_IDX[aa] for aa in seq], device=device, dtype=torch.long)
    return F.one_hot(idx, num_classes=20).float()


def _hard_seq_native_cdr(
    features_t: torch.Tensor, native_seq: str, framework_mask: torch.Tensor
) -> str:
    """Native identity at CDR, argmax(features_t) at framework.

    Never reads CDR identity off ``features_t`` directly -- mid-trajectory it only holds a
    noise-matched (not exact) proxy for the native CDR, by design (see module docstring).
    """
    idx = features_t.argmax(dim=-1).tolist()
    fw = framework_mask.tolist()
    return "".join(
        (ANTIDIF_ALPHABET[i] if is_fw else native_aa)
        for i, is_fw, native_aa in zip(idx, fw, native_seq)
    )


def _decode_step(adapter, batch, t, logits, decode: str):
    """One reverse-diffusion decode step under the requested rule.

    ``denoise_from_logits`` draws ancestrally (fresh Gumbel noise at every one of the 150 steps);
    ``denoise_from_logits_argmax`` takes the posterior mode instead. Both share the
    ``(batch, t, logits)`` signature and both return a hard one-hot, so guidance, the acceptance
    gate and the final read-out are identical either way -- the decode rule is the only difference.
    """
    if decode == "sample":
        return adapter.denoise_from_logits(batch, t, logits)
    if decode == "argmax":
        return adapter.denoise_from_logits_argmax(batch, t, logits)
    raise ValueError(f"decode must be 'sample' or 'argmax', got {decode!r}")


def guided_antidif_sample(
    adapter: AntiDIFAdapter,
    flashtap,
    backbone_coords: torch.Tensor,     # (L, 4, 3) N,CA,C,O
    native_seq: str,                   # heavy-then-light, len == L; CDR positions locked to this
    vh_len: int,                       # split point for building 'VH|VL' strings for FlashTAP
    targets: Dict[str, float],
    guidance_strength: float = 1.0,
    gradient_normalize: str = "rms",
    temperature: float = 1.0,
    loss_temperature: float = 5.0,
    cdr_mask: Optional[torch.Tensor] = None,   # (L,) bool, True=framework(free); computed if None
    acceptance_gate: bool = True,
    acceptance_interval: int = 10,
    acceptance_margin: float = 1e-3,
    decode: str = "sample",                # "sample" | "argmax"; see guided_antidif_sample_batch
    capture_stats: bool = False,
) -> Tuple[str, Optional[dict]]:
    """Sample a developable Fv with CDR-locked, framework-guided AntiDIF denoising.

    Returns
    -------
    final_seq : str, heavy-then-light. With the gate on: the best hard-path P(any flag) seen.
        With ``acceptance_gate=False`` (e.g. the unguided pool arm): the model's actual final
        denoised state -- NOT native, since nothing is ever "accepted" when the gate is off.
    stats : dict of per-step records if ``capture_stats``, else None.
    """
    device = backbone_coords.device
    L = len(native_seq)
    assert backbone_coords.shape[0] == L

    if cdr_mask is None:
        vh, vl = native_seq[:vh_len], native_seq[vh_len:]
        cdr_mask = cdr_preserve_mask_local(vh, vl, device=device)
    framework_mask = cdr_mask.to(device)  # True = framework (optimisable), False = CDR (locked)

    def to_fv_string(seq: str) -> str:
        return f"{seq[:vh_len]}|{seq[vh_len:]}"

    native_onehot = _seq_to_onehot(native_seq, device)

    batch = adapter.build_batch(backbone_coords, native_seq)
    batch = adapter.init_sample_batch(batch)
    # init_sample_batch's categorical draw is int64; keep features_t float from here on so every
    # later assignment (CDR conditioning, posterior resample output) has a consistent dtype.
    # CDR noise-matching for the first step happens at the top of the loop below (step_idx=0).
    batch.features_t = batch.features_t.float()

    bb_batched = backbone_coords.unsqueeze(0)  # (1, L, 4, 3) for score_soft_on_backbone

    best_p_any = float(flashtap.score([to_fv_string(native_seq)]).any_flag_prob[0])
    # Pair with native_onehot, NOT the pre-loop noisy init state -- if no guided update ever
    # beats native (a real possibility, e.g. too few steps or a hard backbone), the fallback
    # must be native itself, not random framework noise from the very first denoising step.
    best_state = native_onehot.clone()

    stats = {"step": [], "grad_norm": [], "soft_loss": [], "hard_p_any": []} if capture_stats else None

    # Must run AntiDIF's full native timestep schedule, in order -- see
    # AntiDIFAdapter.get_timesteps for why arbitrary step-skipping is unsafe here.
    timesteps = adapter.get_timesteps()
    for step_idx, t in enumerate(timesteps):
        # Noise-match CDR to this step's noise level (not a clean-value clamp) -- see module
        # docstring. On step 0 this duplicates the initial noising above; harmless (same t).
        noised_native = adapter.noise_sequence(native_onehot, t)
        batch.features_t[~framework_mask] = noised_native[~framework_mask].float()

        logits = adapter.step_logits(batch, t)  # (L, 20), differentiable

        probs = F.softmax(logits / temperature, dim=-1)
        soft20 = torch.where(framework_mask.unsqueeze(-1), probs, native_onehot)
        soft26 = remap_to_abtokenizer(soft20.unsqueeze(0))  # (1, L, 26)

        scores = flashtap.score_soft_on_backbone(soft26, [to_fv_string(native_seq)], bb_batched)
        loss = developability_loss(scores, targets=targets, reduction="sum", temperature=loss_temperature)

        grad = torch.autograd.grad(loss, logits, retain_graph=False)[0]  # (L, 20)

        with torch.no_grad():
            if gradient_normalize == "rms":
                gnorm = grad.norm(dim=-1, keepdim=True)
                grad = grad / (gnorm + 1e-6)
                grad = grad - grad.mean(dim=-1, keepdim=True)

            # developability_loss is RISK (>=0, higher==worse): descend its gradient.
            guided_logits = logits.detach() - guidance_strength * grad
            guided_logits = torch.where(framework_mask.unsqueeze(-1), guided_logits, logits.detach())

        features_step = _decode_step(adapter, batch, t, guided_logits, decode)
        batch.features_t = features_step.float()
        # No CDR relock here: features_step is now at noise level t-1, and the NEXT
        # iteration's pre-step noise-match will condition it correctly for that level.

        is_last = step_idx == len(timesteps) - 1
        if acceptance_gate and (is_last or step_idx % acceptance_interval == 0):
            hard_seq = _hard_seq_native_cdr(batch.features_t, native_seq, framework_mask)
            p_any_now = float(flashtap.score([to_fv_string(hard_seq)]).any_flag_prob[0])
            if p_any_now < best_p_any - acceptance_margin:
                best_p_any = p_any_now
                best_state = batch.features_t.clone()
            else:
                batch.features_t = best_state.clone()
            if capture_stats:
                stats["hard_p_any"].append((step_idx, p_any_now, best_p_any))

        if capture_stats:
            stats["step"].append(step_idx)
            stats["grad_norm"].append(float(grad.norm()))
            stats["soft_loss"].append(float(loss.detach()))

    # When the acceptance gate is off (e.g. the unguided pool arm, guidance_strength=0),
    # best_state is never touched -- it would silently stay at its native_onehot init and this
    # function would return native itself instead of what the model actually denoised to.
    final_state = batch.features_t if not acceptance_gate else best_state
    return _hard_seq_native_cdr(final_state, native_seq, framework_mask), stats


def guided_antidif_sample_batch(
    adapter: AntiDIFAdapter,
    flashtap,
    backbone_coords: torch.Tensor,     # (L, 4, 3) N,CA,C,O -- SAME backbone for every draw
    native_seq: str,
    vh_len: int,
    targets: Dict[str, float],
    n_draws: int,
    guidance_strength: float = 1.0,
    gradient_normalize: str = "rms",
    temperature: float = 1.0,
    loss_temperature: float = 5.0,
    cdr_mask: Optional[torch.Tensor] = None,
    acceptance_gate: bool = True,
    acceptance_interval: int = 10,
    acceptance_margin: float = 1e-3,
    # --- tuning levers. Every one is a NO-OP at the default shown, so an unset lever cannot
    # change the behaviour of arms run before it existed. See docs/generated_analysis/
    # panel_discrepancy.md for why each of these is expected to matter.
    guidance_start_frac: float = 0.0,      # A1: skip guidance for the first fraction of steps
    strength_ramp: str = "none",           # A1: "none" | "up"
    max_logit_step: Optional[float] = None,  # A2: clamp |lambda*grad| per step
    top_k_positions: Optional[int] = None,   # A3: only move the k highest-|grad| free positions
    per_metric_weights: Optional[Dict[str, float]] = None,  # A4
    gate_mode: str = "revert_all",         # A6: "revert_all" | "guard_green"
    # Decode rule for the reverse trajectory. "sample" is the ancestral Gumbel-categorical draw
    # every existing arm uses and is the identity setting; "argmax" takes the posterior MODE at
    # every step, which is the deterministic ("argmax") design setting. Guidance is applied
    # identically in both -- only the draw at the end of each step differs.
    # NB under "argmax" the only remaining source of inter-draw variation is the random init in
    # AntiDIFAdapter.init_sample_batch, so n_draws does NOT give an independent pool: vary the
    # init seed instead, and do not report "best of N" for an argmax arm.
    decode: str = "sample",                # "sample" | "argmax" -- deterministic decode
) -> list[str]:
    """Vectorized ``guided_antidif_sample``: ``n_draws`` independent samples of the SAME
    (backbone, native) in one forward pass per denoising step, instead of one sequential
    call per draw.

    Correctness rests on three facts verified empirically against this checkpoint/library
    before writing this function (see scripts/diag_antidif_batch_shape.py):

    1. ``AntiDIFAdapter.build_batch``'s underlying ``model.collate_fn`` is a genuine
       multi-graph PyG-style batcher -- passing it ``[sample] * n_draws`` (n_draws
       IDENTICAL dicts, since every draw uses the same backbone/native) produces flat
       ``(n_draws * L, ...)`` tensors, item-major-contiguous (``batch.batch`` reads
       ``[0]*L, [1]*L, ..., [n_draws-1]*L`` in order) -- so a plain ``.view(n_draws, L,
       -1)`` reshape recovers per-item structure with no gather/scatter needed.
    2. ``model.init_sample_batch``'s random categorical draw is independent per node, not
       shared across the batch -- confirmed by comparing two items' step-0 logits
       (non-identical). Each of the ``n_draws`` items therefore really is an independent
       sample, not n_draws copies of one draw.
    3. ``flashtap.developability_loss(..., reduction="sum")`` sums independent per-item
       loss terms over a ``(B, 4)`` batch of scores; autograd separates the gradient back
       to each item's own logits correctly through the reshape, since reshape is a pure
       view (no cross-item mixing in the computational graph).

    All ``n_draws`` items proceed through AntiDIF's full T-step reverse-diffusion schedule
    in lockstep (same ``t`` every step for every item) -- this matches the non-batched
    function's semantics exactly, just replicated across items instead of processes.

    GPU memory scales with ``n_draws`` (a k-NN graph is built per item, so edge count is
    ``n_draws * L * k_neighbors``) -- pick ``n_draws`` to fit the GPU rather than assuming
    an arbitrarily large batch fits in one call; run multiple batched calls back-to-back
    (model already loaded) for totals beyond that.

    Returns a list of ``n_draws`` sequences, heavy-then-light, in draw order.
    """
    device = backbone_coords.device
    L = len(native_seq)
    N = n_draws
    assert backbone_coords.shape[0] == L

    if cdr_mask is None:
        vh, vl = native_seq[:vh_len], native_seq[vh_len:]
        cdr_mask = cdr_preserve_mask_local(vh, vl, device=device)
    framework_mask_single = cdr_mask.to(device)          # (L,)
    framework_mask = framework_mask_single.repeat(N)      # (N*L,)

    native_fv = f"{native_seq[:vh_len]}|{native_seq[vh_len:]}"
    ref_seqs = [native_fv] * N

    native_onehot_single = _seq_to_onehot(native_seq, device)   # (L, 20)
    native_onehot = native_onehot_single.repeat(N, 1)            # (N*L, 20)

    coords_np = backbone_coords.detach().cpu().numpy()
    sample = {
        "name": "query", "seq": native_seq,
        "coords": {"N": coords_np[:, 0, :], "CA": coords_np[:, 1, :],
                   "C": coords_np[:, 2, :], "O": coords_np[:, 3, :]},
    }
    batch = adapter.model.collate_fn([sample] * N)
    batch = adapter._to_device(batch)
    batch = adapter.init_sample_batch(batch)
    batch.features_t = batch.features_t.float()

    bb_batched = backbone_coords.unsqueeze(0).repeat(N, 1, 1, 1)   # (N, L, 4, 3)

    native_res = flashtap.score([native_fv])
    native_p_any = float(native_res.any_flag_prob[0])
    best_p_any = torch.full((N,), native_p_any, device=device)
    # Reference for the guard_green gate: which metrics the NATIVE already carries. A design is
    # only penalised for breaking a metric that started green -- turning an already-flagged metric
    # further red is the objective's business, not the guard's.
    native_flag_prob = torch.tensor(
        [native_res.flag_probs[0][c] for c in TAP_COLS],
        device=device, dtype=torch.float32).unsqueeze(0)                     # (1, 4)
    best_state = native_onehot.clone()   # (N*L, 20)

    # When guidance_strength == 0, the perturbation is mathematically a no-op
    # (guided_logits = logits.detach() - 0*grad == logits.detach()), so the gradient never
    # needs to be computed. The sequential guided_antidif_sample always computes it anyway
    # (cheap enough per single-item forward pass not to matter there), but at batch sizes
    # large enough to be worth batching for, holding the FlashTAP soft-scoring autograd
    # graph through the 10-layer GNN encoder is the dominant memory cost -- skipping it
    # for unguided draws lets that arm run at a much larger batch size than guided draws
    # can. This changes nothing about guided draws (still computes the real gradient) and
    # produces bit-identical unguided output to the always-compute-grad path (verified: the
    # only use of `grad` when strength==0 is multiplied by 0).
    skip_grad = guidance_strength == 0.0

    timesteps = adapter.get_timesteps()
    n_steps = len(timesteps)
    # A1: the reverse schedule runs from noisy to clean, so early steps evaluate the surrogate on
    # near-random sequences far off its training distribution -- the push there is noise, and it
    # is what seeds off-manifold drift. `guidance_start_frac` skips that window entirely.
    first_guided = int(round(guidance_start_frac * n_steps))
    for step_idx, t in enumerate(timesteps):
        noised_native = adapter.noise_sequence(native_onehot, t)
        batch.features_t[~framework_mask] = noised_native[~framework_mask].float()

        step_strength = guidance_strength
        if step_idx < first_guided:
            step_strength = 0.0
        elif strength_ramp == "up":
            span = max(n_steps - first_guided, 1)
            step_strength = guidance_strength * (0.25 + 0.75 * (step_idx - first_guided) / span)

        if skip_grad or step_strength == 0.0:
            with torch.no_grad():
                logits = adapter.step_logits(batch, t)  # (N*L, 20)
                guided_logits = logits
        else:
            logits = adapter.step_logits(batch, t)  # (N*L, 20)

            probs = F.softmax(logits / temperature, dim=-1)
            soft20 = torch.where(framework_mask.unsqueeze(-1), probs, native_onehot)  # (N*L, 20)
            soft26 = remap_to_abtokenizer(soft20.view(N, L, 20))  # (N, L, 26)

            scores = flashtap.score_soft_on_backbone(soft26, ref_seqs, bb_batched)  # (N, 4)
            loss = developability_loss(scores, targets=targets, reduction="sum",
                                       temperature=loss_temperature,
                                       per_metric_weights=per_metric_weights)

            grad = torch.autograd.grad(loss, logits, retain_graph=False)[0]  # (N*L, 20)

            with torch.no_grad():
                # A3: magnitude BEFORE normalisation is the only signal about which positions the
                # objective actually cares about; rms normalisation destroys it by rescaling every
                # position to unit norm, so an irrelevant residue moves as far as a critical one.
                # Capture it first, then keep only the top-k free positions per draw.
                keep_mask = None
                if top_k_positions is not None:
                    salience = grad.norm(dim=-1).view(N, L)                  # (N, L)
                    salience = salience.masked_fill(~framework_mask.view(N, L), float("-inf"))
                    k = min(top_k_positions, int(framework_mask.view(N, L)[0].sum()))
                    idx = salience.topk(k, dim=-1).indices                   # (N, k)
                    keep = torch.zeros_like(salience, dtype=torch.bool)
                    keep.scatter_(1, idx, True)
                    keep_mask = keep.view(N * L)

                if gradient_normalize == "rms":
                    gnorm = grad.norm(dim=-1, keepdim=True)
                    grad = grad / (gnorm + 1e-6)
                    grad = grad - grad.mean(dim=-1, keepdim=True)

                update = step_strength * grad
                if max_logit_step is not None:      # A2: trust region on the per-step displacement
                    update = update.clamp(-max_logit_step, max_logit_step)
                if keep_mask is not None:
                    update = torch.where(keep_mask.unsqueeze(-1), update,
                                         torch.zeros_like(update))

                guided_logits = logits.detach() - update
                guided_logits = torch.where(framework_mask.unsqueeze(-1), guided_logits, logits.detach())

        with torch.no_grad():
            features_step = _decode_step(adapter, batch, t, guided_logits, decode)
            batch.features_t = features_step.float()

        is_last = step_idx == len(timesteps) - 1
        if acceptance_gate and (is_last or step_idx % acceptance_interval == 0):
            idx = batch.features_t.argmax(dim=-1)               # (N*L,)
            native_idx_single = native_onehot_single.argmax(dim=-1)  # (L,)
            hard_idx = torch.where(framework_mask, idx,
                                    native_idx_single.repeat(N))       # (N*L,)
            hard_seqs = [
                "".join(ANTIDIF_ALPHABET[j] for j in hard_idx[i * L:(i + 1) * L].tolist())
                for i in range(N)
            ]
            hard_fv = [f"{s[:vh_len]}|{s[vh_len:]}" for s in hard_seqs]
            res_now = flashtap.score(hard_fv)
            p_any_now = torch.as_tensor(res_now.any_flag_prob,
                                        device=device, dtype=torch.float32)  # (N,)
            if gate_mode == "guard_green":
                # A6. The default gate reverts the ENTIRE state whenever P(any flag) has not
                # improved, which throws away the gradient's progress along with its mistakes --
                # the likely reason gradient+gate measured worse than either alone. The gradient's
                # one measured weakness is different and narrower: it breaks previously-green
                # metrics (7 against the gate's 3 on flagged60) because it optimises the surrogate
                # without checking the outcome. This mode reverts only that failure, letting every
                # non-damaging step through regardless of whether P(any) improved.
                pf_now = torch.tensor(
                    [[d[c] for c in TAP_COLS] for d in res_now.flag_probs],
                    device=device, dtype=torch.float32)                      # (N, 4)
                broke_green = ((pf_now > 0.5) & (native_flag_prob <= 0.5)).any(dim=-1)
                improved = ~broke_green
            else:
                improved = p_any_now < (best_p_any - acceptance_margin)      # (N,)
            improved_expand = improved.repeat_interleave(L).unsqueeze(-1)    # (N*L, 1)
            best_state = torch.where(improved_expand, batch.features_t, best_state)
            best_p_any = torch.where(improved, p_any_now, best_p_any)
            batch.features_t = torch.where(improved_expand, batch.features_t, best_state)

    final_state = batch.features_t if not acceptance_gate else best_state
    final_idx = final_state.argmax(dim=-1)
    native_idx_single = native_onehot_single.argmax(dim=-1)
    hard_idx = torch.where(framework_mask, final_idx, native_idx_single.repeat(N))
    return [
        "".join(ANTIDIF_ALPHABET[j] for j in hard_idx[i * L:(i + 1) * L].tolist())
        for i in range(N)
    ]
