"""AntiDIF <-> FlashTAP adapter.

AntiDIF (Branson & Deane, ICML 2025 GenBio) is a D3PM discrete-diffusion inverse-folding
model built on RL-DIF/PiGNN. Its public ``sample()``/``denoise_batch()``/``sample_step()``
are all ``@torch.no_grad()``-wrapped, but the underlying ``model.step(batch, SAMPLING)`` (the
GNN forward pass) is not -- calling it directly keeps the autograd graph alive, confirmed by
``external/AntiDIF/spike_gradient_check.py`` against the real checkpoint (non-zero gradient
into all 381/381 parameter tensors on a real backbone). This module wraps that call path.

Unlike FAMPNN, ALL positions are re-estimated at every denoising step (no permanent
per-position commitment), so a FlashTAP gradient computed at any step reaches every
still-guided position, not just currently-masked ones.
"""
from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path
from typing import Optional

import torch

ANTIDIF_REPO = Path(__file__).resolve().parents[3] / "external" / "AntiDIF" / "pi-rldif-ft"
DEFAULT_CHECKPOINT = ANTIDIF_REPO.parent / "AntiDIF_model.ckpt"

# AntiDIF's residue alphabet (strictly alphabetical by one-letter code) -- NOT the same
# ordering as FAMPNN's restypes (A R N D C Q E G H I L K M F P S T W Y V). The two models'
# 20-vocab permutation tables to ABtokenizer are therefore different; do not reuse
# fampnn_adapter.FAMPNN_TO_AB for AntiDIF.
ANTIDIF_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

# ABtokenizer index per amino acid letter (from flash_abb ABtokenizer vocab; same mapping
# fampnn_adapter.py uses, just re-keyed by AntiDIF's alphabet order below).
_AA_TO_AB_INDEX = {
    "A": 14, "C": 11, "D": 5, "E": 6, "F": 17, "G": 12, "H": 3, "I": 16, "K": 4,
    "L": 20, "M": 1, "N": 9, "P": 13, "Q": 10, "R": 2, "S": 7, "T": 8, "V": 15,
    "W": 19, "Y": 18,
}

ANTIDIF_TO_AB = torch.tensor(
    [_AA_TO_AB_INDEX[aa] for aa in ANTIDIF_ALPHABET], dtype=torch.long
)


def _remap_permutation(device: torch.device) -> torch.Tensor:
    """(20, 26) permutation matrix mapping AntiDIF's vocab order -> ABtokenizer order."""
    perm = torch.zeros(20, 26, device=device)
    perm[torch.arange(20, device=device), ANTIDIF_TO_AB.to(device)] = 1.0
    return perm


def remap_to_abtokenizer(antidif_probs: torch.Tensor) -> torch.Tensor:
    """Remap an AntiDIF (..., 20) distribution into ABtokenizer's 26-vocab layout.

    Same contract as ``fampnn_adapter.remap_to_abtokenizer`` but with AntiDIF's own
    (non-alphabetical-in-the-FAMPNN-sense) vocab order. Uses a sparse permutation matrix
    so gradients flow correctly.
    """
    perm = _remap_permutation(antidif_probs.device)
    return antidif_probs @ perm


def _ensure_repo_importable() -> None:
    """Add the vendored AntiDIF repo to sys.path and stub the unused torch_cluster import.

    torch_cluster is imported at module level by AntiDIF's model/categorical_diffuser.py
    but is never called on the sampling path this adapter uses (verified by grep). No
    prebuilt wheel exists for this env's torch build and building from source hangs, so we
    stub it rather than block on an unused dependency.
    """
    repo = str(ANTIDIF_REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    if "torch_cluster" not in sys.modules:
        stub = types.ModuleType("torch_cluster")
        stub.__spec__ = importlib.machinery.ModuleSpec("torch_cluster", loader=None)
        sys.modules["torch_cluster"] = stub


# Architecture hyperparameters from AntiDIF's shipped configs/config.yaml (pifold_model
# section). Verified against the checkpoint: loading AntiDIF_model.ckpt into a model built
# from exactly this config produces 0 missing / 0 unexpected state_dict keys.
_PIFOLD_CONFIG = {
    "T": 150,
    "t_delta": 1,
    "diffusion_mode": True,
    "num_categories": 20,
    "free_positions": False,
    "network": {
        "node_features": 128,
        "edge_features": 128,
        "hidden_dim": 128,
        "dropout": 0.1,
        "num_encoder_layers": 10,
        "k_neighbors": 30,
        "virtual_num": 3,
        "node_dist": True,
        "node_angle": True,
        "node_direct": True,
        "edge_dist": True,
        "edge_angle": True,
        "edge_direct": True,
        "updating_edges": 4,
        "diffusion_mode": True,
    },
}


class AntiDIFAdapter:
    """Load AntiDIF; expose the primitives a guidance loop needs.

    ``step_logits`` / ``denoise_from_logits`` are split (rather than one opaque ``denoise``)
    so a guidance loop can perturb the raw logits with a FlashTAP gradient in between.
    """

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        _ensure_repo_importable()
        from model.mod_pifold import InverseFoldingDiffusionPiFoldModel
        from utils.utils import Config, SAMPLING

        self._SAMPLING = SAMPLING
        self.device = torch.device(device)

        config = Config(_PIFOLD_CONFIG)
        model = InverseFoldingDiffusionPiFoldModel(config).to(self.device)

        ckpt_path = checkpoint_path or str(DEFAULT_CHECKPOINT)
        state_dict = torch.load(ckpt_path, map_location=self.device)["state_dict"]
        state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"AntiDIF checkpoint did not load cleanly against the hardcoded "
                f"architecture config: {len(missing)} missing, {len(unexpected)} "
                f"unexpected keys. The checkpoint or _PIFOLD_CONFIG has drifted."
            )
        model.eval()

        self.model = model
        self.T = config.T
        self.timesteps = model.timesteps  # descending, e.g. [150, 149, ..., 1]

    def build_batch(self, backbone_coords: torch.Tensor, seq: str, name: str = "query"):
        """Build an AntiDIF GraphBatch from backbone coords + native sequence.

        Parameters
        ----------
        backbone_coords : (L, 4, 3) tensor, atom order N, CA, C, O -- the same layout
            ``fv_extract.extract_single_fv`` returns (there, as ``backbone_coords[0]``).
        seq : (L,) native amino-acid sequence, heavy-then-light concatenated, used only to
            seed ``batch.features_0`` / ``batch.s`` (ground truth for noising / CDR lock);
            it does not constrain sampling on its own.
        """
        coords = backbone_coords.detach().cpu().numpy()
        sample = {
            "name": name,
            "seq": seq,
            "coords": {
                "N": coords[:, 0, :],
                "CA": coords[:, 1, :],
                "C": coords[:, 2, :],
                "O": coords[:, 3, :],
            },
        }
        batch = self.model.collate_fn([sample])
        return self._to_device(batch)

    def _to_device(self, batch):
        for key in batch.keys():
            val = batch[key]
            if isinstance(val, torch.Tensor):
                batch[key] = val.to(self.device)
        return batch

    def init_sample_batch(self, batch):
        """Set ``batch.t = T`` and draw a uniform-categorical ``batch.features_t``."""
        return self.model.init_sample_batch(batch)

    def step_logits(self, batch, t: int) -> torch.Tensor:
        """One denoising step's raw (pre-softmax) logits over 20 AAs, ``(L, 20)``.

        Calls ``model.step(batch, SAMPLING)`` directly -- NOT ``model.sample_step`` /
        ``model.denoise_batch`` / ``model.sample``, all of which are ``@torch.no_grad()``
        in the library and would silently sever the autograd graph. Keeps the graph alive
        so a guidance loop can backprop a FlashTAP loss into these logits.
        """
        if isinstance(t, int):
            t = torch.full(
                batch.features_t.shape[:1], t, device=self.device, dtype=torch.int64
            )
        batch.t = t.float()
        # The library's own sample_step() calls self.eval() on every step (defensively, not
        # just once at load time) before calling step() -- match that. Diagnosed by comparing
        # against model.sample() directly: with dropout (p=0.1) in the architecture, a stray
        # train()-mode step would inject noise into every one of 150 steps and plausibly
        # explain why this loop produced garbage (p_any=1.0, PSH~550-660) while model.sample()
        # on the identical batch reproduced the input almost exactly (97.8% recovery, PSH=142).
        self.model.eval()
        output = self.model.step(batch, self._SAMPLING)
        # forward() sets features_pred = exp(logits) (not log-probs despite the variable
        # name inside the library); log() is the exact, differentiable inverse.
        logits = torch.log(output.features_pred)
        return logits

    def denoise_from_logits(self, batch, t: int, logits: torch.Tensor):
        """Posterior-sample ``f_{t-1}`` (hard one-hot, ``(L, 20)``) given (possibly
        guidance-perturbed) logits for step ``t``. Mirrors ``CategoricalDiffuser.denoise_batch``
        but takes externally-supplied logits instead of recomputing them via ``sample_step``.

        AntiDIF's own ``p_pred``/``compute_losses`` always feed ``eps_pred = features_pred``
        (i.e. ``exp(logits)``, per ``step_logits``'s docstring) into ``LogSoftmax`` -- that
        double-exponentiated quantity, not raw ``logits``, is the convention the checkpoint was
        trained under (confirmed against ``model/diffuser.py::compute_losses``, whose comment
        reads "features_pred is raw output have to take the softmax of it"). Passing raw
        ``logits`` here instead produced garbage sequences even fully unguided (verified:
        ``external/AntiDIF/diag_unguided.py``, p_any=1.0, PSH=663 vs. the ~120-180 in-
        distribution range) -- so exponentiate back before calling into the library.
        """
        if isinstance(t, int):
            t = torch.full(
                batch.features_t.shape[:1], t, device=self.device, dtype=torch.int64
            )
        eps_pred = torch.exp(logits)
        return self.model.denoise_feature_eps(t=t, f_t=batch.features_t, eps_pred=eps_pred)

    def denoise_from_logits_argmax(self, batch, t: int, logits: torch.Tensor):
        """Deterministic counterpart to ``denoise_from_logits``: same posterior
        (``model.p_pred``), but takes the posterior MODE at every step instead of an
        ancestral Gumbel-categorical sample (``model.denoise_feature_eps`` ->
        ``log_sample_categorical`` adds fresh Gumbel noise on every one of the 150 steps,
        so a "argmax vs sample-and-pick-best" comparison must suppress that noise at every
        step, not just take argmax of the final output -- the stochasticity compounds
        across the whole reverse trajectory, not just a single terminal draw).
        """
        if isinstance(t, int):
            t = torch.full(
                batch.features_t.shape[:1], t, device=self.device, dtype=torch.int64
            )
        eps_pred = torch.exp(logits)
        posterior = self.model.p_pred(t=t, f_t=batch.features_t, eps_pred=eps_pred)
        idx = posterior.argmax(dim=1)
        return torch.nn.functional.one_hot(idx, self.model.config.num_categories).float()

    def noise_sequence(self, features_0: torch.Tensor, t: int) -> torch.Tensor:
        """Apply forward noise to a one-hot sequence ``(L, 20)`` at level ``t``."""
        t_tensor = torch.full(
            (features_0.shape[0],), t, device=self.device, dtype=torch.int64
        )
        return self.model.noise_features(t=t_tensor, f_0=features_0.float())

    def get_timesteps(self) -> list[int]:
        """Full reverse diffusion timestep schedule (descending, e.g. [150, ..., 1]).

        ``denoise_feature_eps``'s posterior math (``q_posterior`` -> ``q_pred(..., t-1)``)
        assumes every call steps from ``t`` to exactly ``t-1`` -- the checkpoint was trained
        with ``t_delta=1``. There is no supported way to skip steps (no DDIM-style respacing
        in this codebase): arbitrarily subsampling this schedule silently corrupts every
        intermediate state, because the posterior would be computed as if the actual next
        timestep were adjacent when it isn't. Always run every step this returns, in order.
        """
        return self.timesteps.tolist()
