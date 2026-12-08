"""Patch 001: TAP head wiring into the colabdesign AF2 design machinery.

Surgical, anchor-based edits to ``upstream/germinal/colabdesign/colabdesign/af/design.py``:

1. module-level import of the 3-way PCGrad merge (with a graceful shim when
   ``germinal_tap`` is not installed, so plain germinal runs are unaffected);
2. the FlashTAP block inside ``step()`` — runs AFTER the AbLang/IgLM 2-way
   merge, re-merges [AF2, AbLang/IgLM, FlashTAP] when ``_tap_scale > 0``;
3. the ``_tap_scale`` ramp inside ``design()``, mirroring the ``_ablm_scale``
   logic verbatim.

No behaviour change when ``af_model.tap_model`` is None or ``_tap_scale == 0``.
"""
from __future__ import annotations

from pathlib import Path

# Anchor: insert the fallback import right before the 2-way pcgrad definition.
IMPORT_OLD = "def pcgrad(g1, g2):"
IMPORT_NEW = """try:
    from germinal_tap.merge import pcgrad_multi as _pcgrad_multi
except ImportError:  # germinal_tap not installed -> FlashTAP head unavailable
    def _pcgrad_multi(grad_list):  # pragma: no cover
        raise ImportError(
            "germinal_tap is not installed; pip install -e germinal-developability "
            "to enable the FlashTAP developability head"
        )

def pcgrad(g1, g2):"""

# Anchor: the log line immediately after the 2-way merge block in step().
STEP_OLD = """    self.aux["log"]["total_grad"] = np.array(self.aux["grad"]["seq"])
"""
STEP_NEW = """    # ---------------- [germinal-developability] FlashTAP developability head ----------------
    # Runs after the AbLang/IgLM 2-way merge above; the three objectives
    # [AF2, AbLang/IgLM, FlashTAP] are re-merged only when a TAP head is
    # attached AND the scale ramp is past zero. When either is false the
    # upstream 2-way behaviour is untouched (zero-diff patch).
    tap_model = getattr(self, "tap_model", None)
    _tap_scale = self.opt.get("_tap_scale", 0.0)
    if tap_model is not None and _tap_scale > 0:
        tap_grad, tap_loss, tap_scores = tap_model.get_tap_grad(self.aux["seq"])
        self.aux["log"]["tap_loss"] = tap_loss
        self.aux["log"]["tap_scores"] = np.asarray(tap_scores).reshape(-1)
        self.aux["log"]["_tap_scale"] = float(_tap_scale)
        if verbose >= 2:
            self.aux["log"]["tap_grad_raw"] = np.array(tap_grad)
            tap_flat = tap_grad.ravel()
            self.aux["log"]["tap_grad_norm"] = float(np.linalg.norm(tap_flat))
        # Norm-match the TAP gradient to the (already merged) AF2+LM gradient,
        # exactly as the two-way AbLang head does before scaling.
        scaled_tap_grad = _tap_scale * normalize_ablm_grad(tap_grad, self.aux["grad"]["seq"])
        if self.opt["grad_merge_method"]['scale']:
            # hierarchical: AF2 + AbLM already merged; add TAP on top
            self.aux["grad"]["seq"] = self.aux["grad"]["seq"] + scaled_tap_grad
        elif self.opt["grad_merge_method"]['mgda']:
            w3, g3 = mgda([self.aux["log"]["af_grad"],
                           self.aux["log"]["ablm_grad"],
                           scaled_tap_grad])
            self.aux["log"]["tap_mgda_weights"] = np.asarray(w3)
            self.aux["grad"]["seq"] = g3
        elif self.opt["grad_merge_method"]['pcgrad']:
            self.aux["grad"]["seq"] = _pcgrad_multi([self.aux["log"]["af_grad"],
                                                     self.aux["log"]["ablm_grad"],
                                                     scaled_tap_grad])

    self.aux["log"]["total_grad"] = np.array(self.aux["grad"]["seq"])
"""

# Anchor: last line of the ablm_scale ramp inside design().
RAMP_OLD = """        self.opt["_ablm_scale"] = max(self.opt["_ablm_scale"] * max(((i+1)/iters), soft), min_ablm_scale)
"""
RAMP_NEW = """        self.opt["_ablm_scale"] = max(self.opt["_ablm_scale"] * max(((i+1)/iters), soft), min_ablm_scale)
      # FlashTAP scale ramp: mirrors the ablm_scale ramp above (germinal-developability)
      if self.opt.get("tap_scale") is not None and sum(self.opt["tap_scale"]) >= 0:
        if soft>=1:
          self.opt["_tap_scale"] = self.opt["tap_scale"][-2]
          min_tap_scale = self.opt["_tap_scale"]
        else:
          self.opt["_tap_scale"] = self.opt["tap_scale"][1]
          min_tap_scale = self.opt["tap_scale"][0]
        self.opt["_tap_scale"] = max(self.opt["_tap_scale"] * max(((i+1)/iters), soft), min_tap_scale)
"""


def apply(repo_root: Path) -> None:
    f = repo_root / "colabdesign" / "colabdesign" / "af" / "design.py"
    src = f.read_text()
    if "# ---------------- [germinal-developability] FlashTAP developability head ----------------" in src:
        print("[001] already applied, skipping")
        return
    for old, new, tag in [
        (IMPORT_OLD, IMPORT_NEW, "import"),
        (STEP_OLD, STEP_NEW, "step"),
        (RAMP_OLD, RAMP_NEW, "ramp"),
    ]:
        assert src.count(old) == 1, f"[001] anchor '{tag}' not unique/found in af/design.py"
        src = src.replace(old, new, 1)
    f.write_text(src)
    print("[001] af/design.py patched (import, step TAP block, _tap_scale ramp)")


def check(repo_root: Path) -> None:
    src = (repo_root / "colabdesign" / "colabdesign" / "af" / "design.py").read_text()
    for tag, marker in [
        ("import", "from germinal_tap.merge import pcgrad_multi as _pcgrad_multi"),
        ("step", "# ---------------- [germinal-developability] FlashTAP developability head ----------------"),
        ("ramp", "# FlashTAP scale ramp"),
    ]:
        assert src.count(marker) == 1, f"[001] check failed for '{tag}'"
    print("[001] ok")