"""Patch 002: attach the FlashTAP head in ``germinal/design/design.py``.

Reads the ``tap`` section of the run config, builds a module-cached
``FlashTAPHead``, attaches it to the (also module-cached) ``af_model``, and
arms the ``_tap_scale`` ramp via ``opt["tap_scale"]``. ``reset()`` clears the
reference-sequence state every trajectory.

Config layout (add to any run yaml):

    tap:
      enabled: true
      tap_scale: [0.0, 0.15, 0.3, 1.0]
      tap_temp: 0.6
      tap_refold_every: 10
      tap_merge: "pcgrad"          # "pcgrad" | "mgda" | "scale"
      ... (see src/germinal_tap/config.py for the full key list)
"""
from __future__ import annotations

from pathlib import Path

# Anchor: right after the model is fetched from the module cache.
ANCHOR_OLD = """    af_model = germinal_design._af_model
"""
ANCHOR_NEW = """    af_model = germinal_design._af_model

    # ---------------- [germinal-developability] FlashTAP developability head ----------------
    # Lazy attach: only when the config opts in. The head is module-cached
    # (one loaded FlashTAP per device), so repeated design calls are cheap.
    tap_config_dict = run_settings.get("tap")
    tap_head = None
    if tap_config_dict is not None:
        from germinal_tap.config import TapConfig
        from germinal_tap.head import get_shared_head

        if tap_config_dict.get("enabled", True):
            cfg = TapConfig.from_dict(
                tap_config_dict,
                vh_len=run_settings.get("vh_len"),
                vl_len=run_settings.get("vl_len"),
                vh_first=run_settings.get("vh_first"),
                tap_device=tap_config_dict.get("tap_device", ablm_device or "cuda"),
            )
            tap_head = get_shared_head(cfg)
            tap_head.reset()  # fresh reference-sequence state per trajectory
            af_model.tap_model = tap_head
            af_model.opt["tap_scale"] = list(cfg.tap_scale)
            print(
                f"[germinal_tap] FlashTAP head attached (merge={cfg.tap_merge}, "
                f"scale={list(cfg.tap_scale)}, temp={cfg.tap_temp}, "
                f"refold_every={cfg.tap_refold_every})",
                flush=True,
            )
        else:
            af_model.tap_model = None
        # Always re-arm the flag so config removal actually disables the ramp.
        if tap_head is None:
            af_model.opt["tap_scale"] = None
"""


def apply(repo_root: Path) -> None:
    f = repo_root / "germinal" / "design" / "design.py"
    src = f.read_text()
    if "[germinal-developability] FlashTAP developability head" in src:
        print("[002] already applied, skipping")
        return
    assert src.count(ANCHOR_OLD) == 1, "[002] anchor not unique/found in germinal/design/design.py"
    src = src.replace(ANCHOR_OLD, ANCHOR_NEW, 1)
    f.write_text(src)
    print("[002] germinal/design/design.py patched (tap head attach + reset)")


def check(repo_root: Path) -> None:
    src = (repo_root / "germinal" / "design" / "design.py").read_text()
    assert src.count("[germinal-developability] FlashTAP developability head") == 1, "[002] check failed"
    print("[002] ok")