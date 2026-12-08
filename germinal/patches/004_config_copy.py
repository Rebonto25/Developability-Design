"""Patch 004: install the scFv_PDL1 + FlashTAP run config into the germinal clone.

The patch is a pure copy: ``germinal-developability/configs/run/scfv_tap.yaml``
(tracked, the source of truth) -> ``upstream/germinal/configs/run/`` so hydra
can pick it up by name, exactly like the shipped scfv_pdl1.yaml.
"""
from __future__ import annotations

from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "configs" / "run" / "scfv_tap.yaml"
DST = "configs/run/scfv_tap.yaml"


def apply(repo_root: Path) -> None:
    dst = repo_root / DST
    dst.write_text(SRC.read_text())
    print(f"[004] config copied: {SRC.name} -> {DST}")


def check(repo_root: Path) -> None:
    dst = repo_root / DST
    assert dst.exists() and dst.read_text() == SRC.read_text(), "[004] check failed"
    print("[004] ok")