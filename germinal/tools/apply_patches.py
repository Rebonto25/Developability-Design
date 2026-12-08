"""Apply the germinal_tap patches to the vendored germinal checkout.

Usage::

    python tools/apply_patches.py          # apply (idempotent, re-run is a no-op)
    python tools/apply_patches.py --check  # verify all patches are applied

Patches edit ``upstream/germinal`` IN PLACE (it is a git checkout, so
``git status`` / ``git stash`` undo everything). They are anchor-based: each
edit asserts its anchor appears exactly once, so re-running is safe and any
upstream refactor that moves an anchor fails loudly instead of corrupting.
"""
from __future__ import annotations

import argparse
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "upstream" / "germinal"

PATCH_MODULES = [
    "001_af_design_tap",
    "002_germinal_design_tap",
    "003_redesign_tap",
    "004_config_copy",
    "005_lazy_chai",
    "006_scoring_fixes",
]


def apply_all(check_only: bool = False) -> None:
    if not REPO.is_dir():
        sys.exit(f"vendored germinal checkout not found at {REPO}")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "patches"))
    import importlib

    for name in PATCH_MODULES:
        mod = importlib.import_module(name)
        if check_only:
            mod.check(REPO)
        else:
            mod.apply(REPO)
    if check_only:
        print("[check] all patches applied")
    else:
        print(f"[apply] {len(PATCH_MODULES)} patches applied against {REPO.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify the patches are applied")
    args = ap.parse_args()
    apply_all(check_only=args.check)