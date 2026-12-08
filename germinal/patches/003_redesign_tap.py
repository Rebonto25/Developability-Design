"""Patch 003: TAP bias at the AbMPNN redesign stage.

In ``germinal/filters/redesign.py::get_abmpnn_sequences``: after the unique
candidates are sorted by AbMPNN score but BEFORE the ``max_mpnn_sequences``
truncation, optionally re-rank / refine them with FlashTAP
(``germinal_tap.redesign_bias.bias_abmpnn_results``). Gated by
``tap.redesign_bias`` in the config; off by default.
"""
from __future__ import annotations

from pathlib import Path

ANCHOR_OLD = """    # Sort by AbMPNN score (lower is better) and limit to max sequences
    abmpnn_sequences = sorted(unique_sequences.values(), key=lambda x: x["score"])
    max_sequences = run_settings.get("max_mpnn_sequences", 4)
"""
ANCHOR_NEW = """    # Sort by AbMPNN score (lower is better) and limit to max sequences
    abmpnn_sequences = sorted(unique_sequences.values(), key=lambda x: x["score"])

    # ---------------- [germinal-developability] TAP redesign bias ----------------
    # Re-rank by (abmpnn_score - redesign_lambda * P(any TAP flag)) and, when
    # enabled, CDR micro-refinement with FlashTAP gradients — applied to the
    # FULL unique pool, before the max_mpnn_sequences truncation.
    tap_settings = run_settings.get("tap")
    if (
        tap_settings is not None
        and tap_settings.get("enabled", True)
        and tap_settings.get("redesign_bias", False)
    ):
        from germinal_tap.config import TapConfig
        from germinal_tap.redesign_bias import bias_abmpnn_results

        cfg = TapConfig.from_dict(
            tap_settings,
            vh_len=run_settings.get("vh_len"),
            vl_len=run_settings.get("vl_len"),
            vh_first=run_settings.get("vh_first"),
        )
        print(f"[germinal_tap] applying TAP redesign bias (lambda={cfg.redesign_lambda})",
              flush=True)
        abmpnn_sequences = bias_abmpnn_results(
            abmpnn_sequences, run_settings, trajectory_pdb_af, cfg,
            # AbMPNN's own fixed-position string, so the refinement gradient can be
            # restricted to the CDR residues AbMPNN actually redesigns.
            residues_to_fix=residues_to_fix,
        )

    max_sequences = run_settings.get("max_mpnn_sequences", 4)
"""


def apply(repo_root: Path) -> None:
    f = repo_root / "germinal" / "filters" / "redesign.py"
    src = f.read_text()
    if "# ---------------- [germinal-developability] TAP redesign bias ----------------" in src:
        print("[003] already applied, skipping")
        return
    assert src.count(ANCHOR_OLD) == 1, "[003] anchor not unique/found in germinal/filters/redesign.py"
    src = src.replace(ANCHOR_OLD, ANCHOR_NEW, 1)
    f.write_text(src)
    print("[003] germinal/filters/redesign.py patched (TAP redesign bias hook)")


def check(repo_root: Path) -> None:
    src = (repo_root / "germinal" / "filters" / "redesign.py").read_text()
    assert src.count("# ---------------- [germinal-developability] TAP redesign bias ----------------") == 1, "[003] check failed"
    print("[003] ok")