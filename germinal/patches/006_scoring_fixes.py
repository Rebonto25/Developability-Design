"""006: fixes that the paper's Germinal runs needed for correct interface scores

Without these, upstream Germinal (1e1c1a5) silently scores every design wrong:

* ipSAE / pDockQ2 / LIS. Germinal calls an ``ipsae`` executable that its install never
  provides. The FileNotFoundError is caught, so those metrics are zero for every design.
  This patch vendors the ipSAE script (Dunbrack lab, MIT licence, header kept) as
  ``germinal/filters/third_party/ipsae.py`` and calls it with the running interpreter,
  in both the Protenix and the AF3 scorer.
* Protenix PAE output. The installed Protenix CLI defaults ``need_atom_confidence`` to
  False, so no PAE matrix is written and ipSAE/iPAE fall back to zero. The patch passes
  ``--need_atom_confidence True``.
* PyRosetta API. Newer PyRosetta's InterfaceAnalyzerMover takes a DockingPartners object
  instead of an "A_B" string.

Idempotent, anchor-asserted.
"""
from __future__ import annotations

import shutil
from pathlib import Path

MARK = "# [germinal_tap:006]"
IPSAE_SRC = Path(__file__).resolve().parent.parent / "third_party" / "ipsae.py"
SCRIPT_LINE = '_IPSAE_SCRIPT = os.path.join(os.path.dirname(__file__), "third_party", "ipsae.py")'


def _edit(f: Path, pairs, tag: str) -> None:
    src = f.read_text()
    if MARK in src:
        print(f"[006] {tag} already applied, skipping")
        return
    for old, new in pairs:
        assert src.count(old) == 1, f"[006] {tag}: anchor not unique/found: {old[:60]!r}"
        src = src.replace(old, new, 1)
    f.write_text(src)
    print(f"[006] {tag} patched")


def apply(repo_root: Path) -> None:
    filters = repo_root / "germinal" / "filters"
    dst = filters / "third_party" / "ipsae.py"
    dst.parent.mkdir(exist_ok=True)
    shutil.copyfile(IPSAE_SRC, dst)

    header = f"\n{MARK} vendored ipSAE script, called with the running interpreter\n{SCRIPT_LINE}\n"
    _edit(filters / "protenix.py", [
        ("import subprocess\nimport os\n", "import subprocess\nimport sys\nimport os\n"),
        ("from Bio import PDB\n", "from Bio import PDB\n" + header),
        ('["ipsae", af3_compat_path, best_cif_path, "10", "10"]',
         '[sys.executable, _IPSAE_SCRIPT, af3_compat_path, best_cif_path, "10", "10"]'),
        ('        "--use_msa", str(use_msa),\n',
         '        "--use_msa", str(use_msa),\n        "--need_atom_confidence", "True",\n'),
    ], "protenix.py")
    _edit(filters / "af3.py", [
        ("import subprocess\nimport argparse\n", "import subprocess\nimport sys\nimport argparse\n"),
        ("import json\nimport shutil\n", "import json\n" + header + "import shutil\n"),
        ('["ipsae", full_confidences, af3_structure, "10", "10"]',
         '[sys.executable, _IPSAE_SCRIPT, full_confidences, af3_structure, "10", "10"]'),
    ], "af3.py")
    _edit(filters / "pyrosetta_utils.py", [
        ("from pyrosetta.rosetta.core.pose import Pose\n",
         f"from pyrosetta.rosetta.core.pose import Pose, DockingPartners  {MARK}\n"),
        ('    iam.set_interface("A_B")\n',
         '    iam.set_interface(DockingPartners.docking_partners_from_string(f"{target_chain}_{binder_chain}"))\n'),
    ], "pyrosetta_utils.py")


def check(repo_root: Path) -> None:
    filters = repo_root / "germinal" / "filters"
    assert (filters / "third_party" / "ipsae.py").is_file(), "[006] ipsae.py not vendored"
    for name in ("protenix.py", "af3.py", "pyrosetta_utils.py"):
        src = (filters / name).read_text()
        assert MARK in src, f"[006] {name} not patched"
        assert '["ipsae",' not in src, f"[006] {name} still calls a bare ipsae executable"
    assert '"--need_atom_confidence", "True"' in (filters / "protenix.py").read_text(), "[006] PAE flag missing"
    print("[006] ok")
