"""005: make chai_lab import lazy in germinal/filters/chai.py

The scfv_pdl1 pipeline evaluates pdockq2 + AF2 external_* metrics and never
calls the Chai cofolder, yet `germinal.filters` imports chai.py at module
level, so the ~100MB chai_lab dependency (and its jax pins) would be required
unconditionally. Moving the import inside the function keeps the rest of the
pipeline runnable without chai installed, failing loudly only when the Chai
evaluator is actually requested.

Idempotent, anchor-asserted.
"""
from __future__ import annotations

from pathlib import Path

MARKER_TOP = "# [germinal_tap:005] chai_lab imported lazily"


def apply(repo_root: Path) -> None:
    f = repo_root / "germinal" / "filters" / "chai.py"
    src = f.read_text()
    if MARKER_TOP in src:
        print("[005] already applied, skipping")
        return
    assert "def generate_unique_hash" in src, "[005] unexpected upstream layout"
    old = "from chai_lab.chai1 import run_inference\n"
    assert src.count(old) == 1, "[005] chai import line not unique/found"
    new = (
        MARKER_TOP + "\n"
        "def _run_inference(*args, **kwargs):\n"
        "    try:\n"
        "        from chai_lab.chai1 import run_inference as _ri\n"
        "    except ImportError as e:\n"
        "        raise RuntimeError(\n"
        "            '[germinal_tap:005] chai_lab not installed; install chai-lab to use the Chai evaluator'\n"
        "        ) from e\n"
        "    return _ri(*args, **kwargs)\n"
    )
    src = src.replace(old, new, 1)
    call = "    candidates = run_inference("
    assert src.count(call) == 1, "[005] expected exactly one run_inference() call site"
    src = src.replace(call, "    candidates = _run_inference(", 1)
    f.write_text(src)
    print("[005] germinal/filters/chai.py patched (lazy chai_lab import)")


def check(repo_root: Path) -> None:
    src = (repo_root / "germinal" / "filters" / "chai.py").read_text()
    assert MARKER_TOP in src, "[005] check failed"
    assert src.count("from chai_lab.chai1 import") == 1, "[005] direct import still present"
    assert "as _ri" in src, "[005] lazy import missing"
    assert src.count("_run_inference(") == 2, "[005] call site not rewired"
    print("[005] ok")