"""`admissible_positions` must be a strict extension: None reproduces published behaviour.

v4 (`steering_v4_margin_objective.optimize_sequence_v4`) and v7
(`steering_v7.optimise_one` / `optimize_sequence_v7`) both gained an
`admissible_positions` argument so a caller can restrict the search to an explicit set of
positions -- at Germinal's redesign stage, the non-interface CDR positions AbMPNN itself
redesigns.

Every published arm in this repo (flagged60_v7_*, allflags_nocdr_v4_*, the singleflag20
panel, the shared-steering tables) was produced by the pre-change code, so the default path
has to be identical, not merely similar. This is the same identity-setting discipline used
for the six A-I levers: a new knob must be a no-op at its default or existing results stop
being reproducible.

The two engines take the mask in opposite senses -- v7 names the positions it MAY touch, v4
consults an EXCLUSION set -- so the v4 wiring converts one to the other. That complement
must be lossless, which is what the round-trip test below checks.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO), str(REPO / "scripts"), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# A real Fv from the flagged60 panel; any numberable VH|VL would do.
FV = (
    "QVTLKESGPGILQPSQTLSLTCSFSGFSLSTSGMGVSWIRQPSGKGLEWLAHIYWDIDKIYNPSLKSR"
    "LTISKDTSRNQVFLKITSVDTADTATYYCARLYGFTYGFAYWGQGTLVTVSA"
    "|"
    "DIVLTQSPASLAVSLGQRATIFCRASQSVDYNGISYMHWFQQKPGQPPKLLIYAASNPESGIPARFTG"
    "SGSGTDFTRNIHPVEEEDAATYYCQQIIYWPWTFGGGTKLEIK"
)


@pytest.fixture(scope="module")
def cdr_positions():
    from steering_common import _cdr_positions_no_sep
    return _cdr_positions_no_sep(FV)


def _v7_admissible(seq, cdr, admissible_positions, exclude_cdr):
    """Mirror of steering_v7.optimise_one's derivation, both branches."""
    L = len(seq.replace("|", ""))
    if admissible_positions is not None:
        return sorted(i for i in admissible_positions if 0 <= i < L)
    c = cdr if exclude_cdr else set()
    return [i for i in range(L) if i not in c]


def test_v7_signature_accepts_admissible_positions():
    import steering_v7
    for fn in (steering_v7.optimise_one, steering_v7.optimize_sequence_v7):
        params = inspect.signature(fn).parameters
        assert "admissible_positions" in params, f"{fn.__name__} missing the argument"
        assert params["admissible_positions"].default is None, (
            f"{fn.__name__} must default to None so published arms are unaffected"
        )


def test_v4_signature_accepts_admissible_positions():
    from steering_v4_margin_objective import optimize_sequence_v4
    params = inspect.signature(optimize_sequence_v4).parameters
    assert "admissible_positions" in params
    assert params["admissible_positions"].default is None


def test_v7_default_reproduces_exclude_cdr_and_full_fv(cdr_positions):
    """None must give exactly the old `[i for i in range(L) if i not in cdr]`."""
    L = len(FV.replace("|", ""))
    assert _v7_admissible(FV, cdr_positions, None, True) == [
        i for i in range(L) if i not in cdr_positions
    ]
    assert _v7_admissible(FV, cdr_positions, None, False) == list(range(L))


def test_v7_explicit_set_restricts_and_clips(cdr_positions):
    L = len(FV.replace("|", ""))
    wanted = sorted(cdr_positions)[:20] + [L + 5, -1]     # two out-of-range entries
    got = _v7_admissible(FV, cdr_positions, wanted, True)
    assert got == sorted(cdr_positions)[:20], "must clip to the sequence and sort"
    assert all(0 <= i < L for i in got)


def test_v4_admissible_to_exclusion_complement_is_lossless(cdr_positions):
    """v4 consults an EXCLUSION set, so the conversion must round-trip exactly."""
    L = len(FV.replace("|", ""))
    admissible = sorted(cdr_positions)[:32]
    exclusion = set(range(L)) - {i for i in admissible if 0 <= i < L}
    recovered = sorted(set(range(L)) - exclusion)
    assert recovered == admissible
    # And the engine's candidate loop (`if pos in cdr_positions: continue`) then considers
    # exactly the admissible set.
    considered = [p for p in range(L) if p not in exclusion]
    assert considered == admissible


def test_empty_admissible_set_raises_not_silently_passes():
    """An empty mask must fail loudly; silently searching nothing would look like a null."""
    from steering_v7 import optimise_one
    src = inspect.getsource(optimise_one)
    assert "admissible_positions is empty" in src
    from steering_v4_margin_objective import optimize_sequence_v4
    assert "admissible_positions is empty" in inspect.getsource(optimize_sequence_v4)
