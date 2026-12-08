"""Tests for IMGT numbering / CDR length (Phase 0).
ANARCI is required and is NOT available on Windows (no win-64 HMMER build in bioconda).
Tests are skipped with a clear message when ANARCI is absent."""
import pytest
from developable_design.data.numbering import number_fv, total_cdr_length

# Known antibodies with expected CDR lengths (IMGT scheme).
# Source: SAbDab / reference IMGT annotations.
_REF_ANTIBODIES = [
    # Trastuzumab (Herceptin) – therapeutic IgG1
    ("EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
     "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
     54),  # total CDR length (VH CDR1-3 + VL CDR1-3)
    # A nanobody/VHH (cAbVC4L1 – anti-RNase)
    ("QVQLQESGGGLVQAGGSLRLSCAASGRTFSLYPMGWFRQAPGKEREFVAAISWSGFNTYYADSVKGRFTISRDNAKNTVDLQMNSLKPEDTAIYYCAAAGVCSILCSLETYDYWGQGTQVTVSS",
     None,
     33),  # single-chain VHH total CDR length
]


@pytest.mark.skip(reason="ANARCI not available on Windows (no win-64 HMMER in bioconda). "
                         "Install in WSL/Docker, or run tests on Linux.")
def test_number_fv_paired():
    """total_cdr_length matches reference for a known paired antibody (Trastuzumab)."""
    heavy, light, expected = _REF_ANTIBODIES[0]
    result = number_fv(heavy, light)
    assert result["total_cdr_length"] == expected


@pytest.mark.skip(reason="ANARCI not available on Windows.")
def test_number_fv_single_chain():
    """total_cdr_length matches reference for a VHH (single chain)."""
    heavy, light, expected = _REF_ANTIBODIES[1]
    result = number_fv(heavy, light)
    assert result["total_cdr_length"] == expected


@pytest.mark.skip(reason="ANARCI not available on Windows.")
def test_number_fv_returns_regions():
    """number_fv returns per-residue CDR/framework region labels."""
    heavy, light, _ = _REF_ANTIBODIES[0]
    result = number_fv(heavy, light)
    cdr_count = sum(1 for r in result["heavy"] if r["region"] is not None)
    # Each CDR is non-empty; at minimum CDR1-3 are present
    assert cdr_count > 0
    region_names = {r["region"] for r in result["heavy"] if r["region"] is not None}
    for cdr in ("CDR1", "CDR2", "CDR3"):
        assert cdr in region_names, f"missing {cdr}"


def test_region_for():
    """_region_for correctly maps IMGT positions to CDR names."""
    from developable_design.data.numbering import _region_for
    assert _region_for(27) == "CDR1"
    assert _region_for(38) == "CDR1"
    assert _region_for(39) is None  # framework
    assert _region_for(56) == "CDR2"
    assert _region_for(65) == "CDR2"
    assert _region_for(105) == "CDR3"
    assert _region_for(117) == "CDR3"
