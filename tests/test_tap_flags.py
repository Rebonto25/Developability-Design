"""Regression tests for the one canonical discrete TAP flag definition."""
from __future__ import annotations

import pytest

from developable_design.tap_flags import assign_tap_flag, is_tap_flagged


@pytest.mark.parametrize(
    ("metric", "value", "expected"),
    [
        ("PSH", 95.81, "red"),
        ("PSH", 95.82, "amber"),
        ("PSH", 110.88, "amber"),
        ("PSH", 110.89, "green"),
        ("PSH", 168.60, "green"),
        ("PSH", 168.61, "amber"),
        ("PSH", 204.59, "amber"),
        ("PSH", 204.60, "red"),
        ("PPC", 1.33, "green"),
        ("PPC", 1.34, "amber"),
        ("PPC", 4.20, "amber"),
        ("PPC", 4.21, "red"),
        ("PNC", 2.01, "green"),
        ("PNC", 2.02, "amber"),
        ("PNC", 4.43, "amber"),
        ("PNC", 4.44, "red"),
        ("SFvCSP", -35.71, "red"),
        ("SFvCSP", -35.70, "amber"),
        ("SFvCSP", -6.04, "amber"),
        ("SFvCSP", -6.03, "green"),
    ],
)
def test_canonical_boundaries(metric: str, value: float, expected: str) -> None:
    assert assign_tap_flag(metric, value) == expected
    assert is_tap_flagged(metric, value) == (expected != "green")


def test_unknown_metric_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown TAP metric"):
        assign_tap_flag("not-a-metric", 0.0)
