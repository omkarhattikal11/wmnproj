"""Checks against published reference values (3GPP TR 38.811 / TR 38.821).

These pin the model to numbers from the specifications, not just to itself.
The same reference set is shown to the user on the website's Validation tab.
"""

from __future__ import annotations

import pytest

from src.validation.reference_checks import run_reference_checks


@pytest.mark.parametrize("check", run_reference_checks(include_monte_carlo=False), ids=lambda c: c["id"])
def test_reference_check_passes(check: dict) -> None:
    assert check["passed"], (
        f"{check['name']}: computed {check['computed']} vs expected {check['expected']} "
        f"(tolerance {check['tolerance']})"
    )


def test_paper9_monte_carlo_reference_checks() -> None:
    checks = [c for c in run_reference_checks(include_monte_carlo=True) if c["group"] == "Paper [9]"]
    assert checks
    assert all(c["passed"] for c in checks)
