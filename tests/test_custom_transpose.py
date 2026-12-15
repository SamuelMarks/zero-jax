"""Tests for zero_jax.custom_transpose."""

from __future__ import annotations

import zero_jax.custom_transpose as mod


def test_custom_transpose() -> None:
    """Test custom_transpose."""
    empty = mod.custom_transpose()
    assert empty() is None

    def _triple(x: int) -> int:
        """Multiply ``x`` by 3.

        Args:
            x: Integer input.

        Returns:
            int: Tripled value.
        """
        return x * 3

    def _triple_rule(g: int) -> tuple[int]:
        """Transpose rule multiplying ``g`` by 3.

        Args:
            g: Cotangent integer.

        Returns:
            tuple[int]: Single-element cotangent tuple.
        """
        return (g * 3,)

    ct = mod.custom_transpose(_triple)
    assert ct.def_transpose(_triple_rule) is _triple_rule
    assert ct(4) == 12
