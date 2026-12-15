"""Tests for zero_jax.custom_batching."""

from __future__ import annotations

import zero_jax.custom_batching as mod
import zero_jax.numpy as jnp
from tests.conftest import assert_allclose


def test_custom_vmap() -> None:
    """Test custom_vmap."""
    obj = mod.custom_vmap()
    assert obj() is None

    def _inc(x: int) -> int:
        """Increment ``x`` by 1.

        Args:
            x: Integer input.

        Returns:
            int: Incremented output.
        """
        return x + 1

    def _inc_rule(axis_size: int, in_batched: bool, x: int) -> tuple[int, bool]:
        """Batching rule incrementing ``x``.

        Args:
            axis_size: Batch dimension size.
            in_batched: Input batched flag.
            x: Batched value.

        Returns:
            tuple[int, bool]: ``(x + 1, True)``.
        """
        _ = (axis_size, in_batched)
        return (x + 1, True)

    fn = mod.custom_vmap(_inc)
    assert fn.def_vmap(_inc_rule) is _inc_rule
    assert fn(3) == 4


def test_sequential_vmap() -> None:
    """Test sequential_vmap."""
    vmapped = mod.sequential_vmap(lambda x: x * 2.0)
    assert_allclose(vmapped(jnp.array([1.0, 2.0])), [2.0, 4.0])
