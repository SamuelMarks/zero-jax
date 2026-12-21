"""Tests for tests/test_dtypes_added.py."""

from __future__ import annotations

import zero_jax.dtypes as mod


def test_float0() -> None:
    """Verify float0 returns the symbolic tangent dtype identifier."""
    from zero_jax._config_internal import enable_x64

    assert mod.float0() == "float0"
    assert mod.canonicalize_dtype("float64") == "float32"
    with enable_x64(True):
        assert mod.canonicalize_dtype("float64") == "float64"
        assert mod.canonicalize_dtype("double") == "float64"
        assert mod.canonicalize_dtype("long") == "int64"


def test_dtypes_added_tier0_codec_and_categories() -> None:
    """Verify Tier-0 ``ml_switcheroo_types`` category membership and ``DTYPE_STR_CODEC`` round-trips."""
    import ml_switcheroo_types as mst

    assert mod.DType is mst.DType
    assert mst.DType.bfloat16 in mod.DTYPE_FLOATING
    assert mst.DType.complex64 in mod.DTYPE_COMPLEX_FLOATING
    assert mst.DType.complex64 in mod.DTYPE_INEXACT
    assert mst.DType.uint32 in mod.DTYPE_INTEGER
    assert mst.DType.int16 in mod.DTYPE_NUMBER
    decoded = mod.DTYPE_STR_CODEC.decode("bfloat16")
    assert isinstance(decoded, mst.Ok) and decoded.value is mst.DType.bfloat16
