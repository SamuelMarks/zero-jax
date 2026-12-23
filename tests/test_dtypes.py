"""Tests for zero_jax.dtypes."""

from __future__ import annotations

from ml_switcheroo_ir import DType

import zero_jax.dtypes as mod
import zero_jax.numpy as jnp


class _NamedDType:
    """Helper implementing NamedProtocol."""

    name = "float16"


def test_extended_scalar_types() -> None:
    """Verify extended scalar classes and attributes."""
    bf = mod.bfloat16(1.5)
    assert bf.value == 1.5
    assert bf.name == "bfloat16"
    assert mod.bcomplex32(1.0 + 2.0j).dtype == "bcomplex32"
    assert mod.complex32(1.0 + 2.0j).dtype == "complex32"
    assert mod.float4_e2m1fn(1.0).dtype == "float4_e2m1fn"
    assert mod.float6_e2m3fn(1.0).dtype == "float6_e2m3fn"
    assert mod.float6_e3m2fn(1.0).dtype == "float6_e3m2fn"
    assert mod.float8_e3m4(1.0).dtype == "float8_e3m4"
    assert mod.float8_e4m3(1.0).dtype == "float8_e4m3"
    assert mod.float8_e4m3b11fnuz(1.0).dtype == "float8_e4m3b11fnuz"
    assert mod.float8_e4m3fn(1.0).dtype == "float8_e4m3fn"
    assert mod.float8_e4m3fnuz(1.0).dtype == "float8_e4m3fnuz"
    assert mod.float8_e5m2(1.0).dtype == "float8_e5m2"
    assert mod.float8_e5m2fnuz(1.0).dtype == "float8_e5m2fnuz"
    assert mod.float8_e5m3fnu(1.0).dtype == "float8_e5m3fnu"
    assert mod.float8_e8m0fnu(2.0).dtype == "float8_e8m0fnu"
    assert mod.int1(0).dtype == "int1"
    assert mod.int2(1).dtype == "int2"
    assert mod.int4(2).dtype == "int4"
    assert mod.uint1(1).dtype == "uint1"
    assert mod.uint2(2).dtype == "uint2"
    assert mod.uint4(2).dtype == "uint4"
    assert mod.extended(0).dtype == "extended"
    assert mod.prng_key(0).dtype == "prng_key"


def test_resolve_dtype_name_variants() -> None:
    """Verify _resolve_dtype_name across all supported input representations."""
    assert mod._resolve_dtype_name(None) == "float32"
    assert mod._resolve_dtype_name(DType("float32")) == "float32"
    assert mod._resolve_dtype_name(_NamedDType()) == "float16"
    assert mod._resolve_dtype_name("INT32") == "int32"
    assert mod._resolve_dtype_name(float) == "float32"
    assert mod._resolve_dtype_name(int) == "int32"
    assert mod._resolve_dtype_name(bool) == "bool"
    assert mod._resolve_dtype_name(complex) == "complex64"
    assert mod._resolve_dtype_name(123) == "123"


def test_canonicalize_dtype() -> None:
    """Verify canonicalize_dtype normalizes 64-bit types to 32-bit defaults."""
    assert mod.canonicalize_dtype("float64") == "float32"
    assert mod.canonicalize_dtype("int64") == "int32"
    assert mod.canonicalize_dtype("uint64") == "uint32"
    assert mod.canonicalize_dtype("complex128") == "complex64"
    assert mod.canonicalize_dtype("float16") == "float16"


def test_finfo_and_iinfo() -> None:
    """Verify finfo and iinfo machine limits."""
    f32 = mod.finfo("float32")
    assert f32.bits == 32
    assert f32.eps > 0
    f64 = mod.finfo("float64")
    assert f64.bits == 64

    i32 = mod.iinfo("int32")
    assert i32.bits == 32
    assert i32.min < 0 < i32.max
    i4 = mod.iinfo("int4")
    assert i4.bits == 4
    assert i4.min == -8 and i4.max == 7


def test_issubdtype() -> None:
    """Verify issubdtype hierarchy checks."""
    assert mod.issubdtype("float32", "float32") is True
    assert mod.issubdtype("float32", "floating") is True
    assert mod.issubdtype("int32", "signedinteger") is True
    assert mod.issubdtype("uint8", "unsignedinteger") is True
    assert mod.issubdtype("complex64", "complexfloating") is True
    assert mod.issubdtype("int32", "floating") is False


def test_result_type_and_scalar_type_of() -> None:
    """Verify result_type promotion and scalar_type_of."""
    assert mod.result_type() == "float32"
    arr = jnp.array([1, 2])
    assert mod.result_type(arr, 1.0) == "float32"
    assert mod.result_type(True, 1) == "int32"
    assert mod.result_type("unknown_dtype") == "bool"

    assert mod.scalar_type_of(1.0) is float
    assert mod.scalar_type_of(1) is int
    assert mod.scalar_type_of(True) is bool
    assert mod.scalar_type_of(1 + 2j) is complex


def test_tier0_dtype_identity_and_witness_roundtrips() -> None:
    """Verify ``zero_jax.dtypes``, ``numpy._dtypes``, and ``lax.types`` share Tier-0 ``ml_switcheroo_types`` identity."""
    import ml_switcheroo_types as mst

    import zero_jax.lax.types as lax_types
    import zero_jax.numpy._dtypes as np_dtypes

    for target_mod in (mod, np_dtypes, lax_types):
        assert target_mod.DType is mst.DType
        assert target_mod.DTYPE_FLOATING is mst.DTYPE_FLOATING
        assert target_mod.DTYPE_INEXACT is mst.DTYPE_INEXACT
        assert target_mod.DTYPE_INTEGER is mst.DTYPE_INTEGER
        assert target_mod.DTYPE_COMPLEX_FLOATING is mst.DTYPE_COMPLEX_FLOATING
        assert target_mod.DTYPE_NUMBER is mst.DTYPE_NUMBER
        assert target_mod.DTYPE_EQ is mst.DTYPE_EQ
        assert target_mod.DTYPE_ORD is mst.DTYPE_ORD
        assert target_mod.DTYPE_HASH is mst.DTYPE_HASH
        assert target_mod.DTYPE_STR_CODEC is mst.DTYPE_STR_CODEC
        assert target_mod.parse_dtype_result is mst.parse_dtype_result

    parsed_bf16 = mod.parse_dtype_result("bf16")
    assert isinstance(parsed_bf16, mst.Ok) and parsed_bf16.value is mst.DType.bfloat16
    wire = mod.DTYPE_STR_CODEC.encode(mst.DType.float32)
    decoded = mod.DTYPE_STR_CODEC.decode(wire)
    assert isinstance(decoded, mst.Ok) and mod.DTYPE_EQ.eq(decoded.value, mst.DType.float32)
    assert mod.DTYPE_HASH.hash_value(mst.DType.int32) == mod.DTYPE_HASH.hash_value(mst.DType.Int32)
    assert np_dtypes.float8_e4m3fn.canonical_dtype is mst.DType.float8_e4m3fn
    assert np_dtypes.int2.canonical_dtype is mst.DType.int2
    assert np_dtypes.uint2.canonical_dtype is mst.DType.uint2
    assert np_dtypes.float4_e2m1fn.canonical_dtype is mst.DType.Float16
    assert mod.finfo(jnp.float4_e2m1fn).bits == 4
    assert mod.finfo(jnp.float6_e2m3fn).bits == 6
    assert mod.finfo(jnp.float6_e3m2fn).bits == 6
    assert mod.finfo(jnp.float8_e3m4).bits == 8
    assert mod.finfo(jnp.float8_e4m3).bits == 8
    assert mod.finfo(jnp.float8_e5m3fnu).bits == 8
    assert mod.finfo(jnp.float8_e8m0fnu).bits == 8
    assert mod.iinfo(jnp.int1).bits == 1
    assert mod.iinfo(jnp.uint1).bits == 1
    assert mod.iinfo(jnp.int2).bits == 2
    assert mod.iinfo(jnp.uint2).bits == 2
    assert mod.issubdtype(jnp.bcomplex32, "complexfloating") is True
    assert mod.issubdtype(jnp.complex32, "complexfloating") is True
    assert mod.issubdtype(jnp.float4_e2m1fn, "floating") is True
    assert mod.issubdtype(jnp.int1, "signedinteger") is True
    assert mod.issubdtype(jnp.uint1, "unsignedinteger") is True
    assert float(jnp.float4_e2m1fn(1.5).item().real) == 1.5
    assert float(jnp.float8_e8m0fnu(4.0).item().real) == 4.0
    assert int(jnp.int2(-1).item().real) == -1
    assert int(jnp.uint1(1).item().real) == 1
    assert jnp.bcomplex32(1.0 + 2.0j).tolist() == (1.0 + 2.0j)
    assert jnp.complex32(3.0 - 1.0j).tolist() == (3.0 - 1.0j)
    assert jnp.ones((2,), dtype=jnp.bcomplex32).shape == (2,)
    assert jnp.ones((2,), dtype=jnp.float8_e8m0fnu).shape == (2,)
    assert jnp.ones((2,), dtype=jnp.float6_e2m3fn).shape == (2,)
    assert jnp.ones((2,), dtype=jnp.int1).shape == (2,)
    assert jnp.ones((2,), dtype=jnp.uint2).shape == (2,)
    assert mod._resolve_dtype_name("bf16") == "bfloat16"
    assert mod._resolve_dtype_name("float8_e4m3fnuz") == "float8_e4m3fnuz"
    assert mod._resolve_dtype_name("unknown_custom_dtype") == "unknown_custom_dtype"
