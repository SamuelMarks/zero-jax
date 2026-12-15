"""Deterministic stateless PRNG sampling built from canonical compiler operations."""

from __future__ import annotations

import math
from collections.abc import Sequence

import ml_switcheroo_compiler.ops as _original_ops
from ml_switcheroo_compiler.core.config import config as _core_config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import Tensor

from zero_jax._proxy._canonical import (
    c_add,
    c_arange,
    c_div,
    c_mul,
    c_neg,
    c_reshape,
    c_squeeze,
    c_sub,
    c_sum,
    c_where,
    c_zeros,
    is_traced_call,
)
from zero_jax._proxy._pure_special import erfinv
from zero_jax._types import ArrayLikeSpec, DTypeSpec, NamedProtocol, RealScalar, ShapeSpec, TensorOrScalar

_PARK_MILLER_MOD: float = 2147483647.0
_PARK_MILLER_A1: float = 16807.0
_PARK_MILLER_A2: float = 48271.0


def _t_op(x: TensorOrScalar) -> Tensor:
    """Ensure ``x`` is a compiler ``Tensor``.

    Args:
        x: Tensor or scalar operand.

    Returns:
        Tensor: Compiler ``Tensor``.
    """
    return x if isinstance(x, Tensor) else _original_ops.array(x)


def _normalize_shape(shape: ShapeSpec | ArrayLikeSpec) -> tuple[int, ...]:
    """Normalize a shape specification into a concrete ``tuple[int, ...]``.

    Args:
        shape: Shape integer, sequence of integers, or ``None``.

    Returns:
        tuple[int, ...]: Concrete shape tuple.
    """
    if shape is None:
        return ()
    if isinstance(shape, int):
        return (shape,)
    if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
        return tuple(int(d) for d in shape if isinstance(d, int))
    return ()


def _resolve_dtype(dtype: DTypeSpec, default: DType) -> DType:
    """Resolve a frontend dtype specification into a canonical compiler ``DType``.

    Args:
        dtype: Optional ``DType``, string, Python scalar type, or ``NamedProtocol``.
        default: Default ``DType`` when ``dtype`` is ``None``.

    Returns:
        DType: Resolved compiler ``DType``.
    """
    if dtype is None:
        return default
    if isinstance(dtype, DType):
        return dtype
    if dtype is float:
        return _core_config.default_float_dtype
    if dtype is int:
        return DType.Int32
    if dtype is bool:
        return DType.Bool
    if dtype is complex:
        return DType.Complex64
    raw_str = dtype.name if isinstance(dtype, NamedProtocol) else (dtype.__name__ if isinstance(dtype, type) else str(dtype))
    cleaned = raw_str.strip().lower().removeprefix("dtype.")
    if "bfloat" in cleaned or "float8" in cleaned:
        return DType.Float32
    if "int4" in cleaned:
        return DType.Int8
    for member in DType:
        if member.value == cleaned:
            return member
    return default


def _cast_to_dtype(x: Tensor, target: DType) -> Tensor:
    """Cast ``x`` to ``target`` dtype when ``x.dtype != target``.

    Args:
        x: Input tensor.
        target: Desired compiler ``DType``.

    Returns:
        Tensor: Tensor with ``target`` dtype.
    """
    if x.dtype == target:
        return x
    if is_traced_call(x) and "float" in target.value and "float" in x.dtype.value:
        return x
    return _t_op(_original_ops.cast(x, target))


def _fmod_prime(val: Tensor) -> Tensor:
    """Compute exact modular reduction ``val mod (2^31 - 1)`` using ``floor(val / M)`` in ``Float64``.

    Args:
        val: Non-negative ``Float64`` tensor with magnitudes below ``2^53``.

    Returns:
        Tensor: Reduced tensor in ``[0, 2^31 - 2]``.
    """
    q = _t_op(_original_ops.floor(c_div(val, _PARK_MILLER_MOD)))
    return c_sub(val, c_mul(q, _PARK_MILLER_MOD))


def _derive_seed_scalar(key: TensorOrScalar) -> Tensor:
    """Derive a deterministic ``Float64`` scalar tensor in ``[0, 2^31 - 2]`` from PRNG ``key``.

    Args:
        key: Input PRNG key tensor or array-like seed.

    Returns:
        Tensor: 0-D ``Float64`` seed tensor.
    """
    kt = _t_op(key)
    key_dims = [int(d) for d in kt.shape if isinstance(d, int)]
    num_elems = math.prod(key_dims) if key_dims else (1 if not kt.shape else 0)
    if num_elems == 0:
        return _original_ops.array(0.0, dtype=DType.Float64)
    kf = _cast_to_dtype(kt, DType.Float64)
    flat = c_reshape(kf, (num_elems,))
    weights = c_add(c_mul(c_arange(0, num_elems, 1, DType.Float64), 40503.0), 1.0)
    mixed = c_sum(_fmod_prime(c_mul(_t_op(_original_ops.abs(flat)), weights)))
    return _fmod_prime(mixed)


def _uniform_unit_flat(key: TensorOrScalar, count: int, stream_offset: int = 0) -> Tensor:
    """Generate ``count`` deterministic open-interval ``(0, 1)`` samples in ``Float64``.

    Args:
        key: PRNG key tensor.
        count: Positive number of flat elements to sample.
        stream_offset: Stream decorrelation offset for multi-stream transforms (e.g. Box-Muller).

    Returns:
        Tensor: 1-D ``Float64`` tensor of length ``count`` with values in ``(0, 1)``.
    """
    seed = _derive_seed_scalar(key)
    idx = c_arange(1 + stream_offset, count + 1 + stream_offset, 1, DType.Float64)
    s0 = _fmod_prime(c_add(c_add(c_mul(seed, _PARK_MILLER_A1), c_mul(idx, 1234567.0)), 1013904223.0))
    s1 = _fmod_prime(c_add(c_add(c_mul(s0, _PARK_MILLER_A2), c_mul(idx, 40503.0)), 17.0))
    s2 = _fmod_prime(c_add(c_mul(s1, _PARK_MILLER_A2), 1.0))
    s3 = _fmod_prime(c_mul(s2, _PARK_MILLER_A2))
    return c_div(c_add(s3, 0.5), _PARK_MILLER_MOD)


def uniform(
    key: TensorOrScalar,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
    minval: RealScalar | TensorOrScalar = 0.0,
    maxval: RealScalar | TensorOrScalar = 1.0,
) -> Tensor:
    """Sample deterministic uniform random values in ``[minval, maxval)`` via pure compiler ops.

    Args:
        key: PRNG key tensor.
        shape: Output tensor shape.
        dtype: Desired floating-point output ``DType``.
        minval: Inclusive lower bound.
        maxval: Exclusive upper bound.

    Returns:
        Tensor: Uniformly distributed random tensor.
    """
    norm_shape = _normalize_shape(shape)
    out_dt = _resolve_dtype(dtype, _core_config.default_float_dtype)
    count = math.prod(norm_shape) if norm_shape else 1
    if count == 0:
        return c_zeros(norm_shape, dtype=out_dt)
    u = _uniform_unit_flat(key, count, stream_offset=0)
    shaped = c_squeeze(u, axis=0) if not norm_shape else c_reshape(u, norm_shape)
    cast_u = _cast_to_dtype(shaped, out_dt)
    span = c_sub(maxval, minval)
    return c_add(minval, c_mul(cast_u, span))


def normal(
    key: TensorOrScalar,
    shape: ShapeSpec | ArrayLikeSpec = (),
    dtype: DTypeSpec = None,
) -> Tensor:
    """Sample deterministic standard normal ``N(0, 1)`` values via Box-Muller in pure compiler ops.

    Args:
        key: PRNG key tensor.
        shape: Output tensor shape.
        dtype: Desired floating-point output ``DType``.

    Returns:
        Tensor: Standard normal random tensor.
    """
    norm_shape = _normalize_shape(shape)
    out_dt = _resolve_dtype(dtype, _core_config.default_float_dtype)
    count = math.prod(norm_shape) if norm_shape else 1
    if count == 0:
        return c_zeros(norm_shape, dtype=out_dt)
    u1 = _uniform_unit_flat(key, count, stream_offset=0)
    u2 = _uniform_unit_flat(key, count, stream_offset=count + 7919)
    radius = _t_op(_original_ops.sqrt(c_mul(-2.0, _t_op(_original_ops.log(u1)))))
    theta = c_mul(2.0 * math.pi, u2)
    z = c_mul(radius, _t_op(_original_ops.cos(theta)))
    shaped = c_squeeze(z, axis=0) if not norm_shape else c_reshape(z, norm_shape)
    return _cast_to_dtype(shaped, out_dt)


def randint(
    key: TensorOrScalar,
    shape: ShapeSpec | ArrayLikeSpec,
    minval: int | TensorOrScalar,
    maxval: int | TensorOrScalar,
    dtype: DTypeSpec = None,
) -> Tensor:
    """Sample deterministic uniform integers in ``[minval, maxval)`` via pure compiler ops.

    Args:
        key: PRNG key tensor.
        shape: Output tensor shape.
        minval: Inclusive integer lower bound.
        maxval: Exclusive integer upper bound.
        dtype: Desired integer output ``DType``.

    Returns:
        Tensor: Uniform random integer tensor.
    """
    norm_shape = _normalize_shape(shape)
    out_dt = _resolve_dtype(dtype, DType.Int32)
    count = math.prod(norm_shape) if norm_shape else 1
    if count == 0:
        return c_zeros(norm_shape, dtype=out_dt)
    u = _uniform_unit_flat(key, count, stream_offset=104729)
    shaped = c_squeeze(u, axis=0) if not norm_shape else c_reshape(u, norm_shape)
    lo = _cast_to_dtype(_t_op(minval), DType.Float64) if isinstance(minval, Tensor) else float(int(minval)) if isinstance(minval, int) else 0.0
    hi = _cast_to_dtype(_t_op(maxval), DType.Float64) if isinstance(maxval, Tensor) else float(int(maxval)) if isinstance(maxval, int) else 1.0
    span = _t_op(_original_ops.maximum(c_sub(hi, lo), 1.0))
    floored = c_add(lo, _t_op(_original_ops.floor(c_mul(shaped, span))))
    return _cast_to_dtype(floored, out_dt)


def bernoulli(
    key: TensorOrScalar,
    p: RealScalar | TensorOrScalar = 0.5,
    shape: ShapeSpec | ArrayLikeSpec = None,
) -> Tensor:
    """Sample deterministic boolean Bernoulli random variables with success probability ``p``.

    Args:
        key: PRNG key tensor.
        p: Probability of ``True`` (scalar or broadcastable tensor).
        shape: Optional output shape (defaults to ``p.shape`` if ``p`` is a ``Tensor``, else ``()``).

    Returns:
        Tensor: Boolean tensor of Bernoulli samples.
    """
    eff_shape: ShapeSpec | ArrayLikeSpec = tuple(int(d) for d in p.shape if isinstance(d, int)) if (shape is None and isinstance(p, Tensor)) else (() if shape is None else shape)
    norm_shape = _normalize_shape(eff_shape)
    count = math.prod(norm_shape) if norm_shape else 1
    if count == 0:
        return c_zeros(norm_shape, dtype=DType.Bool)
    u = _uniform_unit_flat(key, count, stream_offset=224737)
    shaped = c_squeeze(u, axis=0) if not norm_shape else c_reshape(u, norm_shape)
    u_f32 = _cast_to_dtype(shaped, _core_config.default_float_dtype)
    return _t_op(_original_ops.less(u_f32, p))


def truncated_normal(
    key: TensorOrScalar,
    lower: TensorOrScalar,
    upper: TensorOrScalar,
    shape: ShapeSpec | ArrayLikeSpec = None,
    dtype: DTypeSpec = None,
) -> Tensor:
    """Sample deterministic truncated standard normal values in ``[lower, upper]`` via inverse CDF.

    Args:
        key: PRNG key tensor.
        lower: Lower truncation bound.
        upper: Upper truncation bound.
        shape: Output tensor shape.
        dtype: Desired floating-point output ``DType``.

    Returns:
        Tensor: Truncated normal random tensor.
    """
    norm_shape = _normalize_shape(() if shape is None else shape)
    out_dt = _resolve_dtype(dtype, _core_config.default_float_dtype)
    u = uniform(key, shape=norm_shape, dtype=out_dt, minval=0.0, maxval=1.0)
    lo = _cast_to_dtype(_t_op(lower), out_dt) if isinstance(lower, Tensor) else float(lower) if isinstance(lower, (int, float)) else -2.0
    hi = _cast_to_dtype(_t_op(upper), out_dt) if isinstance(upper, Tensor) else float(upper) if isinstance(upper, (int, float)) else 2.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    cdf_lo = c_mul(0.5, c_add(1.0, _t_op(_original_ops.erf(c_mul(lo, inv_sqrt2)))))
    cdf_hi = c_mul(0.5, c_add(1.0, _t_op(_original_ops.erf(c_mul(hi, inv_sqrt2)))))
    p = c_add(cdf_lo, c_mul(u, c_sub(cdf_hi, cdf_lo)))
    arg = _t_op(_original_ops.minimum(0.999999, _t_op(_original_ops.maximum(-0.999999, c_sub(c_mul(2.0, p), 1.0)))))
    z = c_mul(math.sqrt(2.0), _cast_to_dtype(erfinv(arg), out_dt))
    clamped = _t_op(_original_ops.minimum(hi, _t_op(_original_ops.maximum(lo, z))))
    return c_where(_t_op(_original_ops.greater_equal(lo, hi)), _t_op(lo), clamped)


__all__ = [
    "bernoulli",
    "normal",
    "randint",
    "truncated_normal",
    "uniform",
]
