"""Window functions, polynomial operations, contractions, and linear algebra products for zero_jax.numpy."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Sequence

import ml_switcheroo_compiler as _ml_switcheroo_compiler
from ml_switcheroo_compiler import Tensor
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.tensor import TensorConfig as _TensorConfig
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

import zero_jax._compiler_proxy_ops as ops
from zero_jax._types import (
    ArrayLikeSpec,
    ArrayProtocol,
    AxisSpec,
    ConfigValue,
    DTypeSpec,
    PrecisionType,
    PyTree,
    VariadicCallable,
)
from zero_jax.numpy._creation import arange, array, asarray, ones
from zero_jax.numpy._dtypes import float32
from zero_jax.numpy._indexing_set import where
from zero_jax.numpy._math import cos, i0, maximum, sqrt
from zero_jax.numpy._ndarray import _to_tensor, _wrap, ndarray
from zero_jax.numpy._reductions import sum
from zero_jax.numpy.polynomial import poly, polyadd, polyder, polydiv, polyfit, polyint, polymul, polysub, polyval, roots
from zero_jax.numpy.tensor_utils import to_array as _to_array


def bartlett(M: int) -> ndarray:
    """Return the Bartlett window.

    Args:
        M: Number of points in the output window.

    Returns:
        The window.
    """
    if M < 1:
        return array([], dtype=float32)
    if M == 1:
        return ones((1,), dtype=float32)
    n = arange(0, M, dtype=float32)
    half = (M - 1) / 2.0
    return where(n <= half, 2.0 * n / (M - 1), 2.0 - 2.0 * n / (M - 1))


def blackman(M: int) -> ndarray:
    """Return the Blackman window.

    Args:
        M: Number of points in the output window.

    Returns:
        The window.
    """
    if M < 1:
        return array([], dtype=float32)
    if M == 1:
        return ones((1,), dtype=float32)
    import math

    n = arange(0, M, dtype=float32)
    factor = 2.0 * math.pi / (M - 1)
    return 0.42 - 0.5 * cos(factor * n) + 0.08 * cos(2.0 * factor * n)


def hamming(M: int | float) -> ndarray:
    """Return the Hamming window of length ``M``.

    Args:
        M: Number of points in the output window.

    Returns:
        ndarray: The Hamming window array.
    """
    m_int = int(M)
    if m_int < 1:
        return array([], dtype=float32)
    if m_int == 1:
        return ones((1,), dtype=float32)
    import math

    n = arange(0, m_int, dtype=float32)
    return 0.54 - 0.46 * cos(2.0 * math.pi * n / (m_int - 1))


def hanning(M: int | float) -> ndarray:
    """Return the Hanning (Hann) window of length ``M``.

    Args:
        M: Number of points in the output window.

    Returns:
        ndarray: The Hanning window array.
    """
    m_int = int(M)
    if m_int < 1:
        return array([], dtype=float32)
    if m_int == 1:
        return ones((1,), dtype=float32)
    import math

    n = arange(0, m_int, dtype=float32)
    return 0.5 - 0.5 * cos(2.0 * math.pi * n / (m_int - 1))


def kaiser(M: int, beta: ArrayLikeSpec) -> ndarray:
    """Return the Kaiser window.

    Args:
        M: Number of points in the output window.
        beta: Shape parameter for window.

    Returns:
        The window.
    """
    if M < 1:
        return array([], dtype=float32)
    if M == 1:
        return ones((1,), dtype=float32)
    n = arange(0, M, dtype=float32)
    alpha = (M - 1) / 2.0
    ratio = (n - alpha) / alpha
    arg = beta * sqrt(maximum(1.0 - ratio * ratio, 0.0))
    return i0(arg) / i0(beta)


def convolve(
    a: ArrayLikeSpec,
    v: ArrayLikeSpec,
    mode: str = "full",
    *,
    precision: PrecisionType = None,
    preferred_element_type: DTypeSpec = None,
) -> ndarray:
    """Returns the discrete, linear convolution of two one-dimensional sequences.

    Args:
        a: First input sequence.
        v: Second input sequence.
        mode: 'full', 'valid', or 'same'.
        precision: Numerical precision.
        preferred_element_type: Optional dtype.

    Returns:
        Discrete, linear convolution of a and v.
    """
    # Pass kwargs supported by JAX if applicable, otherwise base ops
    return _wrap(ops.convolve(_to_tensor(a), _to_tensor(v), mode=mode))


def correlate(
    a: ArrayLikeSpec,
    v: ArrayLikeSpec,
    mode: str = "valid",
    *,
    precision: PrecisionType = None,
    preferred_element_type: DTypeSpec = None,
) -> ndarray:
    """Cross-correlation of two 1-dimensional sequences.

    Args:
        a: First input sequence.
        v: Second input sequence.
        mode: 'valid', 'same', or 'full'.
        precision: Numerical precision.
        preferred_element_type: Optional dtype.

    Returns:
        Discrete cross-correlation of a and v.
    """
    return _wrap(ops.correlate(_to_tensor(a), _to_tensor(v), mode=mode))


def cov(
    m: ArrayLikeSpec,
    y: ArrayLikeSpec = None,
    rowvar: bool = True,
    bias: bool = False,
    ddof: ArrayLikeSpec = None,
    fweights: ArrayLikeSpec = None,
    aweights: ArrayLikeSpec = None,
) -> ndarray:
    """Estimate a covariance matrix, given data and weights.

    Args:
        m: A 1-D or 2-D array containing multiple variables and observations.
        y: An additional set of variables and observations.
        rowvar: If rowvar is True, each row represents a variable.
        bias: Default normalization is False.
        ddof: Degrees of freedom.
        fweights: Frequency weights.
        aweights: Observation vector weights.

    Returns:
        The covariance matrix of the variables.
    """
    y_tensor = _to_tensor(y) if y is not None else None
    ddof_op: int | float | Tensor | None = None if ddof is None else (ddof if isinstance(ddof, (int, float)) else _to_tensor(ddof))
    fw_op: int | float | Tensor | None = None if fweights is None else (fweights if isinstance(fweights, (int, float)) else _to_tensor(fweights))
    aw_op: int | float | Tensor | None = None if aweights is None else (aweights if isinstance(aweights, (int, float)) else _to_tensor(aweights))
    return _wrap(
        ops.cov(
            _to_tensor(m),
            y=y_tensor,
            rowvar=rowvar,
            bias=bias,
            ddof=ddof_op,
            fweights=fw_op,
            aweights=aw_op,
        )
    )


def corrcoef(x: ArrayLikeSpec, y: ArrayLikeSpec = None, rowvar: bool = True) -> ndarray:
    """Return Pearson product-moment correlation coefficients.

    Args:
        x: A 1-D or 2-D array containing multiple variables and observations.
        y: An additional set of variables and observations.
        rowvar: If rowvar is True, each row represents a variable.

    Returns:
        The correlation coefficient matrix of the variables.
    """
    return _wrap(ops.corrcoef(_to_tensor(x), _to_tensor(y) if y is not None else None, rowvar=rowvar))


def einsum(subscripts: str, *operands: ArrayLikeSpec) -> ndarray:
    """Evaluate the Einstein summation convention on the operands.

    Args:
        subscripts: Argument subscripts.
        *operands: Argument operands.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    tensors = [_to_tensor(a) for a in operands]
    return _wrap(ops.einsum(subscripts, *tensors))


def einsum_path(subscripts: str, *operands: ArrayLikeSpec, optimize: str | None = "auto") -> tuple[PyTree, str]:
    """Evaluates the lowest cost contraction order for an einsum expression.

    Args:
        subscripts: Specifies the subscripts for summation.
        *operands: These are the arrays for the operation.
        optimize: Choose the type of path.

    Returns:
        tuple[PyTree, str]: A tuple of (path, string_representation).
    """
    raw = ops.einsum_path(subscripts, *[_to_tensor(o) for o in operands], optimize=optimize)
    if isinstance(raw, tuple) and len(raw) >= 2:
        p0 = raw[0]
        path_val: PyTree = list(p0) if isinstance(p0, (list, tuple)) and all(isinstance(v, (int, str, tuple)) for v in p0) else str(p0)
        return path_val, str(raw[1])
    return str(raw), str(raw)


def dot(a: ArrayLikeSpec, b: ArrayLikeSpec) -> ndarray:
    """Dot product of two arrays routed through canonical compiler operations.

    Args:
        a (ArrayLikeSpec): Argument a.
        b (ArrayLikeSpec): Argument b.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    import math

    t_a = _to_tensor(a)
    t_b = _to_tensor(b)
    if len(t_a.shape) == 0 or len(t_b.shape) == 0:
        return _wrap(ops.multiply(t_a, t_b))
    if len(t_a.shape) == 1 and len(t_b.shape) == 1:
        return _wrap(ops.sum(ops.multiply(t_a, t_b)))
    if len(t_b.shape) == 1:
        return _wrap(ops.squeeze(ops.matmul(t_a, ops.expand_dims(t_b, -1)), axis=-1))
    if len(t_a.shape) == 1 and len(t_b.shape) == 2:
        return _wrap(ops.squeeze(ops.matmul(ops.expand_dims(t_a, 0), t_b), axis=0))
    if len(t_b.shape) == 2:
        return _wrap(ops.matmul(t_a, t_b))
    k_raw = t_a.shape[-1]
    k_dim = k_raw if isinstance(k_raw, int) else 1
    b_moved = ops.moveaxis(t_b, -2, 0)
    a_flat = ops.reshape(t_a, (-1, k_dim))
    b_tail_ints = [d for d in b_moved.shape[1:] if isinstance(d, int)]
    b_rest = math.prod(b_tail_ints) if b_tail_ints else 1
    b_flat = ops.reshape(b_moved, (k_dim, b_rest))
    prod = ops.matmul(a_flat, b_flat)
    out_shape = (*t_a.shape[:-1], *t_b.shape[:-2], t_b.shape[-1])
    return _wrap(ops.reshape(prod, out_shape))


def vdot(a: ArrayLikeSpec, b: ArrayLikeSpec) -> ndarray:
    """Return the dot product of two vectors.

    Args:
        a (ArrayLikeSpec): Argument a.
        b (ArrayLikeSpec): Argument b.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.vdot(_to_tensor(a), _to_tensor(b)))


def vecdot(x1: ArrayLikeSpec, x2: ArrayLikeSpec, /, *, axis: int = -1) -> ndarray:
    """Execute ``vecdot``.

    Args:
        x1: Input parameter ``x1``.
        x2: Input parameter ``x2``.
        axis: Input parameter ``axis``.

    Returns:
        ndarray: The operation result.
    """
    return sum(asarray(x1) * asarray(x2), axis=axis)


def inner(a: ArrayLikeSpec, b: ArrayLikeSpec) -> ndarray:
    """Inner product of two arrays.

    Args:
        a (ArrayLikeSpec): Argument a.
        b (ArrayLikeSpec): Argument b.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.inner(_to_tensor(a), _to_tensor(b)))


def outer(a: ArrayLikeSpec, b: ArrayLikeSpec) -> ndarray:
    """Compute the outer product of two vectors.

    Args:
        a (ArrayLikeSpec): Argument a.
        b (ArrayLikeSpec): Argument b.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.outer(_to_tensor(a), _to_tensor(b)))


def matmul(a: ArrayLikeSpec, b: ArrayLikeSpec) -> ndarray:
    """Matrix product of two arrays.

    Args:
        a (ArrayLikeSpec): Argument a.
        b (ArrayLikeSpec): Argument b.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.matmul(_to_tensor(a), _to_tensor(b)))


def tensordot(a: ArrayLikeSpec, b: ArrayLikeSpec, axes: int | tuple[Sequence[int], Sequence[int]] | Sequence[int] | Sequence[Sequence[int]] = 2) -> ndarray:
    """Compute tensor dot product along specified axes.

    Args:
        a (ArrayLikeSpec): Argument a.
        b (ArrayLikeSpec): Argument b.
        axes (ArrayLikeSpec): Argument axes.

    Returns:
        ndarray: The result of the operation.
    """
    norm_axes: int | tuple[Sequence[int], Sequence[int]]
    if isinstance(axes, int):
        norm_axes = axes
    elif len(axes) == 2 and isinstance(axes[0], Sequence) and isinstance(axes[1], Sequence):
        norm_axes = ([int(v) for v in axes[0]], [int(v) for v in axes[1]])
    else:
        flat_ax = [int(v) for v in axes if isinstance(v, int)]
        norm_axes = ([flat_ax[0]], [flat_ax[1]]) if len(flat_ax) == 2 else 2
    return _wrap(ops.tensordot(_to_tensor(a), _to_tensor(b), axes=norm_axes))


def kron(a: ArrayLikeSpec, b: ArrayLikeSpec) -> ndarray:
    """Kronecker product of two arrays.

    Args:
        a: First input array.
        b: Second input array.

    Returns:
        ndarray: The Kronecker product of ``a`` and ``b``.
    """
    from zero_jax.numpy._manipulation import atleast_2d, reshape

    a_arr = asarray(a)
    b_arr = asarray(b)
    if a_arr.ndim == 1 and b_arr.ndim == 1:
        da = a_arr.shape[0] if isinstance(a_arr.shape[0], int) else 1
        db = b_arr.shape[0] if isinstance(b_arr.shape[0], int) else 1
        return reshape(outer(a_arr, b_arr), (da * db,))
    a_2d = atleast_2d(a_arr)
    b_2d = atleast_2d(b_arr)
    ra = a_2d.shape[0] if isinstance(a_2d.shape[0], int) else 1
    rb = b_2d.shape[0] if isinstance(b_2d.shape[0], int) else 1
    ca = a_2d.shape[1] if isinstance(a_2d.shape[1], int) else 1
    cb = b_2d.shape[1] if isinstance(b_2d.shape[1], int) else 1
    prod = a_2d[:, None, :, None] * b_2d[None, :, None, :]
    return reshape(prod, (ra * rb, ca * cb))


def cross(a: ArrayLikeSpec, b: ArrayLikeSpec, axisa: int = -1, axisb: int = -1, axisc: int = -1, axis: int | None = None) -> ndarray:
    """JAX API implementation for cross.

    Args:
        a: Argument a.
        b: Argument b.
        axisa: Argument axisa.
        axisb: Argument axisb.
        axisc: Argument axisc.
        axis: Argument axis.

    Returns:
        ndarray: The result.
    """
    return _wrap(
        ops.cross(
            _to_tensor(a),
            _to_tensor(b),
            axes={"axisa": axisa, "axisb": axisb, "axisc": axisc, "axis": axis},
        )
    )


def trace(
    a: ArrayLikeSpec,
    offset: int = 0,
    axis1: int = 0,
    axis2: int = 1,
    dtype: DTypeSpec = None,
    out: ArrayLikeSpec = None,
) -> ndarray:
    """Execute ``trace``.

    Args:
        a: Input parameter ``a``.
        offset: Input parameter ``offset``.
        axis1: Input parameter ``axis1``.
        axis2: Input parameter ``axis2``.
        dtype: Input parameter ``dtype``.
        out: Input parameter ``out``.

    Returns:
        ndarray: The operation result.
    """
    from ml_switcheroo_compiler.ops import trace as _trace

    from zero_jax.numpy._dtypes import astype

    _ = out
    res = _wrap(ensure_tensor(_trace(_to_tensor(a), offset=offset, axis1=axis1, axis2=axis2)))
    return astype(res, dtype) if dtype is not None else res


def matvec(x1: ArrayLikeSpec, x2: ArrayLikeSpec, /) -> ndarray:
    """Compute matrix-vector product of ``x1`` and ``x2``.

    Args:
        x1: Matrix array of shape ``(..., M, N)``.
        x2: Vector array of shape ``(..., N)``.

    Returns:
        ArrayLikeSpec: Matrix-vector product of shape ``(..., M)``.
    """
    return _wrap(ops.squeeze(ops.matmul(_to_tensor(x1), ops.expand_dims(_to_tensor(x2), -1)), axis=-1))


def vecmat(x1: ArrayLikeSpec, x2: ArrayLikeSpec, /) -> ndarray:
    """Compute vector-matrix product of ``x1`` and ``x2``.

    Args:
        x1: Vector array of shape ``(..., M)``.
        x2: Matrix array of shape ``(..., M, N)``.

    Returns:
        ArrayLikeSpec: Vector-matrix product of shape ``(..., N)``.
    """
    return _wrap(ops.squeeze(ops.matmul(ops.expand_dims(_to_tensor(x1), -2), _to_tensor(x2)), axis=-2))


__all__ = [
    "bartlett",
    "blackman",
    "convolve",
    "corrcoef",
    "correlate",
    "cov",
    "cross",
    "dot",
    "einsum",
    "einsum_path",
    "hamming",
    "hanning",
    "inner",
    "kaiser",
    "kron",
    "matmul",
    "matvec",
    "outer",
    "poly",
    "polyadd",
    "polyder",
    "polydiv",
    "polyfit",
    "polyint",
    "polymul",
    "polysub",
    "polyval",
    "roots",
    "tensordot",
    "trace",
    "vdot",
    "vecdot",
    "vecmat",
]
