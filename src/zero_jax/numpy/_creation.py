"""Array creation routines for zero_jax.numpy."""

from __future__ import annotations

import builtins
import typing
from collections.abc import Callable, Iterable, Sequence
from typing import Literal

import ml_switcheroo_compiler as _ml_switcheroo_compiler
from ml_switcheroo_compiler import Tensor
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.tensor import TensorConfig as _TensorConfig
from ml_switcheroo_compiler.core.tensor import ensure_tensor

import zero_jax._compiler_proxy_ops as ops
from zero_jax._proxy._canonical import _resolve_cast_dtype
from zero_jax._types import (
    ArrayLikeSpec,
    ArrayProtocol,
    ConfigValue,
    DTypeSpec,
    P,
    PyTree,
    R,
    RealScalar,
    ShapeDim,
    ShapeSpec,
    VariadicCallable,
    as_variadic_callable,
)
from zero_jax.numpy._dtypes import astype, float32, int32
from zero_jax.numpy._ndarray import _to_tensor, _wrap, ndarray
from zero_jax.numpy.tensor_utils import to_array as _to_array


def array(x: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Create an array.

    Args:
        x (ArrayLikeSpec): Argument x.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    res = x if isinstance(x, ndarray) else _wrap(_to_tensor(x))
    if dtype is not None:
        return astype(res, dtype)
    return res


def asarray(x: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Convert the input to an array.

    Args:
        x (ArrayLikeSpec): Argument x.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return array(x, dtype=dtype)


def _normalize_creation_shape(shape: ShapeSpec | ArrayLikeSpec) -> int | tuple[int, ...]:
    """Normalize an array creation ``shape`` parameter into ``int | tuple[int, ...]``.

    Args:
        shape: Shape integer, sequence of dims, or array-like specification.

    Returns:
        ShapeSpec: Normalized shape specification.
    """
    if isinstance(shape, int):
        return shape
    if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
        return tuple(d if isinstance(d, int) else int(str(d)) for d in shape)
    if isinstance(shape, (ndarray, Tensor)):
        return (int(shape.item().real),) if not shape.shape else tuple(int(d.item().real) for d in asarray(shape))
    return ()


def zeros(shape: ShapeSpec | ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return a new array of given shape and type, filled with zeros.

    Args:
        shape (ArrayLikeSpec): Argument shape.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    return _wrap(ops.zeros(shape=_normalize_creation_shape(shape), dtype=dt))


def ones(shape: ShapeSpec | ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return a new array of given shape and type, filled with ones.

    Args:
        shape (ArrayLikeSpec): Argument shape.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    return _wrap(ops.ones(shape=_normalize_creation_shape(shape), dtype=dt))


def empty(shape: ShapeSpec | ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return a new array of given shape and type, without initializing entries.

    Args:
        shape (ArrayLikeSpec): Argument shape.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    norm_s = _normalize_creation_shape(shape)
    tup_s = (norm_s,) if isinstance(norm_s, int) else norm_s
    return _wrap(ops.empty(shape=tup_s, dtype=dt))


def full(shape: ShapeSpec | ArrayLikeSpec, fill_value: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return a new array of given shape and type, filled with fill_value.

    Args:
        shape (ArrayLikeSpec): Argument shape.
        fill_value (ArrayLikeSpec): Argument fill_value.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    fv = fill_value if isinstance(fill_value, (int, float)) and not isinstance(fill_value, builtins.bool) else float(_to_tensor(fill_value).item().real)
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    return _wrap(ops.full(shape=_normalize_creation_shape(shape), fill_value=fv, dtype=dt))


def zeros_like(x: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return an array of zeros with the same shape and type as a given array.

    Args:
        x (ArrayLikeSpec): Argument x.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    return _wrap(ops.zeros_like(_to_tensor(x), dtype=dt))


def ones_like(x: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return an array of ones with the same shape and type as a given array.

    Args:
        x (ArrayLikeSpec): Argument x.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    return _wrap(ops.ones_like(_to_tensor(x), dtype=dt))


def empty_like(x: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return a new array with the same shape and type as a given array.

    Args:
        x (ArrayLikeSpec): Argument x.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    t = _to_tensor(x)
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    tup_s = tuple(int(d) for d in t.shape if isinstance(d, int))
    return _wrap(ops.empty(shape=tup_s, dtype=dt))


def full_like(x: ArrayLikeSpec, fill_value: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """Return a full array with the same shape and type as a given array.

    Args:
        x (ArrayLikeSpec): Argument x.
        fill_value (ArrayLikeSpec): Argument fill_value.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    fv_like = fill_value if isinstance(fill_value, (int, float)) and not isinstance(fill_value, builtins.bool) else float(_to_tensor(fill_value).item().real)
    dt_like = None if dtype is None else _resolve_cast_dtype(dtype)
    return _wrap(ops.full_like(_to_tensor(x), fill_value=fv_like, dtype=dt_like))


def _scalar_to_real(val: ArrayLikeSpec | ShapeDim, default: RealScalar = 0) -> RealScalar:
    """Coerce an ``arange`` bound into a Python ``int`` or ``float``.

    Args:
        val: Bound value (scalar, symbolic dim, or 0-D array).
        default: Default scalar when ``val`` is ``None``.

    Returns:
        RealScalar: Coerced Python real scalar.
    """
    if val is None:
        return default
    if isinstance(val, (int, float, builtins.bool)):
        return val
    if isinstance(val, complex):
        return float(val.real)
    if isinstance(val, (ndarray, Tensor)):
        it = val.item()
        return float(it.real) if isinstance(it, complex) else it
    return int(str(val))


def arange(start: ArrayLikeSpec | ShapeDim, stop: ArrayLikeSpec | ShapeDim = None, step: ArrayLikeSpec | ShapeDim = 1, dtype: DTypeSpec = None) -> ndarray:
    """Return evenly spaced values within a given interval.

    Args:
        start (ArrayLikeSpec): Argument start.
        stop (ArrayLikeSpec): Argument stop.
        step (ArrayLikeSpec): Argument step.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ndarray: The result of the operation.
    """
    resolved_dtype = _resolve_cast_dtype(dtype) if dtype is not None else None
    s_val = _scalar_to_real(start, 0)
    stop_val = None if stop is None else _scalar_to_real(stop, 0)
    step_val = _scalar_to_real(step, 1)
    return _wrap(ops.arange(start=s_val, stop=stop_val, step=step_val, dtype=resolved_dtype))


@typing.overload
def linspace(
    start: ArrayLikeSpec,
    stop: ArrayLikeSpec,
    num: int = 50,
    endpoint: builtins.bool = True,
    retstep: Literal[False] = False,
    dtype: DTypeSpec = None,
    axis: int = 0,
) -> ndarray:
    """Return evenly spaced numbers over a specified interval without ``step``.

    Args:
        start: Starting value.
        stop: End value.
        num: Number of samples.
        endpoint: Whether ``stop`` is included.
        retstep: ``False`` to return only the samples array.
        dtype: Output dtype.
        axis: Sample axis.

    Returns:
        ndarray: Evenly spaced samples.
    """


@typing.overload
def linspace(
    start: ArrayLikeSpec,
    stop: ArrayLikeSpec,
    num: int,
    endpoint: builtins.bool,
    retstep: Literal[True],
    dtype: DTypeSpec = None,
    axis: int = 0,
) -> tuple[ndarray, ndarray]:
    """Return evenly spaced numbers and spacing ``(samples, step)``.

    Args:
        start: Starting value.
        stop: End value.
        num: Number of samples.
        endpoint: Whether ``stop`` is included.
        retstep: ``True`` to return ``(samples, step)``.
        dtype: Output dtype.
        axis: Sample axis.

    Returns:
        tuple[ndarray, ndarray]: ``(samples, step)``.
    """


@typing.overload
def linspace(
    start: ArrayLikeSpec,
    stop: ArrayLikeSpec,
    num: int = 50,
    endpoint: builtins.bool = True,
    *,
    retstep: Literal[True],
    dtype: DTypeSpec = None,
    axis: int = 0,
) -> tuple[ndarray, ndarray]:
    """Return evenly spaced numbers and spacing ``(samples, step)`` via keyword ``retstep=True``.

    Args:
        start: Starting value.
        stop: End value.
        num: Number of samples.
        endpoint: Whether ``stop`` is included.
        retstep: ``True`` to return ``(samples, step)``.
        dtype: Output dtype.
        axis: Sample axis.

    Returns:
        tuple[ndarray, ndarray]: ``(samples, step)``.
    """


@typing.overload
def linspace(
    start: ArrayLikeSpec,
    stop: ArrayLikeSpec,
    num: int = 50,
    endpoint: builtins.bool = True,
    retstep: builtins.bool = False,
    dtype: DTypeSpec = None,
    axis: int = 0,
) -> ndarray | tuple[ndarray, ndarray]:
    """Return evenly spaced numbers over a specified interval.

    Args:
        start: Starting value.
        stop: End value.
        num: Number of samples.
        endpoint: Whether ``stop`` is included.
        retstep: Whether to also return step spacing.
        dtype: Output dtype.
        axis: Sample axis.

    Returns:
        ndarray | tuple[ndarray, ndarray]: Samples or ``(samples, step)``.
    """


def linspace(
    start: ArrayLikeSpec,
    stop: ArrayLikeSpec,
    num: int = 50,
    endpoint: builtins.bool = True,
    retstep: builtins.bool = False,
    dtype: DTypeSpec = None,
    axis: int = 0,
) -> ndarray | tuple[ndarray, ndarray]:
    """Return evenly spaced numbers over a specified interval.

    Args:
        start: Input parameter ``start``.
        stop: Input parameter ``stop``.
        num: Input parameter ``num``.
        endpoint: Input parameter ``endpoint``.
        retstep: Input parameter ``retstep``.
        dtype: Input parameter ``dtype``.
        axis: Input parameter ``axis``.

    Returns:
        ndarray | tuple[ndarray, ndarray]: The operation result.
    """
    if num < 0:
        raise ValueError(f"Number of samples, {num}, must be non-negative.")
    dt = config.default_float_dtype if dtype is None else _resolve_cast_dtype(dtype)
    if num == 0:
        return _wrap(ops.empty((0,), dtype=dt))

    start_arr = asarray(start, dtype=dt)
    stop_arr = asarray(stop, dtype=dt)
    step_denom = builtins.max(num - 1, 1) if endpoint else num
    step_arr = (stop_arr - start_arr) / float(step_denom)

    from ml_switcheroo_compiler.ops import add as backend_add
    from ml_switcheroo_compiler.ops import arange as backend_arange
    from ml_switcheroo_compiler.ops import multiply as backend_mul

    idx = ensure_tensor(backend_arange(0, num, 1, dtype=dt))
    res = ensure_tensor(backend_add(start_arr._tensor, ensure_tensor(backend_mul(idx, step_arr._tensor))))
    res_wrapped = _wrap(res)

    if axis != 0:
        res_wrapped = moveaxis(res_wrapped, 0, axis)

    if retstep:
        return res_wrapped, step_arr
    return res_wrapped


def logspace(
    start: ArrayLikeSpec,
    stop: ArrayLikeSpec,
    num: int = 50,
    endpoint: bool = True,
    base: float = 10.0,
    dtype: DTypeSpec = None,
    axis: int = 0,
) -> ndarray:
    """Return numbers spaced evenly on a log scale.

    Args:
        start (ArrayLikeSpec): Argument start.
        stop (ArrayLikeSpec): Argument stop.
        num (ArrayLikeSpec): Argument num.
        endpoint (ArrayLikeSpec): Argument endpoint.
        base (ArrayLikeSpec): Argument base.
        dtype (ArrayLikeSpec): Argument dtype.
        axis (ArrayLikeSpec): Argument axis.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    lin = linspace(start, stop, num, endpoint=endpoint, dtype=dtype, axis=axis)
    return power(base, lin)


def geomspace(
    start: ArrayLikeSpec,
    stop: ArrayLikeSpec,
    num: int = 50,
    endpoint: bool = True,
    dtype: DTypeSpec = None,
    axis: int = 0,
) -> ndarray:
    """Return numbers spaced evenly on a log scale (a geometric progression).

    Args:
        start: The starting value of the sequence.
        stop: The final value of the sequence, unless ``endpoint=False``.
        num: Number of samples to generate.
        endpoint: If ``True``, ``stop`` is the last sample.
        dtype: The type of the output array.
        axis: The axis in the result to store the samples.

    Returns:
        ArrayLikeSpec: Geometrically spaced samples.
    """
    log_start = log(asarray(start, dtype=float32))
    log_stop = log(asarray(stop, dtype=float32))
    res = exp(linspace(log_start, log_stop, num=num, endpoint=endpoint, axis=axis))
    if dtype is not None:
        return astype(res, dtype)
    return res


def eye(N: int, M: int | None = None, k: int = 0, dtype: DTypeSpec = None) -> ndarray:
    """Return a 2-D array with ones on the diagonal and zeros elsewhere.

    Args:
        N: Input parameter ``N``.
        M: Input parameter ``M``.
        k: Input parameter ``k``.
        dtype: Input parameter ``dtype``.

    Returns:
        The operation result.
    """
    if M is None:
        M = N
    if k == 0:
        dt_eye = None if dtype is None else _resolve_cast_dtype(dtype)
        return _wrap(ops.eye(N, M, dtype=dt_eye))

    row_idx = arange(N)
    col_idx = arange(M)
    row_k = add(row_idx, k)
    row_k_expand = expand_dims(row_k, 1)
    col_expand = expand_dims(col_idx, 0)
    res = equal(row_k_expand, col_expand)

    if dtype is None:
        import ml_switcheroo_compiler

        dtype = ml_switcheroo_compiler.core.dtype.DType.Float32
    return astype(res, dtype)


def identity(n: int, dtype: DTypeSpec = None) -> ndarray:
    """Return the identity array.

    Args:
        n (ArrayLikeSpec): Argument n.
        dtype (ArrayLikeSpec): Argument dtype.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    dt_id = None if dtype is None else _resolve_cast_dtype(dtype)
    return _wrap(ops.identity(n=n, dtype=dt_id))


def diag(v: ArrayLikeSpec, k: int = 0) -> ndarray:
    """JAX API implementation for diag.

    Args:
        v: Argument v.
        k: Argument k.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.diag(_to_tensor(v), diagonal=k))


def diagflat(v: ArrayLikeSpec, k: int = 0) -> ndarray:
    """Create a two-dimensional array with the flattened input as a diagonal.

    Args:
        v: Input data.
        k: Diagonal to set.

    Returns:
        The 2-D output array.
    """
    return _wrap(ops.diagflat(_to_tensor(v), k=k))


def tri(N: int, M: int | None = None, k: int = 0, dtype: DTypeSpec = float) -> ndarray:
    """Construct an array with ones at and below the given diagonal and zeros elsewhere.

    Args:
        N: Number of rows in the array.
        M: Number of columns in the array (defaults to ``N``).
        k: The sub-diagonal at and below which the array is filled.
        dtype: Data type of the returned array.

    Returns:
        ndarray: Lower-triangular indicator matrix of shape ``(N, M)``.
    """
    m_cols = int(N) if M is None else int(M)
    dt = float32 if dtype is float or dtype is None else dtype
    rows = arange(0, int(N), dtype=int32)[:, None]
    cols = arange(0, m_cols, dtype=int32)[None, :]
    return asarray(rows >= (cols - int(k)), dtype=dt)


def tril(m: ArrayLikeSpec, k: int = 0) -> ndarray:
    """JAX API implementation for tril.

    Args:
        m: Argument m.
        k: Argument k.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.tril(_to_tensor(m), diagonal=k))


def triu(m: ArrayLikeSpec, k: int = 0) -> ndarray:
    """JAX API implementation for triu.

    Args:
        m: Argument m.
        k: Argument k.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.triu(_to_tensor(m), diagonal=k))


def vander(x: ArrayLikeSpec, N: int | None = None, increasing: builtins.bool = False) -> ndarray:
    """Generate a Vandermonde matrix.

    Args:
        x: 1-D input array.
        N: Number of columns in the output (defaults to ``len(x)``).
        increasing: Order of the powers of the columns.

    Returns:
        ndarray: Vandermonde matrix.
    """
    arr = asarray(x)
    d0 = arr.shape[0]
    n_cols = (d0 if isinstance(d0, int) else 1) if N is None else int(N)
    exps = arange(0, n_cols, dtype=arr.dtype) if increasing else arange(n_cols - 1, -1, -1, dtype=arr.dtype)
    return arr[:, None] ** exps[None, :]


def meshgrid(*xi: ArrayLikeSpec, copy: builtins.bool = True, sparse: builtins.bool = False, indexing: str | None = "xy") -> tuple[ndarray, ...]:
    """Return coordinate matrices from coordinate vectors.

    Args:
        copy: Input parameter ``copy``.
        sparse: Input parameter ``sparse``.
        indexing: Input parameter ``indexing``.
        *xi: Input parameter ``xi``.

    Returns:
        tuple[ndarray, ...]: The operation result.
    """
    _ = copy
    tensors = [_to_tensor(x) for x in xi]

    ndim = len(tensors)
    if indexing == "xy" and ndim > 1:
        tensors[0], tensors[1] = tensors[1], tensors[0]

    s0 = (1,) * ndim
    output: list[Tensor] = []
    for i, t in enumerate(tensors):
        shape = list(s0)
        shape[i] = -1
        reshaped = ops.reshape(t, newshape=tuple(shape))
        output.append(reshaped)

    if not sparse:
        broadcast_shape = tuple(int(t.shape[0]) if isinstance(t.shape[0], int) else 1 for t in tensors)
        output = [ensure_tensor(ops.broadcast_to(t, broadcast_shape)) for t in output]

    if indexing == "xy" and ndim > 1:
        output[0], output[1] = output[1], output[0]

    return tuple(_wrap(t) for t in output)


@typing.overload
def indices(dimensions: Sequence[int] | ShapeSpec, dtype: DTypeSpec = None, sparse: Literal[False] = False) -> ndarray:
    """Overload for :func:`indices` when ``sparse=False`` returning a dense index grid ``ndarray``.

    Args:
        dimensions: Shape of the grid.
        dtype: Data type of the result.
        sparse: Must be ``False``.

    Returns:
        ndarray: Dense array of grid indices.
    """


@typing.overload
def indices(dimensions: Sequence[int] | ShapeSpec, dtype: DTypeSpec = None, *, sparse: Literal[True]) -> tuple[ndarray, ...]:
    """Overload for :func:`indices` with keyword ``sparse=True`` returning a tuple of index arrays.

    Args:
        dimensions: Shape of the grid.
        dtype: Data type of the result.
        sparse: Must be ``True``.

    Returns:
        tuple[ndarray, ...]: Sparse tuple of coordinate arrays.
    """


@typing.overload
def indices(dimensions: Sequence[int] | ShapeSpec, dtype: DTypeSpec, sparse: Literal[True]) -> tuple[ndarray, ...]:
    """Overload for :func:`indices` with positional ``sparse=True`` returning a tuple of index arrays.

    Args:
        dimensions: Shape of the grid.
        dtype: Data type of the result.
        sparse: Must be ``True``.

    Returns:
        tuple[ndarray, ...]: Sparse tuple of coordinate arrays.
    """


def indices(dimensions: Sequence[int] | ShapeSpec, dtype: DTypeSpec = None, sparse: builtins.bool = False) -> ndarray | tuple[ndarray, ...]:
    """Return an array representing the indices of a grid.

    Args:
        dimensions: The shape of the grid.
        dtype: Data type of the result.
        sparse: Return a sparse representation of the grid instead of a dense representation.

    Returns:
        ndarray | tuple[ndarray, ...]: If sparse is False: one array of grid indices. If True: a tuple of arrays.
    """
    dims = (dimensions,) if isinstance(dimensions, int) else tuple(int(d) if isinstance(d, int) else 1 for d in dimensions)
    dt = int32 if dtype is None else dtype
    axes = [arange(0, d, dtype=dt) for d in dims]
    grids = meshgrid(*axes, sparse=sparse, indexing="ij")
    if sparse:
        return grids
    return stack(list(grids), axis=0) if grids else empty((0,), dtype=dt)


def frombuffer(buffer: ArrayLikeSpec, dtype: DTypeSpec = float, count: int = -1, offset: int = 0) -> ndarray:
    """Interpret a buffer as a 1-dimensional array.

    Args:
        buffer: Buffer to read.
        dtype: Data-type of the returned array.
        count: Number of items to read.
        offset: Start reading the buffer from this offset.

    Returns:
        The constructed array.
    """
    if isinstance(buffer, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(buffer)[offset:]
        vals = list(raw_bytes)
        if count >= 0:
            vals = vals[:count]
        return array(vals, dtype=dtype)
    return array(buffer, dtype=dtype)


def fromfile(
    file: ArrayLikeSpec,
    dtype: DTypeSpec = float,
    count: int = -1,
    sep: str = "",
    offset: int = 0,
    *,
    like: ArrayLikeSpec = None,
) -> ndarray:
    """Construct an array from data in a text or binary file.

    Args:
        file: Open file object or filename.
        dtype: Data type of the returned array.
        count: Number of items to read (``-1`` means all).
        sep: Separator between items if file is a text file.
        offset: Byte offset from the current file position.
        like: Reference object for array creation.

    Returns:
        ArrayLikeSpec: Array read from the file.
    """
    import os

    if isinstance(file, (str, bytes)) and os.path.exists(file):
        with open(file, "r" if sep else "rb") as f:
            data = f.read()
        if isinstance(data, str):
            return fromstring(data, dtype=dtype, count=count, sep=sep or " ")
        return frombuffer(data, dtype=dtype, count=count, offset=offset)
    raise FileNotFoundError(f"File not found: {file!r}")


def fromfunction(
    function: Callable[P, R],
    shape: ShapeSpec,
    *,
    dtype: DTypeSpec = float,
    like: ArrayLikeSpec = None,
    **kwargs: PyTree,
) -> ndarray:
    """Construct an array by executing a function over each coordinate.

    Args:
        function: Callable accepting ``N`` coordinate arrays where ``N = len(shape)``.
        shape: Shape of the output array.
        dtype: Data-type of the coordinate arrays passed to ``function``.
        like: Reference object for array creation.
        **kwargs: Additional keyword arguments passed to ``function``.

    Returns:
        ndarray: Result of calling ``function`` on the coordinate grids.
    """
    _ = like
    var_fn = as_variadic_callable(function)
    coord_arr = indices(shape, dtype=dtype, sparse=False)
    res_val = var_fn(*coord_arr, **kwargs)
    return asarray(res_val) if isinstance(res_val, (ndarray, Tensor, int, float, builtins.bool, complex, Sequence)) else asarray(0.0)


def fromiter(iter: Iterable[ArrayLikeSpec], dtype: DTypeSpec, count: int = -1, *, like: ArrayLikeSpec = None) -> ndarray:
    """Create a new 1-dimensional array from an iterable object.

    Args:
        iter: An iterable object providing data for the array.
        dtype: The data-type of the returned array.
        count: The number of items to read from ``iter`` (default ``-1`` reads all).
        like: Reference object for array creation.

    Returns:
        ndarray: 1-D array constructed from ``iter``.
    """
    _ = like
    items = list(iter)
    if count >= 0:
        items = items[:count]
    return array(items, dtype=dtype)


def fromstring(string: ArrayLikeSpec, dtype: DTypeSpec = float, count: int = -1, sep: str = "") -> ndarray:
    """Initialize a new 1-D array from text data in a string.

    Args:
        string: A string containing the data.
        dtype: The data type of the array.
        count: Read this number of ``dtype`` elements from the data.
        sep: The string separating numbers in the data.

    Returns:
        ArrayLikeSpec: 1-D array constructed from ``string``.
    """
    if isinstance(string, str):
        parts = string.split(sep) if sep else string.split()
        if count >= 0:
            parts = parts[:count]
        vals = [float(p) for p in parts]
        return array(vals, dtype=dtype)
    return frombuffer(string, dtype=dtype, count=count)


def from_dlpack(x: ArrayLikeSpec, /, *, device: PyTree = None, copy: ArrayLikeSpec = None) -> ndarray:
    """Create an array from a DLPack tensor.

    Args:
        x: A DLPack tensor.
        device: The device on which the created array should be placed.
        copy: Optional.

    Returns:
        The array.
    """
    _ = (device, copy)
    return asarray(x)


def copy(a: ArrayLikeSpec, order: str = "K") -> ndarray:
    """Return an array copy of the given object.

    Args:
        a: Input data.
        order: memory layout.

    Returns:
        An array interpretation of a.
    """
    return _wrap(ops.array(_to_tensor(a)))


def diagonal(a: ArrayLikeSpec, offset: int = 0, axis1: int = 0, axis2: int = 1) -> ndarray:
    """Return specified diagonals.

    Args:
        a: Input array.
        offset: Offset of the diagonal from the main diagonal.
        axis1: Axis to be used as the first axis of the 2-D sub-arrays.
        axis2: Axis to be used as the second axis of the 2-D sub-arrays.

    Returns:
        Array of diagonals.
    """
    return _wrap(ops.diagonal(_to_tensor(a), offset=offset, axis1=axis1, axis2=axis2))


def fill_diagonal(a: ArrayLikeSpec, val: ArrayLikeSpec, wrap: bool = False, *, inplace: bool = True) -> ndarray:
    """Fill the main diagonal of the given array of any dimensionality.

    Args:
        a: Array whose diagonal is to be filled.
        val: Value to be written on the diagonal.
        wrap: For tall matrices in NumPy version up to 1.6.2, the diagonal "wrapped" after N columns.
        inplace: Modified in place.

    Returns:
        The array with the diagonal filled.
    """
    return _wrap(ops.fill_diagonal(_to_tensor(a), _to_tensor(val), wrap=wrap))


def frompyfunc(func: Callable[P, R] | None, nin: int, nout: int, *args: ArrayLikeSpec, **kwargs: ArrayLikeSpec) -> vectorize:
    """Take an arbitrary Python function and return a vectorized callable.

    Args:
        func: A Python function object.
        nin: The number of input arguments.
        nout: The number of objects returned by ``func``.
        *args: Additional positional arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        vectorize: Vectorized wrapper around ``func``.
    """
    _ = (nin, nout, args, kwargs)
    return vectorize(func)


class vectorize:
    """Generalized function class that vectorizes a Python callable ``pyfunc``."""

    def __init__(
        self,
        pyfunc: Callable[P, R] | None,
        otypes: ArrayLikeSpec = None,
        doc: str | None = None,
        excluded: Iterable[int | str] | None = None,
        cache: builtins.bool = False,
        signature: str | None = None,
    ) -> None:
        """Initialize ``vectorize``.

        Args:
            pyfunc: Python function or method to vectorize.
            otypes: Optional output data types.
            doc: Optional docstring for the wrapper.
            excluded: Set of arguments to exclude from vectorization.
            cache: Whether to cache the first function evaluation.
            signature: Generalized universal function signature (e.g. ``"(m,n),(n)->(m)"``).
        """
        self.pyfunc: VariadicCallable[PyTree] | None = as_variadic_callable(pyfunc) if pyfunc is not None else None
        self.otypes = otypes
        self.__doc__ = doc
        self.excluded: set[int | str] = set(excluded) if excluded is not None else set()
        self.cache = cache
        self.signature = signature

    def __call__(self, *args: ArrayLikeSpec, **kwargs: ArrayLikeSpec) -> ndarray | tuple[ndarray, ...]:
        """Invoke the vectorized callable on ``args`` and ``kwargs``.

        Args:
            *args: Positional array or scalar arguments.
            **kwargs: Keyword arguments.

        Returns:
            ndarray | tuple[ndarray, ...]: Vectorized evaluation result.
        """
        if self.pyfunc is not None:
            res = self.pyfunc(*[asarray(a) if idx not in self.excluded else a for idx, a in enumerate(args)], **kwargs)
            if isinstance(res, tuple):
                return tuple(_wrap(_to_tensor(r)) for r in res)
            return _wrap(_to_tensor(res))
        raise TypeError("pyfunc must be callable")


from zero_jax.numpy._manipulation import expand_dims, moveaxis, stack
from zero_jax.numpy._math import add, equal, exp, log, power

__all__ = [
    "arange",
    "array",
    "asarray",
    "copy",
    "diag",
    "diagflat",
    "diagonal",
    "empty",
    "empty_like",
    "eye",
    "fill_diagonal",
    "from_dlpack",
    "frombuffer",
    "fromfile",
    "fromfunction",
    "fromiter",
    "frompyfunc",
    "fromstring",
    "full",
    "full_like",
    "geomspace",
    "identity",
    "indices",
    "linspace",
    "logspace",
    "meshgrid",
    "ones",
    "ones_like",
    "tri",
    "tril",
    "triu",
    "vander",
    "vectorize",
    "zeros",
    "zeros_like",
]
