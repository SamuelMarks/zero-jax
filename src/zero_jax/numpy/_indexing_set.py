"""Indexing, sorting, searching, and set operations for zero_jax.numpy."""

from __future__ import annotations

import builtins
import typing
from collections.abc import Callable, Sequence
from typing import Literal

import ml_switcheroo_compiler as _ml_switcheroo_compiler
from ml_switcheroo_compiler import Tensor
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.tensor import TensorConfig as _TensorConfig
from ml_switcheroo_compiler.core.tensor import ensure_tensor

import zero_jax._compiler_proxy_ops as ops
from zero_jax._types import (
    ArrayLikeSpec,
    ArrayProtocol,
    AxisSpec,
    ConfigValue,
    DTypeSpec,
    P,
    PyTree,
    R,
    ShapeSpec,
    VariadicCallable,
    as_variadic_callable,
)
from zero_jax.numpy._creation import array, asarray, empty, ones
from zero_jax.numpy._dtypes import int32
from zero_jax.numpy._manipulation import atleast_1d, column_stack, concatenate, ravel, reshape, swapaxes
from zero_jax.numpy._ndarray import _to_tensor, _wrap, ndarray
from zero_jax.numpy.constants import c_, index_exp, r_, s_
from zero_jax.numpy.tensor_utils import to_array as _to_array


def where(condition: ArrayLikeSpec, x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """Return elements chosen from x or y depending on condition.

    Args:
        condition (ArrayLikeSpec): Argument condition.
        x (ArrayLikeSpec): Argument x.
        y (ArrayLikeSpec): Argument y.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.where(_to_tensor(condition), _to_tensor(x), _to_tensor(y)))


def nonzero(a: ArrayLikeSpec, *, size: ArrayLikeSpec = None, fill_value: ArrayLikeSpec = None) -> tuple[ndarray, ...]:
    """Execute ``nonzero``.

    Args:
        a: Input parameter ``a``.
        size: Input parameter ``size``.
        fill_value: Input parameter ``fill_value``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops

    if size is None and fill_value is None:
        return _wrap(ops.nonzero(_to_tensor(a)))
    return _wrap(ops.nonzero(_to_tensor(a), size=size, fill_value=fill_value))


def flatnonzero(a: ArrayLikeSpec, *, size: ArrayLikeSpec = None, fill_value: ArrayLikeSpec = None) -> ndarray:
    """Return indices that are non-zero in the flattened version of a.

    Args:
        a: Input array.
        size: Optional output size.
        fill_value: Optional fill value.

    Returns:
        Output array, containing the indices of the elements of a.ravel() that are non-zero.
    """
    nz = nonzero(ravel(a), size=size, fill_value=fill_value)
    return nz[0]


def argwhere(a: ArrayLikeSpec) -> ndarray:
    """Find the indices of array elements that are non-zero, grouped by element.

    Args:
        a: Input data.

    Returns:
        ArrayLikeSpec: Indices of non-zero elements with shape ``(N, a.ndim)``.
    """
    arr = asarray(a)
    if arr.ndim == 0:
        nz = nonzero(atleast_1d(arr))
        return empty((nz[0].shape[0], 0), dtype=int32)
    nz = nonzero(arr)
    return column_stack(nz) if len(nz) > 1 else reshape(nz[0], (-1, 1))


def searchsorted(a: ArrayLikeSpec, v: ArrayLikeSpec, side: str = "left", sorter: ArrayLikeSpec = None) -> ndarray:
    """Find indices where elements should be inserted to maintain order.

    Args:
        a: Input parameter ``a``.
        v: Input parameter ``v``.
        side: Input parameter ``side``.
        sorter: Input parameter ``sorter``.

    Returns:
        The operation result.
    """
    if sorter is not None:
        a = take(a, sorter, axis=-1)
    return _wrap(ops.searchsorted(_to_tensor(a), _to_tensor(v), side=side))


def take(a: ArrayLikeSpec, indices: ArrayLikeSpec, axis: int | None = None, mode: str | None = None) -> ndarray:
    """Take elements from an array along an axis.

    Args:
        a (ArrayLikeSpec): Argument a.
        indices (ArrayLikeSpec): Argument indices.
        axis (ArrayLikeSpec): Argument axis.
        mode (ArrayLikeSpec): Argument mode.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    _ = mode
    if axis is not None:
        return _wrap(ops.take(_to_tensor(a), _to_tensor(indices), axis=axis))
    return _wrap(ops.take(_to_tensor(a), _to_tensor(indices)))


def take_along_axis(arr: ArrayLikeSpec, indices: ArrayLikeSpec, axis: int) -> ndarray:
    """Take values from the input array by matching 1d index and data slices.

    Args:
        arr (ArrayLikeSpec): Argument arr.
        indices (ArrayLikeSpec): Argument indices.
        axis (ArrayLikeSpec): Argument axis.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.take_along_axis(_to_tensor(arr), _to_tensor(indices), axis=axis))


def put(
    a: ArrayLikeSpec,
    ind: ArrayLikeSpec,
    v: ArrayLikeSpec,
    mode: str = "raise",
    *,
    inplace: builtins.bool = False,
) -> ndarray:
    """Return a copy of ``a`` with target flat indices ``ind`` replaced by ``v`` via pure compiler ops.

    Args:
        a: Target array.
        ind: Target flat indices.
        v: Values to place into ``a`` at ``ind``.
        mode: Out-of-bounds index handling mode (``"raise"``, ``"wrap"``, ``"clip"``).
        inplace: Must be ``False`` for immutable JAX arrays.

    Returns:
        ndarray: Functional copy of ``a`` with updated values.

    Raises:
        TypeError: If ``inplace=True`` is specified.
    """
    if inplace:
        raise TypeError("jax.numpy.put requires inplace=False because JAX arrays are immutable.")
    import math

    from zero_jax.numpy._creation import arange
    from zero_jax.numpy._math import maximum, minimum, mod
    from zero_jax.numpy._pure_indexing import pure_index_update

    arr_obj = asarray(a)
    total_n = math.prod(int(d) for d in arr_obj.shape if isinstance(d, int)) if arr_obj.shape else 1
    ind_flat = reshape(asarray(ind, dtype=int32), (-1,))
    val_flat = reshape(asarray(v, dtype=arr_obj.dtype), (-1,))
    k_len = int(ind_flat.shape[0]) if ind_flat.shape and isinstance(ind_flat.shape[0], int) else 0
    v_len = int(val_flat.shape[0]) if val_flat.shape and isinstance(val_flat.shape[0], int) else 0
    if total_n == 0 or k_len == 0 or v_len == 0:
        return arr_obj

    if mode == "wrap":
        wrapped = mod(ind_flat, total_n)
        norm_ind = where(wrapped < 0, wrapped + total_n, wrapped)
    elif mode == "clip":
        norm_ind = minimum(total_n - 1, maximum(0, ind_flat))
    else:
        norm_ind = where(ind_flat < 0, ind_flat + total_n, ind_flat)

    if v_len == k_len:
        aligned_v = val_flat
    elif v_len == 1:
        aligned_v = val_flat[0]
    else:
        cyc_idx = mod(arange(0, k_len, 1, dtype=int32), v_len)
        aligned_v = val_flat[cyc_idx]

    flat_arr = reshape(arr_obj, (total_n,))
    updated_flat = ndarray(pure_index_update(flat_arr._tensor, norm_ind._tensor, _to_tensor(aligned_v), "set"))
    return reshape(updated_flat, arr_obj.shape)


def put_along_axis(
    arr: ArrayLikeSpec,
    indices: ArrayLikeSpec,
    values: ArrayLikeSpec,
    axis: int | None,
    inplace: builtins.bool = False,
    *,
    mode: str | None = None,
) -> ndarray:
    """Put ``values`` into destination array ``arr`` by matching 1D index and data slices via pure compiler ops.

    Args:
        arr: Destination array.
        indices: Indices along each 1D slice of ``arr``.
        values: Values to insert at those indices.
        axis: Axis along which to index (or ``None`` for flattened indexing).
        inplace: Must be ``False`` for immutable JAX arrays.
        mode: Out-of-bounds index handling mode.

    Returns:
        ndarray: Updated copy of ``arr``.

    Raises:
        TypeError: If ``inplace=True`` is specified.
    """
    if inplace:
        raise TypeError("jax.numpy.put_along_axis requires inplace=False because JAX arrays are immutable.")
    if axis is None:
        return put(arr, indices, values, mode=mode or "raise", inplace=False)
    import math

    from zero_jax.numpy._creation import arange
    from zero_jax.numpy._math import mod
    from zero_jax.numpy._pure_indexing import pure_index_update

    arr_obj = asarray(arr)
    norm_ax = axis if axis >= 0 else arr_obj.ndim + axis
    moved_base = swapaxes(arr_obj, norm_ax, -1)
    moved_idx = swapaxes(asarray(indices, dtype=int32), norm_ax, -1)
    moved_val = swapaxes(asarray(values, dtype=arr_obj.dtype), norm_ax, -1)

    c_len = int(moved_base.shape[-1]) if isinstance(moved_base.shape[-1], int) else 1
    r_len = math.prod(int(d) for d in moved_base.shape[:-1] if isinstance(d, int)) if moved_base.ndim > 1 else 1
    k_len = int(moved_idx.shape[-1]) if isinstance(moved_idx.shape[-1], int) else 0
    v_len = int(moved_val.shape[-1]) if isinstance(moved_val.shape[-1], int) else 0
    if c_len == 0 or r_len == 0 or k_len == 0 or v_len == 0:
        return arr_obj

    flat_base = reshape(moved_base, (r_len * c_len,))
    idx_2d = reshape(moved_idx, (r_len, k_len))
    norm_cols = where(idx_2d < 0, idx_2d + c_len, idx_2d)
    row_offsets = arange(0, r_len, 1, dtype=int32)[:, None] * c_len
    flat_targets = reshape(row_offsets + norm_cols, (r_len * k_len,))

    val_2d = reshape(moved_val, (-1, v_len))
    v0_dim = val_2d.shape[0]
    if isinstance(v0_dim, int) and v0_dim == 1 and r_len > 1:
        val_2d = arange(0, r_len, 1, dtype=arr_obj.dtype)[:, None] * 0 + val_2d
    if v_len != k_len:
        cyc_c = mod(arange(0, k_len, 1, dtype=int32), v_len)
        val_2d = take(val_2d, cyc_c, axis=1)
    flat_vals = reshape(val_2d, (r_len * k_len,))

    updated_flat = ndarray(pure_index_update(flat_base._tensor, flat_targets._tensor, flat_vals._tensor, "set"))
    restored = reshape(updated_flat, moved_base.shape)
    return swapaxes(restored, norm_ax, -1)


def choose(a: ArrayLikeSpec, choices: Sequence[ArrayLikeSpec], out: ArrayLikeSpec = None, mode: str = "raise") -> ndarray:
    """Construct an array from an index array and a set of arrays to choose from.

    Args:
        a: Array of integers indicating which array in choices to take values from.
        choices: Sequence of arrays to choose from.
        out: If provided, the result will be inserted into this array.
        mode: Specifies how indices outside [0, n-1] will be treated.

    Returns:
        ndarray: The merged result.
    """
    c = [_to_tensor(ch) for ch in choices]
    return _wrap(ops.choose(_to_tensor(a), c, out=out, mode=mode))


def select(condlist: Sequence[ArrayLikeSpec], choicelist: Sequence[ArrayLikeSpec], default: ArrayLikeSpec = 0) -> ndarray:
    """JAX API implementation for select.

    Args:
        condlist: Argument condlist.
        choicelist: Argument choicelist.
        default: Argument default.

    Returns:
        ndarray: The result.
    """
    res = _to_tensor(default)
    pairs = list(zip(condlist, choicelist))
    for c_item, v_item in reversed(pairs):
        res = ops.where(_to_tensor(c_item), _to_tensor(v_item), res)
    return _wrap(res)


def extract(condition: ArrayLikeSpec, arr: ArrayLikeSpec, *, size: ArrayLikeSpec = None, fill_value: ArrayLikeSpec = 0) -> ndarray:
    """Return the elements of an array that satisfy some condition.

    Args:
        condition: An array whose nonzero or True entries indicate the elements of arr to extract.
        arr: Input array of the same size as condition.
        size: Optional size limit.
        fill_value: Optional fill value.

    Returns:
        Rank 1 array of values from arr where condition is True.
    """
    return _wrap(ops.extract(_to_tensor(condition), _to_tensor(arr)))


def compress(
    condition: ArrayLikeSpec,
    a: ArrayLikeSpec,
    axis: AxisSpec = None,
    *,
    size: ArrayLikeSpec = None,
    fill_value: ArrayLikeSpec = 0,
    out: ArrayLikeSpec = None,
) -> ndarray:
    """Return selected slices of an array along given axis.

    Args:
        condition: Array that selects which entries to return.
        a: Input array.
        axis: Axis along which to take slices.
        size: Optional padding.
        fill_value: Padding value.
        out: Output array.

    Returns:
        A copy of a without the slices along axis for which condition is false.
    """
    return _wrap(ops.compress(_to_tensor(condition), _to_tensor(a), axis=axis, out=out))


def place(
    arr: ArrayLikeSpec,
    mask: ArrayLikeSpec,
    vals: ArrayLikeSpec,
    *,
    inplace: builtins.bool = False,
) -> ndarray:
    """Return a copy of ``arr`` with elements where ``mask`` is True replaced by ``vals`` via pure compiler ops.

    Args:
        arr: Input array.
        mask: Boolean mask array with the same number of elements as ``arr``.
        vals: Values to put into ``arr`` where ``mask`` is True.
        inplace: Must be ``False`` for immutable JAX arrays.

    Returns:
        ndarray: Updated copy of ``arr``.

    Raises:
        TypeError: If ``inplace=True`` is specified.
    """
    if inplace:
        raise TypeError("jax.numpy.place requires inplace=False because JAX arrays are immutable.")
    import math

    from zero_jax.numpy._dtypes import astype
    from zero_jax.numpy._math import maximum, mod, not_equal
    from zero_jax.numpy._reductions import cumsum

    arr_obj = asarray(arr)
    total_n = math.prod(int(d) for d in arr_obj.shape if isinstance(d, int)) if arr_obj.shape else 1
    val_flat = reshape(asarray(vals, dtype=arr_obj.dtype), (-1,))
    v_len = int(val_flat.shape[0]) if val_flat.shape and isinstance(val_flat.shape[0], int) else 0
    if total_n == 0 or v_len == 0:
        return arr_obj

    arr_flat = reshape(arr_obj, (total_n,))
    mask_bool = reshape(not_equal(asarray(mask), 0), (total_n,))
    counts = cumsum(where(mask_bool, 1, 0), axis=0)
    v_idx = astype(mod(maximum(counts - 1, 0), v_len), int32)
    chosen = val_flat[v_idx]
    updated_flat = where(mask_bool, chosen, arr_flat)
    return reshape(updated_flat, arr_obj.shape)


def piecewise(
    x: ArrayLikeSpec,
    condlist: ndarray | Sequence[ArrayLikeSpec],
    funclist: Sequence[Callable[P, R] | ArrayLikeSpec],
    *args: ArrayLikeSpec,
    **kw: ArrayLikeSpec,
) -> ndarray:
    """Evaluate a piecewise-defined function.

    Args:
        x: The input domain.
        condlist: Each boolean array corresponds to a function in ``funclist``.
        funclist: Each function is evaluated over ``x`` wherever its corresponding condition is true.
        *args: Any further arguments given to ``piecewise`` are passed to the functions upon execution.
        **kw: Keyword arguments used in calling ``piecewise`` are passed to the functions upon execution.

    Returns:
        ndarray: The output array of the same shape and type as ``x``.
    """
    arr = asarray(x)
    conds: list[ArrayLikeSpec] = [condlist] if isinstance(condlist, ndarray) and condlist.ndim == arr.ndim else list(condlist)
    funcs = list(funclist)
    default_fn = funcs[-1] if len(funcs) == len(conds) + 1 else 0.0
    default_val: ArrayLikeSpec = _wrap(_to_tensor(as_variadic_callable(default_fn)(arr, *args, **kw))) if callable(default_fn) else default_fn
    choices: list[ArrayLikeSpec] = [_wrap(_to_tensor(as_variadic_callable(f)(arr, *args, **kw))) if callable(f) else f for f in funcs[: len(conds)]]
    return select(conds, choices, default=default_val)


def diag_indices(n: int, ndim: int = 2) -> tuple[ndarray, ...]:
    """Return the indices to access the main diagonal of an array.

    Args:
        n: The size, along each dimension, of the arrays for which the returned indices can be used.
        ndim: The number of dimensions.

    Returns:
        tuple[ndarray, ...]: A tuple of indices.
    """
    return tuple(_wrap(t) for t in ops.diag_indices(n, ndim=ndim))


def diag_indices_from(arr: ArrayLikeSpec) -> tuple[ndarray, ...]:
    """Return the indices to access the main diagonal of an n-dimensional array.

    Args:
        arr: Input array.

    Returns:
        tuple[ndarray, ...]: A tuple of indices.
    """
    return tuple(_wrap(t) for t in ops.diag_indices_from(_to_tensor(arr)))


def tril_indices(n: int, k: int = 0, m: ArrayLikeSpec = None) -> tuple[ndarray, ndarray]:
    """Execute ``tril_indices``.

    Args:
        n: Input parameter ``n``.
        k: Input parameter ``k``.
        m: Input parameter ``m``.

    Returns:
        The operation result.
    """
    return _wrap(ops.tril_indices(n, k, m))


def tril_indices_from(arr: ArrayLikeSpec, k: int = 0) -> tuple[ndarray, ndarray]:
    """Execute ``tril_indices_from``.

    Args:
        arr: Input parameter ``arr``.
        k: Input parameter ``k``.

    Returns:
        The operation result.
    """
    return _wrap(ops.tril_indices_from(_to_tensor(arr), k))


def triu_indices(n: int, k: int = 0, m: ArrayLikeSpec = None) -> tuple[ndarray, ndarray]:
    """Execute ``triu_indices``.

    Args:
        n: Input parameter ``n``.
        k: Input parameter ``k``.
        m: Input parameter ``m``.

    Returns:
        The operation result.
    """
    return _wrap(ops.triu_indices(n, k, m))


def triu_indices_from(arr: ArrayLikeSpec, k: int = 0) -> tuple[ndarray, ndarray]:
    """Execute ``triu_indices_from``.

    Args:
        arr: Input parameter ``arr``.
        k: Input parameter ``k``.

    Returns:
        The operation result.
    """
    return _wrap(ops.triu_indices_from(_to_tensor(arr), k))


def mask_indices(
    n: int,
    mask_func: Callable[P, R],
    k: int = 0,
) -> Sequence[ndarray]:
    """Return the indices to access ``(n, n)`` arrays, given a masking function.

    Args:
        n: The returned indices will be valid to access arrays of shape ``(n, n)``.
        mask_func: A function whose call signature is similar to that of ``triu``, ``tril``.
        k: An optional argument which is passed through to ``mask_func``.

    Returns:
        Sequence[ndarray]: Tuple of index arrays corresponding to non-zero mask locations.
    """
    m = ones((n, n), dtype=int32)
    vfn = as_variadic_callable(mask_func)
    masked = vfn(m, k) if k != 0 else vfn(m)
    arr = masked if isinstance(masked, ndarray) else asarray(0)
    return nonzero(arr)


def ravel_multi_index(multi_index: ArrayLikeSpec, dims: ShapeSpec | ArrayLikeSpec, mode: str = "raise", order: str = "C") -> ndarray:
    """JAX API implementation for ravel_multi_index.

    Args:
        multi_index: Input parameter ``multi_index``.
        dims: Input parameter ``dims``.
        mode: Input parameter ``mode``.
        order: Input parameter ``order``.

    Returns:
        The operation result.
    """
    dims_seq: Sequence[PyTree] = dims if isinstance(dims, (tuple, list)) else (dims,)
    dim_ints: list[int] = [int(d) for d in dims_seq if isinstance(d, int)]
    coords_seq: Sequence[PyTree] = multi_index if isinstance(multi_index, (tuple, list)) else (multi_index,)
    coord_arrs: list[ndarray] = [c if isinstance(c, ndarray) else array(c if isinstance(c, (int, float, builtins.bool, list, tuple, Tensor)) else 0, dtype=int32) for c in coords_seq]
    n_dims = len(dim_ints)
    strides = [1] * n_dims
    if order.upper() == "F":
        for idx in range(1, n_dims):
            strides[idx] = strides[idx - 1] * dim_ints[idx - 1]
    else:
        for idx in range(n_dims - 2, -1, -1):
            strides[idx] = strides[idx + 1] * dim_ints[idx + 1]
    from zero_jax.numpy._dtypes import astype

    acc: ndarray = array(0, dtype=int32)
    for coord, dim_sz, stride in zip(coord_arrs, dim_ints, strides):
        c_i32 = astype(coord, int32)
        if mode == "wrap":
            c_i32 = ndarray(ops.mod(_to_tensor(c_i32), dim_sz))
        elif mode == "clip":
            c_i32 = ndarray(ops.minimum(_to_tensor(ndarray(ops.maximum(_to_tensor(c_i32), 0))), builtins.max(0, dim_sz - 1)))
        acc = acc + c_i32 * stride
    return acc


def unravel_index(indices: ArrayLikeSpec, shape: ShapeSpec | ArrayLikeSpec) -> tuple[ndarray, ...]:
    """Execute ``unravel_index``.

    Args:
        indices: Input parameter ``indices``.
        shape: Input parameter ``shape``.

    Returns:
        tuple[ndarray, ...]: The operation result.
    """
    from zero_jax._proxy._binder import bind_tuple_op

    res = bind_tuple_op("UnravelIndex")(_to_tensor(indices), shape)
    return _wrap(res)


def ix_(*args: ArrayLikeSpec) -> tuple[ndarray, ...]:
    """Construct an open mesh from multiple sequences.

    Args:
        *args: 1-D sequences.

    Returns:
        tuple[ndarray, ...]: Tuple of open meshgrid arrays.
    """
    from zero_jax.numpy._creation import meshgrid

    return tuple(meshgrid(*[asarray(a) for a in args], sparse=True, indexing="ij"))


@typing.overload
def unique(
    ar: ArrayLikeSpec,
    return_index: Literal[False] = False,
    return_inverse: Literal[False] = False,
    return_counts: Literal[False] = False,
    axis: AxisSpec = None,
    *,
    size: ArrayLikeSpec = None,
    fill_value: ArrayLikeSpec = None,
) -> ndarray:
    """Overload for :func:`unique` when no auxiliary index/count flags are requested.

    Args:
        ar: Input array.
        return_index: Must be ``False``.
        return_inverse: Must be ``False``.
        return_counts: Must be ``False``.
        axis: Optional axis along which to find unique slices.
        size: Optional static output size.
        fill_value: Optional fill value when ``size`` is specified.

    Returns:
        ndarray: Sorted unique elements or slices.
    """


@typing.overload
def unique(
    ar: ArrayLikeSpec,
    return_index: builtins.bool = False,
    return_inverse: builtins.bool = False,
    return_counts: builtins.bool = False,
    axis: AxisSpec = None,
    *,
    size: ArrayLikeSpec = None,
    fill_value: ArrayLikeSpec = None,
) -> ndarray | tuple[ndarray, ...]:
    """General overload for :func:`unique` when auxiliary arrays may be returned.

    Args:
        ar: Input array.
        return_index: Whether to return indices of first occurrences.
        return_inverse: Whether to return inverse reconstruction indices.
        return_counts: Whether to return occurrence counts.
        axis: Optional axis along which to find unique slices.
        size: Optional static output size.
        fill_value: Optional fill value when ``size`` is specified.

    Returns:
        ndarray | tuple[ndarray, ...]: Unique values and requested auxiliary arrays.
    """


def unique(
    ar: ArrayLikeSpec,
    return_index: bool = False,
    return_inverse: bool = False,
    return_counts: bool = False,
    axis: AxisSpec = None,
    *,
    size: ArrayLikeSpec = None,
    fill_value: ArrayLikeSpec = None,
) -> ndarray | tuple[ndarray, ...]:
    """Execute ``unique``.

    Args:
        ar: Input parameter ``ar``.
        return_index: Input parameter ``return_index``.
        return_inverse: Input parameter ``return_inverse``.
        return_counts: Input parameter ``return_counts``.
        axis: Input parameter ``axis``.
        size: Input parameter ``size``.
        fill_value: Input parameter ``fill_value``.

    Returns:
        The operation result.
    """
    _ = (size, fill_value)
    raw_u = ops.unique(
        _to_tensor(ar),
        return_index,
        return_inverse,
        return_counts,
        axis,
    )
    if isinstance(raw_u, tuple):
        return tuple(_wrap(ensure_tensor(item)) for item in raw_u)
    return _wrap(ensure_tensor(raw_u))


def unique_all(x: ArrayLikeSpec, *, size: ArrayLikeSpec = None, fill_value: ArrayLikeSpec = None) -> tuple[ndarray, ...]:
    """Execute ``unique_all``.

    Args:
        x: Input parameter ``x``.
        size: Input parameter ``size``.
        fill_value: Input parameter ``fill_value``.

    Returns:
        tuple[ndarray, ...]: The operation result.
    """
    _ = (size, fill_value)
    res = unique(x, return_index=True, return_inverse=True, return_counts=True)
    return res if isinstance(res, tuple) else (res,)


def unique_counts(x: ArrayLikeSpec, *, size: ArrayLikeSpec = None, fill_value: ArrayLikeSpec = None) -> tuple[ndarray, ndarray]:
    """Execute ``unique_counts``.

    Args:
        x: Input parameter ``x``.
        size: Input parameter ``size``.
        fill_value: Input parameter ``fill_value``.

    Returns:
        tuple[ndarray, ndarray]: The operation result.
    """
    _ = (size, fill_value)
    res = unique(x, return_counts=True)
    return (res[0], res[1]) if isinstance(res, tuple) and len(res) >= 2 else (asarray(res), asarray(res))


def unique_inverse(x: ArrayLikeSpec, *, size: ArrayLikeSpec = None, fill_value: ArrayLikeSpec = None) -> tuple[ndarray, ndarray]:
    """Execute ``unique_inverse``.

    Args:
        x: Input parameter ``x``.
        size: Input parameter ``size``.
        fill_value: Input parameter ``fill_value``.

    Returns:
        tuple[ndarray, ndarray]: The operation result.
    """
    _ = (size, fill_value)
    res = unique(x, return_inverse=True)
    return (res[0], res[1]) if isinstance(res, tuple) and len(res) >= 2 else (asarray(res), asarray(res))


def unique_values(x: ArrayLikeSpec, *, size: ArrayLikeSpec = None, fill_value: ArrayLikeSpec = None) -> ndarray:
    """Execute ``unique_values``.

    Args:
        x: Input parameter ``x``.
        size: Input parameter ``size``.
        fill_value: Input parameter ``fill_value``.

    Returns:
        ndarray: The operation result.
    """
    _ = (size, fill_value)
    return unique(x)


def isin(element: ArrayLikeSpec, test_elements: ArrayLikeSpec, assume_unique: bool = False, invert: bool = False) -> ndarray:
    """Calculates element in test_elements, broadcasting over element only.

    Args:
        element: Input array.
        test_elements: The values against which to test each value of element.
        assume_unique: If True, the input arrays are both assumed to be unique.
        invert: If True, the values in the returned array are inverted.

    Returns:
        Has the same shape as element.
    """
    return _wrap(
        ops.isin(
            _to_tensor(element),
            _to_tensor(test_elements),
            assume_unique=assume_unique,
            invert=invert,
        )
    )


def intersect1d(ar1: ArrayLikeSpec, ar2: ArrayLikeSpec, assume_unique: bool = False, return_indices: bool = False) -> ndarray:
    """Find the intersection of two arrays.

    Args:
        ar1: Input array.
        ar2: Input array.
        assume_unique: If True, the input arrays are both assumed to be unique.
        return_indices: If True, the indices which correspond to the intersection of the two arrays are returned.

    Returns:
        Sorted 1D array of common and unique elements.
    """
    _ = return_indices
    u1 = ravel(asarray(ar1)) if assume_unique else unique_values(ar1)
    u2 = ravel(asarray(ar2)) if assume_unique else unique_values(ar2)
    mask = isin(u1, u2, assume_unique=True)
    return sort(compress(mask, u1))


def setdiff1d(ar1: ArrayLikeSpec, ar2: ArrayLikeSpec, assume_unique: bool = False) -> ndarray:
    """Find the set difference of two arrays.

    Args:
        ar1: Input array.
        ar2: Input comparison array.
        assume_unique: If True, the input arrays are both assumed to be unique.

    Returns:
        1D array of values in ``ar1`` that are not in ``ar2``.
    """
    u1 = ravel(asarray(ar1)) if assume_unique else unique_values(ar1)
    u2 = ravel(asarray(ar2)) if assume_unique else unique_values(ar2)
    mask = isin(u1, u2, assume_unique=True, invert=True)
    return compress(mask, u1)


def setxor1d(ar1: ArrayLikeSpec, ar2: ArrayLikeSpec, assume_unique: bool = False) -> ndarray:
    """Find the set exclusive-or of two arrays.

    Args:
        ar1: Input array.
        ar2: Input array.
        assume_unique: If True, the input arrays are both assumed to be unique.

    Returns:
        Sorted 1D array of unique values that are in only one of the input arrays.
    """
    d1 = setdiff1d(ar1, ar2, assume_unique=assume_unique)
    d2 = setdiff1d(ar2, ar1, assume_unique=assume_unique)
    return sort(concatenate([d1, d2], axis=0))


def union1d(ar1: ArrayLikeSpec, ar2: ArrayLikeSpec) -> ndarray:
    """Find the union of two arrays.

    Args:
        ar1: Input array.
        ar2: Input array.

    Returns:
        ndarray: Unique, sorted union of the input arrays.
    """
    return unique_values(concatenate([ravel(asarray(ar1)), ravel(asarray(ar2))], axis=0))


def sort(a: ArrayLikeSpec, axis: int = -1, kind: str | None = None, order: str | None = None) -> ndarray:
    """JAX API implementation for sort.

    Args:
        a: Argument a.
        axis: Argument axis.
        kind: Argument kind.
        order: Argument order.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.sort(_to_tensor(a), axis=axis))


def argsort(a: ArrayLikeSpec, axis: int = -1, kind: str | None = None, order: str | None = None) -> ndarray:
    """Returns the indices that would sort an array.

    Args:
        a: Input parameter ``a``.
        axis: Input parameter ``axis``.
        kind: Input parameter ``kind``.
        order: Input parameter ``order``.

    Returns:
        The operation result.
    """
    return _wrap(ops.argsort(_to_tensor(a), axis=axis))


def lexsort(keys: ArrayLikeSpec, axis: int = -1) -> ndarray:
    """Perform an indirect stable sort using a sequence of keys.

    Args:
        keys: The k different "columns" to be sorted.
        axis: Axis to be indirectly sorted.

    Returns:
        Array of indices that sort the keys along the specified axis.
    """
    return _wrap(
        ops.lexsort(
            [_to_tensor(k) for k in keys] if isinstance(keys, (list, tuple)) else _to_tensor(keys),
            axis=axis,
        )
    )


def partition(a: ArrayLikeSpec, kth: ArrayLikeSpec, axis: int = -1) -> ndarray:
    """Execute ``partition``.

    Args:
        a: Input parameter ``a``.
        kth: Input parameter ``kth``.
        axis: Input parameter ``axis``.

    Returns:
        The operation result.
    """
    from ml_switcheroo_compiler.ops.shape.api import partition as _partition

    kth_op: int | Sequence[int] | Tensor = kth if isinstance(kth, int) and not isinstance(kth, builtins.bool) else ([int(v) for v in kth if isinstance(v, int)] if isinstance(kth, Sequence) else _to_tensor(kth))
    return _wrap(ensure_tensor(_partition(_to_tensor(a), kth=kth_op, axis=axis)))


def argpartition(a: ArrayLikeSpec, kth: ArrayLikeSpec, axis: int = -1, kind: str = "introselect", order: str | None = None) -> ndarray:
    """Perform an indirect partition along the given axis via argsort.

    Args:
        a: Array to sort/partition.
        kth: Element index(es) to partition by.
        axis: Axis along which to sort.
        kind: Selection algorithm name.
        order: Field order comparison specification.

    Returns:
        ArrayLikeSpec: Array of indices that partition ``a`` along ``axis``.
    """
    return argsort(a, axis=axis)


def sort_complex(a: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for sort_complex.

    Args:
        a: Input parameter ``a``.

    Returns:
        The operation result.
    """
    return _wrap(ops.sort_complex(_to_tensor(a)))


def top_k(
    a: ArrayLikeSpec,
    k: int,
    /,
    *,
    axis: int = -1,
    mode: str = "largest",
    sorted: builtins.bool = True,
) -> tuple[ndarray, ndarray]:
    """Return the ``k`` largest (or smallest) elements and their indices along ``axis``.

    Args:
        a: Input array.
        k: Number of top elements to extract.
        axis: Axis along which to find the top-k elements.
        mode: ``"largest"`` or ``"smallest"``.
        sorted: Whether the returned elements are sorted in order.

    Returns:
        tuple[ArrayLikeSpec, ArrayLikeSpec]: Tuple ``(values, indices)``.
    """
    _ = sorted
    arr = asarray(a)
    descending = mode != "smallest"
    order_idx = arr.argsort(axis=axis, descending=descending)
    norm_ax = axis if axis >= 0 else arr.ndim + axis
    slc = tuple(builtins.slice(0, int(k)) if i == norm_ax else builtins.slice(None) for i in builtins.range(arr.ndim))
    top_idx = order_idx[slc]
    top_vals = take_along_axis(arr, top_idx, axis=norm_ax)
    return top_vals, top_idx


def packbits(a: ArrayLikeSpec, axis: AxisSpec = None, bitorder: str = "big") -> ndarray:
    """Execute ``packbits``.

    Args:
        a: Input parameter ``a``.
        axis: Input parameter ``axis``.
        bitorder: Input parameter ``bitorder``.

    Returns:
        The operation result.
    """
    return _wrap(ops.packbits(_to_tensor(a), axis, bitorder))


def unpackbits(a: ArrayLikeSpec, axis: AxisSpec = None, count: ArrayLikeSpec = None, bitorder: str = "big") -> ndarray:
    """Execute ``unpackbits``.

    Args:
        a: Input parameter ``a``.
        axis: Input parameter ``axis``.
        count: Input parameter ``count``.
        bitorder: Input parameter ``bitorder``.

    Returns:
        The operation result.
    """
    return _wrap(ops.unpackbits(_to_tensor(a), axis, count, bitorder))


def in1d(ar1: ArrayLikeSpec, ar2: ArrayLikeSpec, assume_unique: builtins.bool = False, invert: builtins.bool = False) -> ndarray:
    """Test whether each element of a 1-D array is also present in a second array.

    Args:
        ar1: Input array.
        ar2: The values against which to test each value of ``ar1``.
        assume_unique: If ``True``, the input arrays are both assumed to be unique.
        invert: If ``True``, the values in the returned array are inverted.

    Returns:
        ArrayLikeSpec: Boolean array of the same length as ``ar1``.
    """
    return ravel(isin(ar1, ar2, assume_unique=assume_unique, invert=invert))


__all__ = [
    "argpartition",
    "argsort",
    "argwhere",
    "c_",
    "choose",
    "compress",
    "diag_indices",
    "diag_indices_from",
    "extract",
    "flatnonzero",
    "in1d",
    "index_exp",
    "intersect1d",
    "isin",
    "ix_",
    "lexsort",
    "mask_indices",
    "nonzero",
    "packbits",
    "partition",
    "piecewise",
    "place",
    "put",
    "put_along_axis",
    "r_",
    "ravel_multi_index",
    "s_",
    "searchsorted",
    "select",
    "setdiff1d",
    "setxor1d",
    "sort",
    "sort_complex",
    "take",
    "take_along_axis",
    "top_k",
    "tril_indices",
    "tril_indices_from",
    "triu_indices",
    "triu_indices_from",
    "union1d",
    "unique",
    "unique_all",
    "unique_counts",
    "unique_inverse",
    "unique_values",
    "unpackbits",
    "unravel_index",
    "where",
]
