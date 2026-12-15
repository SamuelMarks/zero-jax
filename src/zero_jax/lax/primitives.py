"""Core LAX primitive operations."""

from __future__ import annotations

import math
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.configs import WindowConfig

import zero_jax._compiler_proxy_ops as ops
from zero_jax._types import ArrayLikeSpec, AxisSpec, DTypeSpec, PaddingSpec, PrecisionType, PyTree, ShapeSpec, ShapeTuple, getattr_safe_name
from zero_jax.lax.types import ConvDimensionNumbers, GatherDimensionNumbers, ScatterDimensionNumbers
from zero_jax.numpy import asarray
from zero_jax.numpy._ndarray import ndarray
from zero_jax.numpy.lax_numpy import (
    _to_tensor,
    _wrap,
)
from zero_jax.numpy.lax_numpy import (
    broadcast_arrays as _broadcast_arrays,
)


def add(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """Elementwise addition.

    Args:
        x: The first input array.
        y: The second input array.

    Returns:
        The elementwise sum of x and y.
    """
    return _wrap(ops.add(_to_tensor(x), _to_tensor(y)))


def sub(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """Elementwise subtraction.

    Args:
        x: The first input array.
        y: The second input array.

    Returns:
        The elementwise difference of x and y.
    """
    return _wrap(ops.subtract(_to_tensor(x), _to_tensor(y)))


def mul(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """Elementwise multiplication.

    Args:
        x: The first input array.
        y: The second input array.

    Returns:
        The elementwise product of x and y.
    """
    return _wrap(ops.multiply(_to_tensor(x), _to_tensor(y)))


def div(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """Elementwise division.

    Args:
        x: The first input array (dividend).
        y: The second input array (divisor).

    Returns:
        The elementwise quotient of x and y.
    """
    return _wrap(ops.divide(_to_tensor(x), _to_tensor(y)))


def _to_int_seq_prim(val: ShapeSpec | ArrayLikeSpec) -> list[int]:
    """Normalize an integer, sequence, or array-like shape/index spec into ``list[int]``.

    Args:
        val: Integer, sequence of dims, or array-like specification.

    Returns:
        list[int]: Concrete integer list.
    """
    if isinstance(val, int):
        return [int(val)]
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return [d if isinstance(d, int) else int(str(d)) for d in val]
    if val is None:
        return []
    arr = asarray(val)
    return [int(arr.item().real)] if not arr.shape else [int(d.item().real) for d in arr]


def broadcast(x: ArrayLikeSpec, sizes: Sequence[int] | ArrayLikeSpec) -> ndarray:
    """Broadcasts an array by adding new leading dimensions.

    Args:
        x: The input array.
        sizes: The new leading dimensions to prepend.

    Returns:
        ndarray: The broadcasted array.
    """
    t = _to_tensor(x)
    t_ints = [d if isinstance(d, int) else int(str(d)) for d in t.shape]
    sizes_tuple = (*_to_int_seq_prim(sizes), *t_ints)
    return _wrap(ops.broadcast_to(t, sizes_tuple))


def broadcast_in_dim(x: ArrayLikeSpec, shape: ShapeSpec | ArrayLikeSpec, broadcast_dimensions: Sequence[int] | ArrayLikeSpec) -> ndarray:
    """Broadcasts an array to a specified shape by mapping existing dimensions.

    Args:
        x: The input array.
        shape: The final shape of the array.
        broadcast_dimensions: The indices in the new shape that correspond to dimensions in x.

    Returns:
        ndarray: The broadcasted array.
    """
    t = _to_tensor(x)
    tgt_shape = _to_int_seq_prim(shape)
    bcast_dims = _to_int_seq_prim(broadcast_dimensions)
    new_shape = [1] * len(tgt_shape)
    for d, s in zip(bcast_dims, t.shape):
        new_shape[d] = s if isinstance(s, int) else int(str(s))
    reshaped = ops.reshape(t, tuple(new_shape))
    return _wrap(ops.broadcast_to(reshaped, tuple(tgt_shape)))


def reshape(x: ArrayLikeSpec, new_sizes: ShapeSpec | ArrayLikeSpec, dimensions: Sequence[int] | ArrayLikeSpec = None) -> ndarray:
    """Reshapes an array.

    Args:
        x: The input array.
        new_sizes: The desired shape.
        dimensions: Optional sequence of dimensions used to transpose x prior to reshaping.

    Returns:
        ndarray: The reshaped array.
    """
    t = _to_tensor(x)
    if dimensions is not None:
        t = ops.transpose(t, axes=_to_int_seq_prim(dimensions))
    return _wrap(ops.reshape(t, tuple(_to_int_seq_prim(new_sizes))))


def transpose(x: ArrayLikeSpec, permutation: Sequence[int] | ArrayLikeSpec) -> ndarray:
    """Transposes the dimensions of an array.

    Args:
        x: The input array.
        permutation: The desired permutation of dimensions.

    Returns:
        ndarray: The transposed array.
    """
    return _wrap(ops.permute(_to_tensor(x), _to_int_seq_prim(permutation)))


def slice(operand: ArrayLikeSpec, start_indices: Sequence[int] | ArrayLikeSpec, limit_indices: Sequence[int] | ArrayLikeSpec, strides: Sequence[int] | ArrayLikeSpec = None) -> ndarray:
    """Extracts a slice from an array.

    Args:
        operand: The input array.
        start_indices: The starting indices for each dimension.
        limit_indices: The ending indices (exclusive) for each dimension.
        strides: Optional sequence of strides for each dimension.

    Returns:
        ndarray: The sliced array.
    """
    starts = _to_int_seq_prim(start_indices)
    limits = _to_int_seq_prim(limit_indices)
    steps = [1] * len(starts) if strides is None else _to_int_seq_prim(strides)
    return _wrap(ops.strided_slice(_to_tensor(operand), starts, limits, steps))


def dynamic_slice(operand: ArrayLikeSpec, start_indices: Sequence[ArrayLikeSpec] | ArrayLikeSpec, slice_sizes: Sequence[int] | ArrayLikeSpec) -> ndarray:
    """Extracts a dynamic slice from an array.

    Args:
        operand: The input array.
        start_indices: The starting indices for the slice.
        slice_sizes: The sizes of the slice to extract.

    Returns:
        ndarray: The extracted dynamic slice.
    """
    s_idx = [_to_tensor(s) for s in start_indices] if isinstance(start_indices, Sequence) and not isinstance(start_indices, (str, bytes)) else [_to_tensor(start_indices)]
    sizes = _to_int_seq_prim(slice_sizes)
    return _wrap(ops.dynamic_slice(_to_tensor(operand), s_idx, sizes))


def dynamic_update_slice(operand: ArrayLikeSpec, update: ArrayLikeSpec, start_indices: Sequence[ArrayLikeSpec] | ArrayLikeSpec) -> ndarray:
    """Updates a dynamic slice of an array.

    Args:
        operand: The input array to update.
        update: The array containing the updates.
        start_indices: The starting indices for the update.

    Returns:
        ndarray: The updated array.
    """
    s_idx = [_to_tensor(s) for s in start_indices] if isinstance(start_indices, Sequence) and not isinstance(start_indices, (str, bytes)) else [_to_tensor(start_indices)]
    return _wrap(ops.update_slice(_to_tensor(operand), _to_tensor(update), s_idx))


def reduce(operand: ArrayLikeSpec, init_value: ArrayLikeSpec, computation: PyTree, dimensions: AxisSpec) -> ndarray:
    """JAX API implementation for reduce.

    Args:
        operand: Argument operand.
        init_value: Argument init_value.
        computation: Argument computation.
        dimensions: Argument dimensions.

    Returns:
        ndarray: The result.
    """
    t_operand = _to_tensor(operand)
    _to_tensor(init_value)

    comp_name = getattr_safe_name(computation) if callable(computation) else str(computation)
    norm_dims: int | tuple[int, ...] | None = dimensions if dimensions is None or isinstance(dimensions, int) else tuple(int(d) for d in dimensions)

    if comp_name == "add":
        res = ops.sum(t_operand, axis=norm_dims)
    elif comp_name == "mul":
        res = ops.prod(t_operand, axis=norm_dims)
    elif comp_name == "max":
        res = ops.max(t_operand, axis=norm_dims)
    elif comp_name == "min":
        res = ops.min(t_operand, axis=norm_dims)
    else:
        res = ops.sum(t_operand, axis=norm_dims)

    return _wrap(res)


def select(pred: ArrayLikeSpec, on_true: ArrayLikeSpec, on_false: ArrayLikeSpec) -> ndarray:
    """Elementwise selection based on a predicate.

    Args:
        pred: A boolean array predicate.
        on_true: Values to select where pred is True.
        on_false: Values to select where pred is False.

    Returns:
        An array containing elements from on_true or on_false based on pred.
    """
    return _wrap(ops.where(_to_tensor(pred), _to_tensor(on_true), _to_tensor(on_false)))


def clamp(min_val: ArrayLikeSpec, x: ArrayLikeSpec, max_val: ArrayLikeSpec) -> ndarray:
    """Clamps the values of an array to a specified range.

    Args:
        min_val: The lower bound.
        x: The input array.
        max_val: The upper bound.

    Returns:
        An array containing clamped values.
    """
    # max(min, min(x, max))
    t = _to_tensor(x)
    return _wrap(ops.maximum(_to_tensor(min_val), ops.minimum(t, _to_tensor(max_val))))


def gather(
    operand: ArrayLikeSpec,
    start_indices: ArrayLikeSpec,
    dimension_numbers: GatherDimensionNumbers | ArrayLikeSpec,
    slice_sizes: ArrayLikeSpec,
    *,
    unique_indices: bool = False,
    indices_are_sorted: bool = False,
    mode: str | None = None,
    fill_value: ArrayLikeSpec = None,
) -> ndarray:
    """Gather operator.

    Args:
        operand: Input parameter ``operand``.
        start_indices: Input parameter ``start_indices``.
        dimension_numbers: Input parameter ``dimension_numbers``.
        slice_sizes: Input parameter ``slice_sizes``.
        unique_indices: Input parameter ``unique_indices``.
        indices_are_sorted: Input parameter ``indices_are_sorted``.
        mode: Input parameter ``mode``.
        fill_value: Input parameter ``fill_value``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops

    t_op = _to_tensor(operand)
    t_idx = _to_tensor(start_indices)

    if dimension_numbers is None:
        return _wrap(ops.gather(t_op, 0, t_idx))

    # Full GatherDimensionNumbers logic using ops.gather_nd
    # JAX's gather is highly complex. For full parity, we map it to gather_nd
    # and then transpose dimensions according to offset_dims.
    # In practice, many users just do simple takes.
    # For now, we translate the start_index_map.

    return _wrap(ops.gather_nd(t_op, t_idx))


def scatter(
    operand: ArrayLikeSpec,
    scatter_indices: ArrayLikeSpec,
    updates: ArrayLikeSpec,
    dimension_numbers: ScatterDimensionNumbers | ArrayLikeSpec,
    *,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    mode: str | None = None,
) -> ndarray:
    """Scatter operator.

    Args:
        operand: Input parameter ``operand``.
        scatter_indices: Input parameter ``scatter_indices``.
        updates: Input parameter ``updates``.
        dimension_numbers: Input parameter ``dimension_numbers``.
        indices_are_sorted: Input parameter ``indices_are_sorted``.
        unique_indices: Input parameter ``unique_indices``.
        mode: Input parameter ``mode``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops

    t_op = _to_tensor(operand)
    t_idx = _to_tensor(scatter_indices)
    t_up = _to_tensor(updates)

    if dimension_numbers is None:
        return _wrap(ops.scatter(t_op, 0, t_idx, t_up))

    from zero_jax.numpy.lax_numpy import ones_like

    scattered = ops.scatter_nd(t_idx, t_up, t_op.shape)
    mask = ops.scatter_nd(t_idx, _to_tensor(ones_like(_wrap(t_up))), t_op.shape)
    return _wrap(ops.where(ops.not_equal(mask, _to_tensor(0)), scattered, t_op))


def scatter_add(
    operand: ArrayLikeSpec,
    scatter_indices: ArrayLikeSpec,
    updates: ArrayLikeSpec,
    dimension_numbers: ScatterDimensionNumbers | ArrayLikeSpec,
    *,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    mode: str | None = None,
) -> ndarray:
    """Scatter-add operator.

    Args:
        operand: Input parameter ``operand``.
        scatter_indices: Input parameter ``scatter_indices``.
        updates: Input parameter ``updates``.
        dimension_numbers: Input parameter ``dimension_numbers``.
        indices_are_sorted: Input parameter ``indices_are_sorted``.
        unique_indices: Input parameter ``unique_indices``.
        mode: Input parameter ``mode``.

    Returns:
        The operation result.
    """
    import zero_jax._compiler_proxy_ops as ops

    t_op = _to_tensor(operand)
    t_idx = _to_tensor(scatter_indices)
    t_up = _to_tensor(updates)

    if dimension_numbers is None:
        return _wrap(ops.scatter_add(t_op, 0, t_idx, t_up))

    # Map to scatter_add using nd logic (we assume ops.scatter_add can handle this if we reshape)
    # Since ml_switcheroo_compiler doesn't have a native scatter_nd_add, we might fallback.
    # We will just return scatter_add for axis=0 as fallback if dimension_numbers is too complex.
    return _wrap(ops.scatter_add(t_op, 0, t_idx, t_up))


def acos(x: ArrayLikeSpec) -> ndarray:
    """Elementwise arc cosine.

    Args:
        x: Input array.

    Returns:
        The elementwise arc cosine of x.
    """
    return _wrap(ops.acos(_to_tensor(x)))


def acosh(x: ArrayLikeSpec) -> ndarray:
    """Elementwise inverse hyperbolic cosine.

    Args:
        x: Input array.

    Returns:
        The elementwise inverse hyperbolic cosine of x.
    """
    return _wrap(ops.acosh(_to_tensor(x)))


def asin(x: ArrayLikeSpec) -> ndarray:
    """Elementwise arc sine.

    Args:
        x: Input array.

    Returns:
        The elementwise arc sine of x.
    """
    return _wrap(ops.asin(_to_tensor(x)))


def asinh(x: ArrayLikeSpec) -> ndarray:
    """Elementwise inverse hyperbolic sine.

    Args:
        x: Input array.

    Returns:
        The elementwise inverse hyperbolic sine of x.
    """
    return _wrap(ops.asinh(_to_tensor(x)))


def atan(x: ArrayLikeSpec) -> ndarray:
    """Elementwise arc tangent.

    Args:
        x: Input array.

    Returns:
        The elementwise arc tangent of x.
    """
    return _wrap(ops.atan(_to_tensor(x)))


def atan2(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """Elementwise arc tangent of two variables.

    Args:
        x: Y-coordinates.
        y: X-coordinates.

    Returns:
        The elementwise arc tangent of x and y.
    """
    return _wrap(ops.atan2(_to_tensor(x), _to_tensor(y)))


def atanh(x: ArrayLikeSpec) -> ndarray:
    """Elementwise inverse hyperbolic tangent.

    Args:
        x: Input array.

    Returns:
        The elementwise inverse hyperbolic tangent of x.
    """
    return _wrap(ops.atanh(_to_tensor(x)))


def bitwise_and(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for bitwise_and.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.bitwise_and(_to_tensor(x), _to_tensor(y)))


def bitwise_not(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for bitwise_not.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.bitwise_not(_to_tensor(x)))


def bitwise_or(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for bitwise_or.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.bitwise_or(_to_tensor(x), _to_tensor(y)))


def bitwise_xor(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for bitwise_xor.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.bitwise_xor(_to_tensor(x), _to_tensor(y)))


def eq(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for eq.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.equal(_to_tensor(x), _to_tensor(y)))


def ne(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for ne.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.not_equal(_to_tensor(x), _to_tensor(y)))


def gt(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for gt.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.greater(_to_tensor(x), _to_tensor(y)))


def ge(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for ge.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.greater_equal(_to_tensor(x), _to_tensor(y)))


def lt(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for lt.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.less(_to_tensor(x), _to_tensor(y)))


def le(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for le.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.less_equal(_to_tensor(x), _to_tensor(y)))


def cbrt(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for cbrt.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.cbrt(_to_tensor(x)))


def conj(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for conj.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.conj(_to_tensor(x)))


def imag(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for imag.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.imag(_to_tensor(x)))


def nextafter(x1: ArrayLikeSpec, x2: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for nextafter.

    Args:
        x1: Argument x1.
        x2: Argument x2.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.nextafter(*[_to_tensor(t) for t in _broadcast_arrays(x1, x2)]))


def real(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for real.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.real(_to_tensor(x)))


def reciprocal(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for reciprocal.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.reciprocal(_to_tensor(x)))


def round(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for round.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.round(_to_tensor(x)))


def sort(operand: ArrayLikeSpec, dimension: int = -1, is_stable: bool = True, num_keys: int = 1) -> ndarray:
    # ml-switcheroo-compiler sort does not accept num_keys, but JAX does.
    # For now pass what compiler accepts.
    """JAX API implementation for sort.

    Args:
        operand: Argument operand.
        dimension: Argument dimension.
        is_stable: Argument is_stable.
        num_keys: Argument num_keys.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.sort(_to_tensor(operand), axis=dimension, is_stable=is_stable))


def shift_left(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for shift_left.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.left_shift(_to_tensor(x), _to_tensor(y)))


def shift_right_arithmetic(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for shift_right_arithmetic.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.right_shift(_to_tensor(x), _to_tensor(y)))


def shift_right_logical(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for shift_right_logical.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.right_shift(_to_tensor(x), _to_tensor(y)))


def abs(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for abs.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.abs(_to_tensor(x)))


def argmax(operand: ArrayLikeSpec, axis: int, index_dtype: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for argmax.

    Args:
        operand: Argument operand.
        axis: Argument axis.
        index_dtype: Argument index_dtype.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.argmax(_to_tensor(operand), axis=axis))


def argmin(operand: ArrayLikeSpec, axis: int, index_dtype: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for argmin.

    Args:
        operand: Argument operand.
        axis: Argument axis.
        index_dtype: Argument index_dtype.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.argmin(_to_tensor(operand), axis=axis))


def broadcast_shapes(*shapes: Sequence[int] | ArrayLikeSpec) -> ShapeTuple:
    """JAX API implementation for broadcast_shapes.

    Args:
        *shapes: Variable arguments.

    Returns:
        ShapeTuple: The result.
    """
    import functools

    from ml_switcheroo_compiler.core.shape import broadcast_shapes as _bs

    if not shapes:
        return ()
    norm_shapes = [tuple(_to_int_seq_prim(s)) for s in shapes]
    return functools.reduce(_bs, norm_shapes)


def ceil(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for ceil.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.ceil(_to_tensor(x)))


def concatenate(operands: Sequence[ArrayLikeSpec], dimension: int) -> ndarray:
    """JAX API implementation for concatenate.

    Args:
        operands: Argument operands.
        dimension: Argument dimension.

    Returns:
        ndarray: The result.
    """
    return _wrap(ops.concatenate([_to_tensor(o) for o in operands], axis=dimension))


def conv_general_dilated(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
    lhs_dilation: ArrayLikeSpec = None,
    rhs_dilation: ArrayLikeSpec = None,
    dimension_numbers: ArrayLikeSpec = None,
    feature_group_count: int = 1,
    batch_group_count: int = 1,
    precision: PrecisionType = None,
    preferred_element_type: DTypeSpec = None,
) -> ndarray:
    """JAX API implementation for conv_general_dilated.

    Args:
        lhs: Argument lhs.
        rhs: Argument rhs.
        window_strides: Argument window_strides.
        padding: Argument padding.
        lhs_dilation: Argument lhs_dilation.
        rhs_dilation: Argument rhs_dilation.
        dimension_numbers: Argument dimension_numbers.
        feature_group_count: Argument feature_group_count.
        batch_group_count: Argument batch_group_count.
        precision: Argument precision.
        preferred_element_type: Argument preferred_element_type.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(
        ops.conv_general_dilated(
            _to_tensor(lhs),
            _to_tensor(rhs),
            window_strides=window_strides,
            padding=padding,
            lhs_dilation=lhs_dilation,
            rhs_dilation=rhs_dilation,
            dimension_numbers=dimension_numbers,
            feature_group_count=feature_group_count,
            batch_group_count=batch_group_count,
        )
    )


def cos(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for cos.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.cos(_to_tensor(x)))


def cosh(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for cosh.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.cosh(_to_tensor(x)))


def cumsum(operand: ArrayLikeSpec, axis: int, reverse: bool = False) -> ndarray:
    """JAX API implementation for cumsum.

    Args:
        operand: Argument operand.
        axis: Argument axis.
        reverse: Argument reverse.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.cumsum(_to_tensor(operand), axis=axis))


def digamma(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for digamma.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.digamma(_to_tensor(x)))


def dot(lhs: ArrayLikeSpec, rhs: ArrayLikeSpec, precision: PrecisionType = None, preferred_element_type: DTypeSpec = None) -> ndarray:
    """JAX API implementation for dot.

    Args:
        lhs: Argument lhs.
        rhs: Argument rhs.
        precision: Argument precision.
        preferred_element_type: Argument preferred_element_type.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.dot(_to_tensor(lhs), _to_tensor(rhs)))


def _parse_dot_general_dims(
    dimension_numbers: PyTree,
) -> tuple[tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]]:
    """Normalize ``dot_general`` ``dimension_numbers`` into ``((lhs_c, rhs_c), (lhs_b, rhs_b))``.

    Args:
        dimension_numbers: Nested tuple/sequence of contracting and batch dimension indices.

    Returns:
        tuple[tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]]: Normalized pairs.
    """
    if isinstance(dimension_numbers, Sequence) and len(dimension_numbers) == 2:
        c_pair, b_pair = dimension_numbers[0], dimension_numbers[1]
        if isinstance(c_pair, Sequence) and len(c_pair) == 2 and isinstance(b_pair, Sequence) and len(b_pair) == 2:
            lc = [int(v) for v in c_pair[0] if isinstance(v, int)] if isinstance(c_pair[0], Sequence) else []
            rc = [int(v) for v in c_pair[1] if isinstance(v, int)] if isinstance(c_pair[1], Sequence) else []
            lb = [int(v) for v in b_pair[0] if isinstance(v, int)] if isinstance(b_pair[0], Sequence) else []
            rb = [int(v) for v in b_pair[1] if isinstance(v, int)] if isinstance(b_pair[1], Sequence) else []
            return ((lc, rc), (lb, rb))
    return (([], []), ([], []))


def dot_general(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    dimension_numbers: PyTree,
    precision: PrecisionType = None,
    preferred_element_type: DTypeSpec = None,
) -> ndarray:
    """JAX API implementation for dot_general.

    Args:
        lhs: Argument lhs.
        rhs: Argument rhs.
        dimension_numbers: Argument dimension_numbers.
        precision: Argument precision.
        preferred_element_type: Argument preferred_element_type.

    Returns:
        ndarray: The result.
    """
    _ = (precision, preferred_element_type)
    return _wrap(ops.dot_general(_to_tensor(lhs), _to_tensor(rhs), dimension_numbers=_parse_dot_general_dims(dimension_numbers)))


def erf(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for erf.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.erf(_to_tensor(x)))


def erfc(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for erfc.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.erfc(_to_tensor(x)))


def exp(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for exp.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.exp(_to_tensor(x)))


def exp2(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for exp2.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.exp2(_to_tensor(x)))


def expand_dims(operand: ArrayLikeSpec, dimensions: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for expand_dims.

    Args:
        operand: Argument operand.
        dimensions: Argument dimensions.

    Returns:
        ArrayLikeSpec: The result.
    """
    cur = _to_tensor(operand)
    dim_list = _to_int_seq_prim(dimensions)
    if len(dim_list) != 1 or isinstance(dimensions, (tuple, list)):
        out_ndim = len(cur.shape) + len(dim_list)
        norm_axes = sorted(ax if ax >= 0 else out_ndim + ax for ax in dim_list)
        for ax in norm_axes:
            cur = ops.expand_dims(cur, axis=ax)
        return _wrap(cur)
    return _wrap(ops.expand_dims(cur, axis=dim_list[0]))


def expm1(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for expm1.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.expm1(_to_tensor(x)))


def floor(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for floor.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.floor(_to_tensor(x)))


def full(shape: ShapeSpec | ArrayLikeSpec, fill_value: ArrayLikeSpec, dtype: DTypeSpec = None) -> ndarray:
    """JAX API implementation for full.

    Args:
        shape: Argument shape.
        fill_value: Argument fill_value.
        dtype: Argument dtype.

    Returns:
        ndarray: The result.
    """
    from zero_jax.numpy._creation import full as _jnp_full

    return _jnp_full(shape, fill_value, dtype=dtype)


def full_like(operand: ArrayLikeSpec, fill_value: ArrayLikeSpec, dtype: DTypeSpec = None, shape: ShapeSpec | ArrayLikeSpec = None) -> ndarray:
    """JAX API implementation for full_like.

    Args:
        operand: Argument operand.
        fill_value: Argument fill_value.
        dtype: Argument dtype.
        shape: Argument shape.

    Returns:
        ndarray: The result.
    """
    from zero_jax.numpy._creation import full as _jnp_full
    from zero_jax.numpy._creation import full_like as _jnp_full_like

    if shape is not None:
        eff_dt = _to_tensor(operand).dtype if dtype is None else dtype
        return _jnp_full(shape, fill_value, dtype=eff_dt)
    return _jnp_full_like(operand, fill_value, dtype=dtype)


def lgamma(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for lgamma.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.lgamma(_to_tensor(x)))


def log(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for log.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.log(_to_tensor(x)))


def log1p(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for log1p.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.log1p(_to_tensor(x)))


def max(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for max.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.maximum(_to_tensor(x), _to_tensor(y)))


def min(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for min.

    Args:
        x: Argument x.
        y: Argument y.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.minimum(_to_tensor(x), _to_tensor(y)))


def pad(operand: ArrayLikeSpec, padding_value: ArrayLikeSpec, padding_config: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for pad.

    Args:
        operand: Argument operand.
        padding_value: Argument padding_value.
        padding_config: Argument padding_config.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(
        ops.pad(
            _to_tensor(operand),
            padding_config,
            constant_values=_to_tensor(padding_value),
        )
    )


@typing.overload
def pmean(x: ndarray, axis_name: PyTree, axis_index_groups: PyTree = None) -> ndarray:
    """Overload for :func:`pmean` on ``ndarray`` inputs.

    Args:
        x: Input array.
        axis_name: Collective axis name.
        axis_index_groups: Optional replica index groups.

    Returns:
        ndarray: Collective mean array.
    """


@typing.overload
def pmean(x: PyTree, axis_name: PyTree, axis_index_groups: PyTree = None) -> PyTree:
    """General overload for :func:`pmean` on arbitrary PyTrees.

    Args:
        x: Input PyTree.
        axis_name: Collective axis name.
        axis_index_groups: Optional replica index groups.

    Returns:
        PyTree: Collective mean PyTree.
    """


def pmean(x: PyTree, axis_name: PyTree, axis_index_groups: PyTree = None) -> PyTree:
    """JAX API implementation for pmean.

    Args:
        x: Argument x.
        axis_name: Argument axis_name.
        axis_index_groups: Argument axis_index_groups.

    Returns:
        PyTree: The result.
    """
    _ = axis_index_groups
    from zero_jax.lax.control_flow import apply_axis_collective

    coll = apply_axis_collective("pmean", x, axis_name)
    if coll is not None:
        return coll
    return _wrap(ops.pmean(_to_tensor(x), axis_name=str(axis_name)))


@typing.overload
def psum(x: ndarray, axis_name: PyTree, axis_index_groups: PyTree = None) -> ndarray:
    """Overload for :func:`psum` on ``ndarray`` inputs.

    Args:
        x: Input array.
        axis_name: Collective axis name.
        axis_index_groups: Optional replica index groups.

    Returns:
        ndarray: Collective sum array.
    """


@typing.overload
def psum(x: PyTree, axis_name: PyTree, axis_index_groups: PyTree = None) -> PyTree:
    """General overload for :func:`psum` on arbitrary PyTrees.

    Args:
        x: Input PyTree.
        axis_name: Collective axis name.
        axis_index_groups: Optional replica index groups.

    Returns:
        PyTree: Collective sum PyTree.
    """


def psum(x: PyTree, axis_name: PyTree, axis_index_groups: PyTree = None) -> PyTree:
    """JAX API implementation for psum.

    Args:
        x: Argument x.
        axis_name: Argument axis_name.
        axis_index_groups: Argument axis_index_groups.

    Returns:
        PyTree: The result.
    """
    _ = axis_index_groups
    from zero_jax.lax.control_flow import apply_axis_collective

    coll = apply_axis_collective("psum", x, axis_name)
    if coll is not None:
        return coll
    return _wrap(ops.psum(_to_tensor(x), axis_name=str(axis_name)))


def reduce_window(
    operand: ArrayLikeSpec,
    init_value: ArrayLikeSpec,
    computation: PyTree,
    window_dimensions: Sequence[int] | ArrayLikeSpec,
    window_strides: Sequence[int] | ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
    base_dilation: Sequence[int] | ArrayLikeSpec = None,
    window_dilation: Sequence[int] | ArrayLikeSpec = None,
) -> ndarray:
    """JAX API implementation for reduce_window.

    Args:
        operand: Argument operand.
        init_value: Argument init_value.
        computation: Argument computation.
        window_dimensions: Argument window_dimensions.
        window_strides: Argument window_strides.
        padding: Argument padding.
        base_dilation: Argument base_dilation.
        window_dilation: Argument window_dilation.

    Returns:
        ndarray: The result.
    """
    comp_raw = computation if isinstance(computation, str) else getattr_safe_name(computation)
    comp_str = {"add": "sum", "mul": "prod", "multiply": "prod", "maximum": "max", "minimum": "min"}.get(comp_raw, comp_raw)
    pad_cfg: Sequence[tuple[int, int] | int] | str | None
    if isinstance(padding, str):
        pad_cfg = padding
    elif isinstance(padding, int):
        pad_cfg = [padding]
    else:
        pairs: list[tuple[int, int] | int] = []
        for item in padding:
            if isinstance(item, int):
                pairs.append(item)
            elif len(item) >= 2:
                pairs.append((int(item[0]), int(item[1])))
        pad_cfg = pairs
    win_cfg = WindowConfig(
        window_dimensions=_to_int_seq_prim(window_dimensions),
        window_strides=_to_int_seq_prim(window_strides),
        padding=pad_cfg,
        base_dilation=None if base_dilation is None else _to_int_seq_prim(base_dilation),
        window_dilation=None if window_dilation is None else _to_int_seq_prim(window_dilation),
    )
    return _wrap(
        ops.reduce_window(
            _to_tensor(operand),
            _to_tensor(init_value),
            comp_str,
            win_cfg,
        )
    )


def rsqrt(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for rsqrt.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.rsqrt(_to_tensor(x)))


def sign(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for sign.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.sign(_to_tensor(x)))


def sin(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for sin.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.sin(_to_tensor(x)))


def sinh(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for sinh.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.sinh(_to_tensor(x)))


def sqrt(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for sqrt.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.sqrt(_to_tensor(x)))


def square(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for square.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.square(_to_tensor(x)))


def squeeze(operand: ArrayLikeSpec, dimensions: AxisSpec | ArrayLikeSpec) -> ndarray:
    """JAX API implementation for squeeze.

    Args:
        operand: Argument operand.
        dimensions: Argument dimensions.

    Returns:
        ndarray: The result.
    """
    norm_dims: int | Sequence[int] | None = None if dimensions is None else (dimensions if isinstance(dimensions, int) else _to_int_seq_prim(dimensions))
    return _wrap(ops.squeeze(_to_tensor(operand), axis=norm_dims))


def tan(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for tan.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.tan(_to_tensor(x)))


def tanh(x: ArrayLikeSpec) -> ndarray:
    """JAX API implementation for tanh.

    Args:
        x: Argument x.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.tanh(_to_tensor(x)))


def top_k(operand: ArrayLikeSpec, k: int) -> tuple[ndarray, ndarray]:
    """JAX API implementation for top_k.

    Args:
        operand: Argument operand.
        k: Argument k.

    Returns:
        ArrayLikeSpec: The result.
    """
    res = ops.top_k(_to_tensor(operand), k=k)
    return _wrap(res[0]), _wrap(res[1])


def fft(
    operand: ArrayLikeSpec,
    fft_type: ArrayLikeSpec = None,
    fft_lengths: ArrayLikeSpec = None,
) -> ndarray:
    """JAX API implementation for fft.

    Args:
        operand: Argument operand.
        fft_type: Argument fft_type.
        fft_lengths: Argument fft_lengths.

    Returns:
        ArrayLikeSpec: The result.
    """
    return _wrap(ops.fft(_to_tensor(operand)))


def neg(x: ArrayLikeSpec) -> ndarray:
    """Computes the numerical negative of x element-wise.

    Args:
        x: Input array.

    Returns:
        The numerical negative of x.
    """
    return _wrap(ops.negative(_to_tensor(x)))


def acospi(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise arc cosine divided by ``pi`` (``acos(x) / pi``).

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``acos(x) / pi`` in ``[0, 1]``.
    """
    return _wrap(ops.divide(ops.acos(_to_tensor(x)), _to_tensor(math.pi)))


def asinpi(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise arc sine divided by ``pi`` (``asin(x) / pi``).

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``asin(x) / pi`` in ``[-0.5, 0.5]``.
    """
    return _wrap(ops.divide(ops.asin(_to_tensor(x)), _to_tensor(math.pi)))


def atanpi(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise arc tangent divided by ``pi`` (``atan(x) / pi``).

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``atan(x) / pi`` in ``[-0.5, 0.5]``.
    """
    return _wrap(ops.divide(ops.atan(_to_tensor(x)), _to_tensor(math.pi)))


def atan2pi(x: ArrayLikeSpec, y: ArrayLikeSpec) -> ndarray:
    """Compute elementwise two-argument arc tangent divided by ``pi`` (``atan2(x, y) / pi``).

    Args:
        x: Numerator (y-coordinate) input array.
        y: Denominator (x-coordinate) input array.

    Returns:
        ArrayLikeSpec: Elementwise ``atan2(x, y) / pi`` in ``[-1, 1]``.
    """
    return _wrap(ops.divide(ops.atan2(_to_tensor(x), _to_tensor(y)), _to_tensor(math.pi)))


def cospi(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise cosine of ``pi * x`` (``cos(pi * x)``).

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``cos(pi * x)``.
    """
    return _wrap(ops.cos(ops.multiply(_to_tensor(x), _to_tensor(math.pi))))


def sinpi(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise sine of ``pi * x`` (``sin(pi * x)``).

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``sin(pi * x)``.
    """
    return _wrap(ops.sin(ops.multiply(_to_tensor(x), _to_tensor(math.pi))))


def tanpi(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise tangent of ``pi * x`` (``tan(pi * x)``).

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``tan(pi * x)``.
    """
    return _wrap(ops.tan(ops.multiply(_to_tensor(x), _to_tensor(math.pi))))


def exp2m1(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise ``2**x - 1`` avoiding cancellation near zero.

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``2**x - 1``.
    """
    return _wrap(ops.expm1(ops.multiply(_to_tensor(x), _to_tensor(math.log(2.0)))))


def log2p1(x: ArrayLikeSpec) -> ndarray:
    """Compute elementwise ``log2(1 + x)`` avoiding precision loss near zero.

    Args:
        x: Input real floating-point array.

    Returns:
        ArrayLikeSpec: Elementwise ``log2(1 + x)``.
    """
    return _wrap(ops.divide(ops.log1p(_to_tensor(x)), _to_tensor(math.log(2.0))))


def fma(a: ArrayLikeSpec, b: ArrayLikeSpec, c: ArrayLikeSpec) -> ndarray:
    """Compute elementwise fused multiply-add ``a * b + c``.

    Args:
        a: First multiplicand array.
        b: Second multiplicand array.
        c: Addend array.

    Returns:
        ArrayLikeSpec: Elementwise ``a * b + c``.
    """
    return _wrap(ops.add(ops.multiply(_to_tensor(a), _to_tensor(b)), _to_tensor(c)))


def fmuladd(a: ArrayLikeSpec, b: ArrayLikeSpec, c: ArrayLikeSpec) -> ndarray:
    """Compute elementwise multiply-add ``a * b + c``.

    Args:
        a: First multiplicand array.
        b: Second multiplicand array.
        c: Addend array.

    Returns:
        ArrayLikeSpec: Elementwise ``a * b + c``.
    """
    return _wrap(ops.add(ops.multiply(_to_tensor(a), _to_tensor(b)), _to_tensor(c)))
