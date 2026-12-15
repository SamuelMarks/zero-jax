"""Array shape and structural manipulation routines for zero_jax.numpy."""

from __future__ import annotations

import builtins
import typing
from collections.abc import Callable, Sequence

import ml_switcheroo_compiler as _ml_switcheroo_compiler
from ml_switcheroo_compiler import Tensor
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import TensorConfig as _TensorConfig
from ml_switcheroo_compiler.core.tensor import ensure_tensor

import zero_jax._compiler_proxy_ops as ops
from zero_jax._types import (
    ArrayLikeSpec,
    ArrayProtocol,
    AxisSpec,
    ConfigValue,
    DTypeSpec,
    ShapeSpec,
    ShapeTuple,
    SymbolicShapeTuple,
    VariadicCallable,
)
from zero_jax.numpy._creation import asarray
from zero_jax.numpy._ndarray import _to_tensor, _wrap, ndarray
from zero_jax.numpy.tensor_utils import to_array as _to_array


def reshape(x: ArrayLikeSpec, newshape: ShapeSpec | ArrayLikeSpec) -> ndarray:
    """Gives a new shape to an array without changing its data.

    Args:
        x (ArrayLikeSpec): Argument x.
        newshape (ArrayLikeSpec): Argument newshape.

    Returns:
        ndarray: The result of the operation.
    """
    norm_shape: ShapeSpec
    if isinstance(newshape, int):
        norm_shape = newshape
    elif isinstance(newshape, Sequence) and not isinstance(newshape, (str, bytes)):
        norm_shape = [d if isinstance(d, (int, str)) else int(str(d)) for d in newshape]
    elif isinstance(newshape, (ndarray, Tensor)):
        norm_shape = [int(newshape.item().real)] if not newshape.shape else [int(d.item().real) for d in asarray(newshape)]
    else:
        norm_shape = ()
    return _wrap(ops.reshape(_to_tensor(x), newshape=norm_shape))


def ravel(a: ArrayLikeSpec, order: str = "C") -> ndarray:
    """Return a contiguous flattened array.

    Args:
        a: Input parameter ``a``.
        order: Input parameter ``order``.

    Returns:
        ndarray: The operation result.
    """
    arr = asarray(a)
    if order == "F":
        axes = list(range(arr.ndim))[::-1]
        arr = transpose(arr, axes=axes)
    elif order not in ("C", "A", "K"):
        raise ValueError("order must be one of 'C', 'F', 'A', or 'K'")
    return reshape(arr, (-1,))


def transpose(x: ArrayLikeSpec, axes: AxisSpec = None) -> ndarray:
    """Reverse or permute the axes of an array.

    Args:
        x (ArrayLikeSpec): Argument x.
        axes (AxisSpec): Argument axes.

    Returns:
        ndarray: The result of the operation.
    """
    t = _to_tensor(x)
    if axes is not None:
        seq_axes = [axes] if isinstance(axes, int) else [int(ax) for ax in axes]
        return _wrap(ops.permute(t, axes=seq_axes))
    rev_axes = list(range(len(t.shape))[::-1])
    return _wrap(ops.permute(t, axes=rev_axes))


def swapaxes(a: ArrayLikeSpec, axis1: int, axis2: int) -> ndarray:
    """Interchange two axes of an array.

    Args:
        a (ArrayLikeSpec): Argument a.
        axis1 (ArrayLikeSpec): Argument axis1.
        axis2 (ArrayLikeSpec): Argument axis2.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.swapaxes(_to_tensor(a), axis1=axis1, axis2=axis2))


def moveaxis(a: ArrayLikeSpec, source: int | Sequence[int], destination: int | Sequence[int]) -> ndarray:
    """Move axes of an array to new positions.

    Args:
        a (ArrayLikeSpec): Argument a.
        source (ArrayLikeSpec): Argument source.
        destination (ArrayLikeSpec): Argument destination.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.moveaxis(_to_tensor(a), source=source, destination=destination))


def rollaxis(a: ArrayLikeSpec, axis: int, start: int = 0) -> ndarray:
    """Execute ``rollaxis``.

    Args:
        a: Input parameter ``a``.
        axis: Input parameter ``axis``.
        start: Input parameter ``start``.

    Returns:
        The operation result.
    """
    return moveaxis(a, axis, start)


def squeeze(a: ArrayLikeSpec, axis: AxisSpec = None) -> ndarray:
    """Remove axes of length one from a.

    Args:
        a (ArrayLikeSpec): Argument a.
        axis (ArrayLikeSpec): Argument axis.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.squeeze(_to_tensor(a), axis=axis))


def expand_dims(a: ArrayLikeSpec, axis: int | Sequence[int]) -> ndarray:
    """Expand the shape of an array.

    Args:
        a (ArrayLikeSpec): Argument a.
        axis (int | Sequence[int]): Argument axis.

    Returns:
        ndarray: The result of the operation.
    """
    return _wrap(ops.expand_dims(_to_tensor(a), axis=axis))


def concatenate(arrays: Sequence[ArrayLikeSpec], axis: int = 0) -> ndarray:
    """Join a sequence of arrays along an existing axis.

    Args:
        arrays (Sequence[ArrayLikeSpec]): Argument arrays.
        axis (int): Argument axis.

    Returns:
        ndarray: The result of the operation.
    """
    tensors = [_to_tensor(a) for a in arrays]
    return _wrap(ops.concatenate(tensors, axis=axis))


def stack(arrays: Sequence[ArrayLikeSpec], axis: int = 0) -> ndarray:
    """Join a sequence of arrays along a new axis.

    Args:
        arrays (Sequence[ArrayLikeSpec]): Argument arrays.
        axis (int): Argument axis.

    Returns:
        ndarray: The result of the operation.
    """
    tensors = [_to_tensor(arr) for arr in arrays]
    return _wrap(ops.stack(tensors, axis=axis))


def vstack(tup: Sequence[ArrayLikeSpec]) -> ndarray:
    """Stack arrays in sequence vertically (row wise).

    Args:
        tup (Sequence[ArrayLikeSpec]): Argument tup.

    Returns:
        ndarray: The result of the operation.
    """
    return _wrap(ops.vstack([_to_tensor(arr) for arr in tup]))


def hstack(tup: Sequence[ArrayLikeSpec]) -> ndarray:
    """Stack arrays in sequence horizontally (column wise).

    Args:
        tup (Sequence[ArrayLikeSpec]): Argument tup.

    Returns:
        ndarray: The result of the operation.
    """
    return _wrap(ops.hstack([_to_tensor(arr) for arr in tup]))


def dstack(tup: Sequence[ArrayLikeSpec]) -> ndarray:
    """Stack arrays in sequence depth wise (along third axis).

    Args:
        tup (Sequence[ArrayLikeSpec]): Argument tup.

    Returns:
        ndarray: The result of the operation.
    """
    return _wrap(ops.dstack([_to_tensor(arr) for arr in tup]))


def column_stack(tup: Sequence[ArrayLikeSpec]) -> ndarray:
    """Stack 1-D arrays as columns into a 2-D array.

    Args:
        tup: Sequence of 1-D or 2-D arrays.

    Returns:
        ndarray: The stacked array.
    """
    return _wrap(ops.column_stack([_to_tensor(t) for t in tup]))


def block(arrays: ArrayLikeSpec) -> ndarray:
    """Assemble an nd-array from nested lists of blocks.

    Args:
        arrays: An array or list of blocks.

    Returns:
        ndarray: The block array.
    """

    def _to_tensor_tree(tree: ArrayLikeSpec) -> OpValue:
        """Recursively convert nested lists/tuples of arrays into tensors.

        Args:
            tree: Nested list, tuple, or array.

        Returns:
            OpValue: Nested list of converted tensors.
        """
        if isinstance(tree, (list, tuple)):
            return [_to_tensor_tree(x) for x in tree]
        return _to_tensor(tree)

    return _wrap(ensure_tensor(ops.block(_to_tensor_tree(arrays))))


def _normalize_split_spec(indices_or_sections: int | Sequence[int] | ArrayLikeSpec) -> int | list[int]:
    """Normalize ``indices_or_sections`` into ``int`` or ``list[int]``.

    Args:
        indices_or_sections: Split sections count or split boundary indices.

    Returns:
        int | list[int]: Normalized split specification.
    """
    if isinstance(indices_or_sections, int) and not isinstance(indices_or_sections, builtins.bool):
        return int(indices_or_sections)
    if isinstance(indices_or_sections, Sequence) and not isinstance(indices_or_sections, (str, bytes)):
        return [int(x) for x in indices_or_sections if isinstance(x, int)]
    if isinstance(indices_or_sections, (ndarray, Tensor)):
        return int(indices_or_sections.item().real) if not indices_or_sections.shape else [int(d.item().real) for d in asarray(indices_or_sections)]
    return 1


def split(ary: ArrayLikeSpec, indices_or_sections: int | Sequence[int] | ArrayLikeSpec, axis: int = 0) -> tuple[ndarray, ...]:
    """Split an array into multiple sub-arrays as views into ary.

    Args:
        ary (ArrayLikeSpec): Argument ary.
        indices_or_sections (ArrayLikeSpec): Argument indices_or_sections.
        axis (int): Argument axis.

    Returns:
        tuple[ndarray, ...]: The result of the operation.
    """
    return tuple(_wrap(t) for t in ops.split(_to_tensor(ary), _normalize_split_spec(indices_or_sections), axis))


def array_split(ary: ArrayLikeSpec, indices_or_sections: int | Sequence[int] | ArrayLikeSpec, axis: int = 0) -> tuple[ndarray, ...]:
    """Split an array into multiple sub-arrays.

    Args:
        ary (ArrayLikeSpec): Argument ary.
        indices_or_sections (ArrayLikeSpec): Argument indices_or_sections.
        axis (int): Argument axis.

    Returns:
        tuple[ndarray, ...]: The result of the operation.
    """
    raw_res = ops.shape.splitting.array_split(_to_tensor(ary), _normalize_split_spec(indices_or_sections), axis)
    if isinstance(raw_res, (tuple, list)):
        return tuple(_wrap(ensure_tensor(t)) for t in raw_res)
    return (_wrap(ensure_tensor(raw_res)),)


def vsplit(ary: ArrayLikeSpec, indices_or_sections: int | Sequence[int] | ArrayLikeSpec) -> tuple[ndarray, ...]:
    """Split an array into multiple sub-arrays vertically (row-wise).

    Args:
        ary (ArrayLikeSpec): Argument ary.
        indices_or_sections (ArrayLikeSpec): Argument indices_or_sections.

    Returns:
        tuple[ndarray, ...]: The result of the operation.
    """
    return tuple(_wrap(t) for t in ops.vsplit(_to_tensor(ary), _normalize_split_spec(indices_or_sections)))


def hsplit(ary: ArrayLikeSpec, indices_or_sections: int | Sequence[int] | ArrayLikeSpec) -> tuple[ndarray, ...]:
    """Split an array into multiple sub-arrays horizontally (column-wise).

    Args:
        ary (ArrayLikeSpec): Argument ary.
        indices_or_sections (ArrayLikeSpec): Argument indices_or_sections.

    Returns:
        tuple[ndarray, ...]: The result of the operation.
    """
    return tuple(_wrap(t) for t in ops.hsplit(_to_tensor(ary), _normalize_split_spec(indices_or_sections)))


def dsplit(ary: ArrayLikeSpec, indices_or_sections: int | Sequence[int] | ArrayLikeSpec) -> tuple[ndarray, ...]:
    """Split array into multiple sub-arrays along the 3rd axis (depth).

    Args:
        ary (ArrayLikeSpec): Argument ary.
        indices_or_sections (ArrayLikeSpec): Argument indices_or_sections.

    Returns:
        tuple[ndarray, ...]: The result of the operation.
    """
    return tuple(_wrap(t) for t in ops.dsplit(_to_tensor(ary), _normalize_split_spec(indices_or_sections)))


def unstack(x: ArrayLikeSpec, axis: int = 0) -> tuple[ndarray, ...]:
    """JAX API implementation for unstack.

    Args:
        x: Argument x.
        axis: Argument axis.

    Returns:
        tuple[ndarray, ...]: The result.
    """
    return tuple(_wrap(t) for t in ops.unstack(_to_tensor(x), axis=axis))


def tile(A: ArrayLikeSpec, reps: int | Sequence[int] | ArrayLikeSpec) -> ndarray:
    """Construct an array by repeating A the number of times given by reps.

    Args:
        A (ArrayLikeSpec): Argument A.
        reps (ArrayLikeSpec): Argument reps.

    Returns:
        ndarray: The result of the operation.
    """
    if isinstance(reps, int):
        reps_tup: tuple[int, ...] = (reps,)
    elif isinstance(reps, Sequence) and not isinstance(reps, (str, bytes)):
        reps_tup = tuple(int(x.item().real) if isinstance(x, ndarray) else (int(x) if isinstance(x, (int, float)) else 1) for x in reps)
    elif isinstance(reps, (ndarray, Tensor)):
        reps_tup = (int(reps.item().real),) if not reps.shape else tuple(int(d.item().real) for d in asarray(reps))
    else:
        reps_tup = (1,)
    return _wrap(ops.tile(_to_tensor(A), reps=reps_tup))


def repeat(a: ArrayLikeSpec, repeats: ArrayLikeSpec, axis: AxisSpec = None) -> ndarray:
    """Repeat elements of an array.

    Args:
        a (ArrayLikeSpec): Argument a.
        repeats (ArrayLikeSpec): Argument repeats.
        axis (ArrayLikeSpec): Argument axis.

    Returns:
        ArrayLikeSpec: The result of the operation.
    """
    return _wrap(ops.repeat(_to_tensor(a), repeats=repeats, axis=axis))


def pad(array: ArrayLikeSpec, pad_width: ArrayLikeSpec, mode: str = "constant", **kwargs: ArrayLikeSpec) -> ndarray:
    """Pad an array.

    Args:
        array: Input parameter ``array``.
        pad_width: Input parameter ``pad_width``.
        mode: Input parameter ``mode``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return _wrap(ops.pad(_to_tensor(array), pad_width, mode=mode, **kwargs))


def roll(a: ArrayLikeSpec, shift: ArrayLikeSpec, axis: AxisSpec = None) -> ndarray:
    """JAX API implementation for roll.

    Args:
        a: Argument a.
        shift: Argument shift.
        axis: Argument axis.

    Returns:
        ArrayLikeSpec: The result.
    """
    shift_op: OpValue = shift if isinstance(shift, int) else (tuple(int(s) for s in shift if isinstance(s, int)) if isinstance(shift, (tuple, list)) else _to_tensor(shift))
    return _wrap(ops.roll(_to_tensor(a), shift=shift_op, axis=axis))


def flip(m: ArrayLikeSpec, axis: AxisSpec = None) -> ndarray:
    """Reverse the order of elements in an array along the given axis.

    Args:
        m: Input array.
        axis: Axis or axes along which to flip over.

    Returns:
        ndarray: A view of m with the entries of axis reversed.
    """
    norm_ax: int | tuple[int, ...] | None = None if axis is None else (axis if isinstance(axis, int) else tuple(axis))
    return _wrap(ops.flip(_to_tensor(m), axis=norm_ax))


def fliplr(m: ArrayLikeSpec) -> ndarray:
    """Reverse the order of elements along axis 1 (left/right).

    Args:
        m: Input array.

    Returns:
        A view of m with the columns reversed.
    """
    return _wrap(ops.fliplr(_to_tensor(m)))


def flipud(m: ArrayLikeSpec) -> ndarray:
    """Reverse the order of elements along axis 0 (up/down).

    Args:
        m: Input array.

    Returns:
        A view of m with the rows reversed.
    """
    return _wrap(ops.flipud(_to_tensor(m)))


def rot90(m: ArrayLikeSpec, k: int = 1, axes: tuple[int, int] = (0, 1)) -> ndarray:
    """Rotate an array by 90 degrees in the plane specified by ``axes``.

    Args:
        m: Array of two or more dimensions.
        k: Number of times the array is rotated by 90 degrees.
        axes: The array is rotated in the plane defined by the two axes.

    Returns:
        ArrayLikeSpec: Rotated view/copy of ``m``.
    """
    arr = asarray(m)
    k_mod = int(k) % 4
    ax0, ax1 = int(axes[0]), int(axes[1])
    if k_mod == 0:
        return arr
    if k_mod == 2:
        return flip(flip(arr, axis=ax0), axis=ax1)
    if k_mod == 1:
        return swapaxes(flip(arr, axis=ax1), ax0, ax1)
    return flip(swapaxes(arr, ax0, ax1), axis=ax1)


@typing.overload
def atleast_1d(ary: ArrayLikeSpec, /) -> ndarray:
    """Convert a single input to an array with at least one dimension.

    Args:
        ary: Single input array.

    Returns:
        ndarray: Array with ``ndim >= 1``.
    """


@typing.overload
def atleast_1d(*arys: ArrayLikeSpec) -> ndarray | list[ndarray]:
    """Convert multiple inputs to arrays with at least one dimension.

    Args:
        *arys: Zero or more input arrays.

    Returns:
        ndarray | list[ndarray]: Array or list of arrays with ``ndim >= 1``.
    """


def atleast_1d(*arys: ArrayLikeSpec) -> ndarray | list[ndarray]:
    """Convert inputs to arrays with at least one dimension.

    Args:
        *arys: One or more input arrays.

    Returns:
        ndarray | list[ndarray]: An array, or list of arrays, each with ``a.ndim >= 1``.
    """
    if len(arys) == 1:
        return _wrap(ops.atleast_1d(_to_tensor(arys[0])))
    return [_wrap(ops.atleast_1d(_to_tensor(a))) for a in arys]


@typing.overload
def atleast_2d(ary: ArrayLikeSpec, /) -> ndarray:
    """Convert a single input to an array with at least two dimensions.

    Args:
        ary: Single input array.

    Returns:
        ndarray: Array with ``ndim >= 2``.
    """


@typing.overload
def atleast_2d(*arys: ArrayLikeSpec) -> ndarray | list[ndarray]:
    """Convert multiple inputs to arrays with at least two dimensions.

    Args:
        *arys: Zero or more input arrays.

    Returns:
        ndarray | list[ndarray]: Array or list of arrays with ``ndim >= 2``.
    """


def atleast_2d(*arys: ArrayLikeSpec) -> ndarray | list[ndarray]:
    """Convert inputs to arrays with at least two dimensions.

    Args:
        *arys: One or more array-like sequences.

    Returns:
        ndarray | list[ndarray]: An array, or list of arrays, each with ``a.ndim >= 2``.
    """
    if len(arys) == 1:
        return _wrap(ops.atleast_2d(_to_tensor(arys[0])))
    return [_wrap(ops.atleast_2d(_to_tensor(a))) for a in arys]


@typing.overload
def atleast_3d(ary: ArrayLikeSpec, /) -> ndarray:
    """Convert a single input to an array with at least three dimensions.

    Args:
        ary: Single input array.

    Returns:
        ndarray: Array with ``ndim >= 3``.
    """


@typing.overload
def atleast_3d(*arys: ArrayLikeSpec) -> ndarray | list[ndarray]:
    """Convert multiple inputs to arrays with at least three dimensions.

    Args:
        *arys: Zero or more input arrays.

    Returns:
        ndarray | list[ndarray]: Array or list of arrays with ``ndim >= 3``.
    """


def atleast_3d(*arys: ArrayLikeSpec) -> ndarray | list[ndarray]:
    """Convert inputs to arrays with at least three dimensions.

    Args:
        *arys: One or more array-like sequences.

    Returns:
        ndarray | list[ndarray]: An array, or list of arrays, each with ``a.ndim >= 3``.
    """
    if len(arys) == 1:
        return _wrap(ops.atleast_3d(_to_tensor(arys[0])))
    return [_wrap(ops.atleast_3d(_to_tensor(a))) for a in arys]


def broadcast_to(x: ArrayLikeSpec, shape: ShapeSpec) -> ndarray:
    """Broadcast an array to a new shape.

    Args:
        x (ArrayLikeSpec): Argument x.
        shape (ShapeSpec): Argument shape.

    Returns:
        ndarray: The result of the operation.
    """
    norm_shape = (shape,) if isinstance(shape, int) else tuple(int(d) for d in shape if isinstance(d, int))
    return _wrap(ops.broadcast_to(_to_tensor(x), shape=norm_shape))


def broadcast_arrays(*args: ArrayLikeSpec) -> list[ndarray]:
    """Broadcast any number of arrays against each other.

    Args:
        *args: The arrays to broadcast.

    Returns:
        list[ndarray]: A list of broadcasted arrays.
    """
    return [_wrap(t) for t in ops.broadcast_arrays(*[_to_tensor(a) for a in args])]


def broadcast_shapes(*shapes: Sequence[int] | int) -> ShapeTuple:
    """Broadcast the input shapes into a single shape.

    Args:
        *shapes: Input parameter ``shapes``.

    Returns:
        ShapeTuple: The operation result.
    """
    import functools

    from ml_switcheroo_compiler.core.shape import broadcast_shapes as _broadcast_shapes

    if not shapes:
        return ()
    norm_shapes = [(s,) if isinstance(s, int) else tuple(int(d) for d in s) for s in shapes]
    return functools.reduce(_broadcast_shapes, norm_shapes)


def concat(arrays: Sequence[ArrayLikeSpec], axis: int = 0) -> ndarray:
    """JAX API implementation for concat.

    Args:
        arrays: Argument arrays.
        axis: Argument axis.

    Returns:
        ndarray: The result.
    """
    return concatenate(arrays, axis=axis)


def matrix_transpose(x: ArrayLikeSpec, /) -> ndarray:
    """Transposes a matrix (or a stack of matrices) x.

    Args:
        x: Input array.

    Returns:
        ndarray: The transposed array.
    """
    return _wrap(ops.matrix_transpose(_to_tensor(x)))


def permute_dims(a: ArrayLikeSpec, axes: AxisSpec) -> ndarray:
    """Execute ``permute_dims``.

    Args:
        a: Input parameter ``a``.
        axes: Input parameter ``axes``.

    Returns:
        ndarray: The operation result.
    """
    return transpose(a, axes)


def resize(a: ArrayLikeSpec, new_shape: ShapeSpec | ArrayLikeSpec) -> ndarray:
    """JAX API implementation for resize.

    Args:
        a: Input parameter ``a``.
        new_shape: Input parameter ``new_shape``.

    Returns:
        ndarray: The operation result.
    """
    from zero_jax._proxy._binder import bind_op

    norm_shape = (new_shape,) if isinstance(new_shape, int) else (tuple(int(d) for d in new_shape if isinstance(d, int)) if isinstance(new_shape, Sequence) else ())
    return _wrap(bind_op("Resize")(_to_tensor(a), norm_shape))


def shape(a: ArrayLikeSpec) -> SymbolicShapeTuple:
    """Get the shape of the array.

    Args:
        a: Input parameter ``a``.

    Returns:
        SymbolicShapeTuple: The operation result.
    """
    return asarray(a).shape


def ndim(a: ArrayLikeSpec) -> int:
    """Return the number of dimensions of an array.

    Args:
        a: Input array.

    Returns:
        int: The number of dimensions in a.
    """
    return len(_to_tensor(a).shape) if _to_tensor(a).shape is not None else 0


def size(a: ArrayLikeSpec, axis: AxisSpec = None) -> ndarray:
    """Execute ``size``.

    Args:
        a: Input parameter ``a``.
        axis: Input parameter ``axis``.

    Returns:
        ndarray: The operation result.
    """
    return _wrap(ops.size(_to_tensor(a), axis=axis))


def append(arr: ArrayLikeSpec, values: ArrayLikeSpec, axis: int | None = None) -> ndarray:
    """Append values to the end of an array.

    Args:
        arr: Values are appended to a copy of this array.
        values: These values are appended to a copy of arr.
        axis: The axis along which values are appended.

    Returns:
        A copy of arr with values appended to axis.
    """
    return _wrap(ops.append(_to_tensor(arr), _to_tensor(values), axis=axis))


def delete(arr: ArrayLikeSpec, obj: ArrayLikeSpec, axis: AxisSpec = None) -> ndarray:
    """Return a new array with sub-arrays along an axis deleted.

    Args:
        arr: Input array.
        obj: Indicate indices of sub-arrays to remove along the specified axis.
        axis: The axis along which to delete the subarray.

    Returns:
        A copy of arr with the elements specified by obj removed.
    """
    obj_op: OpValue = obj if isinstance(obj, (int, slice)) else _to_tensor(obj)
    return _wrap(
        ops.delete(
            _to_tensor(arr),
            obj_op,
            axis=axis,
        )
    )


def insert(arr: ArrayLikeSpec, obj: ArrayLikeSpec, values: ArrayLikeSpec, axis: AxisSpec = None) -> ndarray:
    """Insert values along the given axis before the given indices.

    Args:
        arr: Input array.
        obj: Object that defines the index or indices before which values is inserted.
        values: Values to insert into arr.
        axis: Axis along which to insert values.

    Returns:
        A copy of arr with values inserted.
    """
    obj_op: OpValue = obj if isinstance(obj, (int, slice)) else _to_tensor(obj)
    return _wrap(ops.insert(_to_tensor(arr), obj_op, _to_tensor(values), axis=axis))


def trim_zeros(filt: ArrayLikeSpec, trim: str = "fb") -> ndarray:
    """Execute ``trim_zeros``.

    Args:
        filt: Input parameter ``filt``.
        trim: Input parameter ``trim``.

    Returns:
        The operation result.
    """
    return _wrap(ops.trim_zeros(_to_tensor(filt), trim))


def row_stack(tup: Sequence[ArrayLikeSpec], *, dtype: DTypeSpec = None, casting: str = "same_kind") -> ndarray:
    """Stack arrays in sequence vertically (row wise).

    Args:
        tup: Sequence of arrays to stack.
        dtype: Optional output dtype.
        casting: Casting rule string.

    Returns:
        ArrayLikeSpec: Vertically stacked array.
    """
    _ = (dtype, casting)
    return vstack(tup)


__all__ = [
    "append",
    "array_split",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "block",
    "broadcast_arrays",
    "broadcast_shapes",
    "broadcast_to",
    "column_stack",
    "concat",
    "concatenate",
    "delete",
    "dsplit",
    "dstack",
    "expand_dims",
    "flip",
    "fliplr",
    "flipud",
    "hsplit",
    "hstack",
    "insert",
    "matrix_transpose",
    "moveaxis",
    "ndim",
    "pad",
    "permute_dims",
    "ravel",
    "repeat",
    "reshape",
    "resize",
    "roll",
    "rollaxis",
    "rot90",
    "row_stack",
    "shape",
    "size",
    "split",
    "squeeze",
    "stack",
    "swapaxes",
    "tile",
    "transpose",
    "trim_zeros",
    "unstack",
    "vsplit",
    "vstack",
]
