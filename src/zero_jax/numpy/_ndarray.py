"""Core ndarray implementation and tensor conversion helpers."""

from __future__ import annotations

import builtins
import typing
from collections.abc import Callable, Iterator, Sequence
from typing import Protocol, runtime_checkable

import ml_switcheroo_compiler as _ml_switcheroo_compiler
from ml_switcheroo_compiler import Tensor
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import TensorConfig as _TensorConfig
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_ir import AttributeValue

import zero_jax._compiler_proxy_ops as ops
from zero_jax._types import (
    ArrayLikeSpec,
    ArrayProtocol,
    AxisSpec,
    ComparableProtocol,
    ConfigValue,
    DTypeSpec,
    IndexSpec,
    PyTree,
    ScalarNumeric,
    ShapeDim,
    ToListProtocol,
    VariadicCallable,
)
from zero_jax._types import CompilerDType as _CompilerDTypeAlias
from zero_jax.numpy._pure_indexing import pure_getitem, pure_index_update
from zero_jax.numpy.tensor_utils import to_array as _to_array


@runtime_checkable
class _BackendItemProtocol(ComparableProtocol, Protocol):
    """Protocol for concrete backend buffers supporting positional ``item(*args)`` extraction."""

    def item(self, *args: int) -> ScalarNumeric:
        """Extract a Python scalar at ``*args``.

        Args:
            *args: Optional flat or multi-dimensional integer indices.

        Returns:
            ScalarNumeric: Extracted Python scalar.
        """
        ...


@runtime_checkable
class _BackendByteswapProtocol(ComparableProtocol, Protocol):
    """Protocol for concrete backend buffers supporting ``byteswap()``."""

    def byteswap(self) -> ArrayLikeSpec:
        """Return byte-swapped buffer.

        Returns:
            ArrayLikeSpec: Byte-swapped array buffer.
        """
        ...


@runtime_checkable
class _BackendViewProtocol(ComparableProtocol, Protocol):
    """Protocol for concrete backend buffers supporting ``view(dtype)``."""

    def view(self, dtype: DTypeSpec) -> ArrayLikeSpec:
        """Return reinterpreted buffer view.

        Args:
            dtype: Target dtype descriptor.

        Returns:
            ArrayLikeSpec: Viewed array buffer.
        """
        ...


def _unwrap_index_for_pure_ops(key: IndexSpec | ArrayLikeSpec) -> OpValue | PyTree:
    """Convert any ``ndarray`` components inside ``key`` to underlying compiler ``Tensor``s without host copies.

    Args:
        key: Raw index specification passed to ``__getitem__`` or ``.at[...]``.

    Returns:
        OpValue | PyTree: Index specification with ``ndarray`` components replaced by ``Tensor``.
    """
    _ = _CompilerDTypeAlias
    if isinstance(key, ndarray):
        return key._tensor
    if isinstance(key, tuple):
        return tuple(k._tensor if isinstance(k, ndarray) else k for k in key)
    return key


class _IndexUpdateRef:
    """Reference to an indexed slice of an ``ndarray`` supporting functional immutable updates."""

    def __init__(self, array_obj: ndarray, idx: IndexSpec) -> None:
        """Initialize ``_IndexUpdateRef``.

        Args:
            array_obj: Target ``ndarray`` to copy and update.
            idx: Index specification.
        """
        self._array = array_obj
        self._idx = idx

    def get(self) -> ndarray:
        """Return the sliced view at the specified index.

        Returns:
            ndarray: Indexed slice result.
        """
        return self._array[self._idx]

    def _run_update(self, values: ArrayLikeSpec, op_kind: str) -> ndarray:
        """Execute a pure compiler-op functional update on ``self._array``.

        Args:
            values: Incoming update values.
            op_kind: One of ``"set"``, ``"add"``, ``"mul"``, ``"div"``, ``"pow"``, ``"min"``, ``"max"``.

        Returns:
            ndarray: Updated ``ndarray``.
        """
        unwrapped_idx = _unwrap_index_for_pure_ops(self._idx)
        return ndarray(pure_index_update(self._array._tensor, unwrapped_idx, _to_tensor(values), op_kind))

    def set(self, values: ArrayLikeSpec) -> ndarray:
        """Return a new ``ndarray`` with elements at ``self._idx`` replaced by ``values``.

        Args:
            values: Replacement values.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self._run_update(values, "set")

    def add(self, values: ArrayLikeSpec) -> ndarray:
        """Return a new ``ndarray`` with ``values`` added at ``self._idx``.

        Args:
            values: Values to add.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self._run_update(values, "add")

    def multiply(self, values: ArrayLikeSpec) -> ndarray:
        """Return a new ``ndarray`` with elements at ``self._idx`` multiplied by ``values``.

        Args:
            values: Values to multiply by.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self._run_update(values, "mul")

    def divide(self, values: ArrayLikeSpec) -> ndarray:
        """Return a new ``ndarray`` with elements at ``self._idx`` divided by ``values``.

        Args:
            values: Divisor values.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self._run_update(values, "div")

    def power(self, values: ArrayLikeSpec) -> ndarray:
        """Return a new ``ndarray`` with elements at ``self._idx`` raised to ``values``.

        Args:
            values: Exponent values.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self._run_update(values, "pow")

    def min(self, values: ArrayLikeSpec) -> ndarray:
        """Return a new ``ndarray`` with elements at ``self._idx`` set to the minimum with ``values``.

        Args:
            values: Comparison values.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self._run_update(values, "min")

    def max(self, values: ArrayLikeSpec) -> ndarray:
        """Return a new ``ndarray`` with elements at ``self._idx`` set to the maximum with ``values``.

        Args:
            values: Comparison values.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self._run_update(values, "max")

    def apply(self, func: Callable[[ndarray], ArrayLikeSpec]) -> ndarray:
        """Return a new ``ndarray`` with ``func`` applied to the slice at ``self._idx``.

        Args:
            func: Function to apply to the indexed slice.

        Returns:
            ndarray: Updated copy of the array.
        """
        return self.set(func(self.get()))


class _IndexUpdateHelper:
    """Helper property object enabling ``arr.at[idx]`` syntax on ``ndarray``."""

    def __init__(self, array_obj: ndarray) -> None:
        """Initialize ``_IndexUpdateHelper``.

        Args:
            array_obj: Target ``ndarray``.
        """
        self._array = array_obj

    def __getitem__(self, idx: IndexSpec) -> _IndexUpdateRef:
        """Create an :class:`_IndexUpdateRef` for ``idx``.

        Args:
            idx: Index specification.

        Returns:
            _IndexUpdateRef: Index update reference.
        """
        return _IndexUpdateRef(self._array, idx)


class ndarray:
    """A multi-dimensional array object backed by an ml-switcheroo tensor.

    This class provides a NumPy-like interface for tensor operations, supporting
    standard arithmetic, comparison, and array-manipulation magic methods.
    """

    def __init__(self, tensor: Tensor, sharding: PyTree = None) -> None:
        """Initialize the object.

        Args:
            tensor: The underlying tensor data.
            sharding: Optional sharding specification attached to this array.
        """
        self._tensor: Tensor = tensor
        self._sharding: PyTree = sharding

    @property
    def sharding(self) -> PyTree:
        """Return the sharding specification associated with this array.

        Returns:
            PyTree: Active ``Sharding`` instance (defaults to ``SingleDeviceSharding``).
        """
        if self._sharding is None:
            from zero_jax.sharding import SingleDeviceSharding

            return SingleDeviceSharding(str(self._tensor.device))
        return self._sharding

    @property
    def at(self) -> _IndexUpdateHelper:
        """Return an :class:`_IndexUpdateHelper` for functional in-place updates (``arr.at[idx]``).

        Returns:
            _IndexUpdateHelper: Helper bound to this array.
        """
        return _IndexUpdateHelper(self)

    @property
    def size(self) -> int:
        """Return the total number of elements in the array.

        Returns:
            int: Product of all dimension sizes.
        """
        import math

        int_dims = [int(d) for d in self.shape if isinstance(d, int)]
        return int(math.prod(int_dims)) if int_dims else 1

    @property
    def T(self) -> ndarray:
        """Return the transposed array.

        Returns:
            ndarray: Transposed array.
        """
        from zero_jax.numpy._manipulation import transpose

        return _wrap(transpose(self))

    @property
    def mT(self) -> ndarray:
        """Return the matrix-transposed array (swapping the last two axes).

        Returns:
            ndarray: Matrix-transposed array.
        """
        from zero_jax.numpy._manipulation import swapaxes

        return _wrap(swapaxes(self, -2, -1))

    def item(self, *args: int) -> ScalarNumeric:
        """Copy an element of an array to a standard Python scalar and return it.

        Args:
            *args: Optional flat or multi-dimensional integer index.

        Returns:
            ScalarNumeric: Python scalar value.
        """
        if args:
            buf = self.to_backend_array()
            if isinstance(buf, _BackendItemProtocol):
                return buf.item(*args)
        return self._tensor.item()

    def tolist(self) -> PyTree:
        """Return the array as a (possibly nested) Python list.

        Returns:
            PyTree: Nested Python list or scalar.
        """
        buf = self.to_backend_array()
        if isinstance(buf, ToListProtocol):
            return buf.tolist()
        if isinstance(buf, (int, float, complex, builtins.bool)):
            return buf
        return self._tensor.item()

    def astype(
        self,
        dtype: DTypeSpec,
        copy: builtins.bool = False,
        device: ConfigValue = None,
    ) -> ndarray:
        """Copy of the array, cast to a specified type.

        Args:
            dtype: Target dtype.
            copy: Whether to force a copy.
            device: Optional target device.

        Returns:
            ndarray: Cast array.
        """
        from zero_jax.numpy._dtypes import astype

        return _wrap(astype(self, dtype, copy=copy, device=device))

    def reshape(
        self,
        *args: int | Sequence[int],
        order: str = "C",
        out_sharding: ConfigValue = None,
    ) -> ndarray:
        """Return an array containing the same data with a new shape.

        Args:
            *args: New shape specification (either a tuple/list or multiple int arguments).
            order: Memory layout order (``"C"`` or ``"F"``).
            out_sharding: Optional output sharding specification.

        Returns:
            ndarray: Reshaped array.
        """
        from zero_jax.numpy._manipulation import reshape

        _ = (order, out_sharding)
        newshape = tuple(int(d) for d in args[0]) if len(args) == 1 and isinstance(args[0], Sequence) else tuple(int(d) for d in args if isinstance(d, int))
        return _wrap(reshape(self, newshape))

    def transpose(self, *args: int | Sequence[int] | None) -> ndarray:
        """Return a view of the array with axes transposed.

        Args:
            *args: Optional permutation of axes.

        Returns:
            ndarray: Transposed array.
        """
        from zero_jax.numpy._manipulation import transpose

        if not args or args == (None,):
            return transpose(self, None)
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            return transpose(self, [int(a) for a in args[0]])
        return transpose(self, [int(a) for a in args if isinstance(a, int)])

    def ravel(
        self,
        order: str = "C",
        out_sharding: ConfigValue = None,
    ) -> ndarray:
        """Return a flattened 1-D array.

        Args:
            order: Memory layout order (``"C"`` or ``"F"``).
            out_sharding: Optional output sharding specification.

        Returns:
            ndarray: Flattened 1-D array.
        """
        from zero_jax.numpy._manipulation import ravel

        _ = out_sharding
        return ravel(self, order=order)

    def flatten(
        self,
        order: str = "C",
        out_sharding: ConfigValue = None,
    ) -> ndarray:
        """Return a copy of the array collapsed into one dimension.

        Args:
            order: Memory layout order (``"C"`` or ``"F"``).
            out_sharding: Optional output sharding specification.

        Returns:
            ndarray: Flattened 1-D array.
        """
        from zero_jax.numpy._manipulation import ravel

        _ = out_sharding
        return ravel(self, order=order)

    def squeeze(self, axis: AxisSpec = None) -> ndarray:
        """Remove axes of length one from ``self``.

        Args:
            axis: Optional axis or axes to squeeze.

        Returns:
            ndarray: Squeezed array.
        """
        from zero_jax.numpy._manipulation import squeeze

        return squeeze(self, axis=axis)

    def sum(
        self,
        axis: AxisSpec = None,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
        initial: ArrayLikeSpec = None,
        where: ArrayLikeSpec = None,
        promote_integers: builtins.bool = True,
    ) -> ndarray:
        """Return the sum of the array elements over the given axis.

        Args:
            axis: Axis or axes along which a sum is performed.
            dtype: Optional output dtype.
            out: Optional output array (unused).
            keepdims: Whether reduced axes are left in the result as dimensions with size one.
            initial: Optional starting value for the sum.
            where: Optional boolean mask of elements to include.
            promote_integers: Whether integer inputs are promoted to default integer width.

        Returns:
            ndarray: Summed array.
        """
        from zero_jax.numpy._dtypes import astype
        from zero_jax.numpy._math import add
        from zero_jax.numpy._reductions import sum

        _ = (out, promote_integers)
        res = sum(self, axis=axis, keepdims=keepdims, where=where)
        if initial is not None:
            res = add(res, initial)
        if dtype is not None:
            res = astype(res, dtype)
        return res

    def addressable_data(self, index: int) -> ndarray:
        """Return the addressable shard array at ``index``.

        Args:
            index: Shard index.

        Returns:
            ndarray: Addressable array shard.
        """
        _ = index
        return self

    def all(
        self,
        axis: AxisSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
        *,
        where: ArrayLikeSpec = None,
    ) -> ndarray:
        """Test whether all array elements along a given axis evaluate to True.

        Args:
            axis: Axis or axes along which a logical AND reduction is performed.
            out: Unused output parameter.
            keepdims: Whether reduced axes are retained with size 1.
            where: Optional boolean mask of elements to include.

        Returns:
            ndarray: Boolean result array.
        """
        from zero_jax.numpy._reductions import all

        _ = out
        arr = _wrap(ops.where(_to_tensor(where), self._tensor, _to_tensor(True))) if where is not None else self
        return all(arr, axis=axis, keepdims=keepdims)

    def any(
        self,
        axis: AxisSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
        *,
        where: ArrayLikeSpec = None,
    ) -> ndarray:
        """Test whether any array element along a given axis evaluates to True.

        Args:
            axis: Axis or axes along which a logical OR reduction is performed.
            out: Unused output parameter.
            keepdims: Whether reduced axes are retained with size 1.
            where: Optional boolean mask of elements to include.

        Returns:
            ndarray: Boolean result array.
        """
        from zero_jax.numpy._reductions import any

        _ = out
        arr = _wrap(ops.where(_to_tensor(where), self._tensor, _to_tensor(False))) if where is not None else self
        return any(arr, axis=axis, keepdims=keepdims)

    def argmax(
        self,
        axis: int | None = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool | None = None,
    ) -> ndarray:
        """Return indices of the maximum values along the given axis.

        Args:
            axis: Axis along which to operate.
            out: Unused output parameter.
            keepdims: Whether reduced axis is retained with size 1.

        Returns:
            ndarray: Array of indices.
        """
        from zero_jax.numpy._reductions import argmax

        _ = out
        return argmax(self, axis=axis, keepdims=builtins.bool(keepdims))

    def argmin(
        self,
        axis: int | None = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool | None = None,
    ) -> ndarray:
        """Return indices of the minimum values along the given axis.

        Args:
            axis: Axis along which to operate.
            out: Unused output parameter.
            keepdims: Whether reduced axis is retained with size 1.

        Returns:
            ndarray: Array of indices.
        """
        from zero_jax.numpy._reductions import argmin

        _ = out
        return argmin(self, axis=axis, keepdims=builtins.bool(keepdims))

    def argpartition(self, kth: int, axis: int = -1) -> ndarray:
        """Return indices that would partition this array along ``axis``.

        Args:
            kth: Element index to partition by.
            axis: Axis along which to sort.

        Returns:
            ndarray: Indices of partitioned array.
        """
        from zero_jax.numpy._indexing_set import argpartition

        return argpartition(self, kth=kth, axis=axis)

    def argsort(
        self,
        axis: int | None = -1,
        *,
        kind: str | None = None,
        order: str | None = None,
        stable: builtins.bool = True,
        descending: builtins.bool = False,
    ) -> ndarray:
        """Return the indices that would sort this array.

        Args:
            axis: Axis along which to sort.
            kind: Sorting algorithm (unused).
            order: Field order (unused).
            stable: Whether to preserve relative order of equal elements.
            descending: Whether to sort in descending order.

        Returns:
            ndarray: Array of sort indices.
        """
        from zero_jax.numpy._indexing_set import argsort
        from zero_jax.numpy._manipulation import flip, ravel

        _ = stable
        src = ravel(self) if axis is None else self
        eff_ax = 0 if axis is None else axis
        res = argsort(src, axis=eff_ax, kind=kind, order=order)
        if descending:
            return flip(res, axis=eff_ax)
        return res

    def byteswap(self) -> ndarray:
        """Swap the bytes of the array elements.

        Returns:
            ndarray: Byte-swapped array.
        """
        from zero_jax.numpy._creation import array

        buf = self.to_backend_array()
        if isinstance(buf, _BackendByteswapProtocol):
            return array(buf.byteswap(), dtype=self.dtype)
        return self

    def choose(
        self,
        choices: ArrayLikeSpec,
        out: ArrayLikeSpec = None,
        mode: str = "raise",
    ) -> ndarray:
        """Construct an array from an index array and a list of arrays to choose from.

        Args:
            choices: Sequence of choice arrays.
            out: Unused output array.
            mode: Out-of-bounds index handling mode.

        Returns:
            ndarray: Chosen array.
        """
        from zero_jax.numpy._indexing_set import choose

        choice_seq: Sequence[ArrayLikeSpec] = choices if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) else (choices,)
        return choose(self, choice_seq, out=out, mode=mode)

    def clip(
        self,
        min: ArrayLikeSpec = None,
        max: ArrayLikeSpec = None,
    ) -> ndarray:
        """Return an array whose values are limited to ``[min, max]``.

        Args:
            min: Minimum value.
            max: Maximum value.

        Returns:
            ndarray: Clipped array.
        """
        from zero_jax.numpy._math import clip

        return clip(self, a_min=min, a_max=max)

    def compress(
        self,
        condition: ArrayLikeSpec,
        axis: int | None = None,
        *,
        out: ArrayLikeSpec = None,
        size: int | None = None,
        fill_value: ArrayLikeSpec = 0,
    ) -> ndarray:
        """Return selected slices of this array along given axis.

        Args:
            condition: 1-D boolean array selecting entries.
            axis: Axis along which to take slices.
            out: Unused output array.
            size: Optional static output size.
            fill_value: Padding value when ``size`` is specified.

        Returns:
            ndarray: Compressed array.
        """
        from zero_jax.numpy._indexing_set import compress

        return compress(condition, self, axis=axis, size=size, fill_value=fill_value, out=out)

    def conj(self) -> ndarray:
        """Return the complex conjugate, element-wise.

        Returns:
            ndarray: Complex-conjugated array.
        """
        from zero_jax.numpy._math import conj

        return conj(self)

    def conjugate(self) -> ndarray:
        """Return the complex conjugate, element-wise.

        Returns:
            ndarray: Complex-conjugated array.
        """
        from zero_jax.numpy._math import conjugate

        return conjugate(self)

    def copy(self) -> ndarray:
        """Return a copy of the array.

        Returns:
            ndarray: Copied array.
        """
        from zero_jax.numpy._creation import copy

        return copy(self)

    def copy_to_host_async(self) -> None:
        """Request an asynchronous copy of the array to host memory."""

    def cumprod(
        self,
        axis: int | None = None,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
    ) -> ndarray:
        """Return the cumulative product of elements along a given axis.

        Args:
            axis: Axis along which the cumulative product is computed.
            dtype: Optional dtype of the returned array.
            out: Unused output parameter.

        Returns:
            ndarray: Cumulative product array.
        """
        from zero_jax.numpy._reductions import cumprod

        return cumprod(self, axis=axis, dtype=dtype, out=out)

    def cumsum(
        self,
        axis: int | None = None,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
    ) -> ndarray:
        """Return the cumulative sum of elements along a given axis.

        Args:
            axis: Axis along which the cumulative sum is computed.
            dtype: Optional dtype of the returned array.
            out: Unused output parameter.

        Returns:
            ndarray: Cumulative sum array.
        """
        from zero_jax.numpy._reductions import cumsum

        _ = out
        return cumsum(self, axis=axis, dtype=dtype)

    def diagonal(
        self,
        offset: int = 0,
        axis1: int = 0,
        axis2: int = 1,
    ) -> ndarray:
        """Return specified diagonals.

        Args:
            offset: Offset of the diagonal from the main diagonal.
            axis1: First axis of the 2-D sub-arrays.
            axis2: Second axis of the 2-D sub-arrays.

        Returns:
            ndarray: Array of diagonals.
        """
        from zero_jax.numpy._creation import diagonal

        return diagonal(self, offset=offset, axis1=axis1, axis2=axis2)

    def dot(
        self,
        b: ArrayLikeSpec,
        *,
        precision: ConfigValue = None,
        preferred_element_type: DTypeSpec = None,
    ) -> ndarray:
        """Compute the dot product of this array with ``b``.

        Args:
            b: Second operand.
            precision: Optional matmul precision.
            preferred_element_type: Optional accumulation/output dtype.

        Returns:
            ndarray: Dot product result.
        """
        from zero_jax.numpy._dtypes import astype
        from zero_jax.numpy._windows_poly import dot

        _ = precision
        res = dot(self, b)
        if preferred_element_type is not None:
            return astype(res, preferred_element_type)
        return res

    def nonzero(
        self,
        *,
        fill_value: ArrayLikeSpec = None,
        size: int | None = None,
    ) -> tuple[ndarray, ...]:
        """Return the indices of the elements that are non-zero.

        Args:
            fill_value: Optional padding value when ``size`` is specified.
            size: Optional static number of non-zero elements to return.

        Returns:
            tuple[ndarray, ...]: Tuple of index arrays for each dimension.
        """
        from zero_jax.numpy._indexing_set import nonzero

        return nonzero(self, size=size, fill_value=fill_value)

    def prod(
        self,
        axis: AxisSpec = None,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
        initial: ArrayLikeSpec = None,
        where: ArrayLikeSpec = None,
        promote_integers: builtins.bool = True,
    ) -> ndarray:
        """Return the product of the array elements over a given axis.

        Args:
            axis: Axis or axes along which a product is performed.
            dtype: Optional dtype of the returned array.
            out: Unused output parameter.
            keepdims: Whether reduced axes are retained with size 1.
            initial: Optional starting value for the product.
            where: Optional boolean mask of elements to include.
            promote_integers: Whether integer inputs are promoted.

        Returns:
            ndarray: Product array.
        """
        from zero_jax.numpy._math import multiply
        from zero_jax.numpy._reductions import prod

        _ = (out, promote_integers)
        arr = _wrap(ops.where(_to_tensor(where), self._tensor, _to_tensor(1))) if where is not None else self
        res = prod(arr, axis=axis, dtype=dtype, keepdims=keepdims)
        if initial is not None:
            res = multiply(res, initial)
        return res

    def ptp(
        self,
        axis: AxisSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
    ) -> ndarray:
        """Return the peak-to-peak (maximum - minimum) value along a given axis.

        Args:
            axis: Axis along which to find the peaks.
            out: Unused output parameter.
            keepdims: Whether reduced axes are retained with size 1.

        Returns:
            ndarray: Peak-to-peak array.
        """
        from zero_jax.numpy._reductions import ptp

        return ptp(self, axis=axis, out=out, keepdims=keepdims)

    def repeat(
        self,
        repeats: ArrayLikeSpec,
        axis: int | None = None,
        *,
        total_repeat_length: int | None = None,
        out_sharding: ConfigValue = None,
    ) -> ndarray:
        """Repeat elements of an array.

        Args:
            repeats: Number of repetitions for each element.
            axis: Axis along which to repeat values.
            total_repeat_length: Optional static total repeat length.
            out_sharding: Optional output sharding specification.

        Returns:
            ndarray: Repeated array.
        """
        from zero_jax.numpy._manipulation import repeat

        _ = (total_repeat_length, out_sharding)
        return repeat(self, repeats=repeats, axis=axis)

    def round(
        self,
        decimals: int = 0,
        out: ArrayLikeSpec = None,
    ) -> ndarray:
        """Round an array to the given number of decimals.

        Args:
            decimals: Number of decimal places to round to.
            out: Unused output parameter.

        Returns:
            ndarray: Rounded array.
        """
        from zero_jax.numpy._math import round

        _ = out
        return round(self, decimals=decimals)

    def searchsorted(
        self,
        v: ArrayLikeSpec,
        side: str = "left",
        sorter: ArrayLikeSpec = None,
        *,
        method: str = "scan",
    ) -> ndarray:
        """Find indices where elements should be inserted to maintain order.

        Args:
            v: Values to insert into ``self``.
            side: ``"left"`` or ``"right"``.
            sorter: Optional array of integer indices that sort ``self``.
            method: Search algorithm name.

        Returns:
            ndarray: Array of insertion points.
        """
        from zero_jax.numpy._indexing_set import searchsorted

        _ = method
        return searchsorted(self, v, side=side, sorter=sorter)

    def sort(
        self,
        axis: int | None = -1,
        *,
        kind: str | None = None,
        order: str | None = None,
        stable: builtins.bool = True,
        descending: builtins.bool = False,
    ) -> ndarray:
        """Return a sorted copy of an array.

        Args:
            axis: Axis along which to sort.
            kind: Sorting algorithm (unused).
            order: Field order (unused).
            stable: Whether to use a stable sort.
            descending: Whether to sort in descending order.

        Returns:
            ndarray: Sorted array.
        """
        from zero_jax.numpy._indexing_set import sort
        from zero_jax.numpy._manipulation import flip, ravel

        _ = stable
        src = ravel(self) if axis is None else self
        eff_ax = 0 if axis is None else axis
        res = sort(src, axis=eff_ax, kind=kind, order=order)
        if descending:
            return flip(res, axis=eff_ax)
        return res

    def std(
        self,
        axis: AxisSpec = None,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
        ddof: int = 0,
        keepdims: builtins.bool = False,
        *,
        where: ArrayLikeSpec = None,
        correction: int | float | None = None,
    ) -> ndarray:
        """Compute the standard deviation along the specified axis.

        Args:
            axis: Axis or axes along which the standard deviation is computed.
            dtype: Optional dtype to use in computing the standard deviation.
            out: Unused output parameter.
            ddof: Delta degrees of freedom.
            keepdims: Whether reduced axes are retained with size 1.
            where: Optional boolean mask of elements to include.
            correction: Degrees of freedom adjustment (overrides ``ddof`` if given).

        Returns:
            ndarray: Standard deviation array.
        """
        from zero_jax.numpy._math import sqrt

        return sqrt(
            self.var(
                axis=axis,
                dtype=dtype,
                out=out,
                ddof=ddof,
                keepdims=keepdims,
                where=where,
                correction=correction,
            )
        )

    def swapaxes(self, axis1: int, axis2: int) -> ndarray:
        """Return a view of the array with ``axis1`` and ``axis2`` interchanged.

        Args:
            axis1: First axis.
            axis2: Second axis.

        Returns:
            ndarray: Array with swapped axes.
        """
        from zero_jax.numpy._manipulation import swapaxes

        return swapaxes(self, axis1, axis2)

    def take(
        self,
        indices: ArrayLikeSpec,
        axis: int | None = None,
        out: ArrayLikeSpec = None,
        mode: str | None = None,
        unique_indices: builtins.bool = False,
        indices_are_sorted: builtins.bool = False,
        fill_value: ArrayLikeSpec = None,
        *,
        out_sharding: ConfigValue = None,
    ) -> ndarray:
        """Take elements from an array along an axis.

        Args:
            indices: Indices of the values to extract.
            axis: Axis over which to select values.
            out: Unused output parameter.
            mode: Out-of-bounds index handling mode.
            unique_indices: Whether indices are guaranteed unique.
            indices_are_sorted: Whether indices are sorted in ascending order.
            fill_value: Optional fill value for out-of-bounds indices.
            out_sharding: Optional output sharding specification.

        Returns:
            ndarray: Indexed sub-array.
        """
        from zero_jax.numpy._indexing_set import take

        _ = (out, unique_indices, indices_are_sorted, fill_value, out_sharding)
        return take(self, indices, axis=axis, mode=mode)

    def to_device(
        self,
        device: ConfigValue,
        stream: ConfigValue = None,
    ) -> ndarray:
        """Return a copy of the array transferred to ``device``.

        Args:
            device: Target device or sharding.
            stream: Optional device stream.

        Returns:
            ndarray: Array on ``device``.
        """
        _ = (device, stream)
        return self

    def trace(
        self,
        offset: int = 0,
        axis1: int = 0,
        axis2: int = 1,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
    ) -> ndarray:
        """Return the sum along diagonals of the array.

        Args:
            offset: Offset of the diagonal from the main diagonal.
            axis1: First axis of the 2-D sub-arrays.
            axis2: Second axis of the 2-D sub-arrays.
            dtype: Optional dtype of the returned array.
            out: Unused output parameter.

        Returns:
            ndarray: Sum along diagonals.
        """
        from zero_jax.numpy._windows_poly import trace

        return trace(self, offset=offset, axis1=axis1, axis2=axis2, dtype=dtype, out=out)

    def var(
        self,
        axis: AxisSpec = None,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
        ddof: int = 0,
        keepdims: builtins.bool = False,
        *,
        where: ArrayLikeSpec = None,
        correction: int | float | None = None,
    ) -> ndarray:
        """Compute the variance along the specified axis.

        Args:
            axis: Axis or axes along which the variance is computed.
            dtype: Optional dtype to use in computing the variance.
            out: Unused output parameter.
            ddof: Delta degrees of freedom.
            keepdims: Whether reduced axes are retained with size 1.
            where: Optional boolean mask of elements to include.
            correction: Degrees of freedom adjustment (overrides ``ddof`` if given).

        Returns:
            ndarray: Variance array.
        """
        from zero_jax.numpy._reductions import var

        _ = (out, where)
        eff_ddof = int(correction) if correction is not None else ddof
        return var(self, axis=axis, dtype=dtype, keepdims=keepdims, ddof=eff_ddof)

    def view(
        self,
        dtype: DTypeSpec = None,
        type: ConfigValue = None,
    ) -> ndarray:
        """Return a new view of the array with the same data.

        Args:
            dtype: Optional data-type descriptor of the returned view.
            type: Unused view container class parameter.

        Returns:
            ndarray: Array view.
        """
        from zero_jax.numpy._creation import array

        _ = type
        if dtype is not None:
            buf = self.to_backend_array()
            if isinstance(buf, _BackendViewProtocol):
                return array(buf.view(dtype))
            return self.astype(dtype)
        return self

    def mean(
        self,
        axis: AxisSpec = None,
        dtype: DTypeSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
        where: ArrayLikeSpec = None,
    ) -> ndarray:
        """Return the average of the array elements along given axis.

        Args:
            axis: Axis or axes along which the means are computed.
            dtype: Optional output dtype.
            out: Optional output array (unused).
            keepdims: Whether reduced axes are left in the result as dimensions with size one.
            where: Optional boolean mask of elements to include.

        Returns:
            ndarray: Mean array.
        """
        from zero_jax.numpy._dtypes import astype, float32
        from zero_jax.numpy._math import divide
        from zero_jax.numpy._reductions import mean, sum

        if where is not None:
            total = sum(self, axis=axis, keepdims=keepdims, where=where)
            cnt = sum(astype(where, float32), axis=axis, keepdims=keepdims)
            res = divide(total, cnt)
        else:
            res = mean(self, axis=axis, keepdims=keepdims)
        if dtype is not None:
            res = astype(res, dtype)
        return res

    def min(
        self,
        axis: AxisSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
        initial: ArrayLikeSpec = None,
        where: ArrayLikeSpec = None,
    ) -> ndarray:
        """Return the minimum along a given axis.

        Args:
            axis: Axis or axes along which to operate.
            out: Optional output array (unused).
            keepdims: Whether reduced axes are left in the result as dimensions with size one.
            initial: Optional maximum value of an output element.
            where: Optional boolean mask of elements to compare.

        Returns:
            ndarray: Minimum array.
        """
        t_x = self._tensor
        if where is not None:
            init_val = initial if initial is not None else float("inf")
            t_x = ops.where(_to_tensor(where), t_x, _to_tensor(init_val))
        res = ops.min(t_x, axis=axis, keepdims=keepdims)
        if initial is not None:
            res = ops.minimum(res, _to_tensor(initial))
        return _wrap(res)

    def max(
        self,
        axis: AxisSpec = None,
        out: ArrayLikeSpec = None,
        keepdims: builtins.bool = False,
        initial: ArrayLikeSpec = None,
        where: ArrayLikeSpec = None,
    ) -> ndarray:
        """Return the maximum along a given axis.

        Args:
            axis: Axis or axes along which to operate.
            out: Optional output array (unused).
            keepdims: Whether reduced axes are left in the result as dimensions with size one.
            initial: Optional minimum value of an output element.
            where: Optional boolean mask of elements to compare.

        Returns:
            ndarray: Maximum array.
        """
        from zero_jax.numpy._reductions import max

        return max(self, axis=axis, keepdims=keepdims, where=where, initial=initial)

    def __matmul__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform matrix multiplication with ``other``.

        Args:
            other: Right-hand matrix/vector operand.

        Returns:
            ndarray: Matrix product.
        """
        from zero_jax.numpy._windows_poly import matmul

        return matmul(self, other)

    def __rmatmul__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform reflected matrix multiplication with ``other``.

        Args:
            other: Left-hand matrix/vector operand.

        Returns:
            ndarray: Matrix product.
        """
        from zero_jax.numpy._windows_poly import matmul

        return matmul(other, self)

    @property
    def shape(self) -> tuple[ShapeDim, ...]:
        """Get the shape of the array preserving symbolic dimensions during AoT tracing.

        Returns:
            tuple[ShapeDim, ...]: The shape property of the underlying tensor.
        """
        return tuple(int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else d for d in self._tensor.shape)

    @property
    def concrete_shape(self) -> tuple[int, ...]:
        """Return the validated concrete integer shape tuple of this array.

        Validates that every dimension is a concrete Python ``int`` (excluding ``bool``,
        ``str``, ``SymInt``, and ``SymNode``) and raises ``TracerIntegerConversionError``
        when any dimension is symbolic.

        Returns:
            tuple[int, ...]: Validated concrete integer dimensions.

        Raises:
            TracerIntegerConversionError: If any dimension is symbolic or non-integer.
        """
        concrete_dims: list[int] = []
        for dim in self._tensor.shape:
            if not isinstance(dim, int) or isinstance(dim, builtins.bool):
                from ml_switcheroo_ir import Err

                from zero_jax._algebra.errors import TracerConcretizationFault, raise_jax_boundary

                return raise_jax_boundary(
                    Err(
                        TracerConcretizationFault(
                            conversion_kind="int",
                            detail=f"ndarray.concrete_shape encountered non-concrete dimension {dim!r} in shape {self._tensor.shape!r}",
                        )
                    )
                )
            concrete_dims.append(int(dim))
        return tuple(concrete_dims)

    def to_compiler_tensor(self) -> Tensor:
        """Return the underlying canonical ``ml_switcheroo_compiler.Tensor`` for this array.

        When an AoT trace is active and this array wraps an eager buffer, lifts the buffer
        into the active trace as a constant node cleanly.

        Returns:
            Tensor: Canonical compiler ``Tensor`` backing or representing this array.
        """
        return _to_tensor(self)

    @classmethod
    def from_compiler_tensor(cls, tensor: Tensor) -> ndarray:
        """Construct an ``ndarray`` directly from a canonical ``ml_switcheroo_compiler.Tensor``.

        Args:
            tensor: Compiler ``Tensor`` instance (concrete or ``ProxyTensor``-backed).

        Returns:
            ndarray: Wrapped ``zero_jax`` array sharing ``tensor`` without host copies.
        """
        return cls(tensor)

    def _extract_python_scalar(self) -> ScalarNumeric:
        """Extract a single Python numeric scalar from ``self.tolist()`` without real-only coercion.

        Returns:
            ScalarNumeric: Extracted ``bool``, ``int``, ``float``, or ``complex`` scalar.
        """
        cur: PyTree = self.tolist()
        while isinstance(cur, (list, tuple)) and cur:
            cur = cur[0]
        if isinstance(cur, (builtins.bool, int, float, complex)):
            return cur
        return float(self._tensor.item())

    def scalar_float(self) -> float:
        """Extract a concrete Python ``float`` from a scalar or single-element array.

        Returns:
            float: Extracted floating-point scalar (real part for complex dtypes).

        Raises:
            TracerArrayConversionError: If called on an abstract traced ``ProxyTensor`` array.
        """
        if isinstance(self._tensor.data, ProxyTensor):
            from ml_switcheroo_ir import Err

            from zero_jax._algebra.errors import TracerConcretizationFault, raise_jax_boundary

            return raise_jax_boundary(
                Err(
                    TracerConcretizationFault(
                        conversion_kind="array",
                        detail="Cannot extract concrete scalar_float() from a traced ndarray.",
                    )
                )
            )
        raw = self._extract_python_scalar()
        if isinstance(raw, complex):
            return float(raw.real)
        return float(raw)

    def scalar_int(self) -> int:
        """Extract a concrete Python ``int`` from a scalar or single-element array.

        Returns:
            int: Extracted integer scalar (truncated real part for float/complex dtypes).

        Raises:
            TracerIntegerConversionError: If called on an abstract traced ``ProxyTensor`` array.
        """
        if isinstance(self._tensor.data, ProxyTensor):
            from ml_switcheroo_ir import Err

            from zero_jax._algebra.errors import TracerConcretizationFault, raise_jax_boundary

            return raise_jax_boundary(
                Err(
                    TracerConcretizationFault(
                        conversion_kind="int",
                        detail="Cannot extract concrete scalar_int() from a traced ndarray.",
                    )
                )
            )
        raw = self._extract_python_scalar()
        if isinstance(raw, complex):
            return int(raw.real)
        return int(raw)

    @property
    def ndim(self) -> int:
        """Get the number of dimensions of the array.

        Returns:
            int: The number of dimensions.
        """
        return len(self.shape)

    @property
    def dtype(self) -> CompilerDType:
        """Get the dtype of the array.

        Returns:
            CompilerDType: The dtype property of the underlying tensor.
        """
        return self._tensor.dtype

    def to_backend_array(
        self,
        dtype: DTypeSpec = None,
        copy: builtins.bool | None = None,
    ) -> OpValue | ComparableProtocol:
        """Convert this array into the underlying backend/NumPy array.

        Args:
            dtype: Optional dtype to convert to.
            copy: Optional flag indicating whether a copy should be returned.

        Returns:
            OpValue: The converted backend array.
        """
        from zero_jax.numpy._dtypes import astype

        _ = copy
        if dtype is not None:
            return _to_tensor(astype(self, dtype)).to_backend_array()
        return self._tensor.to_backend_array()

    def to_numpy(self, dtype: DTypeSpec = None, copy: builtins.bool | None = None) -> OpValue | ComparableProtocol:
        """Convert this array into a NumPy/backend array.

        Args:
            dtype: Optional dtype to convert to.
            copy: Optional flag indicating whether a copy should be returned.

        Returns:
            OpValue | ComparableProtocol: The converted array.
        """
        return self.to_backend_array(dtype=dtype, copy=copy)

    def __array__(self, dtype: DTypeSpec = None, copy: builtins.bool | None = None) -> OpValue | ComparableProtocol:
        """Convert to a host array representation, optionally cast to ``dtype``.

        Args:
            dtype: Optional dtype to convert to.
            copy: Optional flag indicating whether a copy should be returned.

        Returns:
            OpValue | ComparableProtocol: The result of the array operation.
        """
        return self.to_backend_array(dtype=dtype, copy=copy)

    def block_until_ready(self) -> ndarray:
        """Blocks until the array's value is available, and returns the array.

        Returns:
            ndarray: The array itself.
        """
        return self

    def __repr__(self) -> str:
        """Perform the repr operation.

        Returns:
            str: The result of the repr operation.
        """
        inner_repr = repr(self.to_backend_array())
        inner_repr = inner_repr[6:-1] if inner_repr.startswith("array(") else inner_repr
        return f"Array({inner_repr}, dtype={self.dtype.name})"

    def __add__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the add operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the add operation.
        """
        from zero_jax.numpy._math import add

        return add(self, other)

    def __radd__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the radd operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the radd operation.
        """
        from zero_jax.numpy._math import add

        return add(other, self)

    def __sub__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform elementwise subtraction ``self - other``.

        Args:
            other (ArrayLikeSpec): The right-hand operand for subtraction.

        Returns:
            ndarray: The result of the subtraction operation.
        """
        from zero_jax.numpy._math import subtract

        return subtract(self, other)

    def __rsub__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform reflected elementwise subtraction ``other - self``.

        Args:
            other (ArrayLikeSpec): The left-hand operand for subtraction.

        Returns:
            ndarray: The result of the reflected subtraction operation.
        """
        from zero_jax.numpy._math import subtract

        return subtract(other, self)

    def __mul__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the mul operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the mul operation.
        """
        from zero_jax.numpy._math import multiply

        return multiply(self, other)

    def __rmul__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the rmul operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the rmul operation.
        """
        from zero_jax.numpy._math import multiply

        return multiply(other, self)

    def __pow__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the pow operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the pow operation.
        """
        from zero_jax.numpy._math import power

        return power(self, other)

    def __rpow__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the rpow operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the rpow operation.
        """
        from zero_jax.numpy._math import power

        return power(other, self)

    def __truediv__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the truediv operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the truediv operation.
        """
        from zero_jax.numpy._math import true_divide

        return true_divide(self, other)

    def __rtruediv__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the rtruediv operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the rtruediv operation.
        """
        from zero_jax.numpy._math import true_divide

        return true_divide(other, self)

    def __floordiv__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the floordiv operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the floordiv operation.
        """
        from zero_jax.numpy._math import floor_divide

        return floor_divide(self, other)

    def __rfloordiv__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the rfloordiv operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the rfloordiv operation.
        """
        from zero_jax.numpy._math import floor_divide

        return floor_divide(other, self)

    def __mod__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform elementwise modulo ``self % other``.

        Args:
            other: Right-hand divisor operand.

        Returns:
            ndarray: Elementwise remainder.
        """
        from zero_jax.numpy._math import mod

        return mod(self, other)

    def __rmod__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform reflected elementwise modulo ``other % self``.

        Args:
            other: Left-hand dividend operand.

        Returns:
            ndarray: Elementwise remainder.
        """
        from zero_jax.numpy._math import mod

        return mod(other, self)

    def __neg__(self) -> ndarray:
        """Perform elementwise negation ``-self``.

        Returns:
            ndarray: The result of the negation operation.
        """
        from zero_jax.numpy._math import negative

        return negative(self)

    def __lt__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the lt operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the lt operation.
        """
        return _wrap(ops.less(self._tensor, _to_tensor(other)))

    def __gt__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the gt operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the gt operation.
        """
        return _wrap(ops.greater(self._tensor, _to_tensor(other)))

    def __le__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the le operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the le operation.
        """
        return _wrap(ops.less_equal(self._tensor, _to_tensor(other)))

    def __ge__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the ge operation.

        Args:
            other (ArrayLikeSpec): The other operand for the operation.

        Returns:
            ndarray: The result of the ge operation.
        """
        return _wrap(ops.greater_equal(self._tensor, _to_tensor(other)))

    def __and__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform elementwise bitwise/logical AND ``self & other``.

        Args:
            other: Right-hand operand.

        Returns:
            ndarray: Elementwise AND result.
        """
        from zero_jax.numpy._math import bitwise_and, logical_and

        if self.dtype.name == "bool":
            return logical_and(self, other)
        return bitwise_and(self, other)

    def __or__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform elementwise bitwise/logical OR ``self | other``.

        Args:
            other: Right-hand operand.

        Returns:
            ndarray: Elementwise OR result.
        """
        from zero_jax.numpy._math import bitwise_or, logical_or

        if self.dtype.name == "bool":
            return logical_or(self, other)
        return bitwise_or(self, other)

    def __xor__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform elementwise bitwise/logical XOR ``self ^ other``.

        Args:
            other: Right-hand operand.

        Returns:
            ndarray: Elementwise XOR result.
        """
        from zero_jax.numpy._math import bitwise_xor, logical_xor

        if self.dtype.name == "bool":
            return logical_xor(self, other)
        return bitwise_xor(self, other)

    def __invert__(self) -> ndarray:
        """Perform elementwise bitwise/logical NOT ``~self``.

        Returns:
            ndarray: Elementwise NOT result.
        """
        from zero_jax.numpy._math import bitwise_not, logical_not

        if self.dtype.name == "bool":
            return logical_not(self)
        return bitwise_not(self)

    def __setitem__(self, key: IndexSpec, value: ArrayLikeSpec) -> None:
        """Disallow in-place mutation of ``ndarray`` instances.

        Args:
            key: Index specification.
            value: Replacement value.

        Raises:
            TypeError: Always raised because JAX arrays are immutable.
        """
        _ = (key, value)
        raise TypeError("JAX arrays are immutable; use arr.at[idx].set(val) instead.")

    def __getitem__(self, key: IndexSpec) -> ndarray:
        """Perform pure compiler-op indexing in both eager and AoT traced modes.

        Args:
            key: Index specification (``int``, ``slice``, ``Ellipsis``, ``None``, ``ndarray``, or tuple).

        Returns:
            ndarray: Indexed result array.
        """
        unwrapped_key = _unwrap_index_for_pure_ops(key)
        return ndarray(pure_getitem(self._tensor, unwrapped_key))

    def __eq__(self, other: ArrayLikeSpec) -> ndarray:
        """Perform the eq operation.

        Args:
            other: The other operand for the operation.

        Returns:
            ndarray: The result of the eq operation.
        """
        return _wrap(ops.equal(self._tensor, _to_tensor(other)))

    def __bool__(self) -> builtins.bool:
        """Perform the bool operation.

        Returns:
            bool: The result of the bool operation.
        """
        import math

        int_dims = [int(d) for d in self.shape if isinstance(d, int)]
        size = math.prod(int_dims) if int_dims else 1
        if size == 1:
            if isinstance(self._tensor.data, ProxyTensor):
                return True
            raw = self._tensor.data
            if isinstance(raw, (builtins.bool, int, float)):
                return builtins.bool(raw)
            return builtins.bool(self._tensor.item())
        raise ValueError("The truth value of an array with more than one element is ambiguous.")

    def __len__(self) -> int:
        """Perform the len operation.

        Returns:
            int: The result of the len operation.
        """
        return int(self.shape[0]) if self.shape and isinstance(self.shape[0], int) else 0

    def __iter__(self) -> Iterator[ndarray]:
        """Iterate over the leading axis via pure compiler-op indexing.

        Yields:
            ndarray: Slices ``self[i]`` along axis 0.
        """
        dim0 = int(self.shape[0]) if self.shape and isinstance(self.shape[0], int) else 0
        for i in range(dim0):
            yield self[i]


def _flatten_nested_scalars(val: PyTree) -> list[int | float]:
    """Flatten nested numeric Python sequences from ``tolist()`` into a 1-D list of numbers.

    Args:
        val: Nested sequence or scalar returned by ``tolist()``.

    Returns:
        list[int | float]: Flat 1-D list of ``int`` and ``float`` values.
    """
    out: list[int | float] = []
    stack: list[PyTree] = [val]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (list, tuple)):
            stack.extend(reversed(cur))
        elif isinstance(cur, float):
            out.append(float(cur))
        elif isinstance(cur, (int, builtins.bool)):
            out.append(int(cur))
    return out


def _to_tensor(x: ArrayLikeSpec | PyTree) -> Tensor:
    """Convert the input to an ml-switcheroo Tensor.

    Args:
        x: Argument x.

    Returns:
        Tensor: The result of the operation.
    """
    if isinstance(x, ndarray):
        x = x._tensor
    import uuid

    from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
    from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
    from ml_switcheroo_ir import LogicalNode

    if isinstance(x, _ml_switcheroo_compiler.Tensor):
        if _tracer.is_tracing and not isinstance(x.data, ProxyTensor):
            # lift eager tensor as constant (with ONNX Reshape when rank >= 2)
            out_id = str(uuid.uuid4())
            norm_shape = tuple(d if isinstance(d, int) else str(d) for d in x.shape)
            raw_buf = x.to_backend_array() if x.shape else None
            val_raw = raw_buf.tolist() if isinstance(raw_buf, ToListProtocol) else x.item()
            if len(x.shape) >= 2:
                flat_vals = _flatten_nested_scalars(val_raw)
                flat_id = str(uuid.uuid4())
                shape_ints = [d if isinstance(d, int) else 1 for d in x.shape]
                _tracer.add_node(
                    LogicalNode(
                        id=flat_id,
                        op_type="Constant",
                        attributes={"value": flat_vals},
                        shape_metadata=(len(flat_vals),),
                    )
                )
                _tracer.add_node(
                    LogicalNode(
                        id=out_id,
                        op_type="Reshape",
                        inputs=[flat_id],
                        attributes={"shape": shape_ints},
                        shape_metadata=norm_shape,
                    )
                )
            else:
                attr_val: AttributeValue = val_raw if isinstance(val_raw, (int, float, str, bytes, builtins.bool)) or val_raw is None else str(val_raw)
                if isinstance(val_raw, list) and all(isinstance(v, (int, float, builtins.bool)) for v in val_raw):
                    attr_val = [float(v) if isinstance(v, float) else int(v) for v in val_raw if isinstance(v, (int, float, builtins.bool))]
                _tracer.add_node(
                    LogicalNode(
                        id=out_id,
                        op_type="Constant",
                        attributes={"value": attr_val},
                        shape_metadata=norm_shape,
                    )
                )
            pt = ProxyTensor(id=out_id, shape=x.shape, dtype=x.dtype.value)
            return _ml_switcheroo_compiler.Tensor(
                data=pt,
                config=_TensorConfig(shape=x.shape, dtype=x.dtype, device=x.device),
            )
        return x
    if isinstance(x, ProxyTensor):
        parsed_dtype = CompilerDType(x.dtype) if x.dtype in {m.value for m in CompilerDType} else config.default_float_dtype
        return _ml_switcheroo_compiler.Tensor(
            data=x,
            config=_TensorConfig(
                shape=x.shape,
                dtype=parsed_dtype,
                device=config.default_device,
            ),
        )

    with _ml_switcheroo_compiler.core.EagerMode():
        arr = _to_array(x)
    return _to_tensor(arr)


@typing.overload
def _wrap(t: tuple[Tensor, Tensor]) -> tuple[ndarray, ndarray]:
    """Wrap a 2-tuple of compiler Tensors into a 2-tuple of ndarrays.

    Args:
        t: Pair of compiler Tensors.

    Returns:
        tuple[ndarray, ndarray]: Pair of wrapped ndarrays.
    """


@typing.overload
def _wrap(t: tuple[Tensor, Tensor, Tensor]) -> tuple[ndarray, ndarray, ndarray]:
    """Wrap a 3-tuple of compiler Tensors into a 3-tuple of ndarrays.

    Args:
        t: Triple of compiler Tensors.

    Returns:
        tuple[ndarray, ndarray, ndarray]: Triple of wrapped ndarrays.
    """


@typing.overload
def _wrap(t: tuple[Tensor, Tensor, Tensor, Tensor]) -> tuple[ndarray, ndarray, ndarray, ndarray]:
    """Wrap a 4-tuple of compiler Tensors into a 4-tuple of ndarrays.

    Args:
        t: Quadruple of compiler Tensors.

    Returns:
        tuple[ndarray, ndarray, ndarray, ndarray]: Quadruple of wrapped ndarrays.
    """


@typing.overload
def _wrap(t: tuple[Tensor, ...]) -> tuple[ndarray, ...]:
    """Wrap a variable-length tuple of compiler Tensors into a tuple of ndarrays.

    Args:
        t: Tuple of compiler Tensors.

    Returns:
        tuple[ndarray, ...]: Tuple of wrapped ndarrays.
    """


@typing.overload
def _wrap(t: list[Tensor]) -> list[ndarray]:
    """Wrap a list of compiler Tensors into a list of ndarrays.

    Args:
        t: List of compiler Tensors.

    Returns:
        list[ndarray]: List of wrapped ndarrays.
    """


@typing.overload
def _wrap(t: Tensor | ndarray | ScalarNumeric | ArrayProtocol) -> ndarray:
    """Wrap a single compiler Tensor, ArrayProtocol, or scalar into an ndarray.

    Args:
        t: Compiler Tensor, ArrayProtocol, or scalar value.

    Returns:
        ndarray: Wrapped ndarray.
    """


def _wrap(
    t: Tensor | ndarray | ArrayProtocol | ScalarNumeric | ArrayLikeSpec | OpValue | tuple[Tensor, ...] | list[Tensor],
) -> ndarray | tuple[ndarray, ...] | list[ndarray]:
    """Wrap an ml-switcheroo Tensor (or tuple/list of Tensors) into ``ndarray`` instance(s).

    Args:
        t: Compiler Tensor, scalar, ArrayProtocol, or tuple/list of Tensors.

    Returns:
        ndarray | tuple[ndarray, ...] | list[ndarray]: Wrapped ndarray(s).
    """
    if isinstance(t, ndarray):
        return t
    if isinstance(t, Tensor):
        return ndarray(t)
    if isinstance(t, tuple):
        return tuple(ndarray(_to_tensor(x)) for x in t)
    if isinstance(t, list):
        return [ndarray(_to_tensor(x)) for x in t]
    return ndarray(_to_tensor(t if isinstance(t, (int, float, complex, builtins.bool, ArrayProtocol)) else 0.0))


def _ensure_tensor(x: ArrayLikeSpec | PyTree) -> Tensor:
    """Convert an array-like input into a compiler ``Tensor``.

    Args:
        x: Input array-like value.

    Returns:
        Tensor: Compiler tensor representation.
    """
    return _to_tensor(x)


__all__ = [
    "_IndexUpdateHelper",
    "_IndexUpdateRef",
    "_ensure_tensor",
    "_to_tensor",
    "_wrap",
    "ndarray",
]
