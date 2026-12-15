"""Tensor conversion utilities for zero_jax.numpy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import ml_switcheroo_compiler.ops as compiler_ops
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, TensorOperand
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

from zero_jax._types import (
    ArrayLikeSpec,
    ComparableProtocol,
    CustomVariableProtocol,
    PyTree,
    ToListProtocol,
)


@runtime_checkable
class _TensorCarrierProtocol(ComparableProtocol, Protocol):
    """Structural protocol for frontend array wrappers holding a compiler ``Tensor``."""

    _tensor: Tensor


@runtime_checkable
class _NativeArrayProtocol(ComparableProtocol, Protocol):
    """Structural protocol for native backend buffers implementing ``__array__``."""

    def __array__(self) -> TensorOperand:
        """Return underlying array buffer.

        Returns:
            TensorOperand: Native array buffer.
        """
        ...


def _resolve_proxy_dtype(dtype_name: str) -> DType:
    """Resolve a ``ProxyTensor`` dtype string into a canonical compiler ``DType``.

    Args:
        dtype_name: Lowercase or enum-formatted dtype string on a ``ProxyTensor``.

    Returns:
        DType: Matching compiler ``DType`` (defaulting to ``DType.Float32``).
    """
    cleaned = dtype_name.strip().lower().removeprefix("dtype.")
    for member in DType:
        if member.value == cleaned:
            return member
    return DType.Float32


def _tree_to_op_value(val: PyTree) -> OpValue:
    """Recursively coerce nested Python lists/tuples/scalars into a compiler ``OpValue``.

    Args:
        val: Nested list, tuple, or scalar leaf.

    Returns:
        OpValue: Coerced ``OpValue`` ready for ``compiler_ops.array``.
    """
    if isinstance(val, (Tensor, int, float, bool, complex, str, bytes)) or val is None:
        return val
    if isinstance(val, _TensorCarrierProtocol):
        return val._tensor
    if isinstance(val, ProxyTensor):
        dt = _resolve_proxy_dtype(val.dtype)
        return Tensor(data=val, config=TensorConfig(shape=val.shape, dtype=dt, device=None))
    if isinstance(val, ToListProtocol):
        return _tree_to_op_value(val.tolist())
    if isinstance(val, Sequence):
        return [_tree_to_op_value(item) for item in val]
    raise TypeError(f"Cannot convert {type(val).__name__} to Tensor.")


def to_array(x: ArrayLikeSpec | PyTree) -> Tensor:
    """Convert an array-like input to an ``ml-switcheroo-compiler`` ``Tensor`` without unnecessary host copies.

    Args:
        x: Input array-like value, compiler ``Tensor``, ``ProxyTensor``, or frontend array wrapper.

    Returns:
        Tensor: The converted compiler tensor.
    """
    cur: PyTree = x
    while isinstance(cur, CustomVariableProtocol):
        cur = cur.value
    if isinstance(cur, Tensor):
        return cur
    if isinstance(cur, _TensorCarrierProtocol):
        return cur._tensor
    if isinstance(cur, ProxyTensor):
        dt = _resolve_proxy_dtype(cur.dtype)
        return Tensor(data=cur, config=TensorConfig(shape=cur.shape, dtype=dt, device=None))
    if isinstance(cur, _NativeArrayProtocol):
        return compiler_ops.array(cur.__array__())
    if isinstance(cur, ToListProtocol):
        return compiler_ops.array(_tree_to_op_value(cur.tolist()))
    return compiler_ops.array(_tree_to_op_value(cur))


__all__ = ["to_array"]
