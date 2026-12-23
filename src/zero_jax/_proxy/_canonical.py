"""Canonical eager-IR and AoT-ONNX operation dispatch helpers for zero-jax."""

from __future__ import annotations

import builtins
import math
from collections.abc import Mapping, Sequence

import ml_switcheroo_compiler.ops as _original_ops
import ml_switcheroo_compiler.ops.creation as _original_creation
from ml_switcheroo_compiler.core.config import config as _core_config
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, ShapeDim, is_traced_data
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, ensure_tensor
from ml_switcheroo_compiler.ir import SymInt, SymNode
from ml_switcheroo_compiler.ir.shape_system import matmul_shape
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

from zero_jax._types import ArrayLikeSpec, DTypeSpec, NamedProtocol, RealScalar, TensorOrScalar

_DTYPE_TO_ONNX_ELEM_CODE: dict[DType, int] = {
    DType.Float32: 1,
    DType.UInt8: 2,
    DType.Int8: 3,
    DType.UInt16: 4,
    DType.Int16: 5,
    DType.Int32: 6,
    DType.Int64: 7,
    DType.Bool: 9,
    DType.Float16: 10,
    DType.Float64: 11,
    DType.UInt32: 12,
    DType.UInt64: 13,
    DType.Complex64: 14,
    DType.Complex128: 15,
    DType.BFloat16: 16,
}


def is_traced_call(*operands: TensorOrScalar | ProxyTensor) -> bool:
    """Return ``True`` when symbolic AoT tracing is active or any operand wraps a ``ProxyTensor``.

    Args:
        *operands: Candidate tensor, proxy, or scalar operands.

    Returns:
        bool: ``True`` when symbolic IR node emission should be used instead of eager evaluation.
    """
    if (not _core_config.eager_mode) or _tracer.is_tracing:
        return True
    for op in operands:
        if isinstance(op, ProxyTensor) or is_traced_data(op):
            return True
        if isinstance(op, Tensor) and (isinstance(op.data, ProxyTensor) or is_traced_data(op.data)):
            return True
    return False


def _operand_shape(op: TensorOrScalar | ProxyTensor) -> tuple[ShapeDim, ...]:
    """Extract the shape tuple of a tensor, proxy, or scalar operand preserving symbolic dimensions.

    Args:
        op: Input tensor, ``ProxyTensor``, or scalar value.

    Returns:
        tuple[ShapeDim, ...]: Extracted shape tuple (``()`` for scalars).
    """
    if isinstance(op, Tensor):
        return tuple(op.shape)
    if isinstance(op, ProxyTensor):
        return tuple(op.shape)
    return ()


def _operand_dtype(op: TensorOrScalar | ProxyTensor, default: DType = DType.Float32) -> DType:
    """Extract the compiler ``DType`` of a tensor, proxy, or Python scalar operand.

    Args:
        op: Input tensor, ``ProxyTensor``, or scalar value.
        default: Fallback ``DType`` when ``op`` does not carry an explicit dtype.

    Returns:
        DType: Resolved compiler ``DType``.
    """
    if isinstance(op, Tensor):
        return op.dtype
    if isinstance(op, ProxyTensor):
        cleaned = op.dtype.strip().lower().removeprefix("dtype.")
        for member in DType:
            if member.value == cleaned:
                return member
        return default
    if isinstance(op, bool):
        return DType.Bool
    if isinstance(op, int):
        return DType.Int32
    return default


def _broadcast_symbolic_shapes(lhs: Sequence[ShapeDim], rhs: Sequence[ShapeDim]) -> tuple[ShapeDim, ...]:
    """Compute the NumPy-broadcasted output shape across concrete and symbolic dimension tokens.

    Args:
        lhs: Left-hand shape sequence.
        rhs: Right-hand shape sequence.

    Returns:
        tuple[ShapeDim, ...]: Broadcasted shape tuple.

    Raises:
        ValueError: If two concrete non-unit dimensions disagree.
    """
    rank = builtins.max(len(lhs), len(rhs))
    pad_l: list[ShapeDim] = [*([1] * (rank - len(lhs))), *lhs]
    pad_r: list[ShapeDim] = [*([1] * (rank - len(rhs))), *rhs]
    out: list[ShapeDim] = []
    for dl, dr in zip(pad_l, pad_r):
        if dl == dr or dr == 1:
            out.append(dl)
        elif dl == 1:
            out.append(dr)
        elif isinstance(dl, int) and not isinstance(dl, bool) and isinstance(dr, int) and not isinstance(dr, bool):
            raise ValueError(f"Incompatible shapes for broadcast: {tuple(lhs)} vs {tuple(rhs)}")
        else:
            out.append(dl)
    return tuple(out)


def emit_canonical_node(
    op_type: str,
    operands: Sequence[TensorOrScalar],
    attrs: Mapping[str, OpValue],
    out_shape: Sequence[ShapeDim],
    out_dtype: DType,
    device: Device | str | None = None,
) -> Tensor:
    """Emit a canonical ``LogicalNode`` and wrap its ``ProxyTensor`` in a ``Tensor``.

    Args:
        op_type: Canonical ONNX or grounded compiler operation name.
        operands: Positional input operands (tensors, proxies, or constants).
        attrs: Node attribute dictionary.
        out_shape: Exact inferred output shape preserving symbolic tokens.
        out_dtype: Output compiler ``DType``.
        device: Optional output device descriptor.

    Returns:
        Tensor: Symbolic ``ProxyTensor``-backed ``Tensor``.
    """
    input_ids, _, first_tensor = TracingNodeBuilder.extract_proxy_inputs(list(operands))
    flat_ids = [oid if isinstance(oid, str) else str(oid[0]) for oid in input_ids]
    norm_shape: tuple[ShapeDim, ...] = tuple(d if isinstance(d, (int, str, SymInt, SymNode)) and not isinstance(d, bool) else str(d) for d in out_shape)
    out_id = TracingNodeBuilder.create_tracing_logical_node(op_type, flat_ids, attrs, norm_shape)
    dev = device if device is not None else (first_tensor.device if first_tensor is not None else None)
    proxy = ProxyTensor(id=out_id, shape=norm_shape, dtype=out_dtype.value)
    return Tensor(data=proxy, config=TensorConfig(shape=norm_shape, dtype=out_dtype, device=dev))


def _resolve_binary_dtype(lhs: TensorOrScalar, rhs: TensorOrScalar) -> DType:
    """Resolve output ``DType`` for a binary arithmetic operation, preferring floating-point operands.

    Args:
        lhs: Left-hand operand.
        rhs: Right-hand operand.

    Returns:
        DType: Promoted output ``DType``.
    """
    if isinstance(lhs, Tensor):
        dt_l = lhs.dtype
        if "float" in dt_l.value or "complex" in dt_l.value or not isinstance(rhs, (Tensor, float)):
            return dt_l
    if isinstance(rhs, Tensor):
        return rhs.dtype
    if isinstance(lhs, float) or isinstance(rhs, float):
        return _core_config.default_float_dtype
    return _operand_dtype(lhs)


def c_add(lhs: TensorOrScalar, rhs: TensorOrScalar) -> Tensor:
    """Compute elementwise addition ``lhs + rhs`` via canonical ``Add``.

    Args:
        lhs: Left-hand operand.
        rhs: Right-hand operand.

    Returns:
        Tensor: Sum tensor.
    """
    if not is_traced_call(lhs, rhs):
        return ensure_tensor(_original_ops.add(lhs, rhs))
    out_shape = _broadcast_symbolic_shapes(_operand_shape(lhs), _operand_shape(rhs))
    return emit_canonical_node("Add", [lhs, rhs], {}, out_shape, _resolve_binary_dtype(lhs, rhs))


def c_sub(lhs: TensorOrScalar, rhs: TensorOrScalar) -> Tensor:
    """Compute elementwise subtraction ``lhs - rhs`` via canonical ``Sub``.

    Args:
        lhs: Left-hand operand.
        rhs: Right-hand operand.

    Returns:
        Tensor: Difference tensor.
    """
    if not is_traced_call(lhs, rhs):
        return ensure_tensor(_original_ops.subtract(lhs, rhs))
    out_shape = _broadcast_symbolic_shapes(_operand_shape(lhs), _operand_shape(rhs))
    return emit_canonical_node("Sub", [lhs, rhs], {}, out_shape, _resolve_binary_dtype(lhs, rhs))


def c_mul(lhs: TensorOrScalar, rhs: TensorOrScalar) -> Tensor:
    """Compute elementwise multiplication ``lhs * rhs`` via canonical ``Mul``.

    Args:
        lhs: Left-hand operand.
        rhs: Right-hand operand.

    Returns:
        Tensor: Product tensor.
    """
    if not is_traced_call(lhs, rhs):
        return ensure_tensor(_original_ops.multiply(lhs, rhs))
    out_shape = _broadcast_symbolic_shapes(_operand_shape(lhs), _operand_shape(rhs))
    return emit_canonical_node("Mul", [lhs, rhs], {}, out_shape, _resolve_binary_dtype(lhs, rhs))


def c_div(lhs: TensorOrScalar, rhs: TensorOrScalar) -> Tensor:
    """Compute elementwise true division ``lhs / rhs`` via canonical ``Div``.

    Args:
        lhs: Dividend operand.
        rhs: Divisor operand.

    Returns:
        Tensor: Quotient tensor.
    """
    if not is_traced_call(lhs, rhs):
        return ensure_tensor(_original_ops.divide(lhs, rhs))
    out_shape = _broadcast_symbolic_shapes(_operand_shape(lhs), _operand_shape(rhs))
    dt = _resolve_binary_dtype(lhs, rhs)
    out_dt = dt if ("float" in dt.value or "complex" in dt.value) else _core_config.default_float_dtype
    return emit_canonical_node("Div", [lhs, rhs], {}, out_shape, out_dt)


def c_pow(lhs: TensorOrScalar, rhs: TensorOrScalar) -> Tensor:
    """Compute elementwise exponentiation ``lhs ** rhs`` via canonical ``Pow``.

    Args:
        lhs: Base operand.
        rhs: Exponent operand.

    Returns:
        Tensor: Power tensor.
    """
    if not is_traced_call(lhs, rhs):
        return ensure_tensor(_original_ops.power(lhs, rhs))
    out_shape = _broadcast_symbolic_shapes(_operand_shape(lhs), _operand_shape(rhs))
    return emit_canonical_node("Pow", [lhs, rhs], {}, out_shape, _resolve_binary_dtype(lhs, rhs))


def c_neg(x: TensorOrScalar) -> Tensor:
    """Compute elementwise negation ``-x`` via canonical ``Neg``.

    Args:
        x: Input operand.

    Returns:
        Tensor: Negated tensor.
    """
    if not is_traced_call(x):
        return ensure_tensor(_original_ops.negative(x))
    return emit_canonical_node("Neg", [x], {}, _operand_shape(x), _operand_dtype(x))


def c_where(condition: TensorOrScalar, x: TensorOrScalar, y: TensorOrScalar) -> Tensor:
    """Select elements from ``x`` or ``y`` based on boolean ``condition`` via canonical ``Where``.

    Args:
        condition: Boolean condition operand.
        x: Values chosen where ``condition`` is true.
        y: Values chosen where ``condition`` is false.

    Returns:
        Tensor: Selected tensor.
    """
    if not is_traced_call(condition, x, y):
        res = EagerEvaluator.evaluate("Where", condition, x, y)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    xy_shape = _broadcast_symbolic_shapes(_operand_shape(x), _operand_shape(y))
    out_shape = _broadcast_symbolic_shapes(_operand_shape(condition), xy_shape)
    return emit_canonical_node("Where", [condition, x, y], {}, out_shape, _resolve_binary_dtype(x, y))


def c_matmul(lhs: Tensor, rhs: Tensor) -> Tensor:
    """Compute matrix multiplication ``lhs @ rhs`` via canonical ``MatMul``.

    Args:
        lhs: Left-hand matrix/tensor operand.
        rhs: Right-hand matrix/tensor operand.

    Returns:
        Tensor: Matrix product tensor.
    """
    if not is_traced_call(lhs, rhs):
        res = _original_ops.matmul(lhs, rhs)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    out_shape = matmul_shape(lhs.shape, rhs.shape)
    return emit_canonical_node("MatMul", [lhs, rhs], {}, out_shape, _resolve_binary_dtype(lhs, rhs))


def c_transpose(x: Tensor, axes: Sequence[int] | None = None) -> Tensor:
    """Permute dimensions of ``x`` via canonical ``Transpose`` with ``perm`` attribute.

    Args:
        x: Input tensor.
        axes: Optional axis permutation (defaults to reversing all dimensions).

    Returns:
        Tensor: Permuted tensor.
    """
    rank = len(x.shape)
    perm = list(reversed(range(rank))) if axes is None else [int(a) if int(a) >= 0 else rank + int(a) for a in axes]
    if not is_traced_call(x):
        res = EagerEvaluator.evaluate("Transpose", x, axes=tuple(perm))
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    out_shape = tuple(x.shape[p] for p in perm)
    return emit_canonical_node("Transpose", [x], {"perm": perm}, out_shape, x.dtype)


def c_moveaxis(x: Tensor, source: int | Sequence[int], destination: int | Sequence[int]) -> Tensor:
    """Move axes of ``x`` to new positions via canonical ``Transpose``.

    Args:
        x: Input tensor.
        source: Original axis or sequence of axes.
        destination: Destination axis or sequence of axes.

    Returns:
        Tensor: Tensor with moved axes.
    """
    rank = len(x.shape)
    src_list = [source] if isinstance(source, int) else [int(s) for s in source]
    dst_list = [destination] if isinstance(destination, int) else [int(d) for d in destination]
    norm_src = [s if s >= 0 else rank + s for s in src_list]
    norm_dst = [d if d >= 0 else rank + d for d in dst_list]
    order = [ax for ax in range(rank) if ax not in norm_src]
    for dst_ax, src_ax in sorted(zip(norm_dst, norm_src)):
        order.insert(dst_ax, src_ax)
    return c_transpose(x, order)


def c_swapaxes(x: Tensor, axis1: int, axis2: int) -> Tensor:
    """Interchange two axes of ``x`` via canonical ``Transpose``.

    Args:
        x: Input tensor.
        axis1: First axis.
        axis2: Second axis.

    Returns:
        Tensor: Tensor with swapped axes.
    """
    rank = len(x.shape)
    a1 = axis1 if axis1 >= 0 else rank + axis1
    a2 = axis2 if axis2 >= 0 else rank + axis2
    perm = list(range(rank))
    perm[a1], perm[a2] = perm[a2], perm[a1]
    return c_transpose(x, perm)


def _resolve_target_shape(in_shape: Sequence[ShapeDim], requested: int | Sequence[ShapeDim]) -> tuple[ShapeDim, ...]:
    """Resolve ``-1`` inferred dimension in ``requested`` when input dimensions are concrete.

    Args:
        in_shape: Input tensor shape.
        requested: Target shape integer or sequence.

    Returns:
        tuple[ShapeDim, ...]: Resolved target shape tuple.
    """
    req_list: list[ShapeDim] = [requested] if isinstance(requested, int) else list(requested)
    if -1 not in req_list:
        return tuple(req_list)
    if builtins.all(isinstance(d, int) and not isinstance(d, bool) for d in in_shape):
        total = math.prod(int(d) for d in in_shape if isinstance(d, int))
        known = 1
        for d in req_list:
            if isinstance(d, int) and d != -1:
                known *= d
        inferred = total // builtins.max(known, 1)
        return tuple(inferred if d == -1 else d for d in req_list)
    return tuple(req_list)


def c_reshape(
    x: Tensor,
    shape: int | Sequence[ShapeDim] | None = None,
    newshape: int | Sequence[ShapeDim] | None = None,
    order: str = "C",
) -> Tensor:
    """Reshape ``x`` to ``shape`` (or ``newshape``) via canonical ``Reshape``.

    Args:
        x: Input tensor.
        shape: Positional target shape specification.
        newshape: Keyword alias for ``shape`` used by NumPy/JAX callers.
        order: Memory order hint (``"C"``, ``"F"``, ``"A"``; ``"C"`` canonicalized).

    Returns:
        Tensor: Reshaped tensor.
    """
    _ = order
    req: int | Sequence[ShapeDim]
    if shape is not None:
        req = shape
    elif newshape is not None:
        req = newshape
    else:
        req = ()
    target = _resolve_target_shape(x.shape, req)
    if not is_traced_call(x):
        concrete_target = tuple(int(d) for d in target if isinstance(d, int))
        res = EagerEvaluator.evaluate("Reshape", x, concrete_target)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    attr_shape = [int(d) if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in target]
    return emit_canonical_node("Reshape", [x], {"shape": attr_shape}, target, x.dtype)


def c_expand_dims(x: Tensor, axis: int | Sequence[int]) -> Tensor:
    """Insert singleton dimension(s) into ``x`` via canonical ``Unsqueeze``.

    Args:
        x: Input tensor.
        axis: Axis or sequence of axes at which to insert new dimensions.

    Returns:
        Tensor: Expanded tensor.
    """
    axes_raw = [axis] if isinstance(axis, int) else [int(a) for a in axis]
    out_ndim = len(x.shape) + len(axes_raw)
    norm_axes = sorted(a if a >= 0 else out_ndim + a for a in axes_raw)
    if not is_traced_call(x):
        cur = x
        for ax in norm_axes:
            step = _original_ops.expand_dims(cur, axis=ax)
            cur = step if isinstance(step, Tensor) else _original_ops.array(step)
        return cur
    out_shape: list[ShapeDim] = list(x.shape)
    for ax in norm_axes:
        out_shape.insert(ax, 1)
    return emit_canonical_node("Unsqueeze", [x], {"axes": norm_axes}, out_shape, x.dtype)


def c_squeeze(
    x: Tensor,
    axis: int | Sequence[int] | None = None,
    dims: int | Sequence[int] | None = None,
) -> Tensor:
    """Remove singleton dimensions from ``x`` via canonical ``Squeeze``.

    Args:
        x: Input tensor.
        axis: Optional axis or sequence of axes to squeeze.
        dims: Optional alias for ``axis`` used by legacy callers.

    Returns:
        Tensor: Squeezed tensor.
    """
    eff_axis = dims if axis is None else axis
    rank = len(x.shape)
    if eff_axis is None:
        norm_axes = [idx for idx, d in enumerate(x.shape) if d == 1]
    elif isinstance(eff_axis, int):
        norm_axes = [eff_axis if eff_axis >= 0 else rank + eff_axis]
    else:
        norm_axes = sorted(int(a) if int(a) >= 0 else rank + int(a) for a in eff_axis)
    if not is_traced_call(x):
        if not norm_axes and eff_axis is None:
            return c_reshape(x, x.shape)
        ax_arg: int | tuple[int, ...] = norm_axes[0] if len(norm_axes) == 1 else tuple(norm_axes)
        res = EagerEvaluator.evaluate("Squeeze", x, axis=ax_arg)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    if not norm_axes:
        return emit_canonical_node("Identity", [x], {}, x.shape, x.dtype)
    drop = set(norm_axes)
    out_shape = [d for idx, d in enumerate(x.shape) if idx not in drop]
    return emit_canonical_node("Squeeze", [x], {"axes": norm_axes}, out_shape, x.dtype)


def _normalize_reduction_axes(
    in_shape: Sequence[ShapeDim],
    axis: int | Sequence[int] | None,
    keepdims: bool,
) -> tuple[list[int] | None, tuple[ShapeDim, ...]]:
    """Normalize reduction axes and compute the exact output shape.

    Args:
        in_shape: Input tensor shape.
        axis: Requested axis, sequence of axes, or ``None`` (all axes).
        keepdims: Whether reduced axes remain with size 1.

    Returns:
        tuple[list[int] | None, tuple[ShapeDim, ...]]: Normalized axis list (or ``None``) and output shape.
    """
    rank = len(in_shape)
    if axis is None:
        out_all: tuple[ShapeDim, ...] = tuple(1 for _ in range(rank)) if keepdims else ()
        return None, out_all
    raw_axes = [axis] if isinstance(axis, int) else [int(a) for a in axis]
    norm_axes = sorted({a if a >= 0 else rank + a for a in raw_axes})
    reduced_set = set(norm_axes)
    out_dims: list[ShapeDim] = []
    for idx, dim in enumerate(in_shape):
        if idx in reduced_set:
            if keepdims:
                out_dims.append(1)
        else:
            out_dims.append(dim)
    return norm_axes, tuple(out_dims)


def _emit_reduction(
    onnx_op: str,
    eager_op: str,
    x: Tensor,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Dispatch a reduction via ``EagerEvaluator`` in eager mode or canonical ONNX ``Reduce*`` when tracing.

    Args:
        onnx_op: Canonical ONNX reduction name (e.g. ``"ReduceSum"``).
        eager_op: Eager evaluator op name (e.g. ``"Sum"`` or ``"Max"``).
        x: Input tensor to reduce.
        axis: Optional axis or sequence of axes.
        keepdims: Whether reduced dimensions are kept as size 1.

    Returns:
        Tensor: Reduced tensor.
    """
    keep_bool = builtins.bool(keepdims)
    norm_axes, out_shape = _normalize_reduction_axes(x.shape, axis, keep_bool)
    if not is_traced_call(x):
        ax_arg: int | tuple[int, ...] | None = None if norm_axes is None else (norm_axes[0] if len(norm_axes) == 1 else tuple(norm_axes))
        res = EagerEvaluator.evaluate(eager_op, x, axis=ax_arg, keepdims=keep_bool)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    attrs: dict[str, OpValue] = {"keepdims": 1 if keep_bool else 0}
    if norm_axes is not None:
        attrs["axes"] = norm_axes
    return emit_canonical_node(onnx_op, [x], attrs, out_shape, x.dtype)


def c_sum(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    """Reduce ``x`` by summation via canonical ``ReduceSum``.

    Args:
        x: Input tensor.
        axis: Optional axis or axes to sum over.
        keepdims: Whether reduced axes retain length 1.

    Returns:
        Tensor: Sum-reduced tensor.
    """
    return _emit_reduction("ReduceSum", "Sum", x, axis=axis, keepdims=keepdims)


def c_max(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    """Reduce ``x`` by maximum via canonical ``ReduceMax``.

    Args:
        x: Input tensor.
        axis: Optional axis or axes to reduce over.
        keepdims: Whether reduced axes retain length 1.

    Returns:
        Tensor: Max-reduced tensor.
    """
    return _emit_reduction("ReduceMax", "Max", x, axis=axis, keepdims=keepdims)


def c_min(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    """Reduce ``x`` by minimum via canonical ``ReduceMin``.

    Args:
        x: Input tensor.
        axis: Optional axis or axes to reduce over.
        keepdims: Whether reduced axes retain length 1.

    Returns:
        Tensor: Min-reduced tensor.
    """
    return _emit_reduction("ReduceMin", "Min", x, axis=axis, keepdims=keepdims)


def c_prod(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    """Reduce ``x`` by product via canonical ``ReduceProd``.

    Args:
        x: Input tensor.
        axis: Optional axis or axes to reduce over.
        keepdims: Whether reduced axes retain length 1.

    Returns:
        Tensor: Product-reduced tensor.
    """
    return _emit_reduction("ReduceProd", "Prod", x, axis=axis, keepdims=keepdims)


def c_mean(x: Tensor, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Tensor:
    """Compute arithmetic mean of ``x`` via ``ReduceSum / count`` with exact analytical VJP/JVP.

    Args:
        x: Input tensor.
        axis: Optional axis or axes to average over.
        keepdims: Whether reduced axes retain length 1.

    Returns:
        Tensor: Mean-reduced tensor.
    """
    norm_axes, _ = _normalize_reduction_axes(x.shape, axis, builtins.bool(keepdims))
    target_dims = list(x.shape) if norm_axes is None else [x.shape[ax] for ax in norm_axes]
    total = c_sum(x, axis=axis, keepdims=keepdims)
    if builtins.all(isinstance(d, int) and not isinstance(d, bool) for d in target_dims):
        count = float(math.prod(int(d) for d in target_dims if isinstance(d, int))) if target_dims else 1.0
        return c_div(total, count)
    ones_t = c_ones_like(x)
    denom = c_sum(ones_t, axis=axis, keepdims=keepdims)
    return c_div(total, denom)


def c_concat(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Concatenate ``tensors`` along ``axis`` preserving symbolic shapes.

    Args:
        tensors: Non-empty sequence of input tensors.
        axis: Axis along which to concatenate.

    Returns:
        Tensor: Concatenated tensor.
    """
    seq = list(tensors)
    if not is_traced_call(*seq):
        res = EagerEvaluator.evaluate("Concatenate", seq, axis=axis)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    t0 = seq[0]
    rank = len(t0.shape)
    norm_ax = axis if axis >= 0 else rank + axis
    out_dims: list[ShapeDim] = []
    for idx in range(rank):
        if idx != norm_ax:
            out_dims.append(t0.shape[idx])
        else:
            axis_dims = [t.shape[idx] for t in seq]
            if builtins.all(isinstance(d, int) and not isinstance(d, bool) for d in axis_dims):
                out_dims.append(builtins.sum(int(d) for d in axis_dims if isinstance(d, int)))
            else:
                out_dims.append("+".join(str(d) for d in axis_dims))
    return emit_canonical_node("Concatenate", seq, {"axis": norm_ax}, out_dims, t0.dtype)


def c_stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Stack ``tensors`` along a new ``axis`` via ``Unsqueeze`` + ``Concatenate``.

    Args:
        tensors: Non-empty sequence of input tensors with identical shapes.
        axis: New axis index in the stacked output tensor.

    Returns:
        Tensor: Stacked tensor.
    """
    seq = list(tensors)
    out_ndim = len(seq[0].shape) + 1
    norm_ax = axis if axis >= 0 else out_ndim + axis
    expanded = [c_expand_dims(t, axis=norm_ax) for t in seq]
    return c_concat(expanded, axis=norm_ax)


def c_arange(
    start: RealScalar = 0,
    stop: RealScalar | None = None,
    step: RealScalar = 1,
    dtype: DType | None = None,
    device: Device | None = None,
) -> Tensor:
    """Create a 1-D evenly spaced range tensor via eager IR or canonical ``Constant`` when tracing.

    Args:
        start: Start of interval (or ``stop`` when ``stop`` is ``None``).
        stop: Exclusive end of interval.
        step: Spacing between consecutive elements.
        dtype: Optional target ``DType``.
        device: Optional target ``Device``.

    Returns:
        Tensor: 1-D range tensor.
    """
    if not is_traced_call():
        res = _original_creation.arange(start=start, stop=stop, step=step, dtype=dtype, device=device)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    lo = 0.0 if stop is None else float(start)
    hi = float(start) if stop is None else float(stop)
    delta = float(step)
    is_float = isinstance(start, float) or isinstance(stop, float) or isinstance(step, float)
    dt = dtype if dtype is not None else (_core_config.default_float_dtype if is_float else DType.Int32)
    use_float = "float" in dt.value or "complex" in dt.value
    vals_f: list[float] = []
    cur = lo
    if delta > 0.0:
        while cur < hi:
            vals_f.append(cur)
            cur += delta
    elif delta < 0.0:
        while cur > hi:
            vals_f.append(cur)
            cur += delta
    payload: list[float] | list[int] = vals_f if use_float else [int(v) for v in vals_f]
    out_shape = (len(payload),)
    out_id = TracingNodeBuilder.create_constant_node(payload, out_shape)
    proxy = ProxyTensor(id=out_id, shape=out_shape, dtype=dt.value)
    return Tensor(data=proxy, config=TensorConfig(shape=out_shape, dtype=dt, device=device))


def c_tril(m: Tensor, diagonal: int = 0) -> Tensor:
    """Zero out elements above the ``diagonal``-th diagonal via canonical ``Where``.

    Args:
        m: Input tensor of rank >= 2.
        diagonal: Diagonal offset above which to zero elements.

    Returns:
        Tensor: Lower-triangular masked tensor.
    """
    if not is_traced_call(m):
        res = EagerEvaluator.evaluate("Tril", m, diagonal=diagonal)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    rows_n = int(m.shape[-2]) if isinstance(m.shape[-2], int) else 1
    cols_n = int(m.shape[-1]) if isinstance(m.shape[-1], int) else 1
    r_idx = c_expand_dims(c_arange(0, rows_n, 1, DType.Int32), axis=1)
    c_idx = c_expand_dims(c_arange(0, cols_n, 1, DType.Int32), axis=0)
    shifted = c_sub(c_idx, int(diagonal))
    cond = _original_ops.greater_equal(r_idx, shifted)
    z = c_zeros_like(m)
    return c_where(cond, m, z)


def c_triu(m: Tensor, diagonal: int = 0) -> Tensor:
    """Zero out elements below the ``diagonal``-th diagonal via canonical ``Where``.

    Args:
        m: Input tensor of rank >= 2.
        diagonal: Diagonal offset below which to zero elements.

    Returns:
        Tensor: Upper-triangular masked tensor.
    """
    if not is_traced_call(m):
        res = EagerEvaluator.evaluate("Triu", m, diagonal=diagonal)
        return res if isinstance(res, Tensor) else _original_ops.array(res)
    rows_n = int(m.shape[-2]) if isinstance(m.shape[-2], int) else 1
    cols_n = int(m.shape[-1]) if isinstance(m.shape[-1], int) else 1
    r_idx = c_expand_dims(c_arange(0, rows_n, 1, DType.Int32), axis=1)
    c_idx = c_expand_dims(c_arange(0, cols_n, 1, DType.Int32), axis=0)
    shifted = c_sub(c_idx, int(diagonal))
    cond = _original_ops.less_equal(r_idx, shifted)
    z = c_zeros_like(m)
    return c_where(cond, m, z)


def _resolve_cast_dtype(dtype: DTypeSpec | ArrayLikeSpec) -> DType:
    """Resolve an arbitrary dtype specification (including extended dtypes) into a compiler ``DType``.

    Args:
        dtype: ``DType``, string, Python scalar class, or ``NamedProtocol``.

    Returns:
        DType: Canonical compiler storage ``DType``.
    """
    if dtype is None:
        return _core_config.default_float_dtype
    if isinstance(dtype, DType):
        return DType.Float32 if dtype == DType.BFloat16 else dtype
    if dtype is float:
        return _core_config.default_float_dtype
    if dtype is int:
        return DType.Int32
    if dtype is builtins.bool:
        return DType.Bool
    if dtype is complex:
        return DType.Complex64
    raw_name = dtype.name if isinstance(dtype, NamedProtocol) else (dtype.__name__ if isinstance(dtype, type) else str(dtype))
    cleaned = raw_name.strip().lower().removeprefix("dtype.")
    if cleaned in ("bcomplex32", "complex32"):
        return DType.Complex64
    if "bfloat" in cleaned or cleaned == "float8_e8m0fnu":
        return DType.Float32
    if cleaned.startswith(("float4", "float6", "float8")):
        return DType.Float16
    if cleaned in ("int1", "int2", "int4"):
        return DType.Int8
    if cleaned in ("uint1", "uint2", "uint4"):
        return DType.UInt8
    if cleaned == "uint16":
        return DType.Int16
    if cleaned == "uint64":
        return DType.Int64
    for member in DType:
        if member.value == cleaned:
            return member
    return _core_config.default_float_dtype


def c_cast(x: TensorOrScalar, dtype: DTypeSpec = None) -> Tensor:
    """Cast ``x`` to ``dtype`` via eager IR or canonical ONNX ``Cast`` when tracing.

    Args:
        x: Input tensor or scalar operand.
        dtype: Target data type specification.

    Returns:
        Tensor: Cast tensor.
    """
    xt = x if isinstance(x, Tensor) else _original_ops.array(x)
    if dtype is None:
        return xt
    target_dt = _resolve_cast_dtype(dtype)
    if xt.dtype == target_dt:
        return xt
    if not is_traced_call(xt):
        return ensure_tensor(_original_ops.cast(xt, target_dt))
    if xt.dtype == DType.Bool and "float" in target_dt.value:
        return c_where(xt, 1.0, 0.0)
    to_code = _DTYPE_TO_ONNX_ELEM_CODE.get(target_dt, 1)
    return emit_canonical_node("Cast", [xt], {"to": to_code}, xt.shape, target_dt)


def c_full(
    shape: int | Sequence[ShapeDim],
    fill_value: RealScalar = 0.0,
    dtype: DTypeSpec = None,
    device: Device | None = None,
) -> Tensor:
    """Create a tensor of ``shape`` filled with ``fill_value`` via eager IR or ONNX ``ConstantOfShape``.

    Args:
        shape: Output shape integer or sequence of dimensions.
        fill_value: Scalar fill value.
        dtype: Optional target dtype specification.
        device: Optional target device.

    Returns:
        Tensor: Filled compiler tensor.
    """
    if dtype is not None:
        dt = _resolve_cast_dtype(dtype)
    elif isinstance(fill_value, builtins.bool):
        dt = DType.Bool
    elif isinstance(fill_value, int):
        dt = DType.Int32
    else:
        dt = _core_config.default_float_dtype
    norm_shape: tuple[ShapeDim, ...] = (shape,) if isinstance(shape, int) else tuple(shape)
    if not is_traced_call():
        concrete_shape = tuple(int(d) for d in norm_shape if isinstance(d, int))
        return _original_creation.full(shape=concrete_shape, fill_value=float(fill_value), dtype=dt, device=device)
    if dt == DType.Bool:
        scalar_val: float | int | bool = builtins.bool(fill_value)
    elif "float" in dt.value or "complex" in dt.value:
        scalar_val = float(fill_value)
    else:
        scalar_val = int(fill_value)
    shape_vec = [int(d) if isinstance(d, int) and not isinstance(d, builtins.bool) else 1 for d in norm_shape]
    shape_id = TracingNodeBuilder.create_constant_node(shape_vec, (len(shape_vec),))
    shape_proxy = Tensor(
        data=ProxyTensor(id=shape_id, shape=(len(shape_vec),), dtype="int64"),
        config=TensorConfig(shape=(len(shape_vec),), dtype=DType.Int64, device=device),
    )
    return emit_canonical_node("ConstantOfShape", [shape_proxy], {"value": scalar_val}, norm_shape, dt, device=device)


def c_zeros(
    shape: int | Sequence[ShapeDim],
    dtype: DTypeSpec = None,
    device: Device | None = None,
) -> Tensor:
    """Create a zero-filled tensor via eager IR or canonical ONNX ``ConstantOfShape``.

    Args:
        shape: Output shape integer or sequence of dimensions.
        dtype: Optional target dtype specification.
        device: Optional target device.

    Returns:
        Tensor: Zero-filled tensor.
    """
    dt = _resolve_cast_dtype(dtype)
    if not is_traced_call():
        norm_shape = (shape,) if isinstance(shape, int) else tuple(int(d) for d in shape if isinstance(d, int))
        return _original_creation.zeros(shape=norm_shape, dtype=dt, device=device)
    return c_full(shape, 0.0, dtype=dt, device=device)


def c_ones(
    shape: int | Sequence[ShapeDim],
    dtype: DTypeSpec = None,
    device: Device | None = None,
) -> Tensor:
    """Create a ones-filled tensor via eager IR or canonical ONNX ``ConstantOfShape``.

    Args:
        shape: Output shape integer or sequence of dimensions.
        dtype: Optional target dtype specification.
        device: Optional target device.

    Returns:
        Tensor: Ones-filled tensor.
    """
    dt = _resolve_cast_dtype(dtype)
    if not is_traced_call():
        norm_shape = (shape,) if isinstance(shape, int) else tuple(int(d) for d in shape if isinstance(d, int))
        return _original_creation.ones(shape=norm_shape, dtype=dt, device=device)
    return c_full(shape, 1.0, dtype=dt, device=device)


def c_empty(
    shape: int | Sequence[ShapeDim],
    dtype: DTypeSpec = None,
    device: Device | None = None,
) -> Tensor:
    """Create an uninitialized tensor via eager IR or zero-filled ``ConstantOfShape`` when tracing.

    Args:
        shape: Output shape integer or sequence of dimensions.
        dtype: Optional target dtype specification.
        device: Optional target device.

    Returns:
        Tensor: Allocated tensor.
    """
    dt = _resolve_cast_dtype(dtype)
    if not is_traced_call():
        norm_shape = (shape,) if isinstance(shape, int) else tuple(int(d) for d in shape if isinstance(d, int))
        return _original_creation.empty(shape=norm_shape, dtype=dt, device=device)
    return c_full(shape, 0.0, dtype=dt, device=device)


def c_full_like(
    input: Tensor,
    fill_value: RealScalar = 0.0,
    dtype: DTypeSpec = None,
    device: Device | None = None,
) -> Tensor:
    """Create a tensor matching ``input`` shape filled with ``fill_value`` in eager or AoT mode.

    Args:
        input: Reference tensor providing target shape and default dtype.
        fill_value: Scalar fill value.
        dtype: Optional override dtype specification.
        device: Optional override device.

    Returns:
        Tensor: Filled tensor matching ``input.shape``.
    """
    dt = input.dtype if dtype is None else _resolve_cast_dtype(dtype)
    if not is_traced_call(input):
        return _original_creation.full_like(input=input, fill_value=float(fill_value), dtype=dt, device=device)
    if builtins.all(isinstance(d, int) and not isinstance(d, builtins.bool) for d in input.shape):
        return c_full(input.shape, fill_value, dtype=dt, device=device if device is not None else input.device)
    cast_in = c_cast(input, dt)
    zero_scalar: RealScalar = False if dt == DType.Bool else (0.0 if ("float" in dt.value or "complex" in dt.value) else 0)
    zero_t = c_mul(cast_in, zero_scalar)
    return zero_t if fill_value == 0 else c_add(zero_t, fill_value)


def c_zeros_like(input: Tensor, dtype: DTypeSpec = None, device: Device | None = None) -> Tensor:
    """Create a zero-filled tensor matching ``input`` shape in eager or AoT mode.

    Args:
        input: Reference tensor providing target shape and default dtype.
        dtype: Optional override dtype specification.
        device: Optional override device.

    Returns:
        Tensor: Zero-filled tensor matching ``input.shape``.
    """
    dt = input.dtype if dtype is None else _resolve_cast_dtype(dtype)
    if not is_traced_call(input):
        return _original_creation.zeros_like(input=input, dtype=dt, device=device)
    return c_full_like(input, 0.0, dtype=dt, device=device)


def c_ones_like(input: Tensor, dtype: DTypeSpec = None, device: Device | None = None) -> Tensor:
    """Create a ones-filled tensor matching ``input`` shape in eager or AoT mode.

    Args:
        input: Reference tensor providing target shape and default dtype.
        dtype: Optional override dtype specification.
        device: Optional override device.

    Returns:
        Tensor: Ones-filled tensor matching ``input.shape``.
    """
    dt = input.dtype if dtype is None else _resolve_cast_dtype(dtype)
    if not is_traced_call(input):
        return _original_creation.ones_like(input=input, dtype=dt, device=device)
    return c_full_like(input, 1.0, dtype=dt, device=device)


__all__ = [
    "c_add",
    "c_arange",
    "c_cast",
    "c_concat",
    "c_div",
    "c_empty",
    "c_expand_dims",
    "c_full",
    "c_full_like",
    "c_matmul",
    "c_max",
    "c_mean",
    "c_min",
    "c_moveaxis",
    "c_mul",
    "c_neg",
    "c_ones",
    "c_ones_like",
    "c_pow",
    "c_prod",
    "c_reshape",
    "c_squeeze",
    "c_stack",
    "c_sub",
    "c_sum",
    "c_swapaxes",
    "c_transpose",
    "c_tril",
    "c_triu",
    "c_where",
    "c_zeros",
    "c_zeros_like",
    "emit_canonical_node",
    "is_traced_call",
]
