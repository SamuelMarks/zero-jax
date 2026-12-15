"""Control flow primitives for zero_jax."""

from __future__ import annotations

import typing
import uuid
from collections.abc import Callable, Sequence
from typing import ParamSpec, TypeVar

import ml_switcheroo_compiler.ops.control_flow as cf
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig, ensure_tensor
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import LogicalNode, TensorSpec

from zero_jax._proxy._canonical import c_zeros, is_traced_call
from zero_jax._types import ArrayLikeSpec, P, PyTree, R, invoke_pytree_callable
from zero_jax.numpy import asarray, flip, stack
from zero_jax.numpy.lax_numpy import _to_tensor, _wrap, ndarray
from zero_jax.tree_util import tree_flatten, tree_leaves, tree_map, tree_unflatten
from zero_jax.tree_util.pytree import _tree_map_preserving

_CarryT = TypeVar("_CarryT", bound=PyTree)
_XT = TypeVar("_XT", bound=PyTree)
_YT = TypeVar("_YT", ndarray, dict[str, ndarray])
_StopT = TypeVar("_StopT", bound=PyTree)
_P2 = ParamSpec("_P2")


class _CollectiveAxisFrame:
    """State frame tracking replica slices for an active ``vmap`` or ``pmap`` ``axis_name``."""

    def __init__(self, axis_name: str, axis_size: int) -> None:
        """Initialize ``_CollectiveAxisFrame``.

        Args:
            axis_name: Mapped axis identifier.
            axis_size: Number of slices along the mapped axis.
        """
        self.axis_name = axis_name
        self.axis_size = axis_size
        self.collecting = True
        self.call_idx = 0
        self.recorded_slices: dict[int, list[PyTree]] = {}


_ACTIVE_AXIS_FRAMES: dict[str, _CollectiveAxisFrame] = {}


def apply_axis_collective(op_kind: str, operand: PyTree, axis_name: PyTree) -> PyTree | None:
    """Evaluate a collective operation (``psum``, ``pmean``, ``all_gather``) across an active mapped axis.

    Args:
        op_kind: Collective kind (``"psum"``, ``"pmean"``, or ``"all_gather"``).
        operand: Per-replica operand array or PyTree.
        axis_name: Target axis name.

    Returns:
        PyTree | None: Collective result if ``axis_name`` is active, or ``None`` otherwise.
    """
    key = str(axis_name)
    if key not in _ACTIVE_AXIS_FRAMES:
        return None
    frame = _ACTIVE_AXIS_FRAMES[key]
    idx = frame.call_idx
    frame.call_idx += 1
    if frame.collecting:
        frame.recorded_slices.setdefault(idx, []).append(operand)
        return operand
    slices = frame.recorded_slices[idx]
    if op_kind == "psum":
        return tree_map(lambda *xs: stack(list(xs)).sum(axis=0), *slices)
    if op_kind == "pmean":
        return tree_map(lambda *xs: stack(list(xs)).mean(axis=0), *slices)
    return tree_map(lambda *xs: stack(list(xs)), *slices)


def cond(
    pred: ArrayLikeSpec,
    true_fn: Callable[P, PyTree],
    false_fn: Callable[_P2, PyTree],
    *operands: PyTree,
) -> ndarray:
    """Conditionally applies one of two functions.

    Args:
        pred: A boolean condition.
        true_fn: The function to execute if pred is true.
        false_fn: The function to execute if pred is false.
        *operands: Arguments to pass to the chosen function.

    Returns:
        ndarray: The output of the conditionally executed function.
    """

    def wrapped_true() -> Tensor:
        """Executes the true branch.

        Returns:
            Tensor: The tensor output of the true function.
        """
        return _to_tensor(invoke_pytree_callable(true_fn, operands))

    def wrapped_false() -> Tensor:
        """Executes the false branch.

        Returns:
            Tensor: The tensor output of the false function.
        """
        return _to_tensor(invoke_pytree_callable(false_fn, operands))

    return _wrap(ensure_tensor(cf.cond(_to_tensor(pred), wrapped_true, wrapped_false)))


@typing.overload
def scan(
    f: Callable[[_CarryT, _XT], tuple[_CarryT, int]],
    init: _CarryT,
    xs: PyTree = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int = 1,
) -> tuple[_CarryT, list[int]]:
    """Overload for :func:`scan` when step outputs are Python integers.

    Args:
        f: Scan body taking ``(carry, x)`` and returning ``(carry, int_y)``.
        init: Initial carry state PyTree.
        xs: Sequence or PyTree of sequences over which to scan.
        length: Optional scan length.
        reverse: Whether to scan in reverse order.
        unroll: Scan unroll chunk size.

    Returns:
        tuple[_CarryT, list[int]]: ``(final_carry, list_of_int_outputs)``.
    """


@typing.overload
def scan(
    f: Callable[[_CarryT, _XT], tuple[_CarryT, _YT]],
    init: _CarryT,
    xs: PyTree = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int = 1,
) -> tuple[_CarryT, _YT]:
    """Overload for :func:`scan` preserving carry and stacked output PyTree types.

    Args:
        f: Scan body taking ``(carry, x)`` and returning ``(carry, y)``.
        init: Initial carry state PyTree.
        xs: Sequence or PyTree of sequences over which to scan.
        length: Optional scan length.
        reverse: Whether to scan in reverse order.
        unroll: Scan unroll chunk size.

    Returns:
        tuple[_CarryT, _YT]: ``(final_carry, stacked_outputs)``.
    """


@typing.overload
def scan(
    f: Callable[P, R],
    init: _CarryT,
    xs: PyTree = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int = 1,
) -> tuple[_CarryT, PyTree]:
    """General overload for :func:`scan` preserving carry type.

    Args:
        f: Scan body callable.
        init: Initial carry state PyTree.
        xs: Sequence or PyTree of sequences over which to scan.
        length: Optional scan length.
        reverse: Whether to scan in reverse order.
        unroll: Scan unroll chunk size.

    Returns:
        tuple[_CarryT, PyTree]: ``(final_carry, stacked_outputs)``.
    """


def scan(
    f: Callable[[PyTree, PyTree], tuple[PyTree, PyTree]] | Callable[P, R],
    init: PyTree,
    xs: PyTree = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int = 1,
) -> tuple[PyTree, PyTree]:
    """Scan a function over leading array axes while carrying along state.

    Supports arbitrary PyTree ``init`` carries (such as ``(c, h)`` tuples,
    ``zero_flax.nnx.State``, and ``zero_optax`` states) and PyTree ``xs``
    sequence inputs, as well as ``reverse`` and ``unroll``.

    Args:
        f: The scanning function taking ``(carry, x)`` and returning ``(carry, y)``.
        init: Initial carry state PyTree.
        xs: Sequence or PyTree of sequences over which to scan.
        length: Optional scan length, required if ``xs`` is ``None``.
        reverse: If ``True``, run the scan in reverse order along the leading axis.
        unroll: Positive integer specifying how many scan iterations to unroll per chunk.

    Returns:
        ArrayLikeSpec: A tuple ``(final_carry, stacked_outputs)``.
    """
    if xs is None and length is None:
        raise ValueError("length must be provided if xs is None")

    carry_leaves_probe, carry_treedef = tree_flatten(init)
    xs_leaves_probe: list[PyTree] = []
    if xs is not None and not (isinstance(xs, list) and all(not isinstance(item, ndarray) for item in xs)):
        xs_leaves_probe, _ = tree_flatten(xs)

    has_proxy_operand = any(isinstance(leaf, ndarray) and is_traced_call(leaf._tensor) for leaf in [*carry_leaves_probe, *xs_leaves_probe])

    if config.eager_mode and not _tracer.is_tracing and not has_proxy_operand:
        if xs is None:
            step_xs: list[PyTree] = [0] * int(length or 0)
        elif isinstance(xs, list) and all(not isinstance(item, ndarray) for item in xs):
            step_xs = list(xs)
        else:
            xs_leaves, xs_treedef = tree_flatten(xs)
            lead_arrs = [leaf if isinstance(leaf, ndarray) else asarray(leaf if isinstance(leaf, (int, float, bool, complex)) else 0.0) for leaf in xs_leaves]
            num_steps = int(length) if length is not None else (len(lead_arrs[0]) if lead_arrs else 0)
            step_xs = [tree_unflatten(xs_treedef, [arr[t] for arr in lead_arrs]) for t in range(num_steps)]

        if reverse:
            step_xs.reverse()

        carry: PyTree = init
        ys: list[PyTree] = []
        chunk = max(1, int(unroll))
        for start in range(0, len(step_xs), chunk):
            for x in step_xs[start : start + chunk]:
                step_res = invoke_pytree_callable(f, (carry, x))
                next_carry, y = step_res if isinstance(step_res, tuple) and len(step_res) == 2 else (step_res, step_res)
                carry = tree_unflatten(carry_treedef, tree_leaves(next_carry)) if carry_treedef.node_type is not type(None) else next_carry
                ys.append(y)

        if reverse:
            ys.reverse()

        if ys and any(isinstance(leaf, ndarray) for leaf in tree_leaves(ys[0])):
            y_leaves_0, y_treedef = tree_flatten(ys[0])
            all_y_leaves = [tree_flatten(y_step)[0] for y_step in ys]
            stacked_leaves: list[PyTree] = [stack([ndarray(_to_tensor(step_leaves[k])) for step_leaves in all_y_leaves]) for k in range(len(y_leaves_0))]
            return carry, tree_unflatten(y_treedef, stacked_leaves)
        return carry, ys

    # AoT symbolic tracing path: emit canonical ONNX Scan with nested body LogicalGraph
    t_carries = [_to_tensor(c) for c in carry_leaves_probe]
    if xs is None:
        num_steps_traced = int(length or 0)
        synth_x = c_zeros((num_steps_traced,), dtype=DType.Int32)
        t_xs = [synth_x]
        xs_is_none = True
        xs_treedef_traced = None
    else:
        xs_leaves_raw, xs_treedef_traced = tree_flatten(xs)
        if reverse:
            xs_leaves_raw = [flip(leaf if isinstance(leaf, ndarray) else asarray(leaf if isinstance(leaf, (int, float, bool, complex)) else 0.0), axis=0) for leaf in xs_leaves_raw]
        t_xs = [_to_tensor(leaf) for leaf in xs_leaves_raw]
        first_dim = t_xs[0].shape[0] if t_xs and t_xs[0].shape else 0
        num_steps_traced = int(length) if length is not None else (int(first_dim) if isinstance(first_dim, int) else 1)
        xs_is_none = False

    outer_carry_ids, _, _ = TracingNodeBuilder.extract_proxy_inputs(list(t_carries))
    outer_xs_ids, _, _ = TracingNodeBuilder.extract_proxy_inputs(list(t_xs))
    flat_outer_inputs = [oid if isinstance(oid, str) else str(oid[0]) for oid in [*outer_carry_ids, *outer_xs_ids]]

    prev_eager = config.eager_mode
    config.eager_mode = False
    body_graph = _tracer.start_tracing(name="scan_body")
    try:
        body_carry_proxies: list[ndarray] = []
        for idx, tc in enumerate(t_carries):
            cid = f"scan_carry_in_{idx}"
            ir_dt = IRDType(tc.dtype.value) if tc.dtype.value in {m.value for m in IRDType} else IRDType.float32
            norm_sh = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in tc.shape)
            body_graph.inputs.append(cid)
            body_graph.input_specs[cid] = TensorSpec(shape=norm_sh, dtype=ir_dt)
            pt = ProxyTensor(id=cid, shape=tc.shape, dtype=tc.dtype.value)
            body_carry_proxies.append(ndarray(Tensor(data=pt, config=TensorConfig(shape=tc.shape, dtype=tc.dtype, device=tc.device))))

        body_x_proxies: list[ndarray] = []
        for idx, tx in enumerate(t_xs):
            xid = f"scan_x_in_{idx}"
            step_shape = tx.shape[1:]
            ir_dt = IRDType(tx.dtype.value) if tx.dtype.value in {m.value for m in IRDType} else IRDType.float32
            norm_sh = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in step_shape)
            body_graph.inputs.append(xid)
            body_graph.input_specs[xid] = TensorSpec(shape=norm_sh, dtype=ir_dt)
            pt = ProxyTensor(id=xid, shape=step_shape, dtype=tx.dtype.value)
            body_x_proxies.append(ndarray(Tensor(data=pt, config=TensorConfig(shape=step_shape, dtype=tx.dtype, device=tx.device))))

        carry_arg = tree_unflatten(carry_treedef, body_carry_proxies)
        x_arg: PyTree = None if xs_is_none else (tree_unflatten(xs_treedef_traced, body_x_proxies) if xs_treedef_traced is not None else body_x_proxies[0])
        step_traced = invoke_pytree_callable(f, (carry_arg, x_arg))
        next_carry_tree, y_step_tree = step_traced if isinstance(step_traced, tuple) and len(step_traced) == 2 else (step_traced, step_traced)
        next_carry_leaves, _ = tree_flatten(next_carry_tree)
        y_step_leaves, y_treedef_traced = tree_flatten(y_step_tree)

        t_next_carries = [_to_tensor(c) for c in next_carry_leaves]
        t_y_steps = [_to_tensor(y) for y in y_step_leaves]

        for t_out in [*t_next_carries, *t_y_steps]:
            oid_list, _, _ = TracingNodeBuilder.extract_proxy_inputs([t_out])
            oid = oid_list[0] if isinstance(oid_list[0], str) else str(oid_list[0][0])
            body_graph.outputs.append(oid)
    finally:
        _tracer.stop_tracing()
        config.eager_mode = prev_eager

    scan_node_id = f"scan_{uuid.uuid4().hex[:8]}"
    total_outs = len(t_next_carries) + len(t_y_steps)
    out_ids = [scan_node_id] if total_outs == 1 else [f"{scan_node_id}_out_{i}" for i in range(total_outs)]
    out_specs: list[TensorSpec] = []
    out_tensors: list[Tensor] = []

    lead_dim: int | str = t_xs[0].shape[0] if (t_xs and t_xs[0].shape and isinstance(t_xs[0].shape[0], (int, str)) and not isinstance(t_xs[0].shape[0], bool)) else num_steps_traced

    for idx, tc_out in enumerate(t_next_carries):
        oid = out_ids[idx]
        ir_dt = IRDType(tc_out.dtype.value) if tc_out.dtype.value in {m.value for m in IRDType} else IRDType.float32
        norm_sh = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in tc_out.shape)
        out_specs.append(TensorSpec(shape=norm_sh, dtype=ir_dt))
        pt = ProxyTensor(id=oid, shape=tc_out.shape, dtype=tc_out.dtype.value)
        out_tensors.append(Tensor(data=pt, config=TensorConfig(shape=tc_out.shape, dtype=tc_out.dtype, device=tc_out.device)))

    for idx, ty_out in enumerate(t_y_steps):
        oid = out_ids[len(t_next_carries) + idx]
        stacked_sh = (lead_dim, *ty_out.shape)
        ir_dt = IRDType(ty_out.dtype.value) if ty_out.dtype.value in {m.value for m in IRDType} else IRDType.float32
        norm_sh = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in stacked_sh)
        out_specs.append(TensorSpec(shape=norm_sh, dtype=ir_dt))
        pt = ProxyTensor(id=oid, shape=stacked_sh, dtype=ty_out.dtype.value)
        out_tensors.append(Tensor(data=pt, config=TensorConfig(shape=stacked_sh, dtype=ty_out.dtype, device=ty_out.device)))

    from zero_jax.api._graph_eval import canonicalize_graph_for_onnx

    canon_body = canonicalize_graph_for_onnx(body_graph)
    primary_shape = out_specs[0].shape if out_specs else ()
    scan_node = LogicalNode(
        id=scan_node_id,
        op_type="Scan",
        domain="ai.onnx",
        inputs=flat_outer_inputs,
        outputs=out_ids if len(out_ids) > 1 else [],
        attributes={
            "num_scan_inputs": len(t_xs),
        },
        shape_metadata=primary_shape,
        output_specs=out_specs,
        subgraphs={"body": canon_body},
    )
    _tracer.add_node(scan_node)

    final_carry_wrappers = [ndarray(t) for t in out_tensors[: len(t_next_carries)]]
    final_y_wrappers = [flip(ndarray(t), axis=0) if reverse else ndarray(t) for t in out_tensors[len(t_next_carries) :]]
    return tree_unflatten(carry_treedef, final_carry_wrappers), tree_unflatten(y_treedef_traced, final_y_wrappers)


_GRAPH_STOP_GRADIENT_SOURCES: dict[int, dict[str, str]] = {}
_GRAD_TRACING_DEPTH: list[int] = [0]


def enter_grad_trace() -> None:
    """Increment active ``grad`` / ``value_and_grad`` / ``jvp`` tracing nesting counter."""
    _GRAD_TRACING_DEPTH[0] += 1


def exit_grad_trace() -> None:
    """Decrement active ``grad`` / ``value_and_grad`` / ``jvp`` tracing nesting counter."""
    _GRAD_TRACING_DEPTH[0] = max(0, _GRAD_TRACING_DEPTH[0] - 1)


def get_stop_gradient_sources(graph_id: int) -> dict[str, str]:
    """Return and clear the stop-gradient source mapping for a trace graph.

    Args:
        graph_id: ``id(graph)`` of the active or completed trace graph.

    Returns:
        dict[str, str]: Mapping from detached node ID to source node ID.
    """
    return _GRAPH_STOP_GRADIENT_SOURCES.pop(graph_id, {})


def stop_gradient(x: _StopT) -> _StopT:
    """Stop the flow of gradients during forward or reverse-mode differentiation.

    Args:
        x: The value or PyTree to stop gradients for.

    Returns:
        _StopT: The identical value, treated as a constant by gradient computations.
    """
    if _tracer.is_tracing and _tracer.active_graph is not None:
        active_graph = _tracer.active_graph
        graph_sources = _GRAPH_STOP_GRADIENT_SOURCES.setdefault(id(active_graph), {})

        def _detach_leaf(leaf: ArrayLikeSpec) -> ndarray:
            """Create a detached input or canonical identity node when ``leaf`` is being traced.

            Args:
                leaf: Input leaf.

            Returns:
                ndarray: Detached leaf.
            """
            t = _to_tensor(leaf)
            src_ids, _, _ = TracingNodeBuilder.extract_proxy_inputs([t])
            src_id = src_ids[0] if isinstance(src_ids[0], str) else str(src_ids[0][0])
            sg_id = f"stop_grad_{uuid.uuid4().hex[:8]}"
            if _GRAD_TRACING_DEPTH[0] > 0:
                graph_sources[sg_id] = src_id
                ir_dt = IRDType(t.dtype.value) if t.dtype.value in {m.value for m in IRDType} else IRDType.float32
                norm_sh = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in t.shape)
                active_graph.inputs.append(sg_id)
                active_graph.input_specs[sg_id] = TensorSpec(shape=norm_sh, dtype=ir_dt)
            else:
                node = LogicalNode(
                    id=sg_id,
                    op_type="Identity",
                    domain="ai.onnx",
                    inputs=[src_id],
                    attributes={},
                    shape_metadata=t.shape,
                )
                active_graph.nodes[sg_id] = node
            proxy = ProxyTensor(id=sg_id, shape=t.shape, dtype=t.dtype.value)
            return ndarray(Tensor(data=proxy, config=TensorConfig(shape=t.shape, dtype=t.dtype, device=t.device)))

        return _tree_map_preserving(_detach_leaf, x)
    return x


__all__ = [
    "_ACTIVE_AXIS_FRAMES",
    "_CollectiveAxisFrame",
    "apply_axis_collective",
    "cond",
    "enter_grad_trace",
    "exit_grad_trace",
    "get_stop_gradient_sources",
    "scan",
    "stop_gradient",
]
