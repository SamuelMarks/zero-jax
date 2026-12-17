"""Canonical IR graph canonicalization, nested-trace inlining, and interpreter backend adapter for zero-jax."""

from __future__ import annotations

import builtins
import uuid
from collections.abc import Mapping, Sequence

from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.core.shape import OpValue, ShapeDim, extract_shape
from ml_switcheroo_compiler.core.utils.graph_utils import topological_sort
from ml_switcheroo_compiler.interpreter import evaluate_graph
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue, as_eval_value
from ml_switcheroo_compiler.ops.eager_evaluator import _has_execute_op_backend
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_ir import (
    AcyclicSortedPhase,
    AttributeValue,
    LogicalGraph,
    LogicalNode,
    ProvenGraph,
)
from ml_switcheroo_ir.types import SymbolicIntWrapperProtocol, SymbolicNodeProtocol

from zero_jax._types import ComparableProtocol, PyTree, ToListProtocol

_ONNX_CODE_TO_DTYPE_STR: dict[int, str] = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "float32",
}

_FLOAT_OR_COMPLEX_ONNX_CODES: frozenset[int] = frozenset({1, 10, 11, 14, 15, 16})

_NON_DIFF_BOOL_INT_OPS: frozenset[str] = frozenset(
    {
        "Equal",
        "NotEqual",
        "Greater",
        "GreaterOrEqual",
        "Less",
        "LessOrEqual",
        "And",
        "Or",
        "Xor",
        "Not",
        "IsNaN",
        "IsInf",
        "ArgMax",
        "ArgMin",
    }
)

_SIMPLE_OP_RENAMES: dict[str, str] = {
    "Negative": "Neg",
    "Divide": "Div",
    "TrueDivide": "Div",
    "Multiply": "Mul",
    "Subtract": "Sub",
    "Power": "Pow",
    "Matmul": "MatMul",
    "Concatenate": "Concat",
    "Permute": "Transpose",
}


class ZeroJaxInterpreterBackend:
    """Strictly-typed interpreter backend adapter handling ONNX ``Cast``, ``Gather``, and ``Scan`` nodes."""

    def array(self, val: OpValue, dtype: OpValue = None) -> OpValue:
        """Materialize a backend array from ``val``.

        Args:
            val: Constant or host sequence value.
            dtype: Optional target dtype.

        Returns:
            OpValue: Materialized backend array.
        """
        base = get_active_backend()
        if dtype is not None:
            return base.execute_op("Cast", base.array(val), dtype=dtype)
        return base.array(val)

    def asarray(self, val: OpValue, dtype: OpValue = None) -> OpValue:
        """Convert ``val`` into a backend array without unnecessary copies.

        Args:
            val: Input buffer or scalar.
            dtype: Optional target dtype.

        Returns:
            OpValue: Backend array.
        """
        base = get_active_backend()
        arr = base.asarray(val)
        if dtype is not None:
            return base.execute_op("Cast", arr, dtype=dtype)
        return arr

    def _eval_scan_op(
        self,
        in_vals: Sequence[OpValue],
        kwargs: Mapping[str, OpValue],
    ) -> OpValue:
        """Evaluate an ONNX ``Scan`` node over its ``body`` subgraph.

        Args:
            in_vals: Positional ``[*init_carries, *scan_xs]`` backend arrays.
            kwargs: Node attributes containing ``body`` and ``num_scan_inputs``.

        Returns:
            OpValue: Tuple of ``(*final_carries, *stacked_ys)`` (or single array if 1 output).
        """
        base = get_active_backend()
        raw_num_in = kwargs.get("num_scan_inputs", 1)
        num_scan_in = int(raw_num_in) if isinstance(raw_num_in, int) else 1
        num_carry = builtins.max(0, len(in_vals) - num_scan_in)
        carry_vals: list[OpValue] = list(in_vals[:num_carry])
        xs_vals: list[OpValue] = list(in_vals[num_carry:])

        raw_body = kwargs.get("body")
        body_graph: LogicalGraph = raw_body if isinstance(raw_body, LogicalGraph) else LogicalGraph.model_validate(raw_body)

        first_x_shape = extract_shape(xs_vals[0]) if xs_vals else ()
        num_steps = int(first_x_shape[0]) if first_x_shape and isinstance(first_x_shape[0], int) else 0
        num_y = builtins.max(0, len(body_graph.outputs) - num_carry)
        y_step_cols: list[list[OpValue]] = [[] for _ in range(num_y)]

        for step_idx in range(num_steps):
            idx_arr = base.array([step_idx])
            step_xs: list[OpValue] = []
            for x_seq in xs_vals:
                taken = base.execute_op("Take", x_seq, idx_arr, axis=0)
                step_xs.append(base.execute_op("Squeeze", taken, axis=0))
            step_inputs: dict[str, InterpreterValue | OpValue] = dict(zip(body_graph.inputs, [*carry_vals, *step_xs]))
            step_res = evaluate_graph(body_graph, step_inputs, backend=self)
            carry_vals = [step_res[oid] for oid in body_graph.outputs[:num_carry]]
            for y_idx, oid in enumerate(body_graph.outputs[num_carry:]):
                y_step_cols[y_idx].append(step_res[oid])

        stacked_ys: list[OpValue] = []
        for y_idx, col in enumerate(y_step_cols):
            if col:
                expanded = [base.execute_op("ExpandDims", elem, axis=0) for elem in col]
                stacked_ys.append(base.execute_op("Concatenate", expanded, axis=0))
            else:
                out_oid = body_graph.outputs[num_carry + y_idx]
                prod_node = body_graph.nodes.get(out_oid)
                y_spec = prod_node.output_specs[0] if prod_node is not None and prod_node.output_specs else body_graph.input_specs.get(out_oid)
                tail_shape = tuple(int(d) for d in y_spec.shape if isinstance(d, int)) if y_spec is not None else ()
                stacked_ys.append(base.execute_op("Zeros", (0, *tail_shape)))

        all_outs = [*carry_vals, *stacked_ys]
        return all_outs[0] if len(all_outs) == 1 else tuple(all_outs)

    def execute_op(self, op_type: str, *args: OpValue, **kwargs: OpValue) -> OpValue:
        """Execute ``op_type`` on the active backend, translating ONNX ``Cast``, ``Gather``, and ``Scan``.

        Args:
            op_type: Canonical operation identifier.
            *args: Positional backend array or scalar operands.
            **kwargs: Keyword operation attributes.

        Returns:
            OpValue: Evaluated backend array, scalar, or tuple of arrays.
        """
        base = get_active_backend()
        if op_type in ("StopGradient", "Identity") and args:
            return args[0]
        if op_type == "Scan":
            return self._eval_scan_op(args, kwargs)
        if op_type in ("Transpose", "transpose", "Permute") and args:
            raw_perm = kwargs.get("perm", kwargs.get("axes"))
            perm_arg = tuple(int(a) for a in raw_perm if isinstance(a, int)) if isinstance(raw_perm, Sequence) and not isinstance(raw_perm, (str, bytes)) else None
            return base.execute_op("Transpose", args[0], axes=perm_arg)
        if op_type in ("Concat", "Concatenate", "concatenate") and args:
            seq_arg = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else list(args)
            raw_axis = kwargs.get("axis", 0)
            ax = int(raw_axis) if isinstance(raw_axis, int) else 0
            return base.execute_op("Concatenate", seq_arg, axis=ax)
        if op_type == "ConstantOfShape":
            raw_shape = kwargs.get("shape", args[0] if args else ())
            raw_seq = raw_shape.tolist() if isinstance(raw_shape, ToListProtocol) else raw_shape
            cos_shape = tuple(int(d) for d in raw_seq if isinstance(d, (int, float))) if isinstance(raw_seq, (list, tuple)) else ()
            return base.execute_op("Full", cos_shape, kwargs.get("value", 0.0))
        if op_type in ("Max", "Min") and len(args) >= 2:
            elem_op = "Maximum" if op_type == "Max" else "Minimum"
            acc = args[0]
            for extra_arg in args[1:]:
                acc = base.execute_op(elem_op, acc, extra_arg)
            return acc
        if op_type in ("Cast", "cast"):
            call_kw = dict(kwargs)
            to_code = call_kw.pop("to", None)
            call_kw.pop("saturate", None)
            call_kw.pop("round_mode", None)
            if "dtype" not in call_kw and isinstance(to_code, int):
                call_kw["dtype"] = _ONNX_CODE_TO_DTYPE_STR.get(to_code, "float32")
            if len(args) >= 2 and "dtype" not in call_kw:
                return base.execute_op("Cast", args[0], args[1])
            return base.execute_op("Cast", args[0], **call_kw)
        if op_type in ("Gather", "gather") and len(args) == 2:
            raw_axis = kwargs.get("axis", 0)
            ax = int(raw_axis) if isinstance(raw_axis, int) else 0
            return base.execute_op("Take", args[0], args[1], axis=ax)
        if op_type in ("Unsqueeze", "unsqueeze"):
            raw_axes = kwargs.get("axes", kwargs.get("axis", 0))
            axes_list = [raw_axes] if isinstance(raw_axes, int) else ([int(a) for a in raw_axes if isinstance(a, int)] if isinstance(raw_axes, Sequence) else [0])
            cur = args[0]
            for ax in sorted(axes_list):
                cur = base.execute_op("ExpandDims", cur, axis=ax)
            return cur
        if op_type in ("Squeeze", "squeeze") and "axes" in kwargs and "axis" not in kwargs:
            raw_axes = kwargs["axes"]
            axes_tup = tuple(int(a) for a in raw_axes if isinstance(a, int)) if isinstance(raw_axes, Sequence) and not isinstance(raw_axes, (str, bytes)) else raw_axes
            ax_arg = axes_tup[0] if isinstance(axes_tup, tuple) and len(axes_tup) == 1 else axes_tup
            return base.execute_op("Squeeze", args[0], axis=ax_arg)
        if op_type in ("ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceMean"):
            short_op = op_type.removeprefix("Reduce")
            red_raw_axes: OpValue | PyTree = kwargs.get("axes", kwargs.get("axis"))
            if red_raw_axes is None and len(args) >= 2:
                red_raw_axes = args[1].tolist() if isinstance(args[1], ToListProtocol) else args[1]
            keep = builtins.bool(kwargs.get("keepdims", False))
            if isinstance(red_raw_axes, Sequence) and not isinstance(red_raw_axes, (str, bytes)):
                axes_tup = tuple(int(a) for a in red_raw_axes if isinstance(a, int))
                if not axes_tup:
                    return args[0]
                red_ax_arg: int | tuple[int, ...] | None = axes_tup[0] if len(axes_tup) == 1 else axes_tup
            elif isinstance(red_raw_axes, int):
                red_ax_arg = red_raw_axes
            else:
                red_ax_arg = None
            return base.execute_op(short_op, args[0], axis=red_ax_arg, keepdims=keep)
        if not _has_execute_op_backend(base):
            raise RuntimeError("Active compiler backend does not implement execute_op.")
        return base.execute_op(op_type, *args, **kwargs)


ZERO_JAX_INTERPRETER_BACKEND = ZeroJaxInterpreterBackend()


def _normalize_ir_shape(
    raw_shape: Sequence[int | str | ShapeDim | ComparableProtocol | SymbolicNodeProtocol | SymbolicIntWrapperProtocol] | None,
) -> tuple[int | str, ...]:
    """Normalize a shape metadata sequence into ``tuple[int | str, ...]`` accepted by ``LogicalNode``.

    Args:
        raw_shape: Raw shape metadata sequence or ``None``.

    Returns:
        tuple[int | str, ...]: Tuple of integer or string symbolic dimensions.
    """
    if raw_shape is None:
        return ()
    return tuple(d if isinstance(d, int) and not isinstance(d, builtins.bool) else str(d) for d in raw_shape)


def _has_known_shape(graph: LogicalGraph, node_id: str) -> builtins.bool:
    """Return ``True`` when ``node_id`` carries an explicit ``shape_metadata`` or ``input_specs`` entry.

    Args:
        graph: Enclosing logical graph.
        node_id: Node or input identifier.

    Returns:
        bool: ``True`` if shape metadata is explicitly recorded for ``node_id``.
    """
    return (node_id in graph.nodes and graph.nodes[node_id].shape_metadata is not None) or node_id in graph.input_specs


def _lookup_shape(graph: LogicalGraph, node_id: str) -> tuple[int | str, ...]:
    """Resolve the known shape tuple for ``node_id`` from ``graph.nodes`` or ``graph.input_specs``.

    Args:
        graph: Enclosing logical graph.
        node_id: Node or input identifier.

    Returns:
        tuple[int | str, ...]: Known shape tuple (or ``()`` if unknown).
    """
    if node_id in graph.nodes:
        sm = graph.nodes[node_id].shape_metadata
        if sm is not None:
            return _normalize_ir_shape(sm)
    if node_id in graph.input_specs:
        return _normalize_ir_shape(graph.input_specs[node_id].shape)
    return ()


def canonicalize_graph_for_onnx(graph: LogicalGraph) -> LogicalGraph:
    """Rewrite compiler AD helper nodes (``Negative``, ``BroadcastLike``, ``BroadcastReduce``, etc.) into canonical ONNX.

    Args:
        graph: Mutable or freshly differentiated ``LogicalGraph``.

    Returns:
        LogicalGraph: New ``LogicalGraph`` containing only canonical ONNX-grounded nodes.
    """
    out_graph = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=[],
        input_specs=dict(graph.input_specs),
        initializers=dict(graph.initializers),
    )
    remap: dict[str, str] = {}

    def _emit_const(val: float, shape: tuple[int | str, ...]) -> str:
        """Insert a scalar/shaped ``Constant`` node into ``out_graph``.

        Args:
            val: Scalar float constant.
            shape: Shape metadata tuple.

        Returns:
            str: Emitted constant node ID.
        """
        cid = f"canon_const_{uuid.uuid4().hex[:8]}"
        out_graph.nodes[cid] = LogicalNode(
            id=cid,
            op_type="Constant",
            domain="ai.onnx",
            inputs=[],
            attributes={"value": val},
            shape_metadata=shape,
        )
        return cid

    for node in topological_sort(graph):
        op = node.op_type
        if op == "Input":
            if node.id not in out_graph.inputs:
                out_graph.inputs.append(node.id)
            continue

        mapped_ins = [remap.get(inp, inp) for inp in node.inputs]
        node_shape: tuple[int | str, ...] = _normalize_ir_shape(node.shape_metadata) if node.shape_metadata is not None else ()

        if op == "StopGradient" and mapped_ins:
            if node.id in graph.outputs:
                out_graph.nodes[node.id] = LogicalNode(
                    id=node.id,
                    op_type="Identity",
                    domain="ai.onnx",
                    inputs=[mapped_ins[0]],
                    attributes={},
                    shape_metadata=node_shape,
                )
            else:
                remap[node.id] = mapped_ins[0]
            continue

        if op == "BroadcastLike" and len(mapped_ins) >= 2:
            src_id, tgt_id = mapped_ins[0], mapped_ins[1]
            tgt_shape = _lookup_shape(out_graph, tgt_id) or node_shape
            zero_id = _emit_const(0.0, ())
            mul_id = f"canon_bcast_zero_{uuid.uuid4().hex[:8]}"
            out_graph.nodes[mul_id] = LogicalNode(
                id=mul_id,
                op_type="Mul",
                domain="ai.onnx",
                inputs=[tgt_id, zero_id],
                attributes={},
                shape_metadata=tgt_shape,
            )
            out_graph.nodes[node.id] = LogicalNode(
                id=node.id,
                op_type="Add",
                domain="ai.onnx",
                inputs=[mul_id, src_id],
                attributes={},
                shape_metadata=tgt_shape,
            )
            continue

        if op in ("BroadcastReduce", "BroadcastAlign") and len(mapped_ins) >= 2:
            cot_id, tgt_id = mapped_ins[0], mapped_ins[1]
            if not _has_known_shape(out_graph, tgt_id) and node.shape_metadata is None:
                remap[node.id] = cot_id
                continue
            cot_shape = _lookup_shape(out_graph, cot_id)
            tgt_shape = _lookup_shape(out_graph, tgt_id) or node_shape
            cur_id = cot_id
            cur_shape = list(cot_shape)
            lead_extra = len(cur_shape) - len(tgt_shape)
            if lead_extra > 0:
                lead_axes = list(range(lead_extra))
                cur_shape = cur_shape[lead_extra:]
                red_id = f"canon_bred_lead_{uuid.uuid4().hex[:8]}"
                out_graph.nodes[red_id] = LogicalNode(
                    id=red_id,
                    op_type="ReduceSum",
                    domain="ai.onnx",
                    inputs=[cur_id],
                    attributes={"axes": lead_axes, "keepdims": 0},
                    shape_metadata=tuple(cur_shape),
                )
                cur_id = red_id
            unit_axes = [ax for ax, (cd, td) in enumerate(zip(cur_shape, tgt_shape)) if td == 1 and cd != 1]
            if unit_axes:
                for ax in unit_axes:
                    cur_shape[ax] = 1
                keep_id = f"canon_bred_keep_{uuid.uuid4().hex[:8]}"
                out_graph.nodes[keep_id] = LogicalNode(
                    id=keep_id,
                    op_type="ReduceSum",
                    domain="ai.onnx",
                    inputs=[cur_id],
                    attributes={"axes": unit_axes, "keepdims": 1},
                    shape_metadata=tuple(cur_shape),
                )
                cur_id = keep_id
            if cur_id == cot_id:
                out_graph.nodes[node.id] = LogicalNode(
                    id=node.id,
                    op_type="Identity",
                    domain="ai.onnx",
                    inputs=[cot_id],
                    attributes={},
                    shape_metadata=tgt_shape,
                )
            else:
                remap[node.id] = cur_id
            continue

        if op == "ZerosLike" and mapped_ins:
            tgt_id = mapped_ins[0]
            tgt_shape = _lookup_shape(out_graph, tgt_id) or node_shape
            zero_id = _emit_const(0.0, ())
            out_graph.nodes[node.id] = LogicalNode(
                id=node.id,
                op_type="Mul",
                domain="ai.onnx",
                inputs=[tgt_id, zero_id],
                attributes={},
                shape_metadata=tgt_shape,
            )
            continue

        if op == "OnesLike" and mapped_ins:
            tgt_id = mapped_ins[0]
            tgt_shape = _lookup_shape(out_graph, tgt_id) or node_shape
            zero_id = _emit_const(0.0, ())
            one_id = _emit_const(1.0, ())
            z_id = f"canon_ones_z_{uuid.uuid4().hex[:8]}"
            out_graph.nodes[z_id] = LogicalNode(
                id=z_id,
                op_type="Mul",
                domain="ai.onnx",
                inputs=[tgt_id, zero_id],
                attributes={},
                shape_metadata=tgt_shape,
            )
            out_graph.nodes[node.id] = LogicalNode(
                id=node.id,
                op_type="Add",
                domain="ai.onnx",
                inputs=[z_id, one_id],
                attributes={},
                shape_metadata=tgt_shape,
            )
            continue

        new_op = _SIMPLE_OP_RENAMES.get(op, op)
        new_attrs: dict[str, AttributeValue] = dict(node.attributes)
        resolved_shape: tuple[int | str, ...] | None = _normalize_ir_shape(node.shape_metadata) if node.shape_metadata is not None else None

        if new_op == "Transpose" and ("axes" in new_attrs or "dims" in new_attrs):
            raw_ax = new_attrs.pop("axes", new_attrs.pop("dims", None))
            if isinstance(raw_ax, Sequence) and not isinstance(raw_ax, (str, bytes)):
                new_attrs["perm"] = [int(a) for a in raw_ax if isinstance(a, int)]
        elif new_op == "ExpandDims":
            new_op = "Unsqueeze"
            raw_ax = new_attrs.pop("axis", new_attrs.pop("axes", 0))
            in_sh = _lookup_shape(out_graph, mapped_ins[0]) if mapped_ins else ()
            out_rk = len(in_sh) + (1 if isinstance(raw_ax, int) else (len(raw_ax) if isinstance(raw_ax, Sequence) else 1))
            ax_list = [raw_ax] if isinstance(raw_ax, int) else ([int(a) for a in raw_ax if isinstance(a, int)] if isinstance(raw_ax, Sequence) else [0])
            new_attrs["axes"] = sorted(a if a >= 0 else out_rk + a for a in ax_list)
        elif new_op == "Squeeze" and "axis" in new_attrs:
            raw_ax = new_attrs.pop("axis")
            in_sh = _lookup_shape(out_graph, mapped_ins[0]) if mapped_ins else ()
            rk = len(in_sh)
            ax_list = [raw_ax] if isinstance(raw_ax, int) else ([int(a) for a in raw_ax if isinstance(a, int)] if isinstance(raw_ax, Sequence) else [])
            if ax_list:
                new_attrs["axes"] = sorted(a if a >= 0 else rk + a for a in ax_list)
        elif new_op == "Sum" and ("axis" in new_attrs or "axes" in new_attrs or "keepdims" in new_attrs):
            new_op = "ReduceSum"
            raw_ax = new_attrs.pop("axis", new_attrs.pop("axes", None))
            keep = builtins.bool(new_attrs.pop("keepdims", False))
            new_attrs["keepdims"] = 1 if keep else 0
            if isinstance(raw_ax, int):
                in_sh = _lookup_shape(out_graph, mapped_ins[0]) if mapped_ins else ()
                rk = len(in_sh)
                new_attrs["axes"] = [raw_ax if raw_ax >= 0 else rk + raw_ax]
            elif isinstance(raw_ax, Sequence) and not isinstance(raw_ax, (str, bytes)):
                in_sh = _lookup_shape(out_graph, mapped_ins[0]) if mapped_ins else ()
                rk = len(in_sh)
                new_attrs["axes"] = sorted(int(a) if int(a) >= 0 else rk + int(a) for a in raw_ax if isinstance(a, int))
        elif new_op == "Identity":
            new_attrs = {}
        elif new_op == "Reshape" and len(mapped_ins) == 1 and node.shape_metadata is not None:
            sm_ints = [int(d) for d in node.shape_metadata if isinstance(d, int) and not isinstance(d, builtins.bool) and d >= 0]
            if len(sm_ints) == len(node.shape_metadata) and len(sm_ints) > 0:
                new_attrs["shape"] = sm_ints

        if new_op == "ReduceSum" and node.id.startswith("unbcast_") and mapped_ins and node_shape:
            unbcast_in_sh = _lookup_shape(out_graph, mapped_ins[0])
            if unbcast_in_sh == node_shape:
                remap[node.id] = mapped_ins[0]
                continue

        if new_op == "Transpose" and mapped_ins:
            t_in_sh = _lookup_shape(out_graph, mapped_ins[0])
            if t_in_sh:
                raw_perm_attr = new_attrs.get("perm")
                perm_seq = [int(a) for a in raw_perm_attr if isinstance(a, int)] if isinstance(raw_perm_attr, Sequence) and not isinstance(raw_perm_attr, (str, bytes)) else list(reversed(range(len(t_in_sh))))
                if len(perm_seq) == len(t_in_sh):
                    resolved_shape = tuple(t_in_sh[p] for p in perm_seq)
        elif new_op == "MatMul" and len(mapped_ins) == 2:
            m_lhs_sh = _lookup_shape(out_graph, mapped_ins[0])
            m_rhs_sh = _lookup_shape(out_graph, mapped_ins[1])
            if len(m_lhs_sh) >= 2 and len(m_rhs_sh) >= 2:
                resolved_shape = (*m_lhs_sh[:-1], m_rhs_sh[-1])

        out_graph.nodes[node.id] = LogicalNode(
            id=node.id,
            op_type=new_op,
            domain="ai.onnx" if node.domain in ("", "ai.onnx", "ai.custom") else node.domain,
            inputs=mapped_ins,
            outputs=list(node.outputs),
            attributes=new_attrs,
            shape_metadata=resolved_shape,
            dtype=node.dtype,
            output_specs=list(node.output_specs),
            subgraphs=dict(node.subgraphs),
        )

    out_graph.outputs = [remap.get(oid, oid) for oid in graph.outputs]
    return out_graph


def _is_float_or_complex_dtype_name(dt_str: str) -> bool:
    """Return ``True`` if ``dt_str`` denotes a floating-point or complex dtype.

    Args:
        dt_str: Lowercase or raw dtype identifier string.

    Returns:
        bool: ``True`` for float, bfloat, or complex dtypes.
    """
    low = dt_str.lower()
    return "float" in low or "complex" in low or "bfloat" in low


def _is_differentiable_value_node(graph: LogicalGraph, node_id: str) -> bool:
    """Return ``True`` if ``node_id`` in ``graph`` carries a floating-point or complex tensor value.

    Args:
        graph: Enclosing ``LogicalGraph``.
        node_id: Source node or input identifier.

    Returns:
        bool: ``True`` if ``node_id`` is differentiable (float/bfloat/complex).
    """
    in_spec = graph.input_specs.get(node_id)
    if in_spec is not None and in_spec.dtype is not None:
        return _is_float_or_complex_dtype_name(str(in_spec.dtype.value))
    src = graph.nodes.get(node_id)
    if src is None:
        return True
    if src.op_type in _NON_DIFF_BOOL_INT_OPS:
        return False
    if src.op_type == "Cast":
        to_val = src.attributes.get("to")
        if isinstance(to_val, int) and not isinstance(to_val, bool):
            return to_val in _FLOAT_OR_COMPLEX_ONNX_CODES
        dt_attr = src.attributes.get("dtype")
        if dt_attr is not None:
            return _is_float_or_complex_dtype_name(str(dt_attr))
    if src.dtype is not None:
        return _is_float_or_complex_dtype_name(str(src.dtype.value))
    if src.output_specs and src.output_specs[0].dtype is not None:
        return _is_float_or_complex_dtype_name(str(src.output_specs[0].dtype.value))
    return True


def prepare_graph_for_ad(graph: LogicalGraph) -> LogicalGraph:
    """Lower ``Identity`` and ``Cast`` nodes into AD-ready primitives for ``grad_proven`` and ``jvp_proven``.

    Float-to-float ``Cast`` and ``Identity`` lower to ``Add(x, Constant(0.0))`` (exact identity Jacobian
    supporting arbitrary-order AD), whereas integer/boolean ``Cast`` nodes are isolated inside ``StopGradient``
    wrappers so primal values evaluate accurately with zero derivative.

    Args:
        graph: Canonicalized forward ``LogicalGraph``.

    Returns:
        LogicalGraph: Cloned ``LogicalGraph`` ready for symbolic differentiation.
    """
    ad_graph = LogicalGraph(
        name=graph.name,
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        input_specs=dict(graph.input_specs),
        initializers=dict(graph.initializers),
    )
    for node in topological_sort(graph):
        if node.op_type == "Identity" and node.inputs:
            z_id = f"ad_zero_{uuid.uuid4().hex[:8]}"
            ad_graph.nodes[z_id] = LogicalNode(
                id=z_id,
                op_type="Constant",
                domain="ai.onnx",
                attributes={"value": 0.0},
                shape_metadata=(),
            )
            ad_graph.nodes[node.id] = LogicalNode(
                id=node.id,
                op_type="Add",
                domain="ai.onnx",
                inputs=[node.inputs[0], z_id],
                attributes={},
                shape_metadata=node.shape_metadata,
                dtype=node.dtype,
                output_specs=list(node.output_specs),
            )
            continue

        if node.op_type == "Cast" and node.inputs:
            src_id = node.inputs[0]
            to_val = node.attributes.get("to")
            dt_attr = node.attributes.get("dtype")
            if isinstance(to_val, int) and not isinstance(to_val, bool):
                target_is_float = to_val in _FLOAT_OR_COMPLEX_ONNX_CODES
            elif dt_attr is not None:
                target_is_float = _is_float_or_complex_dtype_name(str(dt_attr))
            else:
                target_is_float = True

            if target_is_float and _is_differentiable_value_node(graph, src_id):
                z_id = f"ad_cast_zero_{uuid.uuid4().hex[:8]}"
                ad_graph.nodes[z_id] = LogicalNode(
                    id=z_id,
                    op_type="Constant",
                    domain="ai.onnx",
                    attributes={"value": 0.0},
                    shape_metadata=(),
                )
                ad_graph.nodes[node.id] = LogicalNode(
                    id=node.id,
                    op_type="Add",
                    domain="ai.onnx",
                    inputs=[src_id, z_id],
                    attributes={},
                    shape_metadata=node.shape_metadata,
                    dtype=node.dtype,
                    output_specs=list(node.output_specs),
                )
            else:
                sg_in_id = f"ad_cast_sgin_{uuid.uuid4().hex[:8]}"
                cast_mid_id = f"ad_cast_mid_{uuid.uuid4().hex[:8]}"
                ad_graph.nodes[sg_in_id] = LogicalNode(
                    id=sg_in_id,
                    op_type="StopGradient",
                    domain="ai.onnx",
                    inputs=[src_id],
                    attributes={},
                    shape_metadata=_lookup_shape(ad_graph, src_id),
                )
                ad_graph.nodes[cast_mid_id] = LogicalNode(
                    id=cast_mid_id,
                    op_type="Cast",
                    domain="ai.onnx",
                    inputs=[sg_in_id],
                    attributes=dict(node.attributes),
                    shape_metadata=node.shape_metadata,
                    dtype=node.dtype,
                    output_specs=list(node.output_specs),
                )
                ad_graph.nodes[node.id] = LogicalNode(
                    id=node.id,
                    op_type="StopGradient",
                    domain="ai.onnx",
                    inputs=[cast_mid_id],
                    attributes={},
                    shape_metadata=node.shape_metadata,
                    dtype=node.dtype,
                    output_specs=list(node.output_specs),
                )
            continue

        ad_graph.nodes[node.id] = LogicalNode(
            id=node.id,
            op_type=node.op_type,
            domain=node.domain,
            inputs=list(node.inputs),
            outputs=list(node.outputs),
            attributes=dict(node.attributes),
            shape_metadata=node.shape_metadata,
            dtype=node.dtype,
            output_specs=list(node.output_specs),
            subgraphs=dict(node.subgraphs),
        )
    return ad_graph


def inline_subgraph_into_active_trace(
    subgraph: LogicalGraph,
    input_id_map: Mapping[str, str],
    prefix: str = "inline",
) -> dict[str, str]:
    """Canonicalize ``subgraph`` and inline its nodes into the currently active outer ``LogicalGraph``.

    Args:
        subgraph: Inner traced or differentiated ``LogicalGraph``.
        input_id_map: Mapping from ``subgraph`` input IDs to outer active graph node IDs.
        prefix: Identifier prefix used to ensure fresh SSA node IDs in the outer graph.

    Returns:
        dict[str, str]: Complete mapping from ``subgraph`` node/output IDs to outer graph node IDs.
    """
    canon = canonicalize_graph_for_onnx(subgraph)
    uid = f"{prefix}_{uuid.uuid4().hex[:6]}"
    id_map: dict[str, str] = dict(input_id_map)

    for node in topological_sort(canon):
        new_id = f"{uid}_{node.id}"
        new_inputs = [id_map.get(inp, inp) for inp in node.inputs]
        new_outputs = [f"{uid}_{oid}" for oid in node.outputs] if len(node.outputs) > 1 else []
        cloned = LogicalNode(
            id=new_id,
            op_type=node.op_type,
            domain=node.domain,
            inputs=new_inputs,
            outputs=new_outputs,
            attributes=dict(node.attributes),
            shape_metadata=node.shape_metadata,
            dtype=node.dtype,
            output_specs=list(node.output_specs),
            subgraphs=dict(node.subgraphs),
        )
        _tracer.add_node(cloned)
        id_map[node.id] = new_id
        for old_oid, new_oid in zip(node.outputs, new_outputs):
            id_map[old_oid] = new_oid

    return id_map


def _is_shaped_scalar_constant(n: LogicalNode) -> bool:
    """Check whether ``n`` is a scalar ``Constant`` carrying non-empty concrete ``shape_metadata``.

    Args:
        n: Candidate ``LogicalNode``.

    Returns:
        bool: ``True`` if ``n`` should evaluate via ``ConstantOfShape`` to preserve tensor rank.
    """
    sh = n.shape_metadata
    return n.op_type == "Constant" and sh is not None and len(sh) > 0 and isinstance(n.attributes.get("value"), (int, float, builtins.bool)) and builtins.all(isinstance(d, int) and not isinstance(d, builtins.bool) for d in sh)


def evaluate_jax_graph(
    graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
    inputs: Mapping[str, InterpreterValue | OpValue],
) -> dict[str, InterpreterValue]:
    """Evaluate a traced or proven ``LogicalGraph`` using ``ZERO_JAX_INTERPRETER_BACKEND``.

    Args:
        graph: ``LogicalGraph`` or ``ProvenGraph`` to evaluate.
        inputs: Mapping from input node IDs to backend arrays or scalar values.

    Returns:
        dict[str, InterpreterValue]: Mapping from graph output node IDs to evaluated values.
    """
    _ = as_eval_value
    raw_g = graph.graph if isinstance(graph, ProvenGraph) else graph
    if builtins.any(builtins.bool(n.subgraphs) or _is_shaped_scalar_constant(n) for n in raw_g.nodes.values()):
        eval_g = LogicalGraph(
            name=raw_g.name,
            inputs=list(raw_g.inputs),
            outputs=list(raw_g.outputs),
            input_specs=dict(raw_g.input_specs),
            initializers=dict(raw_g.initializers),
        )
        for nid, n in raw_g.nodes.items():
            is_shaped_const = _is_shaped_scalar_constant(n)
            merged_attrs: dict[str, AttributeValue] = {**n.attributes, **n.subgraphs} if n.subgraphs else dict(n.attributes)
            if is_shaped_const:
                merged_attrs["shape"] = [int(str(d)) for d in (n.shape_metadata or ())]
            eval_g.nodes[nid] = LogicalNode(
                id=n.id,
                op_type="ConstantOfShape" if is_shaped_const else n.op_type,
                domain=n.domain,
                inputs=list(n.inputs),
                outputs=list(n.outputs),
                attributes=merged_attrs,
                shape_metadata=n.shape_metadata,
                dtype=n.dtype,
                output_specs=list(n.output_specs),
                subgraphs=dict(n.subgraphs),
            )
        return evaluate_graph(eval_g, inputs, backend=ZERO_JAX_INTERPRETER_BACKEND)
    return evaluate_graph(graph, inputs, backend=ZERO_JAX_INTERPRETER_BACKEND)


__all__ = [
    "ZERO_JAX_INTERPRETER_BACKEND",
    "ZeroJaxInterpreterBackend",
    "canonicalize_graph_for_onnx",
    "evaluate_jax_graph",
    "inline_subgraph_into_active_trace",
    "prepare_graph_for_ad",
]
