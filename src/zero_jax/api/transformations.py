"""Transformations for zero_jax."""

from __future__ import annotations

import contextlib
import functools
import typing
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import ClassVar, Concatenate, Generic, Literal, TypeGuard, TypeVar

import ml_switcheroo_compiler
import ml_switcheroo_compiler.ops as compiler_ops
import ml_switcheroo_compiler.ops.control_flow as cf
from ml_switcheroo_compiler import Tensor
from ml_switcheroo_compiler.core.config import config as _core_config
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.shape import ShapeDim
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_compiler.transforms.autodiff import grad as ir_grad
from ml_switcheroo_compiler.transforms.autodiff import grad_proven
from ml_switcheroo_ir import (
    DType,
    FullyVerifiedPhase,
    LogicalGraph,
    Ok,
    ProvenGraph,
    TensorSpec,
)

import zero_jax._compiler_proxy_ops as ops
from zero_jax._algebra.pipeline import (
    FrozenLogicalGraph,
    freeze_jax_graph,
    optimize_proven_jax_graph,
    prove_jax_graph_acyclic,
    prove_jax_graph_fully_verified,
)
from zero_jax._config_internal import config as _internal_config
from zero_jax._proxy._canonical import emit_canonical_node, is_traced_call
from zero_jax._types import (
    ArrayProtocol,
    AxisSpec,
    CustomStateMappingProtocol,
    NamedProtocol,
    P,
    PyTree,
    R,
    ShapeTuple,
    StatefulProtocol,
    SymbolicShapeTuple,
    VariadicCallable,
    as_variadic_callable,
    call_pytree_target,
    invoke_pytree_callable,
    is_pytree_target,
)
from zero_jax.api._graph_eval import (
    canonicalize_graph_for_onnx,
    evaluate_jax_graph,
    inline_subgraph_into_active_trace,
    prepare_graph_for_ad,
)
from zero_jax.lax.control_flow import (
    _ACTIVE_AXIS_FRAMES,
    _CollectiveAxisFrame,
    enter_grad_trace,
    exit_grad_trace,
    get_stop_gradient_sources,
)
from zero_jax.numpy import moveaxis, ones_like, stack, zeros
from zero_jax.numpy.lax_numpy import _to_tensor, _wrap, ndarray
from zero_jax.sharding import Sharding
from zero_jax.stages import Lowered, Traced, TypedLowered, TypedTraced
from zero_jax.tree_util import tree_flatten, tree_map, tree_unflatten
from zero_jax.tree_util.pytree import PyTreeDef

_ParamT = TypeVar("_ParamT", bound=PyTree)
_Arg0T = TypeVar("_Arg0T", bound=PyTree)
_Arg1T = TypeVar("_Arg1T", bound=PyTree)
_Arg2T = TypeVar("_Arg2T", bound=PyTree)
_Arg3T = TypeVar("_Arg3T", bound=PyTree)
_ValT = TypeVar("_ValT", bound=PyTree)
_AuxT = TypeVar("_AuxT", bound=PyTree)


def _narrow_return_to_callable(val: PyTree, fn: Callable[P, R]) -> TypeGuard[R]:
    """Narrow a reconstructed ``PyTree`` result back to ``fn``'s return type ``R``.

    Args:
        val: Reconstructed PyTree output.
        fn: Original target callable supplying return type ``R``.

    Returns:
        TypeGuard[R]: ``True`` when ``fn`` is a valid callable target.
    """
    _ = val
    return is_pytree_target(fn)


def _unflatten_for_callable(fn: Callable[P, R], treedef: PyTreeDef, leaves: Sequence[PyTree]) -> R:
    """Unflatten ``leaves`` under ``treedef`` as ``fn``'s return type ``R``.

    Args:
        fn: Target callable supplying return type ``R``.
        treedef: Output PyTree structure definition.
        leaves: Evaluated or symbolic output leaves.

    Returns:
        R: Reconstructed output matching ``fn``.
    """
    reconstructed = tree_unflatten(treedef, list(leaves))
    if not _narrow_return_to_callable(reconstructed, fn):
        raise TypeError("Unflattened PyTree failed return-type witness check.")
    return reconstructed


def _unflatten_pos_and_kw(treedef: PyTreeDef, leaves: Sequence[PyTree]) -> tuple[list[PyTree], dict[str, PyTree]]:
    """Unflatten ``leaves`` produced from ``tree_flatten((pos_args, kw_args))`` into ``(list, dict)``.

    Args:
        treedef: Structure definition of ``(pos_args, kw_args)``.
        leaves: Substituted leaf sequence.

    Returns:
        tuple[list[PyTree], dict[str, PyTree]]: Reconstructed positional list and keyword dict.
    """
    pair = tree_unflatten(treedef, list(leaves))
    if isinstance(pair, tuple) and len(pair) == 2:
        raw_pos, raw_kw = pair
        pos_out = list(raw_pos) if isinstance(raw_pos, (list, tuple)) else [raw_pos]
        kw_out = {str(k): v for k, v in raw_kw.items()} if isinstance(raw_kw, Mapping) else {}
        return pos_out, kw_out
    return [], {}


class ShapedArray:
    """Wrapper containing abstract shape and dtype information.

    Attributes:
        shape: The shape tuple of the array.
        dtype: The dtype of the array.
    """

    def __init__(self, shape: SymbolicShapeTuple, dtype: DType | CompilerDType | str) -> None:
        """Initialize ``ShapedArray``.

        Args:
            shape: The shape tuple of the array.
            dtype: The dtype of the array.
        """
        self.shape = shape
        self.dtype = dtype


def _resolve_compiler_dtype(raw_dt: PyTree) -> CompilerDType:
    """Resolve an abstract or concrete dtype descriptor into a ``CompilerDType``.

    Args:
        raw_dt: ``CompilerDType``, ``DType``, ``NamedProtocol``, string, or Python type.

    Returns:
        CompilerDType: Canonical compiler ``DType``.
    """
    if isinstance(raw_dt, CompilerDType):
        return raw_dt
    raw_name = raw_dt.name if isinstance(raw_dt, NamedProtocol) else (raw_dt.__name__ if isinstance(raw_dt, type) else str(raw_dt))
    cleaned = raw_name.strip().lower().removeprefix("dtype.")
    for member in CompilerDType:
        if member.value == cleaned:
            return member
    return CompilerDType.Float32


def _to_ir_dtype(comp_dt: CompilerDType) -> DType:
    """Convert a ``CompilerDType`` to an ``ml_switcheroo_ir.DType`` enum value.

    Args:
        comp_dt: Compiler ``DType`` instance.

    Returns:
        DType: IR ``DType`` enum member.
    """
    for member in DType:
        if member.value == comp_dt.value:
            return member
    return DType.float32


def _register_graph_input(
    graph: LogicalGraph,
    in_id: str,
    shape: Sequence[ShapeDim],
    comp_dt: CompilerDType,
    device: PyTree = None,
) -> ndarray:
    """Register ``in_id`` in ``graph.inputs`` and ``graph.input_specs`` and return a traced ``ndarray``.

    Args:
        graph: Active tracing ``LogicalGraph``.
        in_id: Unique input node ID.
        shape: Input shape preserving symbolic dimension tokens.
        comp_dt: Input compiler ``DType``.
        device: Optional device descriptor.

    Returns:
        ndarray: Symbolic ``ProxyTensor``-backed ``ndarray``.
    """
    norm_spec_shape: tuple[int | str, ...] = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in shape)
    graph.inputs.append(in_id)
    graph.input_specs[in_id] = TensorSpec(shape=norm_spec_shape, dtype=_to_ir_dtype(comp_dt))
    proxy = ProxyTensor(id=in_id, shape=tuple(shape), dtype=comp_dt.value)
    dev_val = device if isinstance(device, str) or device is None else None
    return ndarray(Tensor(data=proxy, config=TensorConfig(shape=tuple(shape), dtype=comp_dt, device=dev_val)))


def _ensure_in_graph_nodes(graph: LogicalGraph, out_t: Tensor) -> tuple[str, Tensor]:
    """Ensure ``out_t`` corresponds to an operation node in ``graph.nodes`` (emitting ``Identity`` for pass-through inputs).

    Args:
        graph: Active tracing ``LogicalGraph``.
        out_t: Traced or constant output ``Tensor``.

    Returns:
        tuple[str, Tensor]: ``(node_id, tensor)`` guaranteed to exist in ``graph.nodes``.
    """
    ids, _, _ = TracingNodeBuilder.extract_proxy_inputs([out_t])
    oid = ids[0] if isinstance(ids[0], str) else str(ids[0][0])
    if oid not in graph.nodes:
        ident_t = emit_canonical_node("Identity", [out_t], {}, out_t.shape, out_t.dtype)
        ident_id = ident_t.data.id if isinstance(ident_t.data, ProxyTensor) else oid
        return ident_id, ident_t
    return oid, out_t


class _JitWrapped(Generic[P, R]):
    """Callable wrapper produced by :func:`jit` supporting ``.trace()``, ``.lower()``, and trace hooks."""

    _trace_hooks: ClassVar[list[Callable[[VariadicCallable[PyTree], PyTree], None]]] = []

    def __init__(
        self,
        fun: Callable[P, R],
        exec_fn: Callable[P, R],
        compile_fn: Callable[P, None] | None = None,
    ) -> None:
        """Initialize ``_JitWrapped``.

        Args:
            fun: Original Python callable.
            exec_fn: Compiled execution callable.
            compile_fn: Optional trace-only compilation callable used by ``.trace()`` and ``.lower()``.
        """
        self._fun: Callable[P, R] = fun
        self._variadic_fun: VariadicCallable[PyTree] = as_variadic_callable(fun)
        self._exec_fn: Callable[P, R] = exec_fn
        self._compile_fn: Callable[P, None] | None = compile_fn
        self.trace_count: int = 0
        self._last_frozen_graph: FrozenLogicalGraph | None = None
        self._last_proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None
        functools.update_wrapper(self, fun)

    @classmethod
    def register_trace_hook(cls, hook: Callable[[VariadicCallable[PyTree], PyTree], None]) -> None:
        """Register a callback invoked whenever a JIT-wrapped function traces a new signature.

        Args:
            hook: Callback taking ``(fun, cache_key)``.
        """
        cls._trace_hooks.append(hook)

    @classmethod
    def clear_trace_hooks(cls) -> None:
        """Remove all registered JIT trace notification callbacks."""
        cls._trace_hooks.clear()

    def _notify_trace(self, cache_key: PyTree) -> None:
        """Increment ``self.trace_count`` and notify all registered trace hooks.

        Args:
            cache_key: Abstract signature key that triggered compilation.
        """
        self.trace_count += 1
        for hook in self._trace_hooks:
            hook(self._variadic_fun, cache_key)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Execute the JIT-compiled function.

        Args:
            *args: Positional arguments matching ``P``.
            **kwargs: Keyword arguments matching ``P``.

        Returns:
            R: Evaluated output.
        """
        if bool(_internal_config.read("jax_disable_jit")):
            return self._fun(*args, **kwargs)
        return self._exec_fn(*args, **kwargs)

    @typing.overload
    def trace(self) -> TypedTraced[P, R]:
        """Overload for :meth:`trace` inspecting the most recently traced stage without re-tracing.

        Returns:
            TypedTraced[P, R]: Cached ``TypedTraced`` stage witness.
        """

    @typing.overload
    def trace(self, *args: P.args, **kwargs: P.kwargs) -> TypedTraced[P, R]:
        """Overload for :meth:`trace` tracing ``self`` on sample arguments.

        Args:
            *args: Sample positional arguments.
            **kwargs: Sample keyword arguments.

        Returns:
            TypedTraced[P, R]: ``TypedTraced`` stage witness.
        """

    def trace(self, *args: PyTree, **kwargs: PyTree) -> TypedTraced[P, R]:
        """Return a :class:`zero_jax.stages.TypedTraced` stage for sample arguments.

        Args:
            *args: Sample positional arguments.
            **kwargs: Sample keyword arguments.

        Returns:
            TypedTraced[P, R]: ``stages.Traced`` witness carrying ``FrozenLogicalGraph`` and ``ProvenGraph[FullyVerifiedPhase]``.
        """
        if args or kwargs:
            if self._compile_fn is not None:
                as_variadic_callable(self._compile_fn)(*args, **kwargs)
            else:
                _ = as_variadic_callable(self._exec_fn)(*args, **kwargs)
        return TypedTraced(
            fun=self._exec_fn,
            frozen_graph=self._last_frozen_graph,
            proven_graph=self._last_proven_graph,
        )

    def lower(self, *args: P.args, **kwargs: P.kwargs) -> TypedLowered[P, R]:
        """Return a :class:`zero_jax.stages.TypedLowered` stage for sample arguments.

        Args:
            *args: Sample positional arguments.
            **kwargs: Sample keyword arguments.

        Returns:
            TypedLowered[P, R]: ``stages.Lowered`` witness carrying ``FrozenLogicalGraph`` and ``ProvenGraph[FullyVerifiedPhase]``.
        """
        return self.trace(*args, **kwargs).lower()


def _reduce_grad_to_shape(grad_arr: ndarray, target_shape: SymbolicShapeTuple) -> ndarray:
    """Sum out any broadcasted dimensions of ``grad_arr`` so its shape matches ``target_shape``.

    Args:
        grad_arr: Raw gradient array from backward evaluation.
        target_shape: Shape of the primal input leaf.

    Returns:
        ndarray: Gradient array matching ``target_shape``.
    """
    while len(grad_arr.shape) > len(target_shape):
        grad_arr = grad_arr.sum(axis=0)
    for ax, (g_dim, t_dim) in enumerate(zip(grad_arr.shape, target_shape)):
        if t_dim == 1 and isinstance(g_dim, int) and g_dim > 1:
            grad_arr = grad_arr.sum(axis=ax, keepdims=True)
    return grad_arr


def _resolve_leaf_axes(tree: PyTree, axes_spec: PyTree) -> list[int | None]:
    """Resolve per-leaf axis specifications for ``tree`` given a scalar, sequence, or PyTree ``axes_spec``.

    Args:
        tree: Input or output PyTree.
        axes_spec: Axis specification (`int`, `None`, tuple/list, or mapping/State PyTree).

    Returns:
        list[int | None]: Flat list of axis specs aligned with ``tree_flatten(tree)[0]``.
    """
    if axes_spec is None or isinstance(axes_spec, int):
        return [axes_spec for _ in tree_flatten(tree)[0]]
    if isinstance(axes_spec, (tuple, list)) and isinstance(tree, (tuple, list)):
        seq_axes: list[int | None] = []
        for sub_t, sub_a in zip(tree, axes_spec):
            seq_axes.extend(_resolve_leaf_axes(sub_t, sub_a))
        return seq_axes
    if isinstance(axes_spec, CustomStateMappingProtocol) and isinstance(tree, CustomStateMappingProtocol):
        map_axes: list[int | None] = []
        spec_keys = set(axes_spec.keys())
        for k in sorted(tree.keys()):
            sub_ax = axes_spec[k] if k in spec_keys else 0
            map_axes.extend(_resolve_leaf_axes(tree[k], sub_ax))
        return map_axes
    return [0 for _ in tree_flatten(tree)[0]]


def jit(
    fun: Callable[P, R],
    in_shardings: Sharding | Sequence[Sharding | None] | None = None,
    out_shardings: Sharding | Sequence[Sharding | None] | None = None,
    static_argnums: int | Sequence[int] | None = None,
    compiler_options: dict[str, str | int | float | bool] | None = None,
    donate_argnames: str | Sequence[str] | None = None,
    static_argnames: str | Sequence[str] | None = None,
    device: str | None = None,
    inline: bool = False,
    keep_unused: bool = False,
    donate_argnums: int | Sequence[int] | None = None,
    backend: str | None = None,
    abstracted_axes: Sequence[str] | dict[int, str] | None = None,
) -> _JitWrapped[P, R]:
    """Compile a function for trace-based graph execution.

    Args:
        fun: The function to be JIT-compiled.
        in_shardings: Optional input sharding specifications.
        out_shardings: Optional output sharding specifications.
        static_argnums: Optional positional argument indices treated as static.
        compiler_options: Optional dictionary of compiler options.
        donate_argnames: Optional keyword argument names whose buffers may be donated.
        static_argnames: Optional keyword argument names treated as static.
        device: Optional target device for execution.
        inline: Whether to inline the compiled function into callers.
        keep_unused: Whether to retain unused arguments in the compiled signature.
        donate_argnums: Optional positional argument indices whose buffers may be donated.
        backend: Optional backend identifier string.
        abstracted_axes: Optional specification of abstracted dynamic axes.

    Returns:
        _JitWrapped[P, R]: A JIT-compiled wrapper around ``fun``.
    """
    _ = (Lowered, Traced, in_shardings, out_shardings, compiler_options, donate_argnames, device, inline, keep_unused, donate_argnums, backend, abstracted_axes)

    static_nums = {static_argnums} if isinstance(static_argnums, int) else set(static_argnums or ())
    static_names = {static_argnames} if isinstance(static_argnames, str) else set(static_argnames or ())
    cache: dict[
        tuple[tuple[str, ...], tuple[tuple[SymbolicShapeTuple, str], ...]],
        tuple[LogicalGraph, list[str], list[str], list[tuple[SymbolicShapeTuple, CompilerDType]], PyTreeDef, ProvenGraph[FullyVerifiedPhase] | None],
    ] = {}
    jit_wrapper_holder: list[_JitWrapped[P, R]] = []

    def _compile_entry(
        pos_args: Sequence[PyTree],
        kw_args: Mapping[str, PyTree],
    ) -> tuple[
        tuple[LogicalGraph, list[str], list[str], list[tuple[SymbolicShapeTuple, CompilerDType]], PyTreeDef, ProvenGraph[FullyVerifiedPhase] | None] | None,
        list[PyTree],
    ]:
        """Trace, verify, and cache ``fun`` for abstract or concrete arguments without eager evaluation.

        Args:
            pos_args: Positional PyTree arguments.
            kw_args: Keyword PyTree arguments.

        Returns:
            tuple[..., list[PyTree]]: Cached compilation record (or ``None`` if non-tensor fallback) and flat dynamic args.
        """
        static_pos = {i: pos_args[i] for i in static_nums if i < len(pos_args)}
        dyn_pos = [pos_args[i] for i in range(len(pos_args)) if i not in static_nums]
        static_kw = {k: kw_args[k] for k in static_names if k in kw_args}
        dyn_kw = {k: v for k, v in kw_args.items() if k not in static_names}

        flat_args, tree_def = tree_flatten((dyn_pos, dyn_kw))
        if not flat_args or any(callable(a) or isinstance(a, (str, StatefulProtocol)) for a in flat_args):
            return None, flat_args

        static_key = tuple(f"p{i}={v!r}" for i, v in sorted(static_pos.items())) + tuple(f"k{k}={v!r}" for k, v in sorted(static_kw.items()))
        arg_specs: list[tuple[SymbolicShapeTuple, CompilerDType]] = []
        for a in flat_args:
            if isinstance(a, ndarray):
                arg_specs.append((tuple(a._tensor.shape), a._tensor.dtype))
            elif isinstance(a, Tensor):
                arg_specs.append((tuple(a.shape), a.dtype))
            elif isinstance(a, ArrayProtocol):
                arg_specs.append((tuple(a.shape), _resolve_compiler_dtype(a.dtype)))
            else:
                ta = _to_tensor(a)
                arg_specs.append((tuple(ta.shape), ta.dtype))

        key = (static_key, tuple((sh, dt.value) for sh, dt in arg_specs))
        if key not in cache:
            jit_wrapper_holder[0]._notify_trace(key)
            prev_eager = _core_config.eager_mode
            _core_config.eager_mode = False
            graph = _tracer.start_tracing(name="jit_fun")
            try:
                proxy_args: list[PyTree] = []
                input_ids: list[str] = []
                for idx, (sh, dt) in enumerate(arg_specs):
                    in_id = f"jit_in_{idx}_{uuid.uuid4().hex[:6]}"
                    input_ids.append(in_id)
                    proxy_args.append(_register_graph_input(graph, in_id, sh, dt))

                unflattened_dyn_pos, unflattened_dyn_kw = _unflatten_pos_and_kw(tree_def, proxy_args)
                dyn_iter = iter(unflattened_dyn_pos)
                full_args = [static_pos[i] if i in static_pos else next(dyn_iter) for i in range(len(pos_args))]
                full_kwargs = {**unflattened_dyn_kw, **static_kw}
                out_val: PyTree = as_variadic_callable(fun)(*full_args, **full_kwargs)

                flat_out, out_tree_def = tree_flatten(out_val)
                out_indices: list[int] = []
                out_specs_meta: list[tuple[SymbolicShapeTuple, CompilerDType]] = []
                for o in flat_out:
                    out_tensor_raw = _to_tensor(o)
                    out_id, out_tensor = _ensure_in_graph_nodes(graph, out_tensor_raw)
                    out_specs_meta.append((tuple(out_tensor.shape), out_tensor.dtype))
                    if out_id not in graph.outputs:
                        graph.outputs.append(out_id)
                    out_indices.append(graph.outputs.index(out_id))
            finally:
                _tracer.stop_tracing()
                _core_config.eager_mode = prev_eager

            canon_graph = canonicalize_graph_for_onnx(graph)
            acyclic_proof = prove_jax_graph_acyclic(canon_graph)
            if isinstance(acyclic_proof, Ok):
                optimized_proof = optimize_proven_jax_graph(acyclic_proof.value)
                verified_graph = optimized_proof.thaw()
                resolved_out_ids = [verified_graph.outputs[min(idx, len(verified_graph.outputs) - 1)] for idx in out_indices]
            else:
                verified_graph = canon_graph
                resolved_out_ids = [canon_graph.outputs[idx] for idx in out_indices]

            full_proof_res = prove_jax_graph_fully_verified(verified_graph)
            proven_witness: ProvenGraph[FullyVerifiedPhase] | None = full_proof_res.value if isinstance(full_proof_res, Ok) else None
            jit_wrapper_holder[0]._last_frozen_graph = freeze_jax_graph(verified_graph)
            jit_wrapper_holder[0]._last_proven_graph = proven_witness
            cache[key] = (verified_graph, input_ids, resolved_out_ids, out_specs_meta, out_tree_def, proven_witness)
        else:
            cached_entry = cache[key]
            jit_wrapper_holder[0]._last_frozen_graph = freeze_jax_graph(cached_entry[0])
            jit_wrapper_holder[0]._last_proven_graph = cached_entry[5]

        return cache[key], flat_args

    def _compile_only(*args: P.args, **kwargs: P.kwargs) -> None:
        """Compile ``fun`` for sample arguments without executing eager buffers.

        Args:
            *args: Sample positional arguments.
            **kwargs: Sample keyword arguments.
        """
        pos_list: list[PyTree] = list(as_variadic_callable(lambda *xs, **kws: xs)(*args, **kwargs))
        kw_dict: dict[str, PyTree] = dict(as_variadic_callable(lambda *xs, **kws: kws)(*args, **kwargs))
        _ = _compile_entry(pos_list, kw_dict)

    @functools.wraps(fun)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        """Execute the JIT-compiled function on concrete or traced arguments.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            R: The evaluated or traced result.
        """
        pos_list: list[PyTree] = list(as_variadic_callable(lambda *xs, **kws: xs)(*args, **kwargs))
        kw_dict: dict[str, PyTree] = dict(as_variadic_callable(lambda *xs, **kws: kws)(*args, **kwargs))
        compiled, flat_args = _compile_entry(pos_list, kw_dict)
        if compiled is None:
            return fun(*args, **kwargs)

        graph, input_ids, out_ids, out_specs_meta, out_tree_def, _ = compiled
        t_args = [_to_tensor(a) for a in flat_args]

        if is_traced_call(*t_args):
            outer_raw_ids, _, _ = TracingNodeBuilder.extract_proxy_inputs(list(t_args))
            outer_ids = [oid if isinstance(oid, str) else str(oid[0]) for oid in outer_raw_ids]
            id_map = inline_subgraph_into_active_trace(graph, dict(zip(input_ids, outer_ids)), prefix="jit")
            traced_leaves: list[PyTree] = []
            for out_id, (out_sh, out_dt) in zip(out_ids, out_specs_meta):
                mapped_id = id_map.get(out_id, out_id)
                pt = ProxyTensor(id=mapped_id, shape=out_sh, dtype=out_dt.value)
                traced_leaves.append(ndarray(Tensor(data=pt, config=TensorConfig(shape=out_sh, dtype=out_dt, device=None))))
            return _unflatten_for_callable(fun, out_tree_def, traced_leaves)

        inputs = {in_id: a.to_backend_array() for in_id, a in zip(input_ids, t_args)}
        res = evaluate_jax_graph(graph, inputs)
        flat_res: list[PyTree] = [ndarray(compiler_ops.array(res[out_id])) for out_id in out_ids]
        return _unflatten_for_callable(fun, out_tree_def, flat_res)

    jit_wrapper = _JitWrapped(fun, wrapped, compile_fn=_compile_only)
    jit_wrapper_holder.append(jit_wrapper)
    return jit_wrapper


def _value_and_grad_impl(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int],
    has_aux: bool,
    args: Sequence[PyTree],
    kwargs: Mapping[str, PyTree],
) -> tuple[PyTree, PyTree, PyTree]:
    """Single-trace reverse-mode AD engine computing ``(primary_val, aux_val, selected_grad)`` in eager or AoT mode.

    Args:
        fun: Function to differentiate.
        argnums: Positional argument index or sequence of indices to differentiate with respect to.
        has_aux: Whether ``fun`` returns ``(primary, aux)``.
        args: Positional PyTree arguments.
        kwargs: Keyword PyTree arguments.

    Returns:
        tuple[PyTree, PyTree, PyTree]: ``(primary_value, aux_value, selected_gradients)``.
    """
    from zero_jax.api.ad import CustomJVPWrapper, CustomVJPWrapper

    _ = invoke_pytree_callable
    vfun = as_variadic_callable(fun)
    if isinstance(fun, CustomVJPWrapper) and fun.fwd is not None and fun.bwd is not None:
        fwd_res = fun.fwd(*args)
        primal_out, residuals = fwd_res if isinstance(fwd_res, tuple) and len(fwd_res) == 2 else (fwd_res, None)
        cot = ones_like(primal_out) if isinstance(primal_out, (ndarray, Tensor, int, float)) else primal_out
        nondiff = [args[i] for i in fun.nondiff_argnums if i < len(args)]
        bwd_grads = fun.bwd(*nondiff, residuals, cot) if nondiff else fun.bwd(residuals, cot)
        g_tuple = bwd_grads if isinstance(bwd_grads, tuple) else (bwd_grads,)
        sel = (g_tuple[argnums] if argnums < len(g_tuple) else g_tuple[0]) if isinstance(argnums, int) else tuple(g_tuple[i] for i in argnums)
        return primal_out, None, sel

    if isinstance(fun, CustomJVPWrapper) and fun.jvp_fun is not None:
        nondiff = [args[i] for i in fun.nondiff_argnums if i < len(args)]
        diff_args = tuple(a for i, a in enumerate(args) if i not in fun.nondiff_argnums)
        tangents = tuple(ones_like(a) if isinstance(a, (ndarray, Tensor, int, float)) else a for a in diff_args)
        jvp_res = fun.jvp_fun(*nondiff, diff_args, tangents) if nondiff else fun.jvp_fun(diff_args, tangents)
        primal_out, tangent_out = jvp_res if isinstance(jvp_res, tuple) and len(jvp_res) == 2 else (jvp_res, jvp_res)
        return primal_out, None, tangent_out

    flat_args, in_tree = tree_flatten((list(args), dict(kwargs)))
    t_args = [a if callable(a) or isinstance(a, StatefulProtocol) else _to_tensor(a) for a in flat_args]
    valid_t_args = [a for a in t_args if isinstance(a, Tensor)]
    outer_traced = is_traced_call(*valid_t_args)

    prev_eager = _core_config.eager_mode
    _core_config.eager_mode = False
    enter_grad_trace()
    graph = _tracer.start_tracing(name="grad_forward")
    try:
        proxy_args: list[PyTree] = []
        input_ids: list[str | None] = []
        for idx, arg in enumerate(t_args):
            if not isinstance(arg, Tensor):
                proxy_args.append(arg)
                input_ids.append(None)
                continue
            in_id = f"grad_in_{idx}_{uuid.uuid4().hex[:6]}"
            input_ids.append(in_id)
            proxy_args.append(_register_graph_input(graph, in_id, arg.shape, arg.dtype, arg.device))

        unflattened_args, unflattened_kwargs = _unflatten_pos_and_kw(in_tree, proxy_args)
        raw_out = vfun(*unflattened_args, **unflattened_kwargs)
        if has_aux and isinstance(raw_out, tuple) and len(raw_out) == 2:
            primary_traced, aux_traced = raw_out
        else:
            primary_traced, aux_traced = raw_out, None

        flat_primary, primary_treedef = tree_flatten(primary_traced)
        primary_ids: list[str] = []
        primary_specs: list[tuple[SymbolicShapeTuple, CompilerDType]] = []
        primary_tensors: list[Tensor] = []
        for p_leaf in flat_primary:
            pt_raw = _to_tensor(p_leaf)
            pid, pt = _ensure_in_graph_nodes(graph, pt_raw)
            primary_ids.append(pid)
            primary_specs.append((tuple(pt.shape), pt.dtype))
            primary_tensors.append(pt)

        if len(primary_tensors) > 1:
            acc_t = ops.sum(primary_tensors[0])
            for extra_t in primary_tensors[1:]:
                acc_t = ops.add(acc_t, ops.sum(extra_t))
            loss_id, _ = _ensure_in_graph_nodes(graph, acc_t)
        else:
            loss_id = primary_ids[0]

        flat_aux, aux_treedef = tree_flatten(aux_traced) if has_aux else ([], None)
        aux_entries: list[tuple[bool, str | None, PyTree, SymbolicShapeTuple, CompilerDType]] = []
        for a_leaf in flat_aux:
            if isinstance(a_leaf, (ndarray, Tensor)):
                at_raw = _to_tensor(a_leaf)
                aid, at = _ensure_in_graph_nodes(graph, at_raw)
                aux_entries.append((True, aid, None, tuple(at.shape), at.dtype))
            else:
                aux_entries.append((False, None, a_leaf, (), CompilerDType.Float32))
    finally:
        exit_grad_trace()
        _tracer.stop_tracing()
        _core_config.eager_mode = prev_eager

    valid_input_ids = [i for i in input_ids if i is not None]
    sg_sources = get_stop_gradient_sources(id(graph))
    canon_fwd = canonicalize_graph_for_onnx(graph)
    ad_fwd = prepare_graph_for_ad(canon_fwd)

    proven_bwd = grad_proven(ad_fwd, wrt=valid_input_ids, output_id=loss_id)
    bwd_graph = proven_bwd.value.graph if isinstance(proven_bwd, Ok) else ir_grad(ad_fwd, wrt=valid_input_ids, output_id=loss_id)
    raw_grad_outs = list(bwd_graph.outputs)
    aux_tensor_ids = [aid for is_t, aid, _, _, _ in aux_entries if is_t and aid is not None]
    bwd_graph.outputs = [*raw_grad_outs, *primary_ids, *aux_tensor_ids]
    bwd_graph = canonicalize_graph_for_onnx(bwd_graph)
    n_grad = len(raw_grad_outs)
    n_prim = len(primary_ids)
    grad_out_ids = list(bwd_graph.outputs[:n_grad])
    primary_ids = list(bwd_graph.outputs[n_grad : n_grad + n_prim])
    remapped_aux_iter = iter(bwd_graph.outputs[n_grad + n_prim :])
    aux_entries = [(is_t, next(remapped_aux_iter) if (is_t and aid is not None) else None, raw_s, ash, adt) for is_t, aid, raw_s, ash, adt in aux_entries]
    bwd_graph.outputs = list(dict.fromkeys(bwd_graph.outputs))

    if outer_traced:
        outer_raw_ids, _, _ = TracingNodeBuilder.extract_proxy_inputs(list(valid_t_args))
        outer_ids = [oid if isinstance(oid, str) else str(oid[0]) for oid in outer_raw_ids]
        full_in_map = dict(zip(valid_input_ids, outer_ids))
        for sg_id, src_id in sg_sources.items():
            full_in_map[sg_id] = full_in_map.get(src_id, src_id)
        id_map = inline_subgraph_into_active_trace(bwd_graph, full_in_map, prefix="grad")

        traced_primary_leaves = [
            ndarray(
                Tensor(
                    data=ProxyTensor(id=id_map.get(pid, pid), shape=psh, dtype=pdt.value),
                    config=TensorConfig(shape=psh, dtype=pdt, device=None),
                )
            )
            for pid, (psh, pdt) in zip(primary_ids, primary_specs)
        ]
        primary_val = tree_unflatten(primary_treedef, traced_primary_leaves)

        if has_aux and aux_treedef is not None:
            traced_aux_leaves: list[PyTree] = []
            for is_t, aux_id, raw_static, ash, adt in aux_entries:
                if is_t and aux_id is not None:
                    mid = id_map.get(aux_id, aux_id)
                    traced_aux_leaves.append(ndarray(Tensor(data=ProxyTensor(id=mid, shape=ash, dtype=adt.value), config=TensorConfig(shape=ash, dtype=adt, device=None))))
                else:
                    traced_aux_leaves.append(raw_static)
            aux_val: PyTree = tree_unflatten(aux_treedef, traced_aux_leaves)
        else:
            aux_val = None

        flat_grads_traced: list[PyTree] = []
        for leaf_arg, i_id in zip(t_args, input_ids):
            if i_id is None or not isinstance(leaf_arg, Tensor):
                flat_grads_traced.append(0.0)
            else:
                g_idx = valid_input_ids.index(i_id)
                gid = id_map.get(grad_out_ids[g_idx], grad_out_ids[g_idx])
                raw_node = bwd_graph.nodes.get(grad_out_ids[g_idx])
                g_shape: SymbolicShapeTuple = tuple(d if isinstance(d, int) else str(d) for d in raw_node.shape_metadata) if (raw_node is not None and raw_node.shape_metadata is not None) else tuple(leaf_arg.shape)
                g_arr = ndarray(
                    Tensor(
                        data=ProxyTensor(id=gid, shape=g_shape, dtype=leaf_arg.dtype.value),
                        config=TensorConfig(shape=g_shape, dtype=leaf_arg.dtype, device=leaf_arg.device),
                    )
                )
                flat_grads_traced.append(_reduce_grad_to_shape(g_arr, tuple(leaf_arg.shape)))

        grad_pos_traced, _ = _unflatten_pos_and_kw(in_tree, flat_grads_traced)
        sel_traced: PyTree = grad_pos_traced[argnums] if isinstance(argnums, int) else tuple(grad_pos_traced[i] for i in argnums)
        return primary_val, aux_val, sel_traced

    inputs = {in_id: a.to_backend_array() for in_id, a in zip(valid_input_ids, valid_t_args)}
    for sg_id, src_id in sg_sources.items():
        if src_id in inputs:
            inputs[sg_id] = inputs[src_id]
    res = evaluate_jax_graph(bwd_graph, inputs)

    eager_primary_leaves = [ndarray(compiler_ops.array(res[pid], dtype=pdt)) for pid, (_, pdt) in zip(primary_ids, primary_specs)]
    primary_val_eager = tree_unflatten(primary_treedef, eager_primary_leaves)

    if has_aux and aux_treedef is not None:
        eager_aux_leaves: list[PyTree] = [ndarray(compiler_ops.array(res[aux_id_e], dtype=adt)) if (is_t and aux_id_e is not None) else raw_static for is_t, aux_id_e, raw_static, _, adt in aux_entries]
        aux_val_eager: PyTree = tree_unflatten(aux_treedef, eager_aux_leaves)
    else:
        aux_val_eager = None

    flat_grads: list[PyTree] = []
    for leaf_arg, i_id in zip(t_args, input_ids):
        if i_id is None or not isinstance(leaf_arg, Tensor):
            flat_grads.append(0.0)
        else:
            idx = valid_input_ids.index(i_id)
            grad_node_id = grad_out_ids[idx]
            grad_val = res.get(grad_node_id, 0.0)
            flat_grads.append(_reduce_grad_to_shape(ndarray(compiler_ops.array(grad_val)), tuple(leaf_arg.shape)))

    grad_pos_args, _ = _unflatten_pos_and_kw(in_tree, flat_grads)
    selected_grad: PyTree = grad_pos_args[argnums] if isinstance(argnums, int) else tuple(grad_pos_args[i] for i in argnums)
    return primary_val_eager, aux_val_eager, selected_grad


@typing.overload
def grad(
    fun: Callable[Concatenate[_Arg0T, P], tuple[PyTree, _AuxT]],
    argnums: Literal[0],
    has_aux: Literal[True],
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[Concatenate[_Arg0T, P], tuple[_Arg0T, _AuxT]]:
    """Overload for :func:`grad` differentiating argument ``0`` with positional ``has_aux=True``.

    Args:
        fun: Function returning ``(scalar, aux)``.
        argnums: Argument index ``0``.
        has_aux: Must be ``True``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[Concatenate[_Arg0T, P], tuple[_Arg0T, _AuxT]]: Function returning ``(grad, aux)``.
    """


@typing.overload
def grad(
    fun: Callable[Concatenate[_Arg0T, P], tuple[PyTree, _AuxT]],
    argnums: Literal[0] = 0,
    *,
    has_aux: Literal[True],
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[Concatenate[_Arg0T, P], tuple[_Arg0T, _AuxT]]:
    """Overload for :func:`grad` differentiating argument ``0`` with keyword ``has_aux=True``.

    Args:
        fun: Function returning ``(scalar, aux)``.
        argnums: Argument index ``0``.
        has_aux: Must be ``True``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[Concatenate[_Arg0T, P], tuple[_Arg0T, _AuxT]]: Function returning ``(grad, aux)``.
    """


@typing.overload
def grad(
    fun: Callable[P, PyTree],
    argnums: Sequence[int] | Literal[1, 2, 3, 4, 5, -1, -2],
    has_aux: Literal[True],
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, tuple[PyTree, PyTree]]:
    """Overload for :func:`grad` with non-zero or sequence ``argnums`` and positional ``has_aux=True``.

    Args:
        fun: Function returning ``(scalar, aux)``.
        argnums: Non-zero argument index or sequence of indices.
        has_aux: Must be ``True``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[P, tuple[PyTree, PyTree]]: Function returning ``(grad, aux)``.
    """


@typing.overload
def grad(
    fun: Callable[P, PyTree],
    argnums: Sequence[int] | Literal[1, 2, 3, 4, 5, -1, -2],
    *,
    has_aux: Literal[True],
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, tuple[PyTree, PyTree]]:
    """Overload for :func:`grad` with non-zero or sequence ``argnums`` and keyword ``has_aux=True``.

    Args:
        fun: Function returning ``(scalar, aux)``.
        argnums: Non-zero argument index or sequence of indices.
        has_aux: Must be ``True``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[P, tuple[PyTree, PyTree]]: Function returning ``(grad, aux)``.
    """


@typing.overload
def grad(
    fun: Callable[[_ParamT], PyTree],
    argnums: Literal[0] = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[[_ParamT], _ParamT]:
    """Overload for 1-argument :func:`grad` preserving argument ``0``'s exact ``_ParamT`` type.

    Args:
        fun: 1-argument scalar-valued function.
        argnums: Argument index ``0``.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[[_ParamT], _ParamT]: Function returning gradient matching argument ``0``.
    """


@typing.overload
def grad(
    fun: Callable[[_ParamT, _Arg1T], PyTree],
    argnums: Literal[0] = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[[_ParamT, _Arg1T], _ParamT]:
    """Overload for 2-argument :func:`grad` differentiating argument ``0`` preserving ``_ParamT``.

    Args:
        fun: 2-argument scalar-valued function.
        argnums: Argument index ``0``.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[[_ParamT, _Arg1T], _ParamT]: Function returning gradient matching argument ``0``.
    """


@typing.overload
def grad(
    fun: Callable[[_ParamT, _Arg1T, _Arg2T], PyTree],
    argnums: Literal[0] = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[[_ParamT, _Arg1T, _Arg2T], _ParamT]:
    """Overload for 3-argument :func:`grad` differentiating argument ``0`` preserving ``_ParamT``.

    Args:
        fun: 3-argument scalar-valued function.
        argnums: Argument index ``0``.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[[_ParamT, _Arg1T, _Arg2T], _ParamT]: Function returning gradient matching argument ``0``.
    """


@typing.overload
def grad(
    fun: Callable[[_ParamT, _Arg1T, _Arg2T, _Arg3T], PyTree],
    argnums: Literal[0] = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[[_ParamT, _Arg1T, _Arg2T, _Arg3T], _ParamT]:
    """Overload for 4-argument :func:`grad` differentiating argument ``0`` preserving ``_ParamT``.

    Args:
        fun: 4-argument scalar-valued function with leading parameter ``_ParamT``.
        argnums: Argument index ``0``.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[[_ParamT, _Arg1T, _Arg2T, _Arg3T], _ParamT]: Function returning gradient matching argument ``0``.
    """


@typing.overload
def grad(
    fun: Callable[P, PyTree],
    argnums: tuple[int, int],
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, tuple[ndarray, ndarray]]:
    """Overload for :func:`grad` differentiating a pair of positional arguments.

    Args:
        fun: Scalar-valued function to differentiate.
        argnums: Pair of argument indices.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[P, tuple[ndarray, ndarray]]: Function returning pair of gradient arrays.
    """


@typing.overload
def grad(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, PyTree]:
    """General overload for :func:`grad` with ``has_aux=False``.

    Args:
        fun: Function to differentiate.
        argnums: Argument index or sequence of indices.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer inputs are allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[P, PyTree]: Gradient callable.
    """


def grad(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, PyTree]:
    """Create a function that evaluates the gradient of ``fun``.

    Args:
        fun: The function to be differentiated.
        argnums: Positional argument index or indices to differentiate with respect to.
        has_aux: Whether ``fun`` returns a ``(output, aux)`` pair.
        holomorphic: Whether to differentiate with respect to complex holomorphic inputs.
        allow_int: Whether to allow differentiating with respect to integer inputs.
        reduce_axes: Axis names to reduce over during differentiation.

    Returns:
        Callable[P, PyTree]: A function that computes the gradient of ``fun``.
    """
    _ = (holomorphic, allow_int, reduce_axes)

    @functools.wraps(fun)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> PyTree:
        """Evaluate the gradient of ``fun`` at the given arguments.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            PyTree: The computed gradient (or ``(grad, aux)`` if ``has_aux=True``).
        """
        pos_list: list[PyTree] = list(as_variadic_callable(lambda *xs, **kws: xs)(*args, **kwargs))
        kw_dict: dict[str, PyTree] = dict(as_variadic_callable(lambda *xs, **kws: kws)(*args, **kwargs))
        _, aux_val, selected_grad = _value_and_grad_impl(fun, argnums, has_aux, pos_list, kw_dict)
        if has_aux:
            return selected_grad, aux_val
        return selected_grad

    return wrapped


@typing.overload
def value_and_grad(
    fun: Callable[[_ParamT], _ValT],
    argnums: Literal[0] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[[_ParamT], tuple[_ValT, _ParamT]]:
    """Overload for 1-argument :func:`value_and_grad` preserving exact value and ``_ParamT`` gradient types.

    Args:
        fun: 1-argument function over ``_ParamT``.
        argnums: Argument index ``0``.
        has_aux: Whether ``fun`` returns ``(value, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[[_ParamT], tuple[_ValT, _ParamT]]: Function returning ``(value, grad)``.
    """


@typing.overload
def value_and_grad(
    fun: Callable[[_ParamT, _Arg1T], _ValT],
    argnums: Literal[0] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[[_ParamT, _Arg1T], tuple[_ValT, _ParamT]]:
    """Overload for 2-argument :func:`value_and_grad` differentiating argument ``0`` preserving ``_ParamT``.

    Args:
        fun: 2-argument function with leading parameter ``_ParamT``.
        argnums: Argument index ``0``.
        has_aux: Whether ``fun`` returns ``(value, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[[_ParamT, _Arg1T], tuple[_ValT, _ParamT]]: Function returning ``(value, grad)``.
    """


@typing.overload
def value_and_grad(
    fun: Callable[[_ParamT, _Arg1T, _Arg2T], _ValT],
    argnums: Literal[0] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[[_ParamT, _Arg1T, _Arg2T], tuple[_ValT, _ParamT]]:
    """Overload for 3-argument :func:`value_and_grad` differentiating argument ``0`` preserving ``_ParamT``.

    Args:
        fun: 3-argument function with leading parameter ``_ParamT``.
        argnums: Argument index ``0``.
        has_aux: Whether ``fun`` returns ``(value, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[[_ParamT, _Arg1T, _Arg2T], tuple[_ValT, _ParamT]]: Function returning ``(value, grad)``.
    """


@typing.overload
def value_and_grad(
    fun: Callable[Concatenate[_ParamT, P], _ValT],
    argnums: Literal[0] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[Concatenate[_ParamT, P], tuple[_ValT, _ParamT]]:
    """Overload for :func:`value_and_grad` differentiating argument ``0`` preserving exact value and gradient types.

    Args:
        fun: Function to differentiate.
        argnums: Argument index ``0``.
        has_aux: Whether ``fun`` returns ``(value, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[Concatenate[_ParamT, P], tuple[_ValT, _ParamT]]: Function returning ``(value, grad)``.
    """


@typing.overload
def value_and_grad(
    fun: Callable[P, _ValT],
    argnums: tuple[int, int],
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, tuple[_ValT, tuple[ndarray, ndarray]]]:
    """Overload for :func:`value_and_grad` differentiating a pair of arguments.

    Args:
        fun: Function to differentiate.
        argnums: Pair of argument indices.
        has_aux: Whether ``fun`` returns ``(value, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[P, tuple[_ValT, tuple[ndarray, ndarray]]]: Function returning ``(value, (grad0, grad1))``.
    """


@typing.overload
def value_and_grad(
    fun: Callable[P, _ValT],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, tuple[_ValT, PyTree]]:
    """General overload for :func:`value_and_grad` with dynamic ``argnums`` or ``has_aux``.

    Args:
        fun: Function to differentiate.
        argnums: Argument index or sequence of indices.
        has_aux: Whether ``fun`` returns auxiliary data.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is allowed.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[P, tuple[_ValT, PyTree]]: Function returning ``(value, grad)``.
    """


def value_and_grad(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
    reduce_axes: Sequence[str] = (),
) -> Callable[P, tuple[PyTree, PyTree]]:
    """Create a function that evaluates both the value and gradient of ``fun`` in a single trace.

    Args:
        fun: The function to be differentiated.
        argnums: Positional argument index or indices to differentiate with respect to.
        has_aux: Whether ``fun`` returns auxiliary data.
        holomorphic: Whether to compute holomorphic gradients.
        allow_int: Whether to allow integer differentiation.
        reduce_axes: Axis names to reduce over.

    Returns:
        Callable[P, tuple[PyTree, PyTree]]: A function returning ``(value, grad)``.
    """
    _ = (holomorphic, allow_int, reduce_axes)

    @functools.wraps(fun)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> tuple[PyTree, PyTree]:
        """Execute ``fun`` and compute its value and gradient in a single pass.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            tuple[PyTree, PyTree]: Tuple of ``(value, gradient)`` (where ``value`` is ``(primary, aux)`` when ``has_aux=True``).
        """
        pos_list: list[PyTree] = list(as_variadic_callable(lambda *xs, **kws: xs)(*args, **kwargs))
        kw_dict: dict[str, PyTree] = dict(as_variadic_callable(lambda *xs, **kws: kws)(*args, **kwargs))
        primary_val, aux_val, selected_grad = _value_and_grad_impl(fun, argnums, has_aux, pos_list, kw_dict)
        if has_aux:
            return (primary_val, aux_val), selected_grad
        return primary_val, selected_grad

    return wrapped


def vmap(
    fun: Callable[P, R],
    in_axes: int | Sequence[AxisSpec] | dict[str, AxisSpec] | PyTree | None = 0,
    axis_name: str | None = None,
    axis_size: int | None = None,
    out_axes: AxisSpec | PyTree = 0,
    spmd_axis_name: str | tuple[str, ...] | None = None,
    sum_match: bool = False,
) -> Callable[P, R]:
    """Create a function which maps ``fun`` over argument axes.

    Supports scalar, sequence, and structured PyTree ``in_axes`` / ``out_axes``
    (including ``zero_flax.nnx.State`` axis trees and ``None`` unmapped axes)
    as well as ``axis_name`` bindings for collective primitives (``lax.psum``,
    ``lax.pmean``, ``lax.all_gather``).

    Args:
        fun: The function to be mapped over argument axes.
        in_axes: Specification of input axes to map over.
        axis_name: Optional name for the mapped axis.
        axis_size: Optional explicit size of the mapped axis.
        out_axes: Specification of where the mapped axis appears in the output.
        spmd_axis_name: Optional SPMD axis name or tuple of names.
        sum_match: Whether to match summed axes during reverse-mode AD.

    Returns:
        Callable[P, R]: A vectorized version of ``fun``.
    """
    _ = (spmd_axis_name, sum_match)
    vfun = as_variadic_callable(fun)

    @functools.wraps(fun)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        """Execute the vectorized function over the provided batched arguments.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            R: The vectorized output.
        """
        pos_args: list[PyTree] = list(as_variadic_callable(lambda *xs, **kws: xs)(*args, **kwargs))
        kw_args: dict[str, PyTree] = dict(as_variadic_callable(lambda *xs, **kws: kws)(*args, **kwargs))
        per_arg_axes = [_resolve_leaf_axes(a, ax) for a, ax in zip(pos_args, in_axes)] if isinstance(in_axes, (tuple, list)) and len(in_axes) == len(pos_args) else [_resolve_leaf_axes(a, in_axes) for a in pos_args]
        flat_in_axes = [ax for sub in per_arg_axes for ax in sub] + [0 for _ in tree_flatten(kw_args)[0]]

        raw_flat_args, in_tree = tree_flatten((pos_args, kw_args))
        raw_batch_dim = (
            int(axis_size)
            if axis_size is not None
            else next(
                (leaf.shape[ax] for leaf, ax in zip(raw_flat_args, flat_in_axes) if isinstance(ax, int) and isinstance(leaf, ArrayProtocol) and len(leaf.shape) > 0),
                0,
            )
        )
        batch_n = int(raw_batch_dim) if isinstance(raw_batch_dim, int) else 0

        flat_args: list[PyTree] = []
        for leaf, ax in zip(raw_flat_args, flat_in_axes):
            if isinstance(ax, int) and ax != 0 and isinstance(leaf, ArrayProtocol) and len(leaf.shape) > 0:
                flat_args.append(moveaxis(ndarray(_to_tensor(leaf)), ax, 0))
            elif ax is None and batch_n > 0 and not (callable(leaf) or isinstance(leaf, StatefulProtocol)):
                flat_args.append(stack([ndarray(_to_tensor(leaf)) for _ in range(batch_n)]))
            else:
                flat_args.append(leaf)

        t_args: list[PyTree] = [a if callable(a) or isinstance(a, StatefulProtocol) else _to_tensor(a) for a in flat_args]

        if any(isinstance(a, Tensor) and not a.shape for a in t_args):
            wrapped_scalars: list[PyTree] = [ndarray(a) if isinstance(a, Tensor) else a for a in t_args]
            unflattened_args, unflattened_kwargs = _unflatten_pos_and_kw(in_tree, wrapped_scalars)
            return invoke_pytree_callable(fun, unflattened_args, unflattened_kwargs)

        dummy_res_orig: PyTree = None
        if axis_name is not None and batch_n > 0:
            frame = _CollectiveAxisFrame(axis_name, batch_n)
            _ACTIVE_AXIS_FRAMES[axis_name] = frame
            for b in range(batch_n):
                frame.call_idx = 0
                slice_args: list[PyTree] = [ndarray(a)[b] if isinstance(a, Tensor) else a for a in t_args]
                u_args_b, u_kwargs_b = _unflatten_pos_and_kw(in_tree, slice_args)
                res_b: PyTree = vfun(*u_args_b, **u_kwargs_b)
                if b == 0:
                    dummy_res_orig = res_b
            frame.collecting = False
        else:
            unflattened_args_orig, unflattened_kwargs_orig = _unflatten_pos_and_kw(in_tree, flat_args)
            dummy_res_orig = vfun(*unflattened_args_orig, **unflattened_kwargs_orig)

        dummy_flat_res, out_tree = tree_flatten(dummy_res_orig)
        flat_out_axes = _resolve_leaf_axes(dummy_res_orig, out_axes)

        try:
            if axis_name is not None and batch_n > 0 and _ACTIVE_AXIS_FRAMES[axis_name].recorded_slices:
                replica_flat_outputs: list[list[PyTree]] = []
                last_res_b: PyTree = dummy_res_orig
                for b in range(batch_n):
                    _ACTIVE_AXIS_FRAMES[axis_name].call_idx = 0
                    slice_args = [ndarray(a)[b] if isinstance(a, Tensor) else a for a in t_args]
                    u_args_b, u_kwargs_b = _unflatten_pos_and_kw(in_tree, slice_args)
                    last_res_b = vfun(*u_args_b, **u_kwargs_b)
                    replica_flat_outputs.append(tree_flatten(last_res_b)[0])
                dummy_flat_res, out_tree = tree_flatten(last_res_b)
                flat_out_axes = _resolve_leaf_axes(last_res_b, out_axes)
                out_flat: list[Tensor] = [_to_tensor(stack([ndarray(_to_tensor(rep[i])) for rep in replica_flat_outputs])) for i in range(len(dummy_flat_res))]
            else:
                out_flat = []
                tensor_only_args = [a for a in t_args if isinstance(a, Tensor)]
                for i in range(len(dummy_flat_res)):

                    def ith_inner(*inner_args: Tensor, idx: int = i) -> Tensor:
                        """Evaluate the ``idx``-th output leaf of ``fun``.

                        Args:
                            *inner_args: Unbatched tensor arguments.
                            idx: Output leaf index.

                        Returns:
                            Tensor: The ``idx``-th output tensor.
                        """
                        t_iter = iter(inner_args)
                        rebuilt_leaves: list[PyTree] = [ndarray(next(t_iter)) if isinstance(orig_a, Tensor) else orig_a for orig_a in t_args]
                        unflattened_args, unflattened_kwargs = _unflatten_pos_and_kw(in_tree, rebuilt_leaves)
                        res_inner: PyTree = vfun(*unflattened_args, **unflattened_kwargs)
                        flat_res_inner, _ = tree_flatten(res_inner)
                        return _to_tensor(flat_res_inner[idx])

                    vmap_fn = cf.vmap(ith_inner)
                    vmapped_t = call_pytree_target(vmap_fn, tensor_only_args) if callable(vmap_fn) and not isinstance(vmap_fn, type) else tensor_only_args[0]
                    out_flat.append(vmapped_t if isinstance(vmapped_t, Tensor) else _to_tensor(vmapped_t))
        finally:
            if axis_name is not None:
                _ACTIVE_AXIS_FRAMES.pop(axis_name, None)

        wrapped_out: list[PyTree] = []
        for o, out_ax in zip(out_flat, flat_out_axes):
            w_o = _wrap(o)
            if out_ax is None:
                wrapped_out.append(w_o[0])
            elif out_ax != 0:
                wrapped_out.append(moveaxis(w_o, 0, out_ax))
            else:
                wrapped_out.append(w_o)
        return _unflatten_for_callable(fun, out_tree, wrapped_out)

    return wrapped


@contextlib.contextmanager
def disable_jit(disable: bool = True) -> Iterator[None]:
    """Context manager to temporarily disable JIT compilation.

    Args:
        disable: Whether to disable JIT compilation inside the context.

    Yields:
        None: Context where JIT compilation is disabled.
    """
    prev = bool(_internal_config.read("jax_disable_jit"))
    _internal_config.update("jax_disable_jit", disable)
    try:
        yield
    finally:
        _internal_config.update("jax_disable_jit", prev)


def pmap(
    fun: Callable[P, R],
    axis_name: str | None = None,
    in_axes: int | Sequence[AxisSpec] | None = 0,
    out_axes: AxisSpec = 0,
    static_broadcasted_argnums: int | Sequence[int] = (),
    devices: Sequence[str] | None = None,
    axis_size: int | None = None,
    backend: str | None = None,
    donate_argnums: int | Sequence[int] = (),
) -> Callable[P, R]:
    """Create a parallel mapped function across devices.

    Args:
        fun: The function to be mapped in parallel.
        axis_name: Optional name of the mapped axis.
        in_axes: Specification of input axes to map over.
        out_axes: Specification of output axes.
        static_broadcasted_argnums: Argument indices to broadcast statically.
        devices: Optional sequence of target devices.
        axis_size: Optional size of the mapped axis.
        backend: Optional backend identifier string.
        donate_argnums: Argument indices whose buffers can be donated.

    Returns:
        Callable[P, R]: A parallelized version of ``fun``.
    """
    _ = (static_broadcasted_argnums, devices, backend, donate_argnums)
    return vmap(fun, in_axes=in_axes, out_axes=out_axes, axis_name=axis_name, axis_size=axis_size)


@typing.overload
def eval_shape(fun: Callable[P, ndarray], *args: PyTree, **kwargs: PyTree) -> ShapedArray:
    """Overload for :func:`eval_shape` on single-array functions returning :class:`ShapedArray`.

    Args:
        fun: Single-array function whose output shape is evaluated.
        *args: Positional arguments passed to ``fun``.
        **kwargs: Keyword arguments passed to ``fun``.

    Returns:
        ShapedArray: Abstract shape/dtype descriptor.
    """


@typing.overload
def eval_shape(fun: Callable[P, PyTree], *args: PyTree, **kwargs: PyTree) -> PyTree:
    """General overload for :func:`eval_shape` on PyTree-returning functions.

    Args:
        fun: Function whose output shape PyTree is evaluated.
        *args: Positional arguments passed to ``fun``.
        **kwargs: Keyword arguments passed to ``fun``.

    Returns:
        PyTree: PyTree of :class:`ShapedArray` descriptors.
    """


def eval_shape(fun: Callable[P, PyTree], *args: PyTree, **kwargs: PyTree) -> PyTree:
    """Evaluate the output shape and dtype PyTree of ``fun`` without materializing final buffers.

    Args:
        fun: The function whose output shape is evaluated.
        *args: Positional arguments (including ``ShapeDtypeStruct``) passed to ``fun``.
        **kwargs: Keyword arguments passed to ``fun``.

    Returns:
        PyTree: PyTree of :class:`ShapedArray` objects containing ``shape`` and ``dtype``.
    """

    def _materialize_abstract(leaf: PyTree) -> PyTree:
        """Convert abstract ``ShapeDtypeStruct`` or ``ShapedArray`` into a zero tensor for tracing.

        Args:
            leaf: Input PyTree leaf.

        Returns:
            PyTree: Concrete array or scalar leaf.
        """
        if isinstance(leaf, ArrayProtocol):
            return zeros(leaf.shape, dtype=leaf.dtype)
        return leaf

    c_args_raw = tree_map(_materialize_abstract, list(args))
    c_kwargs_raw = tree_map(_materialize_abstract, dict(kwargs))
    c_args = list(c_args_raw) if isinstance(c_args_raw, (list, tuple)) else []
    c_kwargs = {str(k): v for k, v in c_kwargs_raw.items()} if isinstance(c_kwargs_raw, Mapping) else {}

    with ml_switcheroo_compiler.core.EagerMode():
        res: PyTree = as_variadic_callable(fun)(*c_args, **c_kwargs)

    def _to_shaped_array(leaf: PyTree) -> ShapedArray:
        """Convert concrete output leaf to ``ShapedArray``.

        Args:
            leaf: Output leaf.

        Returns:
            ShapedArray: Abstract shape and dtype wrapper.
        """
        t = _to_tensor(leaf if isinstance(leaf, (ndarray, Tensor, int, float, complex, bool)) else 0.0)
        return ShapedArray(t.shape, t.dtype)

    return tree_map(_to_shaped_array, res)


__all__ = [
    "ShapedArray",
    "_JitWrapped",
    "disable_jit",
    "eval_shape",
    "grad",
    "jit",
    "pmap",
    "value_and_grad",
    "vmap",
]
