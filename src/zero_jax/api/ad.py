"""Automatic Differentiation APIs."""

from __future__ import annotations

import math
import typing
import uuid
from collections.abc import Callable, Sequence
from typing import Generic, Literal, TypeVar

import ml_switcheroo_compiler.ops as compiler_ops
from ml_switcheroo_compiler.core.config import config as _core_config
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_compiler.transforms.autodiff import jvp as ir_jvp
from ml_switcheroo_compiler.transforms.autodiff import jvp_proven
from ml_switcheroo_ir import Ok, TensorSpec

from zero_jax._proxy._canonical import is_traced_call
from zero_jax._types import (
    ArrayLikeSpec,
    P,
    PyTree,
    R,
    StatefulProtocol,
    SymbolicShapeTuple,
    VariadicCallable,
    as_variadic_callable,
)
from zero_jax.api._graph_eval import (
    canonicalize_graph_for_onnx,
    evaluate_jax_graph,
    inline_subgraph_into_active_trace,
    prepare_graph_for_ad,
)
from zero_jax.lax.control_flow import enter_grad_trace, exit_grad_trace, get_stop_gradient_sources
from zero_jax.numpy import ones_like, reshape, stack, zeros_like
from zero_jax.numpy import sum as jnp_sum
from zero_jax.numpy.lax_numpy import _to_tensor, ndarray
from zero_jax.tree_util import tree_flatten, tree_map, tree_unflatten

from .transformations import (
    _ensure_in_graph_nodes,
    _register_graph_input,
    _to_ir_dtype,
    _value_and_grad_impl,
    grad,
    value_and_grad,
)

_ValT = TypeVar("_ValT")
_AuxT = TypeVar("_AuxT")
_JvpRuleT = TypeVar("_JvpRuleT")


class CustomJVPWrapper(Generic[P, R]):
    """Callable wrapper supporting custom JVP rule registration."""

    def __init__(self, fun: Callable[P, R], nondiff_argnums: Sequence[int] = ()) -> None:
        """Initialize ``CustomJVPWrapper``.

        Args:
            fun: Wrapped primal function.
            nondiff_argnums: Non-differentiable positional argument indices.
        """
        self.fun: Callable[P, R] = fun
        self.nondiff_argnums = tuple(nondiff_argnums)
        self.jvp_fun: VariadicCallable[PyTree] | None = None

    def defjvp(self, jvp_fun: _JvpRuleT) -> _JvpRuleT:
        """Register a custom JVP rule function.

        Args:
            jvp_fun: Custom JVP rule callable ``(primals, tangents) -> (primal_out, tangent_out)``.

        Returns:
            _JvpRuleT: The registered ``jvp_fun``.
        """
        if callable(jvp_fun):
            self.jvp_fun = as_variadic_callable(jvp_fun)
        return jvp_fun

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Invoke the wrapped primal function.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            R: Result of calling ``self.fun``.
        """
        return self.fun(*args, **kwargs)


class CustomVJPWrapper(Generic[P, R]):
    """Callable wrapper supporting custom VJP rule registration."""

    def __init__(self, fun: Callable[P, R], nondiff_argnums: Sequence[int] = ()) -> None:
        """Initialize ``CustomVJPWrapper``.

        Args:
            fun: Wrapped primal function.
            nondiff_argnums: Non-differentiable positional argument indices.
        """
        self.fun: Callable[P, R] = fun
        self.nondiff_argnums = tuple(nondiff_argnums)
        self.fwd: VariadicCallable[PyTree] | None = None
        self.bwd: VariadicCallable[PyTree] | None = None

    def defvjp(self, fwd: Callable[P, PyTree], bwd: VariadicCallable[PyTree] | PyTree) -> None:
        """Register forward and backward functions for custom VJP.

        Args:
            fwd: Forward pass function returning ``(primal_out, residuals)``.
            bwd: Backward pass function computing cotangents from residuals.
        """
        self.fwd = as_variadic_callable(fwd)
        if callable(bwd):
            self.bwd = as_variadic_callable(bwd)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Invoke the wrapped primal function.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            R: Result of calling ``self.fun``.
        """
        return self.fun(*args, **kwargs)


def custom_jvp(
    fun: Callable[P, R],
    nondiff_argnums: Sequence[int] = (),
) -> CustomJVPWrapper[P, R]:
    """Wrap a function for custom JVP rule definition.

    Args:
        fun: Function to wrap.
        nondiff_argnums: Tuple of non-differentiable argument indices.

    Returns:
        CustomJVPWrapper[P, R]: Wrapped function exposing ``defjvp``.
    """
    return CustomJVPWrapper(fun, nondiff_argnums=nondiff_argnums)


def custom_vjp(
    fun: Callable[P, R],
    nondiff_argnums: Sequence[int] = (),
) -> CustomVJPWrapper[P, R]:
    """Wrap a function for custom VJP rule definition.

    Args:
        fun: Function to wrap.
        nondiff_argnums: Tuple of non-differentiable argument indices.

    Returns:
        CustomVJPWrapper[P, R]: Wrapped function exposing ``defvjp``.
    """
    return CustomVJPWrapper(fun, nondiff_argnums=nondiff_argnums)


def custom_gradient(fun: Callable[P, PyTree]) -> CustomVJPWrapper[P, ndarray]:
    """Decorate a function returning ``(primal_out, vjp_fn)`` into a :class:`CustomVJPWrapper`.

    Args:
        fun: Function returning ``(value, grad_fn)`` or plain value.

    Returns:
        CustomVJPWrapper[P, ndarray]: Wrapped function with custom VJP rule.
    """
    vfun = as_variadic_callable(fun)

    def _primal(*args: P.args, **kwargs: P.kwargs) -> ndarray:
        """Evaluate primal result from ``fun``.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            ndarray: Primal output.
        """
        res = fun(*args, **kwargs)
        val = res[0] if (isinstance(res, tuple) and len(res) == 2 and callable(res[1])) else res
        return val if isinstance(val, ndarray) else ndarray(_to_tensor(val if isinstance(val, (Tensor, int, float, complex, bool)) else 0.0))

    wrapper: CustomVJPWrapper[P, ndarray] = CustomVJPWrapper(_primal)

    def _fwd(*args: P.args, **kwargs: P.kwargs) -> tuple[PyTree, PyTree]:
        """Forward rule for ``custom_gradient``.

        Args:
            *args: Primal arguments.
            **kwargs: Primal keyword arguments.

        Returns:
            tuple[PyTree, PyTree]: ``(primal_out, vjp_fn)``.
        """

        def _collect_pos(*xs: PyTree, **kws: PyTree) -> tuple[PyTree, ...]:
            """Collect positional arguments into a tuple.

            Args:
                *xs: Positional arguments.
                **kws: Ignored keyword arguments.

            Returns:
                tuple[PyTree, ...]: Positional arguments tuple.
            """
            _ = kws
            return xs

        pos_list: list[PyTree] = list(as_variadic_callable(_collect_pos)(*args, **kwargs))
        res = vfun(*pos_list)
        if isinstance(res, tuple) and len(res) == 2 and callable(res[1]):
            res_vjp = res[1]

            def _call_res_vjp(*g_args: PyTree, **g_kwargs: PyTree) -> PyTree:
                """Invoke residual VJP callable ``res_vjp``.

                Args:
                    *g_args: Cotangent positional arguments.
                    **g_kwargs: Cotangent keyword arguments.

                Returns:
                    PyTree: Computed input cotangents.
                """
                from zero_jax._types import call_pytree_target

                return call_pytree_target(res_vjp, g_args, g_kwargs)

            vjp_wrapped: VariadicCallable[PyTree] = _call_res_vjp
            return res[0], vjp_wrapped
        n_args = len(pos_list)

        def _broadcast_cotangent(*g_args: PyTree, **g_kwargs: PyTree) -> tuple[PyTree, ...]:
            """Replicate cotangent across ``n_args`` inputs.

            Args:
                *g_args: Cotangent positional arguments.
                **g_kwargs: Ignored keyword arguments.

            Returns:
                tuple[PyTree, ...]: Replicated cotangent tuple.
            """
            _ = g_kwargs
            g0: PyTree = g_args[0] if g_args else 0.0
            return (g0,) * n_args

        fallback_vjp: VariadicCallable[tuple[PyTree, ...]] = _broadcast_cotangent
        return res, fallback_vjp

    def _bwd(vjp_fn: PyTree, cotangent: PyTree) -> tuple[PyTree, ...]:
        """Backward rule for ``custom_gradient``.

        Args:
            vjp_fn: Residual VJP callable returned by ``fun``.
            cotangent: Output cotangent.

        Returns:
            tuple[PyTree, ...]: Tuple of input cotangents.
        """
        if callable(vjp_fn):
            from zero_jax._types import call_pytree_target

            g_out = call_pytree_target(vjp_fn, (cotangent,))
            return g_out if isinstance(g_out, tuple) else (g_out,)
        return (cotangent,)

    wrapper.defvjp(_fwd, _bwd)
    return wrapper


@typing.overload
def jvp(
    fun: Callable[P, tuple[_ValT, _AuxT]],
    primals: Sequence[PyTree],
    tangents: Sequence[PyTree],
    *,
    has_aux: Literal[True],
) -> tuple[_ValT, _ValT, _AuxT]:
    """Overload for :func:`jvp` with ``has_aux=True``.

    Args:
        fun: Function returning ``(output, aux)``.
        primals: Sequence of primal values.
        tangents: Sequence of tangent values.
        has_aux: Must be ``True``.

    Returns:
        tuple[_ValT, _ValT, _AuxT]: ``(primal_out, tangent_out, aux)``.
    """


@typing.overload
def jvp(
    fun: Callable[P, _ValT],
    primals: Sequence[PyTree],
    tangents: Sequence[PyTree],
    has_aux: Literal[False] = False,
) -> tuple[_ValT, _ValT]:
    """Overload for :func:`jvp` with ``has_aux=False`` preserving ``_ValT``.

    Args:
        fun: Function to be differentiated.
        primals: Sequence of primal values.
        tangents: Sequence of tangent values.
        has_aux: Must be ``False``.

    Returns:
        tuple[_ValT, _ValT]: ``(primal_out, tangent_out)``.
    """


@typing.overload
def jvp(
    fun: Callable[P, PyTree],
    primals: Sequence[PyTree],
    tangents: Sequence[PyTree],
    has_aux: bool = False,
) -> tuple[PyTree, ...]:
    """General overload for :func:`jvp` with dynamic ``has_aux``.

    Args:
        fun: Function to be differentiated.
        primals: Sequence of primal values.
        tangents: Sequence of tangent values.
        has_aux: Whether ``fun`` returns ``(output, aux)``.

    Returns:
        tuple[PyTree, ...]: ``(primal_out, tangent_out[, aux])``.
    """


def jvp(
    fun: Callable[P, PyTree],
    primals: Sequence[PyTree],
    tangents: Sequence[PyTree],
    has_aux: bool = False,
) -> tuple[PyTree, ...]:
    """Compute the symbolic forward-mode Jacobian-vector product of ``fun`` at ``primals`` along ``tangents``.

    Args:
        fun: Function to be differentiated.
        primals: Sequence of primal values.
        tangents: Sequence of tangent values matching ``primals``.
        has_aux: Whether ``fun`` returns ``(output, aux)``.

    Returns:
        tuple[PyTree, ...]: ``(primal_out, tangent_out)`` or ``(primal_out, tangent_out, aux)`` when ``has_aux=True``.
    """
    vfun = as_variadic_callable(fun)
    if isinstance(fun, CustomJVPWrapper) and fun.jvp_fun is not None:
        nondiff = [primals[i] for i in fun.nondiff_argnums if i < len(primals)]
        diff_primals = tuple(p for i, p in enumerate(primals) if i not in fun.nondiff_argnums)
        diff_tangents = tuple(t for i, t in enumerate(tangents) if i not in fun.nondiff_argnums)
        custom_out = fun.jvp_fun(*nondiff, diff_primals, diff_tangents) if nondiff else fun.jvp_fun(diff_primals, diff_tangents)
        return custom_out if isinstance(custom_out, tuple) else (custom_out,)

    if not primals:
        raw_empty = vfun()
        if has_aux and isinstance(raw_empty, tuple) and len(raw_empty) == 2:
            p_empty, aux_empty = raw_empty
            return p_empty, tree_map(zeros_like, p_empty), aux_empty
        return raw_empty, tree_map(zeros_like, raw_empty)

    flat_primals, in_tree = tree_flatten(list(primals))
    flat_tangents, _ = tree_flatten(list(tangents))
    t_primals: list[PyTree] = [p if callable(p) or isinstance(p, StatefulProtocol) else _to_tensor(p if isinstance(p, (ndarray, Tensor, int, float, complex, bool)) else 0.0) for p in flat_primals]
    t_tangents: list[PyTree] = [t if callable(t) or isinstance(t, StatefulProtocol) else _to_tensor(t if isinstance(t, (ndarray, Tensor, int, float, complex, bool)) else 0.0) for t in flat_tangents]

    valid_primals = [p for p in t_primals if isinstance(p, Tensor)]
    valid_tangents = [t for t in t_tangents if isinstance(t, Tensor)]
    outer_traced = is_traced_call(*valid_primals, *valid_tangents)

    prev_eager = _core_config.eager_mode
    _core_config.eager_mode = False
    enter_grad_trace()
    graph = _tracer.start_tracing(name="jvp_forward")
    try:
        proxy_primals: list[PyTree] = []
        primal_in_ids: list[str] = []
        for idx, p_arg in enumerate(t_primals):
            if not isinstance(p_arg, Tensor):
                proxy_primals.append(p_arg)
                continue
            pid = f"jvp_p_{idx}_{uuid.uuid4().hex[:6]}"
            primal_in_ids.append(pid)
            proxy_primals.append(_register_graph_input(graph, pid, p_arg.shape, p_arg.dtype, p_arg.device))

        unflattened_raw = tree_unflatten(in_tree, proxy_primals)
        unflattened_primals = list(unflattened_raw) if isinstance(unflattened_raw, (list, tuple)) else [unflattened_raw]
        raw_out = vfun(*unflattened_primals)
        if has_aux and isinstance(raw_out, tuple) and len(raw_out) == 2:
            primary_traced, aux_traced = raw_out
        else:
            primary_traced, aux_traced = raw_out, None

        flat_primary, primary_treedef = tree_flatten(primary_traced)
        primary_ids: list[str] = []
        primary_specs: list[tuple[SymbolicShapeTuple, CompilerDType]] = []
        for p_leaf in flat_primary:
            pt_raw = _to_tensor(p_leaf)
            oid, pt = _ensure_in_graph_nodes(graph, pt_raw)
            primary_ids.append(oid)
            primary_specs.append((tuple(pt.shape), pt.dtype))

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

    sg_sources = get_stop_gradient_sources(id(graph))
    canon_fwd = canonicalize_graph_for_onnx(graph)
    ad_fwd = prepare_graph_for_ad(canon_fwd)

    # Register tangent input specifications on ad_fwd prior to jvp_proven
    tangent_in_ids: list[str] = []
    for idx, t_arg in enumerate(valid_tangents):
        tid = f"jvp_t_{idx}_{uuid.uuid4().hex[:6]}"
        tangent_in_ids.append(tid)
        norm_sh: tuple[int | str, ...] = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in t_arg.shape)
        ad_fwd.inputs.append(tid)
        ad_fwd.input_specs[tid] = TensorSpec(shape=norm_sh, dtype=_to_ir_dtype(t_arg.dtype))

    jvp_primals = list(primal_in_ids)
    jvp_tangents = list(tangent_in_ids)
    if sg_sources:
        from ml_switcheroo_ir import LogicalNode

        for sg_id in sg_sources:
            sg_spec = ad_fwd.input_specs.get(sg_id)
            sg_sh: tuple[int | str, ...] = tuple(d if isinstance(d, int) and not isinstance(d, bool) else str(d) for d in sg_spec.shape) if sg_spec is not None else ()
            sg_zero_id = f"jvp_sgz_{uuid.uuid4().hex[:6]}"
            ad_fwd.nodes[sg_zero_id] = LogicalNode(
                id=sg_zero_id,
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                attributes={"value": 0.0},
                shape_metadata=sg_sh,
            )
            jvp_primals.append(sg_id)
            jvp_tangents.append(sg_zero_id)

    proven_jvp = jvp_proven(ad_fwd, primals=jvp_primals, tangents=jvp_tangents, outputs=primary_ids)
    jvp_graph = proven_jvp.value.graph if isinstance(proven_jvp, Ok) else ir_jvp(ad_fwd, jvp_primals, jvp_tangents, primary_ids)
    tangent_out_ids = list(jvp_graph.outputs)

    aux_tensor_ids = [aid for is_t, aid, _, _, _ in aux_entries if is_t and aid is not None]
    for extra_oid in [*primary_ids, *aux_tensor_ids]:
        if extra_oid not in jvp_graph.outputs:
            jvp_graph.outputs.append(extra_oid)

    if outer_traced:
        outer_p_raw, _, _ = TracingNodeBuilder.extract_proxy_inputs(list(valid_primals))
        outer_t_raw, _, _ = TracingNodeBuilder.extract_proxy_inputs(list(valid_tangents))
        outer_p_ids = [oid if isinstance(oid, str) else str(oid[0]) for oid in outer_p_raw]
        outer_t_ids = [oid if isinstance(oid, str) else str(oid[0]) for oid in outer_t_raw]
        full_in_map = {**dict(zip(primal_in_ids, outer_p_ids)), **dict(zip(tangent_in_ids, outer_t_ids))}
        for sg_id, src_id in sg_sources.items():
            full_in_map[sg_id] = full_in_map.get(src_id, src_id)
        id_map = inline_subgraph_into_active_trace(jvp_graph, full_in_map, prefix="jvp")

        traced_primal_outs: list[PyTree] = [ndarray(Tensor(data=ProxyTensor(id=id_map.get(pid, pid), shape=psh, dtype=pdt.value), config=TensorConfig(shape=psh, dtype=pdt, device=None))) for pid, (psh, pdt) in zip(primary_ids, primary_specs)]
        traced_tangent_outs: list[PyTree] = [ndarray(Tensor(data=ProxyTensor(id=id_map.get(tid, tid), shape=psh, dtype=pdt.value), config=TensorConfig(shape=psh, dtype=pdt, device=None))) for tid, (psh, pdt) in zip(tangent_out_ids, primary_specs)]
        primal_out_val = tree_unflatten(primary_treedef, traced_primal_outs)
        tangent_out_val = tree_unflatten(primary_treedef, traced_tangent_outs)
        if has_aux and aux_treedef is not None:
            traced_aux_outs: list[PyTree] = [ndarray(Tensor(data=ProxyTensor(id=id_map.get(aid, aid), shape=ash, dtype=adt.value), config=TensorConfig(shape=ash, dtype=adt, device=None))) if (is_t and aid is not None) else raw_static for is_t, aid, raw_static, ash, adt in aux_entries]
            return primal_out_val, tangent_out_val, tree_unflatten(aux_treedef, traced_aux_outs)
        return primal_out_val, tangent_out_val

    inputs = {
        **{pid: p.to_backend_array() for pid, p in zip(primal_in_ids, valid_primals)},
        **{tid: t.to_backend_array() for tid, t in zip(tangent_in_ids, valid_tangents)},
    }
    for sg_id, src_id in sg_sources.items():
        if src_id in inputs:
            inputs[sg_id] = inputs[src_id]
    res = evaluate_jax_graph(jvp_graph, inputs)

    eager_primal_outs: list[PyTree] = [ndarray(compiler_ops.array(res[pid])) for pid in primary_ids]
    eager_tangent_outs: list[PyTree] = [reshape(ndarray(compiler_ops.array(res[tid])), [int(d) for d in psh if isinstance(d, int)]) if ndarray(compiler_ops.array(res[tid])).shape != psh else ndarray(compiler_ops.array(res[tid])) for tid, (psh, _) in zip(tangent_out_ids, primary_specs)]
    primal_out_eager = tree_unflatten(primary_treedef, eager_primal_outs)
    tangent_out_eager = tree_unflatten(primary_treedef, eager_tangent_outs)
    if has_aux and aux_treedef is not None:
        eager_aux_outs: list[PyTree] = [ndarray(compiler_ops.array(res[aid])) if (is_t and aid is not None) else raw_static for is_t, aid, raw_static, _, _ in aux_entries]
        return primal_out_eager, tangent_out_eager, tree_unflatten(aux_treedef, eager_aux_outs)
    return primal_out_eager, tangent_out_eager


@typing.overload
def vjp(
    fun: Callable[P, tuple[_ValT, _AuxT]],
    *primals: PyTree,
    has_aux: Literal[True],
) -> tuple[_ValT, Callable[[_ValT], tuple[ndarray, ...]], _AuxT]:
    """Overload for :func:`vjp` with ``has_aux=True``.

    Args:
        fun: Function returning ``(output, aux)``.
        *primals: Primal argument values.
        has_aux: Must be ``True``.

    Returns:
        tuple[_ValT, Callable[[_ValT], tuple[ndarray, ...]], _AuxT]: ``(primal_out, vjp_fun, aux)``.
    """


@typing.overload
def vjp(
    fun: Callable[P, _ValT],
    *primals: PyTree,
    has_aux: Literal[False] = False,
) -> tuple[_ValT, Callable[[_ValT], tuple[ndarray, ...]]]:
    """Overload for :func:`vjp` with ``has_aux=False`` preserving ``_ValT``.

    Args:
        fun: Function to be differentiated.
        *primals: Primal argument values.
        has_aux: Must be ``False``.

    Returns:
        tuple[_ValT, Callable[[_ValT], tuple[ndarray, ...]]]: ``(primal_out, vjp_fun)``.
    """


@typing.overload
def vjp(
    fun: Callable[P, PyTree],
    *primals: PyTree,
    has_aux: bool = False,
) -> tuple[PyTree, ...]:
    """General overload for :func:`vjp` with dynamic ``has_aux``.

    Args:
        fun: Function to be differentiated.
        *primals: Primal argument values.
        has_aux: Whether ``fun`` returns ``(output, aux)``.

    Returns:
        tuple[PyTree, ...]: ``(primal_out, vjp_fun[, aux])``.
    """


def vjp(
    fun: Callable[P, PyTree],
    *primals: PyTree,
    has_aux: bool = False,
) -> tuple[PyTree, ...]:
    """Compute the reverse-mode vector-Jacobian product of ``fun`` at ``primals``.

    Args:
        fun: Function to be differentiated.
        *primals: Primal argument values.
        has_aux: Whether ``fun`` returns ``(output, aux)``.

    Returns:
        tuple[PyTree, ...]: ``(primal_out, vjp_fun)`` or ``(primal_out, vjp_fun, aux)`` when ``has_aux=True``.
    """
    vfun = as_variadic_callable(fun)
    if isinstance(fun, CustomVJPWrapper) and fun.fwd is not None and fun.bwd is not None:
        fwd_fn = fun.fwd
        bwd_fn = fun.bwd
        fwd_res = fwd_fn(*primals)
        primal_out, residuals = fwd_res if isinstance(fwd_res, tuple) and len(fwd_res) == 2 else (fwd_res, None)
        nondiff = [primals[i] for i in fun.nondiff_argnums if i < len(primals)]

        def _custom_vjp_fun(cotangent: PyTree) -> tuple[PyTree, ...]:
            """Evaluate custom VJP backward rule.

            Args:
                cotangent: Output cotangent.

            Returns:
                tuple[PyTree, ...]: Tuple of input cotangents.
            """
            res = bwd_fn(*nondiff, residuals, cotangent) if nondiff else bwd_fn(residuals, cotangent)
            return res if isinstance(res, tuple) else (res,)

        return (primal_out, _custom_vjp_fun, None) if has_aux else (primal_out, _custom_vjp_fun)

    raw_out = vfun(*primals)
    if has_aux and isinstance(raw_out, tuple) and len(raw_out) == 2:
        primal_out, aux = raw_out
    else:
        primal_out, aux = raw_out, None

    all_argnums = tuple(range(len(primals)))

    def vjp_fun(cotangent: PyTree) -> tuple[PyTree, ...]:
        """Pull back ``cotangent`` through ``fun`` at ``primals``.

        Args:
            cotangent: Output cotangent matching ``primal_out``.

        Returns:
            tuple[PyTree, ...]: Tuple of cotangents with respect to ``primals``.
        """
        cot_leaves, _ = tree_flatten(cotangent)

        def _weighted_scalar(*args: PyTree) -> ndarray:
            """Compute inner product of ``fun(*args)`` with ``cotangent``.

            Args:
                *args: Primal arguments.

            Returns:
                ndarray: Scalar inner product.
            """
            r = vfun(*args)
            p_out = r[0] if (has_aux and isinstance(r, tuple) and len(r) == 2) else r
            out_leaves, _ = tree_flatten(p_out)
            terms = [jnp_sum(ndarray(_to_tensor(o_l if isinstance(o_l, (ndarray, Tensor, int, float, complex, bool)) else 0.0)) * ndarray(_to_tensor(c_l if isinstance(c_l, (ndarray, Tensor, int, float, complex, bool)) else 0.0))) for o_l, c_l in zip(out_leaves, cot_leaves)]
            total = terms[0]
            for term in terms[1:]:
                total = total + term
            return total

        g_res = grad(_weighted_scalar, argnums=all_argnums)(*primals)
        return g_res if isinstance(g_res, tuple) else (g_res,)

    if has_aux:
        return primal_out, vjp_fun, aux
    return primal_out, vjp_fun


@typing.overload
def linearize(
    fun: Callable[P, tuple[_ValT, _AuxT]],
    *primals: PyTree,
    has_aux: Literal[True],
) -> tuple[_ValT, Callable[P, _ValT], _AuxT]:
    """Overload for :func:`linearize` with ``has_aux=True``.

    Args:
        fun: Function returning ``(output, aux)``.
        *primals: Primal argument values.
        has_aux: Must be ``True``.

    Returns:
        tuple[_ValT, Callable[P, _ValT], _AuxT]: ``(primal_out, jvp_fun, aux)``.
    """


@typing.overload
def linearize(
    fun: Callable[P, _ValT],
    *primals: PyTree,
    has_aux: Literal[False] = False,
) -> tuple[_ValT, Callable[P, _ValT]]:
    """Overload for :func:`linearize` with ``has_aux=False`` preserving ``_ValT``.

    Args:
        fun: Function to be linearized.
        *primals: Primal argument values.
        has_aux: Must be ``False``.

    Returns:
        tuple[_ValT, Callable[P, _ValT]]: ``(primal_out, jvp_fun)``.
    """


@typing.overload
def linearize(
    fun: Callable[P, PyTree],
    *primals: PyTree,
    has_aux: bool = False,
) -> tuple[PyTree, ...]:
    """General overload for :func:`linearize` with dynamic ``has_aux``.

    Args:
        fun: Function to be linearized.
        *primals: Primal argument values.
        has_aux: Whether ``fun`` returns ``(output, aux)``.

    Returns:
        tuple[PyTree, ...]: ``(primal_out, jvp_fun[, aux])``.
    """


def linearize(
    fun: Callable[P, PyTree],
    *primals: PyTree,
    has_aux: bool = False,
) -> tuple[PyTree, ...]:
    """Produce a linear approximation to ``fun`` at ``primals`` using :func:`jvp`.

    Args:
        fun: Function to be linearized.
        *primals: Primal argument values.
        has_aux: Whether ``fun`` returns ``(output, aux)``.

    Returns:
        tuple[PyTree, ...]: ``(primal_out, jvp_fun)`` or ``(primal_out, jvp_fun, aux)``.
    """
    raw_out = as_variadic_callable(fun)(*primals)
    if has_aux and isinstance(raw_out, tuple) and len(raw_out) == 2:
        primal_out, aux = raw_out
    else:
        primal_out, aux = raw_out, None

    def jvp_fun(*tangents: PyTree) -> PyTree:
        """Evaluate the linearized tangent map at ``tangents``.

        Args:
            *tangents: Input tangent vectors matching ``primals``.

        Returns:
            PyTree: Output tangent PyTree.
        """
        res = jvp(fun, primals, tangents, has_aux=has_aux)
        return res[1]

    if has_aux:
        return primal_out, jvp_fun, aux
    return primal_out, jvp_fun


@typing.overload
def linear_transpose(fun: Callable[P, R]) -> Callable[P, R]:
    """Overload for :func:`linear_transpose` when no example ``primals`` are supplied.

    Args:
        fun: Linear callable.

    Returns:
        Callable[P, R]: Passthrough callable when no primal structure is specified.
    """


@typing.overload
def linear_transpose(
    fun: Callable[P, PyTree],
    primal0: PyTree,
    /,
    *primals: PyTree,
) -> VariadicCallable[tuple[ndarray, ...]]:
    """Overload for :func:`linear_transpose` with example ``primals``.

    Args:
        fun: Linear callable.
        primal0: First example primal input.
        *primals: Additional example primal inputs.

    Returns:
        VariadicCallable[tuple[ndarray, ...]]: Transposed linear function returning a tuple of cotangents.
    """


def linear_transpose(
    fun: Callable[P, R],
    *primals: PyTree,
) -> Callable[P, R] | VariadicCallable[tuple[ndarray, ...]]:
    """Transpose a function that is promised to be linear in ``primals``.

    Args:
        fun: Linear callable.
        *primals: Example inputs specifying shape and dtype structure.

    Returns:
        Callable[P, R] | VariadicCallable[tuple[ndarray, ...]]: Transposed linear function returning a tuple of cotangents.
    """
    if not primals:
        return fun

    _, vjp_fn = vjp(as_variadic_callable(fun), *primals, has_aux=False)
    return as_variadic_callable(vjp_fn)


@typing.overload
def jacfwd(
    fun: Callable[P, ArrayLikeSpec],
    argnums: int = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
) -> Callable[P, ndarray]:
    """Overload for :func:`jacfwd` on single-array functions returning ``ndarray``.

    Args:
        fun: Array-valued function whose Jacobian is computed.
        argnums: Single positional argument index.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, ndarray]: Function returning Jacobian ``ndarray``.
    """


@typing.overload
def jacfwd(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
) -> Callable[P, PyTree]:
    """General overload for :func:`jacfwd` on arbitrary PyTree functions.

    Args:
        fun: Function whose Jacobian is computed.
        argnums: Argument index or sequence of indices.
        has_aux: Whether ``fun`` returns ``(output, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, PyTree]: Function returning Jacobian PyTree.
    """


def jacfwd(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
) -> Callable[P, PyTree]:
    """Compute the Jacobian of ``fun`` evaluated column-by-column using forward-mode AD (:func:`jvp`).

    Args:
        fun: Function whose Jacobian is to be computed.
        argnums: Argument index or sequence of indices to differentiate with respect to.
        has_aux: Whether ``fun`` returns ``(output, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, PyTree]: Function that evaluates the Jacobian of ``fun``.
    """
    _ = holomorphic
    vfun = as_variadic_callable(fun)

    def wrapper(*args: P.args, **kwargs: P.kwargs) -> PyTree:
        """Evaluate the forward-mode Jacobian at ``args`` and ``kwargs``.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            PyTree: Evaluated Jacobian tensor (or tuple of Jacobians when ``argnums`` is a sequence).
        """
        pos_args: list[PyTree] = list(as_variadic_callable(lambda *xs, **kws: xs)(*args, **kwargs))
        kw_args: dict[str, PyTree] = dict(as_variadic_callable(lambda *xs, **kws: kws)(*args, **kwargs))

        def _bound_fun(*inner_pos: PyTree) -> PyTree:
            """Bind ``kw_args`` so :func:`jvp` differentiates over positional ``inner_pos``.

            Args:
                *inner_pos: Positional arguments.

            Returns:
                PyTree: Result of ``fun(*inner_pos, **kw_args)``.
            """
            return vfun(*inner_pos, **kw_args)

        def _zero_leaf(leaf: PyTree) -> PyTree:
            """Create a zero tangent matching ``leaf``.

            Args:
                leaf: Input primal leaf.

            Returns:
                PyTree: Zero array matching ``leaf``.
            """
            return zeros_like(ndarray(_to_tensor(leaf if isinstance(leaf, (ndarray, Tensor, int, float, complex, bool)) else 0.0)))

        arg_indices = [argnums] if isinstance(argnums, int) else list(argnums)
        zero_tangents_base = [tree_map(_zero_leaf, a) for a in pos_args]
        jac_per_arg: list[PyTree] = []
        aux_captured: PyTree = None

        for target_idx in arg_indices:
            x_raw = pos_args[target_idx]
            t_in = _to_tensor(x_raw if isinstance(x_raw, (ndarray, Tensor, int, float, complex, bool)) else 0.0)
            x_target = ndarray(t_in)
            in_dims = [int(d) for d in t_in.shape if isinstance(d, int)]
            if not in_dims:
                tangents_0d = list(zero_tangents_base)
                tangents_0d[target_idx] = ones_like(x_target)
                jvp_out = jvp(_bound_fun, pos_args, tangents_0d, has_aux=has_aux)
                jac_per_arg.append(jvp_out[1])
                if has_aux and len(jvp_out) == 3:
                    aux_captured = jvp_out[2]
                continue

            num_in = math.prod(in_dims)
            flat_zeros = zeros_like(reshape(x_target, (num_in,)))
            cols: list[ndarray] = []
            out_shape: list[int] = []
            for col_idx in range(num_in):
                basis_flat = flat_zeros.at[col_idx].set(1.0)
                basis = reshape(basis_flat, in_dims)
                step_tangents = list(zero_tangents_base)
                step_tangents[target_idx] = basis
                jvp_col = jvp(_bound_fun, pos_args, step_tangents, has_aux=has_aux)
                if col_idx == 0:
                    p0 = jvp_col[0]
                    t0 = _to_tensor(p0 if isinstance(p0, (ndarray, Tensor, int, float, complex, bool)) else 0.0)
                    out_shape = [int(d) for d in t0.shape if isinstance(d, int)]
                    if has_aux and len(jvp_col) == 3:
                        aux_captured = jvp_col[2]
                c_val = jvp_col[1]
                cols.append(c_val if isinstance(c_val, ndarray) else ndarray(_to_tensor(c_val if isinstance(c_val, (Tensor, int, float, complex, bool)) else 0.0)))

            stacked_cols = stack(cols, axis=len(out_shape))
            jac_per_arg.append(reshape(stacked_cols, (*out_shape, *in_dims)))

        final_jac: PyTree = jac_per_arg[0] if isinstance(argnums, int) else tuple(jac_per_arg)
        if has_aux:
            return final_jac, aux_captured
        return final_jac

    return wrapper


@typing.overload
def jacrev(
    fun: Callable[P, ArrayLikeSpec],
    argnums: int = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
    allow_int: bool = False,
) -> Callable[P, ndarray]:
    """Overload for :func:`jacrev` on single-array functions returning ``ndarray``.

    Args:
        fun: Array-valued function whose Jacobian is computed.
        argnums: Single positional argument index.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is permitted.

    Returns:
        Callable[P, ndarray]: Function returning Jacobian ``ndarray``.
    """


@typing.overload
def jacrev(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
) -> Callable[P, PyTree]:
    """General overload for :func:`jacrev` on arbitrary PyTree functions.

    Args:
        fun: Function whose Jacobian is computed.
        argnums: Argument index or sequence of indices.
        has_aux: Whether ``fun`` returns ``(output, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is permitted.

    Returns:
        Callable[P, PyTree]: Function returning Jacobian PyTree.
    """


def jacrev(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
    allow_int: bool = False,
) -> Callable[P, PyTree]:
    """Compute the Jacobian of ``fun`` evaluated row-by-row using reverse-mode AD.

    Args:
        fun: Function whose Jacobian is to be computed.
        argnums: Argument index or sequence of indices to differentiate with respect to.
        has_aux: Whether ``fun`` returns ``(output, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.
        allow_int: Whether integer differentiation is permitted.

    Returns:
        Callable[P, PyTree]: Function that evaluates the Jacobian of ``fun``.
    """
    _ = holomorphic
    vfun = as_variadic_callable(fun)

    def wrapper(*args: P.args, **kwargs: P.kwargs) -> PyTree:
        """Evaluate the Jacobian at ``args`` and ``kwargs``.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            PyTree: Evaluated Jacobian tensor or PyTree of Jacobian tensors.
        """
        pos_args: list[PyTree] = list(as_variadic_callable(lambda *xs, **kws: xs)(*args, **kwargs))
        kw_args: dict[str, PyTree] = dict(as_variadic_callable(lambda *xs, **kws: kws)(*args, **kwargs))
        raw = vfun(*pos_args, **kw_args)
        out = raw[0] if (has_aux and isinstance(raw, tuple) and len(raw) == 2) else raw
        t_out = _to_tensor(out if isinstance(out, (ndarray, Tensor, int, float, complex, bool)) else 0.0)
        out_dims = [int(d) for d in t_out.shape if isinstance(d, int)]
        if not out_dims:
            _, aux_val, selected_grad = _value_and_grad_impl(fun, argnums, has_aux, pos_args, kw_args)
            return (selected_grad, aux_val) if has_aux else selected_grad

        num_elems = int(math.prod(out_dims))
        rows: list[ndarray] = []

        def _make_elem_fn(elem_idx: int) -> VariadicCallable[ndarray]:
            """Build a scalar element selector closure for flattened output index ``elem_idx``.

            Args:
                elem_idx: Flattened output element index.

            Returns:
                VariadicCallable[ndarray]: Pure callable returning ``flat[elem_idx]``.
            """

            def _elem_fn(*inner_args: PyTree, **inner_kwargs: PyTree) -> ndarray:
                """Select the ``elem_idx``-th flattened element of ``fun`` output.

                Args:
                    *inner_args: Positional arguments.
                    **inner_kwargs: Keyword arguments.

                Returns:
                    ndarray: Scalar element ``elem_idx``.
                """
                r = vfun(*inner_args, **inner_kwargs)
                val = r[0] if (has_aux and isinstance(r, tuple) and len(r) == 2) else r
                val_arr = val if isinstance(val, ndarray) else ndarray(_to_tensor(val if isinstance(val, (Tensor, int, float, complex, bool)) else 0.0))
                flat = reshape(val_arr, (num_elems,))
                return flat[elem_idx]

            return _elem_fn

        for idx in range(num_elems):
            row_g = grad(_make_elem_fn(idx), argnums=argnums, allow_int=allow_int)(*pos_args, **kw_args)
            rows.append(row_g if isinstance(row_g, ndarray) else ndarray(_to_tensor(row_g if isinstance(row_g, (Tensor, int, float, complex, bool)) else 0.0)))

        stacked = stack(rows, axis=0)
        in_idx = argnums if isinstance(argnums, int) else argnums[0]
        x_in_raw = pos_args[in_idx]
        t_in = _to_tensor(x_in_raw if isinstance(x_in_raw, (ndarray, Tensor, int, float, complex, bool)) else 0.0)
        in_dims = [int(d) for d in t_in.shape if isinstance(d, int)]
        jac = reshape(stacked, (*out_dims, *in_dims))
        if has_aux and isinstance(raw, tuple) and len(raw) == 2:
            return jac, raw[1]
        return jac

    return wrapper


@typing.overload
def jacobian(
    fun: Callable[P, ArrayLikeSpec],
    argnums: int = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
) -> Callable[P, ndarray]:
    """Overload for :func:`jacobian` on single-array functions returning ``ndarray``.

    Args:
        fun: Array-valued function to differentiate.
        argnums: Single positional argument index.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, ndarray]: Function returning Jacobian ``ndarray``.
    """


@typing.overload
def jacobian(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
) -> Callable[P, PyTree]:
    """General overload for :func:`jacobian` on arbitrary PyTree functions.

    Args:
        fun: Function to differentiate.
        argnums: Argument index or sequence of indices.
        has_aux: Whether ``fun`` returns ``(output, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, PyTree]: Function returning Jacobian PyTree.
    """


def jacobian(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
) -> Callable[P, PyTree]:
    """Compute the Jacobian of ``fun`` (alias for :func:`jacrev`).

    Args:
        fun: Function to be differentiated.
        argnums: Argument index or indices to differentiate with respect to.
        has_aux: Whether the function returns auxiliary data.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, PyTree]: A function that evaluates the Jacobian.
    """
    return jacrev(fun, argnums=argnums, has_aux=has_aux, holomorphic=holomorphic)


@typing.overload
def hessian(
    fun: Callable[P, ArrayLikeSpec],
    argnums: int = 0,
    has_aux: Literal[False] = False,
    holomorphic: bool = False,
) -> Callable[P, ndarray]:
    """Overload for :func:`hessian` on single-array scalar functions returning ``ndarray``.

    Args:
        fun: Scalar-valued function to be twice differentiated.
        argnums: Single positional argument index.
        has_aux: Must be ``False``.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, ndarray]: Function returning Hessian ``ndarray``.
    """


@typing.overload
def hessian(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
) -> Callable[P, PyTree]:
    """General overload for :func:`hessian` on arbitrary PyTree functions.

    Args:
        fun: Scalar-valued function to be twice differentiated.
        argnums: Argument index or sequence of indices.
        has_aux: Whether ``fun`` returns ``(output, aux)``.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, PyTree]: Function returning Hessian PyTree.
    """


def hessian(
    fun: Callable[P, PyTree],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
    holomorphic: bool = False,
) -> Callable[P, PyTree]:
    """Compute the analytical Hessian matrix of ``fun`` via forward-over-reverse AD (``jacfwd(jacrev(fun))``).

    Args:
        fun: Scalar-valued function to be twice differentiated.
        argnums: Argument index or indices to differentiate with respect to.
        has_aux: Whether the function returns auxiliary data.
        holomorphic: Whether ``fun`` is holomorphic.

    Returns:
        Callable[P, PyTree]: A function that evaluates the exact analytical Hessian.
    """
    return jacfwd(
        jacrev(fun, argnums=argnums, has_aux=has_aux, holomorphic=holomorphic),
        argnums=argnums,
        has_aux=has_aux,
        holomorphic=holomorphic,
    )


__all__ = [
    "CustomJVPWrapper",
    "CustomVJPWrapper",
    "custom_gradient",
    "custom_jvp",
    "custom_vjp",
    "grad",
    "hessian",
    "jacfwd",
    "jacobian",
    "jacrev",
    "jvp",
    "linear_transpose",
    "linearize",
    "value_and_grad",
    "vjp",
]
