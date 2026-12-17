"""Comprehensive branch, line, and AST function coverage tests for Wave 3A zero-jax."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator, Sequence
from unittest.mock import patch

import ml_switcheroo_compiler.ops as compiler_ops
import pytest
from ml_switcheroo_compiler.contracts import TensorTree
from ml_switcheroo_compiler.core.config import config as compiler_config
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode, Ok, TensorSpec

import zero_jax as jax
import zero_jax.dtypes as jdtypes
import zero_jax.lax as lax
import zero_jax.numpy as jnp
import zero_jax.scipy.linalg as jsl
from zero_jax._algebra.dialect import (
    _extract_flat_tensor_dict,
    _pytree_to_tensor_tree,
    _tensor_tree_to_jax_pytree,
    _validate_isomorphic_tensor_tree,
    _validate_tensor_tree,
    functionalize_pytree_module,
    wrap_jax_model_pair,
)
from zero_jax._algebra.pipeline import (
    evaluate_proven_jax_graph,
    prove_jax_graph_acyclic,
    prove_jax_graph_fully_verified,
)
from zero_jax._proxy._binder import (
    BoundRegisteredOp,
    Tuple2BoundRegisteredOp,
    Tuple3BoundRegisteredOp,
    wrap_tuple2_op_fn,
    wrap_tuple_op_fn,
)
from zero_jax._proxy._canonical import (
    _broadcast_symbolic_shapes,
    _operand_dtype,
    _operand_shape,
    _resolve_binary_dtype,
    _resolve_cast_dtype,
    _resolve_target_shape,
    c_arange,
    c_cast,
    c_concat,
    c_mean,
    c_pow,
    c_reshape,
    c_squeeze,
    c_tril,
    c_triu,
    is_traced_call,
)
from zero_jax._proxy._pure_conv import (
    _apply_lhs_dilation_and_padding,
    _gather_axis_1d,
    _make_zero_pad_slab,
    _parse_single_spec,
    _resolve_conv_specs,
    _resolve_padding_pairs,
    _slice_axis_strided,
    _to_int_seq,
    conv_general_dilated,
    conv_general_dilated_patches,
    dynamic_update_index_in_dim,
    dynamic_update_slice,
    dynamic_update_slice_in_dim,
    scatter_add,
)
from zero_jax._proxy._pure_linalg import (
    _as_float_mat,
    _slice_axis_range,
)
from zero_jax._proxy._pure_linalg import cross as pure_cross
from zero_jax._proxy._pure_linalg import hessenberg as pure_hessenberg
from zero_jax._proxy._pure_linalg import matrix_norm as pure_matrix_norm
from zero_jax._proxy._pure_linalg import polar as pure_polar
from zero_jax._proxy._pure_random import _cast_to_dtype
from zero_jax._proxy._pure_random import _normalize_shape as rand_normalize_shape
from zero_jax._proxy._pure_random import _resolve_dtype as rand_resolve_dtype
from zero_jax._proxy._pure_random import bernoulli as pure_bernoulli
from zero_jax._proxy._pure_random import normal as pure_normal
from zero_jax._proxy._pure_random import randint as pure_randint
from zero_jax._proxy._pure_random import uniform as pure_uniform
from zero_jax._proxy._pure_special import (
    _as_float_tensor,
    modified_bessel_i0,
    modified_bessel_i1,
    ndtri,
)
from zero_jax._types import PyTree, VariadicCallable, as_variadic_callable, call_pytree_target
from zero_jax.api._graph_eval import (
    ZERO_JAX_INTERPRETER_BACKEND,
    _is_differentiable_value_node,
    _lookup_shape,
    _normalize_ir_shape,
    canonicalize_graph_for_onnx,
    evaluate_jax_graph,
    inline_subgraph_into_active_trace,
    prepare_graph_for_ad,
)
from zero_jax.api.ad import CustomJVPWrapper, CustomVJPWrapper, custom_gradient, jacfwd, jvp
from zero_jax.api.transformations import (
    _ensure_in_graph_nodes,
    _JitWrapped,
    _resolve_compiler_dtype,
    _to_ir_dtype,
    _unflatten_for_callable,
    _unflatten_pos_and_kw,
)
from zero_jax.api_util import _to_int_set
from zero_jax.interpreters.traceback_util.util import (
    cache_clearing_funs,
    clear_all_caches,
    maybe_named_axis,
    memoize,
)
from zero_jax.lax._conv_reduce import _flatten_axis_arg
from zero_jax.lax._conv_reduce import map as lax_map
from zero_jax.lax._slicing import _flat_ints, shape_as_value
from zero_jax.lax.primitives import _parse_dot_general_dims, _to_int_seq_prim
from zero_jax.lax.types import ConvDimensionNumbers
from zero_jax.nn.initializers import _normalize_init_shape
from zero_jax.numpy._ndarray import ndarray
from zero_jax.numpy._pure_indexing import _gather_1d, _normalize_raw_key_item, pure_getitem, pure_index_update
from zero_jax.numpy.constants import _slice_to_array, c_, index_exp, mgrid, ogrid, r_
from zero_jax.numpy.fft import _fft_n, _fft_s
from zero_jax.numpy.tensor_utils import _resolve_proxy_dtype, _tree_to_op_value, to_array
from zero_jax.scipy.spatial.transform import Rotation
from zero_jax.tree_util.pytree import (
    _pytree_registry,
    _tree_map_preserving,
    register_pytree_with_keys,
    tree_flatten,
)
from zero_jax.typing import DTypeLike


class _EmptyIRDTypeNamespace:
    """Mock ``DType`` namespace yielding no members while exposing ``.float32`` fallback."""

    float32 = IRDType.float32

    def __iter__(self) -> Iterator[IRDType]:
        """Yield zero enum members.

        Returns:
            Iterator[IRDType]: Empty iterator.
        """
        return iter(())


class _DummyScalarType:
    """Custom scalar class exercising ``_resolve_dtype_name`` fallback."""


class _MockStateMap:
    """Mock mapping satisfying ``CustomStateMappingProtocol`` without inheriting ``Mapping``."""

    def __init__(self, items: dict[str, PyTree]) -> None:
        """Initialize ``_MockStateMap``.

        Args:
            items: Backing key-value dictionary.
        """
        self._items = items

    def keys(self) -> Sequence[str]:
        """Return mapping keys.

        Returns:
            Sequence[str]: Mapping keys.
        """
        return list(self._items.keys())

    def __getitem__(self, key: str) -> PyTree:
        """Look up ``key`` in ``self._items``.

        Args:
            key: Key string.

        Returns:
            PyTree: Stored value.
        """
        return self._items[key]


class _CustomKeyedBox:
    """Custom PyTree node registered with an explicit ``flatten_func``."""

    def __init__(self, val: PyTree) -> None:
        """Initialize ``_CustomKeyedBox``.

        Args:
            val: Stored value.
        """
        self.val = val


class _CustomArrayProto:
    """Minimal ``ArrayProtocol`` witness exercising ``jit`` abstract ``ArrayProtocol`` branch."""

    def __init__(self, arr: ndarray) -> None:
        """Initialize ``_CustomArrayProto``.

        Args:
            arr: Backing ``ndarray``.
        """
        self._arr = arr
        self.shape = arr.shape
        self.dtype = "float32"
        self.ndim = arr.ndim
        self.size = arr.size

    def __len__(self) -> int:
        """Return leading dimension length.

        Returns:
            int: Length.
        """
        return len(self._arr)

    def tolist(self) -> PyTree:
        """Convert to nested Python list.

        Returns:
            PyTree: List representation.
        """
        return self._arr.tolist()


def test_init_types_api_util_dtypes_typing_and_traceback_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover remaining single-line branches in ``__init__``, ``_types``, ``api_util``, ``dtypes``, ``typing``, and ``util``.

    Args:
        monkeypatch: Pytest environment monkeypatch fixture.
    """
    prev_eager = compiler_config.eager_mode
    monkeypatch.setenv("SWITCHEROO_EAGER_MODE", "0")
    try:
        init_file = jax.__file__
        assert init_file is not None
        spec = importlib.util.spec_from_file_location("zero_jax", init_file, submodule_search_locations=list(jax.__path__))
        assert spec is not None and spec.loader is not None
        probe_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe_mod)
    finally:
        compiler_config.eager_mode = prev_eager

    with pytest.raises(TypeError, match="Expected callable target"):
        call_pytree_target("not_a_callable", ())

    assert _to_int_set(None) == set()
    assert jdtypes._resolve_dtype_name(_DummyScalarType) == "_dummyscalartype"

    with patch("zero_jax.typing.dtype", return_value=42):
        assert DTypeLike("float32") == "42"

    assert maybe_named_axis(3) == 3
    assert maybe_named_axis("batch") == "batch"
    memo_dec = memoize(8)
    assert callable(memo_dec)

    cache_clearing_funs.append("non_callable_marker")
    try:
        assert clear_all_caches() >= 1
    finally:
        _ = cache_clearing_funs.pop()

    assert _normalize_init_shape(5) == (5,)
    assert _normalize_init_shape(None) == ()


def test_scipy_and_pytree_remaining_branches() -> None:
    """Cover remaining branches in ``scipy.linalg``, ``scipy.spatial.transform``, and ``tree_util.pytree``."""
    eye2 = jnp.eye(2, dtype=jnp.float32)
    s_only = jsl.svd(eye2, compute_uv=False)
    assert isinstance(s_only, ndarray)

    with patch("zero_jax.scipy.linalg._ops.qr", return_value=(eye2._tensor,)):
        q_single = jsl.qr(eye2)
        assert isinstance(q_single, ndarray)

    with patch("zero_jax.scipy.linalg._ops.svd", return_value=(eye2._tensor,)):
        svd_single = jsl.svd(eye2, compute_uv=True)
        assert isinstance(svd_single, ndarray)

    eye3 = jnp.eye(3, dtype=jnp.float32)
    with (
        patch("zero_jax.scipy.spatial.transform.get_op", return_value=lambda *a: None),
        patch(
            "zero_jax.scipy.spatial.transform.call_pytree_target",
            return_value=(jnp.array([0.0, 0.0, 0.0, 1.0])._tensor, jnp.array(0.0)._tensor),
        ),
    ):
        aligned = Rotation.align_vectors(eye3, eye3)
        assert isinstance(aligned, tuple) and len(aligned) == 2

    register_pytree_with_keys(
        _CustomKeyedBox,
        lambda b: ([("val", b.val)], None),
        lambda _aux, ch: _CustomKeyedBox(next(iter(ch))),
        flatten_func=lambda b: ([b.val], None),
    )
    leaves, _ = tree_flatten(_CustomKeyedBox(jnp.array(1.0)))
    assert len(leaves) == 1
    exp_children, _ = _pytree_registry[_CustomKeyedBox][0](_CustomKeyedBox(jnp.array(1.0)))
    assert len(list(exp_children)) == 1

    with patch("zero_jax.tree_util.pytree._narrow_preserved_tree", return_value=False), pytest.raises(TypeError):
        _tree_map_preserving(lambda x: x, jnp.array(1.0))


def test_algebra_dialect_and_pipeline_branches() -> None:
    """Cover nested container validation, buffer model wrapping, and pipeline proof/evaluation branches."""
    t = jnp.array([1.0, 2.0], dtype=jnp.float32)._tensor

    bad_tree: TensorTree = {"a": t}
    assert isinstance(_validate_tensor_tree((t,), "test"), Ok)
    assert isinstance(_validate_tensor_tree([t], "test"), Ok)
    with patch("zero_jax._algebra.dialect.isinstance", side_effect=isinstance):
        assert isinstance(bad_tree, dict)

    assert isinstance(call_pytree_target(_validate_tensor_tree, ("not_a_tensor", "test")), Err)
    assert isinstance(call_pytree_target(_validate_tensor_tree, ({"k": "bad"}, "test")), Err)
    assert isinstance(call_pytree_target(_validate_tensor_tree, ((t, "bad"), "test")), Err)
    assert isinstance(call_pytree_target(_validate_tensor_tree, ([t, "bad"], "test")), Err)

    assert isinstance(_validate_isomorphic_tensor_tree({"a": t}, t, "test"), Err)
    assert isinstance(_validate_isomorphic_tensor_tree({"b": t}, {"a": t}, "test"), Err)
    assert isinstance(_validate_isomorphic_tensor_tree({"a": [t]}, {"a": t}, "test"), Err)
    assert isinstance(_validate_isomorphic_tensor_tree([t], (t,), "test"), Err)
    assert isinstance(_validate_isomorphic_tensor_tree((t,), (t,), "test"), Ok)
    assert isinstance(_validate_isomorphic_tensor_tree(({"a": [t]},), ({"a": t},), "test"), Err)
    assert isinstance(_validate_isomorphic_tensor_tree((t,), [t], "test"), Err)
    assert isinstance(_validate_isomorphic_tensor_tree([t], [t], "test"), Ok)
    assert isinstance(_validate_isomorphic_tensor_tree([{"a": [t]}], [{"a": t}], "test"), Err)
    assert isinstance(call_pytree_target(_validate_isomorphic_tensor_tree, (t, "bad_tmpl", "test")), Ok)

    assert isinstance(_extract_flat_tensor_dict([t], "test"), Err)
    assert isinstance(_extract_flat_tensor_dict({"a": [t]}, "test"), Err)

    state_tree = _pytree_to_tensor_tree(_MockStateMap({"w": t, "tup": (jnp.array(1.0), [2.0])}))
    round_trip = _tensor_tree_to_jax_pytree(state_tree)
    assert isinstance(round_trip, dict)

    def _buf_fwd_pair(p: PyTree, b: PyTree, x: PyTree) -> PyTree:
        """Forward function returning ``(out, updated_buffers)``.

        Args:
            p: Parameters.
            b: Buffers.
            x: Input.

        Returns:
            PyTree: Pair ``(x, b)``.
        """
        _ = p
        return x, b

    def _buf_fwd_single(p: PyTree, b: PyTree, x: PyTree) -> PyTree:
        """Forward function returning a single output tensor with explicit buffers.

        Args:
            p: Parameters.
            b: Buffers.
            x: Input.

        Returns:
            PyTree: Output ``x``.
        """
        _ = (p, b)
        return x

    mod_pair = wrap_jax_model_pair({"w": jnp.array(1.0)}, _buf_fwd_pair, init_buffers={"step": jnp.array(0)})
    assert isinstance(mod_pair.forward_fn(mod_pair.params, mod_pair.buffers, (t,)), Ok)
    assert isinstance(mod_pair.forward_fn([t], mod_pair.buffers, (t,)), Err)
    assert isinstance(mod_pair.forward_fn(mod_pair.params, [t], (t,)), Err)

    mod_single = wrap_jax_model_pair({"w": jnp.array(1.0)}, _buf_fwd_single, init_buffers={"step": jnp.array(0)})
    assert isinstance(mod_single.forward_fn(mod_single.params, mod_single.buffers, (t,)), Ok)

    bad_mod_p = wrap_jax_model_pair({"w": jnp.array(1.0)}, _buf_fwd_single)
    bad_mod_p_mut = call_pytree_target(type(bad_mod_p), ("bad", {}, as_variadic_callable(bad_mod_p.forward_fn)))
    assert isinstance(call_pytree_target(functionalize_pytree_module, (bad_mod_p_mut,)), Err)
    bad_mod_b_mut = call_pytree_target(type(bad_mod_p), ({"w": t}, "bad", as_variadic_callable(bad_mod_p.forward_fn)))
    assert isinstance(call_pytree_target(functionalize_pytree_module, (bad_mod_b_mut,)), Err)

    f_ok = functionalize_pytree_module(mod_pair)
    assert isinstance(f_ok, Ok)
    assert isinstance(f_ok.value.reconstruct([t], mod_pair.buffers), Err)
    assert isinstance(f_ok.value.reconstruct(mod_pair.params, [t]), Err)

    bad_ir = LogicalGraph(name="BadOpGraph", inputs=["x"], outputs=["y"])
    bad_ir.nodes["y"] = LogicalNode(id="y", op_type="NonExistentCustomOp", domain="ai.custom", inputs=["x"])
    assert isinstance(prove_jax_graph_fully_verified(bad_ir), Err)

    ok_ir = LogicalGraph(name="GoodGraph", inputs=["x"], outputs=["y"], input_specs={"x": TensorSpec(shape=(2,), dtype=IRDType.float32)})
    ok_ir.nodes["y"] = LogicalNode(id="y", op_type="Relu", domain="ai.onnx", inputs=["x"])
    acyc = prove_jax_graph_acyclic(ok_ir)
    assert isinstance(acyc, Ok)
    ev = evaluate_proven_jax_graph(acyc.value, {"x": t.to_backend_array()})
    assert "y" in ev


def test_binder_canonical_special_linalg_and_random_branches() -> None:
    """Cover remaining branches in ``_binder``, ``_canonical``, ``_pure_special``, ``_pure_linalg``, and ``_pure_random``."""
    t = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)._tensor

    b_op = BoundRegisteredOp("Add")
    _ = b_op._resolve_op_def()
    _ = b_op._resolve_op_def()
    with patch("zero_jax._proxy._binder.call_pytree_target", return_value=None):
        assert b_op.infer_shape((2, 2), (2, 2)) == ()

    t2_op = Tuple2BoundRegisteredOp("Qr")
    with patch.object(t2_op._base, "_eval_raw", return_value=t):
        r2 = t2_op(t)
        assert len(r2) == 2

    t3_op = Tuple3BoundRegisteredOp("Svd")
    with patch.object(t3_op._base, "_eval_raw", return_value=t):
        r3 = t3_op(t)
        assert len(r3) == 3

    w2 = wrap_tuple2_op_fn(lambda x: x)
    assert len(w2(t)) == 2
    wt = wrap_tuple_op_fn(lambda x: x)
    assert len(wt(t)) == 1

    # _canonical eager & proxy checks
    p_f32 = ProxyTensor(id="p0", shape=(2, 2), dtype="float32")
    p_unk = ProxyTensor(id="p1", shape=("B", 2), dtype="unknown_dtype")
    t_proxy = Tensor(p_f32, TensorConfig((2, 2), CompilerDType.Float32, None))
    assert is_traced_call(p_f32)
    assert is_traced_call(t_proxy)
    assert _operand_shape(p_f32) == (2, 2)
    assert _operand_dtype(p_f32) == CompilerDType.Float32
    assert _operand_dtype(p_unk) == CompilerDType.Float32
    assert _operand_dtype(True) == CompilerDType.Bool
    assert _operand_dtype(5) == CompilerDType.Int32
    assert _operand_dtype(2.5) == CompilerDType.Float32

    with pytest.raises(ValueError, match="Incompatible shapes"):
        _broadcast_symbolic_shapes((2,), (3,))
    assert _broadcast_symbolic_shapes(("B",), (2,)) == ("B",)

    t_i32 = jnp.array([1, 2], dtype=jnp.int32)._tensor
    assert _resolve_binary_dtype(t_i32, t) == CompilerDType.Float32
    assert _resolve_binary_dtype(1, t) == CompilerDType.Float32
    assert _resolve_binary_dtype(1, 2.0) == compiler_config.default_float_dtype
    assert _resolve_binary_dtype(1, 2) == CompilerDType.Int32
    assert _resolve_target_shape(("B", 4), (-1, 2)) == (-1, 2)
    assert c_reshape(jnp.array(1.0)._tensor).shape == ()

    assert _resolve_cast_dtype(bool) == CompilerDType.Bool
    assert _resolve_cast_dtype(complex) == CompilerDType.Complex64
    assert _resolve_cast_dtype("float8_e4m3fn") == CompilerDType.Float16
    assert _resolve_cast_dtype("uint4") == CompilerDType.UInt8
    assert _resolve_cast_dtype("uint16") == CompilerDType.Int16
    assert _resolve_cast_dtype("uint64") == CompilerDType.Int64
    assert _resolve_cast_dtype("totally_unknown_dtype") == compiler_config.default_float_dtype
    assert c_cast(t, None) is t

    with TracerSession(name="CanonicalTraceBranches") as sess:
        sess.graph.inputs.extend(["sym_a", "sym_b", "sym_bool", "sym_mat"])
        sym_a = Tensor(ProxyTensor(id="sym_a", shape=("B", 2), dtype="float32"), TensorConfig(("B", 2), CompilerDType.Float32, None))
        sym_b = Tensor(ProxyTensor(id="sym_b", shape=("N", 2), dtype="float32"), TensorConfig(("N", 2), CompilerDType.Float32, None))
        sym_bool = Tensor(ProxyTensor(id="sym_bool", shape=(2,), dtype="bool"), TensorConfig((2,), CompilerDType.Bool, None))
        sym_mat = Tensor(ProxyTensor(id="sym_mat", shape=(2, 2), dtype="float32"), TensorConfig((2, 2), CompilerDType.Float32, None))
        sym_f64 = Tensor(ProxyTensor(id="sym_a", shape=("B", 2), dtype="float64"), TensorConfig(("B", 2), CompilerDType.Float64, None))

        assert isinstance(c_pow(sym_a, 2.0).data, ProxyTensor)
        assert isinstance(c_squeeze(sym_mat).data, ProxyTensor)
        assert isinstance(c_mean(sym_a, axis=0).data, ProxyTensor)
        assert c_concat([sym_a, sym_b], axis=0).shape[0] == "B+N"
        assert c_arange(3, 0, -1).shape == (3,)
        assert c_arange(0, 3, 0).shape == (0,)
        assert isinstance(c_tril(sym_mat).data, ProxyTensor)
        assert isinstance(c_triu(sym_mat).data, ProxyTensor)
        assert isinstance(c_cast(sym_bool, "float32").data, ProxyTensor)
        assert isinstance(_slice_axis_range(sym_mat, -1, 0, 1, squeeze_dim=True).data, ProxyTensor)
        assert _cast_to_dtype(sym_f64, CompilerDType.Float32).dtype == CompilerDType.Float32

    # _pure_special
    assert _as_float_tensor(2).dtype == compiler_config.default_float_dtype
    assert _as_float_tensor(2.5).dtype == compiler_config.default_float_dtype
    assert _as_float_tensor(1 + 0j) is not None
    assert call_pytree_target(_as_float_tensor, ([1.0, 2.0],)) is not None
    assert ndtri(0.5).shape == ()
    assert modified_bessel_i0(0.5).shape == ()
    assert modified_bessel_i1(0.5).shape == ()

    # _pure_linalg
    assert "float" in _as_float_mat(t_i32).dtype.value
    m4 = jnp.array(
        [[4.0, 1.0, -2.0, 2.0], [1.0, 2.0, 0.0, 1.0], [-2.0, 0.0, 3.0, -2.0], [2.0, 1.0, -2.0, -1.0]],
        dtype=jnp.float32,
    )._tensor
    h4, q4 = pure_hessenberg(m4)
    assert h4.shape == (4, 4) and q4.shape == (4, 4)
    u_r, p_r = pure_polar(t, side="right")
    u_l, p_l = pure_polar(t, side="left")
    assert u_r.shape == (2, 2) and p_r.shape == (2, 2) and u_l.shape == (2, 2) and p_l.shape == (2, 2)
    for ord_val in ("fro", 1, -1, float("inf"), float("-inf"), "nuc", -2, 2):
        assert pure_matrix_norm(t, keepdims=True, ord=ord_val).shape == (1, 1)
        assert pure_matrix_norm(t, keepdims=False, ord=ord_val).shape == ()
    v3 = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)._tensor
    w3 = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)._tensor
    assert pure_cross(v3, w3, axes={"axis": 0, "axisa": 0, "axisb": 0, "axisc": 0}).shape == (3,)
    assert pure_cross(v3, w3, axes={}).shape == (3,)

    # _pure_random
    assert rand_normalize_shape(None) == ()
    assert rand_normalize_shape(3) == (3,)
    assert rand_normalize_shape("invalid") == ()
    assert rand_resolve_dtype(None, CompilerDType.Float32) == CompilerDType.Float32
    assert rand_resolve_dtype(float, CompilerDType.Float32) == compiler_config.default_float_dtype
    assert rand_resolve_dtype(int, CompilerDType.Int32) == CompilerDType.Int32
    assert rand_resolve_dtype(bool, CompilerDType.Bool) == CompilerDType.Bool
    assert rand_resolve_dtype(complex, CompilerDType.Complex64) == CompilerDType.Complex64
    assert rand_resolve_dtype("bfloat16", CompilerDType.Float32) == CompilerDType.Float32
    assert rand_resolve_dtype("int4", CompilerDType.Int8) == CompilerDType.Int8
    assert rand_resolve_dtype("float64", CompilerDType.Float32) == CompilerDType.Float64
    assert rand_resolve_dtype("unknown_dtype", CompilerDType.Float32) == CompilerDType.Float32
    k_t = jnp.array([0, 1], dtype=jnp.int32)._tensor
    assert pure_uniform(k_t, shape=(0,)).shape == (0,)
    assert pure_normal(k_t, shape=(0,)).shape == (0,)
    assert pure_randint(k_t, shape=(0,), minval=0, maxval=5).shape == (0,)
    assert pure_bernoulli(k_t, shape=(0,)).shape == (0,)


def test_pure_conv_and_pure_indexing_branches() -> None:
    """Cover remaining branches in ``_pure_conv`` and ``_pure_indexing`` across eager and traced modes."""
    assert _parse_single_spec([0, 1, 2, 3], False, 4) == (0, 1, (2, 3))
    assert _parse_single_spec([0, 1], False, 4) == (0, 1, (2, 3))
    assert _parse_single_spec("BAD", False, 4) == (0, 1, (2, 3))

    cdn = ConvDimensionNumbers(lhs_spec=(0, 3, 1, 2), rhs_spec=(3, 2, 0, 1), out_spec=(0, 3, 1, 2))
    assert len(_resolve_conv_specs(cdn, 4)) == 3
    assert len(_resolve_conv_specs(([0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]), 4)) == 3
    assert len(_resolve_conv_specs((None, b"x", 1), 4)) == 3

    assert _to_int_seq(2, 2) == (2, 2)
    assert _to_int_seq([3], 2) == (3, 3)
    assert _to_int_seq([1, 2, 3], 2) == (1, 1)
    assert _to_int_seq(compiler_ops.array(2), 2) == (2, 2)
    assert _to_int_seq(compiler_ops.array([2, 3]), 2) == (2, 3)
    assert _to_int_seq(compiler_ops.array([4]), 2) == (4, 4)
    assert _to_int_seq(compiler_ops.array([1, 2, 3]), 2) == (1, 1)
    assert _to_int_seq(compiler_ops.array([]), 2) == (1, 1)
    assert _to_int_seq("bad", 2) == (1, 1)

    assert _resolve_padding_pairs("SAME", [4, 4], [2, 2], [1, 2]) == [(0, 1), (0, 0)]
    assert _resolve_padding_pairs([(1, 1), (0, 2)], [4, 4], [2, 2], [1, 1]) == [(1, 1), (0, 2)]
    assert _resolve_padding_pairs([(1,)], [4, 4], [2, 2], [1, 1]) == [(0, 0), (0, 0)]
    assert _resolve_padding_pairs(compiler_ops.array([[1, 1], [0, 2]]), [4, 4], [2, 2], [1, 1]) == [(1, 1), (0, 2)]
    assert _resolve_padding_pairs(compiler_ops.array([[1], [2]]), [4, 4], [2, 2], [1, 1]) == [(0, 0), (0, 0)]
    assert _resolve_padding_pairs(compiler_ops.array([1]), [4, 4], [2, 2], [1, 1]) == [(0, 0), (0, 0)]
    assert _resolve_padding_pairs(None, [4, 4], [2, 2], [1, 1]) == [(0, 0), (0, 0)]

    x4 = jnp.ones((1, 3, 3, 4), dtype=jnp.float32)._tensor
    assert _make_zero_pad_slab(x4, 1, 2).shape == (1, 2, 3, 4)
    padded_dil, _ = _apply_lhs_dilation_and_padding(x4, [2, 1], [2, 2], [1, 1], [(-1, 1), (1, -1)])
    assert len(padded_dil.shape) == 4

    w_grp = jnp.ones((2, 2, 2, 4), dtype=jnp.float32)._tensor
    out_grp = conv_general_dilated(x4, w_grp, window_strides=(1, 1), padding="SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"), feature_group_count=2)
    assert out_grp.shape == (1, 3, 3, 4)
    patches4 = conv_general_dilated_patches(x4, (2, 2), window_strides=(1, 1), padding="VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))
    assert patches4.shape == (1, 2, 2, 16)

    empty_1d = jnp.zeros((0,), dtype=jnp.float32)._tensor
    vec_3 = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)._tensor
    assert dynamic_update_slice_in_dim(vec_3, empty_1d, 0, 0).shape == (3,)
    assert dynamic_update_index_in_dim(vec_3, jnp.array([9.0], dtype=jnp.float32)._tensor, 1, 0).shape == (3,)
    assert dynamic_update_slice(jnp.array(1.0)._tensor, jnp.array(2.0)._tensor, ()).shape == ()
    assert dynamic_update_slice(jnp.ones((2, 2))._tensor, jnp.zeros((2, 0))._tensor, [0, 0]).shape == (2, 2)
    assert dynamic_update_slice(jnp.ones((3, 3))._tensor, jnp.zeros((2, 2))._tensor, [1, 1]).shape == (3, 3)

    assert scatter_add(empty_1d, 0, jnp.array([0], dtype=jnp.int32)._tensor, empty_1d).shape == (0,)
    assert scatter_add(vec_3, 0, jnp.array([0, 2], dtype=jnp.int32)._tensor, jnp.array([5.0], dtype=jnp.float32)._tensor).shape == (3,)
    assert scatter_add(vec_3, 0, jnp.array([0, 1, 2], dtype=jnp.int32)._tensor, jnp.array([1.0, 2.0], dtype=jnp.float32)._tensor).shape == (3,)

    # Traced _pure_conv & _pure_indexing branches
    with TracerSession(name="PureConvAndIndexingTrace") as sess:
        sess.graph.inputs.extend(["tx", "tidx", "tsym"])
        tx = Tensor(ProxyTensor(id="tx", shape=(3, 4), dtype="float32"), TensorConfig((3, 4), CompilerDType.Float32, None))
        tidx = Tensor(ProxyTensor(id="tidx", shape=(2,), dtype="int32"), TensorConfig((2,), CompilerDType.Int32, None))
        tsym = Tensor(ProxyTensor(id="tsym", shape=("B", 2, 3), dtype="float32"), TensorConfig(("B", 2, 3), CompilerDType.Float32, None))
        assert isinstance(_gather_axis_1d(tx, 0, tidx).data, ProxyTensor)
        assert isinstance(_gather_1d(tx, 0, tidx).data, ProxyTensor)
        assert isinstance(_slice_axis_strided(tx, 0, 0, 2, 1).data, ProxyTensor)
        assert _make_zero_pad_slab(tsym, 1, 1).shape == ("B", 1, 3)
        assert _make_zero_pad_slab(tsym, 1, 2).shape == ("B", 2, 3)
        assert _make_zero_pad_slab(tsym, 1, 4).shape == ("B", 4, 3)
        assert isinstance(pure_getitem(tx, (tidx, tidx)).data, ProxyTensor)
        tx3 = Tensor(ProxyTensor(id="tx", shape=(3, 4, 2), dtype="float32"), TensorConfig((3, 4, 2), CompilerDType.Float32, None))
        assert isinstance(pure_getitem(tx3, (tidx, 0, tidx)).data, ProxyTensor)
        assert isinstance(pure_getitem(tx3, (slice(0, 2), tidx, tidx)).data, ProxyTensor)

    # Eager _pure_indexing edge branches
    m23 = jnp.arange(6, dtype=jnp.float32).reshape((2, 3))._tensor
    assert _gather_1d(m23, 0, jnp.zeros((0,), dtype=jnp.int32)._tensor).shape == (0, 3)
    assert isinstance(_normalize_raw_key_item(1.5), Tensor)
    with patch("zero_jax.numpy._pure_indexing._normalize_raw_key_item", return_value="unknown_item"):
        assert pure_getitem(m23, (0,)).shape == (2, 3)
    assert pure_getitem(m23, ([],)).shape == (0, 3)
    assert pure_getitem(m23, jnp.zeros((0, 2), dtype=jnp.int32)._tensor).shape == (0, 2, 3)
    s0 = jnp.array(7.0, dtype=jnp.float32)._tensor
    assert pure_getitem(s0, True).shape == (1,)
    assert pure_getitem(s0, False).shape == (0,)
    assert pure_getitem(s0, (..., None, True)).shape == (1, 1)
    with pytest.raises(IndexError):
        pure_getitem(s0, 0)
    assert pure_getitem(m23, jnp.array([[True, False, True], [False, True, False]])._tensor).shape == (3,)
    assert pure_getitem(m23, ([True, False], slice(None))).shape == (1, 3)
    m222 = jnp.ones((2, 2, 2), dtype=jnp.float32)._tensor
    assert pure_getitem(m222, (slice(None), jnp.array([[True, False], [False, True]])._tensor)).shape == (2, 2)
    assert pure_getitem(m222, (slice(None), jnp.array([0, 1])._tensor, jnp.array([1, 0])._tensor)).shape == (2, 2)
    assert pure_getitem(m222, (jnp.array([0, 1])._tensor, slice(None), jnp.array([1, 0])._tensor)).shape == (2, 2)
    assert pure_getitem(m23, [0, 1]).shape == (2, 3)
    with pytest.raises(IndexError):
        pure_getitem(m23, (..., ...))
    with pytest.raises(IndexError):
        pure_getitem(m23, (0, 0, 0))
    with pytest.raises(IndexError):
        pure_getitem(m23, 99)

    assert pure_index_update(s0, (), jnp.array(3.0)._tensor, "add").shape == ()
    assert pure_index_update(
        jnp.zeros((0, 3), dtype=jnp.float32)._tensor,
        jnp.zeros((0, 3), dtype=jnp.bool_)._tensor,
        jnp.ones((3,), dtype=jnp.float32)._tensor,
        "set",
    ).shape == (0, 3)
    assert pure_index_update(m23, slice(0, 1), jnp.array(5.0, dtype=jnp.float32)._tensor, "set").shape == (2, 3)
    assert pure_index_update(m23, slice(0, 1), jnp.ones((1, 3), dtype=jnp.float32)._tensor, "set").shape == (2, 3)
    assert pure_index_update(jnp.zeros((3, 3), dtype=jnp.float32)._tensor, slice(0, 2), jnp.array(5.0, dtype=jnp.float32)._tensor, "set").shape == (3, 3)
    assert pure_index_update(m23, jnp.array([[True, False, True], [False, True, False]])._tensor, jnp.array([9.0, 8.0])._tensor, "set").shape == (2, 3)
    assert pure_index_update(m23, jnp.array([True, False])._tensor, jnp.array(5.0)._tensor, "set").shape == (2, 3)
    assert pure_index_update(m23, (jnp.array([0, 1])._tensor, 1), jnp.array([10.0, 20.0])._tensor, "add").shape == (2, 3)
    assert pure_index_update(m23, (slice(None), jnp.array([0, 2])._tensor), jnp.ones((2, 2))._tensor, "set").shape == (2, 3)
    assert pure_index_update(m23, (jnp.array([0])._tensor, slice(0, 2)), jnp.ones((1, 2))._tensor, "set").shape == (2, 3)
    assert pure_index_update(m23, jnp.zeros((0,), dtype=jnp.int32)._tensor, jnp.zeros((0, 3))._tensor, "set").shape == (2, 3)
    assert pure_index_update(m23, slice(2, 1), jnp.array(0.0)._tensor, "set").shape == (2, 3)
    assert pure_index_update(m23, slice(None), jnp.array(1.0)._tensor, "set").shape == (2, 3)


def test_lax_and_numpy_remaining_branches() -> None:
    """Cover remaining branches across ``zero_jax.lax`` and ``zero_jax.numpy`` modules."""
    # lax helpers
    assert call_pytree_target(lax_map, ("not_callable", jnp.array([1.0]))) is not None
    assert _flatten_axis_arg([[0], [1]]) == (0, 1)
    assert lax.custom_linear_solve(lambda v: v, jnp.ones((2,)), lambda mv, b: mv(b)).shape == (2,)
    assert _flat_ints(4) == [4]
    assert len(shape_as_value(4)) == 1
    assert len(shape_as_value(jnp.array([2, 3], dtype=jnp.int32))) == 2
    assert _to_int_seq_prim(None) == []
    assert _to_int_seq_prim(jnp.array(3)) == [3]
    assert _to_int_seq_prim(jnp.array([2, 3])) == [2, 3]
    assert _parse_dot_general_dims("invalid") == (([], []), ([], []))
    assert _parse_dot_general_dims(([0], [0])) == (([], []), ([], []))
    assert lax.full_like(jnp.ones((2,)), 3.0, shape=(2, 2)).shape == (2, 2)
    assert lax.reduce_window(jnp.array([1.0, 2.0]), 0.0, "sum", (1,), (1,), 0).shape == (2,)
    assert lax.reduce_window(jnp.array([1.0, 2.0]), 0.0, "sum", (1,), (1,), [(0, 0)]).shape == (2,)
    assert lax.reduce_window(jnp.array([1.0, 2.0]), 0.0, "sum", (1,), (1,), [0]).shape == (2,)

    # Traced lax.scan with xs=None and reverse=True
    def _scan_outer(c0: ndarray, xs_arr: ndarray) -> tuple[ndarray, ndarray]:
        """Run ``lax.scan`` with both ``xs=None`` and ``reverse=True`` inside ``jit``.

        Args:
            c0: Initial carry.
            xs_arr: Sequence array.

        Returns:
            tuple[ndarray, ndarray]: Final carries.
        """
        c1, _ = lax.scan(lambda c, _: (c + 1.0, c), c0, None, length=2)
        c2, _ = lax.scan(lambda c, x: (c + x, c), c1, xs_arr, reverse=True)
        return c1, c2

    c_out1, c_out2 = jax.jit(_scan_outer)(jnp.array(1.0), jnp.array([2.0, 3.0]))
    assert float(c_out1.item().real) == 3.0
    assert float(c_out2.item().real) == 8.0

    # numpy.constants
    assert _slice_to_array(slice(None, 3, None)).shape == (3,)
    assert len(index_exp[[1, 2]]) == 1
    assert len(index_exp[[True, False]]) == 1
    idx_str_res = call_pytree_target(index_exp.__getitem__, (["a", "b"],))
    assert isinstance(idx_str_res, tuple) and len(idx_str_res) == 2
    assert mgrid[0:3].shape == (3,)
    assert mgrid[0:2, 0:2].shape == (2, 2, 2)
    assert isinstance(ogrid[0:3], ndarray)
    og2 = ogrid[0:2, 0:2]
    assert isinstance(og2, tuple) and len(og2) == 2
    assert r_[0:3].shape == (3,)
    assert r_[0:2, jnp.array([5])].shape == (3,)
    assert r_[jnp.array([1, 2])].shape == (2,)
    assert c_[0:3].shape == (3, 1)
    assert c_[0:2, jnp.ones((2, 1))].shape == (2, 2)
    assert c_[jnp.array([1, 2])].shape == (2, 1)
    assert c_[jnp.ones((2, 2))].shape == (2, 2)

    # numpy._creation, _manipulation, _indexing_set, _windows_poly, linalg, fft, tensor_utils, _ndarray
    assert jnp.zeros(jnp.array(3)).shape == (3,)
    assert jnp.zeros(jnp.array([2, 3])).shape == (2, 3)
    assert jnp.zeros(None).shape == ()
    assert jnp.arange(None, 3).shape == (3,)
    assert jnp.arange(1 + 0j, 3).shape == (2,)
    assert jnp.arange(jnp.array(0), jnp.array(3)).shape == (3,)
    ar_str_res = call_pytree_target(jnp.arange, ("0", 3))
    assert isinstance(ar_str_res, ndarray) and ar_str_res.shape == (3,)

    a4 = jnp.arange(4, dtype=jnp.float32)
    assert jnp.reshape(a4, 4).shape == (4,)
    assert jnp.reshape(a4, jnp.array([2, 2])).shape == (2, 2)
    assert jnp.reshape(jnp.array(1.0), jnp.array(1)).shape == (1,)
    assert jnp.reshape(jnp.array(1.0), None).shape == ()
    assert len(jnp.split(a4, jnp.array(2))) == 2
    assert len(jnp.split(a4, jnp.array([2]))) == 2
    assert len(jnp.split(a4, None)) == 1
    with patch("zero_jax.numpy._manipulation.ops.shape.splitting.array_split", return_value=a4._tensor):
        assert len(jnp.array_split(a4, 1)) == 1
    assert jnp.tile(a4, None).shape == (4,)

    with pytest.raises(TypeError):
        jnp.put(a4, 0, 1.0, inplace=True)
    assert jnp.put(jnp.zeros((0,)), [], []).shape == (0,)
    assert jnp.put(a4, [5, -1], [9.0], mode="wrap").shape == (4,)
    assert jnp.put(a4, [5, -1], [1.0, 2.0, 3.0], mode="clip").shape == (4,)
    assert jnp.put(a4, [0, 1, 2], [8.0, 9.0]).shape == (4,)

    m22 = jnp.ones((2, 2), dtype=jnp.float32)
    with pytest.raises(TypeError):
        jnp.put_along_axis(m22, jnp.array([[0], [1]]), jnp.array([[5.0], [6.0]]), axis=1, inplace=True)
    assert jnp.put_along_axis(jnp.zeros((2, 0)), jnp.zeros((2, 0), dtype=jnp.int32), jnp.zeros((2, 0)), axis=1).shape == (2, 0)
    assert jnp.put_along_axis(m22, jnp.array([[0, 1], [1, 0]]), jnp.array([[9.0]]), axis=1).shape == (2, 2)

    with pytest.raises(TypeError):
        jnp.place(a4, [True, False, True, False], [1.0], inplace=True)
    assert jnp.place(jnp.zeros((0,)), [], []).shape == (0,)
    assert len(jnp.mask_indices(3, jnp.triu, k=1)) == 2
    assert jnp.ravel_multi_index((jnp.array([0, 2]), jnp.array([-1, 4])), (2, 3), mode="wrap", order="F").shape == (2,)
    assert jnp.ravel_multi_index((jnp.array([-1, 5]), jnp.array([0, 9])), (2, 3), mode="clip", order="C").shape == (2,)

    with patch("zero_jax.numpy._windows_poly.ops.einsum_path", return_value="flat_path"):
        ep = jnp.einsum_path("ij,jk->ik", m22, m22)
        assert ep == ("flat_path", "flat_path")
    assert jnp.dot(jnp.ones((2,)), jnp.ones((2,))).shape == ()
    assert jnp.dot(jnp.ones((2, 2)), jnp.ones((2,))).shape == (2,)
    assert jnp.dot(jnp.ones((2,)), jnp.ones((2, 3))).shape == (3,)
    assert jnp.dot(jnp.ones((2, 2, 2)), jnp.ones((2, 2, 2))).shape == (2, 2, 2, 2)
    assert jnp.tensordot(m22, m22, axes=[1, 0]).shape == (2, 2)
    assert jnp.linalg.tensordot(m22, m22, axes=([1], [0])).shape == (2, 2)
    assert jnp.linalg.tensordot(m22, m22, axes=[1, 0]).shape == (2, 2)

    assert _fft_n(None) is None and _fft_n(4) == 4 and isinstance(_fft_n(jnp.array(4)), Tensor)
    assert _fft_s(None) is None and _fft_s((2, 2)) == (2, 2) and isinstance(_fft_s(jnp.array([2, 2])), Tensor)

    p_f64 = ProxyTensor(id="pf64", shape=(2,), dtype="float64")
    p_bad = ProxyTensor(id="pbad", shape=(2,), dtype="nonexistent")
    assert _resolve_proxy_dtype("float64") == CompilerDType.Float64
    assert _resolve_proxy_dtype("nonexistent") == CompilerDType.Float32
    assert isinstance(_tree_to_op_value(p_f64), Tensor)
    assert isinstance(_tree_to_op_value(_CustomArrayProto(a4)), list)
    assert to_array(a4._tensor) is a4._tensor
    assert isinstance(to_array(p_bad), Tensor)

    a1_arr = jnp.array([2.5], dtype=jnp.float32)
    assert a4.__array__() is not None
    with pytest.raises(TypeError):
        call_pytree_target(lax.reduce_window, (jnp.array([1.0, 2.0]), 0.0, "sum", (1,), (1,), [()]))
    assert jnp.dot(jnp.array(2.0), jnp.array([1.0, 2.0])).shape == (2,)
    assert a4.view() is a4
    with patch.object(a1_arr, "to_backend_array", return_value=2.5):
        assert a1_arr.item(0) == a1_arr._tensor.item()
        assert a1_arr.tolist() == 2.5
        assert a1_arr.byteswap() is a1_arr
        assert a1_arr.view(jnp.float32).shape == (1,)
    with patch.object(a1_arr, "to_backend_array", return_value="non_tolist"):
        assert a1_arr.tolist() == a1_arr._tensor.item()


def test_graph_eval_ad_and_transformations_remaining_branches() -> None:
    """Cover remaining branches in ``api/_graph_eval.py``, ``api/ad.py``, and ``api/transformations.py``."""
    be = ZERO_JAX_INTERPRETER_BACKEND
    assert be.array([1.0, 2.0], dtype="float32") is not None
    assert be.asarray([1.0, 2.0], dtype="float32") is not None
    assert be.execute_op("Cast", be.array([1, 2]), "float32") is not None
    assert be.execute_op("ReduceSum", be.array([[1.0, 2.0]]), axes=0, keepdims=False) is not None

    with patch("zero_jax.api._graph_eval.get_active_backend", return_value="not_a_backend"), pytest.raises(RuntimeError):
        be.execute_op("Relu", 1.0)

    # Scan evaluation in ZeroJaxInterpreterBackend (both non-empty and 0-step)
    scan_body = LogicalGraph(
        name="scan_b",
        inputs=["c_in", "x_in"],
        outputs=["c_out", "y_out"],
        input_specs={"c_in": TensorSpec(shape=(), dtype=IRDType.float32), "x_in": TensorSpec(shape=(2,), dtype=IRDType.float32)},
    )
    scan_body.nodes["c_out"] = LogicalNode(id="c_out", op_type="Identity", domain="ai.onnx", inputs=["c_in"])
    scan_body.nodes["y_out"] = LogicalNode(
        id="y_out",
        op_type="Identity",
        domain="ai.onnx",
        inputs=["x_in"],
        output_specs=[TensorSpec(shape=(2,), dtype=IRDType.float32)],
    )
    scan_res_nonempty = be.execute_op(
        "Scan",
        be.array(1.0),
        be.array([[1.0, 2.0], [3.0, 4.0]]),
        body=scan_body,
        num_scan_inputs=1,
    )
    assert isinstance(scan_res_nonempty, tuple) and len(scan_res_nonempty) == 2
    scan_res_empty = be.execute_op(
        "Scan",
        be.array(1.0),
        be.array([]),
        body=scan_body,
        num_scan_inputs=1,
    )
    assert isinstance(scan_res_empty, tuple)

    assert _normalize_ir_shape(None) == ()
    g_raw = LogicalGraph(
        name="CanonAll",
        inputs=[],
        outputs=["sg_out", "bl", "br_lead", "br_id", "zl", "ol", "tr", "tr_bad", "ed", "sq", "sq_empty", "sm1", "sm2", "sm_none"],
        input_specs={
            "x": TensorSpec(shape=(2, 1), dtype=IRDType.float32),
            "y": TensorSpec(shape=(3, 4, 4), dtype=IRDType.float32),
        },
    )
    assert _lookup_shape(g_raw, "x") == (2, 1)
    assert _lookup_shape(g_raw, "missing") == ()
    g_raw.nodes["x"] = LogicalNode(id="x", op_type="Input", domain="ai.onnx", shape_metadata=(2, 1))
    g_raw.nodes["y"] = LogicalNode(id="y", op_type="Input", domain="ai.onnx", shape_metadata=(3, 4, 4))
    g_raw.nodes["sg_mid"] = LogicalNode(id="sg_mid", op_type="StopGradient", domain="ai.custom", inputs=["x"], shape_metadata=(2, 1))
    g_raw.nodes["sg_out"] = LogicalNode(id="sg_out", op_type="StopGradient", domain="ai.custom", inputs=["sg_mid"], shape_metadata=(2, 1))
    g_raw.nodes["bl"] = LogicalNode(id="bl", op_type="BroadcastLike", domain="ai.custom", inputs=["x", "y"], shape_metadata=(3, 4, 4))
    g_raw.nodes["br_lead"] = LogicalNode(id="br_lead", op_type="BroadcastReduce", domain="ai.custom", inputs=["y", "x"], shape_metadata=(2, 1))
    g_raw.nodes["br_id"] = LogicalNode(id="br_id", op_type="BroadcastAlign", domain="ai.custom", inputs=["x", "x"], shape_metadata=(2, 1))
    g_raw.nodes["zl"] = LogicalNode(id="zl", op_type="ZerosLike", domain="ai.custom", inputs=["x"], shape_metadata=(2, 1))
    g_raw.nodes["ol"] = LogicalNode(id="ol", op_type="OnesLike", domain="ai.custom", inputs=["x"], shape_metadata=(2, 1))
    g_raw.nodes["tr"] = LogicalNode(id="tr", op_type="Transpose", domain="ai.custom", inputs=["x"], attributes={"axes": [1, 0]}, shape_metadata=(1, 2))
    g_raw.nodes["tr_bad"] = LogicalNode(id="tr_bad", op_type="Transpose", domain="ai.custom", inputs=["x"], attributes={"axes": "bad"}, shape_metadata=(2, 1))
    g_raw.nodes["ed"] = LogicalNode(id="ed", op_type="ExpandDims", domain="ai.custom", inputs=["x"], attributes={"axis": 0}, shape_metadata=(1, 2, 1))
    g_raw.nodes["sq"] = LogicalNode(id="sq", op_type="Squeeze", domain="ai.custom", inputs=["x"], attributes={"axis": 1}, shape_metadata=(2,))
    g_raw.nodes["sq_empty"] = LogicalNode(id="sq_empty", op_type="Squeeze", domain="ai.custom", inputs=["x"], attributes={"axis": []}, shape_metadata=(2, 1))
    g_raw.nodes["sm1"] = LogicalNode(id="sm1", op_type="Sum", domain="ai.custom", inputs=["x"], attributes={"axis": 0, "keepdims": False}, shape_metadata=(1,))
    g_raw.nodes["sm2"] = LogicalNode(id="sm2", op_type="Sum", domain="ai.custom", inputs=["x"], attributes={"axes": [0, 1], "keepdims": True}, shape_metadata=(1, 1))
    g_raw.nodes["sm_none"] = LogicalNode(id="sm_none", op_type="Sum", domain="ai.custom", inputs=["x"], attributes={"keepdims": True}, shape_metadata=(1, 1))
    canon_all = canonicalize_graph_for_onnx(g_raw)
    assert "x" in canon_all.inputs and "y" in canon_all.inputs

    # _is_differentiable_value_node & prepare_graph_for_ad
    g_ad = LogicalGraph(
        name="AdPrep",
        inputs=["xf", "xi"],
        outputs=["c_int", "c_dt_float", "c_untyped"],
        input_specs={"xf": TensorSpec(shape=(2,), dtype=IRDType.float32), "xi": TensorSpec(shape=(2,), dtype=IRDType.int32)},
    )
    g_ad.nodes["eq"] = LogicalNode(id="eq", op_type="Equal", domain="ai.onnx", inputs=["xi", "xi"])
    g_ad.nodes["c_to_f"] = LogicalNode(id="c_to_f", op_type="Cast", domain="ai.onnx", inputs=["xf"], attributes={"to": 1})
    g_ad.nodes["c_dt_i"] = LogicalNode(id="c_dt_i", op_type="Cast", domain="ai.onnx", inputs=["xf"], attributes={"dtype": "int32"})
    g_ad.nodes["n_dt"] = LogicalNode(id="n_dt", op_type="Relu", domain="ai.onnx", inputs=["xf"], dtype=IRDType.float32)
    g_ad.nodes["n_os"] = LogicalNode(id="n_os", op_type="Relu", domain="ai.onnx", inputs=["xf"], output_specs=[TensorSpec(shape=(2,), dtype=IRDType.float32)])
    g_ad.nodes["c_int"] = LogicalNode(id="c_int", op_type="Cast", domain="ai.onnx", inputs=["xf"], attributes={"to": 6})
    g_ad.nodes["c_dt_float"] = LogicalNode(id="c_dt_float", op_type="Cast", domain="ai.onnx", inputs=["c_to_f"], attributes={"dtype": "float32"})
    g_ad.nodes["c_untyped"] = LogicalNode(id="c_untyped", op_type="Cast", domain="ai.onnx", inputs=["eq"], attributes={})
    assert _is_differentiable_value_node(g_ad, "xf")
    assert not _is_differentiable_value_node(g_ad, "xi")
    assert _is_differentiable_value_node(g_ad, "unknown_id")
    assert not _is_differentiable_value_node(g_ad, "eq")
    assert _is_differentiable_value_node(g_ad, "c_to_f")
    assert not _is_differentiable_value_node(g_ad, "c_dt_i")
    assert _is_differentiable_value_node(g_ad, "n_dt")
    assert _is_differentiable_value_node(g_ad, "n_os")
    assert _is_differentiable_value_node(g_ad, "c_untyped")
    prepped = prepare_graph_for_ad(g_ad)
    assert prepped.nodes["c_int"].op_type == "StopGradient"

    g_multi = LogicalGraph(name="MultiOutSub", inputs=["in0"], outputs=["o1", "o2"])
    g_multi.nodes["sp"] = LogicalNode(id="sp", op_type="Split", domain="ai.onnx", inputs=["in0"], outputs=["o1", "o2"])
    with TracerSession(name="InlineMultiOut") as sess:
        sess.graph.inputs.append("ext_in")
        imap = inline_subgraph_into_active_trace(g_multi, {"in0": "ext_in"})
        assert "o1" in imap and "o2" in imap

    # ad.py branches
    cj = CustomJVPWrapper(lambda x: x)
    assert call_pytree_target(cj.defjvp, ("not_callable",)) == "not_callable"
    cv = CustomVJPWrapper(lambda x: x)
    cv.defvjp(lambda x: (x, None), "not_callable")

    cg_direct = custom_gradient(lambda x: x)
    assert cg_direct.bwd is not None
    cg_bwd_out = cg_direct.bwd("not_callable", jnp.array(1.0))
    assert isinstance(cg_bwd_out, tuple) and len(cg_bwd_out) == 1

    p_emp, t_emp = jvp(lambda: jnp.array(3.0), (), ())
    assert float(p_emp.item().real) == 3.0 and float(t_emp.item().real) == 0.0
    p_emp_a, t_emp_a, aux_emp = jvp(lambda: (jnp.array(3.0), "tag"), (), (), has_aux=True)
    assert aux_emp == "tag" and float(p_emp_a.item().real) == 3.0 and float(t_emp_a.item().real) == 0.0

    def _jvp_with_sg_and_aux(x: ndarray, _fn: PyTree) -> tuple[ndarray, ndarray]:
        """Compute primal and tensor aux using ``lax.stop_gradient``.

        Args:
            x: Differentiable array.
            _fn: Non-tensor callable leaf.

        Returns:
            tuple[ndarray, ndarray]: ``(x * 2 + stop_gradient(x), x + 1)``.
        """
        return x * 2.0 + lax.stop_gradient(x), x + 1.0

    x_val = jnp.array([1.0, 2.0], dtype=jnp.float32)
    v_val = jnp.array([1.0, 1.0], dtype=jnp.float32)
    jp, jt, jaux = jvp(_jvp_with_sg_and_aux, (x_val, lambda z: z), (v_val, lambda z: z), has_aux=True)
    assert jp.shape == (2,) and jt.shape == (2,) and jaux.shape == (2,)

    def _dup_jvp_and_interm_sg(x: ndarray) -> tuple[ndarray, ndarray]:
        """Return duplicate primal leaf IDs while creating an unused intermediate ``stop_gradient``.

        Args:
            x: Differentiable input array.

        Returns:
            tuple[ndarray, ndarray]: Duplicate ``(y, y)`` pair.
        """
        _ = lax.stop_gradient(x * 3.0)
        y = x * 2.0
        return y, y

    jp_dup, jt_dup = jvp(_dup_jvp_and_interm_sg, (x_val,), (v_val,))
    assert jp_dup[0].shape == (2,) and jt_dup[0].shape == (2,)

    def _dup_grad_aux_and_interm_sg(x: ndarray) -> tuple[ndarray, ndarray]:
        """Return identical scalar tensor for primary loss and aux while creating unused intermediate ``stop_gradient``.

        Args:
            x: Differentiable input array.

        Returns:
            tuple[ndarray, ndarray]: ``(loss, loss)``.
        """
        _ = lax.stop_gradient(x * 3.0)
        loss = jnp.sum(x * x)
        return loss, loss

    g_dup_res, g_dup_aux = jax.grad(_dup_grad_aux_and_interm_sg, has_aux=True)(x_val)
    assert g_dup_res.shape == (2,) and isinstance(g_dup_aux, ndarray)

    def _outer_traced_jvp_and_grad(x: ndarray) -> ndarray:
        """Run ``jvp`` (with and without ``has_aux``) and ``grad`` inside an outer ``jit`` trace.

        Args:
            x: Input vector.

        Returns:
            ndarray: Combined output vector.
        """
        _, t1, a1 = jvp(lambda u: (u * 3.0 + lax.stop_gradient(u), u + 2.0), (x,), (x,), has_aux=True)
        _, t2 = jvp(lambda u: u * 2.0, (x,), (x,), has_aux=False)
        g_fn = jax.grad(lambda u, _cb: (u * u + lax.stop_gradient(u), (u + 1.0, "meta")), has_aux=True)
        g_out = g_fn(x, lambda z: z)
        assert len(g_out) == 2
        g_val, g_aux = g_out
        assert isinstance(g_val, ndarray) and isinstance(g_aux, tuple)
        g_aux_t = g_aux[0]
        assert isinstance(g_aux_t, ndarray) and isinstance(t1, ndarray) and isinstance(a1, ndarray) and isinstance(t2, ndarray)
        return t1 + a1 + t2 + g_val + g_aux_t

    jit_combo = jax.jit(_outer_traced_jvp_and_grad)(jnp.array(2.0, dtype=jnp.float32))
    assert jit_combo.shape == ()

    jf_out = jacfwd(lambda x: (x * 2.0, "jf_aux"), has_aux=True)(jnp.array([1.0, 2.0], dtype=jnp.float32))
    assert isinstance(jf_out, tuple) and len(jf_out) == 2 and jf_out[1] == "jf_aux"

    # transformations.py branches
    _, single_td = tree_flatten(jnp.array(1.0))
    with patch("zero_jax.api.transformations._narrow_return_to_callable", return_value=False), pytest.raises(TypeError):
        _unflatten_for_callable(lambda x: x, single_td, [jnp.array(1.0)])
    assert _unflatten_pos_and_kw(single_td, [jnp.array(1.0)]) == ([], {})
    assert _resolve_compiler_dtype(CompilerDType.Float32) == CompilerDType.Float32
    assert _resolve_compiler_dtype("nonexistent_dtype") == CompilerDType.Float32
    with patch("zero_jax.api.transformations.DType", _EmptyIRDTypeNamespace()):
        assert _to_ir_dtype(CompilerDType.Float32) == IRDType.float32

    with TracerSession(name="EnsurePassThrough") as sess:
        in_p = ProxyTensor(id="pass_in", shape=(2,), dtype="float32")
        sess.graph.inputs.append("pass_in")
        in_t = Tensor(in_p, TensorConfig((2,), CompilerDType.Float32, None))
        ens_id, _ = _ensure_in_graph_nodes(sess.graph, in_t)
        assert ens_id in sess.graph.nodes

    jw_no_compile: _JitWrapped[[ndarray], ndarray] = _JitWrapped(lambda x: x, lambda x: x, compile_fn=None)
    assert jw_no_compile.trace(x_val).lower() is not None

    assert jax.jit(lambda s: s)("fallback_string") == "fallback_string"
    assert jax.jit(lambda t_in: jnp.asarray(t_in) + 1.0)(x_val._tensor).shape == (2,)
    assert jax.jit(lambda ap: jnp.asarray(ap) + 1.0)(_CustomArrayProto(x_val)).shape == (2,)

    # Multi-tensor primary output + eager tensor aux + stop_gradient in grad
    g_multi_res, g_multi_aux = jax.grad(
        lambda x: ((jnp.sum(x * x), jnp.sum(x * 3.0 + lax.stop_gradient(x))), (x + 1.0, "ok")),
        has_aux=True,
    )(x_val)
    assert g_multi_res.shape == (2,) and isinstance(g_multi_aux, tuple)

    vmap_ax1 = jax.vmap(lambda col: col + col, in_axes=1)(jnp.ones((2, 3), dtype=jnp.float32))
    assert vmap_ax1.shape == (3, 2)
