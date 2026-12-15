"""End-to-end Wave 3A verification tests for eager IR routing and AoT ProvenGraph compilation."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from ml_switcheroo_compiler.contracts import (
    TensorTree,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
)
from ml_switcheroo_compiler.interpreter.environment import InterpreterValue
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession, trace_callable_to_proven_graph
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Ok, ProvenGraph, TensorSpec

import zero_jax as jax
import zero_jax.lax as lax
import zero_jax.nn as jnn
import zero_jax.numpy as jnp
from zero_jax._algebra.dialect import ZERO_JAX_DIALECT_CONTRACT, wrap_jax_model_pair
from zero_jax._types import PyTree, ToListProtocol
from zero_jax.api._graph_eval import canonicalize_graph_for_onnx, evaluate_jax_graph
from zero_jax.numpy.lax_numpy import ndarray
from zero_jax.numpy.tensor_utils import to_array


def _sorted_tensor_tree_leaves(tree: TensorTree) -> list[Tensor]:
    """Collect ``Tensor`` leaves from ``tree`` in deterministic sorted-key traversal order.

    Args:
        tree: Nested ``TensorTree`` matching ``_pack_tree_as_proxies`` traversal order.

    Returns:
        list[Tensor]: Ordered list of compiler ``Tensor`` leaves.
    """
    if isinstance(tree, Tensor):
        return [tree]
    if isinstance(tree, Mapping):
        out_map: list[Tensor] = []
        for k in sorted(tree.keys()):
            out_map.extend(_sorted_tensor_tree_leaves(tree[k]))
        return out_map
    out_seq: list[Tensor] = []
    for item in tree:
        out_seq.extend(_sorted_tensor_tree_leaves(item))
    return out_seq


def _flatten_floats(val: PyTree) -> list[float]:
    """Flatten a nested Python scalar/list structure or ``ndarray`` into a 1-D list of floats.

    Args:
        val: ``ndarray`` or nested list/tuple of numbers.

    Returns:
        list[float]: Flattened float values.
    """
    if isinstance(val, ndarray):
        return _flatten_floats(val.tolist())
    if isinstance(val, (list, tuple)):
        acc: list[float] = []
        for elem in val:
            acc.extend(_flatten_floats(elem))
        return acc
    if isinstance(val, (int, float)):
        return [float(val)]
    return []


def _eval_to_ndarray(val: InterpreterValue) -> ndarray:
    """Wrap an evaluated ``InterpreterValue`` buffer or scalar into a ``float32`` ``ndarray``.

    Args:
        val: Evaluated graph output value.

    Returns:
        ndarray: Wrapped ``float32`` ``zero_jax`` array.
    """
    import ml_switcheroo_compiler.ops as compiler_ops

    if isinstance(val, Tensor):
        return jnp.asarray(val, dtype=jnp.float32)
    if isinstance(val, (int, float, bool, complex)):
        return ndarray(compiler_ops.array(val, dtype=CompilerDType.Float32))
    if isinstance(val, ToListProtocol):
        return jnp.asarray(to_array(val.tolist()), dtype=jnp.float32)
    return jnp.array(0.0, dtype=jnp.float32)


def _assert_close_arrays(lhs: ndarray, rhs: ndarray, tol: float = 1e-4) -> None:
    """Assert that two ``zero_jax`` arrays have identical shapes and elementwise values within ``tol``.

    Args:
        lhs: Expected ``ndarray``.
        rhs: Actual ``ndarray``.
        tol: Maximum absolute tolerance.
    """
    assert lhs.shape == rhs.shape
    lhs_vals = _flatten_floats(lhs)
    rhs_vals = _flatten_floats(rhs)
    assert len(lhs_vals) == len(rhs_vals)
    for a, b in zip(lhs_vals, rhs_vals):
        assert a == pytest.approx(b, abs=tol)


def test_wave3a_mlp_eager_and_aot_proven_graph() -> None:
    """Verify nested-PyTree MLP routes through eager IR and AoT ``ProvenGraph[FullyVerifiedPhase]``."""
    params: PyTree = {
        "layer1": {
            "w": jnp.array([[0.5, -0.25, 0.75], [-0.5, 0.4, 0.2]], dtype=jnp.float32),
            "b": jnp.array([0.1, -0.1, 0.05], dtype=jnp.float32),
        },
        "layer2": {
            "w": jnp.array([[0.3, -0.6], [0.2, 0.5], [-0.4, 0.8]], dtype=jnp.float32),
            "b": jnp.array([0.05, -0.02], dtype=jnp.float32),
        },
    }
    x = jnp.array([[1.0, -2.0], [0.5, 1.5]], dtype=jnp.float32)

    def _mlp_forward(p: PyTree, inp: PyTree) -> PyTree:
        """Compute two-layer ReLU MLP forward pass.

        Args:
            p: Nested MLP parameter dictionary.
            inp: Input activation batch ``(B, 2)``.

        Returns:
            PyTree: Output logits ``(B, 2)``.
        """
        assert isinstance(p, dict)
        assert isinstance(inp, ndarray)
        l1 = p["layer1"]
        l2 = p["layer2"]
        assert isinstance(l1, dict) and isinstance(l2, dict)
        w1, b1 = l1["w"], l1["b"]
        w2, b2 = l2["w"], l2["b"]
        assert isinstance(w1, ndarray) and isinstance(b1, ndarray)
        assert isinstance(w2, ndarray) and isinstance(b2, ndarray)
        h = jnn.relu(jnp.matmul(inp, w1) + b1)
        return jnp.matmul(h, w2) + b2

    with eager_ir_audit_scope():
        eager_out = _mlp_forward(params, x)
        assert isinstance(eager_out, ndarray)
        assert get_eager_ir_step_count() > 0
        assert len(get_eager_ir_proven_graphs()) > 0

    mod = wrap_jax_model_pair(params, _mlp_forward)
    proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_JAX_DIALECT_CONTRACT,
        mod,
        [TensorSpec(shape=(2, 2), dtype=IRDType.float32)],
        name="Wave3AMLP",
    )
    assert isinstance(proven_res, Ok)
    proven = proven_res.value
    assert isinstance(proven, ProvenGraph)

    param_leaves = _sorted_tensor_tree_leaves(mod.params)
    env: dict[str, InterpreterValue | OpValue] = {f"param_{i}": t.to_backend_array() for i, t in enumerate(param_leaves)}
    env["input_0"] = x._tensor.to_backend_array()
    canon = canonicalize_graph_for_onnx(proven.graph)
    eval_res = evaluate_jax_graph(canon, env)
    aot_out = _eval_to_ndarray(eval_res[canon.outputs[0]])
    _assert_close_arrays(eager_out, aot_out)


def test_wave3a_nhwc_cnn_eager_and_aot_proven_graph() -> None:
    """Verify 2-D ``NHWC`` ``lax.conv_general_dilated`` CNN in eager IR and AoT ``ProvenGraph``."""
    params: PyTree = {
        "conv_w": jnp.array(
            [
                [[[1.0, -0.5], [0.25, 0.5]], [[0.5, 0.25], [-0.5, 1.0]]],
                [[[-0.25, 0.75], [0.5, -0.25]], [[0.75, -0.5], [0.25, 0.25]]],
            ],
            dtype=jnp.float32,
        ),
        "conv_b": jnp.array([0.1, -0.2], dtype=jnp.float32),
    }
    x = jnp.ones((1, 4, 4, 2), dtype=jnp.float32)

    def _cnn_forward(p: PyTree, inp: PyTree) -> PyTree:
        """Compute 2-D ``NHWC`` convolution + bias + ReLU + spatial mean pool.

        Args:
            p: Parameter dictionary with ``conv_w`` ``(2, 2, 2, 2)`` and ``conv_b`` ``(2,)``.
            inp: ``NHWC`` input tensor ``(1, 4, 4, 2)``.

        Returns:
            PyTree: Pooled feature representation ``(1, 2)``.
        """
        assert isinstance(p, dict) and isinstance(inp, ndarray)
        w = p["conv_w"]
        b = p["conv_b"]
        assert isinstance(w, ndarray) and isinstance(b, ndarray)
        y = lax.conv_general_dilated(
            inp,
            w,
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        act = jnn.relu(y + b)
        return jnp.mean(act, axis=(1, 2))

    with eager_ir_audit_scope():
        eager_out = _cnn_forward(params, x)
        assert isinstance(eager_out, ndarray)
        assert eager_out.shape == (1, 2)
        assert get_eager_ir_step_count() > 0

    mod = wrap_jax_model_pair(params, _cnn_forward)
    proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_JAX_DIALECT_CONTRACT,
        mod,
        [TensorSpec(shape=(1, 4, 4, 2), dtype=IRDType.float32)],
        name="Wave3ACNN",
    )
    assert isinstance(proven_res, Ok)
    param_leaves = _sorted_tensor_tree_leaves(mod.params)
    env: dict[str, InterpreterValue | OpValue] = {f"param_{i}": t.to_backend_array() for i, t in enumerate(param_leaves)}
    env["input_0"] = x._tensor.to_backend_array()
    canon = canonicalize_graph_for_onnx(proven_res.value.graph)
    eval_res = evaluate_jax_graph(canon, env)
    aot_out = _eval_to_ndarray(eval_res[canon.outputs[0]])
    _assert_close_arrays(eager_out, aot_out)


def test_wave3a_transformer_blocks_embedding_rope_causal_attn_swiglu() -> None:
    """Verify Embedding ``table[idx]``, RoPE ``x[..., :half]``, causal attention, and SwiGLU/GeGLU in Eager & AoT."""
    vocab_table = jnp.array(
        [
            [0.2, -0.1, 0.4, 0.3],
            [-0.3, 0.5, 0.1, -0.2],
            [0.6, 0.2, -0.4, 0.1],
            [0.1, -0.4, 0.3, 0.5],
        ],
        dtype=jnp.float32,
    )
    params: PyTree = {
        "embed": vocab_table,
        "wq": jnp.eye(4, dtype=jnp.float32),
        "wk": jnp.eye(4, dtype=jnp.float32),
        "wv": jnp.eye(4, dtype=jnp.float32),
        "w_gate": jnp.array([[0.5, -0.2], [0.1, 0.4], [-0.3, 0.2], [0.2, 0.3]], dtype=jnp.float32),
        "w_up": jnp.array([[0.2, 0.3], [-0.1, 0.5], [0.4, -0.2], [0.3, 0.1]], dtype=jnp.float32),
        "w_down": jnp.array([[0.4, -0.1, 0.2, 0.3], [-0.2, 0.5, 0.1, -0.3]], dtype=jnp.float32),
    }
    token_ids = jnp.array([[0, 2, 1]], dtype=jnp.int32)

    def _transformer_block(p: PyTree, idx: PyTree) -> PyTree:
        """Run Embedding lookup, RoPE rotation, causal attention, and SwiGLU/GeGLU FFN.

        Args:
            p: Transformer block parameter dictionary.
            idx: Integer token indices ``(B, T)``.

        Returns:
            PyTree: Contextual hidden states ``(B, T, 4)``.
        """
        assert isinstance(p, dict) and isinstance(idx, ndarray)
        embed = p["embed"]
        wq, wk, wv = p["wq"], p["wk"], p["wv"]
        w_gate, w_up, w_down = p["w_gate"], p["w_up"], p["w_down"]
        assert isinstance(embed, ndarray)
        assert isinstance(wq, ndarray) and isinstance(wk, ndarray) and isinstance(wv, ndarray)
        assert isinstance(w_gate, ndarray) and isinstance(w_up, ndarray) and isinstance(w_down, ndarray)

        tok = embed[idx]
        q = jnp.matmul(tok, wq)
        k = jnp.matmul(tok, wk)
        v = jnp.matmul(tok, wv)

        q_first = q[..., :2]
        q_second = q[..., 2:]
        q_rope = jnp.concatenate([-q_second, q_first], axis=-1)

        k_first = k[..., :2]
        k_second = k[..., 2:]
        k_rope = jnp.concatenate([-k_second, k_first], axis=-1)

        seq_len = 3
        causal_mask = jnp.arange(seq_len)[:, None] >= jnp.arange(seq_len)[None, :]
        scores = jnp.matmul(q_rope, jnp.swapaxes(k_rope, -1, -2)) * 0.5
        neg_large = jnp.full((1, seq_len, seq_len), -1e9, dtype=jnp.float32)
        masked_scores = jnp.where(causal_mask[None, :, :], scores, neg_large)
        attn_weights = jnn.softmax(masked_scores, axis=-1)
        attn_out = tok + jnp.matmul(attn_weights, v)

        swiglu = jnn.silu(jnp.matmul(attn_out, w_gate)) * jnp.matmul(attn_out, w_up)
        geglu = jnn.gelu(jnp.matmul(attn_out, w_gate)) * jnp.matmul(attn_out, w_up)
        ffn_hidden = 0.5 * (swiglu + geglu)
        return attn_out + jnp.matmul(ffn_hidden, w_down)

    with eager_ir_audit_scope():
        eager_out = _transformer_block(params, token_ids)
        assert isinstance(eager_out, ndarray)
        assert eager_out.shape == (1, 3, 4)
        assert get_eager_ir_step_count() > 0

    mod = wrap_jax_model_pair(params, _transformer_block)
    proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_JAX_DIALECT_CONTRACT,
        mod,
        [TensorSpec(shape=(1, 3), dtype=IRDType.int32)],
        name="Wave3ATransformerBlock",
    )
    assert isinstance(proven_res, Ok)
    param_leaves = _sorted_tensor_tree_leaves(mod.params)
    env: dict[str, InterpreterValue | OpValue] = {f"param_{i}": t.to_backend_array() for i, t in enumerate(param_leaves)}
    env["input_0"] = token_ids._tensor.to_backend_array()
    canon = canonicalize_graph_for_onnx(proven_res.value.graph)
    eval_res = evaluate_jax_graph(canon, env)
    aot_out = _eval_to_ndarray(eval_res[canon.outputs[0]])
    _assert_close_arrays(eager_out, aot_out, tol=1e-3)


def test_wave3a_jit_value_and_grad_eager_and_aot_proven_graph() -> None:
    """Verify ``jax.jit(jax.value_and_grad(loss_fn))`` composability, ``.lower()``, and AoT ``ProvenGraph``."""
    w = jnp.array([[1.5, -0.5], [0.25, 2.0]], dtype=jnp.float32)
    x = jnp.array([[1.0, 2.0], [-1.0, 0.5]], dtype=jnp.float32)
    target = jnp.array([[0.5, 3.5], [-1.25, 1.5]], dtype=jnp.float32)

    def _loss_fn(weights: ndarray, features: ndarray, labels: ndarray) -> ndarray:
        """Compute mean squared error loss for linear regression.

        Args:
            weights: Weight matrix ``(2, 2)``.
            features: Feature batch ``(2, 2)``.
            labels: Target batch ``(2, 2)``.

        Returns:
            ndarray: Scalar MSE loss.
        """
        preds = jnp.matmul(features, weights)
        diff = preds - labels
        return jnp.mean(diff * diff)

    vag_fn = jax.value_and_grad(_loss_fn)
    jit_vag_fn = jax.jit(vag_fn)

    with eager_ir_audit_scope():
        eager_loss, eager_grad = vag_fn(w, x, target)
        w_updated_eager = w - 0.1 * eager_grad
        assert w_updated_eager.shape == (2, 2)
        assert get_eager_ir_step_count() > 0

    jit_loss, jit_grad = jit_vag_fn(w, x, target)
    _assert_close_arrays(eager_loss, jit_loss)
    _assert_close_arrays(eager_grad, jit_grad)

    lowered = jit_vag_fn.lower(w, x, target)
    assert lowered.proven_graph is not None

    def _compiled_grad_only(*proxies: ProxyTensor) -> Tensor:
        """Invoke ``jit(value_and_grad(_loss_fn))`` inside ``trace_callable_to_proven_graph``.

        Args:
            *proxies: Symbolic ``(w_p, x_p, y_p)`` ``ProxyTensor`` inputs.

        Returns:
            Tensor: Traced gradient tensor.
        """
        w_p, x_p, y_p = proxies[0], proxies[1], proxies[2]
        w_arr = ndarray(Tensor(w_p, TensorConfig((2, 2), CompilerDType.Float32, None)))
        x_arr = ndarray(Tensor(x_p, TensorConfig((2, 2), CompilerDType.Float32, None)))
        y_arr = ndarray(Tensor(y_p, TensorConfig((2, 2), CompilerDType.Float32, None)))
        _, g_arr = jit_vag_fn(w_arr, x_arr, y_arr)
        return g_arr._tensor

    aot_res = trace_callable_to_proven_graph(
        _compiled_grad_only,
        {
            "w": TensorSpec(shape=(2, 2), dtype=IRDType.float32),
            "x": TensorSpec(shape=(2, 2), dtype=IRDType.float32),
            "y": TensorSpec(shape=(2, 2), dtype=IRDType.float32),
        },
        name="Wave3AJitValueAndGrad",
    )
    assert isinstance(aot_res, Ok)
    canon_bwd = canonicalize_graph_for_onnx(aot_res.value.graph)
    eval_grad_map = evaluate_jax_graph(
        canon_bwd,
        {
            "w": w._tensor.to_backend_array(),
            "x": x._tensor.to_backend_array(),
            "y": target._tensor.to_backend_array(),
        },
    )
    aot_grad = _eval_to_ndarray(eval_grad_map[canon_bwd.outputs[0]])
    _assert_close_arrays(eager_grad, aot_grad)


def test_wave3a_canonical_creation_and_symbolic_like_ops() -> None:
    """Verify traced creation ops (``zeros``, ``ones``, ``empty``, ``full``, ``*_like``) across dtypes and symbolic shapes."""
    from ml_switcheroo_ir import LogicalGraph, LogicalNode

    from zero_jax._proxy._canonical import (
        c_empty,
        c_full,
        c_full_like,
        c_ones,
        c_ones_like,
        c_zeros,
        c_zeros_like,
    )

    assert c_full(2, True).dtype == CompilerDType.Bool
    assert c_full((2,), 3).dtype == CompilerDType.Int32
    assert c_full((2,), 1.5).dtype == CompilerDType.Float32

    with TracerSession(name="Wave3ACreationOps") as session:
        t_bool = c_full((2,), True)
        t_int = c_full(2, 7)
        t_flt = c_full((2, 2), 2.5, dtype=CompilerDType.Float32)
        t_z = c_zeros((2, 2), dtype=CompilerDType.Float32)
        t_o = c_ones((2, 2), dtype=CompilerDType.Float32)
        t_e = c_empty((2, 2), dtype=CompilerDType.Float32)
        t_zl_concrete = c_zeros_like(t_flt)
        t_ol_concrete = c_ones_like(t_flt)

        sym_proxy = ProxyTensor(id="sym_in", shape=("B", 2), dtype="float32")
        session.graph.inputs.append("sym_in")
        sym_t = Tensor(sym_proxy, TensorConfig(("B", 2), CompilerDType.Float32, None))
        sym_z_flt = c_zeros_like(sym_t)
        sym_o_flt = c_ones_like(sym_t)
        sym_f_bool = c_full_like(sym_t, True, dtype=CompilerDType.Bool)
        sym_f_int = c_full_like(sym_t, 5, dtype=CompilerDType.Int32)
        assert isinstance(t_bool.data, ProxyTensor) and isinstance(t_int.data, ProxyTensor)
        assert isinstance(t_z.data, ProxyTensor) and isinstance(t_o.data, ProxyTensor) and isinstance(t_e.data, ProxyTensor)
        assert isinstance(t_zl_concrete.data, ProxyTensor) and isinstance(t_ol_concrete.data, ProxyTensor)
        assert isinstance(sym_z_flt.data, ProxyTensor) and isinstance(sym_o_flt.data, ProxyTensor)
        assert isinstance(sym_f_bool.data, ProxyTensor) and isinstance(sym_f_int.data, ProxyTensor)

    g_cos = LogicalGraph(name="CosDirect", inputs=["sh"], outputs=["cos_out", "cos_scalar"])
    g_cos.nodes["cos_out"] = LogicalNode(id="cos_out", op_type="ConstantOfShape", domain="ai.onnx", inputs=["sh"], attributes={"value": 3.0})
    g_cos.nodes["cos_scalar"] = LogicalNode(id="cos_scalar", op_type="ConstantOfShape", domain="ai.onnx", inputs=[], attributes={"value": 4.0})
    shape_buf = jnp.array([2, 1], dtype=jnp.int32)._tensor.to_backend_array()
    cos_eval = evaluate_jax_graph(g_cos, {"sh": shape_buf})
    assert _eval_to_ndarray(cos_eval["cos_out"]).shape == (2, 1)
    assert float(_eval_to_ndarray(cos_eval["cos_scalar"]).item().real) == 4.0


def test_wave3a_rank2_closure_constant_jit_and_grad() -> None:
    """Verify rank-2 closure-captured eager constants lift to ONNX ``Constant`` + ``Reshape`` in ``jit`` and ``grad``."""
    from zero_jax.numpy._ndarray import _flatten_nested_scalars

    assert _flatten_nested_scalars([[1, 2.5], ("skip", True)]) == [1, 2.5, 1]

    w_lin = jnp.array([[0.5, -0.25], [1.0, 0.75]])
    b_lin = jnp.array([[0.1, -0.2]])
    y_target = jnp.array([[0.25, 0.75]])
    x_in = jnp.array([[1.0, -0.5]])

    def _linear_l2(inp: ndarray) -> ndarray:
        """Compute affine forward pass and squared L2 loss over closure-captured 2-D weights.

        Args:
            inp: Input ``(1, 2)`` array.

        Returns:
            ndarray: Scalar L2 loss.
        """
        diff = (jnp.matmul(inp, w_lin) + b_lin) - y_target
        return jnp.sum(0.5 * diff * diff)

    jitted_val = jax.jit(_linear_l2)(x_in)
    eager_val = _linear_l2(x_in)
    assert float(jitted_val.item().real) == pytest.approx(float(eager_val.item().real), abs=1e-5)

    grad_x = jax.grad(_linear_l2)(x_in)
    assert grad_x.shape == (1, 2)
    expected_grad = jnp.matmul((jnp.matmul(x_in, w_lin) + b_lin) - y_target, jnp.transpose(w_lin))
    assert _flatten_floats(grad_x) == pytest.approx(_flatten_floats(expected_grad), abs=1e-5)

    p_out, t_out = jax.jvp(_linear_l2, (x_in,), (jnp.ones_like(x_in),))
    assert isinstance(p_out, ndarray)
    assert isinstance(t_out, ndarray)
    assert float(p_out.item().real) == pytest.approx(float(eager_val.item().real), abs=1e-5)
    assert float(t_out.item().real) == pytest.approx(sum(_flatten_floats(expected_grad)), abs=1e-5)
