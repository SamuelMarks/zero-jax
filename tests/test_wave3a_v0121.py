"""Unit, AoT tracing, 23-backend lowering, and branch-coverage tests for zero-jax v0.12.1 (Wave 3A)."""

from __future__ import annotations

import math

import pytest
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.contracts.conversion_pipeline import trace_functionalized_module_to_proven_graph
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
from ml_switcheroo_ir import DType, Err, Ok, TensorSpec
from ml_switcheroo_ir.validation.grounding import audit_graph_grounding

import zero_jax as jax
import zero_jax._algebra as alg
import zero_jax.nn as jnn
import zero_jax.numpy as jnp
from zero_jax.errors import TracerArrayConversionError, TracerIntegerConversionError
from zero_jax.numpy._ndarray import ndarray


def test_ndarray_concrete_shape_compiler_bridge_and_scalars() -> None:
    """Verify ``concrete_shape``, ``to_compiler_tensor``, ``from_compiler_tensor``, ``scalar_float``, and ``scalar_int``."""
    arr = jnp.array([[1.5, 2.5], [3.5, 4.5]], dtype=jnp.float32)
    assert arr.concrete_shape == (2, 2)

    t_comp = arr.to_compiler_tensor()
    assert isinstance(t_comp, Tensor)
    assert t_comp.shape == (2, 2)
    rebuilt = ndarray.from_compiler_tensor(t_comp)
    assert rebuilt.concrete_shape == (2, 2) and rebuilt.tolist() == arr.tolist()

    s_f = jnp.array(3.25, dtype=jnp.float32)
    assert math.isclose(s_f.scalar_float(), 3.25, rel_tol=1e-6)
    assert s_f.scalar_int() == 3

    s_c = jnp.array(5.75 + 2.0j, dtype=jnp.complex64)
    assert math.isclose(s_c.scalar_float(), 5.75, rel_tol=1e-6)
    assert s_c.scalar_int() == 5

    sym_arr = ndarray(
        Tensor(
            data=ProxyTensor(id="sym_in", shape=("B", 4), dtype="float32"),
            config=TensorConfig(shape=("B", 4), dtype=CompilerDType.Float32, device=None),
        )
    )
    with pytest.raises(TracerIntegerConversionError):
        _ = sym_arr.concrete_shape
    with pytest.raises(TracerArrayConversionError):
        _ = sym_arr.scalar_float()
    with pytest.raises(TracerIntegerConversionError):
        _ = sym_arr.scalar_int()

    with TracerSession(name="BridgeConstantLift") as sess:
        lifted = arr.to_compiler_tensor()
        assert isinstance(lifted.data, ProxyTensor)
        assert len(sess.graph.nodes) >= 1


def test_type_preserving_grad_and_value_and_grad_overloads() -> None:
    """Verify ``grad`` and ``value_and_grad`` static type preservation and multi-leaf dict AD."""

    def _scalar_sq(x: ndarray) -> ndarray:
        """Compute ``sum(x^2)``.

        Args:
            x: Input array.

        Returns:
            ndarray: Scalar sum of squares.
        """
        return jnp.sum(x * x)

    x0 = jnp.array([2.0, -3.0], dtype=jnp.float32)
    g_x: ndarray = jax.grad(_scalar_sq)(x0)
    val_x, vg_x = jax.value_and_grad(_scalar_sq)(x0)
    typed_val_x: ndarray = val_x
    typed_vg_x: ndarray = vg_x
    assert math.isclose(typed_val_x.scalar_float(), 13.0, rel_tol=1e-5)
    assert g_x.tolist() == [4.0, -6.0] and typed_vg_x.tolist() == [4.0, -6.0]

    def _mlp_loss_1arg(params: dict[str, ndarray]) -> ndarray:
        """Compute two-layer affine loss wrt ``params`` alone.

        Args:
            params: Dictionary with ``w1``, ``b1``, ``w2``, ``b2``.

        Returns:
            ndarray: Scalar loss.
        """
        x_sample = jnp.array([[1.0, 2.0]], dtype=jnp.float32)
        h = jnp.tanh(x_sample @ params["w1"] + params["b1"])
        out = h @ params["w2"] + params["b2"]
        return jnp.sum(out * out)

    def _mlp_loss_2arg(params: dict[str, ndarray], x_in: ndarray) -> ndarray:
        """Compute two-layer affine loss wrt ``params`` and ``x_in``.

        Args:
            params: Parameter dictionary.
            x_in: Input activation batch.

        Returns:
            ndarray: Scalar loss.
        """
        h = x_in @ params["w1"] + params["b1"]
        out = h @ params["w2"] + params["b2"]
        return jnp.sum(out * out)

    def _mlp_loss_3arg(params: dict[str, ndarray], x_in: ndarray, target: ndarray) -> ndarray:
        """Compute two-layer MSE loss wrt ``params``, ``x_in``, and ``target``.

        Args:
            params: Parameter dictionary.
            x_in: Input activation batch.
            target: Target batch.

        Returns:
            ndarray: Scalar squared error.
        """
        h = x_in @ params["w1"] + params["b1"]
        pred = h @ params["w2"] + params["b2"]
        diff = pred - target
        return jnp.sum(diff * diff)

    def _mlp_loss_4arg(params: dict[str, ndarray], x_in: ndarray, target: ndarray, weight: ndarray) -> ndarray:
        """Compute weighted two-layer MSE loss exercising 4-arg ``Concatenate`` AD overloads.

        Args:
            params: Parameter dictionary.
            x_in: Input activation batch.
            target: Target batch.
            weight: Scalar loss weight.

        Returns:
            ndarray: Weighted scalar squared error.
        """
        return _mlp_loss_3arg(params, x_in, target) * jnp.sum(weight)

    params_init: dict[str, ndarray] = {
        "w1": jnp.array([[0.5, -0.25], [1.0, 0.75]], dtype=jnp.float32),
        "b1": jnp.array([0.1, -0.2], dtype=jnp.float32),
        "w2": jnp.array([[1.5], [-0.5]], dtype=jnp.float32),
        "b2": jnp.array([0.25], dtype=jnp.float32),
    }
    x_batch = jnp.array([[1.0, 2.0]], dtype=jnp.float32)
    y_batch = jnp.array([[0.5]], dtype=jnp.float32)
    w_scale = jnp.array([2.0], dtype=jnp.float32)

    g1: dict[str, ndarray] = jax.grad(_mlp_loss_1arg)(params_init)
    v1, vg1 = jax.value_and_grad(_mlp_loss_1arg)(params_init)
    assert set(g1.keys()) == {"w1", "b1", "w2", "b2"}
    assert set(vg1.keys()) == {"w1", "b1", "w2", "b2"}
    assert v1.concrete_shape == ()

    v2, vg2 = jax.value_and_grad(_mlp_loss_2arg)(params_init, x_batch)
    v3, vg3 = jax.jit(jax.value_and_grad(_mlp_loss_3arg))(params_init, x_batch, y_batch)
    g4: dict[str, ndarray] = jax.grad(_mlp_loss_4arg)(params_init, x_batch, y_batch, w_scale)
    v4, vg4 = jax.value_and_grad(_mlp_loss_4arg)(params_init, x_batch, y_batch, w_scale)
    assert v2.concrete_shape == () and v3.concrete_shape == () and v4.concrete_shape == ()
    for k in ("w1", "b1", "w2", "b2"):
        assert vg2[k].concrete_shape == params_init[k].concrete_shape
        assert vg3[k].concrete_shape == params_init[k].concrete_shape
        assert g4[k].concrete_shape == params_init[k].concrete_shape
        assert vg4[k].concrete_shape == params_init[k].concrete_shape


def test_dialect_ergonomics_buffer_merging_init_apply_and_archive_hydration() -> None:
    """Verify ``wrap_jax_model_pair``, ``wrap_jax_init_apply``, ``hydrate_jax_params_from_archive``, and pair ``JaxDialectModule``."""
    archive = FrozenTensorArchive.from_dict(
        {
            "fc.weight": (1.0, 2.0, 3.0, 4.0),
            "fc.bias": (0.5, -0.5),
            "bn.mean": (0.1, 0.2),
            "bn.var": (1.0, 1.0),
        }
    )
    flat_hydrated = alg.hydrate_jax_params_from_archive(archive)
    assert flat_hydrated["fc.weight"].concrete_shape == (4,)

    mapped_hydrated = alg.hydrate_jax_params_from_archive(
        archive,
        key_map={"w": "fc.weight", "b": "fc.bias", "bn_mean": "bn.mean", "bn_var": "bn.var"},
        shapes={"w": (2, 2)},
    )
    assert mapped_hydrated["w"].concrete_shape == (2, 2)
    assert mapped_hydrated["b"].concrete_shape == (2,)

    with pytest.raises(ValueError, match="missing archive key"):
        _ = alg.hydrate_jax_params_from_archive(archive, key_map={"w": "nonexistent.key"})

    def _bn_forward(state: dict[str, ndarray], x: ndarray, *, is_training: bool = False) -> ndarray:
        """Apply affine + running-stat normalization in eval or train mode.

        Args:
            state: Merged parameter and buffer dictionary.
            x: Input batch ``(B, 2)``.
            is_training: Static training flag.

        Returns:
            ndarray: Normalized output.
        """
        proj = x @ state["w"] + state["b"]
        offset = 1.0 if is_training else 0.0
        return (proj - state["bn_mean"]) / jnp.sqrt(state["bn_var"] + 1e-5) + offset

    mod_merged = alg.wrap_jax_model_pair(
        mapped_hydrated,
        _bn_forward,
        init_buffers={"extra_buf": jnp.array([0.0], dtype=jnp.float32)},
        buffer_keys=("bn_mean", "bn_var"),
        merge_buffers_into_params=True,
        static_kwargs={"is_training": False},
    )
    f_merged = alg.ZERO_JAX_DIALECT_CONTRACT.functionalize_module(mod_merged)
    assert isinstance(f_merged, Ok)
    assert isinstance(f_merged.value.trainable_params, dict)
    assert set(f_merged.value.trainable_params.keys()) == {"w", "b"}
    assert isinstance(f_merged.value.non_trainable_buffers, dict)
    assert set(f_merged.value.non_trainable_buffers.keys()) == {"bn_mean", "bn_var", "extra_buf"}

    x_in = jnp.array([[1.0, 2.0]], dtype=jnp.float32)
    fwd_res = f_merged.value.pure_forward(
        f_merged.value.trainable_params,
        f_merged.value.non_trainable_buffers,
        (x_in.to_compiler_tensor(),),
    )
    assert isinstance(fwd_res, Ok)

    def _split_buf_forward(params: dict[str, ndarray], buffers: dict[str, ndarray], x: ndarray) -> tuple[ndarray, dict[str, ndarray]]:
        """Forward function taking separate ``(params, buffers)`` arguments.

        Args:
            params: Trainable parameters.
            buffers: Non-trainable buffers.
            x: Input tensor.

        Returns:
            tuple[ndarray, dict[str, ndarray]]: ``(output, updated_buffers)``.
        """
        return x @ params["w"] + buffers["bn_mean"], buffers

    mod_unmerged = alg.wrap_jax_model_pair(
        mapped_hydrated,
        _split_buf_forward,
        buffer_keys=("bn_mean", "bn_var"),
        merge_buffers_into_params=False,
    )
    unmerged_res = mod_unmerged.forward_fn(mod_unmerged.params, mod_unmerged.buffers, (x_in.to_compiler_tensor(),))
    assert isinstance(unmerged_res, Ok)

    # wrap_jax_init_apply: direct params return & stax (out_shape, params) return
    key = jax.random.PRNGKey(0)
    mod_ia_direct = alg.wrap_jax_init_apply(
        lambda _k, sample: {"w": jnp.eye(sample.concrete_shape[-1], dtype=jnp.float32)},
        lambda p, x: x @ p["w"],
        key,
        x_in,
    )
    assert isinstance(mod_ia_direct.forward_fn(mod_ia_direct.params, mod_ia_direct.buffers, (x_in.to_compiler_tensor(),)), Ok)

    mod_ia_stax = alg.wrap_jax_init_apply(
        lambda _k, in_sh: (in_sh, {"w": jnp.eye(2, dtype=jnp.float32)}),
        lambda p, x: x @ p["w"],
        key,
        (1, 2),
    )
    assert isinstance(mod_ia_stax.forward_fn(mod_ia_stax.params, mod_ia_stax.buffers, (x_in.to_compiler_tensor(),)), Ok)

    # JaxDialectModule raw (params_dict, forward_fn) pair functionalization and reconstruction
    def _simple_linear(p: dict[str, ndarray], x: ndarray) -> ndarray:
        """Compute ``x @ p['w']``.

        Args:
            p: Parameter dictionary.
            x: Input tensor.

        Returns:
            ndarray: Linear projection.
        """
        return x @ p["w"]

    raw_pair: alg.JaxDialectModule = ({"w": mapped_hydrated["w"]}, _simple_linear)
    f_pair = alg.functionalize_pytree_module(raw_pair)
    assert isinstance(f_pair, Ok)
    assert isinstance(f_pair.value.pure_forward(f_pair.value.trainable_params, f_pair.value.non_trainable_buffers, (x_in.to_compiler_tensor(),)), Ok)
    rebuilt_pair = f_pair.value.reconstruct(f_pair.value.trainable_params, f_pair.value.non_trainable_buffers)
    assert isinstance(rebuilt_pair, Ok) and isinstance(rebuilt_pair.value, tuple)
    assert isinstance(f_pair.value.reconstruct([x_in.to_compiler_tensor()], f_pair.value.non_trainable_buffers), Err)
    assert isinstance(f_pair.value.reconstruct(f_pair.value.trainable_params, [x_in.to_compiler_tensor()]), Err)

    bad_pair: alg.JaxDialectModule = ({"w": mapped_hydrated["w"]}, "not_a_function")
    assert isinstance(alg.functionalize_pytree_module(bad_pair), Err)


def test_aot_float32_random_normal_and_2d_flattened_conv_general_dilated() -> None:
    """Verify AoT ``random.normal(..., dtype='float32')`` emits ``float32`` and ``conv_general_dilated`` flattens ``MatMul`` to 2-D."""

    def _sample_fn(k: ndarray) -> ndarray:
        """Sample standard normal ``(2, 3)`` in ``float32``.

        Args:
            k: PRNG key array.

        Returns:
            ndarray: Sampled ``float32`` array.
        """
        return jax.random.normal(k, (2, 3), dtype=jnp.float32)

    key = jax.random.PRNGKey(7)
    traced_rand = jax.jit(_sample_fn).trace(key)
    assert traced_rand.proven_graph is not None
    rand_graph = traced_rand.proven_graph.thaw()
    out_node = rand_graph.nodes[rand_graph.outputs[0]]
    assert out_node.op_type == "Cast" and out_node.attributes.get("to") == 1
    out_eager = jax.jit(_sample_fn)(key)
    assert out_eager.dtype == CompilerDType.Float32 and out_eager.concrete_shape == (2, 3)

    # Verify 2-D MatMul lowering in conv_general_dilated (standard & grouped & AD)
    x_conv = jnp.ones((2, 4, 4, 4), dtype=jnp.float32)
    w_std = jnp.ones((2, 2, 4, 6), dtype=jnp.float32)
    w_grp = jnp.ones((2, 2, 2, 6), dtype=jnp.float32)

    traced_conv = jax.jit(lambda x, w: jax.lax.conv_general_dilated(x, w, window_strides=(1, 1), padding="VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))).trace(x_conv, w_std)
    assert traced_conv.proven_graph is not None
    conv_graph = traced_conv.proven_graph.thaw()
    matmul_nodes = [n for n in conv_graph.nodes.values() if n.op_type == "MatMul"]
    assert len(matmul_nodes) == 1
    for mm in matmul_nodes:
        assert mm.shape_metadata is not None and len(mm.shape_metadata) == 2

    traced_grp = jax.jit(
        lambda x, w: jax.lax.conv_general_dilated(
            x,
            w,
            window_strides=(1, 1),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            feature_group_count=2,
        )
    ).trace(x_conv, w_grp)
    assert traced_grp.proven_graph is not None
    grp_matmuls = [n for n in traced_grp.proven_graph.thaw().nodes.values() if n.op_type == "MatMul"]
    assert len(grp_matmuls) == 2
    for mm in grp_matmuls:
        assert mm.shape_metadata is not None and len(mm.shape_metadata) == 2

    def _conv_loss(w: ndarray) -> ndarray:
        """Compute scalar sum over valid 2-D convolution output.

        Args:
            w: Convolution kernel ``(2, 2, 4, 6)``.

        Returns:
            ndarray: Scalar sum loss.
        """
        return jnp.sum(
            jax.lax.conv_general_dilated(
                x_conv,
                w,
                window_strides=(1, 1),
                padding="VALID",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
        )

    grad_w = jax.grad(_conv_loss)(w_std)
    assert grad_w.concrete_shape == (2, 2, 4, 6)

    # Symbolic batch conv_general_dilated
    with TracerSession(name="SymbolicBatchConv") as sess:
        sess.graph.inputs.extend(["sym_x", "sym_w"])
        sym_x = ndarray(Tensor(ProxyTensor(id="sym_x", shape=("B", 4, 4, 2), dtype="float32"), TensorConfig(("B", 4, 4, 2), CompilerDType.Float32, None)))
        sym_w = ndarray(Tensor(ProxyTensor(id="sym_w", shape=(2, 2, 2, 3), dtype="float32"), TensorConfig((2, 2, 2, 3), CompilerDType.Float32, None)))
        sym_out = jax.lax.conv_general_dilated(sym_x, sym_w, window_strides=(1, 1), padding="VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))
        assert sym_out.shape == ("B", 3, 3, 3)


def test_gqa_dot_product_attention_rmsnorm_rope_and_23_backends() -> None:
    """Verify GQA ``dot_product_attention``, ``rms_norm``, ``apply_rotary_embedding``, error branches, and 23-backend codegen."""
    # 1. Contiguous GQA head grouping check: N=4, K=2
    q = jnp.ones((1, 3, 4, 4), dtype=jnp.float32)
    k0 = jnp.ones((1, 3, 1, 4), dtype=jnp.float32)
    k1 = jnp.ones((1, 3, 1, 4), dtype=jnp.float32) * 2.0
    k_gqa = jnp.concatenate([k0, k1], axis=-2)
    v0 = jnp.ones((1, 3, 1, 4), dtype=jnp.float32) * 10.0
    v1 = jnp.ones((1, 3, 1, 4), dtype=jnp.float32) * 20.0
    v_gqa = jnp.concatenate([v0, v1], axis=-2)

    out_eager = jnn.dot_product_attention(q, k_gqa, v_gqa, scale=0.5, is_causal=True)
    assert isinstance(out_eager, ndarray)
    assert out_eager.concrete_shape == (1, 3, 4, 4)
    # Contiguous head groups: heads 0 & 1 attend to v0 (10.0), heads 2 & 3 attend to v1 (20.0)
    assert math.isclose(out_eager[0, 0, 0, 0].scalar_float(), 10.0, rel_tol=1e-4)
    assert math.isclose(out_eager[0, 0, 1, 0].scalar_float(), 10.0, rel_tol=1e-4)
    assert math.isclose(out_eager[0, 0, 2, 0].scalar_float(), 20.0, rel_tol=1e-4)
    assert math.isclose(out_eager[0, 0, 3, 0].scalar_float(), 20.0, rel_tol=1e-4)

    def _dpa_fn(qq: ndarray, kk: ndarray, vv: ndarray) -> ndarray:
        """Evaluate causal GQA dot-product attention with ``scale=0.5``.

        Args:
            qq: Query tensor.
            kk: Key tensor.
            vv: Value tensor.

        Returns:
            ndarray: Attention output tensor.
        """
        return jnn.dot_product_attention(qq, kk, vv, scale=0.5, is_causal=True)

    out_jit = jax.jit(_dpa_fn)(q, k_gqa, v_gqa)
    assert isinstance(out_jit, ndarray)
    assert out_jit.concrete_shape == (1, 3, 4, 4)
    assert math.isclose(out_jit[0, 2, 0, 0].scalar_float(), out_eager[0, 2, 0, 0].scalar_float(), rel_tol=1e-5)
    assert math.isclose(out_jit[0, 2, 3, 0].scalar_float(), out_eager[0, 2, 3, 0].scalar_float(), rel_tol=1e-5)

    # Single-token T=1 AoT causal attention & 2-D AoT causal attention
    q_1tok = jnp.ones((1, 1, 2, 2), dtype=jnp.float32)
    out_1tok = jax.jit(lambda x: alg.apply_rotary_embedding(x) + jnn.dot_product_attention(x, x, x, is_causal=True))(q_1tok)
    assert out_1tok.concrete_shape == (1, 1, 2, 2)

    q_2d = jnp.ones((3, 4), dtype=jnp.float32)
    out_2d_jit = jax.jit(lambda x: jnn.dot_product_attention(x, x, x, is_causal=True))(q_2d)
    assert out_2d_jit.concrete_shape == (3, 4)

    # Non-divisible GQA head count raises ValueError
    k_bad = jnp.ones((1, 3, 3, 4), dtype=jnp.float32)
    with pytest.raises(ValueError, match="divisible"):
        _ = jnn.dot_product_attention(q, k_bad, k_bad)

    # 2. rms_norm (unscaled, standard scale, Gemma zero-centered scale) & apply_rotary_embedding branches
    x_tok = jnp.ones((1, 3, 4, 4), dtype=jnp.float32) * 2.0
    scale_w = jnp.ones((4,), dtype=jnp.float32) * 0.5
    rn_none = alg.rms_norm(x_tok)
    rn_std = alg.rms_norm(x_tok, scale_w, zero_centered=False)
    rn_gemma = alg.rms_norm(x_tok, scale_w, zero_centered=True)
    assert math.isclose(rn_none[0, 0, 0, 0].scalar_float(), 1.0, rel_tol=1e-4)
    assert math.isclose(rn_std[0, 0, 0, 0].scalar_float(), 0.5, rel_tol=1e-4)
    assert math.isclose(rn_gemma[0, 0, 0, 0].scalar_float(), 1.5, rel_tol=1e-4)

    # 3-D RoPE & partial rotary head_dim < D
    x_3d = jnp.ones((2, 3, 6), dtype=jnp.float32)
    rope_partial = alg.apply_rotary_embedding(x_3d, theta=10000.0, head_dim=4)
    assert rope_partial.concrete_shape == (2, 3, 6)
    assert math.isclose(rope_partial[0, 1, 4].scalar_float(), 1.0, rel_tol=1e-6)

    # apply_rotary_embedding error branches
    with pytest.raises(ValueError, match="rank >= 2"):
        _ = alg.apply_rotary_embedding(jnp.ones((4,), dtype=jnp.float32))
    with pytest.raises(ValueError, match="even integer"):
        _ = alg.apply_rotary_embedding(x_tok, head_dim=3)

    sym_d_arr = ndarray(Tensor(ProxyTensor(id="sd", shape=(1, 3, 2, "D"), dtype="float32"), TensorConfig((1, 3, 2, "D"), CompilerDType.Float32, None)))
    with pytest.raises(TracerIntegerConversionError):
        _ = alg.apply_rotary_embedding(sym_d_arr)

    sym_t_arr = ndarray(Tensor(ProxyTensor(id="st", shape=(1, "T", 2, 4), dtype="float32"), TensorConfig((1, "T", 2, 4), CompilerDType.Float32, None)))
    with pytest.raises(TracerIntegerConversionError):
        _ = alg.apply_rotary_embedding(sym_t_arr)

    # 3. Full 23-backend lowering verification on RMSNorm + RoPE + GQA block
    gqa_params: dict[str, ndarray] = {
        "q_scale": jnp.ones((4,), dtype=jnp.float32),
        "k_scale": jnp.zeros((4,), dtype=jnp.float32),
        "wq": jnp.eye(16, dtype=jnp.float32) * 0.25,
        "wk": jnp.ones((16, 8), dtype=jnp.float32) * 0.1,
        "wv": jnp.ones((16, 8), dtype=jnp.float32) * 0.1,
    }

    def _gqa_block(p: dict[str, ndarray], x_seq: ndarray) -> ndarray:
        """Mini GQA + QK-RMSNorm + RoPE transformer attention block.

        Args:
            p: Block parameter dictionary.
            x_seq: Input token embeddings ``(1, 3, 16)``.

        Returns:
            ndarray: Attention output ``(1, 3, 16)``.
        """
        q_proj = jnp.reshape(x_seq @ p["wq"], (1, 3, 4, 4))
        k_proj = jnp.reshape(x_seq @ p["wk"], (1, 3, 2, 4))
        v_proj = jnp.reshape(x_seq @ p["wv"], (1, 3, 2, 4))
        q_norm = alg.apply_rotary_embedding(alg.rms_norm(q_proj, p["q_scale"], zero_centered=False))
        k_norm = alg.apply_rotary_embedding(alg.rms_norm(k_proj, p["k_scale"], zero_centered=True))
        attn: ndarray = jnn.dot_product_attention(q_norm, k_norm, v_proj, is_causal=True)
        return jnp.reshape(attn, (1, 3, 16))

    mod_gqa = alg.wrap_jax_model_pair(gqa_params, _gqa_block)
    proven_res = trace_functionalized_module_to_proven_graph(
        alg.ZERO_JAX_DIALECT_CONTRACT,
        mod_gqa,
        (TensorSpec(shape=(1, 3, 16), dtype=DType.float32),),
    )
    assert isinstance(proven_res, Ok)
    lowered_graph = proven_res.value.thaw()
    audit = audit_graph_grounding(lowered_graph)
    assert audit.hallucination_score == 0.0

    all_backends = BackendRegistry.get_all()
    assert len(all_backends) >= 23
    for _target_name, gen_cls in sorted(all_backends.items()):
        gen = gen_cls(lowered_graph)
        artifact = gen.generate()
        assert len(artifact) > 0


def test_interpreter_backend_onnx_ops_and_canonicalize_edge_branches() -> None:
    """Exercise remaining ONNX op dispatch and ``canonicalize_graph_for_onnx`` edge branches."""
    import ml_switcheroo_compiler.ops as compiler_ops
    from ml_switcheroo_ir import LogicalGraph, LogicalNode

    from zero_jax._algebra.dialect import _merge_pytree_mappings
    from zero_jax.api._graph_eval import (
        ZERO_JAX_INTERPRETER_BACKEND,
        canonicalize_graph_for_onnx,
        evaluate_jax_graph,
    )

    # 1-D single-element scalar extraction & empty-array scalar ValueError fallback
    assert math.isclose(jnp.array([3.25], dtype=jnp.float32).scalar_float(), 3.25, rel_tol=1e-6)
    with pytest.raises((ValueError, TypeError)):
        _ = jnp.array([], dtype=jnp.float32).scalar_float()

    # _merge_pytree_mappings mapping vs non-mapping branches
    assert _merge_pytree_mappings({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
    assert _merge_pytree_mappings(1, 2) == {}

    # ZERO_JAX_INTERPRETER_BACKEND ONNX op branches: Cast(to=1), Gather(2-arg), Unsqueeze, Squeeze(axes), ReduceSum(2-arg), Max/Min(2-arg)
    raw_vec = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)._tensor.data
    raw_idx = jnp.array([2, 0], dtype=jnp.int32)._tensor.data
    cast_out = ZERO_JAX_INTERPRETER_BACKEND.execute_op("Cast", raw_vec, to=1)
    assert cast_out is not None
    gath_out = ZERO_JAX_INTERPRETER_BACKEND.execute_op("Gather", raw_vec, raw_idx, axis=0)
    assert gath_out is not None
    unsq_out = ZERO_JAX_INTERPRETER_BACKEND.execute_op("Unsqueeze", raw_vec, axes=[0])
    unsq_empty = ZERO_JAX_INTERPRETER_BACKEND.execute_op("Unsqueeze", raw_vec, axes=[])
    assert unsq_empty is not None
    sq_out = ZERO_JAX_INTERPRETER_BACKEND.execute_op("Squeeze", unsq_out, axes=[0])
    assert sq_out is not None
    axes_arr = jnp.array([0], dtype=jnp.int32)._tensor.data
    rsum_pos = ZERO_JAX_INTERPRETER_BACKEND.execute_op("ReduceSum", raw_vec, axes_arr)
    rsum_noop = ZERO_JAX_INTERPRETER_BACKEND.execute_op("ReduceSum", raw_vec, [])
    assert rsum_pos is not None and rsum_noop is raw_vec
    max_elem = ZERO_JAX_INTERPRETER_BACKEND.execute_op("Max", raw_vec, 2.0)
    min_elem = ZERO_JAX_INTERPRETER_BACKEND.execute_op("Min", raw_vec, 2.0)
    assert max_elem is not None and min_elem is not None

    # canonicalize_graph_for_onnx edge branches: unshaped BroadcastReduce, Reshape variants, real & no-op unbcast_ ReduceSum, unshaped/bad-perm Transpose, 1-D MatMul
    g = LogicalGraph(
        name="edge_canon",
        inputs=["x_unshaped", "x_2_3", "x_1d"],
        outputs=["b_red", "r_no_sh", "r_neg", "r_new", "unbcast_real", "unbcast_noop", "t_unsh", "t_bad", "mm_1d"],
        input_specs={
            "x_2_3": TensorSpec(shape=(2, 3), dtype=DType.float32),
            "x_1d": TensorSpec(shape=(3,), dtype=DType.float32),
        },
        nodes={
            "b_red": LogicalNode(id="b_red", op_type="BroadcastReduce", inputs=["x_2_3", "x_unshaped"]),
            "r_no_sh": LogicalNode(id="r_no_sh", op_type="Reshape", inputs=["x_unshaped"]),
            "r_neg": LogicalNode(id="r_neg", op_type="Reshape", inputs=["x_2_3"], shape_metadata=(-1, 3)),
            "r_new": LogicalNode(id="r_new", op_type="Reshape", inputs=["x_2_3"], shape_metadata=(3, 2)),
            "unbcast_real": LogicalNode(
                id="unbcast_real",
                op_type="ReduceSum",
                inputs=["x_2_3"],
                attributes={"axes": [0], "keepdims": 0},
                shape_metadata=(3,),
            ),
            "t_stale": LogicalNode(
                id="t_stale",
                op_type="Transpose",
                inputs=["x_2_3"],
                attributes={"perm": [1, 0]},
                shape_metadata=(4, 3, 2),
            ),
            "unbcast_noop": LogicalNode(
                id="unbcast_noop",
                op_type="ReduceSum",
                inputs=["t_stale"],
                attributes={"axes": [0], "keepdims": 0},
                shape_metadata=(3, 2),
            ),
            "t_unsh": LogicalNode(id="t_unsh", op_type="Transpose", inputs=["x_unshaped"]),
            "t_bad": LogicalNode(id="t_bad", op_type="Transpose", inputs=["x_2_3"], attributes={"perm": [0]}),
            "mm_1d": LogicalNode(id="mm_1d", op_type="MatMul", inputs=["x_1d", "x_1d"]),
        },
    )
    cg = canonicalize_graph_for_onnx(g)
    assert cg.nodes["r_new"].shape_metadata == (3, 2)
    assert cg.nodes["t_stale"].shape_metadata == (3, 2)
    assert "unbcast_real" in cg.nodes
    assert "unbcast_noop" not in cg.nodes
    assert cg.outputs[5] == "t_stale"

    g_eval = LogicalGraph(
        name="unbcast_noop_eval",
        inputs=["x_2_3"],
        outputs=["unbcast_noop", "unbcast_real"],
        input_specs={"x_2_3": TensorSpec(shape=(2, 3), dtype=DType.float32)},
        nodes={
            "t_stale": g.nodes["t_stale"],
            "unbcast_noop": g.nodes["unbcast_noop"],
            "unbcast_real": g.nodes["unbcast_real"],
        },
    )
    cg_eval = canonicalize_graph_for_onnx(g_eval)
    assert cg_eval.outputs == ["t_stale", "unbcast_real"]
    eval_res = evaluate_jax_graph(
        cg_eval,
        {"x_2_3": jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32).to_compiler_tensor().to_backend_array()},
    )
    assert ndarray(compiler_ops.array(eval_res["t_stale"])).tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert ndarray(compiler_ops.array(eval_res["unbcast_real"])).tolist() == [5.0, 7.0, 9.0]
