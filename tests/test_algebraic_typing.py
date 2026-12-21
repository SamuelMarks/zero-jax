"""Exhaustive unit and branch coverage tests for zero-jax's Haskell-inspired algebraic spine."""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_ir import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    LogicalGraph,
    LogicalNode,
    NonEmpty,
    Ok,
    SymConst,
    SymVar,
    Valid,
)
from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel

import zero_jax
import zero_jax._algebra as alg
import zero_jax._algebra.dialect as dialect_mod
import zero_jax.export as export_mod
import zero_jax.numpy as jnp
from zero_jax._types import CallableLeafProtocol, PyTree, RecordProtocol, SliceSpec
from zero_jax.errors import (
    ConcretizationTypeError,
    JAXIndexError,
    JAXTypeError,
    KeyReuseError,
    NonConcreteBooleanIndexError,
    TracerArrayConversionError,
    TracerBoolConversionError,
    TracerIntegerConversionError,
    UnexpectedTracerError,
)
from zero_jax.experimental.checkify import (
    Error,
    JaxRuntimeError,
    check,
    checkify,
    div_checks,
    nan_checks,
)
from zero_jax.tree_util import (
    tree_all,
    tree_flatten,
    tree_structure,
    tree_transpose,
)
from zero_jax.tree_util.pytree import (
    _PYTREE_DEF_EQ,
    _PYTREE_DEF_HASH,
    _PYTREE_DEF_PRETTY,
    tree_any,
)


def test_closed_zero_jax_domain_error_adt_and_boundary_projection() -> None:
    """Exercise all 11 ZeroJaxDomainError variants, catamorphism, Eq/Pretty witnesses, and JAX exceptions."""
    ir_err = IdentifierParseError(kind=IdentifierKind.NODE_ID, raw_value="", reason="empty")
    comp_err = InvariantViolationFault(subsystem="test", invariant="inv", context="ctx")

    f_ir = alg.IrUpstreamDomainFault(error=ir_err)
    f_comp = alg.CompilerUpstreamDomainFault(error=comp_err)
    f_shape = alg.ShapeBroadcastFault(lhs_shape=(2, 3), rhs_shape=(4,), operation="add", detail="incompatible")
    f_dtype = alg.DTypePromotionFault(dtypes=("float32", "string"), detail="no lattice join")
    f_axis = alg.AxisBoundsFault(axis=3, ndim=2, operation="sum")
    f_pytree = alg.PyTreeStructureFault(expected_leaves=4, actual_leaves=2, context="tree_transpose")
    f_tr_bool = alg.TracerConcretizationFault(conversion_kind="bool", detail="bool ctx")
    f_tr_int = alg.TracerConcretizationFault(conversion_kind="int", detail="int ctx")
    f_tr_arr = alg.TracerConcretizationFault(conversion_kind="array", detail="np.asarray ctx")
    f_tr_idx = alg.TracerConcretizationFault(conversion_kind="index", detail="mask index")
    f_tr_leak = alg.TracerConcretizationFault(conversion_kind="leaked", detail="escaped trace")
    f_tr_gen = alg.TracerConcretizationFault(conversion_kind="general", detail="abstract tracer")
    f_prng = alg.PRNGKeyDisciplineFault(key_shape=(3,), key_dtype="int32", detail="expected (2,)")
    f_shard = alg.ShardingTopologyFault(mesh_axes=("data",), spec_axes=("model",), detail="unknown axis")
    f_chk = alg.CheckifyAssertionFault(category="nan", messages=NonEmpty(head="nan detected", tail=("inf detected",)))
    f_batch = alg.BatchZeroJaxFault(errors=NonEmpty(head=f_axis, tail=(f_shape,)))

    all_faults: tuple[alg.ZeroJaxDomainError, ...] = (
        f_ir,
        f_comp,
        f_shape,
        f_dtype,
        f_axis,
        f_pytree,
        f_tr_bool,
        f_tr_int,
        f_tr_arr,
        f_tr_idx,
        f_tr_leak,
        f_tr_gen,
        f_prng,
        f_shard,
        f_chk,
        f_batch,
    )

    for item in all_faults:
        rendered = alg.ZERO_JAX_ERROR_PRETTY.render(item)
        assert len(rendered) > 5
        assert alg.ZERO_JAX_ERROR_EQ.eq(item, item) is True

    assert alg.ZERO_JAX_ERROR_EQ.eq(f_axis, f_shape) is False

    assert isinstance(alg.to_jax_exception(f_ir), JAXTypeError)
    assert isinstance(alg.to_jax_exception(f_comp), JAXTypeError)
    assert isinstance(alg.to_jax_exception(f_shape), ValueError)
    assert isinstance(alg.to_jax_exception(f_dtype), JAXTypeError)
    assert isinstance(alg.to_jax_exception(f_axis), JAXIndexError)
    assert isinstance(alg.to_jax_exception(f_pytree), ValueError)
    assert isinstance(alg.to_jax_exception(f_tr_bool), TracerBoolConversionError)
    assert isinstance(alg.to_jax_exception(f_tr_int), TracerIntegerConversionError)
    assert isinstance(alg.to_jax_exception(f_tr_arr), TracerArrayConversionError)
    assert isinstance(alg.to_jax_exception(f_tr_idx), NonConcreteBooleanIndexError)
    assert isinstance(alg.to_jax_exception(f_tr_leak), UnexpectedTracerError)
    assert isinstance(alg.to_jax_exception(f_tr_gen), ConcretizationTypeError)
    assert isinstance(alg.to_jax_exception(f_prng), KeyReuseError)
    assert isinstance(alg.to_jax_exception(f_shard), ValueError)
    assert isinstance(alg.to_jax_exception(f_chk), RuntimeError)
    assert isinstance(alg.to_jax_exception(f_batch), JAXIndexError)

    assert alg.raise_jax_boundary(Ok(42)) == 42
    with pytest.raises(JAXIndexError):
        alg.raise_jax_boundary(Err(f_axis))


def test_validated_newtype_identifiers_and_smart_constructors() -> None:
    """Cover CanonicalAxisIndex, ValidatedShape, CheckpointTag, ExportPlatform, and SliceSpec."""
    sl = slice(0, 4, 2)
    assert isinstance(sl, SliceSpec)
    assert (sl.start, sl.stop, sl.step) == (0, 4, 2)

    ax_ok = alg.validate_axis_index(-1, 3, "sum")
    assert isinstance(ax_ok, Ok) and int(ax_ok.value) == 2

    ax_pos = alg.validate_axis_index(1, 3, "sum")
    assert isinstance(ax_pos, Ok) and int(ax_pos.value) == 1

    assert isinstance(alg.validate_axis_index(True, 3, "sum"), Err)
    assert isinstance(alg.validate_axis_index(0, 0, "sum"), Err)
    assert isinstance(alg.validate_axis_index(5, 3, "sum"), Err)
    assert isinstance(alg.validate_axis_index(-4, 3, "sum"), Err)

    sh_ok = alg.validate_shape_dims((2, 0, 4), "reshape")
    assert isinstance(sh_ok, Valid) and tuple(sh_ok.value) == (2, 0, 4)

    sh_bad = alg.validate_shape_dims((True, -2, 3), "reshape")
    assert isinstance(sh_bad, Invalid) and len(sh_bad.errors) == 2

    tag_ok = alg.parse_checkpoint_tag("  hidden_state/0  ")
    assert isinstance(tag_ok, Ok) and str(tag_ok.value) == "hidden_state/0"
    assert isinstance(alg.parse_checkpoint_tag("   "), Err)
    assert isinstance(alg.parse_checkpoint_tag("123invalid"), Err)

    plat_ok = alg.parse_export_platform(" TPU ")
    assert isinstance(plat_ok, Ok) and str(plat_ok.value) == "tpu"
    assert isinstance(alg.parse_export_platform("quantum_asic"), Err)


def test_frontend_dialect_contract_and_error_branches() -> None:
    """Verify ZERO_JAX_DIALECT_CONTRACT laws and cover all defensive Err branches in dialect.py."""
    law_res = dialect_mod.verify_zero_jax_dialect_contract()
    assert isinstance(law_res, Valid)

    # Tensor CheckedIso error branches on runtime invalid values
    not_arr = [1, 2]
    assert isinstance(dialect_mod._array_to_compiler_tensor(not_arr), Err)
    assert isinstance(dialect_mod._compiler_tensor_to_array(not_arr), Err)

    # DType Codec error branch on unsupported string dtype
    assert isinstance(dialect_mod.ZERO_JAX_DTYPE_CODEC.decode(CompilerDType.string), Err)
    assert dialect_mod.ZERO_JAX_DTYPE_CODEC.encode("unknown_dtype") == CompilerDType.float32

    # Device Codec error branch on negative device index
    neg_dev = CompilerDevice.model_construct(device_type=alg.DeviceType.CPU, index=-1)
    assert isinstance(dialect_mod.ZERO_JAX_DEVICE_CODEC.decode(neg_dev), Err)

    # RNG discipline error branches
    bad_shape_key = jnp.array([1, 2, 3], dtype="int32")
    assert isinstance(dialect_mod.ZERO_JAX_RNG_WITNESS.split_key(bad_shape_key, 2), Err)
    assert isinstance(dialect_mod.ZERO_JAX_RNG_WITNESS.split_key(jnp.array([0, 1], dtype="int32"), 0), Err)
    assert isinstance(dialect_mod.ZERO_JAX_RNG_WITNESS.to_canonical_seed(bad_shape_key), Err)
    assert isinstance(dialect_mod.ZERO_JAX_RNG_WITNESS.from_canonical_seed(bad_shape_key._tensor), Err)

    with patch("zero_jax._algebra.dialect._prng_split", return_value=None):
        assert isinstance(dialect_mod.ZERO_JAX_RNG_WITNESS.split_key(jnp.array([0, 1], dtype="int32"), 2), Err)

    # Functionalized module reconstruct & sample linear forward error branches
    samples = dialect_mod.build_default_dialect_samples()
    mod = samples.sample_modules[0]
    f_res = dialect_mod.functionalize_pytree_module(mod)
    assert isinstance(f_res, Ok)
    f_mod = f_res.value

    # Non-mapping params / non-Tensor leaf / non-mapping buffers
    assert isinstance(f_mod.reconstruct([samples.sample_inputs[0]], f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct({"w": [samples.sample_inputs[0]]}, f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct(f_mod.trainable_params, [samples.sample_inputs[0]]), Err)

    # _linear_pure_forward error branches: invalid params, empty inputs, non-Tensor add output
    assert isinstance(f_mod.pure_forward([samples.sample_inputs[0]], f_mod.non_trainable_buffers, samples.sample_inputs), Err)
    assert isinstance(f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, ()), Err)
    with patch("zero_jax._algebra.dialect._compiler_add", return_value=1.0):
        assert isinstance(f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, samples.sample_inputs), Err)


def test_proven_graph_pipeline_stages_export_checkify_and_pytree_witnesses() -> None:
    """Cover cumulative ProvenGraph pipeline, stages lowering, export Codec/SymExpr, checkify Monoid, and PyTree witnesses."""
    # 1. Valid DAG -> compile_verified_jax_graph
    g = LogicalGraph(name="valid_dag")
    g.nodes["x"] = LogicalNode(id="x", op_type="Input", inputs=[], shape_metadata=(2, 3))
    g.nodes["y"] = LogicalNode(id="y", op_type="Sin", inputs=["x"], shape_metadata=(2, 3))
    g.nodes["s"] = LogicalNode(id="s", op_type="Input", inputs=[], shape_metadata=())
    g.nodes["u"] = LogicalNode(id="u", op_type="Input", inputs=[], shape_metadata=None)
    g.outputs.extend(["y", "s", "u"])

    compiled_res = alg.compile_verified_jax_graph(g)
    assert isinstance(compiled_res, Ok)
    frozen = alg.freeze_jax_graph(compiled_res.value.thaw())
    assert alg.FROZEN_LOGICAL_GRAPH_EQ.eq(frozen, frozen) is True
    assert isinstance(alg.FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen), int)
    ir_txt = alg.render_frozen_graph_ir(frozen, dialect="stablehlo")
    assert "module @valid_dag" in ir_txt and "tensor<2x3>" in ir_txt and "tensor<scalar>" in ir_txt
    cost = alg.estimate_frozen_graph_cost(frozen)
    assert cost["flops"] >= 6.0 and cost["bytes accessed"] > 0.0

    from zero_jax._proxy._binder import bind_op

    bound_bcast = bind_op("BroadcastTo")
    assert bound_bcast.name == "BroadcastTo"
    assert isinstance(bound_bcast.infer_shape((1, 2), (3, 2)), tuple)
    assert zero_jax.lax.expand_dims(jnp.array([1.0, 2.0]), 0).shape == (1, 2)

    # 2. Cyclic graph -> Err(IrUpstreamDomainFault(GraphCycleDiagnosticError))
    cyc = LogicalGraph(name="cyclic")
    cyc.nodes["a"] = LogicalNode(id="a", op_type="Sin", inputs=["b"], shape_metadata=(2,))
    cyc.nodes["b"] = LogicalNode(id="b", op_type="Cos", inputs=["a"], shape_metadata=(2,))
    assert isinstance(alg.compile_verified_jax_graph(cyc), Err)

    # 3. Schema & Sharding Invalid -> Err branches in upgrade_jax_graph_schema / upgrade_jax_graph_sharding
    diag_err = NonEmpty(head=ValidationError(node_id="y", attribute="op_type", message="bad", level=ValidationLevel.ERROR))
    with patch("zero_jax._algebra.pipeline.upgrade_to_schema_valid", return_value=Invalid(diag_err)):
        assert isinstance(alg.compile_verified_jax_graph(g), Err)
    with patch("zero_jax._algebra.pipeline.upgrade_to_sharding_valid", return_value=Invalid(diag_err)):
        assert isinstance(alg.compile_verified_jax_graph(g), Err)

    # 4. JIT -> Traced -> Lowered -> Compiled with attached FrozenLogicalGraph & cyclic fallback
    @zero_jax.jit
    def square_plus_one(v: jnp.ndarray) -> jnp.ndarray:
        """Compute ``v * v + 1``.

        Args:
            v: Input array.

        Returns:
            jnp.ndarray: Computed array.
        """
        return v * v + 1.0

    sample = jnp.array([2.0, 3.0], dtype="float32")
    traced_empty = square_plus_one.trace()
    assert traced_empty.lower().as_text() == "module @jit_lowered {}"

    lowered = square_plus_one.lower(sample)
    assert "module @" in lowered.as_text("stablehlo")
    assert lowered.cost_analysis()["flops"] > 0.0
    compiled_stage = lowered.compile()
    assert "module @" in compiled_stage.as_text()
    assert compiled_stage.cost_analysis()["flops"] > 0.0
    assert compiled_stage.memory_analysis()["output_size_in_bytes"] > 0

    with patch("zero_jax.api.transformations.prove_jax_graph_acyclic", return_value=Err(alg.AxisBoundsFault(0, 0, "jit"))):

        @zero_jax.jit
        def fallback_jit(v: jnp.ndarray) -> jnp.ndarray:
            """Add two in JIT under mocked cyclic fallback.

            Args:
                v: Input array.

            Returns:
                jnp.ndarray: Output array.
            """
            return v + 2.0

        assert fallback_jit(jnp.array([1.0])).item() == 3.0

    # 5. Export Codec & SymExpr symbolic dimensions
    def my_exported_fn(v: jnp.ndarray) -> jnp.ndarray:
        """Double input array.

        Args:
            v: Input array.

        Returns:
            jnp.ndarray: Doubled array.
        """
        return v * 2.0

    producer = export_mod.export(my_exported_fn, lowering_platforms=("TPU", "custom_hw"))
    assert callable(producer)
    exp_obj = producer(sample)
    assert exp_obj.platforms == ("tpu", "custom_hw")
    assert exp_obj.call(jnp.array(3.0)).item() == 6.0
    assert export_mod.Exported().call() is None
    assert export_mod.Exported(platforms=()).platforms == ("cpu",)

    wire = exp_obj.serialize(vjp_order=2)
    restored_exp = export_mod.deserialize(wire)
    assert restored_exp.fun_name == "my_exported_fn"
    assert restored_exp.platforms == ("tpu", "custom_hw")
    assert restored_exp.vjp_order == 2

    # Legacy raw UTF-8 payload & malformed wire error branches
    assert export_mod.deserialize(b"legacy_fn").fun_name == "legacy_fn"
    assert export_mod.deserialize(b"ZJEXP1:{bad_json").fun_name == "exported"
    assert export_mod.deserialize(b"ZJEXP1:[1,2,3]").fun_name == "exported"
    assert export_mod.deserialize(b'ZJEXP1:{"fun_name":123}').fun_name == "exported"

    assert export_mod.is_symbolic_dim("batch") is True
    assert export_mod.is_symbolic_dim(SymVar(name="n")) is True
    assert export_mod.is_symbolic_dim(SymConst(value=8)) is False
    assert export_mod.is_symbolic_dim(8) is False
    assert export_mod.symbolic_shape("batch, 16") == ("batch", 16)
    assert export_mod.symbolic_shape(None) == ()
    assert isinstance(export_mod.export(None), export_mod.Exported)
    assert export_mod.symbolic_args_specs(sample, "2") is sample
    assert export_mod.maximum_supported_calling_convention_version() == 9
    assert export_mod.minimum_supported_calling_convention_version() == 9

    # 6. Checkify Monoid & ErrorCategory variants
    def multi_fail(v: int) -> int:
        """Record two check failures when ``v < 0``.

        Args:
            v: Input integer.

        Returns:
            int: Unchanged integer.
        """
        check(v >= 0, "first failure: {}", v)
        check(v > 10, "second failure")
        return v

    chk_single = checkify(multi_fail, errors=nan_checks)
    err1, _ = chk_single(-1)
    assert isinstance(err1, Error) and err1.get() == "first failure: -1"

    chk_set = checkify(multi_fail, errors=frozenset({nan_checks, div_checks}))
    err2, _ = chk_set(-2)
    assert isinstance(err2, Error)
    with pytest.raises(JaxRuntimeError, match="first failure: -2"):
        err2.throw()

    chk_empty_set = checkify(multi_fail, errors=frozenset())
    err3, _ = chk_empty_set(20)
    assert err3 is None

    # 7. PyTree Eq / HashableWitness / Pretty / Monoid folds & PyTreeStructureFault
    t1 = {"a": [1, 2], "b": (3,)}
    t2 = {"a": [10, 20], "b": (30,)}
    def1 = tree_structure(t1)
    def2 = tree_structure(t2)
    leaf_def = tree_structure(5)
    assert _PYTREE_DEF_EQ.eq(def1, def2) is True
    assert _PYTREE_DEF_EQ.eq(def1, leaf_def) is False
    assert _PYTREE_DEF_HASH.hash_value(def1) == _PYTREE_DEF_HASH.hash_value(def2)
    assert isinstance(_PYTREE_DEF_HASH.hash_value(leaf_def), int)
    assert "PyTreeDef(" in _PYTREE_DEF_PRETTY.render(def1)

    assert tree_all({"x": True, "y": [1, 2]}) is True
    assert tree_all({"x": True, "y": [1, 0]}) is False
    assert tree_any({"x": False, "y": [0, 1]}) is True
    assert tree_any({"x": False, "y": [0, 0]}) is False

    _, outer_def = tree_flatten([0, 0])
    _, inner_def = tree_flatten((0, 0, 0))
    with pytest.raises(ValueError, match="PyTreeStructureFault"):
        tree_transpose(outer_def, inner_def, [[1, 2], [3, 4]])


def test_pytree_leaf_protocol_subtyping_complexity_guards() -> None:
    """Verify ``CallableLeafProtocol``, ``RecordProtocol``, and AST guards against exponential Mypy union recursion."""

    def _increment_leaf(v: int) -> int:
        """Add one to an integer leaf.

        Args:
            v: Integer leaf input.

        Returns:
            int: Incremented integer.
        """
        return v + 1

    assert _increment_leaf(1) == 2
    assert isinstance(_increment_leaf, CallableLeafProtocol)
    assert isinstance(float, CallableLeafProtocol)
    callable_in_tree: PyTree = _increment_leaf
    type_in_tree: PyTree = float
    assert callable(callable_in_tree) and callable(type_in_tree)

    @dataclasses.dataclass
    class _SampleRecord:
        """Dataset record container satisfying ``RecordProtocol``."""

        metadata: str
        data: PyTree

    sample_rec = _SampleRecord(metadata="split=train", data=jnp.array([1.0, 2.0]))
    assert isinstance(sample_rec, RecordProtocol)
    mapped_rec = zero_jax.tree.map(lambda arr: arr * 3.0, sample_rec)
    assert isinstance(mapped_rec, _SampleRecord) and mapped_rec.metadata == "split=train"

    types_path = Path(zero_jax.__file__).resolve().parent / "_types.py"
    types_tree = ast.parse(types_path.read_text(encoding="utf-8"), filename=str(types_path))

    pytree_leaf_rhs = [ast.unparse(stmt.value) for stmt in types_tree.body if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "PyTreeLeaf" and stmt.value is not None]
    assert len(pytree_leaf_rhs) == 1
    assert "type[" not in pytree_leaf_rhs[0]
    assert "CallableLeafProtocol" in pytree_leaf_rhs[0]

    protocol_property_returns = [
        fn.returns
        for cls_node in types_tree.body
        if isinstance(cls_node, ast.ClassDef) and any("Protocol" in ast.unparse(base) for base in cls_node.bases)
        for fn in cls_node.body
        if isinstance(fn, ast.FunctionDef) and any(ast.unparse(dec) == "property" for dec in fn.decorator_list) and fn.returns is not None
    ]
    assert len(protocol_property_returns) > 0
    assert all("PyTree" not in ast.unparse(ret_node) for ret_node in protocol_property_returns)
    assert all("ConfigValue" not in ast.unparse(ret_node) and "DType" not in ast.unparse(ret_node) for ret_node in protocol_property_returns if isinstance(ret_node, ast.BinOp))


def test_tier0_ml_switcheroo_types_identity_and_roundtrips() -> None:
    """Assert Tier-0 ``ml_switcheroo_types`` identity and witness round-trips across ``zero_jax``."""
    import ml_switcheroo_types as mst

    import zero_jax._device as zdev
    import zero_jax._types as ztypes

    assert alg.NonNegativeInt is mst.NonNegativeInt
    assert alg.PositiveInt is mst.PositiveInt
    assert alg.CanonicalAxisIndex is mst.CanonicalAxisIndex
    assert alg.ValidatedShape is mst.ValidatedShape
    assert alg.NonNegativeFloat is mst.NonNegativeFloat
    assert alg.UnitIntervalFloat is mst.UnitIntervalFloat
    assert alg.SeedU32 is mst.SeedU32

    assert alg.parse_canonical_axis is mst.parse_canonical_axis
    assert alg.validate_concrete_shape is mst.validate_concrete_shape
    assert alg.parse_non_negative_float is mst.parse_non_negative_float
    assert alg.parse_unit_interval_float is mst.parse_unit_interval_float
    assert alg.parse_seed_u32 is mst.parse_seed_u32

    assert alg.NON_NEGATIVE_INT_EQ is mst.NON_NEGATIVE_INT_EQ
    assert alg.NON_NEGATIVE_INT_ORD is mst.NON_NEGATIVE_INT_ORD
    assert alg.NON_NEGATIVE_INT_HASH is mst.NON_NEGATIVE_INT_HASH
    assert alg.POSITIVE_INT_EQ is mst.POSITIVE_INT_EQ
    assert alg.POSITIVE_INT_ORD is mst.POSITIVE_INT_ORD
    assert alg.POSITIVE_INT_HASH is mst.POSITIVE_INT_HASH
    assert alg.CANONICAL_AXIS_INDEX_EQ is mst.CANONICAL_AXIS_INDEX_EQ
    assert alg.CANONICAL_AXIS_INDEX_ORD is mst.CANONICAL_AXIS_INDEX_ORD
    assert alg.CANONICAL_AXIS_INDEX_HASH is mst.CANONICAL_AXIS_INDEX_HASH
    assert alg.VALIDATED_SHAPE_EQ is mst.VALIDATED_SHAPE_EQ
    assert alg.VALIDATED_SHAPE_ORD is mst.VALIDATED_SHAPE_ORD
    assert alg.VALIDATED_SHAPE_HASH is mst.VALIDATED_SHAPE_HASH
    assert alg.VALIDATED_SHAPE_MONOID is mst.VALIDATED_SHAPE_MONOID
    assert alg.NON_NEGATIVE_FLOAT_EQ is mst.NON_NEGATIVE_FLOAT_EQ
    assert alg.NON_NEGATIVE_FLOAT_ORD is mst.NON_NEGATIVE_FLOAT_ORD
    assert alg.NON_NEGATIVE_FLOAT_HASH is mst.NON_NEGATIVE_FLOAT_HASH
    assert alg.UNIT_INTERVAL_FLOAT_EQ is mst.UNIT_INTERVAL_FLOAT_EQ
    assert alg.UNIT_INTERVAL_FLOAT_ORD is mst.UNIT_INTERVAL_FLOAT_ORD
    assert alg.UNIT_INTERVAL_FLOAT_HASH is mst.UNIT_INTERVAL_FLOAT_HASH
    assert alg.SEED_U32_EQ is mst.SEED_U32_EQ
    assert alg.SEED_U32_ORD is mst.SEED_U32_ORD
    assert alg.SEED_U32_HASH is mst.SEED_U32_HASH

    assert ztypes.TreeDef is mst.TreeDef
    assert ztypes.TREE_DEF_EQ is mst.TREE_DEF_EQ
    assert ztypes.TREE_DEF_HASH is mst.TREE_DEF_HASH
    assert ztypes.TREE_DEF_PRETTY is mst.TREE_DEF_PRETTY
    assert ztypes.PyTreeNodeTypeclass is mst.PyTreeNodeTypeclass
    assert ztypes.SpatialLayout is mst.SpatialLayout
    assert ztypes.ConvKernelLayout is mst.ConvKernelLayout
    assert ztypes.StateParadigm is mst.StateParadigm
    assert ztypes.PartitionSpec is mst.PartitionSpec
    assert ztypes.LogicalMesh is mst.LogicalMesh

    assert zdev.DeviceType is mst.DeviceType
    assert zdev.Tier0Device is mst.Device
    assert zdev.parse_device_spec is mst.parse_device_spec
    assert zdev.DEVICE_EQ is mst.DEVICE_EQ
    assert zdev.DEVICE_ORD is mst.DEVICE_ORD
    assert zdev.DEVICE_HASH is mst.DEVICE_HASH
    assert zdev.DEVICE_PRETTY is mst.DEVICE_PRETTY
    assert zdev.DEVICE_STR_CODEC is mst.DEVICE_STR_CODEC
    assert issubclass(zero_jax.Device, mst.Device)
    assert zero_jax.lax.Device is zero_jax.Device

    dev_cpu = zero_jax.Device("cpu", 0)
    dev_tpu = zero_jax.Device(mst.DeviceType.TPU, 2)
    dev_gpu_str = zero_jax.Device("gpu:3")
    dev_custom = zero_jax.Device("numpy", 1)
    dev_empty = zero_jax.Device("   ", 0)
    tier0_cpu = mst.Device(device_type=mst.DeviceType.CPU, index=0)

    assert dev_cpu.platform == "cpu" and dev_cpu.device_kind == "cpu" and dev_cpu.id == 0
    assert dev_cpu.process_index == 0 and dev_cpu.host_id == 0 and dev_cpu.type == "cpu"
    assert dev_cpu.format_spec() == "cpu:0" and repr(dev_cpu) == "cpu:0"
    assert dev_tpu.platform == "tpu" and dev_tpu.id == 2
    assert dev_gpu_str.platform == "gpu" and dev_gpu_str.id == 3
    assert dev_custom.platform == "numpy" and dev_custom.id == 1 and repr(dev_custom) == "numpy:1"
    assert dev_empty.platform == "cpu"
    assert dev_cpu == zero_jax.Device("cpu", 0)
    assert dev_cpu == tier0_cpu
    assert (dev_cpu == "cpu:0") is False
    assert hash(dev_cpu) == hash(zero_jax.Device("cpu", 0))

    wire_dev = zdev.DEVICE_STR_CODEC.encode(dev_tpu)
    assert wire_dev == "tpu:2"
    decoded_dev = zdev.DEVICE_STR_CODEC.decode(wire_dev)
    assert isinstance(decoded_dev, Ok) and zdev.DEVICE_EQ.eq(decoded_dev.value, dev_tpu)

    nnf = alg.parse_non_negative_float(2.5)
    uif = alg.parse_unit_interval_float(0.25)
    seed = alg.parse_seed_u32(42)
    assert isinstance(nnf, Ok) and alg.NON_NEGATIVE_FLOAT_EQ.eq(nnf.value, nnf.value)
    assert isinstance(uif, Ok) and alg.UNIT_INTERVAL_FLOAT_EQ.eq(uif.value, uif.value)
    assert isinstance(seed, Ok) and alg.SEED_U32_EQ.eq(seed.value, seed.value)

    s1 = alg.validate_concrete_shape((2, 3))
    s2 = alg.validate_concrete_shape((4,))
    assert isinstance(s1, Valid) and isinstance(s2, Valid)
    combined_shape = alg.VALIDATED_SHAPE_MONOID.semigroup.combine(s1.value, s2.value)
    assert tuple(combined_shape) == (2, 3, 4)
