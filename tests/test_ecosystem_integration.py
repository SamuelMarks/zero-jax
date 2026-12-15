"""Self-contained PyTree protocol, activation checkpointing, transformation, and sharding integration tests for zero-jax."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import zero_jax
import zero_jax.ad_checkpoint as ad_checkpoint
import zero_jax.numpy as jnp
from zero_jax import lax
from zero_jax._types import (
    ArrayLikeSpec,
    ComparableProtocol,
    ConfigValue,
    CustomStateMappingProtocol,
    CustomVariableProtocol,
    FieldMappableDataclassProtocol,
    MappableDataclassProtocol,
    PyTree,
    RecordProtocol,
    ToListProtocol,
    TupleMappableDataclassProtocol,
)
from zero_jax.api.transformations import _JitWrapped, _reduce_grad_to_shape, _resolve_leaf_axes
from zero_jax.sharding import Mesh, NamedSharding, PartitionSpec, PositionalSharding, Sharding, SingleDeviceSharding
from zero_jax.tree_util import (
    DictKey,
    FlattenedIndexKey,
    GetAttrKey,
    SequenceKey,
    register_dataclass,
    register_pytree_node,
    register_pytree_with_keys_class,
    tree_flatten,
    tree_flatten_with_path,
    tree_leaves,
    tree_map,
    tree_structure,
    tree_unflatten,
)


def _assert_trees_all_close(actual: PyTree, expected: PyTree, atol: float = 1e-5) -> None:
    """Assert that two PyTrees share identical structure and numerically close leaf arrays.

    Args:
        actual: Evaluated PyTree.
        expected: Reference PyTree.
        atol: Absolute numerical tolerance.
    """
    actual_leaves, actual_def = tree_flatten(actual)
    expected_leaves, expected_def = tree_flatten(expected)
    assert actual_def == expected_def
    assert len(actual_leaves) == len(expected_leaves)
    for lhs, rhs in zip(actual_leaves, expected_leaves):
        lhs_arr = lhs if isinstance(lhs, jnp.ndarray) else jnp.asarray(lhs if isinstance(lhs, (int, float, bool, complex, ToListProtocol)) else 0.0)
        rhs_arr = rhs if isinstance(rhs, jnp.ndarray) else jnp.asarray(rhs if isinstance(rhs, (int, float, bool, complex, ToListProtocol)) else 0.0)
        assert bool(jnp.allclose(lhs_arr, rhs_arr, atol=atol))


@dataclasses.dataclass
class _TrainingMetrics:
    """Tuple-mappable dataclass container holding step loss and prediction arrays."""

    loss: jnp.ndarray
    preds: jnp.ndarray

    def to_tuple(self) -> tuple[tuple[PyTree, ...], tuple[str, ...]]:
        """Return ``((self.loss, self.preds), ('loss', 'preds'))``.

        Returns:
            tuple[tuple[PyTree, ...], tuple[str, ...]]: Ordered field values and field names.
        """
        return (self.loss, self.preds), ("loss", "preds")

    @classmethod
    def from_tuple(cls, args: tuple[tuple[PyTree, ...], tuple[str, ...]]) -> _TrainingMetrics:
        """Reconstruct ``_TrainingMetrics`` from ``(values, keys)``.

        Args:
            args: Tuple pairing ordered ``(field_values, field_names)``.

        Returns:
            _TrainingMetrics: Reconstructed metrics dataclass.
        """
        values, _keys = args
        loss_arr = values[0] if isinstance(values[0], jnp.ndarray) else jnp.asarray(0.0)
        preds_arr = values[1] if isinstance(values[1], jnp.ndarray) else jnp.asarray(0.0)
        return cls(loss=loss_arr, preds=preds_arr)


@register_pytree_with_keys_class
class _EmptySentinelNode:
    """Registered zero-leaf PyTree node analogous to an optimizer masked sentinel."""

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Check structural equality with another ``_EmptySentinelNode``.

        Args:
            other: Candidate value to compare.

        Returns:
            bool: ``True`` if ``other`` is an ``_EmptySentinelNode``.
        """
        return isinstance(other, _EmptySentinelNode)

    def tree_flatten_with_keys(self) -> tuple[list[tuple[ArrayLikeSpec, ArrayLikeSpec]], None]:
        """Flatten into zero keyed children and ``None`` auxiliary metadata.

        Returns:
            tuple[list[tuple[ArrayLikeSpec, ArrayLikeSpec]], None]: Empty child list and ``None``.
        """
        return [], None

    @classmethod
    def tree_unflatten(cls, aux: ArrayLikeSpec, children: Sequence[ArrayLikeSpec]) -> _EmptySentinelNode:
        """Reconstruct ``_EmptySentinelNode`` from empty children.

        Args:
            aux: Auxiliary metadata (unused).
            children: Empty child sequence.

        Returns:
            _EmptySentinelNode: Reconstructed sentinel node.
        """
        _ = (aux, children)
        return cls()


@dataclasses.dataclass
class _RegisteredRecord:
    """Registered dataset record dataclass satisfying ``RecordProtocol``."""

    metadata: dict[str, int]
    data: PyTree


register_pytree_node(
    _RegisteredRecord,
    lambda rec: ([rec.data], rec.metadata),
    lambda meta, children: _RegisteredRecord(metadata=meta, data=children[0]),
)


class _SerializedBuffer:
    """Lightweight serialized array container satisfying ``ToListProtocol``."""

    def __init__(self, data: Sequence[float], shape: tuple[int, ...], dtype: str = "float32") -> None:
        """Initialize ``_SerializedBuffer``.

        Args:
            data: Flat numeric values.
            shape: Array shape tuple.
            dtype: Element dtype string.
        """
        self._data = list(data)
        self._shape = shape
        self._dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        """Return array shape tuple.

        Returns:
            tuple[int, ...]: Shape tuple.
        """
        return self._shape

    @property
    def dtype(self) -> str:
        """Return element dtype string.

        Returns:
            str: Element dtype string.
        """
        return self._dtype

    def tolist(self) -> list[float]:
        """Return backing Python list of floats.

        Returns:
            list[float]: Numeric elements.
        """
        return list(self._data)


class _VariableBox:
    """Variable container satisfying ``CustomVariableProtocol`` and preserving metadata."""

    def __init__(self, value: PyTree, metadata: dict[str, ConfigValue] | None = None) -> None:
        """Initialize ``_VariableBox``.

        Args:
            value: Wrapped array or PyTree leaf value.
            metadata: Optional metadata dictionary.
        """
        self.value = value
        self.metadata: dict[str, ConfigValue] = dict(metadata) if metadata is not None else {}

    @property
    def var_type(self) -> str:
        """Return the variable container class name.

        Returns:
            str: Class name of this variable container.
        """
        return type(self).__name__

    def get_metadata(self, key: str) -> ConfigValue:
        """Retrieve a metadata value by ``key``.

        Args:
            key: Metadata key string.

        Returns:
            ConfigValue: Associated metadata entry or ``None``.
        """
        return self.metadata.get(key)

    def replace(self, value: PyTree = None, **metadata: ConfigValue) -> _VariableBox:
        """Return a new variable container of the same class with updated value and metadata.

        Args:
            value: Replacement inner value (keeps ``self.value`` when ``None``).
            **metadata: Additional or updated metadata entries.

        Returns:
            _VariableBox: Updated variable container instance.
        """
        cls = type(self)
        next_val = self.value if value is None else value
        return cls(next_val, {**self.metadata, **metadata})


class _ParamBox(_VariableBox):
    """Trainable parameter variable subclass of ``_VariableBox``."""


class _StateMapping:
    """Custom immutable state mapping container satisfying ``CustomStateMappingProtocol``."""

    def __init__(self, mapping: dict[str, PyTree]) -> None:
        """Initialize ``_StateMapping``.

        Args:
            mapping: Backing string-keyed PyTree dictionary.
        """
        self._mapping: dict[str, PyTree] = dict(mapping)

    def keys(self) -> Iterable[str]:
        """Return mapping keys.

        Returns:
            Iterable[str]: Mapping keys view.
        """
        return self._mapping.keys()

    def __getitem__(self, key: str) -> PyTree:
        """Look up entry associated with ``key``.

        Args:
            key: Mapping key string.

        Returns:
            PyTree: Associated value.
        """
        return self._mapping[key]


class _FrozenMapping(_StateMapping):
    """Frozen dictionary container subclass satisfying ``CustomStateMappingProtocol``."""


class _UnregisteredKeyedNode:
    """Custom PyTree node satisfying ``_TreeFlattenWithKeysProtocol`` without explicit registration."""

    def __init__(self, left: PyTree, right: PyTree, tag: str = "node") -> None:
        """Initialize ``_UnregisteredKeyedNode``.

        Args:
            left: Left child leaf or subtree.
            right: Right child leaf or subtree.
            tag: Static metadata tag.
        """
        self.left = left
        self.right = right
        self.tag = tag

    def tree_flatten_with_keys(self) -> tuple[Iterable[PyTree], str]:
        """Return keyed children and static tag metadata.

        Returns:
            tuple[Iterable[PyTree], str]: Key-child pairs and tag.
        """
        return [(GetAttrKey("left"), self.left), self.right], self.tag

    @classmethod
    def tree_unflatten(cls, aux: PyTree, children: Sequence[PyTree]) -> _UnregisteredKeyedNode:
        """Reconstruct ``_UnregisteredKeyedNode`` from ``aux`` and ``children``.

        Args:
            aux: Static tag string.
            children: Two-element sequence ``(left, right)``.

        Returns:
            _UnregisteredKeyedNode: Reconstructed node.
        """
        return cls(children[0], children[1], tag=str(aux))


def test_universal_pytree_protocols_and_containers() -> None:
    """Verify PyTree flattening, unflattening, mapping, and key paths across all structural protocols."""
    # 1. MappableDataclassProtocol (TupleMappableDataclassProtocol)
    metrics = _TrainingMetrics(loss=jnp.array(1.5), preds=jnp.array([2.0, 3.0]))
    assert isinstance(metrics, MappableDataclassProtocol)
    m_leaves, m_def = tree_flatten(metrics)
    assert len(m_leaves) == 2
    assert m_def.num_leaves == 2
    doubled_metrics = tree_map(lambda x: x * 2.0, metrics)
    assert isinstance(doubled_metrics, _TrainingMetrics)
    _assert_trees_all_close(doubled_metrics.loss, jnp.array(3.0))
    _assert_trees_all_close(doubled_metrics.preds, jnp.array([4.0, 6.0]))

    # 2. CustomStateMappingProtocol and CustomVariableProtocol
    var_param = _ParamBox(jnp.array([1.0, 2.0]), {"sharding": ("data",)})
    assert isinstance(var_param, CustomVariableProtocol)
    state = _StateMapping({"w": var_param, "b": _VariableBox(jnp.array([0.5]), {"tag": "bias"})})
    assert isinstance(state, CustomStateMappingProtocol)
    s_path_leaves, _s_def = tree_flatten_with_path(state)
    assert len(s_path_leaves) == 2
    assert s_path_leaves[0][0] == (DictKey("b"), GetAttrKey("value"))
    assert s_path_leaves[1][0] == (DictKey("w"), GetAttrKey("value"))
    mapped_state = tree_map(lambda x: x + 1.0, state)
    assert isinstance(mapped_state, _StateMapping)
    mapped_w = mapped_state["w"]
    mapped_b = mapped_state["b"]
    assert isinstance(mapped_w, _ParamBox)
    assert isinstance(mapped_b, _VariableBox)
    assert mapped_w.get_metadata("sharding") == ("data",)
    assert mapped_b.get_metadata("tag") == "bias"

    empty_state = _StateMapping({})
    assert tree_structure(empty_state).num_leaves == 0

    fdict = _FrozenMapping({"alpha": jnp.array([1.0, 2.0]), "beta": jnp.array([3.0])})
    assert isinstance(fdict, CustomStateMappingProtocol)
    mapped_fdict = tree_map(lambda x: x * 3.0, fdict)
    assert isinstance(mapped_fdict, _FrozenMapping)
    _assert_trees_all_close(mapped_fdict["alpha"], jnp.array([3.0, 6.0]))

    # 3. Nested optimizer-style tuple/dict state and registered zero-leaf sentinel node
    opt_state = ({"count": jnp.array(0), "mu": {"w": jnp.array([0.0, 0.0])}}, _EmptySentinelNode())
    opt_leaves, opt_def = tree_flatten(opt_state)
    rebuilt_opt_state = tree_unflatten(opt_def, opt_leaves)
    assert type(rebuilt_opt_state) is tuple
    masked = _EmptySentinelNode()
    assert tree_leaves(masked) == []
    assert tree_structure(masked).num_leaves == 0
    assert tree_unflatten(tree_structure(masked), []) == masked

    # 4. Registered RecordProtocol dataclass
    rec = _RegisteredRecord(
        metadata={"index": 0, "record_key": 1},
        data={"x": jnp.array([2.0, 4.0])},
    )
    assert isinstance(rec, RecordProtocol)
    rec_path_leaves, rec_def = tree_flatten_with_path(rec)
    assert rec_path_leaves[0][0] == (GetAttrKey("data"), DictKey("x"))
    mapped_rec = tree_map(lambda x: x * 0.5, rec)
    assert isinstance(mapped_rec, _RegisteredRecord)
    assert mapped_rec.metadata == rec.metadata
    assert isinstance(mapped_rec.data, dict)
    _assert_trees_all_close(mapped_rec.data["x"], jnp.array([1.0, 2.0]))
    _ = tree_unflatten(rec_def, [jnp.array([5.0, 6.0])])

    # 5. ToListProtocol & CustomVariableProtocol tensor conversion
    sa = _SerializedBuffer(data=[1.0, 2.0], shape=(2,), dtype="float32")
    assert isinstance(sa, ToListProtocol)
    arr_from_sa = jnp.asarray(sa)
    _assert_trees_all_close(arr_from_sa, jnp.array([1.0, 2.0]))
    arr_from_var = jnp.asarray(var_param)
    _assert_trees_all_close(arr_from_var, jnp.array([1.0, 2.0]))

    # 6. Unregistered _TreeFlattenWithKeysProtocol, MappableDataclassProtocol, and RecordProtocol nodes
    ukn = _UnregisteredKeyedNode(jnp.array(2.0), jnp.array(5.0), tag="custom")
    ukn_path_leaves, ukn_def = tree_flatten_with_path(ukn)
    assert ukn_path_leaves[0][0] == (GetAttrKey("left"),)
    assert ukn_path_leaves[1][0] == (FlattenedIndexKey(1),)
    ukn_rebuilt = tree_unflatten(ukn_def, [jnp.array(20.0), jnp.array(50.0)])
    assert isinstance(ukn_rebuilt, _UnregisteredKeyedNode)
    assert ukn_rebuilt.tag == "custom"
    _assert_trees_all_close(ukn_rebuilt.left, jnp.array(20.0))

    class _UnregisteredMappable:
        """Unregistered container satisfying ``FieldMappableDataclassProtocol``."""

        def __init__(self, a: PyTree, b: PyTree) -> None:
            """Initialize ``_UnregisteredMappable``.

            Args:
                a: First field value.
                b: Second field value.
            """
            self.a = a
            self.b = b

        def chex_mappable_fields(self) -> tuple[str, ...]:
            """Return field names ``('a', 'b')``.

            Returns:
                tuple[str, ...]: Field names tuple.
            """
            return ("a", "b")

        def chex_field_values(self) -> tuple[PyTree, ...]:
            """Return field values ``(self.a, self.b)``.

            Returns:
                tuple[PyTree, ...]: Field values tuple.
            """
            return (self.a, self.b)

    um = _UnregisteredMappable(jnp.array(1.0), jnp.array(2.0))
    assert isinstance(um, FieldMappableDataclassProtocol)
    assert isinstance(um, MappableDataclassProtocol)
    um_mapped = tree_map(lambda x: x + 3.0, um)
    assert isinstance(um_mapped, _UnregisteredMappable)
    _assert_trees_all_close(um_mapped.a, jnp.array(4.0))

    class _UnregisteredTupleMappable:
        """Unregistered container satisfying ``TupleMappableDataclassProtocol`` via ``to_tuple``/``from_tuple``."""

        def __init__(self, first: PyTree, second: PyTree) -> None:
            """Initialize ``_UnregisteredTupleMappable``.

            Args:
                first: First field value.
                second: Second field value.
            """
            self.a = first
            self.b = second

        def to_tuple(self) -> tuple[tuple[PyTree, ...], tuple[str, ...]]:
            """Return ``((self.a, self.b), ('a', 'b'))``.

            Returns:
                tuple[tuple[PyTree, ...], tuple[str, ...]]: Ordered field values and field names.
            """
            return (self.a, self.b), ("a", "b")

        @classmethod
        def from_tuple(cls, args: tuple[tuple[PyTree, ...], tuple[str, ...]]) -> _UnregisteredTupleMappable:
            """Reconstruct ``_UnregisteredTupleMappable`` from ``(values, keys)``.

            Args:
                args: Tuple pairing ordered ``(field_values, field_names)``.

            Returns:
                _UnregisteredTupleMappable: Reconstructed container instance.
            """
            values, _keys = args
            return cls(values[0], values[1])

    utm = _UnregisteredTupleMappable(jnp.array(10.0), jnp.array(20.0))
    assert isinstance(utm, TupleMappableDataclassProtocol)
    assert isinstance(utm, MappableDataclassProtocol)
    utm_path_leaves, _utm_def = tree_flatten_with_path(utm)
    assert utm_path_leaves[0][0] == (GetAttrKey("a"),)
    assert utm_path_leaves[1][0] == (GetAttrKey("b"),)
    utm_mapped = tree_map(lambda x: x + 5.0, utm)
    assert isinstance(utm_mapped, _UnregisteredTupleMappable)
    _assert_trees_all_close(utm_mapped.a, jnp.array(15.0))
    _assert_trees_all_close(utm_mapped.b, jnp.array(25.0))

    @dataclasses.dataclass
    class _UnregisteredRecord:
        """Unregistered dataclass satisfying ``RecordProtocol``."""

        metadata: str
        data: PyTree

    urec = _UnregisteredRecord(metadata="m0", data=jnp.array([3.0, 6.0]))
    urec_mapped = tree_map(lambda x: x * 2.0, urec)
    assert isinstance(urec_mapped, _UnregisteredRecord)
    assert urec_mapped.metadata == "m0"
    _assert_trees_all_close(urec_mapped.data, jnp.array([6.0, 12.0]))

    uvar = _VariableBox(jnp.array([2.0, 4.0]), {"tag": "uvar"})
    uvar_mapped = tree_map(lambda x: x + 1.0, uvar)
    assert isinstance(uvar_mapped, _VariableBox) and uvar_mapped.var_type == "_VariableBox"
    _assert_trees_all_close(uvar_mapped.value, jnp.array([3.0, 5.0]))

    ustate = _StateMapping({"k": uvar})
    ustate_mapped = tree_map(lambda x: x * 2.0, ustate)
    assert isinstance(ustate_mapped, _StateMapping)
    mapped_k = ustate_mapped["k"]
    assert isinstance(mapped_k, _VariableBox)
    _assert_trees_all_close(mapped_k.value, jnp.array([4.0, 8.0]))

    # 7. Key equality, hashing, repr, and register_dataclass nested preservation
    dk = DictKey("a")
    sk = SequenceKey(0)
    gk = GetAttrKey("f")
    fk = FlattenedIndexKey(1)
    assert hash(dk) == hash(DictKey("a")) and repr(dk) == "['a']"
    assert hash(sk) == hash(SequenceKey(0)) and repr(sk) == "[0]"
    assert hash(gk) == hash(GetAttrKey("f")) and repr(gk) == ".f"
    assert hash(fk) == hash(FlattenedIndexKey(1)) and repr(fk) == "[<flat index 1>]"
    assert dk == DictKey("a") and sk == SequenceKey(0) and gk == GetAttrKey("f") and fk == FlattenedIndexKey(1)


def test_ad_checkpoint_policies_and_remat() -> None:
    """Verify ad_checkpoint policies, checkpoint_name graph tagging, and remat wrapping."""
    assert ad_checkpoint.everything_saveable("x") is True
    assert ad_checkpoint.nothing_saveable("x") is False
    assert ad_checkpoint.checkpoint_dots("dot_general") is True
    assert ad_checkpoint.checkpoint_dots("add") is False
    assert ad_checkpoint.checkpoint_dots_with_no_batch_dims("matmul", batch_dims=0) is True
    assert ad_checkpoint.checkpoint_dots_with_no_batch_dims("matmul", batch_dims=(0,)) is False

    only_h1 = ad_checkpoint.save_only_these_names("h1")
    assert only_h1("h1") is True
    assert only_h1("h2") is False

    except_h2 = ad_checkpoint.save_any_names_but_these("h2")
    assert except_h2("h1") is True
    assert except_h2("h2") is False

    _ = ad_checkpoint.get_saved_checkpoint_names()

    @zero_jax.checkpoint(policy=only_h1)
    def forward_block(x: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
        """Compute a two-stage checkpointed block with named intermediates.

        Args:
            x: Input vector.
            w: Weight vector.

        Returns:
            jnp.ndarray: Scalar loss output.
        """
        h1 = ad_checkpoint.checkpoint_name(x * w, "h1")
        h2 = ad_checkpoint.checkpoint_name(h1 + x, "h2")
        return jnp.sum(h2 * h2)

    x_in = jnp.array([1.0, 2.0])
    w_in = jnp.array([3.0, 4.0])
    loss_val = forward_block(x_in, w_in)
    saved_names = ad_checkpoint.get_saved_checkpoint_names()
    assert saved_names == ["h1"]
    _assert_trees_all_close(loss_val, jnp.array(116.0))

    # Trace & differentiate through checkpoint_name
    jit_block = zero_jax.jit(zero_jax.checkpoint(forward_block, policy="dots_saveable"))
    _assert_trees_all_close(jit_block(x_in, w_in), jnp.array(116.0))

    grad_w = zero_jax.grad(forward_block, argnums=1)(x_in, w_in)
    _assert_trees_all_close(grad_w, jnp.array([8.0, 40.0]))
    _ = ad_checkpoint.get_saved_checkpoint_names()

    # Direct decorator usage (@zero_jax.remat)
    @zero_jax.remat
    def simple_fn(v: jnp.ndarray) -> jnp.ndarray:
        """Compute sum of tagged doubled input under default remat policy.

        Args:
            v: Input array.

        Returns:
            jnp.ndarray: Summed scalar output.
        """
        tagged = ad_checkpoint.checkpoint_name(v * 2.0, "doubled")
        return jnp.sum(tagged)

    assert simple_fn(jnp.array([1.0, 2.0])).item() == 6.0
    assert ad_checkpoint.get_saved_checkpoint_names() == ["doubled"]

    # Non-ndarray leaf and constant ndarray leaf inside traced checkpoint_name
    @zero_jax.jit
    def traced_with_meta(v: jnp.ndarray) -> jnp.ndarray:
        """Tag a PyTree containing a traced ndarray, a constant ndarray, and a static integer leaf.

        Args:
            v: Input array.

        Returns:
            jnp.ndarray: Output array.
        """
        const_leaf = jnp.array([0.0, 0.0])
        tagged_tree: dict[str, PyTree] = ad_checkpoint.checkpoint_name({"arr": v, "const": const_leaf, "meta": 1}, "mixed")
        arr_t = tagged_tree["arr"]
        const_t = tagged_tree["const"]
        assert isinstance(arr_t, jnp.ndarray) and isinstance(const_t, jnp.ndarray)
        return arr_t + const_t + 1.0

    _assert_trees_all_close(traced_with_meta(jnp.array([1.0, 2.0])), jnp.array([2.0, 3.0]))
    _ = ad_checkpoint.get_saved_checkpoint_names()

    remat_linear = zero_jax.checkpoint(
        lambda x_mat: jnp.dot(x_mat, jnp.eye(2)),
        prevent_cse=True,
        policy=ad_checkpoint.checkpoint_dots,
    )
    out_remat = remat_linear(jnp.ones((2, 2)))
    assert out_remat.shape == (2, 2)


def test_pytree_scan_vmap_jit_grad_and_state_training(tmp_path: Path) -> None:
    """Verify PyTree scan, vmap collectives, JIT trace hooks, and stateful training/serialization over zero-jax.

    Args:
        tmp_path: Temporary directory path fixture.
    """

    # 1. PyTree lax.scan with tuple carry (c, h), dict xs, reverse=True, and unroll=2
    def lstm_like_step(
        carry: tuple[jnp.ndarray, jnp.ndarray],
        x_step: dict[str, jnp.ndarray],
    ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], dict[str, jnp.ndarray]]:
        """Update ``(c, h)`` tuple carry from dictionary input ``x_step``.

        Args:
            carry: Tuple ``(c, h)`` of state vectors.
            x_step: Step dictionary containing ``"inp"``.

        Returns:
            tuple[tuple[jnp.ndarray, jnp.ndarray], dict[str, jnp.ndarray]]: Updated carry and step output.
        """
        c, h = carry
        new_c = c + x_step["inp"]
        new_h = h + new_c
        return (new_c, new_h), {"out": new_h}

    init_carry = (jnp.zeros((2,)), jnp.zeros((2,)))
    xs_tree = {"inp": jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])}
    final_carry, ys_out = lax.scan(lstm_like_step, init_carry, xs_tree, reverse=False, unroll=2)
    _assert_trees_all_close(final_carry[0], jnp.array([9.0, 12.0]))
    _assert_trees_all_close(ys_out["out"], jnp.array([[1.0, 2.0], [5.0, 8.0], [14.0, 20.0]]))

    rev_carry, rev_ys = lax.scan(lstm_like_step, init_carry, xs_tree, reverse=True, unroll=1)
    _assert_trees_all_close(rev_carry[0], jnp.array([9.0, 12.0]))
    assert rev_ys["out"].shape == (3, 2)

    # 2. JIT trace hooks and _JitWrapped notification
    traced_events: list[PyTree] = []
    _JitWrapped.clear_trace_hooks()
    _JitWrapped.register_trace_hook(lambda fn, key: traced_events.append((fn.__name__, key)))

    # 3. Structured PyTree in_axes / out_axes (including missing key fallback) and collective axis_name in vmap
    state_in = {"scale": jnp.array([2.0, 3.0]), "bias": jnp.array(1.0)}
    axes_spec = {"scale": 0, "bias": None}
    vmapped_affine = zero_jax.vmap(
        lambda st, x: {"y": st["scale"] * x + st["bias"], "shared": st["bias"]},
        in_axes=(axes_spec, 0),
        out_axes={"y": 0, "shared": None},
    )
    v_res = vmapped_affine(state_in, jnp.array([10.0, 20.0]))
    _assert_trees_all_close(v_res["y"], jnp.array([21.0, 61.0]))
    _assert_trees_all_close(v_res["shared"], jnp.array(1.0))

    assert _resolve_leaf_axes(_StateMapping({"a": 1, "b": 2}), _StateMapping({"a": None})) == [None, 0]

    # Collective ops (psum, pmean, all_gather) inside vmap with axis_name
    def collective_step(v: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute psum, pmean, and all_gather across mapped axis ``"batch"``.

        Args:
            v: Per-replica scalar or vector.

        Returns:
            tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]: Sum, mean, and gathered array.
        """
        return (
            lax.psum(v, axis_name="batch"),
            lax.pmean(v, axis_name="batch"),
            lax.all_gather(v, axis_name="batch"),
        )

    c_sum, c_mean, c_gather = zero_jax.vmap(collective_step, axis_name="batch")(jnp.array([2.0, 4.0, 6.0]))
    _assert_trees_all_close(c_sum, jnp.array([12.0, 12.0, 12.0]))
    _assert_trees_all_close(c_mean, jnp.array([4.0, 4.0, 4.0]))
    _assert_trees_all_close(c_gather, jnp.array([[2.0, 4.0, 6.0]] * 3))

    # Also test vmap with axis_name when no collectives are called inside fun
    no_coll = zero_jax.vmap(lambda v: v * 2.0, axis_name="batch", out_axes=1)(jnp.array([[1.0, 2.0], [3.0, 4.0]]))
    assert no_coll.shape == (2, 2)

    # Traced 2D x 1D jnp.dot shape propagation branch
    traced_mv = zero_jax.jit(lambda m, v: jnp.dot(m, v))(jnp.ones((2, 3)), jnp.ones((3,)))
    assert traced_mv.shape == (2,)

    # 4. Self-contained _StateMapping + _ParamBox + JIT + value_and_grad training loop & JSON checkpoint round-trip
    samples = [
        {"x": jnp.array([[1.0, 0.0], [0.0, 1.0]]), "y": jnp.array([[2.0], [3.0]])},
        {"x": jnp.array([[1.0, 1.0], [2.0, 0.0]]), "y": jnp.array([[5.0], [4.0]])},
    ]
    state = _StateMapping(
        {
            "kernel": _ParamBox(jnp.array([[0.5], [-0.25]]), {"role": "weights"}),
            "bias": _ParamBox(jnp.array([0.1]), {"role": "bias"}),
        }
    )

    @zero_jax.jit
    def forward_loss(
        st: _StateMapping,
        x_batch: jnp.ndarray,
        y_batch: jnp.ndarray,
    ) -> jnp.ndarray:
        """Evaluate JIT-compiled mean squared error for state ``st``.

        Args:
            st: Parameter state mapping.
            x_batch: Input feature matrix.
            y_batch: Target output matrix.

        Returns:
            jnp.ndarray: Scalar MSE loss.
        """
        k_box = st["kernel"]
        b_box = st["bias"]
        assert isinstance(k_box, _VariableBox) and isinstance(b_box, _VariableBox)
        assert isinstance(k_box.value, jnp.ndarray) and isinstance(b_box.value, jnp.ndarray)
        preds = jnp.dot(x_batch, k_box.value) + b_box.value
        diff = preds.astype("float32") - y_batch
        return jnp.mean(diff * diff)

    def loss_fn(
        st: _StateMapping,
        x_batch: jnp.ndarray,
        y_batch: jnp.ndarray,
    ) -> jnp.ndarray:
        """Evaluate differentiable MSE loss for state ``st``.

        Args:
            st: Parameter state mapping.
            x_batch: Input feature matrix.
            y_batch: Target output matrix.

        Returns:
            jnp.ndarray: Scalar MSE loss.
        """
        k_box = st["kernel"]
        b_box = st["bias"]
        assert isinstance(k_box, _VariableBox) and isinstance(b_box, _VariableBox)
        assert isinstance(k_box.value, jnp.ndarray) and isinstance(b_box.value, jnp.ndarray)
        preds = jnp.dot(x_batch, k_box.value) + b_box.value
        diff = preds.astype("float32") - y_batch
        return jnp.mean(diff * diff)

    lr = 0.05
    losses: list[float] = []
    for batch in samples:
        jit_loss = forward_loss(state, batch["x"], batch["y"])
        loss_val, grads = zero_jax.value_and_grad(loss_fn)(state, batch["x"], batch["y"])
        _assert_trees_all_close(jit_loss, loss_val)
        assert isinstance(grads, _StateMapping)
        g_k = grads["kernel"]
        assert isinstance(g_k, _VariableBox) and g_k.get_metadata("role") == "weights"
        next_state = tree_map(lambda p, g: p - lr * g, state, grads)
        assert isinstance(next_state, _StateMapping)
        state = next_state
        losses.append(float(loss_val.item().real))

    assert len(losses) == 2
    assert len(traced_events) >= 1
    _JitWrapped.clear_trace_hooks()

    ckpt_file = tmp_path / "state_ckpt.json"
    st_k = state["kernel"]
    st_b = state["bias"]
    assert isinstance(st_k, _VariableBox) and isinstance(st_b, _VariableBox)
    assert isinstance(st_k.value, jnp.ndarray) and isinstance(st_b.value, jnp.ndarray)
    ckpt_payload = {
        "kernel": st_k.value.tolist(),
        "bias": st_b.value.tolist(),
    }
    ckpt_file.write_text(json.dumps(ckpt_payload), encoding="utf-8")
    restored = json.loads(ckpt_file.read_text(encoding="utf-8"))
    _assert_trees_all_close(jnp.asarray(restored["kernel"]), st_k.value)


def test_sharding_and_host_device_count_hooks() -> None:
    """Verify set_host_device_count, sharding properties, and device_put PyTree sharding propagation."""
    with zero_jax.set_host_device_count(4):
        assert zero_jax.device_count() == 4
        assert zero_jax.local_device_count() == 4
        devs = zero_jax.devices("cpu")
        local_devs = zero_jax.local_devices("cpu")
        assert len(devs) == 4 and len(local_devs) == 4
        assert devs[0] == zero_jax.Device("cpu", 0)
        assert hash(devs[0]) == hash(zero_jax.Device("cpu", 0))
        assert repr(devs[1]) == "cpu:1"

    assert zero_jax.device_count() == 1

    # Sharding canonical properties (.mesh, .spec, .devices, .axes)
    base_sharding = Sharding(devices=("cpu:0", "cpu:1"))
    assert base_sharding.devices == ("cpu:0", "cpu:1")
    assert base_sharding.mesh is None
    assert base_sharding.spec is None

    mesh = Mesh(devices=("cpu:0", "cpu:1"), axis_names=("data",))
    pspec = PartitionSpec("data", None)
    named = NamedSharding(mesh, pspec)
    assert mesh.mesh is mesh
    assert pspec.spec is pspec
    assert pspec.axes == ("data", None)
    assert named.mesh is mesh
    assert named.spec is pspec
    assert named.devices == ("cpu:0", "cpu:1")

    pos_sharding = PositionalSharding(("cpu:0", "cpu:1"))
    single_sharding = SingleDeviceSharding("cpu:0")
    assert pos_sharding.devices == ("cpu:0", "cpu:1")
    assert single_sharding.devices == ("cpu:0",)

    # Default sharding on ndarray and device_put with Sharding / device string
    raw_arr = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    assert isinstance(raw_arr.sharding, SingleDeviceSharding)
    assert zero_jax.device_put(raw_arr, None) is raw_arr
    single_put = zero_jax.device_put(raw_arr, "cpu:0")
    assert isinstance(single_put.sharding, SingleDeviceSharding)

    sharded_tree = zero_jax.device_put({"a": raw_arr, "meta": "static"}, named)
    sharded_a = sharded_tree["a"]
    assert isinstance(sharded_a, jnp.ndarray)
    assert sharded_a.sharding is named
    assert sharded_a.sharding.devices == ("cpu:0", "cpu:1")


def test_internal_helpers_coverage() -> None:
    """Exercise remaining edge branches in special, linalg, _resolve_leaf_axes, and _reduce_grad_to_shape."""
    # _reduce_grad_to_shape singleton axis summation
    raw_g = jnp.ones((2, 3, 4))
    reduced_g = _reduce_grad_to_shape(raw_g, (1, 4))
    assert reduced_g.shape == (1, 4)

    # _resolve_leaf_axes tuple and fallback branches
    assert _resolve_leaf_axes((1, 2), (0, None)) == [0, None]
    assert _resolve_leaf_axes({"a": 1, "b": 2}, "invalid_spec") == [0, 0]

    # 1D dot VJP branch
    grad_1d = zero_jax.grad(lambda v: jnp.dot(v, v))(jnp.array([2.0, 3.0]))
    _assert_trees_all_close(grad_1d, jnp.array([4.0, 6.0]))

    # Exercise plain flatten registered by register_dataclass
    @dataclasses.dataclass
    class _RegBox:
        """Simple registered dataclass container."""

        val: int

    register_dataclass(_RegBox, data_fields=["val"], meta_fields=[])
    from zero_jax.tree_util.pytree import _pytree_registry

    assert _pytree_registry[_RegBox][0](_RegBox(val=7))[0] == [7]

    arr_in = jnp.array([1.0, 2.0], dtype=jnp.float32)
    assert jnp.astype(arr_in, jnp.float64).dtype == jnp.float64
    assert jnp.astype(arr_in, "bfloat16").shape == (2,)
    assert jnp.astype(arr_in, "int4").shape == (2,)
    assert ad_checkpoint.checkpoint_name(arr_in, "h").shape == (2,)

    assert abs(float(zero_jax.scipy.special.polygamma(0, 1.0).item().real) - (-0.57721566)) < 1e-4
    assert float(zero_jax.scipy.special.betainc(1.0, 1.0, 0.0).item().real) == 0.0
    assert float(zero_jax.scipy.special.betainc(1.0, 1.0, 1.0).item().real) == 1.0
    assert float(zero_jax.scipy.special.erfinv(-1.0).item().real) == float("-inf")
    assert float(zero_jax.scipy.special.erfinv(1.0).item().real) == float("inf")
    assert jnp.linalg.cross(jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0])).shape == (3,)
    assert zero_jax.scipy.linalg.lu(jnp.zeros((2, 2)))[0].shape == (2, 2)
