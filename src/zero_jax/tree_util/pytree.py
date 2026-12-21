"""PyTree manipulation utilities."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Protocol, TypeGuard, TypeVar, runtime_checkable

from ml_switcheroo_types import BOOL_ALL_MONOID, BOOL_ANY_MONOID, Eq, HashableWitness, Pretty
from ml_switcheroo_types.pytree import (
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    PyTreeNodeTypeclass,
    TreeDef,
)

from zero_jax._types import (
    ComparableProtocol,
    CustomStateMappingProtocol,
    CustomVariableProtocol,
    FieldMappableDataclassProtocol,
    MappableDataclassProtocol,
    P,
    PyTree,
    R,
    RecordProtocol,
    TupleMappableDataclassProtocol,
    as_variadic_callable,
    invoke_pytree_callable,
)

_NodeT = TypeVar("_NodeT", bound=ComparableProtocol)
_AuxT = TypeVar("_AuxT")
_PreservedTreeT = TypeVar("_PreservedTreeT", bound=PyTree)


def _narrow_preserved_tree(mapped: PyTree, orig: _PreservedTreeT) -> TypeGuard[_PreservedTreeT]:
    """Verify root nullity parity and narrow ``mapped`` back to ``orig``'s static PyTree type.

    Args:
        mapped: Reconstructed PyTree after structure-preserving leaf mapping.
        orig: Original PyTree input.

    Returns:
        TypeGuard[_PreservedTreeT]: ``True`` when root nullity matches ``orig``.
    """
    return (orig is None) == (mapped is None)


def _tree_map_preserving(f: Callable[P, R], tree: _PreservedTreeT) -> _PreservedTreeT:
    """Map ``f`` over the leaves of ``tree`` while preserving ``tree``'s static PyTree type.

    Args:
        f: Leaf-to-leaf mapping function preserving leaf kind.
        tree: Input PyTree.

    Returns:
        _PreservedTreeT: Reconstructed PyTree matching ``tree``'s static type.

    Raises:
        TypeError: If custom PyTree unflattening violated root nullity parity.
    """
    mapped = tree_map(f, tree)
    if not _narrow_preserved_tree(mapped, tree):
        raise TypeError("Structure-preserving tree_map violated root nullity invariant.")
    return mapped


class DictKey:
    """Key path entry representing a dictionary lookup key."""

    def __init__(self, key: PyTree) -> None:
        """Initialize ``DictKey``.

        Args:
            key: Dictionary key value.
        """
        self.key = key

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Check equality with another key entry.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if both are ``DictKey`` with equal keys.
        """
        return isinstance(other, DictKey) and bool(self.key == other.key)

    def __hash__(self) -> int:
        """Return hash of the ``DictKey``.

        Returns:
            int: Hash value.
        """
        return hash(("DictKey", self.key))

    def __repr__(self) -> str:
        """Return string representation in JAX key path format.

        Returns:
            str: Formatted key string.
        """
        return f"[{self.key!r}]"


class SequenceKey:
    """Key path entry representing an integer index in a tuple or list."""

    def __init__(self, idx: PyTree) -> None:
        """Initialize ``SequenceKey``.

        Args:
            idx: Integer sequence index.
        """
        self.idx = idx

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Check equality with another key entry.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if both are ``SequenceKey`` with equal indices.
        """
        return isinstance(other, SequenceKey) and bool(self.idx == other.idx)

    def __hash__(self) -> int:
        """Return hash of the ``SequenceKey``.

        Returns:
            int: Hash value.
        """
        return hash(("SequenceKey", self.idx))

    def __repr__(self) -> str:
        """Return string representation in JAX key path format.

        Returns:
            str: Formatted index string.
        """
        return f"[{self.idx!r}]"


class GetAttrKey:
    """Key path entry representing an attribute access on a dataclass or custom node."""

    def __init__(self, name: PyTree) -> None:
        """Initialize ``GetAttrKey``.

        Args:
            name: Attribute name string.
        """
        self.name = name
        self.key = name

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Check equality with another key entry.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if both are ``GetAttrKey`` with equal attribute names.
        """
        return isinstance(other, GetAttrKey) and bool(self.name == other.name)

    def __hash__(self) -> int:
        """Return hash of the ``GetAttrKey``.

        Returns:
            int: Hash value.
        """
        return hash(("GetAttrKey", self.name))

    def __repr__(self) -> str:
        """Return string representation in JAX key path format.

        Returns:
            str: Formatted attribute string.
        """
        return f".{self.name}"


class FlattenedIndexKey:
    """Key path entry representing a flattened index in a custom PyTree node."""

    def __init__(self, key: PyTree) -> None:
        """Initialize ``FlattenedIndexKey``.

        Args:
            key: Flattened index integer.
        """
        self.key = key

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Check equality with another key entry.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if both are ``FlattenedIndexKey`` with equal keys.
        """
        return isinstance(other, FlattenedIndexKey) and bool(self.key == other.key)

    def __hash__(self) -> int:
        """Return hash of the ``FlattenedIndexKey``.

        Returns:
            int: Hash value.
        """
        return hash(("FlattenedIndexKey", self.key))

    def __repr__(self) -> str:
        """Return string representation in JAX key path format.

        Returns:
            str: Formatted index string.
        """
        return f"[<flat index {self.key!r}>]"


@runtime_checkable
class _HasFieldsProtocol(ComparableProtocol, Protocol):
    """Protocol for ``namedtuple`` instances exposing ``_fields``."""

    _fields: tuple[str, ...]


@runtime_checkable
class _MakeTupleClassProtocol(ComparableProtocol, Protocol):
    """Method-only protocol for ``namedtuple`` classes exposing ``_make``."""

    @classmethod
    def _make(cls, iterable: Iterable[PyTree]) -> PyTree:
        """Construct a ``namedtuple`` instance from an iterable of field values.

        Args:
            iterable: Field values in declaration order.

        Returns:
            PyTree: Constructed ``namedtuple`` instance.
        """
        ...


_FlattenSelf = TypeVar("_FlattenSelf", bound="_TreeFlattenProtocol")
_KeyedFlattenSelf = TypeVar("_KeyedFlattenSelf", bound="_TreeFlattenWithKeysProtocol")


@runtime_checkable
class _TreeFlattenProtocol(ComparableProtocol, Protocol):
    """Protocol for classes implementing ``tree_flatten`` and ``tree_unflatten``."""

    def tree_flatten(self) -> tuple[Iterable[PyTree], PyTree]:
        """Flatten instance into child values and auxiliary metadata.

        Returns:
            tuple[Iterable[PyTree], PyTree]: Children and auxiliary data.
        """
        ...

    @classmethod
    def tree_unflatten(cls: type[_FlattenSelf], aux: PyTree, children: Sequence[PyTree]) -> _FlattenSelf:
        """Reconstruct instance from auxiliary metadata and flattened children.

        Args:
            aux: Auxiliary metadata.
            children: Reconstructed child values.

        Returns:
            _FlattenSelf: Reconstructed instance.
        """
        ...


@runtime_checkable
class _TreeFlattenWithKeysProtocol(ComparableProtocol, Protocol):
    """Protocol for classes implementing ``tree_flatten_with_keys`` and ``tree_unflatten``."""

    def tree_flatten_with_keys(self) -> tuple[Iterable[PyTree], PyTree]:
        """Flatten instance into keyed child pairs and auxiliary metadata.

        Returns:
            tuple[Iterable[PyTree], PyTree]: Keyed children and auxiliary data.
        """
        ...

    @classmethod
    def tree_unflatten(cls: type[_KeyedFlattenSelf], aux: PyTree, children: Sequence[PyTree]) -> _KeyedFlattenSelf:
        """Reconstruct instance from auxiliary metadata and flattened children.

        Args:
            aux: Auxiliary metadata.
            children: Reconstructed child values.

        Returns:
            _KeyedFlattenSelf: Reconstructed instance.
        """
        ...


@runtime_checkable
class _ConstructibleStateMappingProtocol(CustomStateMappingProtocol, Protocol):
    """Protocol for custom state mappings constructible from ``Mapping[str, PyTree]``."""

    def __init__(self, mapping: Mapping[str, PyTree]) -> None:
        """Initialize custom state mapping from a dictionary.

        Args:
            mapping: Key-value dictionary.
        """
        ...


class FlattenFunc(Protocol):
    """Protocol for PyTree flattening callables ``node -> (children_iterable, aux_data)``."""

    def __call__(self, node: PyTree, /) -> tuple[Iterable[PyTree], PyTree]:
        """Flatten ``node`` into an iterable of child subtrees and auxiliary metadata.

        Args:
            node: Custom PyTree node instance.

        Returns:
            tuple[Iterable[PyTree], PyTree]: ``(children, aux_data)``.
        """
        ...


class UnflattenFunc(Protocol):
    """Protocol for PyTree unflattening callables ``(aux_data, children_list) -> node``."""

    def __call__(self, aux: PyTree, children: list[PyTree], /) -> PyTree:
        """Reconstruct a custom PyTree node from auxiliary metadata and child subtrees.

        Args:
            aux: Auxiliary metadata.
            children: List of reconstructed child subtrees.

        Returns:
            PyTree: Reconstructed node.
        """
        ...


_pytree_registry: dict[type | None, tuple[FlattenFunc, UnflattenFunc]] = {}
_pytree_with_keys_registry: dict[type | None, tuple[FlattenFunc, UnflattenFunc]] = {}


def _is_namedtuple_instance(x: PyTree) -> bool:
    """Check whether ``x`` is a ``namedtuple`` instance.

    Args:
        x: Candidate object.

    Returns:
        bool: ``True`` if ``x`` is a tuple subclass defining ``_fields``.
    """
    return isinstance(x, tuple) and type(x) is not tuple and isinstance(x, _HasFieldsProtocol)


def _extract_key_child_pairs(pairs: Iterable[PyTree]) -> list[tuple[PyTree, PyTree]]:
    """Normalize an iterable of keyed or plain children into ``(key, child)`` pairs.

    Args:
        pairs: Iterable of ``(key, child)`` tuples or plain child values.

    Returns:
        list[tuple[PyTree, PyTree]]: Normalized ``(key, child)`` pairs.
    """
    normalized: list[tuple[PyTree, PyTree]] = []
    for idx, item in enumerate(pairs):
        if isinstance(item, tuple) and len(item) == 2:
            normalized.append((item[0], item[1]))
        else:
            normalized.append((FlattenedIndexKey(idx), item))
    return normalized


@typing.overload
def register_pytree_node(
    nodetype: type[_NodeT],
    flatten_func: Callable[[_NodeT], tuple[Iterable[PyTree], _AuxT]],
    unflatten_func: Callable[[_AuxT, list[PyTree]], _NodeT],
) -> None:
    """Register a strongly typed custom container class with the PyTree registry.

    Args:
        nodetype: Python class to register.
        flatten_func: Function mapping ``node -> (children_iterable, aux_data)``.
        unflatten_func: Function mapping ``(aux_data, children_list) -> node``.
    """


@typing.overload
def register_pytree_node(
    nodetype: None,
    flatten_func: None,
    unflatten_func: None,
) -> None:
    """Accept ``None`` placeholder arguments for defensive registry tests.

    Args:
        nodetype: ``None`` placeholder.
        flatten_func: ``None`` placeholder.
        unflatten_func: ``None`` placeholder.
    """


def register_pytree_node(
    nodetype: type[_NodeT] | None,
    flatten_func: Callable[[_NodeT], tuple[Iterable[PyTree], _AuxT]] | None,
    unflatten_func: Callable[[_AuxT, list[PyTree]], _NodeT] | None,
) -> None:
    """Register a custom container type with the PyTree registry.

    Args:
        nodetype: Python type to register as an internal PyTree node.
        flatten_func: Function mapping ``node -> (children_iterable, aux_data)``.
        unflatten_func: Function mapping ``(aux_data, children_list) -> node``.
    """
    if nodetype is None or flatten_func is None or unflatten_func is None:
        return

    def _wrapped_flatten(node: PyTree) -> tuple[Iterable[PyTree], PyTree]:
        """Invoke typed ``flatten_func`` on ``node``.

        Args:
            node: Custom PyTree node instance.

        Returns:
            tuple[Iterable[PyTree], PyTree]: Flattened children and auxiliary data.
        """
        children, aux = invoke_pytree_callable(flatten_func, (node,))
        return children, aux

    def _wrapped_unflatten(aux: PyTree, children: list[PyTree]) -> PyTree:
        """Invoke typed ``unflatten_func`` on ``(aux, children)``.

        Args:
            aux: Auxiliary metadata.
            children: Reconstructed child values.

        Returns:
            PyTree: Reconstructed node instance.
        """
        return invoke_pytree_callable(unflatten_func, (aux, children))

    _pytree_with_keys_registry.pop(nodetype, None)
    _pytree_registry[nodetype] = (_wrapped_flatten, _wrapped_unflatten)


def register_pytree_node_class(cls: type[_NodeT]) -> type[_NodeT]:
    """Register a class that defines ``tree_flatten`` and ``tree_unflatten`` methods.

    Args:
        cls: Class to register.

    Returns:
        type[_NodeT]: The registered class ``cls``.
    """
    raw_cls: type = cls
    if issubclass(raw_cls, _TreeFlattenProtocol):
        target_cls: type[_TreeFlattenProtocol] = raw_cls
        register_pytree_node(
            target_cls,
            lambda obj: obj.tree_flatten(),
            lambda aux, children: target_cls.tree_unflatten(aux, children),
        )
    return cls


@typing.overload
def register_pytree_with_keys(
    nodetype: type[_NodeT],
    flatten_with_keys: Callable[[_NodeT], tuple[Iterable[PyTree], _AuxT]],
    unflatten_func: Callable[[_AuxT, list[PyTree]], _NodeT],
    flatten_func: Callable[[_NodeT], tuple[Iterable[PyTree], _AuxT]] | None = None,
) -> None:
    """Register a strongly typed custom container class with key-aware PyTree flattening.

    Args:
        nodetype: Python type to register.
        flatten_with_keys: Function mapping ``node -> (key_child_pairs, aux_data)``.
        unflatten_func: Function mapping ``(aux_data, children) -> node``.
        flatten_func: Optional plain flatten function ``node -> (children, aux_data)``.
    """


@typing.overload
def register_pytree_with_keys(
    nodetype: None,
    flatten_with_keys: None,
    unflatten_func: None,
    flatten_func: None = None,
) -> None:
    """Accept ``None`` placeholder arguments for defensive registry tests.

    Args:
        nodetype: ``None`` placeholder.
        flatten_with_keys: ``None`` placeholder.
        unflatten_func: ``None`` placeholder.
        flatten_func: Optional ``None`` placeholder.
    """


def register_pytree_with_keys(
    nodetype: type[_NodeT] | None,
    flatten_with_keys: Callable[[_NodeT], tuple[Iterable[PyTree], _AuxT]] | None,
    unflatten_func: Callable[[_AuxT, list[PyTree]], _NodeT] | None,
    flatten_func: Callable[[_NodeT], tuple[Iterable[PyTree], _AuxT]] | None = None,
) -> None:
    """Register a custom container type with key-aware flattening in the PyTree registry.

    Args:
        nodetype: Python type to register.
        flatten_with_keys: Function mapping ``node -> (key_child_pairs, aux_data)``.
        unflatten_func: Function mapping ``(aux_data, children) -> node``.
        flatten_func: Optional plain flatten function ``node -> (children, aux_data)``.
    """
    if nodetype is None or flatten_with_keys is None or unflatten_func is None:
        return

    def _wrapped_flatten_with_keys(node: PyTree) -> tuple[Iterable[PyTree], PyTree]:
        """Invoke typed ``flatten_with_keys`` on ``node``.

        Args:
            node: Custom PyTree node instance.

        Returns:
            tuple[Iterable[PyTree], PyTree]: Keyed children and auxiliary data.
        """
        pairs, aux = invoke_pytree_callable(flatten_with_keys, (node,))
        return pairs, aux

    def _wrapped_unflatten(aux: PyTree, children: list[PyTree]) -> PyTree:
        """Invoke typed ``unflatten_func`` on ``(aux, children)``.

        Args:
            aux: Auxiliary metadata.
            children: Reconstructed child values.

        Returns:
            PyTree: Reconstructed node instance.
        """
        return invoke_pytree_callable(unflatten_func, (aux, children))

    if flatten_func is None:

        def _plain_flatten(obj: PyTree) -> tuple[list[PyTree], PyTree]:
            """Extract children from key-child pairs or plain children.

            Args:
                obj: Custom PyTree node instance.

            Returns:
                tuple[list[PyTree], PyTree]: ``(children, aux)``.
            """
            pairs, aux = _wrapped_flatten_with_keys(obj)
            return [child for _, child in _extract_key_child_pairs(pairs)], aux

        resolved_flatten: FlattenFunc = _plain_flatten
    else:
        explicit_flatten = flatten_func

        def _wrapped_explicit_flatten(obj: PyTree) -> tuple[Iterable[PyTree], PyTree]:
            """Invoke explicit ``flatten_func`` on ``obj``.

            Args:
                obj: Custom PyTree node instance.

            Returns:
                tuple[Iterable[PyTree], PyTree]: ``(children, aux)``.
            """
            children, aux = invoke_pytree_callable(explicit_flatten, (obj,))
            return children, aux

        resolved_flatten = _wrapped_explicit_flatten

    _pytree_registry[nodetype] = (resolved_flatten, _wrapped_unflatten)
    _pytree_with_keys_registry[nodetype] = (_wrapped_flatten_with_keys, _wrapped_unflatten)


def register_pytree_with_keys_class(cls: type[_NodeT]) -> type[_NodeT]:
    """Register a class that defines ``tree_flatten_with_keys`` (or ``tree_flatten``) and ``tree_unflatten``.

    Args:
        cls: Class to register.

    Returns:
        type[_NodeT]: The registered class ``cls``.
    """
    raw_cls: type = cls
    if issubclass(raw_cls, _TreeFlattenWithKeysProtocol):
        target_cls: type[_TreeFlattenWithKeysProtocol] = raw_cls
        register_pytree_with_keys(
            target_cls,
            lambda obj: obj.tree_flatten_with_keys(),
            lambda aux, children: target_cls.tree_unflatten(aux, children),
        )
        return cls
    return register_pytree_node_class(cls)


class PyTreeDef:
    """Represents the structural definition of a PyTree.

    Attributes:
        node_type: The container type of the node (or ``type(None)`` for a leaf).
        children_defs: Structural definitions of the child nodes.
        metadata: Auxiliary metadata required to reconstruct the node.
    """

    def __init__(self, node_type: type, children_defs: list[PyTreeDef], metadata: PyTree = None) -> None:
        """Initialize a ``PyTreeDef``.

        Args:
            node_type: Container type of the node.
            children_defs: List of child ``PyTreeDef`` definitions.
            metadata: Auxiliary node metadata.
        """
        self.node_type = node_type
        self.children_defs = children_defs
        self.metadata = metadata

    @property
    def num_leaves(self) -> int:
        """Return the number of leaves in the PyTree structure.

        Returns:
            int: Total number of leaf nodes.
        """
        if not self.children_defs:
            is_empty_container = (
                self.node_type in (tuple, list, dict)
                or self.node_type in _pytree_registry
                or issubclass(
                    self.node_type,
                    (
                        tuple,
                        MappableDataclassProtocol,
                        CustomStateMappingProtocol,
                        _TreeFlattenWithKeysProtocol,
                    ),
                )
            )
            return 0 if is_empty_container else 1
        return sum(c.num_leaves for c in self.children_defs)

    @property
    def num_nodes(self) -> int:
        """Return the total number of internal and leaf nodes in the PyTree structure.

        Returns:
            int: Total node count.
        """
        return 1 + sum(c.num_nodes for c in self.children_defs)

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Compare two ``PyTreeDef`` instances for structural equality.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if structurally equal.
        """
        if not isinstance(other, PyTreeDef):
            return False
        return self.node_type == other.node_type and bool(self.metadata == other.metadata) and self.children_defs == other.children_defs

    def __hash__(self) -> int:
        """Compute structural hash of this ``PyTreeDef``.

        Returns:
            int: Structural hash integer.
        """
        meta_hash = hash(tuple(self.metadata)) if isinstance(self.metadata, list) else hash(repr(self.metadata))
        return hash((self.node_type, tuple(self.children_defs), meta_hash))

    def __repr__(self) -> str:
        """Return deterministic human-readable representation of this ``PyTreeDef``.

        Returns:
            str: String representation of the PyTree structure.
        """
        return f"PyTreeDef({self.node_type.__name__}, children={len(self.children_defs)}, leaves={self.num_leaves})"


_PYTREE_DEF_EQ: Eq[PyTreeDef] = Eq(eq=lambda lhs, rhs: lhs == rhs)
_PYTREE_DEF_HASH: HashableWitness[PyTreeDef] = HashableWitness(eq_witness=_PYTREE_DEF_EQ, hash_value=hash)
_PYTREE_DEF_PRETTY: Pretty[PyTreeDef] = Pretty(render=repr)


def _extract_mappable_dataclass_entries(
    tree: MappableDataclassProtocol,
) -> tuple[tuple[str, ...], tuple[PyTree, ...]]:
    """Extract ordered ``(field_names, field_values)`` from a ``MappableDataclassProtocol`` node.

    Args:
        tree: Mappable dataclass instance satisfying ``FieldMappableDataclassProtocol``
            or ``TupleMappableDataclassProtocol``.

    Returns:
        tuple[tuple[str, ...], tuple[PyTree, ...]]: ``(field_names, field_values)`` in declaration order.
    """
    if isinstance(tree, FieldMappableDataclassProtocol):
        return tuple(tree.chex_mappable_fields()), tuple(tree.chex_field_values())
    raw_values, raw_fields = tree.to_tuple()
    return tuple(raw_fields), tuple(raw_values)


def _flatten_with_path_recursive(
    tree: PyTree,
    prefix: tuple[PyTree, ...],
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> tuple[list[tuple[tuple[PyTree, ...], PyTree]], PyTreeDef]:
    """Recursively flatten a PyTree while recording exact key paths to each leaf.

    Args:
        tree: Subtree to flatten.
        prefix: Accumulated key path tuple.
        is_leaf: Optional leaf predicate.

    Returns:
        tuple[list[tuple[tuple[PyTree, ...], PyTree]], PyTreeDef]: Path-leaf pairs and ``PyTreeDef``.
    """
    if is_leaf is not None and is_leaf(tree):
        return [(prefix, tree)], PyTreeDef(type(None), [])

    node_type = type(tree)
    if node_type in _pytree_with_keys_registry:
        flatten_with_keys, _ = _pytree_with_keys_registry[node_type]
        key_children, aux = flatten_with_keys(tree)
        path_leaves: list[tuple[tuple[PyTree, ...], PyTree]] = []
        children_defs: list[PyTreeDef] = []
        for k, child in _extract_key_child_pairs(key_children):
            c_leaves, c_def = _flatten_with_path_recursive(child, (*prefix, k), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(node_type, children_defs, metadata=aux)

    if node_type in _pytree_registry:
        flatten_func, _ = _pytree_registry[node_type]
        children, aux = flatten_func(tree)
        child_list = list(children)
        path_leaves = []
        children_defs = []
        is_record_dc = isinstance(tree, RecordProtocol) and not isinstance(tree, type) and len(child_list) == 1
        for idx, child in enumerate(child_list):
            step_key: PyTree = GetAttrKey("data") if is_record_dc else FlattenedIndexKey(idx)
            c_leaves, c_def = _flatten_with_path_recursive(child, (*prefix, step_key), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(node_type, children_defs, metadata=aux)

    if isinstance(tree, _TreeFlattenWithKeysProtocol):
        key_children, aux = tree.tree_flatten_with_keys()
        path_leaves = []
        children_defs = []
        for k, child in _extract_key_child_pairs(key_children):
            c_leaves, c_def = _flatten_with_path_recursive(child, (*prefix, k), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(node_type, children_defs, metadata=aux)

    if isinstance(tree, CustomVariableProtocol):
        c_leaves, c_def = _flatten_with_path_recursive(tree.value, (*prefix, GetAttrKey("value")), is_leaf=is_leaf)
        return c_leaves, PyTreeDef(node_type, [c_def], metadata=tree)

    if isinstance(tree, MappableDataclassProtocol):
        fields, values = _extract_mappable_dataclass_entries(tree)
        path_leaves = []
        children_defs = []
        for field_name, child in zip(fields, values):
            c_leaves, c_def = _flatten_with_path_recursive(child, (*prefix, GetAttrKey(field_name)), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(node_type, children_defs, metadata=fields)

    if isinstance(tree, RecordProtocol) and not isinstance(tree, type):
        c_leaves, c_def = _flatten_with_path_recursive(tree.data, (*prefix, GetAttrKey("data")), is_leaf=is_leaf)
        return c_leaves, PyTreeDef(node_type, [c_def], metadata=tree)

    if _is_namedtuple_instance(tree) and isinstance(tree, _HasFieldsProtocol) and isinstance(tree, tuple):
        path_leaves = []
        children_defs = []
        for field_name, child in zip(tree._fields, tree):
            c_leaves, c_def = _flatten_with_path_recursive(child, (*prefix, GetAttrKey(field_name)), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(node_type, children_defs)

    if isinstance(tree, tuple):
        path_leaves = []
        children_defs = []
        for idx, child in enumerate(tree):
            c_leaves, c_def = _flatten_with_path_recursive(child, (*prefix, SequenceKey(idx)), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(tuple, children_defs)

    if isinstance(tree, list):
        path_leaves = []
        children_defs = []
        for idx, child in enumerate(tree):
            c_leaves, c_def = _flatten_with_path_recursive(child, (*prefix, SequenceKey(idx)), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(list, children_defs)

    if type(tree) is dict and isinstance(tree, Mapping):
        path_leaves = []
        children_defs = []
        keys = sorted(tree.keys(), key=str)
        for k in keys:
            c_leaves, c_def = _flatten_with_path_recursive(tree[k], (*prefix, DictKey(k)), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(dict, children_defs, metadata=keys)

    if isinstance(tree, CustomStateMappingProtocol):
        path_leaves = []
        children_defs = []
        str_keys = sorted(tree.keys())
        for sk in str_keys:
            c_leaves, c_def = _flatten_with_path_recursive(tree[sk], (*prefix, DictKey(sk)), is_leaf=is_leaf)
            path_leaves.extend(c_leaves)
            children_defs.append(c_def)
        return path_leaves, PyTreeDef(node_type, children_defs, metadata=str_keys)

    return [(prefix, tree)], PyTreeDef(type(None), [])


def tree_flatten_with_path(
    tree: PyTree,
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> tuple[list[tuple[tuple[PyTree, ...], PyTree]], PyTreeDef]:
    """Flatten a PyTree into ``(key_path, leaf)`` pairs and a :class:`PyTreeDef`.

    Args:
        tree: PyTree to flatten.
        is_leaf: Optional leaf predicate.

    Returns:
        tuple[list[tuple[tuple[PyTree, ...], PyTree]], PyTreeDef]: ``(path_leaves, treedef)``.
    """
    return _flatten_with_path_recursive(tree, (), is_leaf=is_leaf)


def tree_flatten(tree: PyTree, is_leaf: Callable[[PyTree], bool] | None = None) -> tuple[list[PyTree], PyTreeDef]:
    """Flatten a PyTree into a list of leaves and a :class:`PyTreeDef` structure.

    Args:
        tree: The PyTree to flatten.
        is_leaf: Optional predicate ``callable(node) -> bool`` treating matching nodes as leaves.

    Returns:
        tuple[list[PyTree], PyTreeDef]: ``(leaves, treedef)``.
    """
    path_leaves, treedef = _flatten_with_path_recursive(tree, (), is_leaf=is_leaf)
    return [leaf for _, leaf in path_leaves], treedef


def _unflatten_from_iter(treedef: PyTreeDef, leaf_list: list[PyTree]) -> PyTree:
    """Recursively consume leaves from ``leaf_list`` according to ``treedef``.

    Args:
        treedef: Structure definition.
        leaf_list: Mutable list of remaining leaves.

    Returns:
        PyTree: Reconstructed PyTree node.
    """
    if treedef.node_type in _pytree_registry:
        _, unflatten_func = _pytree_registry[treedef.node_type]
        children = [_unflatten_from_iter(child_def, leaf_list) for child_def in treedef.children_defs]
        return unflatten_func(treedef.metadata, children)
    if issubclass(treedef.node_type, _TreeFlattenWithKeysProtocol):
        children = [_unflatten_from_iter(child_def, leaf_list) for child_def in treedef.children_defs]
        unflattened_keyed: PyTree = treedef.node_type.tree_unflatten(treedef.metadata, children)
        return unflattened_keyed
    if isinstance(treedef.metadata, CustomVariableProtocol):
        child_val = _unflatten_from_iter(treedef.children_defs[0], leaf_list)
        return treedef.metadata.replace(value=child_val)
    if issubclass(treedef.node_type, MappableDataclassProtocol):
        children = [_unflatten_from_iter(child_def, leaf_list) for child_def in treedef.children_defs]
        fields = tuple(str(x) for x in treedef.metadata) if isinstance(treedef.metadata, (tuple, list)) else ()
        if issubclass(treedef.node_type, TupleMappableDataclassProtocol):
            return treedef.node_type.from_tuple((tuple(children), fields))
        field_kwargs: dict[str, PyTree] = dict(zip(fields, children))
        reconstructed_dc: PyTree = invoke_pytree_callable(treedef.node_type, (), field_kwargs)
        return reconstructed_dc
    if isinstance(treedef.metadata, RecordProtocol) and not isinstance(treedef.metadata, type):
        child_val = _unflatten_from_iter(treedef.children_defs[0], leaf_list)
        rec_kwargs: dict[str, PyTree] = {"metadata": treedef.metadata.metadata, "data": child_val}
        replaced_rec: PyTree = invoke_pytree_callable(treedef.node_type, (), rec_kwargs)
        return replaced_rec
    if treedef.node_type is tuple:
        return tuple(_unflatten_from_iter(child_def, leaf_list) for child_def in treedef.children_defs)
    if issubclass(treedef.node_type, _MakeTupleClassProtocol):
        return treedef.node_type._make(_unflatten_from_iter(child_def, leaf_list) for child_def in treedef.children_defs)
    if treedef.node_type is list:
        return [_unflatten_from_iter(child_def, leaf_list) for child_def in treedef.children_defs]
    if treedef.node_type is dict:
        children_dict: dict[PyTree, PyTree] = {}
        keys = list(treedef.metadata) if isinstance(treedef.metadata, (list, tuple)) else []
        for k, child_def in zip(keys, treedef.children_defs):
            children_dict[k] = _unflatten_from_iter(child_def, leaf_list)
        return children_dict
    if issubclass(treedef.node_type, _ConstructibleStateMappingProtocol):
        custom_dict: dict[str, PyTree] = {}
        raw_keys = list(treedef.metadata) if isinstance(treedef.metadata, (list, tuple)) else []
        for rk, child_def in zip(raw_keys, treedef.children_defs):
            custom_dict[str(rk)] = _unflatten_from_iter(child_def, leaf_list)
        return treedef.node_type(custom_dict)
    return leaf_list.pop(0)


def tree_unflatten(treedef: PyTreeDef, leaves: Iterable[PyTree]) -> PyTree:
    """Reconstruct a PyTree from its ``treedef`` structure and ``leaves`` sequence.

    Args:
        treedef: The PyTree structure definition.
        leaves: Sequence of leaf values (not mutated in-place).

    Returns:
        PyTree: The reconstructed PyTree.
    """
    leaf_copy = list(leaves)
    return _unflatten_from_iter(treedef, leaf_copy)


def tree_leaves(tree: PyTree, is_leaf: Callable[[PyTree], bool] | None = None) -> list[PyTree]:
    """Extract all leaves from a PyTree.

    Args:
        tree: The PyTree to extract leaves from.
        is_leaf: Optional leaf predicate.

    Returns:
        list[PyTree]: Flat list of leaf values.
    """
    leaves, _ = tree_flatten(tree, is_leaf=is_leaf)
    return leaves


def tree_structure(tree: PyTree, is_leaf: Callable[[PyTree], bool] | None = None) -> PyTreeDef:
    """Extract the :class:`PyTreeDef` structure of a PyTree.

    Args:
        tree: The PyTree to analyze.
        is_leaf: Optional leaf predicate.

    Returns:
        PyTreeDef: Structure descriptor of ``tree``.
    """
    _, treedef = tree_flatten(tree, is_leaf=is_leaf)
    return treedef


def tree_map(
    f: Callable[P, R],
    tree: PyTree,
    *rest: PyTree,
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> PyTree:
    """Map a multi-argument function ``f`` over the corresponding leaves of one or more PyTrees.

    Args:
        f: Callable to apply to each tuple of leaves.
        tree: Primary PyTree.
        *rest: Additional PyTrees with matching structure.
        is_leaf: Optional leaf predicate.

    Returns:
        PyTree: New PyTree with mapped leaves.
    """
    var_f = as_variadic_callable(f)
    leaves, treedef = tree_flatten(tree, is_leaf=is_leaf)
    all_leaves = [leaves]
    for r in rest:
        r_leaves, _ = tree_flatten(r, is_leaf=is_leaf)
        all_leaves.append(r_leaves)
    mapped_leaves: list[PyTree] = [var_f(*args) for args in zip(*all_leaves)]
    return tree_unflatten(treedef, mapped_leaves)


def tree_all(tree: PyTree, *, is_leaf: Callable[[PyTree], bool] | None = None) -> bool:
    """Check whether all leaves in a PyTree evaluate to ``True`` via ``BOOL_ALL_MONOID``.

    Args:
        tree: The PyTree to check.
        is_leaf: Optional leaf predicate.

    Returns:
        bool: ``True`` if all leaves are truthy.
    """
    leaves, _ = tree_flatten(tree, is_leaf=is_leaf)
    return BOOL_ALL_MONOID.mconcat(bool(leaf) for leaf in leaves)


def tree_any(tree: PyTree, *, is_leaf: Callable[[PyTree], bool] | None = None) -> bool:
    """Check whether any leaf in a PyTree evaluates to ``True`` via ``BOOL_ANY_MONOID``.

    Args:
        tree: The PyTree to check.
        is_leaf: Optional leaf predicate.

    Returns:
        bool: ``True`` if at least one leaf is truthy.
    """
    leaves, _ = tree_flatten(tree, is_leaf=is_leaf)
    return BOOL_ANY_MONOID.mconcat(bool(leaf) for leaf in leaves)


def _patch_pytreedef() -> None:
    """No-op compatibility hook retained for backward compatibility; ``PyTreeDef`` defines ``num_leaves`` and ``num_nodes`` natively."""
    return


__all__ = [
    "DictKey",
    "FlattenFunc",
    "FlattenedIndexKey",
    "GetAttrKey",
    "PyTreeDef",
    "SequenceKey",
    "UnflattenFunc",
    "_ConstructibleStateMappingProtocol",
    "_HasFieldsProtocol",
    "_MakeTupleClassProtocol",
    "_PYTREE_DEF_EQ",
    "_PYTREE_DEF_HASH",
    "_PYTREE_DEF_PRETTY",
    "_TreeFlattenProtocol",
    "_TreeFlattenWithKeysProtocol",
    "_extract_key_child_pairs",
    "_extract_mappable_dataclass_entries",
    "_flatten_with_path_recursive",
    "_is_namedtuple_instance",
    "_narrow_preserved_tree",
    "_patch_pytreedef",
    "_pytree_registry",
    "_pytree_with_keys_registry",
    "_tree_map_preserving",
    "_unflatten_from_iter",
    "register_pytree_node",
    "register_pytree_node_class",
    "register_pytree_with_keys",
    "register_pytree_with_keys_class",
    "tree_all",
    "tree_any",
    "tree_flatten",
    "tree_flatten_with_path",
    "tree_leaves",
    "tree_map",
    "tree_structure",
    "tree_unflatten",
]
