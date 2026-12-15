"""Missing tree_util functions."""

from __future__ import annotations

import dataclasses
import functools
import operator
import typing
from collections.abc import Callable, Iterable, Sequence
from typing import TypeVar

from zero_jax._algebra.errors import PyTreeStructureFault, to_jax_exception
from zero_jax._types import (
    ComparableProtocol,
    P,
    PyTree,
    R,
    VariadicCallable,
    as_variadic_callable,
    invoke_pytree_callable,
)

from .pytree import (
    DictKey,
    FlattenedIndexKey,
    GetAttrKey,
    PyTreeDef,
    SequenceKey,
    _flatten_with_path_recursive,
    _HasFieldsProtocol,
    _is_namedtuple_instance,
    _pytree_registry,
    _pytree_with_keys_registry,
    register_pytree_node,
    register_pytree_node_class,
    register_pytree_with_keys,
    register_pytree_with_keys_class,
    tree_flatten,
    tree_flatten_with_path,
    tree_leaves,
    tree_unflatten,
)

_RegT = TypeVar("_RegT")
_AccumT = TypeVar("_AccumT", bound=PyTree)


class Partial:
    """A version of ``functools.partial`` that is a registered PyTree node."""

    def __init__(self, func: Callable[P, R], *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize ``Partial``.

        Args:
            func: Callable to partially apply.
            *args: Bound positional arguments (treated as PyTree children).
            **kwargs: Bound keyword arguments (treated as PyTree children).
        """
        self.func: VariadicCallable[PyTree] = as_variadic_callable(func)
        self._raw_func: ComparableProtocol = func
        self.args: tuple[PyTree, ...] = args
        self.kwargs: dict[str, PyTree] = dict(kwargs)

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> PyTree:
        """Invoke ``self.func`` with bound and call-time arguments.

        Args:
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            PyTree: Result of calling ``self.func``.
        """
        kw = dict(self.kwargs)
        kw.update(kwargs)
        return self.func(*(self.args + args), **kw)

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Compare two ``Partial`` instances.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if function, args, and kwargs match.
        """
        return isinstance(other, Partial) and bool(self._raw_func == other._raw_func or self.func == other._raw_func or self._raw_func == other.func) and bool(self.args == other.args) and bool(self.kwargs == other.kwargs)


def _unflatten_partial(func: ComparableProtocol, children: list[PyTree]) -> Partial:
    """Reconstruct a :class:`Partial` instance from its flattened args, kwargs, and callable.

    Args:
        func: Original wrapped callable.
        children: Two-element list ``[pos_args, kw_args]``.

    Returns:
        Partial: Reconstructed ``Partial`` instance.
    """
    raw_pos = children[0] if len(children) > 0 else ()
    raw_kw = children[1] if len(children) > 1 else {}
    pos_tuple = tuple(raw_pos) if isinstance(raw_pos, (tuple, list)) else ()
    kw_dict: dict[str, PyTree] = {str(k): v for k, v in raw_kw.items()} if isinstance(raw_kw, dict) else {}
    callable_fn: VariadicCallable[PyTree] = as_variadic_callable(func) if callable(func) else as_variadic_callable(lambda *a, **k: None)
    inst = Partial(callable_fn, *pos_tuple, **kw_dict)
    inst._raw_func = func
    return inst


register_pytree_node(
    Partial,
    lambda p: ((p.args, p.kwargs), p._raw_func),
    _unflatten_partial,
)


def all_leaves(iterable: Iterable[PyTree], is_leaf: Callable[[PyTree], bool] | None = None) -> bool:
    """Test whether all elements in the given iterable are PyTree leaves.

    Args:
        iterable: Iterable of potential leaves.
        is_leaf: Optional leaf predicate.

    Returns:
        bool: ``True`` if every item in ``iterable`` is a single leaf.
    """
    for item in iterable:
        leaves, treedef = tree_flatten(item, is_leaf=is_leaf)
        if treedef.node_type is not type(None) or len(leaves) != 1 or leaves[0] is not item:
            return False
    return True


def build_tree(treedef: PyTreeDef, xs: PyTree) -> PyTree:
    """Reconstruct a PyTree from ``treedef`` and nested iterable ``xs``.

    Args:
        treedef: Target ``PyTreeDef`` structure.
        xs: Sequence of leaf or child values.

    Returns:
        PyTree: Reconstructed PyTree.
    """
    flat_leaves, _ = tree_flatten(xs)
    return tree_unflatten(treedef, flat_leaves)


class _DefaultRegistry:
    """Default PyTree node registry container."""


default_registry = _DefaultRegistry()


def keystr(keys: PyTree, *, simple: bool = False, separator: str = "") -> str:
    """Format a key path tuple into a human-readable string.

    Args:
        keys: Sequence of key entries (``DictKey``, ``SequenceKey``, ``GetAttrKey``, ``FlattenedIndexKey``).
        simple: Whether to use simplified key formatting.
        separator: Optional separator between path components.

    Returns:
        str: Formatted key path string.
    """
    if isinstance(keys, (tuple, list)):
        if simple:
            parts: list[str] = []
            for k in keys:
                if isinstance(k, DictKey):
                    parts.append(str(k.key))
                elif isinstance(k, SequenceKey):
                    parts.append(str(k.idx))
                elif isinstance(k, GetAttrKey):
                    parts.append(str(k.name))
                elif isinstance(k, FlattenedIndexKey):
                    parts.append(str(k.key))
                else:
                    parts.append(str(k))
            return (separator or "/").join(parts)
        return separator.join(repr(k) for k in keys)
    return str(keys)


def register_dataclass(
    nodetype: _RegT,
    data_fields: Sequence[str] | None = None,
    meta_fields: Sequence[str] | None = None,
) -> _RegT:
    """Register a dataclass type as a PyTree node with specified data and metadata fields.

    Args:
        nodetype: Dataclass or Python class to register.
        data_fields: Optional sequence of field names containing PyTree child leaves.
        meta_fields: Optional sequence of field names containing static metadata.

    Returns:
        _RegT: The registered ``nodetype``.
    """
    dc_fields: list[str] = [f.name for f in dataclasses.fields(nodetype)] if dataclasses.is_dataclass(nodetype) else []
    if not isinstance(nodetype, type):
        return nodetype

    target_cls: type[ComparableProtocol] = nodetype
    resolved_data: list[str] = list(data_fields) if data_fields is not None else dc_fields
    resolved_meta: list[str] = list(meta_fields) if meta_fields is not None else []

    def _read_attr(instance: ComparableProtocol, field_name: str) -> PyTree:
        """Read ``field_name`` from ``instance`` with strict PyTree return typing.

        Args:
            instance: Dataclass instance.
            field_name: Attribute name.

        Returns:
            PyTree: Field value.
        """
        val: PyTree = operator.attrgetter(field_name)(instance)
        return val

    def _flatten_with_keys(obj: ComparableProtocol) -> tuple[list[tuple[GetAttrKey, PyTree]], tuple[tuple[str, PyTree], ...]]:
        """Flatten dataclass instance with ``GetAttrKey`` entries.

        Args:
            obj: Dataclass instance.

        Returns:
            tuple[list[tuple[GetAttrKey, PyTree]], tuple[tuple[str, PyTree], ...]]: Keyed children and static metadata.
        """
        key_children = [(GetAttrKey(f), _read_attr(obj, f)) for f in resolved_data]
        meta = tuple((f, _read_attr(obj, f)) for f in resolved_meta)
        return key_children, meta

    def _unflatten(meta: tuple[tuple[str, PyTree], ...], children: list[PyTree]) -> ComparableProtocol:
        """Reconstruct dataclass instance from static metadata and dynamic children.

        Args:
            meta: Static field pairs.
            children: Dynamic field values.

        Returns:
            ComparableProtocol: Reconstructed dataclass instance.
        """
        kwargs: dict[str, PyTree] = dict(meta)
        for f, val in zip(resolved_data, children):
            kwargs[f] = val
        inst: ComparableProtocol = invoke_pytree_callable(target_cls, (), kwargs)
        return inst

    register_pytree_with_keys(target_cls, _flatten_with_keys, _unflatten)
    return nodetype


def register_static(cls: _RegT) -> _RegT:
    """Register ``cls`` as a static PyTree node with zero leaves.

    Args:
        cls: Class to register as static.

    Returns:
        _RegT: The registered class ``cls``.
    """
    if isinstance(cls, type):
        target_cls: type[ComparableProtocol] = cls
        register_pytree_node(target_cls, lambda obj: ((), obj), lambda obj, _: obj)
    return cls


def tree_leaves_with_path(
    tree: PyTree,
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> list[tuple[tuple[PyTree, ...], PyTree]]:
    """Return a list of ``(key_path, leaf)`` pairs for all leaves in ``tree``.

    Args:
        tree: PyTree to inspect.
        is_leaf: Optional leaf predicate.

    Returns:
        list[tuple[tuple[PyTree, ...], PyTree]]: Path-leaf pairs.
    """
    return tree_flatten_with_path(tree, is_leaf=is_leaf)[0]


def tree_map_with_path(
    f: Callable[P, R],
    tree: PyTree,
    *rest: PyTree,
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> PyTree:
    """Map a function ``f(key_path, leaf, *rest_leaves)`` over a PyTree.

    Args:
        f: Function accepting ``(key_path, leaf, ...)``.
        tree: Primary PyTree.
        *rest: Additional PyTrees of identical structure.
        is_leaf: Optional leaf predicate.

    Returns:
        PyTree: Mapped PyTree.
    """
    var_f = as_variadic_callable(f)
    leaves, treedef = tree_flatten_with_path(tree, is_leaf=is_leaf)
    if not rest:
        new_leaves: list[PyTree] = [var_f(path, leaf) for path, leaf in leaves]
    else:
        rest_leaves = [tree_flatten(r, is_leaf=is_leaf)[0] for r in rest]
        new_leaves = [var_f(path, leaf, *[rl[i] for rl in rest_leaves]) for i, (path, leaf) in enumerate(leaves)]
    return tree_unflatten(treedef, new_leaves)


@typing.overload
def tree_reduce(
    f: Callable[[_AccumT, PyTree], _AccumT],
    tree: PyTree,
    initializer: _AccumT,
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> _AccumT:
    """Reduce a binary function ``f`` over the leaves of ``tree`` with an explicit ``initializer``.

    Args:
        f: Binary reduction function ``f(accum, leaf)``.
        tree: PyTree to reduce.
        initializer: Initial accumulator value.
        is_leaf: Optional leaf predicate.

    Returns:
        _AccumT: Reduced result.
    """


@typing.overload
def tree_reduce(
    f: Callable[P, R],
    tree: PyTree,
    initializer: PyTree = None,
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> PyTree:
    """Reduce a binary function ``f`` over the leaves of ``tree``.

    Args:
        f: Binary reduction function ``f(accum, leaf)``.
        tree: PyTree to reduce.
        initializer: Optional initial accumulator value.
        is_leaf: Optional leaf predicate.

    Returns:
        PyTree: Reduced result.
    """


def tree_reduce(
    f: Callable[P, R],
    tree: PyTree,
    initializer: PyTree = None,
    is_leaf: Callable[[PyTree], bool] | None = None,
) -> PyTree:
    """Reduce a binary function ``f`` over the leaves of ``tree``.

    Args:
        f: Binary reduction function ``f(accum, leaf)``.
        tree: PyTree to reduce.
        initializer: Optional initial accumulator value.
        is_leaf: Optional leaf predicate.

    Returns:
        PyTree: Reduced result.
    """
    var_f = as_variadic_callable(f)

    def _step(acc: PyTree, leaf: PyTree) -> PyTree:
        """Apply binary step ``f(acc, leaf)``.

        Args:
            acc: Running accumulator.
            leaf: Current leaf value.

        Returns:
            PyTree: Updated accumulator.
        """
        res: PyTree = var_f(acc, leaf)
        return res

    leaves = tree_leaves(tree, is_leaf=is_leaf)
    if initializer is None:
        return functools.reduce(_step, leaves)
    return functools.reduce(_step, leaves, initializer)


def tree_transpose(
    outer_treedef: PyTreeDef,
    inner_treedef: PyTreeDef,
    pytree_to_transpose: PyTree,
) -> PyTree:
    """Transpose a nested PyTree having structure ``outer_treedef`` of ``inner_treedef`` into ``inner_treedef`` of ``outer_treedef``.

    Args:
        outer_treedef: Outer ``PyTreeDef`` structure.
        inner_treedef: Inner ``PyTreeDef`` structure.
        pytree_to_transpose: Nested PyTree to transpose.

    Returns:
        PyTree: Transposed PyTree.

    Raises:
        ValueError: If leaf count does not match ``outer_treedef.num_leaves * inner_treedef.num_leaves``.
    """
    leaves, _ = tree_flatten(pytree_to_transpose)
    num_outer = outer_treedef.num_leaves
    num_inner = inner_treedef.num_leaves

    if len(leaves) != num_outer * num_inner:
        raise to_jax_exception(
            PyTreeStructureFault(
                expected_leaves=num_outer * num_inner,
                actual_leaves=len(leaves),
                context="tree_transpose",
            )
        )

    transposed_leaves: list[PyTree] = []
    for i in range(num_inner):
        for j in range(num_outer):
            transposed_leaves.append(leaves[j * num_inner + i])

    inner_leaves_reconstructed: list[PyTree] = []
    for i in range(num_inner):
        outer_leaves = transposed_leaves[i * num_outer : (i + 1) * num_outer]
        inner_leaves_reconstructed.append(tree_unflatten(outer_treedef, outer_leaves))

    return tree_unflatten(inner_treedef, inner_leaves_reconstructed)


def treedef_children(treedef: PyTreeDef) -> list[PyTreeDef]:
    """Return the child ``PyTreeDef`` list of ``treedef``.

    Args:
        treedef: Structure definition.

    Returns:
        list[PyTreeDef]: Child definitions.
    """
    return treedef.children_defs


def treedef_is_leaf(treedef: PyTreeDef) -> bool:
    """Return ``True`` if ``treedef`` represents a single leaf node.

    Args:
        treedef: Structure definition.

    Returns:
        bool: Whether ``treedef`` has no children and is not an empty container.
    """
    return not treedef.children_defs and treedef.node_type is type(None)


def treedef_tuple(treedefs: Iterable[PyTreeDef]) -> PyTreeDef:
    """Combine a sequence of ``PyTreeDef`` objects into a tuple ``PyTreeDef``.

    Args:
        treedefs: Iterable of child ``PyTreeDef`` objects.

    Returns:
        PyTreeDef: Tuple ``PyTreeDef`` wrapping ``treedefs``.
    """
    return PyTreeDef(tuple, list(treedefs), None)


__all__ = [
    "DictKey",
    "FlattenedIndexKey",
    "GetAttrKey",
    "Partial",
    "SequenceKey",
    "_DefaultRegistry",
    "_flatten_with_path_recursive",
    "_unflatten_partial",
    "all_leaves",
    "build_tree",
    "default_registry",
    "keystr",
    "register_dataclass",
    "register_pytree_node",
    "register_pytree_node_class",
    "register_pytree_with_keys",
    "register_pytree_with_keys_class",
    "register_static",
    "tree_flatten",
    "tree_flatten_with_path",
    "tree_leaves",
    "tree_leaves_with_path",
    "tree_map_with_path",
    "tree_reduce",
    "tree_transpose",
    "tree_unflatten",
    "treedef_children",
    "treedef_is_leaf",
    "treedef_tuple",
]
