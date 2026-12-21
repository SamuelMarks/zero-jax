"""Canonical static type definitions, structural protocols, and aliases for zero-jax."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import ParamSpec, Protocol, TypeAlias, TypeGuard, TypeVar, runtime_checkable

from ml_switcheroo_compiler.core.shape import OpValue, ShapeDim, TensorOperand
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import LogicalGraph
from ml_switcheroo_types.contracts import ConvKernelLayout, SpatialLayout, StateParadigm
from ml_switcheroo_types.device import (
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    Device,
    DeviceType,
    parse_device_spec,
)
from ml_switcheroo_types.distributed import LogicalMesh, PartitionSpec
from ml_switcheroo_types.pytree import (
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    PyTreeNodeTypeclass,
    TreeDef,
)
from ml_switcheroo_types.types import (
    DTYPE_COMPLEX_FLOATING,
    DTYPE_EQ,
    DTYPE_FLOATING,
    DTYPE_HASH,
    DTYPE_INEXACT,
    DTYPE_INTEGER,
    DTYPE_NUMBER,
    DTYPE_ORD,
    DTYPE_STR_CODEC,
    DType,
    parse_dtype_result,
)
from ml_switcheroo_types.types import DType as CompilerDType

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)

TensorOrScalar: TypeAlias = TensorOperand


@runtime_checkable
class ComparableProtocol(Protocol):
    """Structural supertype of all Python objects (exposing ``__str__``) for Liskov-valid ``__eq__`` without ``object``."""

    def __str__(self) -> str:
        """Return string representation.

        Returns:
            str: String representation.
        """
        ...


@runtime_checkable
class ArrayProtocol(Protocol):
    """Protocol for array-like objects exposing shape and dtype."""

    @property
    def shape(self) -> tuple[ShapeDim, ...]:
        """Return the shape of the array.

        Returns:
            tuple[ShapeDim, ...]: The shape tuple.
        """
        ...

    @property
    def dtype(self) -> str:
        """Return the data type of the array.

        Returns:
            str: The data type (including ``str``-backed ``DType`` enums).
        """
        ...


@runtime_checkable
class ToListProtocol(Protocol):
    """Protocol for serialized or custom array objects exposing ``tolist()``, ``shape``, and ``dtype``."""

    @property
    def shape(self) -> tuple[ShapeDim, ...]:
        """Return the shape of the array.

        Returns:
            tuple[ShapeDim, ...]: The shape tuple.
        """
        ...

    @property
    def dtype(self) -> str:
        """Return the data type of the array.

        Returns:
            str: The data type (including ``str``-backed ``DType`` enums).
        """
        ...

    def tolist(self) -> PyTree:
        """Return the nested Python list or scalar representation of the array.

        Returns:
            PyTree: Nested Python list or scalar value.
        """
        ...


@runtime_checkable
class FieldMappableDataclassProtocol(Protocol):
    """Protocol for mappable dataclasses exposing ``chex_mappable_fields`` and ``chex_field_values``."""

    def chex_mappable_fields(self) -> tuple[str, ...]:
        """Return the ordered tuple of field names for PyTree traversal.

        Returns:
            tuple[str, ...]: Ordered field names.
        """
        ...

    def chex_field_values(self) -> tuple[PyTree, ...]:
        """Return the ordered tuple of field values matching ``chex_mappable_fields``.

        Returns:
            tuple[PyTree, ...]: Ordered field values.
        """
        ...


@runtime_checkable
class TupleMappableDataclassProtocol(Protocol):
    """Protocol for Chex mappable dataclasses exposing dunder-free ``to_tuple`` and ``from_tuple``."""

    def to_tuple(self) -> tuple[tuple[PyTree, ...], tuple[str, ...]]:
        """Return ``(field_values, field_names)`` for PyTree traversal.

        Returns:
            tuple[tuple[PyTree, ...], tuple[str, ...]]: Ordered field values and field names.
        """
        ...

    @classmethod
    def from_tuple(cls, args: tuple[tuple[PyTree, ...], tuple[str, ...]]) -> TupleMappableDataclassProtocol:
        """Reconstruct a mappable dataclass instance from ``(field_values, field_names)``.

        Args:
            args: Tuple pairing ordered ``(field_values, field_names)``.

        Returns:
            TupleMappableDataclassProtocol: Reconstructed dataclass instance.
        """
        ...


MappableDataclassProtocol: TypeAlias = FieldMappableDataclassProtocol | TupleMappableDataclassProtocol


@runtime_checkable
class CustomStateMappingProtocol(Protocol):
    """Protocol for custom state mappings such as ``zero_flax.nnx.State`` and ``zero_flax.core.FrozenDict``."""

    def keys(self) -> Iterable[str]:
        """Return an iterable of mapping keys.

        Returns:
            Iterable[str]: Mapping keys.
        """
        ...

    def __getitem__(self, key: str) -> PyTree:
        """Retrieve the entry associated with ``key``.

        Args:
            key: Mapping key string.

        Returns:
            PyTree: Associated value.
        """
        ...


@runtime_checkable
class CustomVariableProtocol(Protocol):
    """Protocol for variable containers such as ``zero_flax.nnx.Variable`` preserving metadata across PyTree ops."""

    value: PyTree

    @property
    def metadata(self) -> Mapping[str, ConfigValue]:
        """Return the variable metadata mapping.

        Returns:
            Mapping[str, ConfigValue]: Metadata dictionary or mapping.
        """
        ...

    @property
    def var_type(self) -> str:
        """Return the variable container class name.

        Returns:
            str: Variable type name.
        """
        ...

    def replace(self, value: PyTree = None, **metadata: ConfigValue) -> CustomVariableProtocol:
        """Return a new variable container of the same type with an updated value and metadata.

        Args:
            value: Updated inner value.
            **metadata: Additional or updated metadata key-value pairs.

        Returns:
            CustomVariableProtocol: Updated variable instance.
        """
        ...


@runtime_checkable
class RecordProtocol(Protocol):
    """Protocol for dataset record containers pairing ``metadata`` with payload ``data``."""

    data: PyTree

    @property
    def metadata(self) -> ComparableProtocol:
        """Return record metadata value or mapping.

        Returns:
            ComparableProtocol: Record metadata.
        """
        ...


@runtime_checkable
class StatefulProtocol(Protocol):
    """Protocol for stateful module objects with a state dictionary."""

    @property
    def state(self) -> Mapping[str, Tensor | ArrayProtocol]:
        """Return the module state dictionary.

        Returns:
            Mapping[str, Tensor | ArrayProtocol]: Module parameter/state mapping.
        """
        ...


@runtime_checkable
class NamedProtocol(Protocol):
    """Protocol for dtype-like objects exposing a string name attribute."""

    name: str


class VariadicCallable(ComparableProtocol, Protocol[T_co]):
    """Protocol for variadic functions accepting arbitrary arguments and returning ``T_co``."""

    __name__: str

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> T_co:
        """Invoke the variadic callable.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            T_co: Result value.
        """
        ...


@runtime_checkable
class CallableLeafProtocol(Protocol[T_co]):
    """Runtime-checkable protocol for callable PyTree leaves and type constructors."""

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> T_co:
        """Invoke the callable PyTree leaf.

        Args:
            *args: Positional PyTree arguments.
            **kwargs: Keyword PyTree arguments.

        Returns:
            T_co: Result produced by the callable.
        """
        ...


@runtime_checkable
class PyTreeTargetProtocol(ComparableProtocol, Protocol[T_co]):
    """Runtime-checkable protocol for invoking an arbitrary-arity callable on reconstructed PyTree arguments."""

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> T_co:
        """Invoke the callable on reconstructed positional and keyword PyTree arguments.

        Args:
            *args: Reconstructed positional PyTree arguments.
            **kwargs: Reconstructed keyword PyTree arguments.

        Returns:
            T_co: Result produced by the callable.
        """
        ...


def is_pytree_target(fn: Callable[P, R] | PyTree) -> TypeGuard[PyTreeTargetProtocol[R]]:
    """Narrow a ``Callable[P, R]`` (or candidate object) to :class:`PyTreeTargetProtocol` via ``TypeGuard``.

    Args:
        fn: Candidate callable object.

    Returns:
        TypeGuard[PyTreeTargetProtocol[R]]: ``True`` when ``fn`` is callable.
    """
    return isinstance(fn, PyTreeTargetProtocol)


def is_callable_target(
    target: ComparableProtocol | type | OpValue | PyTree,
) -> TypeGuard[PyTreeTargetProtocol[PyTree]]:
    """Narrow a candidate object or class to :class:`PyTreeTargetProtocol` via ``TypeGuard``.

    Args:
        target: Candidate callable object or class.

    Returns:
        TypeGuard[PyTreeTargetProtocol[PyTree]]: ``True`` when ``target`` is callable.
    """
    return isinstance(target, (type, PyTreeTargetProtocol))


def call_pytree_target(
    target: ComparableProtocol | type | OpValue | PyTree,
    pos_args: Sequence[PyTree],
    kw_args: Mapping[str, PyTree] | None = None,
) -> PyTree:
    """Invoke a callable ``ComparableProtocol`` (such as a registered op or test mock) returning ``PyTree``.

    Args:
        target: Callable target object.
        pos_args: Positional PyTree arguments.
        kw_args: Optional keyword PyTree arguments.

    Returns:
        PyTree: Result produced by ``target``.

    Raises:
        TypeError: If ``target`` is not callable.
    """
    if not is_callable_target(target):
        raise TypeError(f"Expected callable target, got {type(target).__name__}.")
    if kw_args:
        return target(*pos_args, **kw_args)
    return target(*pos_args)


def invoke_pytree_callable(
    fn: Callable[P, R],
    pos_args: Sequence[PyTree],
    kw_args: Mapping[str, PyTree] | None = None,
) -> R:
    """Invoke ``fn`` on reconstructed PyTree positional and keyword arguments preserving return type ``R``.

    Args:
        fn: Target callable of signature ``Callable[P, R]``.
        pos_args: Reconstructed positional PyTree arguments.
        kw_args: Optional reconstructed keyword PyTree arguments.

    Returns:
        R: Result of ``fn(*pos_args, **kw_args)``.

    Raises:
        TypeError: If ``fn`` does not satisfy :class:`PyTreeTargetProtocol`.
    """
    if not is_pytree_target(fn):
        raise TypeError(f"Expected callable target, got {type(fn).__name__}.")
    if kw_args:
        return fn(*pos_args, **kw_args)
    return fn(*pos_args)


def as_variadic_callable(fn: Callable[P, R]) -> VariadicCallable[R]:
    """Adapt any ``Callable[P, R]`` into a :class:`VariadicCallable` accepting PyTree arguments.

    Args:
        fn: Source callable of arbitrary arity.

    Returns:
        VariadicCallable[R]: Variadic wrapper preserving ``__name__`` and return type ``R``.
    """

    def _called(*args: PyTree, **kwargs: PyTree) -> R:
        """Forward ``args`` and ``kwargs`` to ``fn``.

        Args:
            *args: Positional PyTree arguments.
            **kwargs: Keyword PyTree arguments.

        Returns:
            R: Result of ``fn``.
        """
        return invoke_pytree_callable(fn, args, kwargs)

    _called.__name__ = getattr_safe_name(fn)
    return _called


@runtime_checkable
class _NamedCallableProtocol(Protocol):
    """Protocol for objects carrying a ``__name__`` attribute."""

    __name__: str


def getattr_safe_name(fn: Callable[P, R] | PyTree) -> str:
    """Return ``fn.__name__`` without reflection when available, else ``'callable'``.

    Args:
        fn: Candidate callable or object.

    Returns:
        str: Callable name string.
    """
    return fn.__name__ if isinstance(fn, _NamedCallableProtocol) else "callable"


@runtime_checkable
class SliceSpec(Protocol):
    """Structural protocol for Python ``slice`` objects avoiding unparameterized generic ``Any``."""

    @property
    def start(self) -> int | float | None:
        """Return the slice lower bound.

        Returns:
            int | float | None: Lower bound or ``None``.
        """
        ...

    @property
    def stop(self) -> int | float | None:
        """Return the slice upper bound.

        Returns:
            int | float | None: Upper bound or ``None``.
        """
        ...

    @property
    def step(self) -> int | float | None:
        """Return the slice stride step.

        Returns:
            int | float | None: Stride step or ``None``.
        """
        ...


NumericScalar: TypeAlias = int | float | complex | bool
RealScalar: TypeAlias = int | float | bool
ScalarNumeric: TypeAlias = int | float | complex | bool
ShapeTuple: TypeAlias = tuple[int, ...]
SymbolicShapeTuple: TypeAlias = tuple[ShapeDim, ...]
ShapeSpec: TypeAlias = int | Sequence[ShapeDim]
AxisIntOrTuple: TypeAlias = int | Sequence[int] | None
AxisSpec: TypeAlias = int | Sequence[int] | None
DTypeName: TypeAlias = str
DTypeLike: TypeAlias = CompilerDType | DType | str | type[bool | int | float | complex] | NamedProtocol | None
DTypeSpec: TypeAlias = CompilerDType | DType | str | type[bool | int | float | complex] | NamedProtocol | None
PaddingSpec: TypeAlias = str | Sequence[tuple[int, int]] | Sequence[tuple[int, int, int]]
PrecisionType: TypeAlias = str | int | tuple[str, str] | tuple[int, int] | None
IndexElement: TypeAlias = int | bool | SliceSpec | types.EllipsisType | Tensor | ArrayProtocol | Sequence[int] | Sequence[bool] | None
IndexSpec: TypeAlias = IndexElement | Sequence[IndexElement]
ArrayInput: TypeAlias = Tensor | ArrayProtocol | ScalarNumeric | Sequence[ScalarNumeric] | Sequence[Sequence[ScalarNumeric]]
OptionalArrayInput: TypeAlias = ArrayInput | None
BoolConfigValue: TypeAlias = bool | None
StringConfigValue: TypeAlias = str | None
IntConfigValue: TypeAlias = int | None
EnumConfigValue: TypeAlias = str | int | None
OptionalStringConfig: TypeAlias = str | None
ConfigValue: TypeAlias = bool | int | float | complex | str | bytes | SymbolicShapeTuple | CompilerDType | DType | Device | DeviceType | TensorOrScalar | ArrayProtocol | LogicalMesh | PartitionSpec | TreeDef | None
PrimitiveParamValue: TypeAlias = bool | int | float | str | SymbolicShapeTuple | DTypeSpec | None
ArrayLike: TypeAlias = TensorOrScalar | ArrayProtocol | ToListProtocol | CustomVariableProtocol | Sequence["ArrayLike"]
OptionalArrayLike: TypeAlias = ArrayLike | None
ArrayLikeSpec: TypeAlias = TensorOrScalar | ArrayProtocol | ToListProtocol | CustomVariableProtocol | Sequence["ArrayLikeSpec"] | None
PyTreeLeaf: TypeAlias = (
    TensorOrScalar
    | type
    | CallableLeafProtocol["PyTree"]
    | ArrayProtocol
    | ToListProtocol
    | CompilerDType
    | DType
    | NamedProtocol
    | str
    | bytes
    | SliceSpec
    | types.EllipsisType
    | CustomStateMappingProtocol
    | CustomVariableProtocol
    | RecordProtocol
    | MappableDataclassProtocol
    | StatefulProtocol
    | LogicalMesh
    | PartitionSpec
    | TreeDef
    | ComparableProtocol
    | None
)
PyTree: TypeAlias = PyTreeLeaf | Sequence["PyTree"] | Mapping[str, "PyTree"] | Mapping[int, "PyTree"]

__all__ = [
    "ArrayInput",
    "ArrayLike",
    "ArrayLikeSpec",
    "ArrayProtocol",
    "AxisIntOrTuple",
    "AxisSpec",
    "BoolConfigValue",
    "Callable",
    "CallableLeafProtocol",
    "ComparableProtocol",
    "CompilerDType",
    "ConfigValue",
    "ConvKernelLayout",
    "CustomStateMappingProtocol",
    "CustomVariableProtocol",
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "DTYPE_COMPLEX_FLOATING",
    "DTYPE_EQ",
    "DTYPE_FLOATING",
    "DTYPE_HASH",
    "DTYPE_INEXACT",
    "DTYPE_INTEGER",
    "DTYPE_NUMBER",
    "DTYPE_ORD",
    "DTYPE_STR_CODEC",
    "DType",
    "DTypeLike",
    "DTypeName",
    "DTypeSpec",
    "Device",
    "DeviceType",
    "EnumConfigValue",
    "FieldMappableDataclassProtocol",
    "IndexElement",
    "IndexSpec",
    "IntConfigValue",
    "Iterable",
    "Iterator",
    "LogicalGraph",
    "LogicalMesh",
    "MappableDataclassProtocol",
    "NamedProtocol",
    "NumericScalar",
    "OpValue",
    "OptionalArrayInput",
    "OptionalArrayLike",
    "OptionalStringConfig",
    "P",
    "PaddingSpec",
    "PartitionSpec",
    "PrecisionType",
    "PrimitiveParamValue",
    "PyTree",
    "PyTreeLeaf",
    "PyTreeNodeTypeclass",
    "PyTreeTargetProtocol",
    "R",
    "RealScalar",
    "RecordProtocol",
    "ScalarNumeric",
    "ShapeDim",
    "ShapeSpec",
    "ShapeTuple",
    "SliceSpec",
    "SpatialLayout",
    "StateParadigm",
    "StatefulProtocol",
    "StringConfigValue",
    "SymbolicShapeTuple",
    "T",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "T_co",
    "Tensor",
    "TensorOperand",
    "TensorOrScalar",
    "ToListProtocol",
    "TreeDef",
    "TupleMappableDataclassProtocol",
    "TypeGuard",
    "VariadicCallable",
    "as_variadic_callable",
    "call_pytree_target",
    "getattr_safe_name",
    "invoke_pytree_callable",
    "is_callable_target",
    "is_pytree_target",
    "parse_device_spec",
    "parse_dtype_result",
    "types",
    "typing",
]
