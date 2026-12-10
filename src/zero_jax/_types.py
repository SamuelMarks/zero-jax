"""Canonical static type definitions, structural protocols, and aliases for zero-jax."""

from __future__ import annotations

import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

from ml_switcheroo_compiler.core.shape import TensorOperand
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import DType, LogicalGraph, LogicalMesh, PartitionSpec

R = TypeVar("R")
T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)

TensorOrScalar: TypeAlias = TensorOperand


@runtime_checkable
class ArrayProtocol(Protocol):
    """Protocol for array-like objects exposing shape and dtype."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the array.

        Returns:
            tuple[int, ...]: The shape tuple.
        """
        ...

    @property
    def dtype(self) -> DType | str:
        """Return the data type of the array.

        Returns:
            DType | str: The data type.
        """
        ...


@runtime_checkable
class ToListProtocol(Protocol):
    """Protocol for serialized or custom array objects exposing ``tolist()``, ``shape``, and ``dtype``."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the array.

        Returns:
            tuple[int, ...]: The shape tuple.
        """
        ...

    @property
    def dtype(self) -> DType | str:
        """Return the data type of the array.

        Returns:
            DType | str: The data type.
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
    metadata: Mapping[str, ConfigValue]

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

    metadata: ConfigValue
    data: PyTree


@runtime_checkable
class StatefulProtocol(Protocol):
    """Protocol for stateful module objects with a state dictionary."""

    state: Mapping[str, Tensor | ArrayProtocol]


@runtime_checkable
class NamedProtocol(Protocol):
    """Protocol for dtype-like objects exposing a string name attribute."""

    name: str


class VariadicCallable(Protocol[T_co]):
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
ShapeSpec: TypeAlias = int | Sequence[int]
AxisIntOrTuple: TypeAlias = int | Sequence[int] | None
AxisSpec: TypeAlias = int | Sequence[int] | None
DTypeName: TypeAlias = str
DTypeLike: TypeAlias = DType | str | type[bool | int | float | complex] | NamedProtocol | None
DTypeSpec: TypeAlias = DType | str | type[bool | int | float | complex] | NamedProtocol | None
PaddingSpec: TypeAlias = str | Sequence[tuple[int, int]] | Sequence[tuple[int, int, int]]
PrecisionType: TypeAlias = str | int | tuple[str, str] | tuple[int, int] | None
IndexElement: TypeAlias = int | SliceSpec | types.EllipsisType | Tensor | ArrayProtocol | None
IndexSpec: TypeAlias = IndexElement | tuple[IndexElement, ...]
ArrayInput: TypeAlias = Tensor | ArrayProtocol | ScalarNumeric | Sequence[ScalarNumeric] | Sequence[Sequence[ScalarNumeric]]
OptionalArrayInput: TypeAlias = ArrayInput | None
BoolConfigValue: TypeAlias = bool | None
StringConfigValue: TypeAlias = str | None
IntConfigValue: TypeAlias = int | None
EnumConfigValue: TypeAlias = str | int | None
OptionalStringConfig: TypeAlias = str | None
ConfigValue: TypeAlias = bool | int | float | str | ShapeTuple | DType | TensorOrScalar | ArrayProtocol | None
PrimitiveParamValue: TypeAlias = bool | int | float | str | ShapeTuple | DTypeSpec | None
ArrayLike: TypeAlias = TensorOrScalar | ArrayProtocol
OptionalArrayLike: TypeAlias = ArrayLike | None
ArrayLikeSpec: TypeAlias = TensorOrScalar | ArrayProtocol | None
PyTreeLeaf: TypeAlias = TensorOrScalar | ArrayProtocol | None
PyTree: TypeAlias = PyTreeLeaf | Sequence["PyTree"] | Mapping[str, "PyTree"]

__all__ = [
    "ArrayInput",
    "ArrayLike",
    "ArrayLikeSpec",
    "ArrayProtocol",
    "AxisIntOrTuple",
    "AxisSpec",
    "BoolConfigValue",
    "Callable",
    "ConfigValue",
    "CustomStateMappingProtocol",
    "CustomVariableProtocol",
    "DType",
    "DTypeLike",
    "DTypeName",
    "DTypeSpec",
    "EnumConfigValue",
    "FieldMappableDataclassProtocol",
    "IndexElement",
    "IndexSpec",
    "IntConfigValue",
    "Iterable",
    "LogicalGraph",
    "LogicalMesh",
    "MappableDataclassProtocol",
    "NamedProtocol",
    "NumericScalar",
    "OptionalArrayInput",
    "OptionalArrayLike",
    "OptionalStringConfig",
    "PaddingSpec",
    "PartitionSpec",
    "PrecisionType",
    "PrimitiveParamValue",
    "PyTree",
    "PyTreeLeaf",
    "R",
    "RealScalar",
    "RecordProtocol",
    "ScalarNumeric",
    "ShapeSpec",
    "ShapeTuple",
    "SliceSpec",
    "StatefulProtocol",
    "StringConfigValue",
    "T",
    "T_co",
    "Tensor",
    "TensorOperand",
    "TensorOrScalar",
    "ToListProtocol",
    "TupleMappableDataclassProtocol",
    "VariadicCallable",
    "types",
    "typing",
]
