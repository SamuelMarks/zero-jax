"""Validated NewType domain identifiers and total smart constructors backed by ``ml_switcheroo_types.identifiers``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_types import (
    Err,
    Invalid,
    NonEmpty,
    Ok,
    Result,
    Valid,
    Validation,
)
from ml_switcheroo_types.identifiers import (
    CANONICAL_AXIS_INDEX_EQ,
    CANONICAL_AXIS_INDEX_HASH,
    CANONICAL_AXIS_INDEX_ORD,
    MESH_AXIS_NAME_EQ,
    MESH_AXIS_NAME_HASH,
    MESH_AXIS_NAME_ORD,
    NODE_ID_EQ,
    NODE_ID_HASH,
    NODE_ID_ORD,
    NON_BOOL_INT_EQ,
    NON_BOOL_INT_HASH,
    NON_BOOL_INT_ORD,
    NON_NEGATIVE_FLOAT_EQ,
    NON_NEGATIVE_FLOAT_HASH,
    NON_NEGATIVE_FLOAT_ORD,
    NON_NEGATIVE_INT_EQ,
    NON_NEGATIVE_INT_HASH,
    NON_NEGATIVE_INT_ORD,
    OP_NAME_EQ,
    OP_NAME_HASH,
    OP_NAME_ORD,
    POSITIVE_INT_EQ,
    POSITIVE_INT_HASH,
    POSITIVE_INT_ORD,
    SEED_U32_EQ,
    SEED_U32_HASH,
    SEED_U32_ORD,
    SSA_VALUE_NAME_EQ,
    SSA_VALUE_NAME_HASH,
    SSA_VALUE_NAME_ORD,
    UNIT_INTERVAL_FLOAT_EQ,
    UNIT_INTERVAL_FLOAT_HASH,
    UNIT_INTERVAL_FLOAT_ORD,
    VALIDATED_SHAPE_EQ,
    VALIDATED_SHAPE_HASH,
    VALIDATED_SHAPE_MONOID,
    VALIDATED_SHAPE_ORD,
    CanonicalAxisIndex,
    IdentifierKind,
    IdentifierParseError,
    MeshAxisName,
    NodeId,
    NonBoolInt,
    NonNegativeFloat,
    NonNegativeInt,
    OpName,
    PositiveInt,
    SeedU32,
    SsaValueName,
    UnitIntervalFloat,
    ValidatedShape,
    is_non_bool_int,
    parse_canonical_axis,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_seed_u32,
    parse_unit_interval_float,
    validate_concrete_shape,
)

from zero_jax._algebra.errors import (
    AxisBoundsFault,
    IrUpstreamDomainFault,
    ShapeBroadcastFault,
    ZeroJaxDomainError,
)

CheckpointTag = NewType("CheckpointTag", str)
ExportPlatform = NewType("ExportPlatform", str)

_TAG_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_./:-]*$")
_SUPPORTED_EXPORT_PLATFORMS: frozenset[str] = frozenset({"cpu", "cuda", "gpu", "rocm", "tpu", "wasm", "webgpu"})


def validate_axis_index(
    axis: int,
    ndim: int,
    operation: str = "axis",
) -> Result[ZeroJaxDomainError, CanonicalAxisIndex]:
    """Validate and canonicalize a signed axis index into ``[0, ndim)`` via Tier-0 ``parse_canonical_axis``.

    Args:
        axis: Candidate signed integer axis index.
        ndim: Non-negative tensor rank.
        operation: Operation identifier for diagnostic reporting.

    Returns:
        Result[ZeroJaxDomainError, CanonicalAxisIndex]: ``Ok`` canonical non-negative axis or ``Err``.
    """
    parsed = parse_canonical_axis(axis, ndim)
    if isinstance(parsed, Err):
        return Err(AxisBoundsFault(axis=int(axis), ndim=int(ndim), operation=operation))
    return Ok(parsed.value)


def validate_shape_dims(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroJaxDomainError], ValidatedShape]:
    """Applicatively validate every dimension in ``dims`` via Tier-0 ``validate_concrete_shape``.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation identifier for diagnostic reporting.

    Returns:
        Validation[NonEmpty[ZeroJaxDomainError], ValidatedShape]: ``Valid`` shape or ``Invalid(NonEmpty)``.
    """
    validated = validate_concrete_shape(dims)
    if isinstance(validated, Valid):
        return Valid(validated.value)
    raw_tuple = tuple(int(d) for d in dims)
    mapped_faults = tuple(
        ShapeBroadcastFault(
            lhs_shape=raw_tuple,
            rhs_shape=(),
            operation=operation,
            detail=err.reason,
        )
        for err in validated.errors.to_tuple()
    )
    return Invalid(NonEmpty(head=mapped_faults[0], tail=mapped_faults[1:]))


def parse_checkpoint_tag(raw: str) -> Result[ZeroJaxDomainError, CheckpointTag]:
    """Validate a ``checkpoint_name`` identifier tag into a ``CheckpointTag`` ``NewType``.

    Args:
        raw: Candidate checkpoint tag string.

    Returns:
        Result[ZeroJaxDomainError, CheckpointTag]: ``Ok(CheckpointTag)`` or ``Err(IrUpstreamDomainFault)``.
    """
    stripped = raw.strip()
    if not stripped or _TAG_PATTERN.match(stripped) is None:
        return Err(
            IrUpstreamDomainFault(
                IdentifierParseError(
                    kind=IdentifierKind.SSA_VALUE_NAME,
                    raw_value=raw,
                    reason="Checkpoint tag must start with ASCII letter/underscore and contain valid identifier characters.",
                )
            )
        )
    return Ok(CheckpointTag(stripped))


def parse_export_platform(raw: str) -> Result[ZeroJaxDomainError, ExportPlatform]:
    """Validate an export lowering platform string into an ``ExportPlatform`` ``NewType``.

    Args:
        raw: Candidate export platform string (e.g. ``"cpu"``, ``"cuda"``, ``"tpu"``, ``"wasm"``).

    Returns:
        Result[ZeroJaxDomainError, ExportPlatform]: ``Ok(ExportPlatform)`` or ``Err(IrUpstreamDomainFault)``.
    """
    normalized = raw.strip().lower()
    if normalized not in _SUPPORTED_EXPORT_PLATFORMS:
        return Err(
            IrUpstreamDomainFault(
                IdentifierParseError(
                    kind=IdentifierKind.DIALECT_DOMAIN,
                    raw_value=raw,
                    reason=f"Unsupported export platform {raw!r}; expected one of {sorted(_SUPPORTED_EXPORT_PLATFORMS)}.",
                )
            )
        )
    return Ok(ExportPlatform(normalized))


__all__ = [
    "CANONICAL_AXIS_INDEX_EQ",
    "CANONICAL_AXIS_INDEX_HASH",
    "CANONICAL_AXIS_INDEX_ORD",
    "CanonicalAxisIndex",
    "CheckpointTag",
    "ExportPlatform",
    "IdentifierKind",
    "IdentifierParseError",
    "MESH_AXIS_NAME_EQ",
    "MESH_AXIS_NAME_HASH",
    "MESH_AXIS_NAME_ORD",
    "MeshAxisName",
    "NODE_ID_EQ",
    "NODE_ID_HASH",
    "NODE_ID_ORD",
    "NON_BOOL_INT_EQ",
    "NON_BOOL_INT_HASH",
    "NON_BOOL_INT_ORD",
    "NON_NEGATIVE_FLOAT_EQ",
    "NON_NEGATIVE_FLOAT_HASH",
    "NON_NEGATIVE_FLOAT_ORD",
    "NON_NEGATIVE_INT_EQ",
    "NON_NEGATIVE_INT_HASH",
    "NON_NEGATIVE_INT_ORD",
    "NodeId",
    "NonBoolInt",
    "NonNegativeFloat",
    "NonNegativeInt",
    "OP_NAME_EQ",
    "OP_NAME_HASH",
    "OP_NAME_ORD",
    "OpName",
    "POSITIVE_INT_EQ",
    "POSITIVE_INT_HASH",
    "POSITIVE_INT_ORD",
    "PositiveInt",
    "SEED_U32_EQ",
    "SEED_U32_HASH",
    "SEED_U32_ORD",
    "SSA_VALUE_NAME_EQ",
    "SSA_VALUE_NAME_HASH",
    "SSA_VALUE_NAME_ORD",
    "SeedU32",
    "SsaValueName",
    "UNIT_INTERVAL_FLOAT_EQ",
    "UNIT_INTERVAL_FLOAT_HASH",
    "UNIT_INTERVAL_FLOAT_ORD",
    "UnitIntervalFloat",
    "VALIDATED_SHAPE_EQ",
    "VALIDATED_SHAPE_HASH",
    "VALIDATED_SHAPE_MONOID",
    "VALIDATED_SHAPE_ORD",
    "ValidatedShape",
    "is_non_bool_int",
    "parse_canonical_axis",
    "parse_checkpoint_tag",
    "parse_export_platform",
    "parse_non_negative_float",
    "parse_non_negative_int",
    "parse_positive_int",
    "parse_seed_u32",
    "parse_unit_interval_float",
    "validate_axis_index",
    "validate_concrete_shape",
    "validate_shape_dims",
]
