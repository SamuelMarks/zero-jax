"""Validated NewType domain identifiers and total smart constructors for zero-jax."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_ir import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    Ok,
    OpName,
    Result,
    SsaValueName,
    Valid,
    Validation,
    is_non_bool_int,
)

from zero_jax._algebra.errors import (
    AxisBoundsFault,
    IrUpstreamDomainFault,
    ShapeBroadcastFault,
    ZeroJaxDomainError,
)

CanonicalAxisIndex = NewType("CanonicalAxisIndex", int)
ValidatedShape = NewType("ValidatedShape", tuple[int, ...])
CheckpointTag = NewType("CheckpointTag", str)
ExportPlatform = NewType("ExportPlatform", str)

_TAG_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_./:-]*$")
_SUPPORTED_EXPORT_PLATFORMS: frozenset[str] = frozenset({"cpu", "cuda", "gpu", "rocm", "tpu", "wasm", "webgpu"})


def validate_axis_index(
    axis: int,
    ndim: int,
    operation: str = "axis",
) -> Result[ZeroJaxDomainError, CanonicalAxisIndex]:
    """Validate and canonicalize a signed axis index into ``[0, ndim)`` rejecting booleans.

    Args:
        axis: Candidate signed integer axis index.
        ndim: Non-negative tensor rank.
        operation: Operation identifier for diagnostic reporting.

    Returns:
        Result[ZeroJaxDomainError, CanonicalAxisIndex]: ``Ok`` canonical non-negative axis or ``Err``.
    """
    if not is_non_bool_int(axis) or not is_non_bool_int(ndim) or ndim <= 0:
        return Err(AxisBoundsFault(axis=int(axis), ndim=int(ndim), operation=operation))
    normalized = axis if axis >= 0 else ndim + axis
    if normalized < 0 or normalized >= ndim:
        return Err(AxisBoundsFault(axis=axis, ndim=ndim, operation=operation))
    return Ok(CanonicalAxisIndex(normalized))


def validate_shape_dims(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroJaxDomainError], ValidatedShape]:
    """Applicatively validate every dimension in ``dims``, accumulating all errors in ``NonEmpty``.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation identifier for diagnostic reporting.

    Returns:
        Validation[NonEmpty[ZeroJaxDomainError], ValidatedShape]: ``Valid`` shape or ``Invalid(NonEmpty)``.
    """
    faults: list[ZeroJaxDomainError] = []
    cleaned: list[int] = []
    raw_tuple = tuple(int(d) for d in dims)
    for idx, dim in enumerate(dims):
        if not is_non_bool_int(dim):
            faults.append(
                ShapeBroadcastFault(
                    lhs_shape=raw_tuple,
                    rhs_shape=(),
                    operation=operation,
                    detail=f"Dimension[{idx}] must be a non-boolean int, got boolean {dim!r}",
                )
            )
        elif dim < 0:
            faults.append(
                ShapeBroadcastFault(
                    lhs_shape=raw_tuple,
                    rhs_shape=(),
                    operation=operation,
                    detail=f"Dimension[{idx}] must be non-negative, got {dim}",
                )
            )
        else:
            cleaned.append(dim)
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedShape(tuple(cleaned)))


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
    "CanonicalAxisIndex",
    "CheckpointTag",
    "ExportPlatform",
    "MeshAxisName",
    "NodeId",
    "OpName",
    "SsaValueName",
    "ValidatedShape",
    "parse_checkpoint_tag",
    "parse_export_platform",
    "validate_axis_index",
    "validate_shape_dims",
]
