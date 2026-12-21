"""Closed algebraic ZeroJaxDomainError sum type, catamorphisms, and JAX boundary projection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypeVar, Union

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_types import (
    Eq,
    Err,
    IrDomainError,
    NonEmpty,
    Pretty,
    Result,
    format_ir_domain_error,
)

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

_R = TypeVar("_R")
_T = TypeVar("_T")

ConcretizationKind: TypeAlias = Literal["bool", "int", "array", "index", "leaked", "general"]


@dataclass(frozen=True, slots=True)
class IrUpstreamDomainFault:
    """Upstream ``ml-switcheroo-ir`` domain failure embedded into ``ZeroJaxDomainError``.

    Attributes:
        error: Closed ``IrDomainError`` variant from ``ml-switcheroo-ir``.
    """

    error: IrDomainError


@dataclass(frozen=True, slots=True)
class CompilerUpstreamDomainFault:
    """Upstream ``ml-switcheroo-compiler`` domain failure embedded into ``ZeroJaxDomainError``.

    Attributes:
        error: Closed ``CompilerDomainError`` variant from ``ml-switcheroo-compiler``.
    """

    error: CompilerDomainError


@dataclass(frozen=True, slots=True)
class ShapeBroadcastFault:
    """Static or eager tensor shape/broadcast mismatch variant of ``ZeroJaxDomainError``.

    Attributes:
        lhs_shape: Left-hand operand shape tuple.
        rhs_shape: Right-hand operand shape tuple.
        operation: Canonical JAX or compiler operation name.
        detail: Human-readable explanation of the shape incompatibility.
    """

    lhs_shape: tuple[int, ...]
    rhs_shape: tuple[int, ...]
    operation: str
    detail: str


@dataclass(frozen=True, slots=True)
class DTypePromotionFault:
    """Element data-type promotion or conversion failure variant of ``ZeroJaxDomainError``.

    Attributes:
        dtypes: Participating dtype identifier strings.
        detail: Human-readable explanation of the dtype failure.
    """

    dtypes: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class AxisBoundsFault:
    """Out-of-bounds or invalid axis index failure variant of ``ZeroJaxDomainError``.

    Attributes:
        axis: Requested integer axis index.
        ndim: Tensor rank against which ``axis`` was validated.
        operation: Operation name where validation failed.
    """

    axis: int
    ndim: int
    operation: str


@dataclass(frozen=True, slots=True)
class PyTreeStructureFault:
    """PyTree arity or container structure mismatch variant of ``ZeroJaxDomainError``.

    Attributes:
        expected_leaves: Expected leaf count.
        actual_leaves: Observed leaf count.
        context: Description of the PyTree operation (e.g. ``"tree_unflatten"``, ``"tree_transpose"``).
    """

    expected_leaves: int
    actual_leaves: int
    context: str


@dataclass(frozen=True, slots=True)
class TracerConcretizationFault:
    """Abstract tracer concretization or leaked tracer fault variant of ``ZeroJaxDomainError``.

    Attributes:
        conversion_kind: Specific concretization target (``"bool"``, ``"int"``, ``"array"``, ``"index"``, ``"leaked"``, ``"general"``).
        detail: Diagnostic explanation of the illegal tracer concretization.
    """

    conversion_kind: ConcretizationKind
    detail: str


@dataclass(frozen=True, slots=True)
class PRNGKeyDisciplineFault:
    """Invalid PRNG key shape, dtype, or unsafe reuse variant of ``ZeroJaxDomainError``.

    Attributes:
        key_shape: Observed PRNG key shape tuple.
        key_dtype: Observed PRNG key dtype string.
        detail: Diagnostic explanation of the PRNG discipline violation.
    """

    key_shape: tuple[int, ...]
    key_dtype: str
    detail: str


@dataclass(frozen=True, slots=True)
class ShardingTopologyFault:
    """Device mesh or ``PartitionSpec`` topology mismatch variant of ``ZeroJaxDomainError``.

    Attributes:
        mesh_axes: Tuple of declared mesh axis names.
        spec_axes: Tuple of requested partition axis names (or ``None`` entries).
        detail: Diagnostic explanation of the sharding error.
    """

    mesh_axes: tuple[str, ...]
    spec_axes: tuple[str | None, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class CheckifyAssertionFault:
    """Functionalized ``checkify`` runtime assertion failure variant of ``ZeroJaxDomainError``.

    Attributes:
        category: Checked error category name (e.g. ``"user"``, ``"nan"``, ``"div"``).
        messages: Non-empty collection of recorded failure messages.
    """

    category: str
    messages: NonEmpty[str]


@dataclass(frozen=True, slots=True)
class BatchZeroJaxFault:
    """Non-empty applicative batch of ``ZeroJaxDomainError`` faults lifted into ``Result``.

    Attributes:
        errors: Non-empty batch of constituent domain errors.
    """

    errors: NonEmpty[ZeroJaxDomainError]


ZeroJaxDomainError: TypeAlias = IrUpstreamDomainFault | CompilerUpstreamDomainFault | ShapeBroadcastFault | DTypePromotionFault | AxisBoundsFault | PyTreeStructureFault | TracerConcretizationFault | PRNGKeyDisciplineFault | ShardingTopologyFault | CheckifyAssertionFault | BatchZeroJaxFault


def fold_zero_jax_error(
    err: ZeroJaxDomainError,
    *,
    on_ir: Callable[[IrUpstreamDomainFault], _R],
    on_compiler: Callable[[CompilerUpstreamDomainFault], _R],
    on_shape: Callable[[ShapeBroadcastFault], _R],
    on_dtype: Callable[[DTypePromotionFault], _R],
    on_axis: Callable[[AxisBoundsFault], _R],
    on_pytree: Callable[[PyTreeStructureFault], _R],
    on_tracer: Callable[[TracerConcretizationFault], _R],
    on_prng: Callable[[PRNGKeyDisciplineFault], _R],
    on_sharding: Callable[[ShardingTopologyFault], _R],
    on_checkify: Callable[[CheckifyAssertionFault], _R],
    on_batch: Callable[[BatchZeroJaxFault], _R],
) -> _R:
    """Exhaustively fold a closed ``ZeroJaxDomainError`` value into ``_R``.

    Static union exhaustiveness is enforced by narrowing the first ten variants and
    passing the remaining statically narrowed ``BatchZeroJaxFault`` directly to ``on_batch``.

    Args:
        err: Closed ``ZeroJaxDomainError`` value to fold.
        on_ir: Handler for ``IrUpstreamDomainFault``.
        on_compiler: Handler for ``CompilerUpstreamDomainFault``.
        on_shape: Handler for ``ShapeBroadcastFault``.
        on_dtype: Handler for ``DTypePromotionFault``.
        on_axis: Handler for ``AxisBoundsFault``.
        on_pytree: Handler for ``PyTreeStructureFault``.
        on_tracer: Handler for ``TracerConcretizationFault``.
        on_prng: Handler for ``PRNGKeyDisciplineFault``.
        on_sharding: Handler for ``ShardingTopologyFault``.
        on_checkify: Handler for ``CheckifyAssertionFault``.
        on_batch: Handler for ``BatchZeroJaxFault``.

    Returns:
        _R: Result produced by the matching variant eliminator.
    """
    if isinstance(err, IrUpstreamDomainFault):
        return on_ir(err)
    if isinstance(err, CompilerUpstreamDomainFault):
        return on_compiler(err)
    if isinstance(err, ShapeBroadcastFault):
        return on_shape(err)
    if isinstance(err, DTypePromotionFault):
        return on_dtype(err)
    if isinstance(err, AxisBoundsFault):
        return on_axis(err)
    if isinstance(err, PyTreeStructureFault):
        return on_pytree(err)
    if isinstance(err, TracerConcretizationFault):
        return on_tracer(err)
    if isinstance(err, PRNGKeyDisciplineFault):
        return on_prng(err)
    if isinstance(err, ShardingTopologyFault):
        return on_sharding(err)
    if isinstance(err, CheckifyAssertionFault):
        return on_checkify(err)
    return on_batch(err)


def format_zero_jax_error(err: ZeroJaxDomainError) -> str:
    """Render any ``ZeroJaxDomainError`` variant into a deterministic human-readable diagnostic.

    Args:
        err: Closed algebraic error value.

    Returns:
        str: Formatted diagnostic string.
    """
    return fold_zero_jax_error(
        err,
        on_ir=lambda f: f"IrUpstreamDomainFault({format_ir_domain_error(f.error)})",
        on_compiler=lambda f: f"CompilerUpstreamDomainFault({format_compiler_domain_error(f.error)})",
        on_shape=lambda f: f"ShapeBroadcastFault(op={f.operation}, lhs={f.lhs_shape}, rhs={f.rhs_shape}): {f.detail}",
        on_dtype=lambda f: f"DTypePromotionFault(dtypes={f.dtypes}): {f.detail}",
        on_axis=lambda f: f"AxisBoundsFault(op={f.operation}, axis={f.axis}, ndim={f.ndim})",
        on_pytree=lambda f: f"PyTreeStructureFault(Mismatch in leaves in {f.context}: expected {f.expected_leaves}, got {f.actual_leaves})",
        on_tracer=lambda f: f"TracerConcretizationFault(kind={f.conversion_kind}): {f.detail}",
        on_prng=lambda f: f"PRNGKeyDisciplineFault(shape={f.key_shape}, dtype={f.key_dtype}): {f.detail}",
        on_sharding=lambda f: f"ShardingTopologyFault(mesh={f.mesh_axes}, spec={f.spec_axes}): {f.detail}",
        on_checkify=lambda f: f"CheckifyAssertionFault(category={f.category}): {'; '.join(f.messages.to_tuple())}",
        on_batch=lambda f: f"BatchZeroJaxFault({len(f.errors)}): " + " | ".join(format_zero_jax_error(sub) for sub in f.errors.to_tuple()),
    )


def _map_tracer_fault_to_exception(fault: TracerConcretizationFault) -> Exception:
    """Project a ``TracerConcretizationFault`` onto its specific upstream ``jax.errors`` exception class.

    Args:
        fault: Tracer concretization fault variant.

    Returns:
        Exception: Matching ``zero_jax.errors`` exception instance.
    """
    msg = format_zero_jax_error(fault)
    if fault.conversion_kind == "bool":
        return TracerBoolConversionError(msg)
    if fault.conversion_kind == "int":
        return TracerIntegerConversionError(msg)
    if fault.conversion_kind == "array":
        return TracerArrayConversionError(msg)
    if fault.conversion_kind == "index":
        return NonConcreteBooleanIndexError(msg)
    if fault.conversion_kind == "leaked":
        return UnexpectedTracerError(msg)
    return ConcretizationTypeError(msg)


def to_jax_exception(err: ZeroJaxDomainError) -> Exception:
    """Project a pure ``ZeroJaxDomainError`` value onto an upstream-compatible JAX Python exception.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        Exception: Canonical JAX boundary exception ready to be raised at an imperative API edge.
    """
    return fold_zero_jax_error(
        err,
        on_ir=lambda f: JAXTypeError(format_zero_jax_error(f)),
        on_compiler=lambda f: JAXTypeError(format_zero_jax_error(f)),
        on_shape=lambda f: ValueError(format_zero_jax_error(f)),
        on_dtype=lambda f: JAXTypeError(format_zero_jax_error(f)),
        on_axis=lambda f: JAXIndexError(format_zero_jax_error(f)),
        on_pytree=lambda f: ValueError(format_zero_jax_error(f)),
        on_tracer=_map_tracer_fault_to_exception,
        on_prng=lambda f: KeyReuseError(format_zero_jax_error(f)),
        on_sharding=lambda f: ValueError(format_zero_jax_error(f)),
        on_checkify=lambda f: RuntimeError(f.messages.head),
        on_batch=lambda f: to_jax_exception(f.errors.head),
    )


def raise_jax_boundary(res: Result[ZeroJaxDomainError, _T]) -> _T:
    """Unwrap an ``Ok`` result or raise the projected JAX boundary exception for ``Err``.

    Args:
        res: Pure ``Result[ZeroJaxDomainError, _T]`` computation outcome.

    Returns:
        _T: Unwrapped ``Ok`` payload.

    Raises:
        Exception: Upstream-compatible JAX exception projected from ``res.error``.
    """
    if isinstance(res, Err):
        raise to_jax_exception(res.error)
    return res.value


ZERO_JAX_ERROR_EQ: Eq[ZeroJaxDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_JAX_ERROR_PRETTY: Pretty[ZeroJaxDomainError] = Pretty(render=format_zero_jax_error)

__all__ = [
    "AxisBoundsFault",
    "BatchZeroJaxFault",
    "CheckifyAssertionFault",
    "CompilerUpstreamDomainFault",
    "ConcretizationKind",
    "DTypePromotionFault",
    "IrUpstreamDomainFault",
    "PRNGKeyDisciplineFault",
    "PyTreeStructureFault",
    "ShapeBroadcastFault",
    "ShardingTopologyFault",
    "TracerConcretizationFault",
    "ZERO_JAX_ERROR_EQ",
    "ZERO_JAX_ERROR_PRETTY",
    "ZeroJaxDomainError",
    "fold_zero_jax_error",
    "format_zero_jax_error",
    "raise_jax_boundary",
    "to_jax_exception",
]
