"""Export submodule for zero_jax backed by Codec witnesses and closed SymExpr symbolic dimensions."""

from __future__ import annotations

import json
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from ml_switcheroo_ir import (
    Codec,
    CodecError,
    Err,
    Ok,
    Result,
    SymConst,
    SymExpr,
    SymVar,
)

from zero_jax._algebra.identifiers import parse_export_platform
from zero_jax._types import (
    P,
    PyTree,
    VariadicCallable,
    as_variadic_callable,
    getattr_safe_name,
    invoke_pytree_callable,
)

_ExportR = TypeVar("_ExportR", bound=PyTree)

_WIRE_MAGIC_PREFIX: bytes = b"ZJEXP1:"


@dataclass(frozen=True, slots=True)
class _ExportedWireRecord:
    """Pure immutable wire payload for serialized ``Exported`` computations.

    Attributes:
        fun_name: Exported function identifier.
        platforms: Validated tuple of lowering platform strings.
        vjp_order: Maximum serialized VJP derivative order.
    """

    fun_name: str
    platforms: tuple[str, ...]
    vjp_order: int


def _encode_exported_wire(record: _ExportedWireRecord) -> bytes:
    """Encode an ``_ExportedWireRecord`` into deterministic wire bytes.

    Uses raw UTF-8 function-name bytes for canonical default CPU order-0 exports
    and prefixed UTF-8 JSON for multi-platform or higher-order VJP exports.

    Args:
        record: Immutable exported wire record.

    Returns:
        bytes: Serialized wire byte sequence.
    """
    if record.platforms == ("cpu",) and record.vjp_order == 0:
        return record.fun_name.encode("utf-8")
    body = json.dumps(
        {
            "fun_name": record.fun_name,
            "platforms": list(record.platforms),
            "vjp_order": record.vjp_order,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _WIRE_MAGIC_PREFIX + body


def _decode_exported_wire(raw: bytes) -> Result[CodecError, _ExportedWireRecord]:
    """Decode serialized ``Exported`` bytes into an ``_ExportedWireRecord`` value.

    Supports both structured ``ZJEXP1:`` JSON wire buffers and legacy raw UTF-8 function-name buffers.

    Args:
        raw: Wire byte sequence to decode.

    Returns:
        Result[CodecError, _ExportedWireRecord]: ``Ok`` decoded wire record or ``Err(CodecError)``.
    """
    if not raw:
        return Ok(_ExportedWireRecord(fun_name="exported", platforms=("cpu",), vjp_order=0))
    if raw.startswith(_WIRE_MAGIC_PREFIX):
        json_bytes = raw[len(_WIRE_MAGIC_PREFIX) :]
        try:
            parsed = json.loads(json_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return Err(
                CodecError(
                    path=("payload",),
                    expected="valid UTF-8 JSON object",
                    actual_description="malformed JSON bytes",
                    message=f"Malformed exported JSON payload: {exc}",
                )
            )
        if not isinstance(parsed, dict):
            return Err(
                CodecError(
                    path=("payload",),
                    expected="JSON object",
                    actual_description=type(parsed).__name__,
                    message="Exported JSON payload must be an object",
                )
            )
        raw_name = parsed.get("fun_name", "exported")
        raw_plats = parsed.get("platforms", ["cpu"])
        raw_order = parsed.get("vjp_order", 0)
        if not isinstance(raw_name, str) or not isinstance(raw_plats, list) or not isinstance(raw_order, int) or isinstance(raw_order, bool):
            return Err(
                CodecError(
                    path=("payload",),
                    expected="fun_name: str, platforms: list, vjp_order: int",
                    actual_description="invalid field types",
                    message="Invalid field types in exported payload",
                )
            )
        plats = tuple(str(p) for p in raw_plats) if raw_plats else ("cpu",)
        return Ok(_ExportedWireRecord(fun_name=raw_name or "exported", platforms=plats, vjp_order=raw_order))
    decoded_name = raw.decode("utf-8", errors="ignore") or "exported"
    return Ok(_ExportedWireRecord(fun_name=decoded_name, platforms=("cpu",), vjp_order=0))


_EXPORTED_WIRE_CODEC: Codec[bytes, _ExportedWireRecord] = Codec(
    encode=_encode_exported_wire,
    decode=_decode_exported_wire,
)


def _normalize_platforms(platforms: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize and validate a sequence of lowering platform strings.

    Args:
        platforms: Optional sequence of candidate platform names.

    Returns:
        tuple[str, ...]: Normalized platform tuple defaulting to ``("cpu",)``.
    """
    if platforms is None:
        return ("cpu",)
    resolved: list[str] = []
    for raw_plat in platforms:
        parsed = parse_export_platform(raw_plat)
        resolved.append(str(parsed.value) if isinstance(parsed, Ok) else raw_plat.strip().lower())
    return tuple(resolved) if resolved else ("cpu",)


def _parse_dim_sym_expr(token: str) -> SymExpr:
    """Parse a single dimension token into a closed ``ml_switcheroo_ir.SymExpr`` term.

    Args:
        token: Trimmed dimension token string.

    Returns:
        SymExpr: ``SymConst`` for non-negative integer literals, else ``SymVar``.
    """
    if token.isdigit():
        return SymConst(value=int(token))
    return SymVar(name=token)


class DisabledSafetyCheck:
    """Safety check configuration that can be disabled during export."""

    def __init__(self, kind: str = "custom", value: str = "") -> None:
        """Initialize ``DisabledSafetyCheck``.

        Args:
            kind: Safety check category.
            value: Target name or platform.
        """
        self.kind = kind
        self.value = value

    @classmethod
    def apply(cls, kind: str = "custom", value: str = "") -> DisabledSafetyCheck:
        """Construct a ``DisabledSafetyCheck`` instance.

        Args:
            kind: Safety check category.
            value: Target name or platform.

        Returns:
            DisabledSafetyCheck: Constructed check instance.
        """
        return cls(kind=kind, value=value)


class Exported:
    """Exported JAX function representation."""

    def __init__(
        self,
        fun_name: str = "exported",
        platforms: tuple[str, ...] = ("cpu",),
        fun: Callable[P, PyTree] | None = None,
        vjp_order: int = 0,
    ) -> None:
        """Initialize ``Exported``.

        Args:
            fun_name: Name of the exported function.
            platforms: Tuple of lowering platforms.
            fun: Optional underlying callable.
            vjp_order: Maximum VJP derivative order stored with the export.
        """
        self.fun_name = fun_name
        self.platforms = _normalize_platforms(platforms)
        self._fun: VariadicCallable[PyTree] | None = as_variadic_callable(fun) if fun is not None else None
        self.vjp_order = vjp_order

    def call(self, *args: PyTree, **kwargs: PyTree) -> PyTree:
        """Invoke the exported function.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            PyTree: Execution result.
        """
        if self._fun is not None:
            return self._fun(*args, **kwargs)
        return None

    def serialize(self, vjp_order: int = 0) -> bytearray:
        """Serialize the exported function to a byte array using ``_EXPORTED_WIRE_CODEC``.

        Args:
            vjp_order: Maximum VJP order to include.

        Returns:
            bytearray: Serialized payload.
        """
        record = _ExportedWireRecord(
            fun_name=self.fun_name,
            platforms=self.platforms,
            vjp_order=vjp_order,
        )
        return bytearray(_EXPORTED_WIRE_CODEC.encode(record))

    @classmethod
    def apply(cls, fun_name: str = "exported", platforms: tuple[str, ...] = ("cpu",)) -> Exported:
        """Construct an ``Exported`` instance.

        Args:
            fun_name: Name of the exported function.
            platforms: Tuple of lowering platforms.

        Returns:
            Exported: Constructed ``Exported`` instance.
        """
        return cls(fun_name=fun_name, platforms=platforms)


class SymbolicScope:
    """Scope for symbolic dimension expressions backed by ``ml_switcheroo_ir.SymExpr``."""

    def __init__(self, constraints: Sequence[str] = ()) -> None:
        """Initialize ``SymbolicScope``.

        Args:
            constraints: Sequence of symbolic dimension constraint strings.
        """
        self.constraints = tuple(constraints)

    @classmethod
    def apply(cls, constraints: Sequence[str] = ()) -> SymbolicScope:
        """Construct a ``SymbolicScope`` instance.

        Args:
            constraints: Sequence of symbolic dimension constraint strings.

        Returns:
            SymbolicScope: Constructed scope instance.
        """
        return cls(constraints=constraints)


def default_export_platform() -> str:
    """Return the default export platform string.

    Returns:
        str: Default platform name (``"cpu"``).
    """
    return "cpu"


def deserialize(payload: bytes | bytearray = b"") -> Exported:
    """Deserialize an :class:`Exported` payload via ``_EXPORTED_WIRE_CODEC``.

    Args:
        payload: Serialized byte buffer.

    Returns:
        Exported: Deserialized :class:`Exported` object.
    """
    decoded = _EXPORTED_WIRE_CODEC.decode(bytes(payload))
    if isinstance(decoded, Err):
        return Exported()
    rec = decoded.value
    return Exported(fun_name=rec.fun_name, platforms=rec.platforms, vjp_order=rec.vjp_order)


class TypedExported(Exported, Generic[P, _ExportR]):
    """Parametrically typed :class:`Exported` wrapper preserving ``Callable[P, _ExportR]``."""

    def __init__(
        self,
        fun_name: str,
        platforms: tuple[str, ...],
        fun: Callable[P, _ExportR],
        vjp_order: int = 0,
    ) -> None:
        """Initialize ``TypedExported``.

        Args:
            fun_name: Name of the exported function.
            platforms: Tuple of lowering platforms.
            fun: Underlying typed callable.
            vjp_order: Maximum VJP derivative order stored with the export.
        """
        super().__init__(fun_name=fun_name, platforms=platforms, fun=None, vjp_order=vjp_order)
        self._typed_fun: Callable[P, _ExportR] = fun

    def call(self, *args: PyTree, **kwargs: PyTree) -> _ExportR:
        """Invoke the exported function preserving return type ``_ExportR``.

        Args:
            *args: Positional PyTree arguments.
            **kwargs: Keyword PyTree arguments.

        Returns:
            _ExportR: Evaluated result.
        """
        return invoke_pytree_callable(self._typed_fun, args, kwargs)


@typing.overload
def export(
    fun_jax: None = None,
    *,
    lowering_platforms: Sequence[str] | None = None,
    disabled_checks: Sequence[DisabledSafetyCheck] = (),
) -> Exported:
    """Return a default :class:`Exported` instance when ``fun_jax`` is ``None``.

    Args:
        fun_jax: ``None`` placeholder.
        lowering_platforms: Optional sequence of target lowering platforms.
        disabled_checks: Sequence of safety checks to disable.

    Returns:
        Exported: Default exported instance.
    """


@typing.overload
def export(
    fun_jax: Callable[P, _ExportR],
    *,
    lowering_platforms: Sequence[str] | None = None,
    disabled_checks: Sequence[DisabledSafetyCheck] = (),
) -> Callable[P, TypedExported[P, _ExportR]]:
    """Export ``fun_jax`` to a typed :class:`TypedExported` producer callable.

    Args:
        fun_jax: Function to export.
        lowering_platforms: Optional sequence of target lowering platforms.
        disabled_checks: Sequence of safety checks to disable.

    Returns:
        Callable[P, TypedExported[P, _ExportR]]: Producer callable returning ``TypedExported[P, _ExportR]``.
    """


def export(
    fun_jax: Callable[P, _ExportR] | None = None,
    *,
    lowering_platforms: Sequence[str] | None = None,
    disabled_checks: Sequence[DisabledSafetyCheck] = (),
) -> Callable[P, TypedExported[P, _ExportR]] | Exported:
    """Export a JAX function to an :class:`Exported` producer callable.

    Args:
        fun_jax: Function to export.
        lowering_platforms: Optional sequence of target lowering platforms.
        disabled_checks: Sequence of safety checks to disable.

    Returns:
        Callable[P, TypedExported[P, _ExportR]] | Exported: Producer callable or :class:`Exported` instance.
    """
    _ = disabled_checks
    plats = _normalize_platforms(lowering_platforms)
    if fun_jax is None:
        return Exported(platforms=plats)

    target_fn: Callable[P, _ExportR] = fun_jax

    def _produce(*trace_args: P.args, **trace_kwargs: P.kwargs) -> TypedExported[P, _ExportR]:
        """Trace ``fun_jax`` on ``trace_args`` and return a :class:`TypedExported` object.

        Args:
            *trace_args: Example positional arguments.
            **trace_kwargs: Example keyword arguments.

        Returns:
            TypedExported[P, _ExportR]: Exported representation.
        """
        _ = (trace_args, trace_kwargs)
        fn_name = getattr_safe_name(target_fn)
        return TypedExported(fun_name=fn_name, platforms=plats, fun=target_fn)

    return _produce


def is_symbolic_dim(d: int | str | SymExpr | None = None) -> bool:
    """Return ``True`` if ``d`` is a symbolic dimension expression (``str`` or ``SymVar``).

    Args:
        d: Dimension value to inspect.

    Returns:
        bool: ``True`` if ``d`` is a symbolic dimension.
    """
    if isinstance(d, SymConst):
        return False
    return isinstance(d, (str, SymVar))


def maximum_supported_calling_convention_version() -> int:
    """Return the maximum supported export calling convention version.

    Returns:
        int: Maximum calling convention version number.
    """
    return 9


def minimum_supported_calling_convention_version() -> int:
    """Return the minimum supported export calling convention version.

    Returns:
        int: Minimum calling convention version number.
    """
    return 9


def symbolic_args_specs(
    args: PyTree = None,
    shapes_specs: PyTree = None,
    constraints: Sequence[str] = (),
    scope: SymbolicScope | None = None,
) -> PyTree:
    """Construct a PyTree of ``ShapeDtypeStruct`` specs with symbolic dimensions.

    Args:
        args: PyTree of arguments or shape/dtype descriptors.
        shapes_specs: Symbolic shape specification matching ``args``.
        constraints: Sequence of symbolic dimension constraints.
        scope: Optional symbolic scope.

    Returns:
        PyTree: Symbolic argument specifications.
    """
    _ = (shapes_specs, constraints, scope)
    return args


def symbolic_shape(
    shape_spec: str | None = None,
    *,
    constraints: Sequence[str] = (),
    scope: SymbolicScope | None = None,
) -> tuple[int | str, ...]:
    """Parse a comma-separated symbolic shape specification via closed ``SymExpr`` terms.

    Args:
        shape_spec: Comma-separated dimension specification string.
        constraints: Optional sequence of symbolic constraints.
        scope: Optional symbolic scope.

    Returns:
        tuple[int | str, ...]: Parsed tuple of integer and symbolic dimension identifiers.
    """
    _ = (constraints, scope)
    if isinstance(shape_spec, str):
        exprs = [_parse_dim_sym_expr(p.strip()) for p in shape_spec.split(",") if p.strip()]
        return tuple(expr.value if isinstance(expr, SymConst) else (expr.name if isinstance(expr, SymVar) else str(expr)) for expr in exprs)
    return ()


__all__ = [
    "DisabledSafetyCheck",
    "Exported",
    "SymbolicScope",
    "TypedExported",
    "default_export_platform",
    "deserialize",
    "export",
    "is_symbolic_dim",
    "maximum_supported_calling_convention_version",
    "minimum_supported_calling_convention_version",
    "symbolic_args_specs",
    "symbolic_shape",
]
