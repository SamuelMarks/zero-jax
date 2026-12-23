"""Frontend API routing for ``jax.dtypes`` backed by Tier-0 ``ml_switcheroo_types``."""

from __future__ import annotations

import inspect

from ml_switcheroo_types import (
    DTYPE_COMPLEX_FLOATING,
    DTYPE_EQ,
    DTYPE_FLOATING,
    DTYPE_GENERIC,
    DTYPE_HASH,
    DTYPE_INEXACT,
    DTYPE_INTEGER,
    DTYPE_NUMBER,
    DTYPE_ORD,
    DTYPE_PRETTY,
    DTYPE_SIGNED_INTEGER,
    DTYPE_STR_CODEC,
    DTYPE_UNSIGNED_INTEGER,
    DType,
    Ok,
    parse_dtype_result,
)

from zero_jax._config_internal import config as _internal_config
from zero_jax._types import ArrayLikeSpec, ArrayProtocol, ConfigValue, DTypeSpec, NamedProtocol, PyTree

_FLOAT_INFO: dict[str, tuple[int, float, float, float]] = {
    "bfloat16": (16, 0.0078125, -3.3895313892515355e38, 3.3895313892515355e38),
    "float16": (16, 0.0009765625, -65504.0, 65504.0),
    "float32": (32, 1.1920928955078125e-07, -3.4028234663852886e38, 3.4028234663852886e38),
    "float64": (64, 2.220446049250313e-16, -1.7976931348623157e308, 1.7976931348623157e308),
    "float4_e2m1fn": (4, 0.5, -6.0, 6.0),
    "float6_e2m3fn": (6, 0.125, -7.5, 7.5),
    "float6_e3m2fn": (6, 0.25, -28.0, 28.0),
    "float8_e3m4": (8, 0.0625, -15.5, 15.5),
    "float8_e4m3": (8, 0.125, -448.0, 448.0),
    "float8_e4m3b11fnuz": (8, 0.125, -30.0, 30.0),
    "float8_e4m3fn": (8, 0.125, -448.0, 448.0),
    "float8_e4m3fnuz": (8, 0.125, -240.0, 240.0),
    "float8_e5m2": (8, 0.25, -57344.0, 57344.0),
    "float8_e5m2fnuz": (8, 0.25, -57344.0, 57344.0),
    "float8_e5m3fnu": (8, 0.125, 0.0, 114688.0),
    "float8_e8m0fnu": (8, 1.0, float(2.0**-127), float(2.0**127)),
}

_INT_INFO: dict[str, tuple[int, int, int]] = {
    "int1": (1, -1, 0),
    "uint1": (1, 0, 1),
    "int2": (2, -2, 1),
    "uint2": (2, 0, 3),
    "int4": (4, -8, 7),
    "uint4": (4, 0, 15),
    "int8": (8, -128, 127),
    "uint8": (8, 0, 255),
    "int16": (16, -32768, 32767),
    "uint16": (16, 0, 65535),
    "int32": (32, -2147483648, 2147483647),
    "uint32": (32, 0, 4294967295),
    "int64": (64, -9223372036854775808, 9223372036854775807),
    "uint64": (64, 0, 18446744073709551615),
}

_FLOATING_NAMES: frozenset[str] = frozenset({dt.value for dt in DTYPE_FLOATING} | set(_FLOAT_INFO) | {"floating", "inexact", "number"})
_SIGNED_INT_NAMES: frozenset[str] = frozenset({dt.value for dt in DTYPE_SIGNED_INTEGER} | {"int1", "int2", "signedinteger", "integer", "number"})
_UNSIGNED_INT_NAMES: frozenset[str] = frozenset({dt.value for dt in DTYPE_UNSIGNED_INTEGER} | {"uint1", "uint2", "unsignedinteger", "integer", "number"})
_COMPLEX_NAMES: frozenset[str] = frozenset({dt.value for dt in DTYPE_COMPLEX_FLOATING} | {"bcomplex32", "complex32", "complexfloating", "inexact", "number"})


def _resolve_dtype_name(dtype: DTypeSpec | ConfigValue | PyTree = None) -> str:
    """Resolve a dtype-like object to its normalized lowercase string name via ``ml_switcheroo_types``.

    Args:
        dtype: Input dtype specification or scalar class.

    Returns:
        str: Normalized dtype name string.
    """
    if dtype is None:
        return "float32"
    if inspect.isfunction(dtype):
        return dtype.__name__.lower()
    if isinstance(dtype, DType):
        return str(dtype.value).lower()
    if isinstance(dtype, type):
        if issubclass(dtype, _ExtendedScalar):
            return str(dtype.dtype_name)
        if dtype is float:
            return "float32"
        if dtype is int:
            return "int32"
        if dtype is bool:
            return "bool"
        if dtype is complex:
            return "complex64"
        return dtype.__name__.lower()
    if isinstance(dtype, NamedProtocol):
        return dtype.name.lower()
    if isinstance(dtype, str):
        raw_lower = dtype.strip().lower()
        if raw_lower in ("float8_e4m3fnuz", "float8_e5m2fnuz"):
            return raw_lower
        parsed = parse_dtype_result(raw_lower)
        return parsed.value.value if isinstance(parsed, Ok) else raw_lower
    return str(dtype).lower()


class _ExtendedScalar:
    """Base scalar type representation for extended JAX dtypes."""

    dtype_name: str = "extended"

    def __init__(self, value: int | float | complex = 0) -> None:
        """Initialize an extended scalar value.

        Args:
            value: Numerical scalar value.
        """
        self.value: int | float | complex = value
        self.name: str = self.dtype_name
        parsed = parse_dtype_result(self.dtype_name)
        self.dtype: DType | str = self.dtype_name if self.dtype_name in ("float8_e4m3fnuz", "float8_e5m2fnuz") or not isinstance(parsed, Ok) else parsed.value


class bcomplex32(_ExtendedScalar):
    """32-bit complex scalar type composed of two bfloat16 components."""

    dtype_name = "bcomplex32"


class bfloat16(_ExtendedScalar):
    """bfloat16 floating-point scalar type."""

    dtype_name = "bfloat16"


class complex32(_ExtendedScalar):
    """32-bit complex scalar type composed of two float16 components."""

    dtype_name = "complex32"


class float4_e2m1fn(_ExtendedScalar):
    """4-bit floating-point scalar type (E2M1FN)."""

    dtype_name = "float4_e2m1fn"


class float6_e2m3fn(_ExtendedScalar):
    """6-bit floating-point scalar type (E2M3FN)."""

    dtype_name = "float6_e2m3fn"


class float6_e3m2fn(_ExtendedScalar):
    """6-bit floating-point scalar type (E3M2FN)."""

    dtype_name = "float6_e3m2fn"


class float8_e3m4(_ExtendedScalar):
    """8-bit floating-point scalar type (E3M4)."""

    dtype_name = "float8_e3m4"


class float8_e4m3(_ExtendedScalar):
    """8-bit floating-point scalar type (E4M3)."""

    dtype_name = "float8_e4m3"


class float8_e4m3b11fnuz(_ExtendedScalar):
    """8-bit floating-point scalar type (E4M3B11FNUZ)."""

    dtype_name = "float8_e4m3b11fnuz"


class float8_e4m3fn(_ExtendedScalar):
    """8-bit floating-point scalar type (E4M3FN)."""

    dtype_name = "float8_e4m3fn"


class float8_e4m3fnuz(_ExtendedScalar):
    """8-bit floating-point scalar type (E4M3FNUZ)."""

    dtype_name = "float8_e4m3fnuz"


class float8_e5m2(_ExtendedScalar):
    """8-bit floating-point scalar type (E5M2)."""

    dtype_name = "float8_e5m2"


class float8_e5m2fnuz(_ExtendedScalar):
    """8-bit floating-point scalar type (E5M2FNUZ)."""

    dtype_name = "float8_e5m2fnuz"


class float8_e5m3fnu(_ExtendedScalar):
    """8-bit unsigned floating-point scalar type (E5M3FNU)."""

    dtype_name = "float8_e5m3fnu"


class float8_e8m0fnu(_ExtendedScalar):
    """8-bit block-scale floating-point scalar type (E8M0FNU)."""

    dtype_name = "float8_e8m0fnu"


class int1(_ExtendedScalar):
    """1-bit signed integer scalar type."""

    dtype_name = "int1"


class int2(_ExtendedScalar):
    """2-bit signed integer scalar type."""

    dtype_name = "int2"


class int4(_ExtendedScalar):
    """4-bit signed integer scalar type."""

    dtype_name = "int4"


class uint1(_ExtendedScalar):
    """1-bit unsigned integer scalar type."""

    dtype_name = "uint1"


class uint2(_ExtendedScalar):
    """2-bit unsigned integer scalar type."""

    dtype_name = "uint2"


class uint4(_ExtendedScalar):
    """4-bit unsigned integer scalar type."""

    dtype_name = "uint4"


class extended(_ExtendedScalar):
    """Scalar class for extended dtypes."""

    dtype_name = "extended"


class prng_key(_ExtendedScalar):
    """Scalar class for PRNG Key dtypes."""

    dtype_name = "prng_key"


class finfo:
    """Machine limits for floating-point types."""

    def __init__(self, dtype: DTypeSpec | ConfigValue | PyTree = "float32") -> None:
        """Initialize floating-point machine limit properties for ``dtype``.

        Args:
            dtype: Floating-point dtype or scalar value.
        """
        dtype_str = _resolve_dtype_name(dtype)
        bits, eps, min_val, max_val = _FLOAT_INFO.get(dtype_str, _FLOAT_INFO["float32"])
        self.dtype: str = dtype_str
        self.bits: int = bits
        self.eps: float = eps
        self.min: float = min_val
        self.max: float = max_val
        self.tiny: float = float(2.0 ** (-126 if bits <= 32 else -1022))


class iinfo:
    """Machine limits for integer types."""

    def __init__(self, int_type: DTypeSpec | ConfigValue | PyTree = "int32") -> None:
        """Initialize integer machine limit properties for ``int_type``.

        Args:
            int_type: Integer dtype or scalar value.
        """
        dtype_str = _resolve_dtype_name(int_type)
        bits, min_val, max_val = _INT_INFO.get(dtype_str, _INT_INFO["int32"])
        self.dtype: str = dtype_str
        self.bits: int = bits
        self.min: int = min_val
        self.max: int = max_val


def float0() -> str:
    """Return the symbolic tangent dtype ``"float0"`` for integer/boolean primals.

    Returns:
        str: The ``"float0"`` dtype identifier.
    """
    return "float0"


def canonicalize_dtype(dtype: DTypeSpec = "float32", allow_extended_dtype: bool = False) -> str:
    """Convert a dtype to its canonical JAX dtype string based on x64 configuration.

    Args:
        dtype: Input dtype specification.
        allow_extended_dtype: Whether to allow extended dtypes such as ``prng_key``.

    Returns:
        str: Canonicalized dtype name (e.g. ``"float32"`` or ``"int32"``).
    """
    _ = allow_extended_dtype
    name = _resolve_dtype_name(dtype)
    if _internal_config.jax_enable_x64:
        return name
    if name == "float64":
        return "float32"
    if name == "int64":
        return "int32"
    if name == "uint64":
        return "uint32"
    if name == "complex128":
        return "complex64"
    return name


def issubdtype(arg1: DTypeSpec = "float32", arg2: DTypeSpec = "float32") -> bool:
    """Return ``True`` if ``arg1`` is equal to or a subtype of ``arg2`` in the Tier-0 dtype hierarchy.

    Args:
        arg1: First dtype or category name.
        arg2: Second dtype or category name.

    Returns:
        bool: Whether ``arg1`` is a subdtype of ``arg2``.
    """
    n1 = _resolve_dtype_name(arg1)
    n2 = _resolve_dtype_name(arg2)
    if n1 == n2:
        return True
    if n1 in _FLOATING_NAMES and n2 in ("floating", "inexact", "number", "generic"):
        return True
    if n1 in _SIGNED_INT_NAMES and n2 in ("signedinteger", "integer", "number", "generic"):
        return True
    if n1 in _UNSIGNED_INT_NAMES and n2 in ("unsignedinteger", "integer", "number", "generic"):
        return True
    return bool(n1 in _COMPLEX_NAMES and n2 in ("complexfloating", "inexact", "number", "generic"))


def result_type(*args: ArrayLikeSpec | DTypeSpec | PyTree) -> str:
    """Determine the promoted JAX dtype string for a sequence of values or dtypes.

    Args:
        *args: Input arrays, scalars, or dtype specifications.

    Returns:
        str: Promoted canonical dtype name.
    """
    if not args:
        return "float32"
    rank_order = ["bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "bfloat16", "float16", "float32", "complex64"]
    best_idx = 0
    for item in args:
        if isinstance(item, ArrayProtocol):
            name = _resolve_dtype_name(item.dtype)
        elif isinstance(item, (bool, int, float, complex)):
            name = _resolve_dtype_name(type(item))
        else:
            name = _resolve_dtype_name(item)
        canon = canonicalize_dtype(name)
        if canon in rank_order:
            idx = rank_order.index(canon)
            if idx > best_idx:
                best_idx = idx
    return rank_order[best_idx]


def scalar_type_of(x: ArrayLikeSpec | DTypeSpec | PyTree = 0.0) -> type[bool | int | float | complex]:
    """Return the Python scalar type associated with a JAX value or dtype.

    Args:
        x: Input array, scalar, or dtype specification.

    Returns:
        type[bool | int | float | complex]: Corresponding Python scalar type.
    """
    dtype_str = result_type(x)
    if "complex" in dtype_str:
        return complex
    if "float" in dtype_str or dtype_str == "bfloat16":
        return float
    if "int" in dtype_str:
        return int
    return bool


__all__ = [
    "DTYPE_COMPLEX_FLOATING",
    "DTYPE_EQ",
    "DTYPE_FLOATING",
    "DTYPE_GENERIC",
    "DTYPE_HASH",
    "DTYPE_INEXACT",
    "DTYPE_INTEGER",
    "DTYPE_NUMBER",
    "DTYPE_ORD",
    "DTYPE_PRETTY",
    "DTYPE_SIGNED_INTEGER",
    "DTYPE_STR_CODEC",
    "DTYPE_UNSIGNED_INTEGER",
    "DType",
    "bcomplex32",
    "bfloat16",
    "canonicalize_dtype",
    "complex32",
    "extended",
    "finfo",
    "float0",
    "float4_e2m1fn",
    "float6_e2m3fn",
    "float6_e3m2fn",
    "float8_e3m4",
    "float8_e4m3",
    "float8_e4m3b11fnuz",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float8_e5m3fnu",
    "float8_e8m0fnu",
    "iinfo",
    "int1",
    "int2",
    "int4",
    "issubdtype",
    "parse_dtype_result",
    "prng_key",
    "result_type",
    "scalar_type_of",
    "uint1",
    "uint2",
    "uint4",
]
