"""NumPy scalar type hierarchy and dtype helpers for zero_jax."""

from __future__ import annotations

import builtins
from collections.abc import Callable

import ml_switcheroo_compiler as _ml_switcheroo_compiler
from ml_switcheroo_compiler import Tensor
from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import TensorConfig as _TensorConfig
from ml_switcheroo_types import (
    DTYPE_COMPLEX_FLOATING,
    DTYPE_EQ,
    DTYPE_FLOATING,
    DTYPE_HASH,
    DTYPE_INEXACT,
    DTYPE_INTEGER,
    DTYPE_NUMBER,
    DTYPE_ORD,
    DTYPE_STR_CODEC,
    parse_dtype_result,
)
from ml_switcheroo_types import (
    DType as _DType,
)
from ml_switcheroo_types import (
    Ok as _Ok,
)

import zero_jax._compiler_proxy_ops as ops
from zero_jax._proxy._canonical import _resolve_cast_dtype
from zero_jax._types import (
    ArrayLikeSpec,
    ArrayProtocol,
    CompilerDType,
    ConfigValue,
    DType,
    DTypeSpec,
    PrecisionType,
    PyTree,
    VariadicCallable,
)
from zero_jax.dtypes import finfo as _DtypesFInfo
from zero_jax.dtypes import iinfo as _DtypesIInfo
from zero_jax.numpy._ndarray import _to_tensor, _wrap, ndarray
from zero_jax.numpy.tensor_utils import to_array as _to_array


class _ExtendedDType(str):
    """Distinct dtype descriptor and scalar constructor for extended sub-byte, FP8, and 32-bit complex types."""

    name: str
    storage_dtype: _DType
    canonical_dtype: _DType

    def __new__(cls, name: str, storage_dtype: _DType) -> _ExtendedDType:
        """Create a new ``_ExtendedDType`` instance backed by Tier-0 ``ml_switcheroo_types.DType``.

        Args:
            name: Canonical extended dtype name.
            storage_dtype: Backing compiler storage ``DType``.

        Returns:
            _ExtendedDType: Initialized extended dtype descriptor.
        """
        obj = super().__new__(cls, storage_dtype.value)
        obj.name = name
        obj.storage_dtype = storage_dtype
        parsed = parse_dtype_result(name)
        obj.canonical_dtype = parsed.value if isinstance(parsed, _Ok) else storage_dtype
        return obj

    def __call__(self, x: ArrayLikeSpec = 0) -> ndarray:
        """Construct a 0-D (or shaped) ``ndarray`` using this extended dtype's storage representation.

        Args:
            x: Scalar or array-like input value.

        Returns:
            ndarray: Array cast to ``storage_dtype``.
        """
        from zero_jax.numpy._creation import array

        return array(x, dtype=self.storage_dtype)


bool = _DType.Bool
bool_ = _DType.Bool
bcomplex32 = _ExtendedDType("bcomplex32", _DType.Complex64)
complex32 = _ExtendedDType("complex32", _DType.Complex64)
complex128 = _DType.Complex128
complex64 = _DType.Complex64
complex_ = _DType.Complex128
float16 = _DType.Float16
bfloat16 = _DType.BFloat16
float4_e2m1fn = _ExtendedDType("float4_e2m1fn", _DType.Float16)
float6_e2m3fn = _ExtendedDType("float6_e2m3fn", _DType.Float16)
float6_e3m2fn = _ExtendedDType("float6_e3m2fn", _DType.Float16)
float8_e3m4 = _ExtendedDType("float8_e3m4", _DType.Float16)
float8_e4m3 = _ExtendedDType("float8_e4m3", _DType.Float16)
float8_e4m3b11fnuz = _ExtendedDType("float8_e4m3b11fnuz", _DType.Float16)
float8_e4m3fn = _ExtendedDType("float8_e4m3fn", _DType.Float16)
float8_e4m3fnuz = _ExtendedDType("float8_e4m3fnuz", _DType.Float16)
float8_e5m2 = _ExtendedDType("float8_e5m2", _DType.Float16)
float8_e5m2fnuz = _ExtendedDType("float8_e5m2fnuz", _DType.Float16)
float8_e5m3fnu = _ExtendedDType("float8_e5m3fnu", _DType.Float16)
float8_e8m0fnu = _ExtendedDType("float8_e8m0fnu", _DType.Float32)
float32 = _DType.Float32
float64 = _DType.Float64
float_ = _DType.Float64
int16 = _DType.Int16
int32 = _DType.Int32
int64 = _DType.Int64
int8 = _DType.Int8
int4 = _ExtendedDType("int4", _DType.Int8)
int2 = _ExtendedDType("int2", _DType.Int8)
int1 = _ExtendedDType("int1", _DType.Int8)
int_ = _DType.Int64
uint16 = _ExtendedDType("uint16", _DType.Int16)
uint32 = _DType.UInt32
uint64 = _ExtendedDType("uint64", _DType.Int64)
uint8 = _DType.UInt8
uint2 = _ExtendedDType("uint2", _DType.UInt8)
uint1 = _ExtendedDType("uint1", _DType.UInt8)
double = float64
single = float32
csingle = complex64
cdouble = complex128


class generic:
    """generic."""


class number(generic):
    """number."""


class integer(number):
    """integer."""


class signedinteger(integer):
    """signedinteger."""


class unsignedinteger(integer):
    """unsignedinteger."""


class inexact(number):
    """inexact."""


class floating(inexact):
    """floating."""


class complexfloating(inexact):
    """complexfloating."""


class flexible(generic):
    """flexible."""


class character(flexible):
    """character."""


class object_(generic):
    """object_."""


class ComplexWarning(Warning):
    """Warning raised when casting a complex dtype to a real dtype."""

    def __init__(self, message: str = "Casting complex values to real discards the imaginary part") -> None:
        """Initialize ``ComplexWarning``.

        Args:
            message: Warning message string.
        """
        super().__init__(message)
        self.message: str = str(message)


def dtype(
    value: DTypeSpec | ArrayLikeSpec,
    names: ArrayLikeSpec = None,
    *,
    module: ArrayLikeSpec = None,
    qualname: ArrayLikeSpec = None,
    type: ArrayLikeSpec = None,
    start: int = 1,
) -> CompilerDType | DTypeSpec | ArrayLikeSpec:
    """Create a data type object.

    Args:
        value: Object to be converted to a data type object.
        names: Optional.
        module: Optional.
        qualname: Optional.
        type: Optional.
        start: Optional.

    Returns:
        CompilerDType | DTypeSpec | ArrayLikeSpec: A new dtype object.
    """
    _ = (names, module, qualname, type, start)
    if isinstance(value, _DType):
        return value
    name_str = value if isinstance(value, str) else (value.__name__ if isinstance(value, builtins.type) else str(value))
    parsed = parse_dtype_result(name_str)
    if isinstance(parsed, _Ok):
        return parsed.value
    return value


def finfo(dtype: DTypeSpec) -> _DtypesFInfo:
    """Machine limits for floating point types.

    Args:
        dtype: The kind of floating point data-type.

    Returns:
        _DtypesFInfo: Machine limits.
    """
    return _DtypesFInfo(dtype)


def iinfo(int_type: DTypeSpec | ArrayLikeSpec) -> _DtypesIInfo:
    """Machine limits for integer types.

    Args:
        int_type: The kind of integer data type.

    Returns:
        _DtypesIInfo: Machine limits.
    """
    return _DtypesIInfo(int_type)


def can_cast(from_: DTypeSpec | ArrayLikeSpec, to: DTypeSpec | ArrayLikeSpec, casting: str = "safe") -> builtins.bool:
    """Returns True if cast between data types can occur according to the casting rule.

    Args:
        from_: Source type.
        to: Destination type.
        casting: Casting rule.

    Returns:
        bool: True if cast can occur.
    """
    f_arg: OpValue = _resolve_cast_dtype(from_) if not isinstance(from_, (Tensor, ndarray)) else _to_tensor(from_)
    t_arg: OpValue = _resolve_cast_dtype(to) if not isinstance(to, (Tensor, ndarray)) else _to_tensor(to)
    return _safe_bool(ops.can_cast(f_arg, t_arg, casting=casting))


def promote_types(type1: DTypeSpec | ArrayLikeSpec, type2: DTypeSpec | ArrayLikeSpec) -> CompilerDType | str:
    """Execute ``promote_types``.

    Args:
        type1: Input parameter ``type1``.
        type2: Input parameter ``type2``.

    Returns:
        CompilerDType | str: The operation result.
    """
    t1 = _resolve_cast_dtype(type1) if not isinstance(type1, (Tensor, ndarray)) else _to_tensor(type1).dtype
    t2 = _resolve_cast_dtype(type2) if not isinstance(type2, (Tensor, ndarray)) else _to_tensor(type2).dtype
    raw = ops.promote_types(t1, t2)
    return raw if isinstance(raw, (_DType, str)) else _resolve_cast_dtype(str(raw))


def result_type(*arrays_and_dtypes: DTypeSpec | ArrayLikeSpec) -> CompilerDType | str:
    """Execute ``result_type``.

    Args:
        *arrays_and_dtypes: Input parameter ``arrays_and_dtypes``.

    Returns:
        CompilerDType | str: The operation result.
    """
    processed: list[OpValue] = [_to_tensor(x) if isinstance(x, (ndarray, Tensor, ArrayProtocol)) else _resolve_cast_dtype(x) for x in arrays_and_dtypes]
    raw = ops.result_type(*processed)
    return raw if isinstance(raw, (_DType, str)) else _resolve_cast_dtype(str(raw))


def issubdtype(arg1: DTypeSpec | ArrayLikeSpec | builtins.type, arg2: DTypeSpec | ArrayLikeSpec | builtins.type) -> builtins.bool:
    """Execute ``issubdtype``.

    Args:
        arg1: Input parameter ``arg1``.
        arg2: Input parameter ``arg2``.

    Returns:
        bool: The operation result.
    """
    a1: OpValue = arg1 if isinstance(arg1, (str, _DType, builtins.type)) else str(arg1)
    a2: OpValue = arg2 if isinstance(arg2, (str, _DType, builtins.type)) else str(arg2)
    return _safe_bool(ops.issubdtype(a1, a2))


def isdtype(dtype: DTypeSpec | builtins.type, kind: str | builtins.type | tuple[str | builtins.type, ...] | None) -> builtins.bool:
    """Execute ``isdtype``.

    Args:
        dtype: Input parameter ``dtype``.
        kind: Input parameter ``kind``.

    Returns:
        bool: The operation result.
    """
    dt_val: OpValue = dtype if isinstance(dtype, (str, _DType, builtins.type)) or dtype is None else str(dtype)
    kind_val: OpValue = tuple(kind) if isinstance(kind, tuple) else kind
    return _safe_bool(ops.issubdtype(dt_val, kind_val))


def uint(x: ArrayLikeSpec = 0) -> ndarray:
    """Execute ``uint``.

    Args:
        x: Input parameter ``x``.

    Returns:
        The operation result.
    """
    from zero_jax.numpy._creation import array

    return array(x, dtype=_DType.UInt32)


def uint4(x: ArrayLikeSpec = 0) -> ndarray:
    """Execute ``uint4``.

    Args:
        x: Input parameter ``x``.

    Returns:
        The operation result.
    """
    from zero_jax.numpy._creation import array

    return array(x, dtype=_DType.UInt8)


def astype(x: ArrayLikeSpec, dtype: DTypeSpec, copy: builtins.bool = False, device: PyTree = None) -> ndarray:
    """Copy of the array, cast to a specified type.

    Args:
        x: Input array.
        dtype: Data type to which the array is cast.
        copy: Whether to copy the array.
        device: Device to place the returned array.

    Returns:
        ndarray: The cast array.
    """
    _ = (copy, device)
    return _wrap(ops.cast(_to_tensor(x), dtype))


def isscalar(element: PyTree) -> builtins.bool:
    """Execute ``isscalar``.

    Args:
        element: Input parameter ``element``.

    Returns:
        bool: The operation result.
    """
    if isinstance(element, (ndarray, Tensor)):
        return False
    return isinstance(element, (int, float, complex, builtins.bool, str, bytes)) or element is None


def iterable(y: PyTree) -> builtins.bool:
    """Execute ``iterable``.

    Args:
        y: Input parameter ``y``.

    Returns:
        bool: The operation result.
    """
    raw = y._tensor.data if isinstance(y, ndarray) else (y.data if isinstance(y, Tensor) else y)
    return _safe_bool(ops.iterable(raw))


def iscomplex(x: ArrayLikeSpec) -> ndarray:
    """Returns a bool array, where True if input element is complex.

    Args:
        x: Input array.

    Returns:
        ndarray: Boolean array.
    """
    return _wrap(ops.iscomplex(_to_tensor(x)))


def iscomplexobj(x: ArrayLikeSpec) -> builtins.bool:
    """Execute ``iscomplexobj``.

    Args:
        x: Input parameter ``x``.

    Returns:
        bool: The operation result.
    """
    return _safe_bool(ops.iscomplexobj(_to_tensor(x)))


def isreal(x: ArrayLikeSpec) -> ndarray:
    """Returns a bool array, where True if input element is real.

    Args:
        x: Input array.

    Returns:
        ndarray: Boolean array.
    """
    return _wrap(ops.isreal(_to_tensor(x)))


def isrealobj(x: ArrayLikeSpec) -> builtins.bool:
    """Execute ``isrealobj``.

    Args:
        x: Input parameter ``x``.

    Returns:
        bool: The operation result.
    """
    return _safe_bool(ops.isrealobj(_to_tensor(x)))


def _safe_bool(val: OpValue | PyTree) -> builtins.bool:
    """Safely convert a tensor or scalar to a Python boolean.

    Args:
        val: Input tensor or scalar value.

    Returns:
        bool: Python boolean value.
    """
    if isinstance(val, Tensor):
        return builtins.bool(val.data)
    return builtins.bool(val)


def get_printoptions() -> dict[str, int | str | builtins.bool | None]:
    """Return the current print options dictionary.

    Returns:
        ArrayLikeSpec: Dictionary of active print formatting options.
    """
    return {
        "edgeitems": 3,
        "threshold": 1000,
        "floatmode": "maxprec",
        "precision": 8,
        "suppress": False,
        "linewidth": 75,
        "nanstr": "nan",
        "infstr": "inf",
        "sign": "-",
        "formatter": None,
        "legacy": False,
    }


def array_repr(
    arr: ArrayLikeSpec,
    max_line_width: ArrayLikeSpec = None,
    precision: PrecisionType = None,
    suppress_small: ArrayLikeSpec = None,
) -> str:
    """Return the string representation of an array.

    Args:
        arr: Input array.
        max_line_width: Maximum line width.
        precision: Floating point precision.
        suppress_small: Whether to suppress very small numbers.

    Returns:
        String representation.
    """
    return str(
        ops.array_repr(
            _to_tensor(arr),
            max_line_width=max_line_width,
            precision=precision,
            suppress_small=suppress_small,
        )
    )


def array_str(
    arr: ArrayLikeSpec,
    max_line_width: ArrayLikeSpec = None,
    precision: PrecisionType = None,
    suppress_small: ArrayLikeSpec = None,
) -> str:
    """Return a string representation of the data in an array.

    Args:
        arr: Input array.
        max_line_width: Maximum line width.
        precision: Floating point precision.
        suppress_small: Whether to suppress very small numbers.

    Returns:
        String representation.
    """
    return str(
        ops.array_str(
            _to_tensor(arr),
            max_line_width=max_line_width,
            precision=precision,
            suppress_small=suppress_small,
        )
    )


def load(
    file: str,
    mmap_mode: str | None = None,
    allow_pickle: builtins.bool = False,
    fix_imports: builtins.bool = True,
    encoding: str = "ASCII",
) -> ndarray:
    """Load arrays or pickled objects from ``.npy``, ``.npz`` or pickled files.

    Args:
        file: File path to read.
        mmap_mode: Optional memory-map mode.
        allow_pickle: Allow loading pickled object arrays.
        fix_imports: Fix Python 2 to Python 3 import names.
        encoding: Encoding to use when reading Python 2 strings.

    Returns:
        ArrayLikeSpec: Loaded array data.
    """
    return _wrap(
        ops.load(
            file,
            mmap_mode=mmap_mode,
            allow_pickle=allow_pickle,
            fix_imports=fix_imports,
            encoding=encoding,
        )
    )


def save(file: ArrayLikeSpec, arr: ArrayLikeSpec, allow_pickle: builtins.bool = True, fix_imports: builtins.bool = True) -> None:
    """JAX API implementation for save.

    Args:
        file: Input parameter ``file``.
        arr: Input parameter ``arr``.
        allow_pickle: Input parameter ``allow_pickle``.
        fix_imports: Input parameter ``fix_imports``.
    """
    ops.save(str(file), _to_tensor(arr), allow_pickle, fix_imports)


def savez(file: ArrayLikeSpec, *args: ArrayLikeSpec, **kwds: ArrayLikeSpec) -> None:
    """JAX API implementation for savez.

    Args:
        file: Input parameter ``file``.
        *args: Input parameter ``args``.
        **kwds: Input parameter ``kwds``.
    """
    ops.savez(
        str(file),
        *[_to_tensor(a) for a in args],
        **{k: _to_tensor(v) for k, v in kwds.items()},
    )


__all__ = [
    "ComplexWarning",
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
    "_ExtendedDType",
    "_safe_bool",
    "array_repr",
    "array_str",
    "astype",
    "bcomplex32",
    "bfloat16",
    "bool",
    "bool_",
    "can_cast",
    "cdouble",
    "character",
    "complex128",
    "complex32",
    "complex64",
    "complex_",
    "complexfloating",
    "csingle",
    "double",
    "dtype",
    "finfo",
    "flexible",
    "float16",
    "float32",
    "float4_e2m1fn",
    "float64",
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
    "float_",
    "floating",
    "generic",
    "get_printoptions",
    "iinfo",
    "inexact",
    "int1",
    "int16",
    "int2",
    "int32",
    "int4",
    "int64",
    "int8",
    "int_",
    "integer",
    "iscomplex",
    "iscomplexobj",
    "isdtype",
    "isreal",
    "isrealobj",
    "isscalar",
    "issubdtype",
    "iterable",
    "load",
    "number",
    "object_",
    "parse_dtype_result",
    "promote_types",
    "result_type",
    "save",
    "savez",
    "signedinteger",
    "single",
    "uint",
    "uint1",
    "uint16",
    "uint2",
    "uint32",
    "uint4",
    "uint64",
    "uint8",
    "unsignedinteger",
]
