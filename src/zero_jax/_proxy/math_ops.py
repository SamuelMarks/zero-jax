"""Mathematical, elementwise, and reduction proxy operations."""

from __future__ import annotations

import builtins
from collections.abc import Sequence

import ml_switcheroo_compiler.ops as _original_ops
from ml_switcheroo_compiler.core.config import config as _core_config
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node
from ml_switcheroo_compiler.tracing.state import global_tracing_state as _tracer

from zero_jax._proxy import _pure_conv
from zero_jax._proxy._binder import (
    BoundRegisteredOp,
    RawBoundRegisteredOp,
    VariadicTupleBoundRegisteredOp,
    bind_op,
    bind_raw_op,
    bind_tuple_op,
)
from zero_jax._proxy._canonical import (
    c_add,
    c_arange,
    c_cast,
    c_concat,
    c_div,
    c_empty,
    c_expand_dims,
    c_full,
    c_full_like,
    c_max,
    c_mean,
    c_min,
    c_moveaxis,
    c_mul,
    c_neg,
    c_ones,
    c_ones_like,
    c_pow,
    c_prod,
    c_reshape,
    c_squeeze,
    c_stack,
    c_sub,
    c_sum,
    c_swapaxes,
    c_transpose,
    c_tril,
    c_triu,
    c_where,
    c_zeros,
    c_zeros_like,
)
from zero_jax._types import TensorOrScalar


def broadcast_to(x: Tensor, shape: Sequence[int]) -> TensorOrScalar:
    """Broadcast a tensor to a new target shape.

    Args:
        x: Input tensor to broadcast.
        shape: Target shape sequence.

    Returns:
        TensorOrScalar: Broadcasted tensor.
    """
    target_shape = tuple(int(s) for s in shape)
    if _core_config.eager_mode and not _tracer.is_tracing:
        return bind_op("BroadcastTo")(x, target_shape)
    return _emit_shape_node("BroadcastTo", [x], {"shape": target_shape}, target_shape, x.dtype)


def concatenate(tensors: Sequence[Tensor], axis: int = 0) -> TensorOrScalar:
    """Concatenate a sequence of tensors along an existing axis in eager or tracing mode.

    Args:
        tensors: Non-empty sequence of input tensors.
        axis: Axis along which to concatenate.

    Returns:
        TensorOrScalar: Concatenated tensor.
    """
    return c_concat(tensors, axis=axis)


def dynamic_slice(
    operand: TensorOrScalar,
    start_indices: Sequence[TensorOrScalar],
    slice_sizes: Sequence[int],
) -> TensorOrScalar:
    """Extract a dynamic slice from a tensor supporting concrete and traced start indices.

    Args:
        operand: Input tensor to slice.
        start_indices: Starting indices per dimension.
        slice_sizes: Slice lengths per dimension.

    Returns:
        TensorOrScalar: Extracted slice tensor.
    """
    return _pure_conv.dynamic_slice(operand, start_indices, slice_sizes)


def update_slice(
    operand: TensorOrScalar,
    update: TensorOrScalar,
    start_indices: Sequence[TensorOrScalar],
) -> TensorOrScalar:
    """Update a dynamic slice in a tensor supporting concrete and traced start indices.

    Args:
        operand: Input tensor to be updated.
        update: Replacement slice tensor.
        start_indices: Starting indices per dimension.

    Returns:
        TensorOrScalar: Updated tensor.
    """
    return _pure_conv.dynamic_update_slice(operand, update, start_indices)


abs = _original_ops.abs
acos = _original_ops.acos
acosh = _original_ops.acosh
add = c_add
allclose = _original_ops.allclose
angle = _original_ops.angle
append = _original_ops.append
arange = c_arange
array = _original_ops.array
asin = _original_ops.asin
asinh = _original_ops.asinh
atan = _original_ops.atan
atan2 = _original_ops.atan2
atanh = _original_ops.atanh
atleast_1d = _original_ops.atleast_1d
atleast_2d = _original_ops.atleast_2d
atleast_3d = _original_ops.atleast_3d
bitwise_and = _original_ops.bitwise_and
bitwise_count = _original_ops.bitwise_count
bitwise_not = _original_ops.bitwise_not
bitwise_or = _original_ops.bitwise_or
bitwise_xor = _original_ops.bitwise_xor
block = _original_ops.block
cast = c_cast
cbrt = _original_ops.cbrt
ceil = _original_ops.ceil
column_stack = _original_ops.column_stack
conj = _original_ops.conj
copysign = _original_ops.copysign
cos = _original_ops.cos
cosh = _original_ops.cosh
count_nonzero = _original_ops.count_nonzero
cummax = _original_ops.cummax
cummin = _original_ops.cummin
cumprod = _original_ops.cumprod
cumsum = _original_ops.cumsum
deg2rad = _original_ops.deg2rad
delete = _original_ops.delete
diag = _original_ops.diag
diag_indices = _original_ops.diag_indices
diag_indices_from = _original_ops.diag_indices_from
diagflat = _original_ops.diagflat
diagonal = _original_ops.diagonal
divide = c_div
divmod = _original_ops.divmod
dsplit = _original_ops.dsplit
dstack = _original_ops.dstack
ediff1d = _original_ops.ediff1d
empty = c_empty
equal = _original_ops.equal
exp = _original_ops.exp
exp2 = _original_ops.exp2
expand_dims = c_expand_dims
expm1 = _original_ops.expm1
eye = _original_ops.eye
fill_diagonal = _original_ops.fill_diagonal
fix = _original_ops.fix
flip = _original_ops.flip
fliplr = _original_ops.fliplr
flipud = _original_ops.flipud
float_power = _original_ops.float_power
floor = _original_ops.floor
floor_divide = _original_ops.floor_divide
fmax = _original_ops.fmax
fmin = _original_ops.fmin
fmod = _original_ops.fmod
frexp = _original_ops.frexp
full = c_full
full_like = c_full_like
gcd = _original_ops.gcd
greater = _original_ops.greater
greater_equal = _original_ops.greater_equal
heaviside = _original_ops.heaviside
hsplit = _original_ops.hsplit
hstack = _original_ops.hstack
hypot = _original_ops.hypot
identity = _original_ops.identity
imag = _original_ops.imag
insert = _original_ops.insert
isclose = _original_ops.isclose
iscomplex = _original_ops.iscomplex
iscomplexobj = _original_ops.iscomplexobj
isfinite = _original_ops.isfinite
isin = _original_ops.isin
isinf = _original_ops.isinf
isnan = _original_ops.isnan
isreal = _original_ops.isreal
isrealobj = _original_ops.isrealobj
issubdtype = _original_ops.issubdtype
lcm = _original_ops.lcm
ldexp = _original_ops.ldexp
left_shift = _original_ops.left_shift
less = _original_ops.less
less_equal = _original_ops.less_equal
log = _original_ops.log
log1p = _original_ops.log1p
logaddexp = _original_ops.logaddexp
logaddexp2 = _original_ops.logaddexp2
logical_and = _original_ops.logical_and
logical_not = _original_ops.logical_not
logical_or = _original_ops.logical_or
logical_xor = _original_ops.logical_xor
maximum = _original_ops.maximum
minimum = _original_ops.minimum
mod = _original_ops.mod
moveaxis = c_moveaxis
multiply = c_mul
nan_to_num = _original_ops.nan_to_num
nanargmax = _original_ops.nanargmax
nanargmin = _original_ops.nanargmin
nancumprod = _original_ops.nancumprod
nancumsum = _original_ops.nancumsum
nanmean = _original_ops.nanmean
nanmedian = _original_ops.nanmedian
nanpercentile = _original_ops.nanpercentile
nanquantile = _original_ops.nanquantile
nanstd = _original_ops.nanstd
nanvar = _original_ops.nanvar
negative = c_neg
nextafter = _original_ops.nextafter
not_equal = _original_ops.not_equal
ones = c_ones
ones_like = c_ones_like
positive = _original_ops.positive
power = c_pow
rad2deg = _original_ops.rad2deg
real = _original_ops.real
reciprocal = _original_ops.reciprocal
rem = _original_ops.rem
remainder = _original_ops.remainder
right_shift = _original_ops.right_shift
roll = _original_ops.roll
round = _original_ops.round
rsqrt = _original_ops.rsqrt
shape = _original_ops.shape
sign = _original_ops.sign
signbit = _original_ops.signbit
sin = _original_ops.sin
sinc = _original_ops.sinc
sinh = _original_ops.sinh
split = _original_ops.split
sqrt = _original_ops.sqrt
square = _original_ops.square
stack = c_stack
subtract = c_sub
swapaxes = c_swapaxes
tan = _original_ops.tan
tanh = _original_ops.tanh
trunc = _original_ops.trunc
unstack = _original_ops.unstack
vsplit = _original_ops.vsplit
vstack = _original_ops.vstack
zeros = c_zeros
zeros_like = c_zeros_like

all: BoundRegisteredOp = bind_op("All")
any: BoundRegisteredOp = bind_op("Any")
argmax: BoundRegisteredOp = bind_op("Argmax")
argmin: BoundRegisteredOp = bind_op("Argmin")
argsort: BoundRegisteredOp = bind_op("Argsort")
max = c_max
mean = c_mean
min = c_min
nonzero: VariadicTupleBoundRegisteredOp = bind_tuple_op("Nonzero")
permute = c_transpose
prod = c_prod
repeat: BoundRegisteredOp = bind_op("Repeat")
reshape = c_reshape
searchsorted: BoundRegisteredOp = bind_op("SearchSorted")
size: BoundRegisteredOp = bind_op("Size")
sort: BoundRegisteredOp = bind_op("Sort")
squeeze = c_squeeze
sum = c_sum
take: BoundRegisteredOp = bind_op("Take")
take_along_axis: BoundRegisteredOp = bind_op("TakeAlongAxis")
tile: BoundRegisteredOp = bind_op("Tile")
transpose = c_transpose
tril = c_tril
triu = c_triu
unique: RawBoundRegisteredOp = bind_raw_op("Unique")
stable_unique: RawBoundRegisteredOp = bind_raw_op("Unique")
where = c_where

__all__ = [
    "abs",
    "acos",
    "acosh",
    "add",
    "all",
    "allclose",
    "angle",
    "any",
    "append",
    "arange",
    "argmax",
    "argmin",
    "argsort",
    "array",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "bitwise_and",
    "bitwise_count",
    "bitwise_not",
    "bitwise_or",
    "bitwise_xor",
    "block",
    "broadcast_to",
    "cast",
    "cbrt",
    "ceil",
    "column_stack",
    "concatenate",
    "conj",
    "copysign",
    "cos",
    "cosh",
    "count_nonzero",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "deg2rad",
    "delete",
    "diag",
    "diag_indices",
    "diag_indices_from",
    "diagflat",
    "diagonal",
    "divide",
    "divmod",
    "dsplit",
    "dstack",
    "dynamic_slice",
    "ediff1d",
    "empty",
    "equal",
    "exp",
    "exp2",
    "expand_dims",
    "expm1",
    "eye",
    "fill_diagonal",
    "fix",
    "flip",
    "fliplr",
    "flipud",
    "float_power",
    "floor",
    "floor_divide",
    "fmax",
    "fmin",
    "fmod",
    "frexp",
    "full",
    "full_like",
    "gcd",
    "greater",
    "greater_equal",
    "heaviside",
    "hsplit",
    "hstack",
    "hypot",
    "identity",
    "imag",
    "insert",
    "isclose",
    "iscomplex",
    "iscomplexobj",
    "isfinite",
    "isin",
    "isinf",
    "isnan",
    "isreal",
    "isrealobj",
    "issubdtype",
    "lcm",
    "ldexp",
    "left_shift",
    "less",
    "less_equal",
    "log",
    "log1p",
    "logaddexp",
    "logaddexp2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "max",
    "maximum",
    "mean",
    "min",
    "minimum",
    "mod",
    "moveaxis",
    "multiply",
    "nan_to_num",
    "nanargmax",
    "nanargmin",
    "nancumprod",
    "nancumsum",
    "nanmean",
    "nanmedian",
    "nanpercentile",
    "nanquantile",
    "nanstd",
    "nanvar",
    "negative",
    "nextafter",
    "nonzero",
    "not_equal",
    "ones",
    "ones_like",
    "permute",
    "positive",
    "power",
    "prod",
    "rad2deg",
    "real",
    "reciprocal",
    "rem",
    "remainder",
    "repeat",
    "reshape",
    "right_shift",
    "roll",
    "round",
    "rsqrt",
    "searchsorted",
    "shape",
    "sign",
    "signbit",
    "sin",
    "sinc",
    "sinh",
    "size",
    "sort",
    "split",
    "sqrt",
    "square",
    "squeeze",
    "stable_unique",
    "stack",
    "subtract",
    "sum",
    "swapaxes",
    "take",
    "take_along_axis",
    "tan",
    "tanh",
    "tile",
    "transpose",
    "tril",
    "triu",
    "trunc",
    "unique",
    "unstack",
    "update_slice",
    "vsplit",
    "vstack",
    "where",
    "zeros",
    "zeros_like",
]
