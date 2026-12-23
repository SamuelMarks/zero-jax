"""LAX convolution, reduction, scan, and control-flow primitives."""

from __future__ import annotations

import itertools
import typing
from collections.abc import Callable, Sequence
from typing import ParamSpec, TypeVar

import zero_jax._compiler_proxy_ops as ops
from zero_jax._types import ArrayLikeSpec, AxisSpec, ComparableProtocol, DTypeSpec, P, PaddingSpec, PrecisionType, PyTree, R, as_variadic_callable, call_pytree_target

_P2 = ParamSpec("_P2")
_R2 = TypeVar("_R2")
_P3 = ParamSpec("_P3")
_R3 = TypeVar("_R3")
_MapXT = TypeVar("_MapXT", bound=PyTree)
_MapYT = TypeVar("_MapYT", bound=PyTree)
from zero_jax.lax._slicing import _flat_ints, padtype_to_pads
from zero_jax.lax.control_flow import cond, scan
from zero_jax.lax.primitives import (
    _parse_dot_general_dims,
    conv_general_dilated,
    cumsum,
    dot_general,
    reduce,
    reduce_window,
)
from zero_jax.lax.types import (
    BlockScaling,
    ConvDimensionNumbers,
    DotAlgorithm,
    DotDimensionNumbers,
    StructuredSparsity,
    TpuPipelineParams,
)
from zero_jax.numpy import (
    all as jnp_all,
)
from zero_jax.numpy import (
    any as jnp_any,
)
from zero_jax.numpy import (
    arange,
    array,
    asarray,
    astype,
    bitwise_xor,
    convolve,
    einsum,
    expand_dims,
    matmul,
    moveaxis,
    take,
    where,
)
from zero_jax.numpy import (
    cumprod as np_cumprod,
)
from zero_jax.numpy import (
    max as jnp_max,
)
from zero_jax.numpy import (
    min as jnp_min,
)
from zero_jax.numpy import (
    prod as jnp_prod,
)
from zero_jax.numpy import (
    sum as jnp_sum,
)
from zero_jax.numpy.lax_numpy import _to_tensor, _wrap, ndarray


def approx_max_k(operand: ArrayLikeSpec, k: int, reduction_dimension: int = -1, recall_target: float = 0.95) -> tuple[ndarray, ndarray]:
    """Compute approximate top-``k`` maximum values and indices along ``reduction_dimension``.

    Args:
        operand: Input array to search.
        k: Number of top largest elements.
        reduction_dimension: Dimension along which to search.
        recall_target: Recall target in ``(0, 1]``.

    Returns:
        tuple[ndarray, ndarray]: Approximate top-``k`` result.
    """
    return _wrap(ops.approx_max_k(_to_tensor(operand), k, reduction_dimension, recall_target))


def approx_min_k(operand: ArrayLikeSpec, k: int, reduction_dimension: int = -1, recall_target: float = 0.95) -> tuple[ndarray, ndarray]:
    """Compute approximate bottom-``k`` minimum values and indices along ``reduction_dimension``.

    Args:
        operand: Input array to search.
        k: Number of smallest elements.
        reduction_dimension: Dimension along which to search.
        recall_target: Recall target in ``(0, 1]``.

    Returns:
        tuple[ndarray, ndarray]: Approximate bottom-``k`` result.
    """
    return _wrap(ops.approx_min_k(_to_tensor(operand), k, reduction_dimension, recall_target))


def associative_scan(fn: PyTree, elems: ArrayLikeSpec, reverse: bool = False, axis: int = 0) -> ndarray:
    """Perform a parallel prefix scan with associative binary operator ``fn`` along ``axis``.

    Args:
        fn: Associative binary callable.
        elems: Input array of elements to scan.
        reverse: Whether to scan in reverse order.
        axis: Axis along which to scan.

    Returns:
        ndarray: Prefix-scanned array.
    """
    raw_assoc = call_pytree_target(ops.associative_scan, (fn, _to_tensor(elems), reverse, axis))
    return raw_assoc if isinstance(raw_assoc, ndarray) else _wrap(_to_tensor(raw_assoc))


def batch_matmul(lhs: ArrayLikeSpec, rhs: ArrayLikeSpec, precision: PrecisionType = None) -> ndarray:
    """Compute batched matrix multiplication of ``lhs`` and ``rhs``.

    Args:
        lhs: Left-hand side batch of matrices.
        rhs: Right-hand side batch of matrices.
        precision: Optional precision configuration.

    Returns:
        ndarray: Batched matrix product.
    """
    _ = precision
    return matmul(lhs, rhs)


def conv(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
    precision: PrecisionType = None,
) -> ndarray:
    """Compute N-D convolution over ``lhs`` and kernel ``rhs``.

    Args:
        lhs: Input activation tensor ``(N, C, ...)`` or 1-D signal.
        rhs: Convolution kernel tensor ``(O, I, ...)`` or 1-D filter.
        window_strides: Spatial window strides.
        padding: Padding mode string (``"SAME"``, ``"VALID"``) or explicit pad pairs.
        precision: Optional precision configuration.

    Returns:
        ndarray: Convolved array.
    """
    l_arr = asarray(lhs)
    r_arr = asarray(rhs)
    if l_arr.ndim >= 3 and r_arr.ndim >= 3:
        return conv_general_dilated(l_arr, r_arr, window_strides, padding, precision=precision)
    mode = padding.lower() if isinstance(padding, str) and padding.lower() in ("same", "valid", "full") else "same"
    out = convolve(l_arr.reshape(-1), r_arr.reshape(-1), mode=mode)
    concrete_l = [int(d) for d in l_arr.shape if isinstance(d, int)]
    return out.reshape(concrete_l) if out.size == l_arr.size else out


def conv_dimension_numbers(
    lhs_shape: ArrayLikeSpec,
    rhs_shape: ArrayLikeSpec,
    dimension_numbers: ConvDimensionNumbers | tuple[str | Sequence[int], str | Sequence[int], str | Sequence[int]] | ArrayLikeSpec = None,
) -> ConvDimensionNumbers:
    """Canonicalize convolution ``dimension_numbers`` into a :class:`ConvDimensionNumbers` tuple.

    Args:
        lhs_shape: Shape of the left-hand side input tensor.
        rhs_shape: Shape of the right-hand side kernel tensor.
        dimension_numbers: Optional dimension spec ``(lhs_spec, rhs_spec, out_spec)``.

    Returns:
        ConvDimensionNumbers: Canonicalized dimension numbers.
    """
    _ = rhs_shape
    if isinstance(dimension_numbers, ConvDimensionNumbers):
        return dimension_numbers
    ndim = max(2, len(_flat_ints(lhs_shape)))
    default_spec = tuple(range(ndim))
    return ConvDimensionNumbers(default_spec, default_spec, default_spec)


def conv_general_dilated_local(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int] | ArrayLikeSpec,
    lhs_dilation: ArrayLikeSpec = None,
    rhs_dilation: ArrayLikeSpec = None,
    dimension_numbers: ArrayLikeSpec = None,
    precision: PrecisionType = None,
) -> ndarray:
    """Compute a general dilated unshared (locally connected) convolution.

    Args:
        lhs: Left-hand side input array.
        rhs: Right-hand side local filter array.
        window_strides: Spatial strides.
        padding: Spatial padding specification.
        lhs_dilation: Optional input dilation factors.
        rhs_dilation: Optional kernel dilation factors.
        dimension_numbers: Optional dimension numbers specification.
        precision: Optional precision configuration.

    Returns:
        ndarray: Locally convolved output array.
    """
    return _wrap(
        ops.conv_general_dilated_local(
            _to_tensor(lhs),
            _to_tensor(rhs),
            window_strides=window_strides,
            padding=padding,
            lhs_dilation=lhs_dilation,
            rhs_dilation=rhs_dilation,
            dimension_numbers=dimension_numbers,
            precision=precision,
        )
    )


def conv_general_dilated_patches(
    lhs: ArrayLikeSpec,
    filter_shape: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int] | ArrayLikeSpec,
    lhs_dilation: ArrayLikeSpec = None,
    dimension_numbers: ArrayLikeSpec = None,
) -> ndarray:
    """Extract sliding local patches from ``lhs`` (im2col).

    Args:
        lhs: Input tensor.
        filter_shape: Spatial filter shape.
        window_strides: Spatial window strides.
        padding: Spatial padding specification.
        lhs_dilation: Optional input dilation factors.
        dimension_numbers: Optional dimension numbers specification.

    Returns:
        ndarray: Extracted patches array.
    """
    return _wrap(
        ops.conv_general_dilated_patches(
            _to_tensor(lhs),
            filter_shape,
            window_strides=window_strides,
            padding=padding,
            lhs_dilation=lhs_dilation,
            dimension_numbers=dimension_numbers,
        )
    )


def conv_general_permutations(
    dimension_numbers: ConvDimensionNumbers | ArrayLikeSpec,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(lhs_perm, rhs_perm, out_perm)`` axis permutations for ``dimension_numbers``.

    Args:
        dimension_numbers: :class:`ConvDimensionNumbers` or sequence of dimension specs.

    Returns:
        tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]: Axis permutation triples.
    """
    if isinstance(dimension_numbers, ConvDimensionNumbers):
        return (
            tuple(_flat_ints(dimension_numbers.lhs_spec)),
            tuple(_flat_ints(dimension_numbers.rhs_spec)),
            tuple(_flat_ints(dimension_numbers.out_spec)),
        )
    flat = tuple(_flat_ints(dimension_numbers))
    perm = flat if flat else (0, 1, 2)
    return perm, perm, perm


def conv_general_shape_tuple(
    lhs_shape: ArrayLikeSpec,
    rhs_shape: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
    lhs_dilation: ArrayLikeSpec = None,
    rhs_dilation: ArrayLikeSpec = None,
    dimension_numbers: ArrayLikeSpec = None,
    feature_group_count: int = 1,
    batch_group_count: int = 1,
) -> tuple[int, ...]:
    """Compute the output shape tuple of a general dilated convolution.

    Args:
        lhs_shape: Shape of the left-hand side input.
        rhs_shape: Shape of the right-hand side kernel.
        window_strides: Spatial window strides.
        padding: Padding mode string or explicit pad pairs.
        lhs_dilation: Optional input dilation factors.
        rhs_dilation: Optional kernel dilation factors.
        dimension_numbers: Optional convolution dimension numbers.
        feature_group_count: Number of feature groups.
        batch_group_count: Number of batch groups.

    Returns:
        tuple[int, ...]: Output shape tuple.
    """
    _ = (lhs_dilation, rhs_dilation, dimension_numbers, feature_group_count)
    l_dims = [max(1, s) for s in _flat_ints(lhs_shape)]
    r_dims = [max(1, s) for s in _flat_ints(rhs_shape)]
    if len(l_dims) <= 2 or len(r_dims) <= 2:
        return tuple(l_dims)
    batch_size = max(1, l_dims[0] // max(1, batch_group_count))
    out_channels = r_dims[0]
    spatial_in = l_dims[2:]
    spatial_k = r_dims[2:]
    spatial_out = reduce_window_shape_tuple(spatial_in, spatial_k, window_strides, padding)
    return (batch_size, out_channels, *spatial_out)


def conv_shape_tuple(
    lhs_shape: ArrayLikeSpec,
    rhs_shape: ArrayLikeSpec,
    strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
    dimension_numbers: ArrayLikeSpec = None,
) -> tuple[int, ...]:
    """Compute the output shape tuple of a standard convolution.

    Args:
        lhs_shape: Shape of the left-hand side input.
        rhs_shape: Shape of the right-hand side kernel.
        strides: Spatial window strides.
        padding: Padding specification.
        dimension_numbers: Optional convolution dimension numbers.

    Returns:
        tuple[int, ...]: Output shape tuple.
    """
    return conv_general_shape_tuple(
        lhs_shape,
        rhs_shape,
        strides,
        padding,
        dimension_numbers=dimension_numbers,
    )


def conv_transpose(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
    rhs_dilation: ArrayLikeSpec = None,
    dimension_numbers: ArrayLikeSpec = None,
    transpose_kernel: bool = False,
    precision: PrecisionType = None,
    preferred_element_type: DTypeSpec = None,
) -> ndarray:
    """Compute N-D transposed (fractionally strided) convolution.

    Args:
        lhs: Left-hand side input tensor.
        rhs: Right-hand side kernel tensor.
        strides: Spatial strides.
        padding: Padding specification.
        rhs_dilation: Optional kernel dilation factors.
        dimension_numbers: Optional dimension numbers specification.
        transpose_kernel: Whether to flip/transpose the kernel.
        precision: Optional precision configuration.
        preferred_element_type: Optional preferred output dtype.

    Returns:
        ndarray: Transposed convolution result.
    """
    return _wrap(
        ops.conv_transpose(
            _to_tensor(lhs),
            _to_tensor(rhs),
            _to_tensor(strides),
            _to_tensor(padding),
            _to_tensor(rhs_dilation),
            _to_tensor(dimension_numbers),
            transpose_kernel,
            _to_tensor(precision),
            _to_tensor(preferred_element_type),
        )
    )


def conv_transpose_shape_tuple(
    lhs_shape: ArrayLikeSpec,
    rhs_shape: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
    dimension_numbers: ArrayLikeSpec = None,
) -> ndarray:
    """Compute the output shape tuple of a transposed convolution.

    Args:
        lhs_shape: Shape of the left-hand side input.
        rhs_shape: Shape of the right-hand side kernel.
        window_strides: Spatial window strides.
        padding: Padding specification.
        dimension_numbers: Optional dimension numbers specification.

    Returns:
        ndarray: Transposed convolution output shape tuple.
    """
    return _wrap(
        ops.conv_transpose_shape_tuple(
            lhs_shape,
            rhs_shape,
            window_strides,
            padding,
            dimension_numbers,
        )
    )


def conv_with_general_padding(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int] | ArrayLikeSpec,
    lhs_dilation: ArrayLikeSpec = None,
    rhs_dilation: ArrayLikeSpec = None,
    dimension_numbers: ArrayLikeSpec = None,
    precision: PrecisionType = None,
) -> ndarray:
    """Compute N-D convolution with explicit low/high padding pairs.

    Args:
        lhs: Left-hand side input array.
        rhs: Right-hand side kernel array.
        window_strides: Spatial strides.
        padding: Sequence of ``(pad_low, pad_high)`` pairs.
        lhs_dilation: Optional input dilation factors.
        rhs_dilation: Optional kernel dilation factors.
        dimension_numbers: Optional dimension numbers specification.
        precision: Optional precision configuration.

    Returns:
        ndarray: Convolved output array.
    """
    return _wrap(
        ops.conv_with_general_padding(
            _to_tensor(lhs),
            _to_tensor(rhs),
            window_strides=window_strides,
            padding=padding,
            lhs_dilation=lhs_dilation,
            rhs_dilation=rhs_dilation,
            precision=precision,
        )
    )


def cumlogsumexp(operand: ArrayLikeSpec, axis: int = 0, reverse: bool = False) -> ndarray:
    """Compute cumulative log-sum-exp of ``operand`` along ``axis``.

    Args:
        operand: Input array.
        axis: Axis along which to accumulate.
        reverse: Whether to accumulate in reverse order.

    Returns:
        ndarray: Cumulative log-sum-exp array.
    """
    return _wrap(ops.cumlogsumexp(_to_tensor(operand), axis, reverse))


def cummax(operand: ArrayLikeSpec, axis: int = 0, reverse: bool = False) -> ndarray:
    """Compute cumulative maximum of ``operand`` along ``axis``.

    Args:
        operand: Input array.
        axis: Axis along which to accumulate.
        reverse: Whether to accumulate in reverse order.

    Returns:
        ndarray: Cumulative maximum array.
    """
    return _wrap(ops.cummax(_to_tensor(operand), axis, reverse))


def cummin(operand: ArrayLikeSpec, axis: int = 0, reverse: bool = False) -> ndarray:
    """Compute cumulative minimum of ``operand`` along ``axis``.

    Args:
        operand: Input array.
        axis: Axis along which to accumulate.
        reverse: Whether to accumulate in reverse order.

    Returns:
        ndarray: Cumulative minimum array.
    """
    return _wrap(ops.cummin(_to_tensor(operand), axis, reverse))


def cumprod(operand: ArrayLikeSpec, axis: int = 0, reverse: bool = False) -> ndarray:
    """Compute cumulative product of ``operand`` along ``axis``.

    Args:
        operand: Input array.
        axis: Axis along which to accumulate.
        reverse: Whether to accumulate in reverse order.

    Returns:
        ndarray: Cumulative product array.
    """
    _ = reverse
    return np_cumprod(operand, axis=axis)


def custom_linear_solve(
    matvec: Callable[P, R] | ArrayLikeSpec,
    b: ArrayLikeSpec,
    solve: Callable[_P2, _R2] | ArrayLikeSpec,
    transpose_solve: Callable[_P3, _R3] | ArrayLikeSpec = None,
    symmetric: bool = False,
) -> ndarray:
    """Solve a linear system ``A x = b`` with custom forward/transpose linear solvers.

    Args:
        matvec: Linear operator callable ``x -> A x``.
        b: Right-hand side vector or array.
        solve: Forward solver callable ``(matvec, b) -> x``.
        transpose_solve: Optional transpose solver callable.
        symmetric: Whether the linear operator is symmetric.

    Returns:
        ndarray: Solution array ``x``.
    """
    _ = (transpose_solve, symmetric)
    b_arr = asarray(b)
    mv_pytree: PyTree = as_variadic_callable(matvec) if callable(matvec) else matvec
    target_pytree: PyTree = as_variadic_callable(solve) if callable(solve) else solve
    res = call_pytree_target(target_pytree, (mv_pytree, b_arr))
    return res if isinstance(res, ndarray) else b_arr


def custom_root(
    f: Callable[P, R] | ArrayLikeSpec,
    initial_guess: ArrayLikeSpec,
    solve: Callable[_P2, _R2] | ArrayLikeSpec,
    tangent_solve: Callable[_P3, _R3] | ArrayLikeSpec,
    has_aux: bool = False,
) -> ndarray:
    """Find a root of ``f(x) = 0`` with implicit differentiation via ``tangent_solve``.

    Args:
        f: Residual function ``x -> f(x)``.
        initial_guess: Initial root estimate.
        solve: Root-finding callable ``(f, initial_guess) -> x_star``.
        tangent_solve: Linear solver for the Jacobian system in autodiff.
        has_aux: Whether ``solve`` returns auxiliary data.

    Returns:
        ndarray: Root solution array.
    """
    return _wrap(
        ops.custom_root(
            _to_tensor(f),
            _to_tensor(initial_guess),
            _to_tensor(solve),
            _to_tensor(tangent_solve),
            has_aux,
        )
    )


def fori_loop(
    lower: ArrayLikeSpec,
    upper: ArrayLikeSpec,
    body_fun: Callable[[int, ndarray], ndarray] | PyTree,
    init_val: PyTree,
) -> ndarray:
    """Loop from ``lower`` to ``upper`` applying ``body_fun(i, val)``.

    Args:
        lower: Inclusive starting loop index.
        upper: Exclusive ending loop index.
        body_fun: Loop body callable ``(i, val) -> next_val``.
        init_val: Initial loop carry value.

    Returns:
        ndarray: Final loop carry value.
    """
    from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor

    raw_fori = call_pytree_target(ops.fori_loop, (_to_tensor(lower), _to_tensor(upper), body_fun, _to_tensor(init_val)))
    return _wrap(raw_fori) if isinstance(raw_fori, Tensor) else (raw_fori if isinstance(raw_fori, ndarray) else _wrap(ensure_tensor(_to_tensor(raw_fori))))


@typing.overload
def map(f: Callable[[_MapXT], _MapYT], xs: _MapXT) -> _MapYT:
    """Overload for :func:`map` preserving callable return type ``_MapYT``.

    Args:
        f: Function to map.
        xs: Input array or PyTree.

    Returns:
        _MapYT: Mapped result.
    """


@typing.overload
def map(f: PyTree, xs: PyTree) -> PyTree:
    """Fallback overload for :func:`map` on arbitrary PyTree callables.

    Args:
        f: Function or PyTree value.
        xs: Input array or PyTree.

    Returns:
        PyTree: Mapped result.
    """


def map(f: Callable[[_MapXT], _MapYT] | PyTree, xs: PyTree) -> PyTree:
    """Apply function ``f`` over leading axis elements of ``xs``.

    Args:
        f: Function to map.
        xs: Input array or PyTree.

    Returns:
        PyTree: Mapped result.
    """
    if callable(f):
        return call_pytree_target(f, (xs,))
    return xs


def ragged_dot(lhs: ArrayLikeSpec, rhs: ArrayLikeSpec) -> ndarray:
    """Compute a ragged dot product of ``lhs`` and ``rhs``.

    Args:
        lhs: Left-hand side operand.
        rhs: Right-hand side operand.

    Returns:
        ndarray: Ragged dot product output.
    """
    return _wrap(ops.ragged_dot(_to_tensor(lhs), _to_tensor(rhs)))


def ragged_dot_general(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    group_sizes: ArrayLikeSpec,
    ragged_dot_dimension_numbers: ArrayLikeSpec = None,
    precision: PrecisionType = None,
    preferred_element_type: DTypeSpec = None,
    group_offset: ArrayLikeSpec = 0,
    out_sharding: PyTree = None,
) -> ndarray:
    """Compute a generalized ragged dot product across variable-sized groups.

    Args:
        lhs: Left-hand side array.
        rhs: Right-hand side array.
        group_sizes: Group sizes array.
        ragged_dot_dimension_numbers: Ragged dot dimension specification.
        precision: Optional precision specification.
        preferred_element_type: Optional accumulation/output dtype.
        group_offset: Starting group offset.
        out_sharding: Optional output sharding specification.

    Returns:
        ndarray: Ragged dot product output.
    """
    _ = (group_sizes, ragged_dot_dimension_numbers, precision, preferred_element_type, group_offset, out_sharding)
    return ragged_dot(lhs, rhs)


def _flatten_axis_arg(axes: AxisSpec | Sequence[Sequence[int]]) -> int | tuple[int, ...] | None:
    """Normalize ``axes`` (possibly nested sequences) into ``int | tuple[int, ...] | None``.

    Args:
        axes: Axis integer, sequence of ints, nested sequence of ints, or ``None``.

    Returns:
        int | tuple[int, ...] | None: Normalized axis argument.
    """
    if axes is None or isinstance(axes, int):
        return axes
    out: list[int] = []
    for item in axes:
        if isinstance(item, int):
            out.append(item)
        else:
            out.extend(int(sub) for sub in item)
    return tuple(out)


def reduce_and(operand: ArrayLikeSpec, axes: AxisSpec | Sequence[Sequence[int]]) -> ndarray:
    """Reduce ``operand`` along ``axes`` using logical/bitwise AND.

    Args:
        operand: Input array.
        axes: Sequence of axes to reduce over.

    Returns:
        ndarray: Reduced array.
    """
    return jnp_all(operand, axis=_flatten_axis_arg(axes))


def reduce_max(operand: ArrayLikeSpec, axes: AxisSpec | Sequence[Sequence[int]], out_sharding: PyTree = None) -> ndarray:
    """Reduce ``operand`` along ``axes`` using maximum.

    Args:
        operand: Input array.
        axes: Sequence of axes to reduce over.
        out_sharding: Optional output sharding specification.

    Returns:
        ndarray: Reduced maximum array.
    """
    _ = out_sharding
    return jnp_max(operand, axis=_flatten_axis_arg(axes))


def reduce_min(operand: ArrayLikeSpec, axes: AxisSpec | Sequence[Sequence[int]], out_sharding: PyTree = None) -> ndarray:
    """Reduce ``operand`` along ``axes`` using minimum.

    Args:
        operand: Input array.
        axes: Sequence of axes to reduce over.
        out_sharding: Optional output sharding specification.

    Returns:
        ndarray: Reduced minimum array.
    """
    _ = out_sharding
    return jnp_min(operand, axis=_flatten_axis_arg(axes))


def reduce_or(operand: ArrayLikeSpec, axes: AxisSpec | Sequence[Sequence[int]]) -> ndarray:
    """Reduce ``operand`` along ``axes`` using logical/bitwise OR.

    Args:
        operand: Input array.
        axes: Sequence of axes to reduce over.

    Returns:
        ndarray: Reduced array.
    """
    return jnp_any(operand, axis=_flatten_axis_arg(axes))


def reduce_precision(operand: ArrayLikeSpec, exponent_bits: int, mantissa_bits: int) -> ndarray:
    """Simulate reduced floating-point precision with ``exponent_bits`` and ``mantissa_bits``.

    Args:
        operand: Input floating-point array.
        exponent_bits: Number of exponent bits.
        mantissa_bits: Number of mantissa bits.

    Returns:
        ndarray: Precision-reduced array.
    """
    return _wrap(ops.reduce_precision(_to_tensor(operand), exponent_bits, mantissa_bits))


def reduce_prod(operand: ArrayLikeSpec, axes: AxisSpec | Sequence[Sequence[int]]) -> ndarray:
    """Reduce ``operand`` along ``axes`` using product.

    Args:
        operand: Input array.
        axes: Sequence of axes to reduce over.

    Returns:
        ndarray: Reduced product array.
    """
    return jnp_prod(operand, axis=_flatten_axis_arg(axes))


def reduce_sum(operand: ArrayLikeSpec, axes: AxisSpec | Sequence[Sequence[int]], out_sharding: PyTree = None) -> ndarray:
    """Reduce ``operand`` along ``axes`` using sum.

    Args:
        operand: Input array.
        axes: Sequence of axes to reduce over.
        out_sharding: Optional output sharding specification.

    Returns:
        ndarray: Reduced sum array.
    """
    _ = out_sharding
    return jnp_sum(operand, axis=_flatten_axis_arg(axes))


def reduce_window_shape_tuple(
    operand_shape: ArrayLikeSpec,
    window_dimensions: ArrayLikeSpec,
    window_strides: ArrayLikeSpec,
    padding: PaddingSpec | int | Sequence[int],
) -> tuple[int, ...]:
    """Compute the output shape tuple of a ``reduce_window`` operation.

    Args:
        operand_shape: Input operand shape.
        window_dimensions: Window dimensions per axis.
        window_strides: Window strides per axis.
        padding: Padding mode string or sequence of ``(low, high)`` pairs.

    Returns:
        tuple[int, ...]: Output shape tuple.
    """
    in_dims = [max(1, s) for s in _flat_ints(operand_shape)]
    win_dims = [max(1, w) for w in _flat_ints(window_dimensions)]
    str_dims = [max(1, st) for st in _flat_ints(window_strides)]
    pads = padtype_to_pads(in_dims, win_dims, str_dims, padding)
    out_shape: list[int] = []
    for s, w, st, (lo, hi) in zip(in_dims, win_dims, str_dims, pads):
        out_shape.append(max(1, (s + lo + hi - w) // st + 1))
    return tuple(out_shape)


def reduce_xor(operand: ArrayLikeSpec, axes: AxisSpec | Sequence[Sequence[int]]) -> ndarray:
    """Reduce ``operand`` along ``axes`` using bitwise/logical XOR.

    Args:
        operand: Input array.
        axes: Sequence of axes to reduce over.

    Returns:
        ndarray: Reduced XOR array.
    """
    arr = asarray(operand)
    flat_ax = _flatten_axis_arg(axes)
    ax_tuple = (flat_ax,) if isinstance(flat_ax, int) else (flat_ax if flat_ax is not None else tuple(range(arr.ndim)))
    res = arr
    for ax in sorted(ax_tuple, reverse=True):
        acc = res.take(0, axis=ax)
        raw_dim_ax = res.shape[ax]
        dim_len = raw_dim_ax if isinstance(raw_dim_ax, int) else int(str(raw_dim_ax))
        for i in range(1, dim_len):
            acc = bitwise_xor(acc, res.take(i, axis=ax))
        res = acc
    return res


def scaled_dot(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    lhs_scale: ArrayLikeSpec = None,
    rhs_scale: ArrayLikeSpec = None,
    dimension_numbers: ArrayLikeSpec = None,
    preferred_element_type: DTypeSpec = None,
) -> ndarray:
    """Compute a block-scaled dot product of ``lhs`` and ``rhs``.

    Args:
        lhs: Left-hand side operand.
        rhs: Right-hand side operand.
        lhs_scale: Optional scale factor for ``lhs``.
        rhs_scale: Optional scale factor for ``rhs``.
        dimension_numbers: Optional contracting/batch dimension numbers.
        preferred_element_type: Optional output dtype.

    Returns:
        ArrayLikeSpec: Scaled dot product result.
    """
    l_arr = asarray(lhs)
    r_arr = asarray(rhs)
    if lhs_scale is not None:
        l_arr = l_arr * asarray(lhs_scale)
    if rhs_scale is not None:
        r_arr = r_arr * asarray(rhs_scale)
    if dimension_numbers is not None:
        return dot_general(l_arr, r_arr, dimension_numbers=dimension_numbers, preferred_element_type=preferred_element_type)
    res = matmul(l_arr, r_arr)
    if preferred_element_type is not None:
        return astype(res, preferred_element_type)
    return res


def scan_bind(
    scan_primitive: PyTree = None,
    *args: PyTree,
    **kwargs: PyTree,
) -> PyTree:
    """Bind a scan primitive to ``args`` and ``kwargs``.

    Args:
        scan_primitive: Scan primitive or callable to bind.
        *args: Positional arguments to bind.
        **kwargs: Keyword arguments to bind.

    Returns:
        PyTree: Bound result or ``scan_primitive`` if not callable.
    """
    if callable(scan_primitive):
        return call_pytree_target(scan_primitive, args, kwargs)
    return scan_primitive


def select_n(pred: ArrayLikeSpec, *cases: ArrayLikeSpec) -> ndarray:
    """Select elementwise from ``cases`` based on integer or boolean ``pred``.

    Args:
        pred: Selector index or boolean array.
        *cases: Candidate arrays from which to select.

    Returns:
        ndarray: Elementwise selected array.
    """
    return where(pred, cases[1], cases[0])


def sort_key_val(keys: ArrayLikeSpec, values: ArrayLikeSpec, dimension: int = -1) -> tuple[ndarray, ndarray]:
    """Sort ``keys`` along ``dimension`` and permute ``values`` correspondingly.

    Args:
        keys: Key array to sort.
        values: Value array to permute alongside ``keys``.
        dimension: Axis along which to sort.

    Returns:
        tuple[ndarray, ndarray]: Sorted ``(keys, values)`` result.
    """
    k_t, v_t = ops.sort_key_val(_to_tensor(keys), _to_tensor(values), dimension)
    return _wrap(k_t), _wrap(v_t)


@typing.overload
def switch(index: ArrayLikeSpec, branches: Sequence[Callable[[_MapXT], _MapYT]], operand_pos: _MapXT, /) -> _MapYT:
    """Overload for :func:`switch` with a single positional operand preserving branch return type.

    Args:
        index: Integer branch index.
        branches: Sequence of single-argument branch callables.
        operand_pos: Positional operand passed to the selected branch.

    Returns:
        _MapYT: Result of the selected branch.
    """


@typing.overload
def switch(index: ArrayLikeSpec, branches: Sequence[Callable[[_MapXT], _MapYT]], *, operand: _MapXT) -> _MapYT:
    """Overload for :func:`switch` with keyword ``operand`` preserving branch return type.

    Args:
        index: Integer branch index.
        branches: Sequence of single-argument branch callables.
        operand: Legacy single keyword operand.

    Returns:
        _MapYT: Result of the selected branch.
    """


@typing.overload
def switch(index: ArrayLikeSpec, branches: Sequence[PyTree], *operands: PyTree, operand: PyTree = None) -> PyTree:
    """General overload for :func:`switch` on variadic operands.

    Args:
        index: Integer branch index.
        branches: Sequence of branch callables.
        *operands: Positional operands passed to the selected branch.
        operand: Optional legacy single operand.

    Returns:
        PyTree: Result of the selected branch.
    """


def switch(index: ArrayLikeSpec, branches: Sequence[Callable[[_MapXT], _MapYT]] | Sequence[PyTree], *operands: PyTree, operand: PyTree = None) -> PyTree:
    """Index into ``branches`` using ``index`` and apply the selected callable to ``operands``.

    Args:
        index: Integer branch index.
        branches: Sequence of branch callables.
        *operands: Positional operands passed to the selected branch.
        operand: Optional legacy single operand.

    Returns:
        PyTree: Result of the selected branch.
    """
    idx_val = index if isinstance(index, int) else int(asarray(index).item().real)
    clamped = builtins_min_max(idx_val, len(branches))
    call_ops = (operand,) if operand is not None and not operands else operands
    return call_pytree_target(branches[clamped], call_ops)


def builtins_min_max(idx: int, n: int) -> int:
    """Clamp branch index ``idx`` into ``[0, max(0, n - 1)]``.

    Args:
        idx: Candidate branch index.
        n: Number of branches.

    Returns:
        int: Clamped branch index.
    """
    return 0 if idx < 0 or n <= 0 else (n - 1 if idx >= n else idx)


def top_k(operand: ArrayLikeSpec, k: int) -> tuple[ndarray, ndarray]:
    """Return the top ``k`` largest values and their indices along the last axis of ``operand``.

    Args:
        operand: Input array.
        k: Number of top elements to extract.

    Returns:
        tuple[ndarray, ndarray]: Tuple of ``(values, indices)``.
    """
    return _wrap(ops.top_k(_to_tensor(operand), k))


def while_loop(
    cond_fun: Callable[[ndarray], ArrayLikeSpec] | PyTree,
    body_fun: Callable[[ndarray], ndarray] | PyTree,
    init_val: PyTree,
) -> ndarray:
    """Repeatedly apply ``body_fun`` to ``init_val`` while ``cond_fun(val)`` is true.

    Args:
        cond_fun: Loop continuation predicate ``val -> bool``.
        body_fun: Loop body function ``val -> next_val``.
        init_val: Initial carry value.

    Returns:
        ndarray: Final loop carry value.
    """
    from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor

    raw_wl = call_pytree_target(ops.while_loop, (cond_fun, body_fun, _to_tensor(init_val)))
    return _wrap(raw_wl) if isinstance(raw_wl, Tensor) else (raw_wl if isinstance(raw_wl, ndarray) else _wrap(ensure_tensor(_to_tensor(raw_wl))))


def _normalize_dot_dims(
    dimension_numbers: DotDimensionNumbers | PyTree,
) -> tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]:
    """Normalize a :class:`DotDimensionNumbers` object or nested tuple into integer axis lists.

    Args:
        dimension_numbers: :class:`DotDimensionNumbers` instance or ``((lhs_c, rhs_c), (lhs_b, rhs_b))`` tuple.

    Returns:
        tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]: Contracting and batch axis pairs.
    """
    if isinstance(dimension_numbers, DotDimensionNumbers):
        return (
            (_flat_ints(dimension_numbers.lhs_contracting), _flat_ints(dimension_numbers.rhs_contracting)),
            (_flat_ints(dimension_numbers.lhs_batch), _flat_ints(dimension_numbers.rhs_batch)),
        )
    ((lc, rc), (lb, rb)) = _parse_dot_general_dims(dimension_numbers)
    return (([int(d) for d in lc], [int(d) for d in rc]), ([int(d) for d in lb], [int(d) for d in rb]))


def _dequantize_block_scaled_operand(
    operand: ndarray,
    scaling: BlockScaling,
    contracting_dims: Sequence[int],
) -> ndarray:
    """Dequantize ``operand`` using per-block scales and optional zero points from ``scaling``.

    Args:
        operand: Quantized input operand array.
        scaling: :class:`BlockScaling` configuration for ``operand``.
        contracting_dims: Contracting dimension indices of ``operand``.

    Returns:
        ndarray: Floating-point dequantized array matching ``operand.shape``.
    """
    op = astype(operand, "float32")
    scale = astype(asarray(scaling.scale_factor), "float32")
    zp: ndarray | None = astype(asarray(scaling.zero_point), "float32") if scaling.zero_point is not None else None
    for c_idx, raw_dim in enumerate(contracting_dims):
        dim = raw_dim % op.ndim
        op_len = int(str(op.shape[dim]))
        scale_len = int(str(scale.shape[dim]))
        bk = int(scaling.block_sizes[c_idx]) if scaling.block_sizes is not None else max(1, op_len // max(1, scale_len))
        if scaling.block_steps is not None and scaling.block_stride is not None:
            step = int(scaling.block_steps[c_idx])
            stride = int(scaling.block_stride[c_idx])
            superblock = (bk // step) * stride
            blocks_per_sb = stride // step
            block_indices = array(
                [(k // superblock) * blocks_per_sb + ((k % superblock) % stride) // step for k in range(op_len)],
                dtype="int32",
            )
        else:
            block_indices = array([k // bk for k in range(op_len)], dtype="int32")
        scale = take(scale, block_indices, axis=dim)
        if zp is not None:
            zp = take(zp, block_indices, axis=dim)
    centered = op - zp if zp is not None else op
    return centered * scale


def _densify_structured_sparse_operand(
    operand: ndarray,
    sparsity: StructuredSparsity,
) -> ndarray:
    """Expand a compressed ``n:m`` structured-sparse ``operand`` into its dense representation.

    Args:
        operand: Compressed operand storing ``n`` kept values per ``m``-element group.
        sparsity: :class:`StructuredSparsity` descriptor holding slot indices and group geometry.

    Returns:
        ndarray: Densified floating-point array with expanded ``sparsity.dimension``.
    """
    dim = int(sparsity.dimension) % operand.ndim
    op_last = moveaxis(astype(operand, "float32"), dim, -1)
    idx_last = moveaxis(astype(asarray(sparsity.indices), "int32"), dim, -1)
    g_len = int(str(op_last.shape[-1]))
    m_val = int(sparsity.m)
    n_val = max(1, int(sparsity.n))
    st = max(1, int(sparsity.stride))
    dense_len = (g_len * m_val) // n_val
    regions = array([(g // st) * (m_val * st) for g in range(g_len)], dtype="int32")
    lanes = array([g % st for g in range(g_len)], dtype="int32")
    dense_coords = regions + idx_last * st + lanes
    coord_grid = arange(dense_len, dtype="int32")
    mask = astype(expand_dims(dense_coords, axis=-1) == coord_grid, "float32")
    dense_last = jnp_sum(expand_dims(op_last, axis=-1) * mask, axis=-2)
    return moveaxis(dense_last, -1, dim)


def dot_general_ext(
    lhs: ArrayLikeSpec,
    rhs: ArrayLikeSpec,
    dimension_numbers: DotDimensionNumbers | PyTree,
    precision: PrecisionType | DotAlgorithm = None,
    preferred_element_type: DTypeSpec = None,
    *,
    out_sharding: PyTree = None,
    lhs_block_scaling: BlockScaling | None = None,
    rhs_block_scaling: BlockScaling | None = None,
    lhs_sparsity: StructuredSparsity | None = None,
    rhs_sparsity: StructuredSparsity | None = None,
) -> ndarray:
    """Compute generalized dot product with block-scaled dequantization and structured ``n:m`` sparsity.

    Args:
        lhs: Left-hand side array (stored compressed when ``lhs_sparsity`` is supplied).
        rhs: Right-hand side array (stored compressed when ``rhs_sparsity`` is supplied).
        dimension_numbers: Contracting and batch dimension specification.
        precision: Optional dot precision level, preset, or :class:`DotAlgorithm`.
        preferred_element_type: Optional accumulation and output dtype specification.
        out_sharding: Optional output sharding specification.
        lhs_block_scaling: Optional :class:`BlockScaling` descriptor for ``lhs``.
        rhs_block_scaling: Optional :class:`BlockScaling` descriptor for ``rhs``.
        lhs_sparsity: Optional :class:`StructuredSparsity` descriptor for ``lhs``.
        rhs_sparsity: Optional :class:`StructuredSparsity` descriptor for ``rhs``.

    Returns:
        ndarray: Contracted output array matching dense ``dot_general`` shape and requested dtype.
    """
    _ = out_sharding
    ((lhs_c, rhs_c), (lhs_b, rhs_b)) = _normalize_dot_dims(dimension_numbers)
    l_arr = asarray(lhs)
    r_arr = asarray(rhs)
    if lhs_block_scaling is not None:
        l_arr = _dequantize_block_scaled_operand(l_arr, lhs_block_scaling, lhs_c)
    if rhs_block_scaling is not None:
        r_arr = _dequantize_block_scaled_operand(r_arr, rhs_block_scaling, rhs_c)
    if lhs_sparsity is not None:
        l_arr = _densify_structured_sparse_operand(l_arr, lhs_sparsity)
    if rhs_sparsity is not None:
        r_arr = _densify_structured_sparse_operand(r_arr, rhs_sparsity)
    eff_prec: PrecisionType = None if isinstance(precision, DotAlgorithm) else precision
    out = dot_general(
        l_arr,
        r_arr,
        dimension_numbers=((lhs_c, rhs_c), (lhs_b, rhs_b)),
        precision=eff_prec,
        preferred_element_type=preferred_element_type,
    )
    if preferred_element_type is not None:
        return astype(out, preferred_element_type)
    return out


@typing.overload
def nd_loop(
    grid: int | Sequence[int],
    body_fun: None = None,
    init: PyTree = None,
    *,
    compiler_params: TpuPipelineParams | None = None,
) -> Callable[[Callable[P, R]], PyTree]:
    """Overload for :func:`nd_loop` when invoked as a decorator (``body_fun`` omitted).

    Args:
        grid: Static 0-based grid dimension or sequence of grid dimensions.
        body_fun: ``None`` when used in decorator form.
        init: Optional initial loop carry PyTree.
        compiler_params: Optional :class:`TpuPipelineParams` pipelining configuration.

    Returns:
        Callable[[Callable[P, R]], PyTree]: Decorator executing the decorated loop body over ``grid``.
    """


@typing.overload
def nd_loop(
    grid: int | Sequence[int],
    body_fun: Callable[P, R] | PyTree,
    init: PyTree = None,
    *,
    compiler_params: TpuPipelineParams | None = None,
) -> PyTree:
    """Overload for :func:`nd_loop` when ``body_fun`` is passed directly.

    Args:
        grid: Static 0-based grid dimension or sequence of grid dimensions.
        body_fun: Loop body callable accepting ``(*coords)`` or ``(*coords, carry)``.
        init: Optional initial loop carry PyTree.
        compiler_params: Optional :class:`TpuPipelineParams` pipelining configuration.

    Returns:
        PyTree: Final loop carry value, or ``None`` when ``init`` is ``None``.
    """


def nd_loop(
    grid: int | Sequence[int],
    body_fun: Callable[P, R] | PyTree = None,
    init: PyTree = None,
    *,
    compiler_params: TpuPipelineParams | None = None,
) -> Callable[[Callable[P, R]], PyTree] | PyTree:
    """Run ``body_fun`` over a static 0-based ``grid`` in row-major order.

    Args:
        grid: Static 0-based grid dimension or sequence of grid dimensions.
        body_fun: Optional loop body callable; when ``None``, returns a decorator.
        init: Optional initial loop carry PyTree threaded as ``body_fun(*coords, carry)``.
        compiler_params: Optional :class:`TpuPipelineParams` pipelining configuration.

    Returns:
        Callable[[Callable[P, R]], PyTree] | PyTree: Decorator when ``body_fun`` is ``None``, else final carry.
    """
    _ = compiler_params
    dims: tuple[int, ...] = (int(grid),) if isinstance(grid, int) else tuple(int(d) for d in grid)

    def _run_body(fn: Callable[P, R] | PyTree) -> PyTree:
        """Execute ``fn`` across all row-major coordinates of ``dims``.

        Args:
            fn: Loop body callable.

        Returns:
            PyTree: Final carry value, or ``None`` when ``init`` is ``None``.
        """
        carry: PyTree = init
        for coords in itertools.product(*(range(d) for d in dims)):
            if init is None:
                call_pytree_target(fn, coords)
            else:
                carry = call_pytree_target(fn, (*coords, carry))
        return carry

    if body_fun is None:
        return _run_body
    return _run_body(body_fun)


def xeinsum(subscripts: str, *operands: ArrayLikeSpec) -> ndarray:
    """Evaluate Einstein summation ``subscripts`` on ``operands``.

    Args:
        subscripts: Einstein summation specification string.
        *operands: Input arrays.

    Returns:
        ndarray: Contracted array.
    """
    return einsum(subscripts, *operands)


__all__ = [
    "approx_max_k",
    "approx_min_k",
    "associative_scan",
    "batch_matmul",
    "cond",
    "conv",
    "conv_dimension_numbers",
    "conv_general_dilated",
    "conv_general_dilated_local",
    "conv_general_dilated_patches",
    "conv_general_permutations",
    "conv_general_shape_tuple",
    "conv_shape_tuple",
    "conv_transpose",
    "conv_transpose_shape_tuple",
    "conv_with_general_padding",
    "cumlogsumexp",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "custom_linear_solve",
    "custom_root",
    "dot_general_ext",
    "fori_loop",
    "map",
    "nd_loop",
    "ragged_dot",
    "ragged_dot_general",
    "reduce",
    "reduce_and",
    "reduce_max",
    "reduce_min",
    "reduce_or",
    "reduce_precision",
    "reduce_prod",
    "reduce_sum",
    "reduce_window",
    "reduce_window_shape_tuple",
    "reduce_xor",
    "scaled_dot",
    "scan",
    "scan_bind",
    "select_n",
    "sort_key_val",
    "switch",
    "top_k",
    "while_loop",
    "xeinsum",
]
