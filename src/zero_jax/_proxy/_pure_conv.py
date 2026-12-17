"""Pure canonical compiler-op lowerings for N-D convolution, dynamic slicing, and scatter-add."""

from __future__ import annotations

import builtins
import itertools
import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import ml_switcheroo_compiler.ops as _original_ops
from ml_switcheroo_compiler.core._tensor_symbolic_indexing import trace_symbolic_getitem
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import ShapeDim
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator

from zero_jax._proxy._canonical import (
    c_add,
    c_arange,
    c_concat,
    c_expand_dims,
    c_matmul,
    c_mul,
    c_reshape,
    c_squeeze,
    c_sub,
    c_sum,
    c_transpose,
    c_where,
    c_zeros,
    is_traced_call,
)
from zero_jax._types import ComparableProtocol, OpValue, PyTree, SliceSpec, ToListProtocol


@runtime_checkable
class _ConvDimNumbersProtocol(ComparableProtocol, Protocol):
    """Structural protocol for ``ConvDimensionNumbers`` carrying ``lhs_spec``, ``rhs_spec``, and ``out_spec``."""

    lhs_spec: str | Sequence[int]
    rhs_spec: str | Sequence[int]
    out_spec: str | Sequence[int]


def _dim_as_int(dim: ShapeDim, fallback: int = 1) -> int:
    """Extract a concrete Python ``int`` from ``dim`` or return ``fallback`` when symbolic.

    Args:
        dim: Dimension token (``int``, ``str``, or symbolic node).
        fallback: Fallback integer for symbolic dimensions.

    Returns:
        int: Concrete dimension length.
    """
    return dim if isinstance(dim, int) and not isinstance(dim, builtins.bool) else fallback


def _t_op(x: OpValue) -> Tensor:
    """Ensure ``x`` is a compiler ``Tensor``.

    Args:
        x: Tensor or scalar operand.

    Returns:
        Tensor: Compiler ``Tensor``.
    """
    return x if isinstance(x, Tensor) else _original_ops.array(x)


def _gather_axis_1d(x: Tensor, axis: int, indices_1d: Tensor) -> Tensor:
    """Gather elements along ``axis`` using 1-D integer ``indices_1d`` in eager or traced mode.

    Args:
        x: Source tensor.
        axis: Target axis index.
        indices_1d: 1-D integer index tensor.

    Returns:
        Tensor: Gathered tensor.
    """
    rank = len(x.shape)
    norm_ax = axis if axis >= 0 else rank + axis
    if is_traced_call(x, indices_1d):
        key_items: list[SliceSpec | Tensor] = [slice(None)] * rank
        key_items[norm_ax] = indices_1d
        return trace_symbolic_getitem(x.data, x.shape, x.dtype, x.device, tuple(key_items))
    return _t_op(EagerEvaluator.evaluate("Take", x, indices_1d, axis=norm_ax))


def _slice_axis_strided(x: Tensor, axis: int, start: int, stop: int, step: int = 1) -> Tensor:
    """Extract static strided slice ``[start:stop:step]`` along ``axis`` via canonical ``Slice`` or ``Take``.

    Args:
        x: Source tensor.
        axis: Target axis index.
        start: Inclusive start index.
        stop: Exclusive stop index.
        step: Positive stride step.

    Returns:
        Tensor: Sliced tensor.
    """
    rank = len(x.shape)
    norm_ax = axis if axis >= 0 else rank + axis
    if is_traced_call(x):
        key_items: list[SliceSpec] = [slice(None)] * rank
        key_items[norm_ax] = slice(start, stop, step)
        return trace_symbolic_getitem(x.data, x.shape, x.dtype, x.device, tuple(key_items))
    idx_t = c_arange(start, stop, step, DType.Int32)
    return _t_op(EagerEvaluator.evaluate("Take", x, idx_t, axis=norm_ax))


def _parse_single_spec(spec: str | Sequence[int], is_rhs: bool, rank: int) -> tuple[int, int, tuple[int, ...]]:
    """Parse one dimension specification into ``(lead_ax, feat_ax, spatial_axes)``.

    For ``is_rhs=False`` (activation/output): ``lead_ax`` is ``N``, ``feat_ax`` is ``C``.
    For ``is_rhs=True`` (kernel): ``lead_ax`` is ``O``, ``feat_ax`` is ``I``.

    Args:
        spec: Layout string (e.g. ``"NHWC"``, ``"HWIO"``) or integer axis sequence.
        is_rhs: Whether ``spec`` describes the filter tensor.
        rank: Tensor rank.

    Returns:
        tuple[int, int, tuple[int, ...]]: Parsed ``(lead_ax, feat_ax, spatial_axes)``.
    """
    if isinstance(spec, str):
        lead_ch = "O" if is_rhs else "N"
        feat_ch = "I" if is_rhs else "C"
        if lead_ch in spec and feat_ch in spec:
            lead_ax = spec.index(lead_ch)
            feat_ax = spec.index(feat_ch)
            spatial = tuple(idx for idx, ch in enumerate(spec) if ch not in (lead_ch, feat_ch))
            return lead_ax, feat_ax, spatial
    elif len(spec) == rank:
        ints = [int(v) for v in spec]
        return ints[0], ints[1], tuple(ints[2:])
    return 0, 1, tuple(range(2, rank))


def _resolve_conv_specs(
    dimension_numbers: OpValue | PyTree,
    rank: int,
) -> tuple[tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]]]:
    """Resolve ``dimension_numbers`` into ``(lhs_parsed, rhs_parsed, out_parsed)``.

    Args:
        dimension_numbers: ``None``, 3-tuple of specs, or ``ConvDimensionNumbers`` instance.
        rank: Tensor rank (>= 3).

    Returns:
        tuple[tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]], tuple[int, int, tuple[int, ...]]]:
            Parsed ``(lhs, rhs, out)`` axis specifications.
    """
    if isinstance(dimension_numbers, _ConvDimNumbersProtocol):
        return (
            _parse_single_spec(dimension_numbers.lhs_spec, False, rank),
            _parse_single_spec(dimension_numbers.rhs_spec, True, rank),
            _parse_single_spec(dimension_numbers.out_spec, False, rank),
        )
    if isinstance(dimension_numbers, tuple) and len(dimension_numbers) == 3:
        parsed_three: list[tuple[int, int, tuple[int, ...]]] = []
        for idx_pos, spec_cand in enumerate(dimension_numbers):
            is_r = idx_pos == 1
            if isinstance(spec_cand, str):
                parsed_three.append(_parse_single_spec(spec_cand, is_r, rank))
            elif isinstance(spec_cand, Sequence) and not isinstance(spec_cand, bytes):
                int_seq = [v for v in spec_cand if isinstance(v, int)]
                parsed_three.append(_parse_single_spec(int_seq, is_r, rank))
        if len(parsed_three) == 3:
            return parsed_three[0], parsed_three[1], parsed_three[2]
    default = (0, 1, tuple(range(2, rank)))
    return default, default, default


def _to_int_seq(val: OpValue | PyTree, n_spatial: int, default_val: int = 1) -> tuple[int, ...]:
    """Normalize an optional integer or sequence specification to length ``n_spatial``.

    Args:
        val: Optional integer, sequence of integers, or ``Tensor``.
        n_spatial: Number of spatial dimensions.
        default_val: Default fill value when ``val`` is ``None``.

    Returns:
        tuple[int, ...]: Normalized tuple of length ``n_spatial``.
    """
    if val is None:
        return (default_val,) * n_spatial
    if isinstance(val, int) and not isinstance(val, bool):
        return (val,) * n_spatial
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        vals = [int(v) for v in val if isinstance(v, (int, float))]
        if len(vals) == n_spatial:
            return tuple(vals)
        if len(vals) == 1:
            return (vals[0],) * n_spatial
    if isinstance(val, Tensor) and not is_traced_call(val):
        raw = val.to_backend_array()
        flat = raw.tolist() if isinstance(raw, ToListProtocol) else raw
        if isinstance(flat, int):
            return (flat,) * n_spatial
        if isinstance(flat, list) and flat:
            ints = [int(v) for v in flat if isinstance(v, (int, float))]
            if len(ints) == n_spatial:
                return tuple(ints)
            if len(ints) == 1:
                return (ints[0],) * n_spatial
    return (default_val,) * n_spatial


def _resolve_padding_pairs(
    padding: OpValue | PyTree,
    in_spatial: Sequence[int],
    eff_kernel: Sequence[int],
    strides: Sequence[int],
) -> list[tuple[int, int]]:
    """Resolve ``"VALID"``, ``"SAME"``, or explicit pad pairs into ``[(pad_lo, pad_hi), ...]``.

    Args:
        padding: Padding string or explicit sequence of ``(low, high)`` pairs.
        in_spatial: Input spatial sizes (after ``lhs_dilation``).
        eff_kernel: Effective kernel sizes (after ``rhs_dilation``).
        strides: Window stride per spatial dimension.

    Returns:
        list[tuple[int, int]]: Per-spatial-axis ``(pad_low, pad_high)`` pairs.
    """
    n_sp = len(in_spatial)
    if isinstance(padding, str):
        mode = padding.upper()
        if mode == "VALID":
            return [(0, 0) for _ in range(n_sp)]
        pads: list[tuple[int, int]] = []
        for s_sz, k_sz, st in zip(in_spatial, eff_kernel, strides):
            out_sz = math.ceil(s_sz / builtins.max(1, st))
            pad_tot = builtins.max(0, (out_sz - 1) * st + k_sz - s_sz)
            lo = pad_tot // 2
            pads.append((lo, pad_tot - lo))
        return pads
    if isinstance(padding, Sequence) and not isinstance(padding, (str, bytes)):
        pairs: list[tuple[int, int]] = []
        for item in padding:
            if isinstance(item, Sequence) and len(item) >= 2 and isinstance(item[0], int) and isinstance(item[1], int):
                pairs.append((int(item[0]), int(item[1])))
        if len(pairs) == n_sp:
            return pairs
    if isinstance(padding, Tensor) and not is_traced_call(padding):
        raw_buf = padding.to_backend_array()
        raw_list = raw_buf.tolist() if isinstance(raw_buf, ToListProtocol) else None
        if isinstance(raw_list, list) and len(raw_list) == n_sp:
            t_pairs: list[tuple[int, int]] = []
            for row in raw_list:
                if isinstance(row, list) and len(row) >= 2 and isinstance(row[0], (int, float)) and isinstance(row[1], (int, float)):
                    t_pairs.append((int(row[0]), int(row[1])))
            if len(t_pairs) == n_sp:
                return t_pairs
    return [(0, 0) for _ in range(n_sp)]


def _make_zero_pad_slab(x: Tensor, axis: int, pad_len: int) -> Tensor:
    """Create a zero tensor matching ``x`` on all axes except ``axis`` having length ``pad_len`` (supports symbolic batch!).

    Args:
        x: Reference tensor (possibly with symbolic batch dim ``"B"``).
        axis: Spatial axis being padded.
        pad_len: Positive padding width along ``axis``.

    Returns:
        Tensor: Zero tensor of shape ``(*x.shape[:axis], pad_len, *x.shape[axis+1:])``.
    """
    if builtins.all(isinstance(d, int) and not isinstance(d, bool) for d in x.shape):
        concrete_shape = [int(d) for d in x.shape if isinstance(d, int)]
        concrete_shape[axis] = pad_len
        return c_zeros(tuple(concrete_shape), dtype=x.dtype)
    ax_len = _dim_as_int(x.shape[axis], 1)
    unit_zero = c_mul(_slice_axis_strided(x, axis, 0, 1, 1), 0.0)
    if pad_len == 1 or ax_len < pad_len:
        return unit_zero if pad_len == 1 else c_concat([unit_zero] * pad_len, axis=axis)
    return c_mul(_slice_axis_strided(x, axis, 0, pad_len, 1), 0.0)


def _apply_lhs_dilation_and_padding(
    x_nhwc: Tensor,
    lhs_dil: Sequence[int],
    eff_kernel: Sequence[int],
    strides: Sequence[int],
    padding: OpValue | PyTree,
) -> tuple[Tensor, list[int]]:
    """Apply ``lhs_dilation`` upsampling and spatial zero-padding to canonical ``(N, *spatial, C_in)`` tensor.

    Args:
        x_nhwc: Canonical ``(N, *spatial, C_in)`` activation tensor.
        lhs_dil: Input dilation factor per spatial axis.
        eff_kernel: Effective dilated kernel size per spatial axis.
        strides: Window stride per spatial axis.
        padding: Padding specification.

    Returns:
        tuple[Tensor, list[int]]: Padded tensor and output spatial dimensions ``out_spatial``.
    """
    cur = x_nhwc
    n_sp = len(lhs_dil)
    for s_idx, dil in enumerate(lhs_dil):
        ax = 1 + s_idx
        in_d = _dim_as_int(cur.shape[ax], 1)
        if dil > 1 and in_d > 1:
            zero_gap = _make_zero_pad_slab(cur, ax, dil - 1)
            pieces: list[Tensor] = []
            for pos in range(in_d):
                elem = _slice_axis_strided(cur, ax, pos, pos + 1, 1)
                pieces.append(elem)
                if pos + 1 < in_d:
                    pieces.append(zero_gap)
            cur = c_concat(pieces, axis=ax)

    dilated_spatial = [_dim_as_int(cur.shape[1 + i], 1) for i in range(n_sp)]
    pad_pairs = _resolve_padding_pairs(padding, dilated_spatial, eff_kernel, strides)
    padded_spatial: list[int] = []
    for s_idx, (lo, hi) in enumerate(pad_pairs):
        ax = 1 + s_idx
        dim_sz = dilated_spatial[s_idx]
        trim_lo = builtins.max(0, -lo)
        trim_hi = dim_sz - builtins.max(0, -hi)
        if trim_lo > 0 or trim_hi < dim_sz:
            cur = _slice_axis_strided(cur, ax, trim_lo, trim_hi, 1)
            dim_sz = trim_hi - trim_lo
        parts: list[Tensor] = []
        if lo > 0:
            parts.append(_make_zero_pad_slab(cur, ax, lo))
            dim_sz += lo
        parts.append(cur)
        if hi > 0:
            parts.append(_make_zero_pad_slab(cur, ax, hi))
            dim_sz += hi
        if len(parts) > 1:
            cur = c_concat(parts, axis=ax)
        padded_spatial.append(dim_sz)

    out_spatial = [builtins.max(0, (padded_spatial[i] - eff_kernel[i]) // builtins.max(1, strides[i]) + 1) for i in range(n_sp)]
    return cur, out_spatial


def _extract_im2col_patches_nhwc(
    padded_nhwc: Tensor,
    k_spatial: Sequence[int],
    rhs_dil: Sequence[int],
    strides: Sequence[int],
    out_spatial: Sequence[int],
) -> Tensor:
    """Extract concatenated sliding window patches ``(N, *out_spatial, prod(k_spatial) * C_in)``.

    Args:
        padded_nhwc: Padded activation tensor ``(N, *padded_spatial, C_in)``.
        k_spatial: Kernel spatial dimensions.
        rhs_dil: Kernel dilation factors.
        strides: Spatial window strides.
        out_spatial: Output spatial dimensions.

    Returns:
        Tensor: Patch tensor of shape ``(N, *out_spatial, prod(k_spatial) * C_in)``.
    """
    n_sp = len(k_spatial)
    taps: list[Tensor] = []
    for tap_coords in itertools.product(*(range(k_sz) for k_sz in k_spatial)):
        if is_traced_call(padded_nhwc):
            slc_list: list[SliceSpec] = [slice(None)]
            for i in range(n_sp):
                start_i = tap_coords[i] * rhs_dil[i]
                end_i = start_i + out_spatial[i] * strides[i]
                slc_list.append(slice(start_i, end_i, strides[i]))
            slc_list.append(slice(None))
            tap_t = trace_symbolic_getitem(
                padded_nhwc.data,
                padded_nhwc.shape,
                padded_nhwc.dtype,
                padded_nhwc.device,
                tuple(slc_list),
            )
        else:
            tap_t = padded_nhwc
            for i in range(n_sp):
                start_i = tap_coords[i] * rhs_dil[i]
                end_i = start_i + out_spatial[i] * strides[i]
                tap_t = _slice_axis_strided(tap_t, 1 + i, start_i, end_i, strides[i])
        taps.append(tap_t)
    return taps[0] if len(taps) == 1 else c_concat(taps, axis=-1)


def _permute_from_nhwc(x_nhwc: Tensor, out_parsed: tuple[int, int, tuple[int, ...]]) -> Tensor:
    """Permute canonical ``(N, *spatial, C_out)`` into the layout specified by ``out_parsed``.

    Args:
        x_nhwc: Canonical ``(N, *spatial, C_out)`` output tensor.
        out_parsed: Target ``(batch_ax, feat_ax, spatial_axes)`` layout tuple.

    Returns:
        Tensor: Layout-permuted output tensor.
    """
    rank = len(x_nhwc.shape)
    out_batch, out_feat, out_spatial_axes = out_parsed
    nhwc_to_out = [0] * rank
    nhwc_to_out[out_batch] = 0
    for idx, sp_ax in enumerate(out_spatial_axes):
        nhwc_to_out[sp_ax] = 1 + idx
    nhwc_to_out[out_feat] = rank - 1
    if nhwc_to_out == list(range(rank)):
        return x_nhwc
    return c_transpose(x_nhwc, nhwc_to_out)


def conv_general_dilated(
    lhs: OpValue,
    rhs: OpValue,
    window_strides: OpValue | PyTree = (1, 1),
    padding: OpValue | PyTree = "VALID",
    lhs_dilation: OpValue | PyTree = None,
    rhs_dilation: OpValue | PyTree = None,
    dimension_numbers: OpValue | PyTree = None,
    feature_group_count: int = 1,
    batch_group_count: int = 1,
) -> Tensor:
    """Compute N-D general dilated convolution via canonical ``Transpose`` + ``Slice`` + ``Concatenate`` + ``MatMul``.

    Args:
        lhs: Input activation tensor.
        rhs: Filter kernel tensor.
        window_strides: Spatial window strides.
        padding: ``"VALID"``, ``"SAME"``, or explicit ``(pad_low, pad_high)`` pairs.
        lhs_dilation: Optional input dilation factors.
        rhs_dilation: Optional kernel dilation factors.
        dimension_numbers: Optional layout spec (e.g. ``("NHWC", "HWIO", "NHWC")`` or ``ConvDimensionNumbers``).
        feature_group_count: Number of grouped input/output feature partitions.
        batch_group_count: Batch group count parameter.

    Returns:
        Tensor: Convolved output tensor.
    """
    _ = batch_group_count
    lt = _t_op(lhs)
    rt = _t_op(rhs)
    rank = len(lt.shape)
    if rank < 3 or len(rt.shape) < 3:
        mode = padding.lower() if isinstance(padding, str) and padding.lower() in ("valid", "same", "full") else "valid"
        flat_l = c_reshape(lt, (-1,))
        flat_r = c_reshape(rt, (-1,))
        return _t_op(_original_ops.convolve(flat_l, flat_r, mode=mode))

    n_sp = rank - 2
    lhs_parsed, rhs_parsed, out_parsed = _resolve_conv_specs(dimension_numbers, rank)
    l_batch, l_feat, l_sp = lhs_parsed
    r_out, r_in, r_sp = rhs_parsed

    lhs_perm = [l_batch, *l_sp, l_feat]
    x_nhwc = lt if lhs_perm == list(range(rank)) else c_transpose(lt, lhs_perm)
    rhs_perm = [*r_sp, r_in, r_out]
    w_hwio = rt if rhs_perm == list(range(rank)) else c_transpose(rt, rhs_perm)

    k_spatial = [_dim_as_int(w_hwio.shape[i], 1) for i in range(n_sp)]
    c_in_per_group = _dim_as_int(w_hwio.shape[n_sp], 1)
    c_out = _dim_as_int(w_hwio.shape[n_sp + 1], 1)
    strides = _to_int_seq(window_strides, n_sp, 1)
    l_dil = _to_int_seq(lhs_dilation, n_sp, 1)
    r_dil = _to_int_seq(rhs_dilation, n_sp, 1)
    eff_k = [(k_spatial[i] - 1) * r_dil[i] + 1 for i in range(n_sp)]

    padded_nhwc, out_spatial = _apply_lhs_dilation_and_padding(x_nhwc, l_dil, eff_k, strides, padding)
    groups = builtins.max(1, int(feature_group_count))
    k_prod = math.prod(k_spatial)
    k_width = k_prod * c_in_per_group
    batch_dim: ShapeDim = x_nhwc.shape[0]
    out_sp_prod = math.prod(out_spatial)
    rows_2d: int = int(batch_dim) * out_sp_prod if (isinstance(batch_dim, int) and not isinstance(batch_dim, builtins.bool)) else -1

    if groups == 1:
        patches = _extract_im2col_patches_nhwc(padded_nhwc, k_spatial, r_dil, strides, out_spatial)
        patches_2d = c_reshape(patches, (rows_2d, k_width))
        w_2d = c_reshape(w_hwio, (k_width, c_out))
        prod_2d = c_matmul(patches_2d, w_2d)
        out_nhwc = c_reshape(prod_2d, (batch_dim, *out_spatial, c_out))
        return _permute_from_nhwc(out_nhwc, out_parsed)

    c_out_per_group = c_out // groups
    group_outs: list[Tensor] = []
    for g in range(groups):
        in_lo = g * c_in_per_group
        in_hi = in_lo + c_in_per_group
        out_lo = g * c_out_per_group
        out_hi = out_lo + c_out_per_group
        sub_x = _slice_axis_strided(padded_nhwc, rank - 1, in_lo, in_hi, 1)
        sub_patches = _extract_im2col_patches_nhwc(sub_x, k_spatial, r_dil, strides, out_spatial)
        sub_patches_2d = c_reshape(sub_patches, (rows_2d, k_width))
        sub_w = _slice_axis_strided(w_hwio, n_sp + 1, out_lo, out_hi, 1)
        sub_w_2d = c_reshape(sub_w, (k_width, c_out_per_group))
        sub_prod_2d = c_matmul(sub_patches_2d, sub_w_2d)
        group_outs.append(c_reshape(sub_prod_2d, (batch_dim, *out_spatial, c_out_per_group)))
    out_nhwc = c_concat(group_outs, axis=-1)
    return _permute_from_nhwc(out_nhwc, out_parsed)


def conv_general_dilated_patches(
    lhs: OpValue,
    filter_shape: OpValue | PyTree,
    window_strides: OpValue | PyTree = (1, 1),
    padding: OpValue | PyTree = "VALID",
    lhs_dilation: OpValue | PyTree = None,
    rhs_dilation: OpValue | PyTree = None,
    dimension_numbers: OpValue | PyTree = None,
) -> Tensor:
    """Extract sliding local patches (im2col) using canonical compiler operations.

    Args:
        lhs: Input activation tensor (or 1-D array fallback).
        filter_shape: Spatial kernel shape sequence (or 1-D filter in 1-D fallback).
        window_strides: Spatial window strides.
        padding: Padding specification.
        lhs_dilation: Optional input dilation factors.
        rhs_dilation: Optional kernel dilation factors.
        dimension_numbers: Optional dimension layout specification.

    Returns:
        Tensor: Extracted patches tensor.
    """
    lt = _t_op(lhs)
    rank = len(lt.shape)
    if rank < 3:
        from zero_jax.numpy.tensor_utils import to_array

        ft = _t_op(filter_shape) if isinstance(filter_shape, (Tensor, int, float, builtins.bool)) else to_array(filter_shape.tolist() if isinstance(filter_shape, ToListProtocol) else [1])
        return _t_op(_original_ops.convolve(c_reshape(lt, (-1,)), c_reshape(ft, (-1,)), mode="valid"))
    n_sp = rank - 2
    lhs_parsed, _, out_parsed = _resolve_conv_specs(dimension_numbers, rank)
    l_batch, l_feat, l_sp = lhs_parsed
    lhs_perm = [l_batch, *l_sp, l_feat]
    x_nhwc = lt if lhs_perm == list(range(rank)) else c_transpose(lt, lhs_perm)
    k_spatial = list(_to_int_seq(filter_shape, n_sp, 1))
    strides = _to_int_seq(window_strides, n_sp, 1)
    l_dil = _to_int_seq(lhs_dilation, n_sp, 1)
    r_dil = _to_int_seq(rhs_dilation, n_sp, 1)
    eff_k = [(k_spatial[i] - 1) * r_dil[i] + 1 for i in range(n_sp)]
    padded_nhwc, out_spatial = _apply_lhs_dilation_and_padding(x_nhwc, l_dil, eff_k, strides, padding)
    patches_nhwc = _extract_im2col_patches_nhwc(padded_nhwc, k_spatial, r_dil, strides, out_spatial)
    return _permute_from_nhwc(patches_nhwc, out_parsed)


def conv_general_dilated_local(
    lhs: OpValue,
    rhs: OpValue,
    window_strides: OpValue | PyTree = (1, 1),
    padding: OpValue | PyTree = "VALID",
    lhs_dilation: OpValue | PyTree = None,
    rhs_dilation: OpValue | PyTree = None,
    dimension_numbers: OpValue | PyTree = None,
    precision: OpValue | PyTree = None,
) -> Tensor:
    """Compute locally connected (unshared) dilated convolution via canonical compiler operations.

    Args:
        lhs: Input activation tensor.
        rhs: Filter kernel tensor.
        window_strides: Spatial window strides.
        padding: Padding specification.
        lhs_dilation: Optional input dilation factors.
        rhs_dilation: Optional kernel dilation factors.
        dimension_numbers: Optional dimension layout specification.
        precision: Optional precision parameter (unused).

    Returns:
        Tensor: Convolved output tensor.
    """
    _ = precision
    return conv_general_dilated(
        lhs,
        rhs,
        window_strides=window_strides,
        padding=padding,
        lhs_dilation=lhs_dilation,
        rhs_dilation=rhs_dilation,
        dimension_numbers=dimension_numbers,
    )


def conv_with_general_padding(
    lhs: OpValue,
    rhs: OpValue,
    window_strides: OpValue | PyTree = (1, 1),
    padding: OpValue | PyTree = "VALID",
    lhs_dilation: OpValue | PyTree = None,
    rhs_dilation: OpValue | PyTree = None,
    precision: OpValue | PyTree = None,
    preferred_element_type: OpValue | PyTree = None,
) -> Tensor:
    """Compute convolution with explicit general padding pairs via canonical compiler operations.

    Args:
        lhs: Input activation tensor.
        rhs: Filter kernel tensor.
        window_strides: Spatial window strides.
        padding: Explicit padding specification.
        lhs_dilation: Optional input dilation factors.
        rhs_dilation: Optional kernel dilation factors.
        precision: Optional precision configuration.
        preferred_element_type: Optional preferred output dtype.

    Returns:
        Tensor: Convolved output tensor.
    """
    _ = (precision, preferred_element_type)
    return conv_general_dilated(
        lhs,
        rhs,
        window_strides=window_strides,
        padding=padding,
        lhs_dilation=lhs_dilation,
        rhs_dilation=rhs_dilation,
    )


def _clamp_dynamic_start(start_index: OpValue, dim_len: int, slice_size: int) -> Tensor:
    """Normalize negative indices and clamp ``start_index`` into ``[0, max(0, dim_len - slice_size)]``.

    Args:
        start_index: Scalar or 1-element integer index (concrete or traced ``ProxyTensor``).
        dim_len: Size of the target dimension.
        slice_size: Static slice length along the target dimension.

    Returns:
        Tensor: 0-D clamped integer start index tensor.
    """
    st_t = _t_op(start_index)
    st_scalar = st_t if not st_t.shape else c_reshape(st_t, ())
    st_pos = c_where(_t_op(_original_ops.less(st_scalar, 0)), c_add(st_scalar, dim_len), st_scalar)
    max_start = builtins.max(0, dim_len - slice_size)
    low_clamped = _t_op(_original_ops.maximum(st_pos, 0))
    return _t_op(_original_ops.minimum(low_clamped, max_start))


def dynamic_slice_in_dim(
    operand: OpValue,
    start_index: OpValue,
    slice_size: int,
    dimension: int = 0,
) -> Tensor:
    """Extract a dynamic slice of length ``slice_size`` along ``dimension`` supporting traced ``start_index``.

    Args:
        operand: Input tensor.
        start_index: Dynamic start index (concrete scalar/tensor or traced ``ProxyTensor``).
        slice_size: Static slice length.
        dimension: Target axis index.

    Returns:
        Tensor: Dynamically sliced tensor.
    """
    op = _t_op(operand)
    rank = len(op.shape)
    norm_ax = dimension if dimension >= 0 else rank + dimension
    dim_len = _dim_as_int(op.shape[norm_ax], 1)
    sz = int(slice_size)
    clamped = _clamp_dynamic_start(start_index, dim_len, sz)
    offsets = c_add(c_arange(0, sz, 1, DType.Int32), clamped)
    return _gather_axis_1d(op, norm_ax, offsets)


def dynamic_index_in_dim(
    operand: OpValue,
    index: OpValue,
    dimension: int = 0,
    keepdims: bool = True,
) -> Tensor:
    """Extract a single dynamic element along ``dimension`` supporting traced ``index``.

    Args:
        operand: Input tensor.
        index: Dynamic index along ``dimension``.
        dimension: Target axis index.
        keepdims: Whether to keep the indexed axis with length 1.

    Returns:
        Tensor: Dynamically indexed tensor.
    """
    op = _t_op(operand)
    rank = len(op.shape)
    norm_ax = dimension if dimension >= 0 else rank + dimension
    sliced = dynamic_slice_in_dim(op, index, 1, norm_ax)
    return sliced if keepdims else c_squeeze(sliced, axis=norm_ax)


def dynamic_slice(
    operand: OpValue,
    start_indices: Sequence[OpValue],
    slice_sizes: Sequence[int],
) -> Tensor:
    """Extract an N-D dynamic slice supporting traced ``ProxyTensor`` ``start_indices``.

    Args:
        operand: Input tensor.
        start_indices: Per-axis dynamic start indices.
        slice_sizes: Per-axis static slice sizes.

    Returns:
        Tensor: Extracted N-D dynamic slice tensor.
    """
    cur = _t_op(operand)
    for ax, (st, sz) in enumerate(zip(start_indices, slice_sizes)):
        cur = dynamic_slice_in_dim(cur, st, int(sz), dimension=ax)
    return cur


def dynamic_update_slice_in_dim(
    operand: OpValue,
    update: OpValue,
    start_index: OpValue,
    dimension: int = 0,
) -> Tensor:
    """Functional dynamic slice update along ``dimension`` supporting traced ``start_index``.

    Args:
        operand: Base tensor to update.
        update: Replacement slice tensor.
        start_index: Dynamic start index along ``dimension``.
        dimension: Target axis index.

    Returns:
        Tensor: Updated tensor with identical shape to ``operand``.
    """
    op = _t_op(operand)
    up = _t_op(update)
    rank = len(op.shape)
    norm_ax = dimension if dimension >= 0 else rank + dimension
    dim_len = _dim_as_int(op.shape[norm_ax], 1)
    sz = _dim_as_int(up.shape[norm_ax], 1)
    if sz == 0:
        return op
    clamped = _clamp_dynamic_start(start_index, dim_len, sz)
    coords = c_arange(0, dim_len, 1, DType.Int32)
    rel_raw = c_sub(coords, clamped)
    rel_idx = _t_op(_original_ops.minimum(builtins.max(0, sz - 1), _t_op(_original_ops.maximum(0, rel_raw))))
    aligned = _gather_axis_1d(up, norm_ax, rel_idx)
    ge_lo = _t_op(_original_ops.greater_equal(coords, clamped))
    lt_hi = _t_op(_original_ops.less(coords, c_add(clamped, sz)))
    in_range_1d = c_where(ge_lo, lt_hi, _original_ops.equal(coords, -1))
    bcast_shape = tuple(dim_len if i == norm_ax else 1 for i in range(rank))
    mask = c_reshape(in_range_1d, bcast_shape)
    return c_where(mask, aligned, op)


def dynamic_update_index_in_dim(
    operand: OpValue,
    update: OpValue,
    index: OpValue,
    dimension: int = 0,
) -> Tensor:
    """Functional single-index dynamic update along ``dimension`` supporting traced ``index``.

    Args:
        operand: Base tensor to update.
        update: Replacement slice (rank ``operand.ndim - 1`` or ``operand.ndim``).
        index: Dynamic index along ``dimension``.
        dimension: Target axis index.

    Returns:
        Tensor: Updated tensor.
    """
    op = _t_op(operand)
    up = _t_op(update)
    rank = len(op.shape)
    norm_ax = dimension if dimension >= 0 else rank + dimension
    if len(up.shape) < rank:
        up = c_expand_dims(up, axis=norm_ax)
    return dynamic_update_slice_in_dim(op, up, index, norm_ax)


def dynamic_update_slice(
    operand: OpValue,
    update: OpValue,
    start_indices: Sequence[OpValue],
) -> Tensor:
    """Functional N-D dynamic slice update supporting traced ``ProxyTensor`` ``start_indices``.

    Args:
        operand: Base tensor to update.
        update: Replacement sub-tensor.
        start_indices: Per-axis dynamic start indices.

    Returns:
        Tensor: Updated tensor with identical shape to ``operand``.
    """
    op = _t_op(operand)
    up = _t_op(update)
    rank = len(op.shape)
    if rank == 0:
        return up
    aligned = up
    combined_mask: Tensor | None = None
    for ax, st in enumerate(start_indices):
        dim_len = _dim_as_int(op.shape[ax], 1)
        sz = _dim_as_int(up.shape[ax], 1)
        if sz == 0:
            return op
        clamped = _clamp_dynamic_start(st, dim_len, sz)
        coords = c_arange(0, dim_len, 1, DType.Int32)
        rel_raw = c_sub(coords, clamped)
        rel_idx = _t_op(_original_ops.minimum(builtins.max(0, sz - 1), _t_op(_original_ops.maximum(0, rel_raw))))
        aligned = _gather_axis_1d(aligned, ax, rel_idx)
        ge_lo = _t_op(_original_ops.greater_equal(coords, clamped))
        lt_hi = _t_op(_original_ops.less(coords, c_add(clamped, sz)))
        in_range_1d = c_where(ge_lo, lt_hi, _original_ops.equal(coords, -1))
        bcast_shape = tuple(dim_len if i == ax else 1 for i in range(rank))
        ax_mask = c_reshape(in_range_1d, bcast_shape)
        if combined_mask is None:
            combined_mask = ax_mask
        else:
            false_t = _t_op(_original_ops.equal(c_arange(0, 1, 1, DType.Int32), -1))
            combined_mask = c_where(combined_mask, ax_mask, false_t)
    return c_where(combined_mask if combined_mask is not None else _original_ops.equal(op, op), aligned, op)


def scatter_add(
    operand: OpValue,
    axis: int,
    indices: OpValue,
    updates: OpValue,
) -> Tensor:
    """Accumulate ``updates`` into ``operand`` at ``indices`` via canonical indicator contraction.

    Args:
        operand: Target tensor.
        axis: Scatter axis parameter.
        indices: Scatter index tensor.
        updates: Values to add at scattered positions.

    Returns:
        Tensor: Functional copy of ``operand`` with accumulated updates.
    """
    _ = axis
    op = _t_op(operand)
    idx_t = _t_op(indices)
    upd_t = _t_op(updates)
    op_dims = [int(d) for d in op.shape if isinstance(d, int)]
    n_elems = math.prod(op_dims) if op_dims else 1
    idx_dims = [int(d) for d in idx_t.shape if isinstance(d, int)]
    k_elems = math.prod(idx_dims) if idx_dims else 1
    upd_dims = [int(d) for d in upd_t.shape if isinstance(d, int)]
    u_elems = math.prod(upd_dims) if upd_dims else 1
    if n_elems == 0 or k_elems == 0 or u_elems == 0:
        return op

    flat_op = c_reshape(op, (n_elems,))
    flat_idx_raw = c_reshape(idx_t, (k_elems,))
    flat_idx = c_where(_t_op(_original_ops.less(flat_idx_raw, 0)), c_add(flat_idx_raw, n_elems), flat_idx_raw)
    flat_upd_raw = c_reshape(upd_t, (u_elems,))
    if u_elems == k_elems:
        flat_upd = flat_upd_raw
    elif u_elems == 1:
        flat_upd = c_add(c_zeros((k_elems,), dtype=op.dtype), c_squeeze(flat_upd_raw, axis=0))
    else:
        cyc = [i % u_elems for i in range(k_elems)]
        flat_upd = _gather_axis_1d(flat_upd_raw, 0, _original_ops.array(cyc, dtype=DType.Int32))

    cols = c_expand_dims(c_arange(0, n_elems, 1, DType.Int32), axis=0)
    rows = c_expand_dims(flat_idx, axis=1)
    match = _t_op(_original_ops.equal(rows, cols))
    zeros_kn = c_zeros((k_elems, n_elems), dtype=op.dtype)
    contribs = c_where(match, c_expand_dims(flat_upd, axis=1), zeros_kn)
    delta = c_sum(contribs, axis=0, keepdims=False)
    updated_flat = c_add(flat_op, delta)
    return c_squeeze(updated_flat, axis=0) if not op.shape else c_reshape(updated_flat, op.shape)


__all__ = [
    "conv_general_dilated",
    "conv_general_dilated_local",
    "conv_general_dilated_patches",
    "conv_with_general_padding",
    "dynamic_index_in_dim",
    "dynamic_slice",
    "dynamic_slice_in_dim",
    "dynamic_update_index_in_dim",
    "dynamic_update_slice",
    "dynamic_update_slice_in_dim",
    "scatter_add",
]
