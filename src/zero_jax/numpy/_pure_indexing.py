"""Pure canonical compiler-op implementations for ``ndarray.__getitem__`` and ``.at[...]`` updates."""

from __future__ import annotations

import builtins
import math
import types
from collections.abc import Sequence

import ml_switcheroo_compiler.ops as _original_ops
from ml_switcheroo_compiler.core._tensor_symbolic_indexing import (
    _normalize_index_items,
    trace_symbolic_getitem,
)
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, ShapeDim
from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator

from zero_jax._proxy._canonical import (
    c_add,
    c_arange,
    c_cast,
    c_div,
    c_expand_dims,
    c_full,
    c_max,
    c_moveaxis,
    c_mul,
    c_pow,
    c_reshape,
    c_squeeze,
    c_sub,
    c_sum,
    c_where,
    c_zeros,
    is_traced_call,
)
from zero_jax._types import PyTree, SliceSpec


def _dim_as_int(dim: ShapeDim, fallback: int = 1) -> int:
    """Extract a concrete ``int`` from ``dim`` or return ``fallback`` when symbolic.

    Args:
        dim: Dimension token.
        fallback: Default length when ``dim`` is symbolic.

    Returns:
        int: Concrete dimension size.
    """
    return dim if isinstance(dim, int) and not isinstance(dim, builtins.bool) else fallback


def _t_op(x: OpValue) -> Tensor:
    """Ensure ``x`` is a compiler ``Tensor``.

    Args:
        x: Tensor or scalar operand.

    Returns:
        Tensor: Compiler ``Tensor``.
    """
    return ensure_tensor(x)


def _is_plain_int(val: OpValue | PyTree) -> bool:
    """Return ``True`` when ``val`` is an ``int`` and not a ``bool``.

    Args:
        val: Candidate index object.

    Returns:
        bool: ``True`` if ``val`` is a non-boolean integer.
    """
    return isinstance(val, int) and not isinstance(val, builtins.bool)


def _gather_1d(x: Tensor, axis: int, indices_1d: Tensor) -> Tensor:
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
    dim_sz = _dim_as_int(x.shape[norm_ax], 1)
    idx_len = _dim_as_int(indices_1d.shape[0], 0) if indices_1d.shape else 0
    if idx_len == 0:
        empty_shape = tuple(0 if i == norm_ax else int(d) for i, d in enumerate(x.shape) if isinstance(d, int))
        return c_zeros(empty_shape, dtype=x.dtype)
    norm_idx = c_where(_t_op(_original_ops.less(indices_1d, 0)), c_add(indices_1d, dim_sz), indices_1d)
    return _t_op(EagerEvaluator.evaluate("Take", x, norm_idx, axis=norm_ax))


def _gather_nd_axis(x: Tensor, axis: int, idx_tensor: Tensor) -> Tensor:
    """Gather elements along ``axis`` using an arbitrary-rank integer ``idx_tensor``.

    Args:
        x: Source tensor.
        axis: Target axis index.
        idx_tensor: Integer index tensor of arbitrary shape.

    Returns:
        Tensor: Gathered tensor of shape ``(*x.shape[:axis], *idx_tensor.shape, *x.shape[axis+1:])``.
    """
    rank = len(x.shape)
    norm_ax = axis if axis >= 0 else rank + axis
    if is_traced_call(x, idx_tensor):
        key_items: list[SliceSpec | Tensor] = [slice(None)] * rank
        key_items[norm_ax] = idx_tensor
        return trace_symbolic_getitem(x.data, x.shape, x.dtype, x.device, tuple(key_items))
    idx_dims = [int(d) for d in idx_tensor.shape if isinstance(d, int)]
    flat_len = math.prod(idx_dims) if idx_dims else (1 if not idx_tensor.shape else 0)
    out_shape: tuple[ShapeDim, ...] = (*x.shape[:norm_ax], *idx_tensor.shape, *x.shape[norm_ax + 1 :])
    if flat_len == 0:
        concrete_out = tuple(int(d) for d in out_shape if isinstance(d, int))
        return c_zeros(concrete_out, dtype=x.dtype)
    flat_idx = c_reshape(idx_tensor, (flat_len,))
    taken = _gather_1d(x, norm_ax, flat_idx)
    return c_reshape(taken, out_shape)


def _eager_boolean_mask(x: Tensor, mask: Tensor, axis: int = 0) -> Tensor:
    """Apply a boolean mask ``mask`` starting at ``axis`` using compiler ``Extract`` or ``Compress`` IR ops.

    Args:
        x: Source tensor.
        mask: Boolean mask tensor.
        axis: Starting axis in ``x`` aligned with ``mask``.

    Returns:
        Tensor: Boolean-filtered tensor.
    """
    if len(x.shape) == 0 and len(mask.shape) == 0:
        keep = builtins.bool(mask.item())
        return c_reshape(x, (1,)) if keep else c_zeros((0,), dtype=x.dtype)
    if axis == 0 and len(mask.shape) == len(x.shape) and tuple(mask.shape) == tuple(x.shape):
        return _t_op(EagerEvaluator.evaluate("Extract", mask, x))
    if len(mask.shape) == 1:
        return _t_op(EagerEvaluator.evaluate("Compress", mask, x, axis=axis))
    k_rank = len(mask.shape)
    prefix_dims = [int(d) for d in x.shape[axis : axis + k_rank] if isinstance(d, int)]
    merged = math.prod(prefix_dims)
    new_x_shape: tuple[ShapeDim, ...] = (*x.shape[:axis], merged, *x.shape[axis + k_rank :])
    flat_x = c_reshape(x, new_x_shape)
    flat_m = c_reshape(mask, (merged,))
    return _t_op(EagerEvaluator.evaluate("Compress", flat_m, flat_x, axis=axis))


def _multi_axis_int_gather(
    cur: Tensor,
    adv_specs: Sequence[tuple[int, Tensor]],
) -> Tensor:
    """Execute multi-axis integer array indexing (e.g. ``cur[rows, cols]``) in eager or traced mode.

    Args:
        cur: Intermediate tensor after basic slices and integer squeezes.
        adv_specs: Sequence of ``(axis_in_cur, int_index_tensor)`` pairs (length >= 2).

    Returns:
        Tensor: Advanced-indexed tensor following NumPy/JAX axis placement semantics.
    """
    adv_axes = [ax for ax, _ in adv_specs]
    raw_idx_tensors = [c_cast(idx_t, DType.Int32) for _, idx_t in adv_specs]
    bcast_zero = c_mul(raw_idx_tensors[0], 0)
    for nxt in raw_idx_tensors[1:]:
        bcast_zero = c_add(bcast_zero, c_mul(nxt, 0))
    aligned_idxs = [c_add(t_i, bcast_zero) for t_i in raw_idx_tensors]
    b_shape = aligned_idxs[0].shape

    contiguous = adv_axes == list(range(adv_axes[0], adv_axes[0] + len(adv_axes)))
    insert_pos = adv_axes[0] if contiguous else 0

    rank = len(cur.shape)
    other_axes = [ax for ax in range(rank) if ax not in adv_axes]
    perm = [*adv_axes, *other_axes]
    moved = cur if perm == list(range(rank)) else c_moveaxis(cur, adv_axes, list(range(len(adv_axes))))

    indexed_dims = [_dim_as_int(moved.shape[i], 1) for i in range(len(adv_axes))]
    rest_shape = moved.shape[len(adv_axes) :]
    total_indexed = math.prod(indexed_dims)
    flat_moved = c_reshape(moved, (total_indexed, *rest_shape))

    strides: list[int] = [1] * len(indexed_dims)
    for i in range(len(indexed_dims) - 2, -1, -1):
        strides[i] = strides[i + 1] * indexed_dims[i + 1]

    raveled: Tensor | None = None
    for idx_t, dim_sz, st in zip(aligned_idxs, indexed_dims, strides):
        norm_i = c_where(_t_op(_original_ops.less(idx_t, 0)), c_add(idx_t, dim_sz), idx_t)
        term = norm_i if st == 1 else c_mul(norm_i, st)
        raveled = term if raveled is None else c_add(raveled, term)

    concrete_b_shape = tuple(_dim_as_int(d, 1) for d in b_shape)
    flat_raveled = raveled if raveled is not None else c_zeros(concrete_b_shape, dtype=DType.Int32)
    gathered = _gather_nd_axis(flat_moved, 0, flat_raveled)
    b_rank = len(b_shape)
    if insert_pos == 0 or b_rank == 0:
        return gathered
    src_axes = list(range(b_rank))
    dst_axes = list(range(insert_pos, insert_pos + b_rank))
    return c_moveaxis(gathered, src_axes, dst_axes)


def _normalize_raw_key_item(item: OpValue | PyTree) -> OpValue:
    """Convert Python lists/booleans in an index specification into compiler ``Tensor``s where needed.

    Args:
        item: Single index component.

    Returns:
        OpValue: Normalized index component (``int``, ``slice``, ``Ellipsis``, ``None``, or ``Tensor``).
    """
    if item is None or item is Ellipsis or isinstance(item, slice):
        return item
    if _is_plain_int(item) and isinstance(item, int):
        return item
    if isinstance(item, Tensor):
        return item
    if isinstance(item, builtins.bool):
        return _original_ops.array(item, dtype=DType.Bool)
    if isinstance(item, list):
        if not item:
            return _original_ops.array([], dtype=DType.Int32)
        is_bool_list = builtins.all(isinstance(e, builtins.bool) for e in item)
        if is_bool_list:
            return _original_ops.array([builtins.bool(e) for e in item if isinstance(e, builtins.bool)], dtype=DType.Bool)
        return _original_ops.array([int(e) for e in item if isinstance(e, (int, float))], dtype=DType.Int32)
    return ensure_tensor(item if isinstance(item, (int, float, complex, str, bytes)) else str(item))


def pure_getitem(arr_tensor: Tensor, raw_key: OpValue | PyTree) -> Tensor:
    """Evaluate ``ndarray.__getitem__`` purely via compiler operations in both eager and AoT traced modes.

    Args:
        arr_tensor: Source compiler ``Tensor``.
        raw_key: Unwrapped index key (any ``ndarray`` leaves already unwrapped to ``Tensor``).

    Returns:
        Tensor: Indexed output ``Tensor``.
    """
    key_tuple: tuple[OpValue | PyTree, ...] = raw_key if isinstance(raw_key, tuple) else (raw_key,)
    norm_tuple = tuple(_normalize_raw_key_item(k) for k in key_tuple)
    tensor_keys = [k for k in norm_tuple if isinstance(k, Tensor)]
    traced = is_traced_call(arr_tensor, *tensor_keys)

    # Fast single-boolean-mask or 0-D handling in eager mode
    if not traced and len(norm_tuple) == 1 and isinstance(norm_tuple[0], Tensor) and norm_tuple[0].dtype == DType.Bool:
        return _eager_boolean_mask(arr_tensor, norm_tuple[0], axis=0)

    if traced and len(tensor_keys) <= 1:
        sym_key: OpValue = norm_tuple[0] if not isinstance(raw_key, tuple) else norm_tuple
        return trace_symbolic_getitem(
            arr_tensor.data,
            arr_tensor.shape,
            arr_tensor.dtype,
            arr_tensor.device,
            sym_key,
        )

    # Expand Ellipsis and trailing full slices for general N-D eager (and multi-tensor traced) indexing
    rank = len(arr_tensor.shape)
    if rank == 0:
        cur_0d = arr_tensor
        for item in norm_tuple:
            if item is Ellipsis:
                continue
            if item is None:
                cur_0d = c_expand_dims(cur_0d, axis=0)
            elif isinstance(item, Tensor) and item.dtype == DType.Bool:
                cur_0d = _eager_boolean_mask(cur_0d, item, axis=0)
            else:
                raise IndexError("too many indices for 0-dimensional array")
        return cur_0d

    items: list[OpValue] = []
    # Count how many real dimensions each item consumes (note: an N-D boolean mask consumes N dims!)
    ellipsis_cnt = builtins.sum(1 for it in norm_tuple if it is Ellipsis)
    if ellipsis_cnt > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    consumed = 0
    for it in norm_tuple:
        if it is None or it is Ellipsis:
            continue
        if isinstance(it, Tensor) and it.dtype == DType.Bool:
            consumed += builtins.max(1, len(it.shape))
        else:
            consumed += 1
    if consumed > rank:
        raise IndexError(f"too many indices for array: array is {rank}-dimensional, but {consumed} were indexed")
    for it in norm_tuple:
        if it is Ellipsis:
            items.extend([slice(None)] * (rank - consumed))
        else:
            items.append(it)
    rem = rank - consumed
    if rem > 0:
        items.extend([slice(None)] * rem)

    # Pass 1: Apply basic slices and plain integer squeezes, tracking remaining advanced ops and None positions
    cur = arr_tensor
    cur_ax = 0
    post_items: list[Tensor | str | None] = []
    for it in items:
        if it is None:
            post_items.append(None)
        elif isinstance(it, slice):
            if it.start is None and it.stop is None and it.step in (None, 1):
                cur_ax += 1
                post_items.append("keep")
            elif traced:
                key_slc: list[SliceSpec] = [slice(None)] * len(cur.shape)
                key_slc[cur_ax] = it
                cur = trace_symbolic_getitem(cur.data, cur.shape, cur.dtype, cur.device, tuple(key_slc))
                cur_ax += 1
                post_items.append("keep")
            else:
                dim_sz = _dim_as_int(cur.shape[cur_ax], 0)
                st, sp, step = it.indices(dim_sz)
                rng = list(range(st, sp, step))
                if rng != list(range(dim_sz)):
                    idx_1d = _original_ops.array(rng, dtype=DType.Int32)
                    cur = _gather_1d(cur, cur_ax, idx_1d)
                cur_ax += 1
                post_items.append("keep")
        elif _is_plain_int(it) and isinstance(it, int):
            if traced:
                key_int: list[SliceSpec | int] = [slice(None)] * len(cur.shape)
                key_int[cur_ax] = it
                cur = trace_symbolic_getitem(cur.data, cur.shape, cur.dtype, cur.device, tuple(key_int))
            else:
                dim_sz = _dim_as_int(cur.shape[cur_ax], 0)
                norm_i = it + dim_sz if it < 0 else it
                if not 0 <= norm_i < dim_sz:
                    raise IndexError(f"index {it} is out of bounds for axis with size {dim_sz}")
                taken = _gather_1d(cur, cur_ax, _original_ops.array([norm_i], dtype=DType.Int32))
                cur = c_squeeze(taken, axis=cur_ax)
        elif isinstance(it, Tensor):
            if it.dtype == DType.Bool:
                cur = _eager_boolean_mask(cur, it, axis=cur_ax)
                cur_ax += 1
                post_items.append("keep")
            else:
                post_items.append(it)
                cur_ax += 1

    # Pass 2: Apply integer Tensor gather(s)
    adv_specs: list[tuple[int, Tensor]] = []
    ax_cursor = 0
    for p_it in post_items:
        if isinstance(p_it, str) and p_it == "keep":
            ax_cursor += 1
        elif isinstance(p_it, Tensor):
            adv_specs.append((ax_cursor, p_it))
            ax_cursor += 1

    if len(adv_specs) == 1:
        g_ax, g_idx = adv_specs[0]
        cur = _gather_nd_axis(cur, g_ax, c_cast(g_idx, DType.Int32))
    elif len(adv_specs) >= 2:
        cur = _multi_axis_int_gather(cur, adv_specs)

    # Pass 3: Apply None (newaxis) insertions at exact output positions
    none_axes: list[int] = []
    out_cursor = 0
    handled_multi = False
    multi_contiguous = len(adv_specs) >= 2 and [a for a, _ in adv_specs] == list(range(adv_specs[0][0], adv_specs[0][0] + len(adv_specs)))
    if len(adv_specs) >= 2 and not multi_contiguous:
        b_rk = len(adv_specs[0][1].shape)
        out_cursor += b_rk
        handled_multi = True

    for p_it in post_items:
        if p_it is None:
            none_axes.append(out_cursor)
            out_cursor += 1
        elif isinstance(p_it, str):
            out_cursor += 1
        else:
            if len(adv_specs) == 1:
                out_cursor += len(p_it.shape)
            elif not handled_multi:
                b_rk = builtins.max(len(t.shape) for _, t in adv_specs)
                out_cursor += b_rk
                handled_multi = True

    if none_axes:
        cur = c_expand_dims(cur, none_axes)
    return cur


def _apply_update_binary_op(lhs: Tensor, rhs: Tensor, op_kind: str) -> Tensor:
    """Compute elementwise update value ``op(lhs, rhs)`` for ``_IndexUpdateRef``.

    Args:
        lhs: Current base tensor values.
        rhs: Incoming update tensor values.
        op_kind: One of ``"set"``, ``"add"``, ``"mul"``, ``"div"``, ``"pow"``, ``"min"``, ``"max"``.

    Returns:
        Tensor: Combined candidate tensor.
    """
    if op_kind == "set":
        return rhs
    if op_kind == "add":
        return c_add(lhs, rhs)
    if op_kind == "mul":
        return c_mul(lhs, rhs)
    if op_kind == "div":
        return c_div(lhs, rhs)
    if op_kind == "pow":
        return c_pow(lhs, rhs)
    if op_kind == "min":
        return _t_op(_original_ops.minimum(lhs, rhs))
    return _t_op(_original_ops.maximum(lhs, rhs))


def _scatter_indexed_axis_0(
    flat_arr: Tensor,
    flat_idx: Tensor,
    vals_for_k: Tensor,
    op_kind: str,
) -> Tensor:
    """Functional scatter update along axis 0 of ``flat_arr`` of shape ``(D, *tail)`` at 1-D ``flat_idx`` of shape ``(K,)``.

    Supports duplicate indices accurately (accumulating for ``"add"``, last-write-wins for ``"set"``, etc.)
    in both eager and AoT traced modes.

    Args:
        flat_arr: Base tensor of shape ``(D, *tail)``.
        flat_idx: 1-D integer index tensor of shape ``(K,)``.
        vals_for_k: Aligned update tensor of shape ``(K, *tail)``.
        op_kind: Update kind string.

    Returns:
        Tensor: Updated tensor of shape ``(D, *tail)``.
    """
    d_len = _dim_as_int(flat_arr.shape[0], 1)
    k_len = _dim_as_int(flat_idx.shape[0], 0) if flat_idx.shape else 0
    if d_len == 0 or k_len == 0:
        return flat_arr

    tail_shape = flat_arr.shape[1:]
    tail_rank = len(tail_shape)
    idx_i32 = c_cast(flat_idx, DType.Int32)
    norm_idx = c_where(_t_op(_original_ops.less(idx_i32, 0)), c_add(idx_i32, d_len), idx_i32)

    cols = c_expand_dims(c_arange(0, d_len, 1, DType.Int32), axis=0)
    rows = c_expand_dims(norm_idx, axis=1)
    match_2d = _t_op(_original_ops.equal(rows, cols))

    if op_kind == "add":
        match_nd = c_reshape(match_2d, (k_len, d_len, *([1] * tail_rank)))
        vals_nd = c_expand_dims(vals_for_k, axis=1)
        zeros_nd = c_zeros((k_len, d_len, *[int(s) for s in tail_shape if isinstance(s, int)]), dtype=flat_arr.dtype)
        contribs = c_where(match_nd, vals_nd, zeros_nd)
        delta = c_sum(contribs, axis=0, keepdims=False)
        return c_add(flat_arr, delta)

    step_ids = c_expand_dims(c_arange(0, k_len, 1, DType.Int32), axis=1)
    neg_ones = c_full((k_len, d_len), -1, dtype=DType.Int32)
    winning_steps = c_max(c_where(match_2d, step_ids, neg_ones), axis=0, keepdims=False)
    any_hit_1d = _t_op(_original_ops.greater_equal(winning_steps, 0))
    safe_steps = _t_op(_original_ops.maximum(winning_steps, 0))
    chosen_vals = _gather_1d(vals_for_k, 0, safe_steps)
    any_hit_nd = c_reshape(any_hit_1d, (d_len, *([1] * tail_rank)))
    candidate = _apply_update_binary_op(flat_arr, chosen_vals, op_kind)
    return c_where(any_hit_nd, candidate, flat_arr)


def pure_index_update(
    arr_tensor: Tensor,
    raw_idx: OpValue | PyTree,
    val_tensor: Tensor,
    op_kind: str,
) -> Tensor:
    """Perform functional ``arr.at[idx].<op>(values)`` purely via canonical compiler operations.

    Args:
        arr_tensor: Base compiler ``Tensor``.
        raw_idx: Unwrapped index key (any ``ndarray`` leaves unwrapped to ``Tensor``).
        val_tensor: Update values ``Tensor``.
        op_kind: One of ``"set"``, ``"add"``, ``"mul"``, ``"div"``, ``"pow"``, ``"min"``, ``"max"``.

    Returns:
        Tensor: Functional updated copy of ``arr_tensor``.
    """
    cast_val = c_cast(val_tensor, arr_tensor.dtype) if val_tensor.dtype != arr_tensor.dtype else val_tensor
    rank = len(arr_tensor.shape)
    if rank == 0:
        return _apply_update_binary_op(arr_tensor, c_reshape(cast_val, ()), op_kind)

    idx_tuple: tuple[OpValue | PyTree, ...] = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
    norm_tuple = tuple(_normalize_raw_key_item(k) for k in idx_tuple)

    # Case 1: Single boolean mask Tensor
    if len(norm_tuple) == 1 and isinstance(norm_tuple[0], Tensor) and norm_tuple[0].dtype == DType.Bool:
        mask_t = norm_tuple[0]
        if len(cast_val.shape) == 1 and tuple(cast_val.shape) != tuple(arr_tensor.shape):
            total_n = math.prod(int(d) for d in arr_tensor.shape if isinstance(d, int))
            v_len = int(cast_val.shape[0]) if isinstance(cast_val.shape[0], int) else 1
            if v_len > 0 and total_n > 0:
                mask_flat = c_reshape(mask_t, (total_n,))
                arr_flat = c_reshape(arr_tensor, (total_n,))
                ones_i = c_where(mask_flat, 1, 0)
                csum = _t_op(_original_ops.cumsum(ones_i, axis=0))
                v_pos = _t_op(_original_ops.mod(_t_op(_original_ops.maximum(c_sub(csum, 1), 0)), v_len))
                gathered_v = _gather_1d(cast_val, 0, c_cast(v_pos, DType.Int32))
                updated_flat = c_where(mask_flat, _apply_update_binary_op(arr_flat, gathered_v, op_kind), arr_flat)
                return c_reshape(updated_flat, arr_tensor.shape)
        mask_aligned = mask_t
        while len(mask_aligned.shape) < rank:
            mask_aligned = c_expand_dims(mask_aligned, axis=-1)
        return c_where(mask_aligned, _apply_update_binary_op(arr_tensor, cast_val, op_kind), arr_tensor)

    # Case 2: Leading or multi-axis integer Tensor indexing (e.g. arr.at[idx].add(v) or arr.at[r, c].set(v))
    has_int_tensor = builtins.any(isinstance(k, Tensor) and k.dtype != DType.Bool for k in norm_tuple)
    if has_int_tensor:
        expanded_items = _normalize_index_items(norm_tuple, rank)
        # Convert any static ints alongside Tensor indices into 0-D Tensor indices for unified raveling
        tensor_axes: list[int] = []
        idx_tensors: list[Tensor] = []
        slice_only = True
        for ax, it in enumerate(expanded_items):
            if isinstance(it, Tensor):
                tensor_axes.append(ax)
                idx_tensors.append(c_cast(it, DType.Int32))
            elif _is_plain_int(it) and isinstance(it, int):
                tensor_axes.append(ax)
                idx_tensors.append(_original_ops.array(it, dtype=DType.Int32))
            elif isinstance(it, slice) and it.start is None and it.stop is None and it.step in (None, 1):
                continue
            else:
                slice_only = False

        if slice_only and tensor_axes:
            other_axes = [ax for ax in range(rank) if ax not in tensor_axes]
            perm = [*tensor_axes, *other_axes]
            need_perm = perm != list(range(rank))
            work_arr = c_moveaxis(arr_tensor, tensor_axes, list(range(len(tensor_axes)))) if need_perm else arr_tensor

            if len(idx_tensors) == 1:
                aligned_idxs = [idx_tensors[0]]
            else:
                bcast_z = c_mul(idx_tensors[0], 0)
                for nxt in idx_tensors[1:]:
                    bcast_z = c_add(bcast_z, c_mul(nxt, 0))
                aligned_idxs = [c_add(t_i, bcast_z) for t_i in idx_tensors]
            b_shape = aligned_idxs[0].shape
            b_dims = [int(d) for d in b_shape if isinstance(d, int)]
            k_elems = math.prod(b_dims) if b_dims else (1 if not b_shape else 0)

            idx_axis_dims = [_dim_as_int(work_arr.shape[i], 1) for i in range(len(tensor_axes))]
            tail_shape = work_arr.shape[len(tensor_axes) :]
            d_total = math.prod(idx_axis_dims)
            flat_work = c_reshape(work_arr, (d_total, *tail_shape))

            strides = [1] * len(idx_axis_dims)
            for i in range(len(idx_axis_dims) - 2, -1, -1):
                strides[i] = strides[i + 1] * idx_axis_dims[i + 1]

            raveled: Tensor | None = None
            for idx_t, dim_sz, st in zip(aligned_idxs, idx_axis_dims, strides):
                norm_i = c_where(_t_op(_original_ops.less(idx_t, 0)), c_add(idx_t, dim_sz), idx_t)
                term = norm_i if st == 1 else c_mul(norm_i, st)
                raveled = term if raveled is None else c_add(raveled, term)

            flat_idx = c_reshape(raveled if raveled is not None else _original_ops.array([0], dtype=DType.Int32), (k_elems,))
            tail_concrete = [int(d) for d in tail_shape if isinstance(d, int)]
            val_bcast = c_add(
                c_zeros((*b_dims, *tail_concrete), dtype=arr_tensor.dtype),
                cast_val,
            )
            vals_for_k = c_reshape(val_bcast, (k_elems, *tail_shape))
            updated_flat = _scatter_indexed_axis_0(flat_work, flat_idx, vals_for_k, op_kind)
            restored_work = c_reshape(updated_flat, work_arr.shape)
            if need_perm:
                return c_moveaxis(restored_work, list(range(len(tensor_axes))), tensor_axes)
            return restored_work

    # Case 3: Pure slice / int / Ellipsis N-D coordinate mask update
    items = _normalize_index_items(norm_tuple, rank)
    int_axes = [ax for ax, it in enumerate(items) if _is_plain_int(it)]
    aligned_val = cast_val
    if len(aligned_val.shape) > 0 and len(aligned_val.shape) + len(int_axes) == rank and int_axes:
        aligned_val = c_expand_dims(aligned_val, int_axes)
    while len(aligned_val.shape) < rank:
        aligned_val = c_expand_dims(aligned_val, axis=0)

    combined_mask: Tensor | None = None
    false_scalar = _t_op(_original_ops.equal(_original_ops.array([0], dtype=DType.Int32), -1))

    for ax, it in enumerate(items):
        dim_sz = _dim_as_int(arr_tensor.shape[ax], 1)
        bcast_shape = tuple(dim_sz if i == ax else 1 for i in range(rank))
        if _is_plain_int(it) and isinstance(it, int):
            pos_int = it + dim_sz if it < 0 else it
            eq_1d = _t_op(_original_ops.equal(c_arange(0, dim_sz, 1, DType.Int32), pos_int))
            ax_mask = c_reshape(eq_1d, bcast_shape)
        elif isinstance(it, slice):
            if it.start is None and it.stop is None and it.step in (None, 1):
                continue
            st, sp, step = it.indices(dim_sz)
            slc_idxs = list(range(st, sp, step))
            if not slc_idxs:
                return arr_tensor
            pos_lookup = {coord: pos for pos, coord in enumerate(slc_idxs)}
            hit_flags = [1 if c in pos_lookup else 0 for c in range(dim_sz)]
            rel_map = [pos_lookup.get(c, 0) for c in range(dim_sz)]
            eq_1d = _t_op(_original_ops.equal(_original_ops.array(hit_flags, dtype=DType.Int32), 1))
            ax_mask = c_reshape(eq_1d, bcast_shape)
            val_dim = _dim_as_int(aligned_val.shape[ax], 1)
            if val_dim == len(slc_idxs) and val_dim != dim_sz:
                aligned_val = _gather_1d(aligned_val, ax, _original_ops.array(rel_map, dtype=DType.Int32))
        else:
            continue

        combined_mask = ax_mask if combined_mask is None else c_where(combined_mask, ax_mask, false_scalar)

    candidate = _apply_update_binary_op(arr_tensor, aligned_val, op_kind)
    if combined_mask is None:
        return c_add(c_mul(arr_tensor, 0.0), candidate) if candidate.shape != arr_tensor.shape else candidate
    return c_where(combined_mask, candidate, arr_tensor)


__all__ = [
    "pure_getitem",
    "pure_index_update",
]
