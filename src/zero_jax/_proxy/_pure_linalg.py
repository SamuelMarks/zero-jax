"""Pure compiler-op decompositions for linear algebra operations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import ml_switcheroo_compiler.ops as _original_ops
import ml_switcheroo_compiler.ops.creation as _original_creation
from ml_switcheroo_compiler.core._tensor_symbolic_indexing import trace_symbolic_getitem
from ml_switcheroo_compiler.core.config import config as _core_config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator

from zero_jax._proxy._binder import (
    BoundRegisteredOp,
    Tuple2BoundRegisteredOp,
    Tuple3BoundRegisteredOp,
    bind_op,
    bind_tuple2_op,
    bind_tuple3_op,
)
from zero_jax._proxy._canonical import (
    c_add,
    c_arange,
    c_concat,
    c_div,
    c_expand_dims,
    c_matmul,
    c_max,
    c_min,
    c_moveaxis,
    c_mul,
    c_ones,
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
    is_traced_call,
)
from zero_jax._types import SliceSpec, TensorOrScalar

_QR_OP: Tuple2BoundRegisteredOp = bind_tuple2_op("Qr")
_SVD_OP: Tuple3BoundRegisteredOp = bind_tuple3_op("Svd")
_ARGMAX_OP: BoundRegisteredOp = bind_op("Argmax")


def _t_op(x: OpValue) -> Tensor:
    """Ensure ``x`` is a compiler ``Tensor``.

    Args:
        x: Tensor or scalar operand.

    Returns:
        Tensor: Compiler ``Tensor``.
    """
    return ensure_tensor(x)


def _as_float_mat(x: TensorOrScalar) -> Tensor:
    """Convert ``x`` into a floating-point compiler ``Tensor``.

    Args:
        x: Input matrix or tensor operand.

    Returns:
        Tensor: Floating-point compiler ``Tensor``.
    """
    t = _t_op(x)
    if "float" in t.dtype.value:
        return t
    return c_mul(t, 1.0)


def _slice_axis_range(x: Tensor, axis: int, start: int, stop: int, squeeze_dim: bool = False) -> Tensor:
    """Extract ``[start:stop]`` along ``axis`` via eager ``Take`` IR or traced ``Slice`` IR.

    Args:
        x: Input tensor.
        axis: Target axis index.
        start: Inclusive start offset along ``axis``.
        stop: Exclusive stop offset along ``axis``.
        squeeze_dim: If ``True`` and ``stop - start == 1``, squeeze ``axis``.

    Returns:
        Tensor: Sliced tensor.
    """
    rank = len(x.shape)
    norm_ax = axis if axis >= 0 else rank + axis
    if is_traced_call(x):
        key_items: list[SliceSpec | int] = [slice(None)] * rank
        key_items[norm_ax] = start if (squeeze_dim and stop == start + 1) else slice(start, stop, 1)
        return trace_symbolic_getitem(x.data, x.shape, x.dtype, x.device, tuple(key_items))
    idx_t = c_arange(start, stop, 1, DType.Int32)
    taken = _t_op(EagerEvaluator.evaluate("Take", x, idx_t, axis=norm_ax))
    if squeeze_dim and stop == start + 1:
        return c_squeeze(taken, axis=norm_ax)
    return taken


def _slice_2d(x: Tensor, r0: int, r1: int, c0: int, c1: int) -> Tensor:
    """Extract a 2-D submatrix ``x[r0:r1, c0:c1]`` using pure compiler ops.

    Args:
        x: 2-D input tensor.
        r0: Start row.
        r1: Stop row.
        c0: Start column.
        c1: Stop column.

    Returns:
        Tensor: Submatrix of shape ``(r1 - r0, c1 - c0)``.
    """
    row_sliced = _slice_axis_range(x, 0, r0, r1, squeeze_dim=False)
    return _slice_axis_range(row_sliced, 1, c0, c1, squeeze_dim=False)


def expm(a: TensorOrScalar) -> Tensor:
    """Compute matrix exponential ``exp(A)`` via scaling-and-squaring Taylor expansion.

    Args:
        a: Square matrix or batch of square matrices of shape ``(..., N, N)``.

    Returns:
        Tensor: Matrix exponential ``exp(A)``.
    """
    at = _as_float_mat(a)
    n = int(at.shape[-1]) if isinstance(at.shape[-1], int) else 1
    eye_2d = ensure_tensor(_original_creation.eye(n, dtype=at.dtype))
    eye: Tensor = eye_2d if len(at.shape) == 2 else c_add(c_mul(at, 0.0), eye_2d)
    scaled = c_div(at, 16.0)
    term = eye
    res = eye
    for k in range(1, 18):
        term = c_div(c_matmul(term, scaled), float(k))
        res = c_add(res, term)
    for _ in range(4):
        res = c_matmul(res, res)
    return res


def hessenberg(a: TensorOrScalar) -> tuple[Tensor, Tensor]:
    """Compute upper Hessenberg reduction ``(H, Q)`` via Householder reflections such that ``A = Q @ H @ Q^T``.

    Args:
        a: Input square matrix of shape ``(N, N)``.

    Returns:
        tuple[Tensor, Tensor]: Upper-Hessenberg matrix ``H`` and orthogonal reflector product ``Q``.
    """
    h = _as_float_mat(a)
    n = int(h.shape[-1]) if isinstance(h.shape[-1], int) else 1
    q = ensure_tensor(_original_creation.eye(n, dtype=h.dtype))
    eye = ensure_tensor(_original_creation.eye(n, dtype=h.dtype))
    for k in range(max(0, n - 2)):
        m = n - k - 1
        x = _slice_2d(h, k + 1, n, k, k + 1)
        norm_x = _t_op(_original_ops.sqrt(c_sum(c_mul(x, x))))
        x0 = _slice_2d(x, 0, 1, 0, 1)
        sgn = c_where(_t_op(_original_ops.less(x0, 0.0)), -1.0, 1.0)
        v0 = c_add(x0, c_mul(sgn, norm_x))
        v = v0 if m == 1 else c_concat([v0, _slice_2d(x, 1, m, 0, 1)], axis=0)
        v_sq = c_sum(c_mul(v, v))
        active = _t_op(_original_ops.greater(norm_x, 1e-12))
        tau = c_where(active, c_div(2.0, _t_op(_original_ops.maximum(v_sq, 1e-30))), 0.0)
        zeros_top = c_zeros((k + 1, 1), dtype=h.dtype)
        u = c_concat([zeros_top, v], axis=0)
        p_k = c_sub(eye, c_mul(tau, c_matmul(u, c_transpose(u))))
        h = c_matmul(c_matmul(p_k, h), p_k)
        q = c_matmul(q, p_k)
    return h, q


def lu(a: TensorOrScalar) -> tuple[Tensor, Tensor, Tensor]:
    """Compute partial-pivoted LU factorization ``(P, L, U)`` satisfying ``P @ L @ U == A``.

    Args:
        a: Input square matrix of shape ``(N, N)``.

    Returns:
        tuple[Tensor, Tensor, Tensor]: Permutation matrix ``P``, unit lower-triangular ``L``, and upper-triangular ``U``.
    """
    u_mat = _as_float_mat(a)
    n = int(u_mat.shape[-1]) if isinstance(u_mat.shape[-1], int) else 1
    p_mat = ensure_tensor(_original_creation.eye(n, dtype=u_mat.dtype))
    l_strict = c_zeros((n, n), dtype=u_mat.dtype)
    idx = c_arange(0, n, 1, DType.Int32)
    ones_nn = c_ones((n, n), dtype=u_mat.dtype)
    zeros_nn = c_zeros((n, n), dtype=u_mat.dtype)

    for i in range(max(0, n - 1)):
        col_tail = _t_op(_original_ops.abs(_slice_2d(u_mat, i, n, i, i + 1)))
        tail_flat = _slice_axis_range(col_tail, 1, 0, 1, squeeze_dim=True)
        rel_piv = _t_op(_ARGMAX_OP(tail_flat, axis=0))
        piv_row = c_add(rel_piv, i)

        eq_i = _t_op(_original_ops.equal(idx, i))
        eq_piv = _t_op(_original_ops.equal(idx, piv_row))
        swapped = c_where(eq_i, piv_row, c_where(eq_piv, i, idx))
        swap_bool = _t_op(_original_ops.equal(c_expand_dims(idx, 1), c_expand_dims(swapped, 0)))
        s_mat = c_where(swap_bool, ones_nn, zeros_nn)

        u_mat = c_matmul(s_mat, u_mat)
        l_strict = c_matmul(s_mat, l_strict)
        p_mat = c_matmul(p_mat, s_mat)

        piv_val = _slice_2d(u_mat, i, i + 1, i, i + 1)
        non_zero = _t_op(_original_ops.greater(_t_op(_original_ops.abs(piv_val)), 1e-12))
        safe_piv = c_where(non_zero, piv_val, 1.0)
        below_mask = c_expand_dims(_t_op(_original_ops.greater(idx, i)), 1)
        active_below = c_where(non_zero, below_mask, _original_ops.equal(below_mask, -1))
        col_full = _slice_2d(u_mat, 0, n, i, i + 1)
        factors = c_where(active_below, c_div(col_full, safe_piv), 0.0)
        col_i_mask = c_expand_dims(_t_op(_original_ops.equal(idx, i)), 0)
        l_strict = c_add(l_strict, c_where(col_i_mask, factors, 0.0))
        piv_row_vec = _slice_2d(u_mat, i, i + 1, 0, n)
        u_mat = c_sub(u_mat, c_matmul(factors, piv_row_vec))

    l_mat = c_add(l_strict, ensure_tensor(_original_creation.eye(n, dtype=u_mat.dtype)))
    return p_mat, l_mat, u_mat


def lu_factor(a: TensorOrScalar) -> tuple[Tensor, Tensor]:
    """Compute packed LU factorization ``(lu_packed, piv)`` for ``lu_solve``.

    Args:
        a: Input square matrix of shape ``(N, N)``.

    Returns:
        tuple[Tensor, Tensor]: Packed ``L + U`` matrix and row permutation vector ``piv``.
    """
    p_mat, l_mat, u_mat = lu(a)
    lu_packed = c_add(c_tril(l_mat, diagonal=-1), c_triu(u_mat, diagonal=0))
    piv = _t_op(_ARGMAX_OP(p_mat, axis=0))
    return lu_packed, piv


def polar(a: TensorOrScalar, side: str = "right") -> tuple[Tensor, Tensor]:
    """Compute polar decomposition ``(U, P)`` via Singular Value Decomposition.

    Args:
        a: Input matrix of shape ``(..., M, N)``.
        side: ``"right"`` for ``A = U @ P`` or ``"left"`` for ``A = P @ U``.

    Returns:
        tuple[Tensor, Tensor]: Unitary factor ``U`` and positive-semidefinite Hermitian factor ``P``.
    """
    at = _as_float_mat(a)
    u_svd, s_svd, vh_svd = _SVD_OP(at, full_matrices=False)
    u_unitary = c_matmul(u_svd, vh_svd)
    s_exp = c_expand_dims(s_svd, axis=-2)
    if str(side) == "right":
        vh_t = c_swapaxes(vh_svd, -1, -2)
        p_factor = c_matmul(c_mul(vh_t, s_exp), vh_svd)
    else:
        u_t = c_swapaxes(u_svd, -1, -2)
        p_factor = c_matmul(c_mul(u_svd, s_exp), u_t)
    return u_unitary, p_factor


def schur(a: TensorOrScalar) -> tuple[Tensor, Tensor]:
    """Compute real Schur decomposition ``(T, Z)`` via Hessenberg reduction and QR iteration.

    Args:
        a: Input square matrix of shape ``(N, N)``.

    Returns:
        tuple[Tensor, Tensor]: Schur form ``T`` and orthogonal Schur vectors ``Z`` satisfying ``Z @ T @ Z^T == A``.
    """
    h_mat, z_mat = hessenberg(a)
    for _ in range(20):
        q_k, r_k = _QR_OP(h_mat)
        h_mat = c_matmul(r_k, q_k)
        z_mat = c_matmul(z_mat, q_k)
    return h_mat, z_mat


def lstsq(a: TensorOrScalar, b: TensorOrScalar, rcond: TensorOrScalar | None = None) -> Tensor:
    """Compute least-squares solution to ``a @ x = b`` via SVD pseudoinverse.

    Args:
        a: Coefficient matrix of shape ``(M, N)``.
        b: Right-hand side vector or matrix of shape ``(M,)`` or ``(M, K)``.
        rcond: Optional relative singular-value cutoff ratio.

    Returns:
        Tensor: Least-squares solution ``x``.
    """
    at = _as_float_mat(a)
    bt = _as_float_mat(b)
    b_1d = len(bt.shape) == 1
    b_col = c_expand_dims(bt, axis=-1) if b_1d else bt
    u_svd, s_svd, vh_svd = _SVD_OP(at, full_matrices=False)
    ratio = float(rcond) if isinstance(rcond, (int, float)) and float(rcond) > 0.0 else 1e-6
    cutoff = c_mul(c_max(s_svd), ratio)
    keep = _t_op(_original_ops.greater(s_svd, cutoff))
    s_inv = c_where(keep, c_div(1.0, c_where(keep, s_svd, 1.0)), 0.0)
    pinv_a = c_matmul(c_mul(c_swapaxes(vh_svd, -1, -2), c_expand_dims(s_inv, axis=-2)), c_swapaxes(u_svd, -1, -2))
    sol = c_matmul(pinv_a, b_col)
    return c_squeeze(sol, axis=-1) if b_1d else sol


def matrix_norm(x: TensorOrScalar, keepdims: TensorOrScalar = False, ord: TensorOrScalar | str | None = "fro") -> Tensor:
    """Compute matrix norm of ``x`` over its trailing two dimensions.

    Args:
        x: Input matrix or stack of matrices with ``ndim >= 2``.
        keepdims: Whether reduced axes remain with length 1.
        ord: Matrix norm order (``"fro"``, ``"nuc"``, ``1``, ``-1``, ``2``, ``-2``, ``inf``, ``-inf``).

    Returns:
        Tensor: Matrix norm tensor.
    """
    xt = _as_float_mat(x)
    keep = bool(keepdims)
    if ord in ("fro", None):
        return _t_op(_original_ops.sqrt(c_sum(c_mul(xt, xt), axis=(-2, -1), keepdims=keep)))
    if ord in (1, -1):
        col_sums = c_sum(_t_op(_original_ops.abs(xt)), axis=-2, keepdims=False)
        res = c_max(col_sums, axis=-1, keepdims=False) if ord == 1 else c_min(col_sums, axis=-1, keepdims=False)
        return c_expand_dims(c_expand_dims(res, -1), -1) if keep else res
    if ord in (float("inf"), float("-inf")):
        row_sums = c_sum(_t_op(_original_ops.abs(xt)), axis=-1, keepdims=False)
        res = c_max(row_sums, axis=-1, keepdims=False) if ord == float("inf") else c_min(row_sums, axis=-1, keepdims=False)
        return c_expand_dims(c_expand_dims(res, -1), -1) if keep else res
    _, s_vals, _ = _SVD_OP(xt, full_matrices=False)
    if ord == "nuc":
        res = c_sum(s_vals, axis=-1, keepdims=False)
    elif ord == -2:
        res = c_min(s_vals, axis=-1, keepdims=False)
    else:
        res = c_max(s_vals, axis=-1, keepdims=False)
    return c_expand_dims(c_expand_dims(res, -1), -1) if keep else res


def cross(
    a: TensorOrScalar,
    b: TensorOrScalar,
    axes: Mapping[str, int | None] | None = None,
    axisa: int = -1,
    axisb: int = -1,
    axisc: int = -1,
    axis: int | None = None,
) -> Tensor:
    """Compute 2-D or 3-D vector cross product using pure canonical compiler operations.

    Args:
        a: First vector tensor.
        b: Second vector tensor.
        axes: Optional axis configuration dictionary ``{"axisa", "axisb", "axisc", "axis"}``.
        axisa: Axis of ``a`` defining the vector components.
        axisb: Axis of ``b`` defining the vector components.
        axisc: Axis of the output containing the cross-product vector components.
        axis: Optional override for ``axisa``, ``axisb``, and ``axisc``.

    Returns:
        Tensor: Cross-product tensor.
    """
    eff_axis = axis
    eff_axisa = axisa
    eff_axisb = axisb
    eff_axisc = axisc
    if isinstance(axes, Mapping):
        raw_axis = axes.get("axis")
        if isinstance(raw_axis, int):
            eff_axis = raw_axis
        raw_a = axes.get("axisa")
        if isinstance(raw_a, int):
            eff_axisa = raw_a
        raw_b = axes.get("axisb")
        if isinstance(raw_b, int):
            eff_axisb = raw_b
        raw_c = axes.get("axisc")
        if isinstance(raw_c, int):
            eff_axisc = raw_c
    if eff_axis is not None:
        eff_axisa = eff_axis
        eff_axisb = eff_axis
        eff_axisc = eff_axis

    ta = _t_op(a)
    tb = _t_op(b)
    am = c_moveaxis(ta, eff_axisa, -1)
    bm = c_moveaxis(tb, eff_axisb, -1)
    dim_a = int(am.shape[-1]) if isinstance(am.shape[-1], int) else 3
    dim_b = int(bm.shape[-1]) if isinstance(bm.shape[-1], int) else 3

    a0 = _slice_axis_range(am, -1, 0, 1, squeeze_dim=True)
    a1 = _slice_axis_range(am, -1, 1, 2, squeeze_dim=True)
    b0 = _slice_axis_range(bm, -1, 0, 1, squeeze_dim=True)
    b1 = _slice_axis_range(bm, -1, 1, 2, squeeze_dim=True)
    c2 = c_sub(c_mul(a0, b1), c_mul(a1, b0))
    if dim_a == 2 and dim_b == 2:
        return c2
    a2: TensorOrScalar = _slice_axis_range(am, -1, 2, 3, squeeze_dim=True) if dim_a >= 3 else 0.0
    b2: TensorOrScalar = _slice_axis_range(bm, -1, 2, 3, squeeze_dim=True) if dim_b >= 3 else 0.0
    c0 = c_sub(c_mul(a1, b2), c_mul(a2, b1))
    c1 = c_sub(c_mul(a2, b0), c_mul(a0, b2))
    return c_stack([c0, c1, c2], axis=eff_axisc)


__all__ = [
    "cross",
    "expm",
    "hessenberg",
    "lstsq",
    "lu",
    "lu_factor",
    "matrix_norm",
    "polar",
    "schur",
]
