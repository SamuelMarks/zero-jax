"""Dual-mode Eager and AoT neural functional primitives (RMSNorm and Rotary Positional Embeddings)."""

from __future__ import annotations

import builtins
from collections.abc import Sequence

from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_ir import Err

from zero_jax._algebra.errors import (
    ShapeBroadcastFault,
    TracerConcretizationFault,
    raise_jax_boundary,
)
from zero_jax._proxy._canonical import (
    c_add,
    c_concat,
    c_mul,
    c_reshape,
    is_traced_call,
)
from zero_jax.numpy import concatenate, cos, mean, reshape, sin, sqrt
from zero_jax.numpy._ndarray import ndarray


def _build_float_vector_1d(values: Sequence[float], dtype: CompilerDType, ref_arr: ndarray, traced: bool) -> Tensor:
    """Materialize a 1-D floating-point ``Tensor`` in eager mode or ``ConstantOfShape``-free AoT IR.

    Avoids both multi-element Python-list float ``Constant`` nodes and ``ConstantOfShape`` nodes
    during AoT tracing so GPU kernel and shader targets (``cuda``, ``rocm``, ``metal``, ``webgpu``,
    ``edge_webgl``) lower cleanly.

    Args:
        values: Non-empty sequence of Python float values.
        dtype: Target compiler floating-point ``DType``.
        ref_arr: Reference traced ``ndarray`` of rank >= 1 providing a ``Slice`` anchor.
        traced: Whether symbolic AoT tracing is active.

    Returns:
        Tensor: 1-D ``Tensor`` of shape ``(len(values),)`` and ``dtype``.
    """
    if not traced:
        return _compiler_array([float(v) for v in values], dtype=dtype)
    first_cell = ref_arr[tuple(slice(0, 1) for _ in range(ref_arr.ndim))]
    z1 = c_mul(c_reshape(first_cell._tensor, (1,)), 0.0)
    elems = [z1 if v == 0.0 else c_add(z1, float(v)) for v in values]
    return c_concat(elems, axis=0) if len(elems) > 1 else elems[0]


def rms_norm(
    x: ndarray,
    scale: ndarray | None = None,
    *,
    eps: float = 1e-6,
    zero_centered: bool = False,
) -> ndarray:
    """Apply Root Mean Square Layer Normalization (RMSNorm) across the trailing feature axis.

    Supports both standard LLaMA / Qwen scaling ``x * rsqrt(mean(x^2) + eps) * scale``
    and Gemma zero-centered scaling ``x * rsqrt(mean(x^2) + eps) * (1.0 + scale)`` across
    both Eager and AoT traced execution modes using pure ONNX ``Mul``/``ReduceSum``/``Sqrt``/``Div``.

    Args:
        x: Input activation array of rank >= 1.
        scale: Optional per-feature scale weight array broadcastable to ``x``.
        eps: Numerical stability epsilon added inside the square-root denominator.
        zero_centered: When ``True``, multiplies normalized activations by ``(1.0 + scale)``.

    Returns:
        ndarray: RMS-normalized activation array matching ``x.shape``.
    """
    mean_sq = mean(x * x, axis=-1, keepdims=True)
    normed = x / sqrt(mean_sq + float(eps))
    if scale is None:
        return normed
    eff_scale = (1.0 + scale) if zero_centered else scale
    return normed * eff_scale


def apply_rotary_embedding(
    x: ndarray,
    *,
    theta: float = 10000.0,
    head_dim: int | None = None,
) -> ndarray:
    """Apply half-split Rotary Positional Embeddings (RoPE) ``[x1, x2] -> [x1*cos - x2*sin, x2*cos + x1*sin]``.

    Operates over 4-D ``(B, T, H, D)`` (or higher-rank ``(..., T, H, D)``) multi-head tensors
    as well as 2-D ``(T, D)`` and 3-D ``(B, T, D)`` sequence tensors in both Eager and AoT modes.
    When ``head_dim`` is smaller than the trailing dimension ``D``, only the leading ``head_dim``
    channels are rotated and the remaining ``D - head_dim`` channels pass through unchanged.

    Args:
        x: Input query or key tensor of rank >= 2 (typically ``(B, T, H, D)``).
        theta: RoPE geometric frequency base wavelength (defaults to ``10000.0``).
        head_dim: Optional rotary subspace width (must be a positive even integer ``<= D``; defaults to ``D``).

    Returns:
        ndarray: Rotary-embedded tensor with shape and dtype identical to ``x``.

    Raises:
        ValueError: If ``x.ndim < 2`` or the resolved rotary ``head_dim`` is odd, non-positive, or exceeds ``D``.
        TracerIntegerConversionError: If the sequence length ``T`` or trailing dimension ``D`` is symbolic.
    """
    concrete_prefix = tuple(int(d) for d in x.shape if isinstance(d, int) and not isinstance(d, builtins.bool))
    if x.ndim < 2:
        return raise_jax_boundary(
            Err(
                ShapeBroadcastFault(
                    lhs_shape=concrete_prefix,
                    rhs_shape=(),
                    operation="apply_rotary_embedding",
                    detail=f"Expected tensor of rank >= 2 for apply_rotary_embedding, got shape {x.shape!r}.",
                )
            )
        )

    raw_d = x.shape[-1]
    if not isinstance(raw_d, int) or isinstance(raw_d, builtins.bool):
        return raise_jax_boundary(
            Err(
                TracerConcretizationFault(
                    conversion_kind="int",
                    detail=f"apply_rotary_embedding requires concrete trailing feature dimension, got {raw_d!r}.",
                )
            )
        )
    full_d = int(raw_d)
    rot_d = full_d if head_dim is None else int(head_dim)
    if rot_d < 2 or (rot_d % 2) != 0 or rot_d > full_d:
        return raise_jax_boundary(
            Err(
                ShapeBroadcastFault(
                    lhs_shape=concrete_prefix,
                    rhs_shape=(rot_d,),
                    operation="apply_rotary_embedding",
                    detail=f"Rotary head_dim must be an even integer in [2, {full_d}], got {rot_d}.",
                )
            )
        )

    seq_axis = -3 if x.ndim >= 4 else -2
    raw_t = x.shape[seq_axis]
    if not isinstance(raw_t, int) or isinstance(raw_t, builtins.bool) or raw_t <= 0:
        return raise_jax_boundary(
            Err(
                TracerConcretizationFault(
                    conversion_kind="int",
                    detail=f"apply_rotary_embedding requires positive concrete sequence length, got {raw_t!r}.",
                )
            )
        )
    t_len = int(raw_t)
    half_d = rot_d // 2
    traced = is_traced_call(x._tensor)

    pos_vals = [float(pos) for pos in range(t_len)]
    freq_vals = [1.0 / (float(theta) ** (float(2 * idx) / float(rot_d))) for idx in range(half_d)]
    pos_col = ndarray(c_reshape(_build_float_vector_1d(pos_vals, x.dtype, x, traced), (t_len, 1)))
    freq_row = ndarray(c_reshape(_build_float_vector_1d(freq_vals, x.dtype, x, traced), (1, half_d)))
    angles = pos_col * freq_row

    bcast_shape: tuple[int, ...] = (*([1] * (x.ndim - 3)), t_len, 1, half_d) if x.ndim >= 4 else (*([1] * (x.ndim - 2)), t_len, half_d)
    cos_tbl = reshape(cos(angles), bcast_shape)
    sin_tbl = reshape(sin(angles), bcast_shape)

    x1 = x[..., :half_d]
    x2 = x[..., half_d:rot_d]
    rot1 = x1 * cos_tbl - x2 * sin_tbl
    rot2 = x2 * cos_tbl + x1 * sin_tbl
    if rot_d < full_d:
        return concatenate([rot1, rot2, x[..., rot_d:]], axis=-1)
    return concatenate([rot1, rot2], axis=-1)


__all__ = [
    "apply_rotary_embedding",
    "rms_norm",
]
