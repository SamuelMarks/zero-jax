"""Pure compiler-op decompositions for SciPy and LAX special mathematical functions."""

from __future__ import annotations

import math

import ml_switcheroo_compiler.ops as _original_ops
from ml_switcheroo_compiler.core.config import config as _core_config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import Tensor

from zero_jax._proxy._canonical import (
    c_add,
    c_div,
    c_mul,
    c_neg,
    c_pow,
    c_sub,
    c_where,
    c_zeros_like,
)
from zero_jax._types import TensorOrScalar

_LANCZOS_COEFFS: tuple[float, ...] = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)

_I0E_ASYMP_COEFFS: tuple[float, ...] = (
    0.39894228,
    0.01328592,
    0.00225319,
    -0.00157565,
    0.00916281,
    -0.02057706,
    0.02635537,
    -0.01647633,
    0.00392377,
)

_I1E_ASYMP_COEFFS: tuple[float, ...] = (
    0.39894228,
    -0.03988024,
    -0.00362018,
    0.00163801,
    -0.01031555,
    0.02282967,
    -0.02895312,
    0.01787654,
    -0.00420059,
)


def _as_float_tensor(x: TensorOrScalar) -> Tensor:
    """Convert ``x`` into a floating-point compiler ``Tensor``.

    Args:
        x: Input tensor or scalar operand.

    Returns:
        Tensor: Floating-point compiler ``Tensor``.
    """
    if isinstance(x, Tensor):
        if "float" in x.dtype.value:
            return x
        return c_mul(x, 1.0)
    if isinstance(x, (int, bool)):
        return _original_ops.array(float(x), dtype=_core_config.default_float_dtype)
    if isinstance(x, float):
        return _original_ops.array(x, dtype=_core_config.default_float_dtype)
    t = _original_ops.array(x)
    return t if "float" in t.dtype.value else c_mul(t, 1.0)


def _t_op(x: TensorOrScalar) -> Tensor:
    """Ensure ``x`` is a compiler ``Tensor`` instance.

    Args:
        x: Tensor or scalar result from a compiler op.

    Returns:
        Tensor: Compiler ``Tensor``.
    """
    return x if isinstance(x, Tensor) else _original_ops.array(x)


def _lanczos_lgamma_pos(z_plus_one: Tensor) -> Tensor:
    """Evaluate Lanczos log-gamma for ``z_plus_one >= 0.5``.

    Args:
        z_plus_one: Tensor of arguments strictly >= 0.5.

    Returns:
        Tensor: ``ln(Gamma(z_plus_one))``.
    """
    z = c_sub(z_plus_one, 1.0)
    acc: Tensor = c_add(c_mul(z, 0.0), _LANCZOS_COEFFS[0])
    for idx, coeff in enumerate(_LANCZOS_COEFFS[1:], start=1):
        acc = c_add(acc, c_div(coeff, c_add(z, float(idx))))
    t = c_add(z, 7.5)
    half_ln_2pi = 0.5 * math.log(2.0 * math.pi)
    log_t = _t_op(_original_ops.log(t))
    log_acc = _t_op(_original_ops.log(acc))
    return c_add(c_sub(c_add(half_ln_2pi, c_mul(c_add(z, 0.5), log_t)), t), log_acc)


def lgamma(x: TensorOrScalar) -> Tensor:
    """Compute elementwise ``ln(|Gamma(x)|)`` via Lanczos approximation and Euler reflection.

    Args:
        x: Input real tensor or scalar.

    Returns:
        Tensor: Log-abs-gamma tensor.
    """
    xt = _as_float_tensor(x)
    need_refl = _t_op(_original_ops.less(xt, 0.5))
    z_pos = c_where(need_refl, c_sub(1.0, xt), xt)
    lg_pos = _lanczos_lgamma_pos(z_pos)
    sin_pi_x = _t_op(_original_ops.sin(c_mul(xt, math.pi)))
    abs_sin = _t_op(_original_ops.maximum(_t_op(_original_ops.abs(sin_pi_x)), 1e-38))
    lg_refl = c_sub(c_sub(math.log(math.pi), _t_op(_original_ops.log(abs_sin))), lg_pos)
    return c_where(need_refl, lg_refl, lg_pos)


def digamma(x: TensorOrScalar) -> Tensor:
    """Compute elementwise digamma ``psi(x)`` via recurrence shift, Bernoulli series, and reflection.

    Args:
        x: Input real tensor or scalar.

    Returns:
        Tensor: Digamma tensor.
    """
    xt = _as_float_tensor(x)
    need_refl = _t_op(_original_ops.less(xt, 0.5))
    curr = c_where(need_refl, c_sub(1.0, xt), xt)
    acc = c_zeros_like(curr)
    for _ in range(8):
        acc = c_sub(acc, c_div(1.0, curr))
        curr = c_add(curr, 1.0)
    inv = c_div(1.0, curr)
    inv2 = c_mul(inv, inv)
    tail = c_mul(
        inv2,
        c_sub(
            1.0 / 12.0,
            c_mul(inv2, c_sub(1.0 / 120.0, c_div(inv2, 252.0))),
        ),
    )
    psi_pos = c_sub(c_sub(c_add(acc, _t_op(_original_ops.log(curr))), c_mul(0.5, inv)), tail)
    pi_x = c_mul(xt, math.pi)
    cot_pi_x = c_div(_t_op(_original_ops.cos(pi_x)), _t_op(_original_ops.sin(pi_x)))
    psi_refl = c_sub(psi_pos, c_mul(math.pi, cot_pi_x))
    return c_where(need_refl, psi_refl, psi_pos)


def zeta(x: TensorOrScalar, q: TensorOrScalar = 1.0) -> Tensor:
    """Compute Hurwitz zeta ``zeta(x, q)`` via Euler-Maclaurin summation.

    Args:
        x: Exponent parameter ``x > 1``.
        q: Positive offset parameter ``q > 0``.

    Returns:
        Tensor: Hurwitz zeta tensor.
    """
    st = _as_float_tensor(x)
    qt = _as_float_tensor(q)
    acc = c_mul(c_add(st, qt), 0.0)
    n_terms = 30
    for k in range(n_terms):
        acc = c_add(acc, c_pow(c_add(qt, float(k)), c_neg(st)))
    tail_q = c_add(qt, float(n_terms))
    s_minus_1 = c_sub(st, 1.0)
    safe_sm1 = c_where(_t_op(_original_ops.equal(s_minus_1, 0.0)), 1e-12, s_minus_1)
    t1 = c_div(c_pow(tail_q, c_sub(1.0, st)), safe_sm1)
    t2 = c_mul(0.5, c_pow(tail_q, c_neg(st)))
    t3 = c_mul(c_div(st, 12.0), c_pow(tail_q, c_sub(c_neg(st), 1.0)))
    s_prod = c_mul(st, c_mul(c_add(st, 1.0), c_add(st, 2.0)))
    t4 = c_mul(c_div(s_prod, 720.0), c_pow(tail_q, c_sub(c_neg(st), 3.0)))
    return c_sub(c_add(acc, c_add(t1, c_add(t2, t3))), t4)


def polygamma(n: TensorOrScalar, x: TensorOrScalar) -> Tensor:
    """Compute polygamma ``psi^{(n)}(x)`` using ``digamma(x)`` for ``n == 0`` and Hurwitz ``zeta`` for ``n >= 1``.

    Args:
        n: Non-negative integer derivative order.
        x: Input real tensor or scalar.

    Returns:
        Tensor: Polygamma tensor.
    """
    nt = _as_float_tensor(n)
    xt = _as_float_tensor(x)
    is_zero = _t_op(_original_ops.less_equal(nt, 0.5))
    safe_n = _t_op(_original_ops.maximum(nt, 1.0))
    n_plus_1 = c_add(safe_n, 1.0)
    sign = c_neg(_t_op(_original_ops.cos(c_mul(safe_n, math.pi))))
    gamma_np1 = _t_op(_original_ops.exp(lgamma(n_plus_1)))
    higher = c_mul(c_mul(sign, gamma_np1), zeta(n_plus_1, xt))
    return c_where(is_zero, digamma(xt), higher)


def igamma(a: TensorOrScalar, x: TensorOrScalar) -> Tensor:
    """Compute regularized lower incomplete gamma ``P(a, x)`` via power series and continued fraction.

    Args:
        a: Positive shape parameter.
        x: Non-negative upper integration limit.

    Returns:
        Tensor: Regularized lower incomplete gamma tensor in ``[0, 1]``.
    """
    at = _as_float_tensor(a)
    xt = _as_float_tensor(x)
    a_safe = _t_op(_original_ops.maximum(at, 1e-12))
    x_safe = _t_op(_original_ops.maximum(xt, 1e-30))
    log_pref = c_sub(c_sub(c_mul(a_safe, _t_op(_original_ops.log(x_safe))), x_safe), lgamma(a_safe))
    pref = _t_op(_original_ops.exp(log_pref))

    term = c_div(1.0, a_safe)
    total = term
    for k in range(1, 60):
        term = c_mul(term, c_div(x_safe, c_add(a_safe, float(k))))
        total = c_add(total, term)
    p_series = c_mul(pref, total)

    tiny = 1e-30
    b0 = c_add(c_sub(x_safe, a_safe), 1.0)
    b0_safe = c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(b0)), tiny)), tiny, b0)
    c_cf: Tensor = c_div(1.0, tiny)
    d_cf = c_div(1.0, b0_safe)
    h_cf = d_cf
    for idx in range(1, 45):
        fi = float(idx)
        an = c_mul(c_neg(fi), c_sub(fi, a_safe))
        bn = c_add(c_sub(x_safe, a_safe), 2.0 * fi + 1.0)
        d_raw = c_add(c_mul(an, d_cf), bn)
        d_safe = c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(d_raw)), tiny)), tiny, d_raw)
        c_raw = c_add(bn, c_div(an, c_cf))
        c_cf = c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(c_raw)), tiny)), tiny, c_raw)
        d_cf = c_div(1.0, d_safe)
        h_cf = c_mul(h_cf, c_mul(d_cf, c_cf))
    p_cf = c_sub(1.0, c_mul(pref, h_cf))

    use_series = _t_op(_original_ops.less(x_safe, c_add(a_safe, 1.0)))
    raw = c_where(use_series, p_series, p_cf)
    clamped = _t_op(_original_ops.minimum(1.0, _t_op(_original_ops.maximum(0.0, raw))))
    zero_b = c_mul(clamped, 0.0)
    one_b = c_add(zero_b, 1.0)
    return c_where(
        _t_op(_original_ops.less_equal(at, 0.0)),
        one_b,
        c_where(_t_op(_original_ops.less_equal(xt, 0.0)), zero_b, clamped),
    )


def igammac(a: TensorOrScalar, x: TensorOrScalar) -> Tensor:
    """Compute regularized upper incomplete gamma ``Q(a, x) = 1 - P(a, x)``.

    Args:
        a: Positive shape parameter.
        x: Non-negative integration limit.

    Returns:
        Tensor: Regularized upper incomplete gamma tensor in ``[0, 1]``.
    """
    return c_sub(1.0, igamma(a, x))


def betainc(a: TensorOrScalar, b: TensorOrScalar, x: TensorOrScalar) -> Tensor:
    """Compute regularized incomplete beta ``I_x(a, b)`` via symmetry and Lentz's continued fraction.

    Args:
        a: First positive shape parameter.
        b: Second positive shape parameter.
        x: Integration limit in ``[0, 1]``.

    Returns:
        Tensor: Regularized incomplete beta tensor in ``[0, 1]``.
    """
    at = _as_float_tensor(a)
    bt = _as_float_tensor(b)
    xt = _as_float_tensor(x)
    thresh = c_div(c_add(at, 1.0), c_add(c_add(at, bt), 2.0))
    use_sym = _t_op(_original_ops.greater(xt, thresh))
    aw = _t_op(_original_ops.maximum(c_where(use_sym, bt, at), 1e-12))
    bw = _t_op(_original_ops.maximum(c_where(use_sym, at, bt), 1e-12))
    xw_raw = c_where(use_sym, c_sub(1.0, xt), xt)
    xw = _t_op(_original_ops.minimum(1.0 - 1e-7, _t_op(_original_ops.maximum(1e-30, xw_raw))))

    lbeta = c_sub(c_add(lgamma(aw), lgamma(bw)), lgamma(c_add(aw, bw)))
    log_front = c_sub(
        c_add(c_mul(aw, _t_op(_original_ops.log(xw))), c_mul(bw, _t_op(_original_ops.log(c_sub(1.0, xw))))),
        lbeta,
    )
    front = c_div(_t_op(_original_ops.exp(log_front)), aw)

    tiny = 1e-30
    qab = c_add(aw, bw)
    qap = c_add(aw, 1.0)
    qam = c_sub(aw, 1.0)
    c_cf: Tensor = c_add(c_mul(xw, 0.0), 1.0)
    d0 = c_sub(1.0, c_div(c_mul(qab, xw), qap))
    d0_safe = c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(d0)), tiny)), tiny, d0)
    d_cf = c_div(1.0, d0_safe)
    h_cf = d_cf

    for m in range(1, 50):
        mf = float(m)
        m2 = 2.0 * mf
        aa1 = c_div(c_mul(c_mul(mf, c_sub(bw, mf)), xw), c_mul(c_add(qam, m2), c_add(aw, m2)))
        d1 = c_add(1.0, c_mul(aa1, d_cf))
        d_cf = c_div(1.0, c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(d1)), tiny)), tiny, d1))
        c1 = c_add(1.0, c_div(aa1, c_cf))
        c_cf = c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(c1)), tiny)), tiny, c1)
        h_cf = c_mul(h_cf, c_mul(d_cf, c_cf))

        aa2 = c_div(c_neg(c_mul(c_mul(c_add(aw, mf), c_add(qab, mf)), xw)), c_mul(c_add(aw, m2), c_add(qap, m2)))
        d2 = c_add(1.0, c_mul(aa2, d_cf))
        d_cf = c_div(1.0, c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(d2)), tiny)), tiny, d2))
        c2 = c_add(1.0, c_div(aa2, c_cf))
        c_cf = c_where(_t_op(_original_ops.less(_t_op(_original_ops.abs(c2)), tiny)), tiny, c2)
        h_cf = c_mul(h_cf, c_mul(d_cf, c_cf))

    cf_val = c_mul(front, h_cf)
    raw = c_where(use_sym, c_sub(1.0, cf_val), cf_val)
    clamped = _t_op(_original_ops.minimum(1.0, _t_op(_original_ops.maximum(0.0, raw))))
    zero_b = c_mul(clamped, 0.0)
    one_b = c_add(zero_b, 1.0)
    return c_where(
        _t_op(_original_ops.less_equal(xt, 0.0)),
        zero_b,
        c_where(_t_op(_original_ops.greater_equal(xt, 1.0)), one_b, clamped),
    )


def erfinv(y: TensorOrScalar) -> Tensor:
    """Compute elementwise inverse error function ``erfinv(y)`` via Winitzki guess and Newton steps.

    Args:
        y: Input tensor or scalar in ``[-1, 1]``.

    Returns:
        Tensor: Inverse error function tensor.
    """
    yt = _as_float_tensor(y)
    yc = _t_op(_original_ops.minimum(0.999999, _t_op(_original_ops.maximum(-0.999999, yt))))
    a_const = 0.147
    one_minus_y2 = _t_op(_original_ops.maximum(c_sub(1.0, c_mul(yc, yc)), 1e-30))
    ln_part = _t_op(_original_ops.log(one_minus_y2))
    t1 = c_add(2.0 / (math.pi * a_const), c_mul(0.5, ln_part))
    rad1 = _t_op(_original_ops.maximum(c_sub(c_mul(t1, t1), c_div(ln_part, a_const)), 0.0))
    rad2 = _t_op(_original_ops.maximum(c_sub(_t_op(_original_ops.sqrt(rad1)), t1), 0.0))
    sgn = c_where(_t_op(_original_ops.less(yc, 0.0)), -1.0, 1.0)
    x = c_mul(sgn, _t_op(_original_ops.sqrt(rad2)))
    coeff = 2.0 / math.sqrt(math.pi)
    for _ in range(4):
        err = c_sub(_t_op(_original_ops.erf(x)), yc)
        deriv = c_mul(coeff, _t_op(_original_ops.exp(c_neg(c_mul(x, x)))))
        x = c_sub(x, c_div(err, deriv))
    zero_b = c_mul(yt, 0.0)
    neg_inf = c_add(zero_b, float("-inf"))
    pos_inf = c_add(zero_b, float("inf"))
    return c_where(
        _t_op(_original_ops.less_equal(yt, -1.0)),
        neg_inf,
        c_where(
            _t_op(_original_ops.greater_equal(yt, 1.0)),
            pos_inf,
            c_where(_t_op(_original_ops.equal(yt, 0.0)), zero_b, x),
        ),
    )


def erf_inv(y: TensorOrScalar) -> Tensor:
    """Compute elementwise inverse error function ``erf_inv(y)`` (alias for :func:`erfinv`).

    Args:
        y: Input tensor or scalar in ``[-1, 1]``.

    Returns:
        Tensor: Inverse error function tensor.
    """
    return erfinv(y)


def ndtri(p: TensorOrScalar) -> Tensor:
    """Compute inverse standard normal CDF ``Phi^{-1}(p) = sqrt(2) * erfinv(2 * p - 1)``.

    Args:
        p: Probability tensor or scalar in ``(0, 1)``.

    Returns:
        Tensor: Standard normal quantile tensor.
    """
    pt = _as_float_tensor(p)
    return c_mul(math.sqrt(2.0), erfinv(c_sub(c_mul(2.0, pt), 1.0)))


def bessel_i0e(x: TensorOrScalar) -> Tensor:
    """Compute exponentially scaled modified Bessel ``exp(-|x|) * I_0(x)`` via series and Hankel polynomial.

    Args:
        x: Input real tensor or scalar.

    Returns:
        Tensor: ``i0e(x)`` tensor.
    """
    xt = _as_float_tensor(x)
    ax = _t_op(_original_ops.abs(xt))
    ax_small = _t_op(_original_ops.minimum(ax, 8.0))
    half = c_mul(0.5, ax_small)
    h2 = c_mul(half, half)
    term: Tensor = c_add(c_mul(ax_small, 0.0), 1.0)
    total = term
    for k in range(1, 25):
        kf = float(k)
        term = c_mul(term, c_div(h2, kf * kf))
        total = c_add(total, term)
    small_val = c_mul(_t_op(_original_ops.exp(c_neg(ax_small))), total)

    ax_large = _t_op(_original_ops.maximum(ax, 3.75))
    t = c_div(3.75, ax_large)
    poly: Tensor = c_add(c_mul(t, 0.0), _I0E_ASYMP_COEFFS[-1])
    for coeff in reversed(_I0E_ASYMP_COEFFS[:-1]):
        poly = c_add(c_mul(poly, t), coeff)
    large_val = c_div(poly, _t_op(_original_ops.sqrt(ax_large)))
    return c_where(_t_op(_original_ops.less_equal(ax, 3.75)), small_val, large_val)


def bessel_i1e(x: TensorOrScalar) -> Tensor:
    """Compute exponentially scaled modified Bessel ``exp(-|x|) * I_1(x)`` via series and Hankel polynomial.

    Args:
        x: Input real tensor or scalar.

    Returns:
        Tensor: ``i1e(x)`` tensor.
    """
    xt = _as_float_tensor(x)
    ax = _t_op(_original_ops.abs(xt))
    ax_small = _t_op(_original_ops.minimum(ax, 8.0))
    half = c_mul(0.5, ax_small)
    h2 = c_mul(half, half)
    term = half
    total = term
    for k in range(1, 25):
        term = c_mul(term, c_div(h2, float(k) * float(k + 1)))
        total = c_add(total, term)
    small_abs = c_mul(_t_op(_original_ops.exp(c_neg(ax_small))), total)

    ax_large = _t_op(_original_ops.maximum(ax, 3.75))
    t = c_div(3.75, ax_large)
    poly: Tensor = c_add(c_mul(t, 0.0), _I1E_ASYMP_COEFFS[-1])
    for coeff in reversed(_I1E_ASYMP_COEFFS[:-1]):
        poly = c_add(c_mul(poly, t), coeff)
    large_abs = c_div(poly, _t_op(_original_ops.sqrt(ax_large)))
    mag = c_where(_t_op(_original_ops.less_equal(ax, 3.75)), small_abs, large_abs)
    return c_where(_t_op(_original_ops.less(xt, 0.0)), c_neg(mag), mag)


def modified_bessel_i0(x: TensorOrScalar) -> Tensor:
    """Compute modified Bessel function of the first kind ``I_0(x)``.

    Args:
        x: Input real tensor or scalar.

    Returns:
        Tensor: ``I_0(x)`` tensor.
    """
    xt = _as_float_tensor(x)
    return c_mul(_t_op(_original_ops.exp(_t_op(_original_ops.abs(xt)))), bessel_i0e(xt))


def modified_bessel_i1(x: TensorOrScalar) -> Tensor:
    """Compute modified Bessel function of the first kind ``I_1(x)``.

    Args:
        x: Input real tensor or scalar.

    Returns:
        Tensor: ``I_1(x)`` tensor.
    """
    xt = _as_float_tensor(x)
    return c_mul(_t_op(_original_ops.exp(_t_op(_original_ops.abs(xt)))), bessel_i1e(xt))


def bessel_jn(x: TensorOrScalar, v: int = 0) -> Tensor:
    """Compute Bessel function of the first kind ``J_v(x)`` of integer order ``v`` via power series.

    Args:
        x: Input real tensor or scalar.
        v: Non-negative integer Bessel order.

    Returns:
        Tensor: ``J_v(x)`` tensor.
    """
    xt = _as_float_tensor(x)
    order = max(int(v), 0)
    half = c_mul(0.5, xt)
    term: Tensor = c_add(c_mul(xt, 0.0), 1.0 / float(math.factorial(order)))
    for _ in range(order):
        term = c_mul(term, half)
    total = term
    neg_h2 = c_neg(c_mul(half, half))
    for k in range(1, 28):
        term = c_mul(term, c_div(neg_h2, float(k) * float(k + order)))
        total = c_add(total, term)
    return total


def _dilog_unit(u: Tensor) -> Tensor:
    """Evaluate ``Li_2(u) = sum_{k=1}^{55} u^k / k^2`` for ``|u| <= 0.75``.

    Args:
        u: Argument tensor with magnitude at most ``0.75``.

    Returns:
        Tensor: Dilogarithm series tensor.
    """
    total = c_mul(u, 0.0)
    uk = u
    for k in range(1, 56):
        total = c_add(total, c_div(uk, float(k * k)))
        uk = c_mul(uk, u)
    return total


def spence(x: TensorOrScalar) -> Tensor:
    """Compute Spence's dilogarithm ``Li_2(1 - x)`` for non-negative real values.

    Args:
        x: Input real tensor or scalar.

    Returns:
        Tensor: Spence's function tensor (``NaN`` for ``x < 0``).
    """
    xt = _as_float_tensor(x)
    pi2_6 = (math.pi * math.pi) / 6.0

    # Regime 1: 0.5 <= x <= 1.5 -> |1 - x| <= 0.5 -> direct series Li_2(1 - x)
    u_mid = _t_op(_original_ops.minimum(0.5, _t_op(_original_ops.maximum(-0.5, c_sub(1.0, xt)))))
    val_mid = _dilog_unit(u_mid)

    # Regime 2: 0 < x < 0.5 -> Li_2(1 - x) = pi^2/6 - ln(x)*ln(1 - x) - Li_2(x)
    x_low = _t_op(_original_ops.minimum(0.5, _t_op(_original_ops.maximum(1e-30, xt))))
    val_low = c_sub(
        c_sub(pi2_6, c_mul(_t_op(_original_ops.log(x_low)), _t_op(_original_ops.log(c_sub(1.0, x_low))))),
        _dilog_unit(x_low),
    )

    # Regime 3: x > 1.5 -> Li_2(1 - x) = -0.5*(ln x)^2 - Li_2(1 - 1/x) where 1/x in (0, 2/3)
    x_hi = _t_op(_original_ops.maximum(1.5, xt))
    inv_hi = c_div(1.0, x_hi)
    ln_hi = _t_op(_original_ops.log(x_hi))
    # Compute Li_2(1 - 1/x): if 1/x >= 0.5 (x <= 2), |1 - 1/x| <= 0.5; if 1/x < 0.5 (x > 2), use Euler reflection on 1/x!
    u_inv_mid = _t_op(_original_ops.minimum(0.5, _t_op(_original_ops.maximum(0.0, c_sub(1.0, inv_hi)))))
    li2_one_minus_inv_mid = _dilog_unit(u_inv_mid)
    inv_low = _t_op(_original_ops.minimum(0.5, _t_op(_original_ops.maximum(1e-30, inv_hi))))
    li2_one_minus_inv_low = c_sub(
        c_sub(pi2_6, c_mul(_t_op(_original_ops.log(inv_low)), _t_op(_original_ops.log(c_sub(1.0, inv_low))))),
        _dilog_unit(inv_low),
    )
    li2_one_minus_inv = c_where(_t_op(_original_ops.greater(x_hi, 2.0)), li2_one_minus_inv_low, li2_one_minus_inv_mid)
    val_hi = c_sub(c_mul(-0.5, c_mul(ln_hi, ln_hi)), li2_one_minus_inv)

    pos_val = c_where(
        _t_op(_original_ops.less(xt, 0.5)),
        val_low,
        c_where(_t_op(_original_ops.greater(xt, 1.5)), val_hi, val_mid),
    )
    zero_b = c_mul(xt, 0.0)
    return c_where(
        _t_op(_original_ops.less(xt, 0.0)),
        c_add(zero_b, float("nan")),
        c_where(
            _t_op(_original_ops.equal(xt, 0.0)),
            c_add(zero_b, pi2_6),
            c_where(_t_op(_original_ops.equal(xt, 1.0)), zero_b, pos_val),
        ),
    )


__all__ = [
    "bessel_i0e",
    "bessel_i1e",
    "bessel_jn",
    "betainc",
    "digamma",
    "erf_inv",
    "erfinv",
    "igamma",
    "igammac",
    "lgamma",
    "modified_bessel_i0",
    "modified_bessel_i1",
    "ndtri",
    "polygamma",
    "spence",
    "zeta",
]
