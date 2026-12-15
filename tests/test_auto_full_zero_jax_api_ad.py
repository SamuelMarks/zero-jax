"""Tests for zero_jax.api.ad."""

from __future__ import annotations

from collections.abc import Callable

import zero_jax
import zero_jax.api.ad as mod
import zero_jax.numpy as jnp
from tests.conftest import assert_allclose


def _sq_arr(x: jnp.ndarray) -> jnp.ndarray:
    """Return ``x * x``.

    Args:
        x: Input array.

    Returns:
        jnp.ndarray: Elementwise square.
    """
    return x * x


def _cube_arr(x: jnp.ndarray) -> jnp.ndarray:
    """Return ``x * x * x``.

    Args:
        x: Input array.

    Returns:
        jnp.ndarray: Elementwise cube.
    """
    return x * x * x


def _sum_sq_arr(x: jnp.ndarray) -> jnp.ndarray:
    """Return ``jnp.sum(x * x)``.

    Args:
        x: Input array.

    Returns:
        jnp.ndarray: Scalar sum of squares.
    """
    return jnp.sum(x * x)


def test_grad_and_value_and_grad() -> None:
    """Verify grad and value_and_grad with scalar, PyTree, multiple argnums, and has_aux."""
    val, g = mod.value_and_grad(_sq_arr)(jnp.array(3.0))
    assert_allclose(val, 9.0)
    assert_allclose(g, 6.0)

    def fn_aux(x: jnp.ndarray, y: jnp.ndarray) -> tuple[jnp.ndarray, str]:
        """Function returning auxiliary data.

        Args:
            x: Parameter ``x``.
            y: Parameter ``y``.

        Returns:
            tuple[jnp.ndarray, str]: Primary output and auxiliary tag.
        """
        return x * y + x, "aux_tag"

    (v_aux, tag), g_both = mod.value_and_grad(fn_aux, argnums=(0, 1), has_aux=True)(jnp.array(2.0), jnp.array(5.0))
    assert_allclose(v_aux, 12.0)
    assert tag == "aux_tag"
    assert_allclose(g_both[0], 6.0)
    assert_allclose(g_both[1], 2.0)

    g_const = mod.grad(lambda x: x * 0.0)(jnp.array(3.0))
    assert_allclose(g_const, 0.0)


def test_stop_gradient_in_grad() -> None:
    """Verify lax.stop_gradient zeroes out gradients through the detached branch."""
    g = mod.grad(lambda x: zero_jax.lax.stop_gradient(x) * 2.0 + x * 3.0)(jnp.array(4.0))
    assert_allclose(g, 3.0)

    g_pure_stop = mod.grad(lambda x: zero_jax.lax.stop_gradient(x) * 5.0)(jnp.array(4.0))
    assert_allclose(g_pure_stop, 0.0)


def test_jvp_vjp_linearize_linear_transpose() -> None:
    """Verify jvp, vjp, linearize, and linear_transpose on scalars, vectors, and has_aux."""
    p_out, t_out = mod.jvp(lambda x, y: x * y, (jnp.array(3.0), jnp.array(4.0)), (jnp.array(1.0), jnp.array(2.0)))
    assert_allclose(p_out, 12.0)
    assert_allclose(t_out, 4.0 * 1.0 + 3.0 * 2.0)

    p_aux, t_aux, aux_jvp = mod.jvp(
        lambda x: (x * x, "ok"),
        (jnp.array(3.0),),
        (jnp.array(2.0),),
        has_aux=True,
    )
    assert_allclose(p_aux, 9.0)
    assert_allclose(t_aux, 12.0)
    assert aux_jvp == "ok"

    v_out, vjp_fn = mod.vjp(lambda x, y: x * y, jnp.array(3.0), jnp.array(4.0))
    assert_allclose(v_out, 12.0)
    gx, gy = vjp_fn(jnp.array(2.0))
    assert_allclose(gx, 8.0)
    assert_allclose(gy, 6.0)

    v_aux2, vjp_fn_aux, aux_vjp = mod.vjp(lambda x: (x * 3.0, "vjp_aux"), jnp.array(2.0), has_aux=True)
    assert_allclose(v_aux2, 6.0)
    assert aux_vjp == "vjp_aux"
    assert_allclose(vjp_fn_aux(jnp.array(5.0))[0], 15.0)

    lin_y, lin_fn = mod.linearize(lambda x: x * x, jnp.array(3.0))
    assert_allclose(lin_y, 9.0)
    assert_allclose(lin_fn(jnp.array(2.0)), 12.0)

    lin_y_aux, lin_fn_aux, l_aux = mod.linearize(lambda x: (x * 4.0, "l_aux"), jnp.array(2.0), has_aux=True)
    assert_allclose(lin_y_aux, 8.0)
    assert l_aux == "l_aux"
    assert_allclose(lin_fn_aux(jnp.array(3.0)), 12.0)

    lt_fn = mod.linear_transpose(lambda x: x * 5.0, jnp.array(1.0))
    assert_allclose(lt_fn(jnp.array(2.0))[0], 10.0)
    assert mod.linear_transpose(lambda x: x)(3.0) == 3.0


def test_jacfwd_jacrev_jacobian_hessian() -> None:
    """Verify jacfwd, jacrev, jacobian, and hessian on scalar and vector functions."""
    x_vec = jnp.array([2.0, 3.0])
    jac = mod.jacrev(_sq_arr)(x_vec)
    assert_allclose(jac, [[4.0, 0.0], [0.0, 6.0]])

    jac_f = mod.jacfwd(_sq_arr)(x_vec)
    assert_allclose(jac_f, [[4.0, 0.0], [0.0, 6.0]])

    jac_alias = mod.jacobian(_sq_arr)(x_vec)
    assert_allclose(jac_alias, [[4.0, 0.0], [0.0, 6.0]])

    def _double_with_aux(v: jnp.ndarray) -> tuple[jnp.ndarray, str]:
        """Double ``v`` and attach auxiliary tag.

        Args:
            v: Input vector.

        Returns:
            tuple[jnp.ndarray, str]: ``(2 * v, 'j_aux')``.
        """
        return (v * 2.0, "j_aux")

    jac_aux_pair = mod.jacrev(_double_with_aux, has_aux=True)(x_vec)
    assert isinstance(jac_aux_pair, tuple) and len(jac_aux_pair) == 2
    jac_aux, tag = jac_aux_pair
    assert tag == "j_aux"
    assert_allclose(jac_aux, [[2.0, 0.0], [0.0, 2.0]])

    hess = mod.hessian(_cube_arr)(jnp.array(2.0))
    assert_allclose(hess, 12.0, rtol=1e-3, atol=1e-3)

    def _sq_with_aux(s: jnp.ndarray) -> tuple[jnp.ndarray, str]:
        """Square ``s`` and attach auxiliary tag.

        Args:
            s: Scalar array.

        Returns:
            tuple[jnp.ndarray, str]: ``(s * s, 'h_aux')``.
        """
        return (s * s, "h_aux")

    hess_aux_pair = mod.hessian(_sq_with_aux, has_aux=True)(jnp.array(3.0))
    assert isinstance(hess_aux_pair, tuple) and len(hess_aux_pair) == 2
    hess_aux, h_tag = hess_aux_pair
    assert h_tag == "h_aux"
    assert_allclose(hess_aux, 2.0, rtol=1e-3, atol=1e-3)

    hess_vec = mod.hessian(_sum_sq_arr)(x_vec)
    assert_allclose(hess_vec, [[2.0, 0.0], [0.0, 2.0]], rtol=1e-3, atol=1e-3)


def test_custom_jvp_custom_vjp_custom_gradient() -> None:
    """Verify custom_jvp, custom_vjp, and custom_gradient rules execute during AD."""

    @mod.custom_jvp
    def f_jvp(x: jnp.ndarray) -> jnp.ndarray:
        """Function with custom JVP.

        Args:
            x: Parameter ``x``.

        Returns:
            jnp.ndarray: Squared value.
        """
        return x * x

    @f_jvp.defjvp
    def f_jvp_rule(primals: tuple[jnp.ndarray, ...], tangents: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Custom JVP rule scaling tangent by 10.

        Args:
            primals: Parameter ``primals``.
            tangents: Parameter ``tangents``.

        Returns:
            tuple[jnp.ndarray, jnp.ndarray]: Primal and scaled tangent pair.
        """
        (x,) = primals
        (t,) = tangents
        return x * x, t * 10.0

    assert f_jvp(jnp.array(3.0)) == jnp.array(9.0)
    p_c, t_c = mod.jvp(f_jvp, (jnp.array(3.0),), (jnp.array(2.0),))
    assert_allclose(p_c, 9.0)
    assert_allclose(t_c, 20.0)
    assert_allclose(mod.grad(f_jvp)(jnp.array(3.0)), 10.0)

    @mod.custom_vjp
    def f_vjp(x: jnp.ndarray) -> jnp.ndarray:
        """Function with custom VJP.

        Args:
            x: Parameter ``x``.

        Returns:
            jnp.ndarray: Doubled value.
        """
        return x * 2.0

    f_vjp.defvjp(lambda x: (x * 2.0, x), lambda res, g: (g * 42.0,))
    assert f_vjp(jnp.array(3.0)) == jnp.array(6.0)
    assert_allclose(mod.grad(f_vjp)(jnp.array(3.0)), 42.0)
    g_tup_vjp = mod.grad(f_vjp, argnums=(0,))(jnp.array(3.0))
    assert isinstance(g_tup_vjp, tuple)
    assert_allclose(g_tup_vjp[0], 42.0)
    _, c_vjp_fn = mod.vjp(f_vjp, jnp.array(3.0))
    assert_allclose(c_vjp_fn(jnp.array(2.0))[0], 84.0)

    @mod.custom_gradient
    def f_cg(x: jnp.ndarray) -> tuple[jnp.ndarray, Callable[[jnp.ndarray], jnp.ndarray]]:
        """Function with custom_gradient.

        Args:
            x: Parameter ``x``.

        Returns:
            tuple[jnp.ndarray, Callable[[jnp.ndarray], jnp.ndarray]]: Primal output and VJP callable.
        """
        return x * 3.0, lambda g: g * 99.0

    assert_allclose(f_cg(jnp.array(2.0)), 6.0)
    assert_allclose(mod.grad(f_cg)(jnp.array(2.0)), 99.0)

    f_cg_plain = mod.custom_gradient(lambda x: x * 2.0)
    assert_allclose(f_cg_plain(jnp.array(4.0)), 8.0)
    _, plain_vjp = mod.vjp(f_cg_plain, jnp.array(4.0))
    assert_allclose(plain_vjp(jnp.array(5.0))[0], 5.0)
