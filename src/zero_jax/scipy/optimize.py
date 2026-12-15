"""SciPy optimize submodule."""

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_compiler.ops.registry import get_op

from zero_jax._types import ArrayLike, P, PyTree, R, call_pytree_target
from zero_jax.numpy.lax_numpy import _to_tensor, _wrap, ndarray


class OptimizeResults(typing.NamedTuple):
    """Result of optimization.

    Attributes:
        x: The solution of the optimization.
        success: Whether or not the optimizer exited successfully.
        status: Termination status of the optimizer.
        fun: Values of objective function.
        jac: Values of objective function Jacobian.
        hess_inv: Inverse of objective function Hessian.
        nfev: Number of evaluations of the objective functions.
        njev: Number of evaluations of the Jacobian.
        nit: Number of iterations performed by the optimizer.
    """

    x: ndarray | int | float
    success: ndarray | bool
    status: ndarray | int
    fun: ndarray | float
    jac: ndarray | float
    hess_inv: ndarray | float
    nfev: ndarray | int
    njev: ndarray | int
    nit: ndarray | int


def minimize(
    fun: Callable[P, R],
    x0: ArrayLike,
    args: tuple[ArrayLike, ...] = (),
    *,
    method: str,
    tol: float | None = None,
    options: Mapping[str, float | int] | None = None,
) -> OptimizeResults:
    """Minimization of scalar function of one or more variables.

    Args:
        fun: The objective function to be minimized.
        x0: Initial guess.
        args: Extra arguments passed to the objective function and its derivatives.
        method: Type of solver.
        tol: Tolerance for termination.
        options: A dictionary of solver options.

    Returns:
        The optimization result represented as a ``OptimizeResults`` object.
    """
    op = get_op("ScipyOptimizeMinimize")
    x0_t = _to_tensor(x0)

    raw_res = call_pytree_target(op, (fun, x0_t, args, method, tol, options))
    items: Sequence[PyTree] = raw_res if isinstance(raw_res, Sequence) else (raw_res,) * 9

    return OptimizeResults(
        x=_wrap(_to_tensor(items[0])),
        success=_wrap(_to_tensor(items[1])),
        status=_wrap(_to_tensor(items[2])),
        fun=_wrap(_to_tensor(items[3])),
        jac=_wrap(_to_tensor(items[4])),
        hess_inv=_wrap(_to_tensor(items[5])),
        nfev=_wrap(_to_tensor(items[6])),
        njev=_wrap(_to_tensor(items[7])),
        nit=_wrap(_to_tensor(items[8])),
    )


__all__ = ["OptimizeResults", "minimize"]
