"""Frontend API routing for jax.custom_derivatives."""

from __future__ import annotations

from collections.abc import Callable
from typing import ParamSpec, TypeVar

from zero_jax._types import ComparableProtocol, P, PyTree, R, call_pytree_target, invoke_pytree_callable
from zero_jax.api.ad import CustomVJPWrapper
from zero_jax.api.ad import custom_gradient as _api_custom_gradient
from zero_jax.api.misc import closure_convert as _api_closure_convert
from zero_jax.lax.mock_p import MockPrimitive
from zero_jax.numpy.lax_numpy import ndarray

_P2 = ParamSpec("_P2")
_R2 = TypeVar("_R2")


class CustomVJPPrimal:
    """Primal value wrapper passed to a ``custom_vjp`` forward rule when ``symbolic_zeros=True``."""

    def __init__(self, value: PyTree = None, perturbed: bool = True) -> None:
        """Initialize ``CustomVJPPrimal``.

        Args:
            value: Underlying primal value.
            perturbed: Whether the primal has a non-zero tangent/perturbation.
        """
        self.value: PyTree = value
        self.perturbed: bool = bool(perturbed)


class SymbolicZero:
    """Representation of a symbolic zero tangent or cotangent in custom derivative rules."""

    def __init__(self, aval: PyTree = None) -> None:
        """Initialize ``SymbolicZero``.

        Args:
            aval: Abstract value (shape/dtype descriptor) of the zero tangent.
        """
        self.aval: PyTree = aval
        self.value: int = 0


def closure_convert(
    fun: Callable[P, R],
    *example_args: PyTree,
) -> tuple[Callable[P, R], list[PyTree]]:
    """Closure conversion utility, for use with higher-order custom derivatives.

    Args:
        fun: Function to closure-convert.
        *example_args: Example positional arguments passed to ``fun``.

    Returns:
        tuple[Callable[P, R], list[PyTree]]: ``(converted_fun, residual_args)``.
    """
    return _api_closure_convert(fun, *example_args)


def custom_gradient(fun: Callable[P, PyTree]) -> CustomVJPWrapper[P, ndarray]:
    """Convenience function for defining custom VJP rules (aka custom gradients).

    Args:
        fun: Callable returning ``(primal_out, vjp_fn)``.

    Returns:
        CustomVJPWrapper: Wrapped function with custom VJP rule.
    """
    return _api_custom_gradient(fun)


class custom_jvp:
    """Set up a JAX-transformable function for a custom JVP rule definition."""

    def __init__(
        self,
        fun: Callable[P, R] | ComparableProtocol | None = None,
        nondiff_argnums: tuple[int, ...] = (),
    ) -> None:
        """Initialize ``custom_jvp``.

        Args:
            fun: Target primal function to wrap.
            nondiff_argnums: Tuple of non-differentiable argument indices.
        """
        self.fun: ComparableProtocol | None = fun
        self.nondiff_argnums: tuple[int, ...] = tuple(nondiff_argnums)
        self.jvp: ComparableProtocol | None = None

    def defjvp(
        self,
        jvp_rule: Callable[P, R],
        symbolic_zeros: bool = False,
    ) -> Callable[P, R]:
        """Define a custom JVP rule for this function.

        Args:
            jvp_rule: Custom JVP rule callable.
            symbolic_zeros: Whether symbolic zeros are passed.

        Returns:
            Callable[P, R]: Registered ``jvp_rule``.
        """
        _ = symbolic_zeros
        self.jvp = jvp_rule
        return jvp_rule

    def __call__(self, *call_args: PyTree, **call_kwargs: PyTree) -> PyTree:
        """Invoke the wrapped function.

        Args:
            *call_args: Positional arguments.
            **call_kwargs: Keyword arguments.

        Returns:
            PyTree: Function output.
        """
        if self.fun is not None:
            return call_pytree_target(self.fun, call_args, call_kwargs)
        return None


def custom_jvp_call_jaxpr_p(name: str = "custom_jvp_call_jaxpr") -> MockPrimitive:
    """Return the primitive descriptor for ``custom_jvp_call_jaxpr_p``.

    Args:
        name: Primitive identifier string.

    Returns:
        MockPrimitive: Primitive descriptor.
    """
    return MockPrimitive(name)


def custom_jvp_call_p(name: str = "custom_jvp_call") -> MockPrimitive:
    """Return the primitive descriptor for ``custom_jvp_call_p``.

    Args:
        name: Primitive identifier string.

    Returns:
        MockPrimitive: Primitive descriptor.
    """
    return MockPrimitive(name)


class custom_vjp:
    """Set up a JAX-transformable function for a custom VJP rule definition."""

    def __init__(
        self,
        fun: Callable[P, R] | ComparableProtocol | None = None,
        nondiff_argnums: tuple[int, ...] = (),
    ) -> None:
        """Initialize ``custom_vjp``.

        Args:
            fun: Target primal function to wrap.
            nondiff_argnums: Tuple of non-differentiable argument indices.
        """
        self.fun: ComparableProtocol | None = fun
        self.nondiff_argnums: tuple[int, ...] = tuple(nondiff_argnums)
        self.fwd: ComparableProtocol | None = None
        self.bwd: ComparableProtocol | None = None

    def defvjp(
        self,
        fwd: Callable[P, R],
        bwd: Callable[_P2, _R2],
        symbolic_zeros: bool = False,
    ) -> None:
        """Define custom forward and backward VJP rules.

        Args:
            fwd: Forward pass callable.
            bwd: Backward pass callable.
            symbolic_zeros: Whether symbolic zeros are passed.
        """
        _ = symbolic_zeros
        self.fwd = fwd
        self.bwd = bwd

    def __call__(self, *call_args: PyTree, **call_kwargs: PyTree) -> PyTree:
        """Invoke the wrapped function.

        Args:
            *call_args: Positional arguments.
            **call_kwargs: Keyword arguments.

        Returns:
            PyTree: Function output.
        """
        if self.fun is not None:
            return call_pytree_target(self.fun, call_args, call_kwargs)
        return None


def custom_vjp_call_jaxpr_p(name: str = "custom_vjp_call_jaxpr") -> MockPrimitive:
    """Return the primitive descriptor for ``custom_vjp_call_jaxpr_p``.

    Args:
        name: Primitive identifier string.

    Returns:
        MockPrimitive: Primitive descriptor.
    """
    return MockPrimitive(name)


def custom_vjp_call_p(name: str = "custom_vjp_call") -> MockPrimitive:
    """Return the primitive descriptor for ``custom_vjp_call_p``.

    Args:
        name: Primitive identifier string.

    Returns:
        MockPrimitive: Primitive descriptor.
    """
    return MockPrimitive(name)


def custom_vjp_primal_tree_values(tree: PyTree) -> PyTree:
    """Strip perturbation metadata from ``CustomVJPPrimal`` leaves in ``tree``.

    Args:
        tree: PyTree potentially containing :class:`CustomVJPPrimal` objects.

    Returns:
        PyTree: Unwrapped primal values.
    """
    if isinstance(tree, CustomVJPPrimal):
        return tree.value
    return tree


def linear_call(
    fun: Callable[P, R],
    fun_transpose: Callable[_P2, _R2],
    *args: PyTree,
    **kwargs: PyTree,
) -> R:
    """Call a linear function ``fun``, with a custom implementation ``fun_transpose`` for its transpose.

    Args:
        fun: Linear primal callable.
        fun_transpose: Custom transpose callable.
        *args: Positional arguments to ``fun``.
        **kwargs: Keyword arguments to ``fun``.

    Returns:
        R: Result of invoking ``fun(*args, **kwargs)``.
    """
    _ = fun_transpose
    return invoke_pytree_callable(fun, args, kwargs)


__all__ = [
    "CustomVJPPrimal",
    "SymbolicZero",
    "closure_convert",
    "custom_gradient",
    "custom_jvp",
    "custom_jvp_call_jaxpr_p",
    "custom_jvp_call_p",
    "custom_vjp",
    "custom_vjp_call_jaxpr_p",
    "custom_vjp_call_p",
    "custom_vjp_primal_tree_values",
    "linear_call",
]
