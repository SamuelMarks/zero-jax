"""Frontend API routing for jax.custom_batching."""

from __future__ import annotations

from collections.abc import Callable

from zero_jax._types import (
    ArrayLikeSpec,
    ComparableProtocol,
    P,
    PyTree,
    R,
    VariadicCallable,
    call_pytree_target,
    is_callable_target,
)


class custom_vmap:
    """Decorator class for defining custom batching (``vmap``) rules."""

    def __init__(
        self,
        fun: Callable[P, R] | ComparableProtocol | None = None,
        *,
        id: PyTree = None,
        name: PyTree = None,
        value: PyTree = None,
    ) -> None:
        """Initialize ``custom_vmap`` wrapper.

        Args:
            fun: Function to wrap with a custom ``vmap`` rule.
            id: Optional identifier metadata.
            name: Optional name metadata.
            value: Optional value metadata.
        """
        self.fun: ComparableProtocol | None = fun if (fun is not None and is_callable_target(fun)) else None
        self.vmap_rule: ComparableProtocol | None = None
        self.id = id
        self.name = name
        self.value = value

    def def_vmap(self, vmap_rule: Callable[P, R]) -> Callable[P, R]:
        """Register a custom batching rule for the wrapped function.

        Args:
            vmap_rule: Custom batching rule callable.

        Returns:
            Callable[P, R]: The registered ``vmap_rule``.
        """
        self.vmap_rule = vmap_rule
        return vmap_rule

    def __call__(self, *call_args: PyTree, **call_kwargs: PyTree) -> PyTree:
        """Invoke the wrapped function.

        Args:
            *call_args: Positional arguments.
            **call_kwargs: Keyword arguments.

        Returns:
            PyTree: Result of ``self.fun(*call_args, **call_kwargs)``.
        """
        if self.fun is not None:
            return call_pytree_target(self.fun, call_args, call_kwargs)
        return None


def sequential_vmap(fun: Callable[P, R]) -> Callable[P, R]:
    """Vectorize ``fun`` sequentially using :func:`zero_jax.vmap`.

    Args:
        fun: Callable to vectorize.

    Returns:
        Callable[P, R]: Vectorized callable.
    """
    from zero_jax.api.transformations import vmap

    return vmap(fun)


__all__ = ["custom_vmap", "sequential_vmap"]
