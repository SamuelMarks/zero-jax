"""Frontend API routing for jax.custom_transpose."""

from __future__ import annotations

from collections.abc import Callable

from zero_jax._types import (
    ComparableProtocol,
    P,
    PyTree,
    R,
    call_pytree_target,
    is_callable_target,
)


class custom_transpose:
    """Decorator class for defining custom linear transpose rules."""

    def __init__(
        self,
        fun: Callable[P, R] | ComparableProtocol | None = None,
        *,
        id: PyTree = None,
        name: PyTree = None,
        value: PyTree = None,
    ) -> None:
        """Initialize ``custom_transpose`` wrapper.

        Args:
            fun: Linear function to wrap.
            id: Optional identifier metadata.
            name: Optional name metadata.
            value: Optional value metadata.
        """
        self.fun: ComparableProtocol | None = fun if (fun is not None and is_callable_target(fun)) else None
        self.transpose_rule: ComparableProtocol | None = None
        self.id = id
        self.name = name
        self.value = value

    def def_transpose(self, transpose_rule: Callable[P, R]) -> Callable[P, R]:
        """Register the custom transpose rule.

        Args:
            transpose_rule: Custom transpose callable.

        Returns:
            Callable[P, R]: Registered ``transpose_rule``.
        """
        self.transpose_rule = transpose_rule
        return transpose_rule

    def __call__(self, *call_args: PyTree, **call_kwargs: PyTree) -> PyTree:
        """Invoke the wrapped linear function.

        Args:
            *call_args: Positional arguments.
            **call_kwargs: Keyword arguments.

        Returns:
            PyTree: Function output.
        """
        if self.fun is not None:
            return call_pytree_target(self.fun, call_args, call_kwargs)
        return None


__all__ = ["custom_transpose"]
