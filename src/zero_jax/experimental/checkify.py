"""Experimental checkify module backed by Monoid error accumulation and CheckifyAssertionFault."""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_ir import Monoid, NonEmpty
from ml_switcheroo_ir.typeclasses import tuple_monoid

from zero_jax._algebra.errors import CheckifyAssertionFault
from zero_jax._types import ArrayLikeSpec, ConfigValue, VariadicCallable

_CHECKIFY_LOG_MONOID: Monoid[tuple[str, ...]] = tuple_monoid()

_ACTIVE_ERROR_LOG: list[tuple[str, ...]] = []


class JaxRuntimeError(RuntimeError):
    """Exception raised when a ``checkify`` runtime assertion fails."""


class Error:
    """Error state object returned by a ``checkify``-transformed function."""

    def __init__(self, messages: Sequence[str] | None = None, category: str = "user") -> None:
        """Initialize an ``Error`` container.

        Args:
            messages: Recorded failure messages, if any.
            category: Error category name associated with the check failures.
        """
        self._messages: list[str] = list(messages) if messages else []
        self._category: str = category

    def _to_domain_fault(self) -> CheckifyAssertionFault | None:
        """Project non-empty recorded messages into a pure ``CheckifyAssertionFault`` ADT value.

        Returns:
            CheckifyAssertionFault | None: Algebraic fault when at least one message exists, else ``None``.
        """
        if not self._messages:
            return None
        return CheckifyAssertionFault(
            category=self._category,
            messages=NonEmpty(head=self._messages[0], tail=tuple(self._messages[1:])),
        )

    def get(self) -> str | None:
        """Return the first recorded error message, or ``None`` if no error occurred.

        Returns:
            str | None: Error message or ``None``.
        """
        fault = self._to_domain_fault()
        return fault.messages.head if fault is not None else None

    def throw(self) -> None:
        """Raise :class:`JaxRuntimeError` if an error was recorded during execution.

        Raises:
            JaxRuntimeError: When at least one check failed.
        """
        fault = self._to_domain_fault()
        if fault is not None:
            raise JaxRuntimeError(fault.messages.head)

    def __eq__(self, other: ConfigValue) -> bool:
        """Allow ``err == None`` and ``Error`` equality comparisons.

        Args:
            other: Comparison value.

        Returns:
            bool: ``True`` if equivalent.
        """
        if other is None:
            return not self._messages
        if isinstance(other, Error):
            return self._messages == other._messages
        return False


class ErrorCategory:
    """A category of errors that can be checked by ``checkify``."""

    def __init__(self, category: str = "user") -> None:
        """Initialize ``ErrorCategory``.

        Args:
            category: Category name string (e.g. ``"user"``, ``"nan"``, ``"div"``).
        """
        self.category: str = str(category)
        self.name: str = str(category)


user_checks = ErrorCategory("user")
nan_checks = ErrorCategory("nan")
div_checks = ErrorCategory("div")
index_checks = ErrorCategory("index")
float_checks = ErrorCategory("float")
automatic_checks = ErrorCategory("automatic")
all_checks = ErrorCategory("all")


def _resolve_category_label(errors: ErrorCategory | frozenset[ErrorCategory] | None) -> str:
    """Resolve a canonical category name string from ``checkify``'s ``errors`` parameter.

    Args:
        errors: Single ``ErrorCategory``, frozenset of categories, or ``None``.

    Returns:
        str: Canonical category identifier string.
    """
    if isinstance(errors, ErrorCategory):
        return errors.category
    if isinstance(errors, frozenset) and errors:
        return ",".join(sorted(c.category for c in errors))
    return "user"


def checkify(
    fn: VariadicCallable[ArrayLikeSpec],
    errors: ErrorCategory | frozenset[ErrorCategory] | None = None,
) -> VariadicCallable[tuple[Error | None, ArrayLikeSpec]]:
    """Transform a function to functionalize runtime assertions and return ``(error, output)``.

    Args:
        fn: The function to transform.
        errors: Optional error category or set of categories to check.

    Returns:
        VariadicCallable[tuple[Error | None, ArrayLikeSpec]]: Transformed function returning ``(error, output)``.
    """
    category_label = _resolve_category_label(errors)

    def wrapper(*args: ArrayLikeSpec, **kwargs: ArrayLikeSpec) -> tuple[Error | None, ArrayLikeSpec]:
        """Execute ``fn`` while monoidally accumulating any ``check`` assertion failures.

        Args:
            *args: Positional arguments to pass to ``fn``.
            **kwargs: Keyword arguments to pass to ``fn``.

        Returns:
            tuple[Error | None, ArrayLikeSpec]: ``(None, result)`` if no errors occurred, else ``(Error, result)``.
        """
        _ACTIVE_ERROR_LOG.append(_CHECKIFY_LOG_MONOID.empty())
        try:
            out = fn(*args, **kwargs)
        finally:
            recorded = _ACTIVE_ERROR_LOG.pop()
        if recorded:
            return Error(recorded, category=category_label), out
        return None, out

    return wrapper


def check(pred: ArrayLikeSpec, msg: str = "check failed", *fmt_args: ConfigValue, **fmt_kwargs: ConfigValue) -> None:
    """Evaluate predicate ``pred`` and monoidally append an error message if ``pred`` is falsy.

    Args:
        pred: Boolean or array predicate condition to evaluate.
        msg: Error format string.
        *fmt_args: Positional format arguments for ``msg``.
        **fmt_kwargs: Keyword format arguments for ``msg``.
    """
    is_valid = bool(pred)
    if not is_valid:
        formatted = msg.format(*fmt_args, **fmt_kwargs) if (fmt_args or fmt_kwargs) else str(msg)
        if _ACTIVE_ERROR_LOG:
            _ACTIVE_ERROR_LOG[-1] = _CHECKIFY_LOG_MONOID.combine(_ACTIVE_ERROR_LOG[-1], (formatted,))


__all__ = [
    "Error",
    "ErrorCategory",
    "JaxRuntimeError",
    "all_checks",
    "automatic_checks",
    "check",
    "checkify",
    "div_checks",
    "float_checks",
    "index_checks",
    "nan_checks",
    "user_checks",
]
