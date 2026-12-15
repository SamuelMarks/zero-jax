"""Tuple-preserving registered operation binder for ml-switcheroo-compiler v0.0.5."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import ParamSpec

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor, ensure_tensor
from ml_switcheroo_compiler.ops.base import OpDef, get_op
from ml_switcheroo_compiler.ops.dispatcher import is_eager_execution_active
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator
from ml_switcheroo_compiler.tracing.state import global_tracing_state

from zero_jax._types import DTypeSpec, NamedProtocol, PyTree, ShapeTuple, call_pytree_target

_OpP = ParamSpec("_OpP")


def _coerce_op_value(val: OpValue | DTypeSpec | PyTree) -> OpValue:
    """Normalize a ``zero-jax`` argument (such as ``NamedProtocol`` dtypes) into a compiler ``OpValue``.

    Args:
        val: Candidate positional or keyword operation argument.

    Returns:
        OpValue: Normalized compiler ``OpValue``.
    """
    if isinstance(val, NamedProtocol):
        return val.name
    if isinstance(val, (Tensor, int, float, bool, complex, str, bytes)) or val is None:
        return val
    if isinstance(val, tuple):
        return tuple(_coerce_op_value(x) for x in val)
    if isinstance(val, list):
        return [_coerce_op_value(x) for x in val]
    raw_op: OpValue = val if isinstance(val, type) else str(val)
    return raw_op


class BoundRegisteredOp:
    """Callable wrapper over a compiler ``OpDef`` returning a single ``Tensor``."""

    def __init__(self, op_name: str) -> None:
        """Initialize ``BoundRegisteredOp`` for canonical compiler operation ``op_name``.

        Args:
            op_name: Canonical PascalCase operation name in the compiler registry.
        """
        self._op_name: str = op_name
        self._op_def: OpDef | None = None
        self.__name__: str = op_name

    def _resolve_op_def(self) -> OpDef:
        """Lazily instantiate and cache the underlying compiler ``OpDef``.

        Returns:
            OpDef: Instantiated operation definition from the compiler registry.
        """
        if self._op_def is None:
            self._op_def = get_op(self._op_name)()
        return self._op_def

    @property
    def name(self) -> str:
        """Return the canonical PascalCase operation name.

        Returns:
            str: Canonical operation name.
        """
        return self._op_name

    def infer_shape(self, *args: ShapeTuple | int, **kwargs: ShapeTuple | int) -> ShapeTuple:
        """Delegate static shape inference to the underlying ``OpDef``.

        Args:
            *args: Positional operand shapes or integer parameters.
            **kwargs: Keyword operation parameters.

        Returns:
            ShapeTuple: Inferred output tensor shape tuple.
        """
        inferred = call_pytree_target(self._resolve_op_def().infer_shape, args, kwargs)
        if isinstance(inferred, Sequence) and not isinstance(inferred, (str, bytes)):
            return tuple(int(d) for d in inferred if isinstance(d, int))
        return ()

    def _eval_raw(self, *args: OpValue | DTypeSpec | PyTree, **kwargs: OpValue | DTypeSpec | PyTree) -> OpValue:
        """Dispatch ``self._op_name`` eagerly or symbolically returning the raw compiler result.

        Args:
            *args: Positional operation operands.
            **kwargs: Keyword operation attributes.

        Returns:
            OpValue: Raw evaluated tensor, tuple, or scalar.
        """
        norm_args = tuple(_coerce_op_value(a) for a in args)
        norm_kw = {k: _coerce_op_value(v) for k, v in kwargs.items()}
        if is_eager_execution_active() and not global_tracing_state.is_tracing:
            return EagerEvaluator.evaluate(self._op_name, *norm_args, **norm_kw)
        return self._resolve_op_def()(*norm_args, **norm_kw)

    def __call__(self, *args: OpValue | DTypeSpec | PyTree, **kwargs: OpValue | DTypeSpec | PyTree) -> Tensor:
        """Evaluate ``self._op_name`` eagerly or symbolically and return a single ``Tensor``.

        Args:
            *args: Positional tensor or scalar operands.
            **kwargs: Keyword operation attributes.

        Returns:
            Tensor: Evaluated or symbolic proxy ``Tensor``.
        """
        return ensure_tensor(self._eval_raw(*args, **kwargs))


class Tuple2BoundRegisteredOp:
    """Callable wrapper over a 2-output compiler ``OpDef`` returning ``tuple[Tensor, Tensor]``."""

    def __init__(self, op_name: str) -> None:
        """Initialize ``Tuple2BoundRegisteredOp`` for ``op_name``.

        Args:
            op_name: Canonical PascalCase operation name in the compiler registry.
        """
        self._base = BoundRegisteredOp(op_name)
        self.__name__: str = op_name

    def __call__(self, *args: OpValue | DTypeSpec | PyTree, **kwargs: OpValue | DTypeSpec | PyTree) -> tuple[Tensor, Tensor]:
        """Evaluate ``op_name`` and return a 2-tuple of ``Tensor``s.

        Args:
            *args: Positional operands.
            **kwargs: Keyword operation attributes.

        Returns:
            tuple[Tensor, Tensor]: Pair of evaluated or symbolic ``Tensor``s.
        """
        raw = self._base._eval_raw(*args, **kwargs)
        if isinstance(raw, (tuple, list)) and len(raw) >= 2:
            return ensure_tensor(raw[0]), ensure_tensor(raw[1])
        t = ensure_tensor(raw)
        return t, t


class Tuple3BoundRegisteredOp:
    """Callable wrapper over a 3-output compiler ``OpDef`` returning ``tuple[Tensor, Tensor, Tensor]``."""

    def __init__(self, op_name: str) -> None:
        """Initialize ``Tuple3BoundRegisteredOp`` for ``op_name``.

        Args:
            op_name: Canonical PascalCase operation name in the compiler registry.
        """
        self._base = BoundRegisteredOp(op_name)
        self.__name__: str = op_name

    def __call__(self, *args: OpValue | DTypeSpec | PyTree, **kwargs: OpValue | DTypeSpec | PyTree) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate ``op_name`` and return a 3-tuple of ``Tensor``s.

        Args:
            *args: Positional operands.
            **kwargs: Keyword operation attributes.

        Returns:
            tuple[Tensor, Tensor, Tensor]: Triple of evaluated or symbolic ``Tensor``s.
        """
        raw = self._base._eval_raw(*args, **kwargs)
        if isinstance(raw, (tuple, list)) and len(raw) >= 3:
            return ensure_tensor(raw[0]), ensure_tensor(raw[1]), ensure_tensor(raw[2])
        t = ensure_tensor(raw)
        return t, t, t


class VariadicTupleBoundRegisteredOp:
    """Callable wrapper over a variable-tuple compiler ``OpDef`` returning ``tuple[Tensor, ...]``."""

    def __init__(self, op_name: str) -> None:
        """Initialize ``VariadicTupleBoundRegisteredOp`` for ``op_name``.

        Args:
            op_name: Canonical PascalCase operation name in the compiler registry.
        """
        self._base = BoundRegisteredOp(op_name)
        self.__name__: str = op_name

    def __call__(self, *args: OpValue | DTypeSpec | PyTree, **kwargs: OpValue | DTypeSpec | PyTree) -> tuple[Tensor, ...]:
        """Evaluate ``op_name`` and return a variable-length tuple of ``Tensor``s.

        Args:
            *args: Positional operands.
            **kwargs: Keyword operation attributes.

        Returns:
            tuple[Tensor, ...]: Tuple of evaluated or symbolic ``Tensor``s.
        """
        raw = self._base._eval_raw(*args, **kwargs)
        if isinstance(raw, (tuple, list)):
            return tuple(ensure_tensor(item) for item in raw)
        return (ensure_tensor(raw),)


class RawBoundRegisteredOp:
    """Callable wrapper over a compiler ``OpDef`` preserving scalar, string, dtype, or tuple payloads."""

    def __init__(self, op_name: str) -> None:
        """Initialize ``RawBoundRegisteredOp`` for ``op_name``.

        Args:
            op_name: Canonical PascalCase operation name in the compiler registry.
        """
        self._base = BoundRegisteredOp(op_name)
        self.__name__: str = op_name

    def __call__(self, *args: OpValue | DTypeSpec | PyTree, **kwargs: OpValue | DTypeSpec | PyTree) -> OpValue:
        """Evaluate ``op_name`` and return its raw compiler result without wrapping into ``Tensor``.

        Args:
            *args: Positional operands.
            **kwargs: Keyword operation attributes.

        Returns:
            OpValue: Raw evaluated result.
        """
        return self._base._eval_raw(*args, **kwargs)


def bind_op(op_name: str) -> BoundRegisteredOp:
    """Construct a single-output :class:`BoundRegisteredOp` for ``op_name``.

    Args:
        op_name: Canonical PascalCase operation name in ``ml_switcheroo_compiler``.

    Returns:
        BoundRegisteredOp: Bound single-tensor callable wrapper.
    """
    return BoundRegisteredOp(op_name)


def bind_tuple2_op(op_name: str) -> Tuple2BoundRegisteredOp:
    """Construct a 2-output :class:`Tuple2BoundRegisteredOp` for ``op_name``.

    Args:
        op_name: Canonical PascalCase operation name in ``ml_switcheroo_compiler``.

    Returns:
        Tuple2BoundRegisteredOp: Bound 2-tensor callable wrapper.
    """
    return Tuple2BoundRegisteredOp(op_name)


def bind_tuple3_op(op_name: str) -> Tuple3BoundRegisteredOp:
    """Construct a 3-output :class:`Tuple3BoundRegisteredOp` for ``op_name``.

    Args:
        op_name: Canonical PascalCase operation name in ``ml_switcheroo_compiler``.

    Returns:
        Tuple3BoundRegisteredOp: Bound 3-tensor callable wrapper.
    """
    return Tuple3BoundRegisteredOp(op_name)


def bind_tuple_op(op_name: str) -> VariadicTupleBoundRegisteredOp:
    """Construct a variable-tuple :class:`VariadicTupleBoundRegisteredOp` for ``op_name``.

    Args:
        op_name: Canonical PascalCase operation name in ``ml_switcheroo_compiler``.

    Returns:
        VariadicTupleBoundRegisteredOp: Bound tuple callable wrapper.
    """
    return VariadicTupleBoundRegisteredOp(op_name)


def bind_raw_op(op_name: str) -> RawBoundRegisteredOp:
    """Construct a payload-preserving :class:`RawBoundRegisteredOp` for ``op_name``.

    Args:
        op_name: Canonical PascalCase operation name in ``ml_switcheroo_compiler``.

    Returns:
        RawBoundRegisteredOp: Bound raw callable wrapper.
    """
    return RawBoundRegisteredOp(op_name)


def wrap_single_op_fn(fn: Callable[_OpP, OpValue | Tensor | tuple[Tensor, ...]]) -> Callable[_OpP, Tensor]:
    """Wrap a compiler op function so its return annotation and runtime output are guaranteed ``Tensor``.

    Args:
        fn: Underlying ``ml_switcheroo_compiler.ops`` function.

    Returns:
        Callable[_OpP, Tensor]: Wrapped function with identical parameters returning ``Tensor``.
    """

    @functools.wraps(fn)
    def _wrapped(*args: _OpP.args, **kwargs: _OpP.kwargs) -> Tensor:
        """Invoke ``fn`` and coerce its result into a single ``Tensor``.

        Args:
            *args: Positional arguments forwarded to ``fn``.
            **kwargs: Keyword arguments forwarded to ``fn``.

        Returns:
            Tensor: Resulting compiler ``Tensor``.
        """
        return ensure_tensor(fn(*args, **kwargs))

    return _wrapped


def wrap_tuple2_op_fn(fn: Callable[_OpP, OpValue | tuple[Tensor, Tensor]]) -> Callable[_OpP, tuple[Tensor, Tensor]]:
    """Wrap a 2-output compiler op function so its return type is ``tuple[Tensor, Tensor]``.

    Args:
        fn: Underlying ``ml_switcheroo_compiler.ops`` function.

    Returns:
        Callable[_OpP, tuple[Tensor, Tensor]]: Wrapped function returning a 2-tuple of ``Tensor``s.
    """

    @functools.wraps(fn)
    def _wrapped(*args: _OpP.args, **kwargs: _OpP.kwargs) -> tuple[Tensor, Tensor]:
        """Invoke ``fn`` and coerce its output to a 2-tuple of ``Tensor``s.

        Args:
            *args: Positional arguments forwarded to ``fn``.
            **kwargs: Keyword arguments forwarded to ``fn``.

        Returns:
            tuple[Tensor, Tensor]: Pair of resulting compiler ``Tensor``s.
        """
        raw = fn(*args, **kwargs)
        if isinstance(raw, (tuple, list)) and len(raw) >= 2:
            return ensure_tensor(raw[0]), ensure_tensor(raw[1])
        t = ensure_tensor(raw)
        return t, t

    return _wrapped


def wrap_tuple_op_fn(fn: Callable[_OpP, OpValue | tuple[Tensor, ...]]) -> Callable[_OpP, tuple[Tensor, ...]]:
    """Wrap a multi-output compiler op function so its return type is ``tuple[Tensor, ...]``.

    Args:
        fn: Underlying ``ml_switcheroo_compiler.ops`` function.

    Returns:
        Callable[_OpP, tuple[Tensor, ...]]: Wrapped function returning ``tuple[Tensor, ...]``.
    """

    @functools.wraps(fn)
    def _wrapped(*args: _OpP.args, **kwargs: _OpP.kwargs) -> tuple[Tensor, ...]:
        """Invoke ``fn`` and coerce its output into ``tuple[Tensor, ...]``.

        Args:
            *args: Positional arguments forwarded to ``fn``.
            **kwargs: Keyword arguments forwarded to ``fn``.

        Returns:
            tuple[Tensor, ...]: Tuple of resulting compiler ``Tensor``s.
        """
        raw = fn(*args, **kwargs)
        if isinstance(raw, (tuple, list)):
            return tuple(ensure_tensor(item) for item in raw)
        return (ensure_tensor(raw),)

    return _wrapped


__all__ = [
    "BoundRegisteredOp",
    "RawBoundRegisteredOp",
    "Tuple2BoundRegisteredOp",
    "Tuple3BoundRegisteredOp",
    "VariadicTupleBoundRegisteredOp",
    "_coerce_op_value",
    "bind_op",
    "bind_raw_op",
    "bind_tuple2_op",
    "bind_tuple3_op",
    "bind_tuple_op",
    "wrap_single_op_fn",
    "wrap_tuple2_op_fn",
    "wrap_tuple_op_fn",
]
