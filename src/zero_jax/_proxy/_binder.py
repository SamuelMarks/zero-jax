"""Tuple-preserving registered operation binder for ml-switcheroo-compiler v0.0.4."""

from __future__ import annotations

from ml_switcheroo_compiler.ops.base import OpDef, get_op
from ml_switcheroo_compiler.ops.dispatcher import is_eager_execution_active
from ml_switcheroo_compiler.ops.eager_evaluator import EagerEvaluator
from ml_switcheroo_compiler.tracing.state import global_tracing_state

from zero_jax._types import ShapeTuple, TensorOrScalar


class BoundRegisteredOp:
    """Callable wrapper over a compiler ``OpDef`` preserving multi-output tuples in eager execution."""

    def __init__(self, op_name: str) -> None:
        """Initialize ``BoundRegisteredOp`` for canonical compiler operation ``op_name``.

        Args:
            op_name: Canonical PascalCase operation name in the compiler registry.
        """
        self._op_name: str = op_name
        self._op_def: OpDef = get_op(op_name)()
        self.__name__: str = op_name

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
        inferred = self._op_def.infer_shape(*args, **kwargs)
        return tuple(int(d) for d in inferred if isinstance(d, int))

    def __call__(self, *args: TensorOrScalar, **kwargs: TensorOrScalar) -> TensorOrScalar:
        """Evaluate ``self._op_name`` eagerly (preserving multi-output tuples) or symbolically when tracing.

        Args:
            *args: Positional tensor or scalar operands.
            **kwargs: Keyword operation attributes.

        Returns:
            TensorOrScalar: Evaluated tensor, tuple of tensors, or symbolic proxy tensor.
        """
        if is_eager_execution_active() and not global_tracing_state.is_tracing:
            return EagerEvaluator.evaluate(self._op_name, *args, **kwargs)
        return self._op_def(*args, **kwargs)


def bind_op(op_name: str) -> BoundRegisteredOp:
    """Construct a tuple-preserving :class:`BoundRegisteredOp` for ``op_name``.

    Args:
        op_name: Canonical PascalCase operation name in ``ml_switcheroo_compiler``.

    Returns:
        BoundRegisteredOp: Bound callable wrapper.
    """
    return BoundRegisteredOp(op_name)


__all__ = [
    "BoundRegisteredOp",
    "bind_op",
]
