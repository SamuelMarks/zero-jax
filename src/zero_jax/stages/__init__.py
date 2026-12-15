"""Frontend API routing for jax.stages backed by immutable FrozenLogicalGraph witnesses."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

from ml_switcheroo_ir import FrozenLogicalGraph, FullyVerifiedPhase, ProvenGraph

from zero_jax._algebra.pipeline import estimate_frozen_graph_cost, render_frozen_graph_ir
from zero_jax._types import (
    ConfigValue,
    DTypeSpec,
    P,
    PyTree,
    ShapeTuple,
    SymbolicShapeTuple,
    VariadicCallable,
    as_variadic_callable,
    invoke_pytree_callable,
)
from zero_jax.sharding import Sharding

_StageR = TypeVar("_StageR", bound=PyTree)


class ArgInfo:
    """Information about a traced or lowered function argument."""

    def __init__(
        self,
        aval: ConfigValue = None,
        donated: bool = False,
        shape: SymbolicShapeTuple | ShapeTuple = (),
        dtype: DTypeSpec = "float32",
    ) -> None:
        """Initialize ``ArgInfo``.

        Args:
            aval: Abstract value descriptor.
            donated: Whether the buffer is donated.
            shape: Shape tuple of the argument.
            dtype: Data type of the argument.
        """
        self._aval = aval
        self.donated = donated
        self.shape = shape
        self.dtype = dtype


class OutInfo:
    """Information about a traced or lowered function output."""

    def __init__(
        self,
        shape: SymbolicShapeTuple | ShapeTuple = (),
        dtype: DTypeSpec = "float32",
        sharding: Sharding | None = None,
    ) -> None:
        """Initialize ``OutInfo``.

        Args:
            shape: Output tensor shape tuple.
            dtype: Output tensor dtype.
            sharding: Optional output sharding specification.
        """
        self.shape = shape
        self.dtype = dtype
        self.sharding = sharding


class CompilerOptions(dict[str, ConfigValue]):
    """Dictionary of compiler options passed during lowering and compilation."""

    def __init__(
        self,
        *args: dict[str, ConfigValue],
        **kwargs: ConfigValue,
    ) -> None:
        """Initialize ``CompilerOptions``.

        Args:
            *args: Optional initial mapping positional argument.
            **kwargs: Compiler option key-value pairs.
        """
        super().__init__(*args, **kwargs)


class Compiled:
    """Compiled representation of a function specialized to argument types and shapes."""

    def __init__(
        self,
        fun: Callable[P, PyTree] | None = None,
        args_info: tuple[ArgInfo, ...] = (),
        out_info: OutInfo | None = None,
        text: str = "HloModule compiled_module",
        frozen_graph: FrozenLogicalGraph | None = None,
        proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None,
    ) -> None:
        """Initialize ``Compiled``.

        Args:
            fun: Executable callable.
            args_info: Tuple of ``ArgInfo`` metadata.
            out_info: Output ``OutInfo`` metadata.
            text: Textual representation of the compiled program.
            frozen_graph: Optional verified immutable IR graph snapshot.
            proven_graph: Optional Phase-4 ``ProvenGraph[FullyVerifiedPhase]`` witness.
        """
        self._fun: VariadicCallable[PyTree] | None = as_variadic_callable(fun) if fun is not None else None
        self.args_info = args_info
        self.out_info = out_info if out_info is not None else OutInfo()
        self._text = text
        self._frozen_graph = frozen_graph
        self.proven_graph = proven_graph

    def as_text(self) -> str:
        """Return human-readable text of the compiled executable.

        Returns:
            str: Textual representation.
        """
        if self._frozen_graph is not None:
            return render_frozen_graph_ir(self._frozen_graph, dialect="hlo")
        return self._text

    def cost_analysis(self) -> dict[str, float]:
        """Return estimated FLOP and memory cost metrics.

        Returns:
            dict[str, float]: Cost analysis dictionary.
        """
        if self._frozen_graph is not None:
            return estimate_frozen_graph_cost(self._frozen_graph)
        return {"flops": 0.0, "bytes accessed": 0.0}

    def memory_analysis(self) -> dict[str, int]:
        """Return estimated memory usage metrics in bytes.

        Returns:
            dict[str, int]: Memory usage dictionary.
        """
        if self._frozen_graph is not None:
            cost = estimate_frozen_graph_cost(self._frozen_graph)
            total_bytes = int(cost["bytes accessed"])
            return {"temp_size_in_bytes": total_bytes, "output_size_in_bytes": total_bytes}
        return {"temp_size_in_bytes": 0, "output_size_in_bytes": 0}

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> PyTree:
        """Execute the compiled function.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            PyTree: Execution result.
        """
        if self._fun is not None:
            return self._fun(*args, **kwargs)
        return None


class TypedCompiled(Compiled, Generic[P, _StageR]):
    """Parametrically typed :class:`Compiled` executable preserving ``Callable[P, _StageR]``."""

    def __init__(
        self,
        fun: Callable[P, _StageR],
        args_info: tuple[ArgInfo, ...] = (),
        out_info: OutInfo | None = None,
        text: str = "HloModule compiled_module",
        frozen_graph: FrozenLogicalGraph | None = None,
        proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None,
    ) -> None:
        """Initialize ``TypedCompiled``.

        Args:
            fun: Strictly typed executable callable.
            args_info: Tuple of ``ArgInfo`` metadata.
            out_info: Output ``OutInfo`` metadata.
            text: Textual representation of the compiled program.
            frozen_graph: Optional verified immutable IR graph snapshot.
            proven_graph: Optional Phase-4 ``ProvenGraph[FullyVerifiedPhase]`` witness.
        """
        super().__init__(
            fun=None,
            args_info=args_info,
            out_info=out_info,
            text=text,
            frozen_graph=frozen_graph,
            proven_graph=proven_graph,
        )
        self._typed_fun: Callable[P, _StageR] = fun

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> _StageR:
        """Execute the compiled function preserving return type ``_StageR``.

        Args:
            *args: Positional PyTree arguments.
            **kwargs: Keyword PyTree arguments.

        Returns:
            _StageR: Evaluated result.
        """
        return invoke_pytree_callable(self._typed_fun, args, kwargs)


class Lowered:
    """Lowering of a traced function prior to backend compilation."""

    def __init__(
        self,
        fun: Callable[P, PyTree] | None = None,
        args_info: tuple[ArgInfo, ...] = (),
        out_info: OutInfo | None = None,
        ir_text: str = "module @jit_lowered {}",
        frozen_graph: FrozenLogicalGraph | None = None,
        proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None,
    ) -> None:
        """Initialize ``Lowered``.

        Args:
            fun: Underlying callable.
            args_info: Argument info descriptors.
            out_info: Output info descriptor.
            ir_text: Lowered StableHLO/IR text representation.
            frozen_graph: Optional verified immutable IR graph snapshot.
            proven_graph: Optional Phase-4 ``ProvenGraph[FullyVerifiedPhase]`` witness.
        """
        self._raw_fun: VariadicCallable[PyTree] | None = as_variadic_callable(fun) if fun is not None else None
        self.args_info = args_info
        self.out_info = out_info if out_info is not None else OutInfo()
        self._ir_text = ir_text
        self._frozen_graph = frozen_graph
        self.proven_graph = proven_graph

    def as_text(self, dialect: str | None = None) -> str:
        """Return textual IR representation of the lowered computation.

        Args:
            dialect: Optional IR dialect name.

        Returns:
            str: Textual IR string.
        """
        if self._frozen_graph is not None:
            return render_frozen_graph_ir(self._frozen_graph, dialect=dialect or "stablehlo")
        return self._ir_text

    def compile(self, compiler_options: CompilerOptions | None = None) -> Compiled:
        """Compile this lowered computation into a :class:`Compiled` executable.

        Args:
            compiler_options: Optional compiler flags.

        Returns:
            Compiled: Compiled executable stage.
        """
        _ = compiler_options
        return Compiled(
            fun=self._raw_fun,
            args_info=self.args_info,
            out_info=self.out_info,
            text=self.as_text(),
            frozen_graph=self._frozen_graph,
            proven_graph=self.proven_graph,
        )

    def cost_analysis(self) -> dict[str, float]:
        """Return pre-compilation cost analysis estimates.

        Returns:
            dict[str, float]: Cost metrics.
        """
        if self._frozen_graph is not None:
            return estimate_frozen_graph_cost(self._frozen_graph)
        return {"flops": 0.0}


class TypedLowered(Lowered, Generic[P, _StageR]):
    """Parametrically typed :class:`Lowered` stage preserving ``Callable[P, _StageR]``."""

    def __init__(
        self,
        fun: Callable[P, _StageR],
        args_info: tuple[ArgInfo, ...] = (),
        out_info: OutInfo | None = None,
        ir_text: str = "module @jit_lowered {}",
        frozen_graph: FrozenLogicalGraph | None = None,
        proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None,
    ) -> None:
        """Initialize ``TypedLowered``.

        Args:
            fun: Strictly typed callable.
            args_info: Argument info descriptors.
            out_info: Output info descriptor.
            ir_text: Lowered IR text representation.
            frozen_graph: Optional verified immutable IR graph snapshot.
            proven_graph: Optional Phase-4 ``ProvenGraph[FullyVerifiedPhase]`` witness.
        """
        super().__init__(
            fun=None,
            args_info=args_info,
            out_info=out_info,
            ir_text=ir_text,
            frozen_graph=frozen_graph,
            proven_graph=proven_graph,
        )
        self._typed_fun: Callable[P, _StageR] = fun

    def compile(self, compiler_options: CompilerOptions | None = None) -> TypedCompiled[P, _StageR]:
        """Compile this lowered computation into a :class:`TypedCompiled` executable.

        Args:
            compiler_options: Optional compiler flags.

        Returns:
            TypedCompiled[P, _StageR]: Typed compiled executable stage.
        """
        _ = compiler_options
        return TypedCompiled(
            fun=self._typed_fun,
            args_info=self.args_info,
            out_info=self.out_info,
            text=self.as_text(),
            frozen_graph=self._frozen_graph,
            proven_graph=self.proven_graph,
        )


class Traced:
    """Traced representation of a function specialized to abstract argument shapes."""

    def __init__(
        self,
        fun: Callable[P, PyTree] | None = None,
        args_info: tuple[ArgInfo, ...] = (),
        out_info: OutInfo | None = None,
        frozen_graph: FrozenLogicalGraph | None = None,
        proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None,
    ) -> None:
        """Initialize ``Traced``.

        Args:
            fun: Traced callable.
            args_info: Argument metadata tuple.
            out_info: Output metadata descriptor.
            frozen_graph: Optional verified immutable IR graph snapshot.
            proven_graph: Optional Phase-4 ``ProvenGraph[FullyVerifiedPhase]`` witness.
        """
        self._raw_fun: VariadicCallable[PyTree] | None = as_variadic_callable(fun) if fun is not None else None
        self.args_info = args_info
        self.out_info = out_info if out_info is not None else OutInfo()
        self._frozen_graph = frozen_graph
        self.proven_graph = proven_graph

    def lower(self, *, lowering_platforms: tuple[str, ...] | None = None) -> Lowered:
        """Lower the traced representation to IR.

        Args:
            lowering_platforms: Optional target platform names.

        Returns:
            Lowered: The lowered stage object.
        """
        _ = lowering_platforms
        return Lowered(
            fun=self._raw_fun,
            args_info=self.args_info,
            out_info=self.out_info,
            frozen_graph=self._frozen_graph,
            proven_graph=self.proven_graph,
        )


class TypedTraced(Traced, Generic[P, _StageR]):
    """Parametrically typed :class:`Traced` stage preserving ``Callable[P, _StageR]``."""

    def __init__(
        self,
        fun: Callable[P, _StageR],
        args_info: tuple[ArgInfo, ...] = (),
        out_info: OutInfo | None = None,
        frozen_graph: FrozenLogicalGraph | None = None,
        proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None,
    ) -> None:
        """Initialize ``TypedTraced``.

        Args:
            fun: Strictly typed callable.
            args_info: Argument metadata tuple.
            out_info: Output metadata descriptor.
            frozen_graph: Optional verified immutable IR graph snapshot.
            proven_graph: Optional Phase-4 ``ProvenGraph[FullyVerifiedPhase]`` witness.
        """
        super().__init__(
            fun=None,
            args_info=args_info,
            out_info=out_info,
            frozen_graph=frozen_graph,
            proven_graph=proven_graph,
        )
        self._typed_fun: Callable[P, _StageR] = fun

    def lower(self, *, lowering_platforms: tuple[str, ...] | None = None) -> TypedLowered[P, _StageR]:
        """Lower the traced representation into a :class:`TypedLowered` stage.

        Args:
            lowering_platforms: Optional target platform names.

        Returns:
            TypedLowered[P, _StageR]: Typed lowered stage.
        """
        _ = lowering_platforms
        return TypedLowered(
            fun=self._typed_fun,
            args_info=self.args_info,
            out_info=self.out_info,
            frozen_graph=self._frozen_graph,
            proven_graph=self.proven_graph,
        )


class Wrapped:
    """A function wrapped by a transformation (such as ``jit``) ready to be traced, lowered, and compiled."""

    def __init__(
        self,
        fun: Callable[P, PyTree] | None = None,
    ) -> None:
        """Initialize ``Wrapped``.

        Args:
            fun: The wrapped Python callable.
        """
        self._raw_fun: VariadicCallable[PyTree] | None = as_variadic_callable(fun) if fun is not None else None

    def trace(self, *args: PyTree, **kwargs: PyTree) -> Traced:
        """Trace the wrapped function for the given sample arguments.

        Args:
            *args: Sample positional arguments.
            **kwargs: Sample keyword arguments.

        Returns:
            Traced: Traced stage representation.
        """
        _ = (args, kwargs)
        return Traced(fun=self._raw_fun)

    def lower(self, *args: PyTree, **kwargs: PyTree) -> Lowered:
        """Trace and lower the wrapped function for the given sample arguments.

        Args:
            *args: Sample positional arguments.
            **kwargs: Sample keyword arguments.

        Returns:
            Lowered: Lowered stage representation.
        """
        return self.trace(*args, **kwargs).lower()

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> PyTree:
        """Invoke the wrapped callable directly.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            PyTree: Function output.
        """
        if self._raw_fun is not None:
            return self._raw_fun(*args, **kwargs)
        return None


__all__ = [
    "ArgInfo",
    "Compiled",
    "CompilerOptions",
    "Lowered",
    "OutInfo",
    "Traced",
    "TypedCompiled",
    "TypedLowered",
    "TypedTraced",
    "Wrapped",
]
