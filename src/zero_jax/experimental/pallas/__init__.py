"""Frontend API routing for jax.experimental.pallas."""

from __future__ import annotations

import contextlib
import typing
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TypeVar

from zero_jax._types import (
    ArrayLikeSpec,
    ArrayProtocol,
    ComparableProtocol,
    ConfigValue,
    DTypeSpec,
    P,
    PyTree,
    R,
    T,
    VariadicCallable,
    call_pytree_target,
    invoke_pytree_callable,
)
from zero_jax.numpy._ndarray import ndarray

_StateT = TypeVar("_StateT", bound=PyTree)


class RefUnion:
    """Sequence of reference trees allowed to alias and reuse the same Pallas scratch memory."""

    def __init__(self, *refs: PyTree, memory_space: ConfigValue = None) -> None:
        """Initialize ``RefUnion``.

        Args:
            *refs: Trees of memory references with disjoint lifetimes sharing underlying storage.
            memory_space: Optional target memory space identifier.
        """
        self.refs: tuple[PyTree, ...] = refs
        self.memory_space: ConfigValue = memory_space


class RevisitMode:
    """Enumeration of Pallas buffer revisit modes."""

    def __init__(
        self,
        IMMEDIATE: str = "immediate",
        ANY: str = "any",
        *args: ConfigValue,
        **kwds: ConfigValue,
    ) -> None:
        """Initialize ``RevisitMode``.

        Args:
            IMMEDIATE: Immediate revisit mode string.
            ANY: Any revisit mode string.
            *args: Additional positional arguments.
            **kwds: Additional keyword arguments.
        """
        self.IMMEDIATE = IMMEDIATE
        self.ANY = ANY
        self.args = args
        self.kwds = kwds


class Buffered:
    """Pipeline buffering configuration for Pallas block specs."""

    def __init__(
        self,
        buffer_count: int | tuple[int, int] = 2,
        use_lookahead: bool = False,
        revisit: RevisitMode | None = None,
        prefetched_count: int = 0,
    ) -> None:
        """Initialize ``Buffered``.

        Args:
            buffer_count: Number of buffers or ``(input, output)`` buffer counts.
            use_lookahead: Whether to enable pipeline lookahead.
            revisit: Optional revisit mode policy.
            prefetched_count: Number of prefetched pipeline stages.
        """
        self.buffer_count = buffer_count
        self.use_lookahead = use_lookahead
        self.revisit = revisit
        self.prefetched_count = prefetched_count


class BlockSpec:
    """Specification of how an array is tiled and mapped into Pallas kernel memory."""

    def __init__(
        self,
        block_shape: Sequence[int | None] | None = None,
        index_map: Callable[P, R] | None = None,
        *,
        memory_space: ConfigValue = None,
        pipeline_mode: Buffered | None = None,
    ) -> None:
        """Initialize ``BlockSpec``.

        Args:
            block_shape: Per-dimension block shape tuple.
            index_map: Callable mapping grid indices to block indices.
            memory_space: Optional target memory space.
            pipeline_mode: Optional :class:`Buffered` pipeline configuration.
        """
        self.block_shape = tuple(block_shape) if block_shape is not None else None
        self.index_map: ComparableProtocol | None = index_map
        self.memory_space = memory_space
        self.pipeline_mode = pipeline_mode


class Blocked:
    """Block dimension specification for standard tiled indexing."""

    def __init__(self, block_size: int = 1) -> None:
        """Initialize ``Blocked``.

        Args:
            block_size: Size of the block along this dimension.
        """
        self.block_size = block_size


class BoundedSlice:
    """Block dimension specification for dynamically bounded slices."""

    def __init__(self, block_size: int = 1) -> None:
        """Initialize ``BoundedSlice``.

        Args:
            block_size: Maximum size of the slice along this dimension.
        """
        self.block_size = block_size


class CompilerParams:
    """Backend-specific Pallas compiler parameters."""

    def __init__(self, *args: ConfigValue, **kwargs: ConfigValue) -> None:
        """Initialize ``CompilerParams``.

        Args:
            *args: Positional compiler parameters.
            **kwargs: Keyword compiler parameters.
        """
        self.args = args
        self.kwargs = kwargs


class CostEstimate:
    """Performance cost estimate for a Pallas kernel."""

    def __init__(
        self,
        flops: int = 0,
        transcendentals: int = 0,
        bytes_accessed: int = 0,
        remote_bytes_transferred: int = 0,
    ) -> None:
        """Initialize ``CostEstimate``.

        Args:
            flops: Estimated floating-point operations.
            transcendentals: Estimated transcendental operations.
            bytes_accessed: Estimated local memory bytes accessed.
            remote_bytes_transferred: Estimated remote bytes transferred.
        """
        self.flops = flops
        self.transcendentals = transcendentals
        self.bytes_accessed = bytes_accessed
        self.remote_bytes_transferred = remote_bytes_transferred


class Element:
    """Element-level block dimension indexing specification."""

    def __init__(self, block_size: int = 1, padding: tuple[int, int] = (0, 0)) -> None:
        """Initialize ``Element``.

        Args:
            block_size: Element block size.
            padding: Low and high padding tuple.
        """
        self.block_size = block_size
        self.padding = padding


class GridSpec:
    """Specification of a Pallas execution grid and input/output block specs."""

    def __init__(
        self,
        grid: Sequence[int] = (),
        in_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
        out_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
        scratch_shapes: Sequence[ConfigValue] = (),
    ) -> None:
        """Initialize ``GridSpec``.

        Args:
            grid: Tuple of grid dimension bounds.
            in_specs: Input :class:`BlockSpec` tree.
            out_specs: Output :class:`BlockSpec` tree.
            scratch_shapes: Scratch memory shape specifications.
        """
        self.grid = tuple(grid)
        self.in_specs = in_specs
        self.out_specs = out_specs
        self.scratch_shapes = tuple(scratch_shapes)


class Indirect:
    """Indirect gather/scatter block dimension specification."""

    def __init__(self, block_size: int = 1) -> None:
        """Initialize ``Indirect``.

        Args:
            block_size: Number of indirectly indexed elements.
        """
        self.block_size = block_size


class MemoryRef:
    """Reference descriptor for a buffer in a specific Pallas memory space."""

    def __init__(self, inner_aval: ConfigValue = None, memory_space: ConfigValue = None) -> None:
        """Initialize ``MemoryRef``.

        Args:
            inner_aval: Underlying abstract value.
            memory_space: Target memory space identifier.
        """
        self.inner_aval = inner_aval
        self.memory_space = memory_space


class MemorySpace:
    """Enumeration of logical Pallas memory spaces."""

    def __init__(
        self,
        ANY: str = "any",
        DEFAULT: str = "default",
        ERROR: str = "error",
        INDEX: str = "index",
        KEY: str = "key",
        *args: ConfigValue,
        **kwds: ConfigValue,
    ) -> None:
        """Initialize ``MemorySpace``.

        Args:
            ANY: Any memory space identifier.
            DEFAULT: Default memory space identifier.
            ERROR: Error buffer memory space identifier.
            INDEX: Index memory space identifier.
            KEY: PRNG key memory space identifier.
            *args: Additional positional arguments.
            **kwds: Additional keyword arguments.
        """
        self.ANY = ANY
        self.DEFAULT = DEFAULT
        self.ERROR = ERROR
        self.INDEX = INDEX
        self.KEY = KEY
        self.args = args
        self.kwds = kwds


class Slice:
    """Explicit slice descriptor with start, size, and stride."""

    def __init__(self, start: ArrayLikeSpec, size: ArrayLikeSpec, stride: int = 1) -> None:
        """Initialize ``Slice``.

        Args:
            start: Starting index of the slice.
            size: Number of elements in the slice.
            stride: Step size between elements.
        """
        self.start = start
        self.size = size
        self.stride = stride


class Squeezed:
    """Marker indicating a unit block dimension that is squeezed in the kernel ref."""

    def __init__(self) -> None:
        """Initialize ``Squeezed``."""


class semaphore:
    """Pallas hardware synchronization semaphore type."""

    def __init__(self, *args: ConfigValue, **kwargs: ConfigValue) -> None:
        """Initialize ``semaphore``.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.
        """
        self.args = args
        self.kwargs = kwargs
        self.value = 0


def ANY(values: ArrayLikeSpec = None) -> ArrayLikeSpec:
    """Specify that a buffer may reside in any memory space.

    Args:
        values: Input value or shape descriptor.

    Returns:
        ArrayLikeSpec: The input ``values`` annotated for any memory space.
    """
    return values


def align_to(a: int, alignment: int) -> int:
    """Round integer ``a`` up to the nearest multiple of ``alignment``.

    Args:
        a: Value to align.
        alignment: Alignment boundary (must be positive).

    Returns:
        int: Aligned integer value.
    """
    return ((a + alignment - 1) // alignment) * alignment


def broadcast_to(a: ArrayLikeSpec, shape: tuple[int, ...]) -> ndarray:
    """Broadcast ``a`` to the target ``shape``.

    Args:
        a: Input array.
        shape: Target shape tuple.

    Returns:
        ndarray: Broadcast array.
    """
    from zero_jax.numpy import broadcast_to as jnp_broadcast_to

    return jnp_broadcast_to(a, shape)


def cdiv(a: int, b: int) -> int:
    """Compute ceiling integer division ``ceil(a / b)``.

    Args:
        a: Dividend.
        b: Divisor.

    Returns:
        int: Ceiling quotient.
    """
    return (a + b - 1) // b


def debug_check(condition: bool, message: str = "") -> None:
    """Assert ``condition`` at runtime inside a Pallas kernel when debug checks are enabled.

    Args:
        condition: Boolean condition to verify.
        message: Error message if ``condition`` is False.

    Raises:
        AssertionError: If ``condition`` evaluates to False.
    """
    if not condition:
        raise AssertionError(message)


def debug_print(fmt: str, *args: ArrayLikeSpec) -> None:
    """Print formatted debug values from a Pallas kernel.

    Args:
        fmt: Format string.
        *args: Values to format.
    """
    _ = (fmt, args)


def delay(nanos: ArrayLikeSpec) -> None:
    """Delay kernel execution for ``nanos`` nanoseconds.

    Args:
        nanos: Number of nanoseconds to delay.
    """
    _ = nanos


def dslice(
    start: ArrayLikeSpec,
    size: ArrayLikeSpec = None,
    stride: int | None = None,
) -> Slice:
    """Construct a dynamic :class:`Slice` descriptor.

    Args:
        start: Slice start index (or size when ``size`` is omitted).
        size: Optional slice size.
        stride: Optional slice stride.

    Returns:
        Slice: Dynamic slice descriptor.
    """
    eff_stride = 1 if stride is None else stride
    if size is None:
        return Slice(0, start, eff_stride)
    return Slice(start, size, eff_stride)


ds = dslice


def empty(
    shape: int | Sequence[int],
    dtype: DTypeSpec = "float32",
    *,
    out_sharding: ConfigValue = None,
) -> ndarray:
    """Return an uninitialized array of ``shape`` and ``dtype``.

    Args:
        shape: Output array shape.
        dtype: Output array dtype.
        out_sharding: Optional output sharding specification.

    Returns:
        ndarray: Allocated zero-initialized array.
    """
    _ = out_sharding
    from zero_jax.numpy import empty as jnp_empty

    return jnp_empty(shape, dtype=dtype)


def empty_like(x: ArrayLikeSpec) -> ndarray:
    """Return an uninitialized array with the same shape and dtype as ``x``.

    Args:
        x: Prototype array.

    Returns:
        ndarray: Allocated array matching ``x``.
    """
    from zero_jax.numpy import empty_like as jnp_empty_like

    return jnp_empty_like(x)


def empty_ref_like(x: ArrayLikeSpec) -> ndarray:
    """Return an uninitialized memory reference matching ``x``.

    Args:
        x: Prototype array or descriptor.

    Returns:
        ndarray: Allocated buffer matching ``x``.
    """
    return empty_like(x)


@contextlib.contextmanager
def enable_debug_checks(new_val: bool = True) -> Iterator[bool]:
    """Context manager enabling runtime Pallas debug checks.

    Args:
        new_val: Whether debug checks are enabled.

    Yields:
        bool: Active debug check state.
    """
    yield new_val


@contextlib.contextmanager
def enable_poison_buffers(new_val: bool = True) -> Iterator[bool]:
    """Context manager enabling NaN/poison initialization for scratch buffers.

    Args:
        new_val: Whether poison buffers are enabled.

    Yields:
        bool: Active poison buffer state.
    """
    yield new_val


def estimate_cost(
    fun: Callable[P, R],
    *args: PyTree,
    **kwargs: PyTree,
) -> CostEstimate:
    """Estimate the FLOPs, transcendentals, and memory traffic of ``fun``.

    Args:
        fun: Callable to analyze.
        *args: Sample positional arguments.
        **kwargs: Sample keyword arguments.

    Returns:
        CostEstimate: Estimated kernel cost metrics.
    """
    _ = (fun, args, kwargs)
    return CostEstimate()


def get_global(what: ConfigValue) -> ConfigValue:
    """Allocate or retrieve a global Pallas scratch resource.

    Args:
        what: Scratch shape or semaphore descriptor.

    Returns:
        ConfigValue: Global resource handle.
    """
    return what


@typing.overload
def kernel(
    body: None = None,
    out_type: ConfigValue = (),
    *,
    mesh: ConfigValue = None,
    scratch_types: Sequence[ConfigValue] = (),
    compiler_params: CompilerParams | None = None,
    interpret: bool = False,
    cost_estimate: CostEstimate | None = None,
    debug: bool = False,
    name: str | None = None,
    metadata: dict[str, str] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Overload for parameterized :func:`kernel` decorator usage.

    Args:
        body: ``None`` when used with keyword arguments.
        out_type: Output shape/dtype specification.
        mesh: Target Pallas mesh or sequence of meshes.
        scratch_types: Scratch buffer type specifications.
        compiler_params: Optional backend compiler parameters.
        interpret: Whether to execute in CPU interpret mode.
        cost_estimate: Optional cost estimate metadata.
        debug: Whether to print debug IR.
        name: Optional kernel name.
        metadata: Optional key-value metadata dictionary.

    Returns:
        Callable[[Callable[P, R]], Callable[P, R]]: Decorator preserving the kernel callable type.
    """


@typing.overload
def kernel(
    body: Callable[P, R],
    out_type: ConfigValue = (),
    *,
    mesh: ConfigValue = None,
    scratch_types: Sequence[ConfigValue] = (),
    compiler_params: CompilerParams | None = None,
    interpret: bool = False,
    cost_estimate: CostEstimate | None = None,
    debug: bool = False,
    name: str | None = None,
    metadata: dict[str, str] | None = None,
) -> Callable[P, R]:
    """Overload for direct :func:`kernel` wrapping of ``body``.

    Args:
        body: Kernel body function.
        out_type: Output shape/dtype specification.
        mesh: Target Pallas mesh or sequence of meshes.
        scratch_types: Scratch buffer type specifications.
        compiler_params: Optional backend compiler parameters.
        interpret: Whether to execute in CPU interpret mode.
        cost_estimate: Optional cost estimate metadata.
        debug: Whether to print debug IR.
        name: Optional kernel name.
        metadata: Optional key-value metadata dictionary.

    Returns:
        Callable[P, R]: Wrapped kernel callable.
    """


def kernel(
    body: Callable[P, R] | None = None,
    out_type: ConfigValue = (),
    *,
    mesh: ConfigValue = None,
    scratch_types: Sequence[ConfigValue] = (),
    compiler_params: CompilerParams | None = None,
    interpret: bool = False,
    cost_estimate: CostEstimate | None = None,
    debug: bool = False,
    name: str | None = None,
    metadata: dict[str, str] | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate or wrap a Pallas kernel body for execution over a hardware mesh.

    Args:
        body: Kernel body function.
        out_type: Output shape/dtype specification.
        mesh: Target Pallas mesh or sequence of meshes.
        scratch_types: Scratch buffer type specifications.
        compiler_params: Optional backend compiler parameters.
        interpret: Whether to execute in CPU interpret mode.
        cost_estimate: Optional cost estimate metadata.
        debug: Whether to print debug IR.
        name: Optional kernel name.
        metadata: Optional key-value metadata dictionary.

    Returns:
        Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]: Wrapped kernel callable.
    """
    _ = (out_type, mesh, scratch_types, compiler_params, interpret, cost_estimate, debug, name, metadata)
    if body is None:

        def _decorator(fn: Callable[P, R]) -> Callable[P, R]:
            """Wrap ``fn`` as a Pallas kernel.

            Args:
                fn: Kernel function.

            Returns:
                Callable[P, R]: Wrapped function.
            """
            return fn

        return _decorator
    return body


def loop(
    lower: int,
    upper: int,
    *,
    step: int = 1,
    init_carry: PyTree = None,
    unroll: int | bool | None = None,
) -> Callable[[Callable[P, R]], PyTree]:
    """Return a decorator executing a loop body from ``lower`` to ``upper``.

    Args:
        lower: Loop lower bound (inclusive).
        upper: Loop upper bound (exclusive).
        step: Loop step increment.
        init_carry: Optional initial loop carry value.
        unroll: Optional loop unroll factor.

    Returns:
        Callable[[Callable[P, R]], PyTree]: Decorator executing the loop.
    """
    _ = unroll

    def _runner(body: Callable[P, R]) -> PyTree:
        """Run ``body`` across the loop range.

        Args:
            body: Loop body function taking ``(idx,)`` or ``(idx, carry)``.

        Returns:
            PyTree: Final carry value or ``None``.
        """
        carry: PyTree = init_carry
        for i in range(int(lower), int(upper), int(step)):
            carry = call_pytree_target(body, (i,)) if init_carry is None else call_pytree_target(body, (i, carry))
        return carry

    return _runner


def lower_as_mlir(
    f: Callable[P, R],
    *args: PyTree,
    dynamic_shapes: bool = False,
    device: ConfigValue = None,
    static_argnames: Sequence[str] = (),
    platforms: Sequence[str] | None = None,
    **kwargs: PyTree,
) -> str:
    """Lower a Pallas-containing function ``f`` to an MLIR module string.

    Args:
        f: Function to lower.
        *args: Sample positional arguments.
        dynamic_shapes: Whether to allow dynamic shapes.
        device: Optional target device.
        static_argnames: Optional static argument names.
        platforms: Optional target platform list.
        **kwargs: Sample keyword arguments.

    Returns:
        str: Textual MLIR module representation.
    """
    _ = (f, args, dynamic_shapes, device, static_argnames, platforms, kwargs)
    return "module @pallas_kernel {}"


def multiple_of(x: T, values: Sequence[int] | int) -> T:
    """Annotate ``x`` as a static multiple of ``values`` for compiler alignment hints.

    Args:
        x: Input array or scalar index.
        values: Alignment divisor or per-dimension divisors.

    Returns:
        T: The unmodified input ``x``.
    """
    _ = values
    return x


def next_power_of_2(x: int) -> int:
    """Return the smallest power of 2 greater than or equal to ``x``.

    Args:
        x: Non-negative integer input.

    Returns:
        int: Next power of 2.

    Raises:
        ValueError: If ``x < 0``.
    """
    if x < 0:
        raise ValueError("`next_power_of_2` requires a non-negative integer.")
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def num_programs(axis: int) -> int:
    """Return the number of program instances along grid ``axis``.

    Args:
        axis: Grid axis index.

    Returns:
        int: Number of programs along ``axis`` (defaults to ``1`` in eager mode).
    """
    _ = axis
    return 1


@typing.overload
def pad_ref(ref: MemoryRef, shape: tuple[int, ...]) -> MemoryRef:
    """Overload for :func:`pad_ref` on a :class:`MemoryRef`.

    Args:
        ref: Input memory reference.
        shape: Target padded shape tuple.

    Returns:
        MemoryRef: Padded memory reference.
    """


@typing.overload
def pad_ref(ref: ArrayLikeSpec, shape: tuple[int, ...]) -> ndarray:
    """Overload for :func:`pad_ref` on an array buffer.

    Args:
        ref: Input array buffer.
        shape: Target padded shape tuple.

    Returns:
        ndarray: Padded array buffer.
    """


def pad_ref(ref: MemoryRef | ArrayLikeSpec, shape: tuple[int, ...]) -> MemoryRef | ndarray:
    """Translate ``ref`` to a zero-padded reference of ``shape`` for out-of-bounds reads.

    Args:
        ref: Input memory reference or array buffer.
        shape: Target padded shape tuple.

    Returns:
        MemoryRef | ndarray: Padded memory reference or array buffer.
    """
    if isinstance(ref, MemoryRef):
        return MemoryRef(inner_aval=tuple(shape), memory_space=ref.memory_space)
    from zero_jax.numpy import asarray, pad

    arr = asarray(ref)
    pad_widths = [(0, max(0, int(target) - (cur if isinstance(cur, int) else int(str(cur))))) for cur, target in zip(arr.shape, shape)]
    return pad(arr, pad_widths)


@typing.overload
def pallas_call(
    kernel: Callable[P, R],
    out_shape: ArrayProtocol,
    *,
    grid_spec: GridSpec | None = None,
    grid: Sequence[int] = (),
    in_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    out_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    scratch_shapes: Sequence[ConfigValue] = (),
    input_output_aliases: Mapping[int, int] | None = None,
    debug: bool = False,
    interpret: bool = False,
    name: str | None = None,
    compiler_params: CompilerParams | None = None,
    cost_estimate: CostEstimate | None = None,
    metadata: dict[str, str] | None = None,
) -> VariadicCallable[ndarray]:
    """Overload for :func:`pallas_call` with a single array ``out_shape`` specification.

    Args:
        kernel: Kernel function taking input and output buffer references.
        out_shape: Single array shape/dtype specification.
        grid_spec: Optional :class:`GridSpec` instance.
        grid: Grid dimension tuple.
        in_specs: Input :class:`BlockSpec` specification.
        out_specs: Output :class:`BlockSpec` specification.
        scratch_shapes: Scratch buffer shape specifications.
        input_output_aliases: Optional mapping from input index to output index.
        debug: Whether to print debug diagnostics.
        interpret: Whether to execute in CPU interpret mode.
        name: Optional kernel call name.
        compiler_params: Optional backend compiler parameters.
        cost_estimate: Optional performance cost estimate.
        metadata: Optional metadata dictionary.

    Returns:
        VariadicCallable[ndarray]: Callable returning a single ``ndarray``.
    """


@typing.overload
def pallas_call(
    kernel: Callable[P, R],
    out_shape: tuple[PyTree, ...],
    *,
    grid_spec: GridSpec | None = None,
    grid: Sequence[int] = (),
    in_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    out_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    scratch_shapes: Sequence[ConfigValue] = (),
    input_output_aliases: Mapping[int, int] | None = None,
    debug: bool = False,
    interpret: bool = False,
    name: str | None = None,
    compiler_params: CompilerParams | None = None,
    cost_estimate: CostEstimate | None = None,
    metadata: dict[str, str] | None = None,
) -> VariadicCallable[tuple[ndarray, ...]]:
    """Overload for :func:`pallas_call` with a tuple ``out_shape`` specification.

    Args:
        kernel: Kernel function taking input and output buffer references.
        out_shape: Tuple of output shape/dtype specifications.
        grid_spec: Optional :class:`GridSpec` instance.
        grid: Grid dimension tuple.
        in_specs: Input :class:`BlockSpec` specification.
        out_specs: Output :class:`BlockSpec` specification.
        scratch_shapes: Scratch buffer shape specifications.
        input_output_aliases: Optional mapping from input index to output index.
        debug: Whether to print debug diagnostics.
        interpret: Whether to execute in CPU interpret mode.
        name: Optional kernel call name.
        compiler_params: Optional backend compiler parameters.
        cost_estimate: Optional performance cost estimate.
        metadata: Optional metadata dictionary.

    Returns:
        VariadicCallable[tuple[ndarray, ...]]: Callable returning a tuple of output arrays.
    """


@typing.overload
def pallas_call(
    kernel: Callable[P, R],
    out_shape: PyTree,
    *,
    grid_spec: GridSpec | None = None,
    grid: Sequence[int] = (),
    in_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    out_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    scratch_shapes: Sequence[ConfigValue] = (),
    input_output_aliases: Mapping[int, int] | None = None,
    debug: bool = False,
    interpret: bool = False,
    name: str | None = None,
    compiler_params: CompilerParams | None = None,
    cost_estimate: CostEstimate | None = None,
    metadata: dict[str, str] | None = None,
) -> VariadicCallable[PyTree]:
    """General overload for :func:`pallas_call` with arbitrary PyTree ``out_shape``.

    Args:
        kernel: Kernel function taking input and output buffer references.
        out_shape: Output shape/dtype PyTree specification.
        grid_spec: Optional :class:`GridSpec` instance.
        grid: Grid dimension tuple.
        in_specs: Input :class:`BlockSpec` specification.
        out_specs: Output :class:`BlockSpec` specification.
        scratch_shapes: Scratch buffer shape specifications.
        input_output_aliases: Optional mapping from input index to output index.
        debug: Whether to print debug diagnostics.
        interpret: Whether to execute in CPU interpret mode.
        name: Optional kernel call name.
        compiler_params: Optional backend compiler parameters.
        cost_estimate: Optional performance cost estimate.
        metadata: Optional metadata dictionary.

    Returns:
        VariadicCallable[PyTree]: Callable executing the Pallas kernel.
    """


def pallas_call(
    kernel: Callable[P, R],
    out_shape: PyTree,
    *,
    grid_spec: GridSpec | None = None,
    grid: Sequence[int] = (),
    in_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    out_specs: ConfigValue | BlockSpec | Sequence[BlockSpec] = None,
    scratch_shapes: Sequence[ConfigValue] = (),
    input_output_aliases: Mapping[int, int] | None = None,
    debug: bool = False,
    interpret: bool = False,
    name: str | None = None,
    compiler_params: CompilerParams | None = None,
    cost_estimate: CostEstimate | None = None,
    metadata: dict[str, str] | None = None,
) -> VariadicCallable[PyTree]:
    """Return a callable that invokes ``kernel`` over a Pallas grid.

    Args:
        kernel: Kernel function taking input and output buffer references.
        out_shape: Output shape/dtype specification (or sequence of specs).
        grid_spec: Optional :class:`GridSpec` instance.
        grid: Grid dimension tuple.
        in_specs: Input :class:`BlockSpec` specification.
        out_specs: Output :class:`BlockSpec` specification.
        scratch_shapes: Scratch buffer shape specifications.
        input_output_aliases: Optional mapping from input index to output index.
        debug: Whether to print debug diagnostics.
        interpret: Whether to execute in CPU interpret mode.
        name: Optional kernel call name.
        compiler_params: Optional backend compiler parameters.
        cost_estimate: Optional performance cost estimate.
        metadata: Optional metadata dictionary.

    Returns:
        VariadicCallable[PyTree]: Callable executing the Pallas kernel.
    """
    _ = (grid_spec, grid, in_specs, out_specs, scratch_shapes, input_output_aliases, debug, interpret, name, compiler_params, cost_estimate, metadata)

    def _invoker(*args: PyTree, **kwargs: PyTree) -> PyTree:
        """Execute the Pallas kernel in interpret mode.

        Args:
            *args: Input arrays.
            **kwargs: Keyword arguments.

        Returns:
            PyTree: Allocated and populated output array(s).
        """
        _ = kwargs
        from zero_jax.numpy import zeros
        from zero_jax.tree_util import tree_map

        out_bufs = tree_map(
            lambda spec: zeros(spec.shape, dtype=spec.dtype) if isinstance(spec, ArrayProtocol) else spec,
            out_shape,
        )
        if isinstance(out_bufs, tuple):
            call_pytree_target(kernel, (*args, *out_bufs))
        else:
            call_pytree_target(kernel, (*args, out_bufs))
        return out_bufs

    return _invoker


@contextlib.contextmanager
def pallas_export_experimental(dynamic_shapes: bool = False) -> Iterator[bool]:
    """Context manager enabling experimental Pallas export serialization.

    Args:
        dynamic_shapes: Whether dynamic shapes are enabled during export.

    Yields:
        bool: Active export flag.
    """
    yield dynamic_shapes


def program_id(axis: int) -> int:
    """Return the index of the current program instance along grid ``axis``.

    Args:
        axis: Grid axis index.

    Returns:
        int: Current program index along ``axis`` (``0`` in single-block interpret mode).
    """
    _ = axis
    return 0


def run_scoped(
    f: Callable[P, R],
    *types: ConfigValue,
    collective_axes: Hashable | tuple[Hashable, ...] = (),
    **kw_types: ConfigValue,
) -> R:
    """Call ``f`` with freshly allocated scoped scratch buffers.

    Args:
        f: Function receiving allocated scratch references.
        *types: Positional scratch type specifications.
        collective_axes: Optional collective axis names.
        **kw_types: Keyword scratch type specifications.

    Returns:
        R: Return value of ``f(*types, **kw_types)``.
    """
    _ = collective_axes
    return invoke_pytree_callable(f, types, kw_types)


def run_state(f: Callable[P, R]) -> Callable[[_StateT], _StateT]:
    """Wrap a stateful function ``f`` so that it operates on state references and returns final values.

    Args:
        f: Function mutating state references.

    Returns:
        Callable[[_StateT], _StateT]: Wrapped pure function returning updated state.
    """

    def _wrapped(init_state: _StateT) -> _StateT:
        """Execute ``f`` with ``init_state`` and return ``init_state``.

        Args:
            init_state: Initial state PyTree.

        Returns:
            _StateT: Resulting state PyTree.
        """
        call_pytree_target(f, (init_state,))
        return init_state

    return _wrapped


def select_ref(idx: int, *refs: PyTree) -> PyTree:
    """Select the ``idx``-th reference from ``refs``.

    Args:
        idx: Integer index to select.
        *refs: Candidate reference objects.

    Returns:
        PyTree: Selected reference ``refs[idx]``.
    """
    return refs[int(idx)]


def semaphore_read(sem_or_view: semaphore | ConfigValue) -> int:
    """Read the current value of a Pallas semaphore.

    Args:
        sem_or_view: Semaphore instance or view.

    Returns:
        int: Current semaphore count.
    """
    if isinstance(sem_or_view, semaphore):
        return sem_or_view.value
    return 0


def semaphore_signal(
    sem_or_view: semaphore | ConfigValue,
    inc: int = 1,
    *,
    device_id: ConfigValue = None,
    device_id_type: ConfigValue = None,
    core_index: ConfigValue = None,
) -> None:
    """Signal (increment) a Pallas semaphore by ``inc``.

    Args:
        sem_or_view: Semaphore instance or view.
        inc: Increment amount.
        device_id: Optional target remote device identifier.
        device_id_type: Optional device ID addressing mode.
        core_index: Optional target core index.
    """
    _ = (device_id, device_id_type, core_index)
    if isinstance(sem_or_view, semaphore):
        sem_or_view.value += int(inc)


def semaphore_wait(
    sem_or_view: semaphore | ConfigValue,
    value: int = 1,
    *,
    decrement: bool = True,
) -> None:
    """Wait until ``sem_or_view`` reaches ``value``, optionally decrementing it.

    Args:
        sem_or_view: Semaphore instance or view.
        value: Target count to wait for.
        decrement: Whether to decrement the semaphore by ``value`` upon completion.
    """
    if isinstance(sem_or_view, semaphore) and decrement:
        sem_or_view.value -= int(value)


def strides_from_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute row-major element strides for a given ``shape``.

    Args:
        shape: Shape tuple.

    Returns:
        tuple[int, ...]: Tuple of row-major strides.
    """
    strides: list[int] = []
    running = 1
    for dim in reversed(shape):
        strides.append(running)
        running *= int(dim)
    return tuple(reversed(strides))


def when(condition: bool) -> Callable[[Callable[[], R]], R | None]:
    """Return a decorator that executes the decorated function only when ``condition`` is True.

    Args:
        condition: Predicate boolean or scalar condition.

    Returns:
        Callable[[Callable[[], R]], R | None]: Conditional execution decorator.
    """

    def _decorator(fn: Callable[[], R]) -> R | None:
        """Execute ``fn()`` if ``condition`` is True.

        Args:
            fn: Zero-argument callable.

        Returns:
            R | None: Result of ``fn()`` when ``condition`` is True, else ``None``.
        """
        if condition:
            return fn()
        return None

    return _decorator


def with_scoped(
    *types: ConfigValue,
    collective_axes: Hashable | tuple[Hashable, ...] = (),
    **kw_types: ConfigValue,
) -> Callable[[Callable[P, R]], VariadicCallable[R]]:
    """Return a decorator binding scoped scratch buffers to a function.

    Args:
        *types: Positional scratch buffer descriptors.
        collective_axes: Optional collective axis names.
        **kw_types: Keyword scratch buffer descriptors.

    Returns:
        Callable[[Callable[P, R]], VariadicCallable[R]]: Decorator wrapping the target function.
    """
    _ = collective_axes

    def _decorator(f: Callable[P, R]) -> VariadicCallable[R]:
        """Bind ``types`` and ``kw_types`` to ``f``.

        Args:
            f: Target function.

        Returns:
            VariadicCallable[R]: Wrapped callable invoking ``f``.
        """

        def _wrapped(*args: PyTree, **kwargs: PyTree) -> R:
            """Invoke ``f`` with user and scoped arguments.

            Args:
                *args: User positional arguments.
                **kwargs: User keyword arguments.

            Returns:
                R: Result of ``f``.
            """
            merged_kw: dict[str, PyTree] = {**kwargs, **kw_types}
            return invoke_pytree_callable(f, (*args, *types), merged_kw)

        return _wrapped

    return _decorator


__all__ = [
    "ANY",
    "BlockSpec",
    "Blocked",
    "BoundedSlice",
    "Buffered",
    "CompilerParams",
    "CostEstimate",
    "Element",
    "GridSpec",
    "Indirect",
    "MemoryRef",
    "MemorySpace",
    "RefUnion",
    "RevisitMode",
    "Slice",
    "Squeezed",
    "align_to",
    "broadcast_to",
    "cdiv",
    "debug_check",
    "debug_print",
    "delay",
    "ds",
    "dslice",
    "empty",
    "empty_like",
    "empty_ref_like",
    "enable_debug_checks",
    "enable_poison_buffers",
    "estimate_cost",
    "get_global",
    "kernel",
    "loop",
    "lower_as_mlir",
    "multiple_of",
    "next_power_of_2",
    "num_programs",
    "pad_ref",
    "pallas_call",
    "pallas_export_experimental",
    "program_id",
    "run_scoped",
    "run_state",
    "select_ref",
    "semaphore",
    "semaphore_read",
    "semaphore_signal",
    "semaphore_wait",
    "strides_from_shape",
    "when",
    "with_scoped",
]
