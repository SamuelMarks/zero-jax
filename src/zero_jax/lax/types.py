"""Data types and configs for jax.lax."""

from __future__ import annotations

import enum as _enum
from collections.abc import Sequence as _Sequence
from dataclasses import dataclass as _dataclass

from ml_switcheroo_types import (
    DTYPE_COMPLEX_FLOATING as DTYPE_COMPLEX_FLOATING,
)
from ml_switcheroo_types import (
    DTYPE_EQ as DTYPE_EQ,
)
from ml_switcheroo_types import (
    DTYPE_FLOATING as DTYPE_FLOATING,
)
from ml_switcheroo_types import (
    DTYPE_HASH as DTYPE_HASH,
)
from ml_switcheroo_types import (
    DTYPE_INEXACT as DTYPE_INEXACT,
)
from ml_switcheroo_types import (
    DTYPE_INTEGER as DTYPE_INTEGER,
)
from ml_switcheroo_types import (
    DTYPE_NUMBER as DTYPE_NUMBER,
)
from ml_switcheroo_types import (
    DTYPE_ORD as DTYPE_ORD,
)
from ml_switcheroo_types import (
    DTYPE_STR_CODEC as DTYPE_STR_CODEC,
)
from ml_switcheroo_types import (
    DType as DType,
)
from ml_switcheroo_types import (
    parse_dtype_result as parse_dtype_result,
)
from ml_switcheroo_types.contracts import (
    ConvKernelLayout as ConvKernelLayout,
)
from ml_switcheroo_types.contracts import (
    SpatialLayout as SpatialLayout,
)

from zero_jax._types import ArrayLikeSpec, ConfigValue, DTypeSpec


class AccuracyMode(_enum.IntEnum):
    """Accuracy mode levels for elementary mathematical operations in ``jax.lax``."""

    HIGHEST = 1
    DEFAULT = 2


@_dataclass(frozen=True, slots=True)
class BlockScaling:
    """Block scaling descriptor for a ``jax.lax.dot_general_ext`` operand.

    Attributes:
        scale_factor: Per-block scale factor array matching operand rank.
        zero_point: Optional per-block zero-point array shaped like ``scale_factor``.
        block_stride: Optional stride between interleaved block chunks per contracting dimension.
        block_steps: Optional chunk size per contracting dimension when blocks are strided.
        block_sizes: Optional explicit block size per contracting dimension for padded scales.
    """

    scale_factor: ArrayLikeSpec
    zero_point: ArrayLikeSpec = None
    block_stride: _Sequence[int] | None = None
    block_steps: _Sequence[int] | None = None
    block_sizes: _Sequence[int] | None = None


class ConvDimensionNumbers:
    """Dimension layout specification for ``lax.conv_general_dilated``."""

    def __init__(self, lhs_spec: ArrayLikeSpec, rhs_spec: ArrayLikeSpec, out_spec: ArrayLikeSpec) -> None:
        """Initialize ``ConvDimensionNumbers``.

        Args:
            lhs_spec: Input tensor dimension layout tuple.
            rhs_spec: Kernel tensor dimension layout tuple.
            out_spec: Output tensor dimension layout tuple.
        """
        self.lhs_spec = lhs_spec
        self.rhs_spec = rhs_spec
        self.out_spec = out_spec


class ConvGeneralDilatedDimensionNumbers:
    """General dilated convolution dimension specification."""

    def __init__(self, lhs_spec: ArrayLikeSpec, rhs_spec: ArrayLikeSpec, out_spec: ArrayLikeSpec) -> None:
        """Initialize ``ConvGeneralDilatedDimensionNumbers``.

        Args:
            lhs_spec: Input tensor dimension layout specification.
            rhs_spec: Kernel tensor dimension layout specification.
            out_spec: Output tensor dimension layout specification.
        """
        self.lhs_spec = lhs_spec
        self.rhs_spec = rhs_spec
        self.out_spec = out_spec


@_dataclass(frozen=True, slots=True)
class DotAlgorithm:
    """Precision, decomposition, and accumulation algorithm specification for dot operations.

    Attributes:
        lhs_precision_type: Data type to which the left-hand operand is rounded.
        rhs_precision_type: Data type to which the right-hand operand is rounded.
        accumulation_type: Data type used for dot-product accumulation.
        lhs_component_count: Number of decomposed components for the left-hand operand.
        rhs_component_count: Number of decomposed components for the right-hand operand.
        num_primitive_operations: Number of primitive dot operations executed over components.
        allow_imprecise_accumulation: Whether lower-precision intermediate accumulation is permitted.
    """

    lhs_precision_type: DTypeSpec
    rhs_precision_type: DTypeSpec
    accumulation_type: DTypeSpec
    lhs_component_count: int = 1
    rhs_component_count: int = 1
    num_primitive_operations: int = 1
    allow_imprecise_accumulation: bool = False


class DotAlgorithmPreset(str, _enum.Enum):
    """Named preset dot-product accumulation and precision algorithms supported by ``jax.lax``."""

    DEFAULT = "DEFAULT"
    ANY_F8_ANY_F8_F32 = "ANY_F8_ANY_F8_F32"
    ANY_F8_ANY_F8_F32_FAST_ACCUM = "ANY_F8_ANY_F8_F32_FAST_ACCUM"
    ANY_F8_ANY_F8_ANY = "ANY_F8_ANY_F8_ANY"
    ANY_F8_ANY_F8_ANY_FAST_ACCUM = "ANY_F8_ANY_F8_ANY_FAST_ACCUM"
    F16_F16_F16 = "F16_F16_F16"
    F16_F16_F32 = "F16_F16_F32"
    BF16_BF16_BF16 = "BF16_BF16_BF16"
    BF16_BF16_F32 = "BF16_BF16_F32"
    BF16_BF16_F32_X3 = "BF16_BF16_F32_X3"
    BF16_BF16_F32_X6 = "BF16_BF16_F32_X6"
    BF16_BF16_F32_X9 = "BF16_BF16_F32_X9"
    F8E4M3FN_F8E4M3FN_F32_X3 = "F8E4M3FN_F8E4M3FN_F32_X3"
    F8E4M3FN_F8E4M3FN_F32_X4 = "F8E4M3FN_F8E4M3FN_F32_X4"
    TF32_TF32_F32 = "TF32_TF32_F32"
    TF32_TF32_F32_X3 = "TF32_TF32_F32_X3"
    F32_F32_F32 = "F32_F32_F32"
    F64_F64_F64 = "F64_F64_F64"


class DotDimensionNumbers:
    """Dimension specification for ``lax.dot_general``."""

    def __init__(
        self,
        lhs_contracting: ArrayLikeSpec,
        rhs_contracting: ArrayLikeSpec,
        lhs_batch: ArrayLikeSpec,
        rhs_batch: ArrayLikeSpec,
    ) -> None:
        """Initialize ``DotDimensionNumbers``.

        Args:
            lhs_contracting: Left-hand contracting dimension indices.
            rhs_contracting: Right-hand contracting dimension indices.
            lhs_batch: Left-hand batch dimension indices.
            rhs_batch: Right-hand batch dimension indices.
        """
        self.lhs_contracting = lhs_contracting
        self.rhs_contracting = rhs_contracting
        self.lhs_batch = lhs_batch
        self.rhs_batch = rhs_batch


class FftType(_enum.IntEnum):
    """Fast Fourier Transform operation kind identifiers for ``jax.lax.fft``."""

    FFT = 0
    IFFT = 1
    RFFT = 2
    IRFFT = 3


class GatherDimensionNumbers:
    """Dimension specification for ``lax.gather``."""

    def __init__(
        self,
        offset_dims: ArrayLikeSpec,
        collapsed_slice_dims: ArrayLikeSpec,
        start_index_map: ArrayLikeSpec,
    ) -> None:
        """Initialize ``GatherDimensionNumbers``.

        Args:
            offset_dims: Dimensions in the output that are offset into slices.
            collapsed_slice_dims: Dimensions in the operand that are collapsed.
            start_index_map: Mapping from index vector elements to operand dimensions.
        """
        self.offset_dims = offset_dims
        self.collapsed_slice_dims = collapsed_slice_dims
        self.start_index_map = start_index_map


class GatherScatterMode:
    """Out-of-bounds indexing behavior mode for ``lax.gather`` and ``lax.scatter``."""

    PROMISE_IN_BOUNDS = "PROMISE_IN_BOUNDS"
    CLIP = "CLIP"
    FILL_OR_DROP = "FILL_OR_DROP"
    ONE_HOT = "ONE_HOT"

    def __init__(self, mode: ConfigValue = None) -> None:
        """Initialize ``GatherScatterMode``.

        Args:
            mode: Mode identifier string (defaults to ``"FILL_OR_DROP"``).
        """
        resolved = str(mode) if mode is not None else self.FILL_OR_DROP
        self.name: str = resolved
        self.value: str = resolved

    @classmethod
    def from_any(cls, mode: str | GatherScatterMode | None) -> GatherScatterMode:
        """Normalize a string or ``GatherScatterMode`` into a ``GatherScatterMode`` instance.

        Args:
            mode: Input mode specification.

        Returns:
            GatherScatterMode: Normalized mode instance.
        """
        if isinstance(mode, GatherScatterMode):
            return mode
        if isinstance(mode, str):
            return cls(mode.upper())
        return cls(cls.FILL_OR_DROP)


class Precision:
    """Matrix multiplication and convolution precision levels for ``jax.lax``."""

    DEFAULT = "DEFAULT"
    HIGH = "HIGH"
    HIGHEST = "HIGHEST"


class PrecisionLike:
    """Representation of a precision specification accepted by ``lax`` operations."""

    DEFAULT = Precision.DEFAULT
    HIGH = Precision.HIGH
    HIGHEST = Precision.HIGHEST

    def __init__(self, precision: ConfigValue = None) -> None:
        """Initialize ``PrecisionLike``.

        Args:
            precision: Precision level specification (defaults to ``"DEFAULT"``).
        """
        resolved = str(precision) if precision is not None else Precision.DEFAULT
        self.name: str = resolved
        self.value: str = resolved


@_dataclass(frozen=True, slots=True)
class RaggedDotDimensionNumbers:
    """Ragged, group, and contracting/batch dimension specification for ``lax.ragged_dot_general``.

    Attributes:
        dot_dimension_numbers: Standard dot contracting and batch dimension numbers.
        lhs_ragged_dimensions: Sequence ofragged dimension indices on ``lhs``.
        rhs_group_dimensions: Sequence of group dimension indices on ``rhs``.
    """

    dot_dimension_numbers: DotDimensionNumbers | ArrayLikeSpec
    lhs_ragged_dimensions: _Sequence[int]
    rhs_group_dimensions: _Sequence[int]


class RandomAlgorithm:
    """PRNG bit generation algorithm identifiers for ``lax.rng_bit_generator``."""

    RNG_DEFAULT = "RNG_DEFAULT"
    RNG_THREE_FRY = "RNG_THREE_FRY"
    RNG_PHILOX = "RNG_PHILOX"

    def __init__(self, algorithm: ConfigValue = None) -> None:
        """Initialize ``RandomAlgorithm``.

        Args:
            algorithm: Algorithm identifier string (defaults to ``"RNG_DEFAULT"``).
        """
        resolved = str(algorithm) if algorithm is not None else self.RNG_DEFAULT
        self.name: str = resolved
        self.value: str = resolved


class RoundingMethod:
    """Rounding tie-breaking method for ``lax.round``."""

    AWAY_FROM_ZERO = 0
    TO_NEAREST_EVEN = 1

    def __init__(self, method: int | ConfigValue = None) -> None:
        """Initialize ``RoundingMethod``.

        Args:
            method: Rounding method integer code (defaults to ``TO_NEAREST_EVEN``).
        """
        resolved = int(method) if isinstance(method, int) else self.TO_NEAREST_EVEN
        self.name: str = "AWAY_FROM_ZERO" if resolved == 0 else "TO_NEAREST_EVEN"
        self.value: int = resolved


class ScatterDimensionNumbers:
    """Dimension specification for ``lax.scatter``."""

    def __init__(
        self,
        update_window_dims: ArrayLikeSpec,
        inserted_window_dims: ArrayLikeSpec,
        scatter_dims_to_operand_dims: ArrayLikeSpec,
    ) -> None:
        """Initialize ``ScatterDimensionNumbers``.

        Args:
            update_window_dims: Dimensions in the updates tensor that are window dimensions.
            inserted_window_dims: Dimensions in the operand tensor that are inserted into windows.
            scatter_dims_to_operand_dims: Mapping from scatter index dimensions to operand dimensions.
        """
        self.update_window_dims = update_window_dims
        self.inserted_window_dims = inserted_window_dims
        self.scatter_dims_to_operand_dims = scatter_dims_to_operand_dims


@_dataclass(frozen=True, slots=True)
class StructuredSparsity:
    """Structured ``n:m`` sparsity descriptor for a ``jax.lax.dot_general_ext`` operand.

    Attributes:
        indices: Integer slot index array shaped like the compressed operand in ``[0, m)``.
        n: Number of kept non-zero elements per group.
        m: Number of dense elements per group.
        stride: Stride between consecutive elements of a group along ``dimension``.
        dimension: Contracting dimension of the operand stored in compressed form.
    """

    indices: ArrayLikeSpec
    n: int
    m: int
    stride: int = 1
    dimension: int = 0


@_dataclass(frozen=True, slots=True)
class Tolerance:
    """Numerical tolerance specification for unary ``jax.lax`` approximations.

    Attributes:
        atol: Absolute error tolerance.
        rtol: Relative error tolerance.
        ulps: Maximum error in units in the last place (ULPs).
    """

    atol: float = 0.0
    rtol: float = 0.0
    ulps: int = 0


@_dataclass(frozen=True, slots=True)
class TpuPipelineParams:
    """TPU software-pipelining configuration parameters for ``jax.lax.nd_loop``.

    Attributes:
        pipelined: Whether loop iterations are software-pipelined.
        buffering_level: Multi-buffering depth for pipelined tiles.
        async_pipeliner: Whether asynchronous DMA pipelining is enabled.
        pipeline_loop_carried_dus: Whether loop-carried dynamic-update-slices are pipelined.
        immediate_revisiting: Optional override controlling immediate tile revisit scheduling.
        post_fusion_pipelined: Whether pipelining occurs after fusion passes.
        scoped_vmem_limit_kib: Optional scoped VMEM budget in KiB.
    """

    pipelined: bool = True
    buffering_level: int = 2
    async_pipeliner: bool = True
    pipeline_loop_carried_dus: bool = False
    immediate_revisiting: bool | None = None
    post_fusion_pipelined: bool = False
    scoped_vmem_limit_kib: int | None = None


__all__ = [
    "AccuracyMode",
    "BlockScaling",
    "ConvDimensionNumbers",
    "ConvGeneralDilatedDimensionNumbers",
    "DotAlgorithm",
    "DotAlgorithmPreset",
    "DotDimensionNumbers",
    "FftType",
    "GatherDimensionNumbers",
    "GatherScatterMode",
    "Precision",
    "PrecisionLike",
    "RaggedDotDimensionNumbers",
    "RandomAlgorithm",
    "RoundingMethod",
    "ScatterDimensionNumbers",
    "StructuredSparsity",
    "Tolerance",
    "TpuPipelineParams",
]
