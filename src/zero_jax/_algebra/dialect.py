"""ml-switcheroo-compiler v0.0.4 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-jax."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops import add as _compiler_add
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.ops import matmul as _compiler_matmul
from ml_switcheroo_ir import (
    Codec,
    CodecError,
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    Validation,
)

from zero_jax.api.core import Device
from zero_jax.numpy.lax_numpy import ndarray
from zero_jax.random.prng import split as _prng_split

_CANONICAL_DTYPE_MAP: dict[str, CompilerDType] = {
    "float64": CompilerDType.float64,
    "float32": CompilerDType.float32,
    "float16": CompilerDType.float16,
    "bfloat16": CompilerDType.bfloat16,
    "complex64": CompilerDType.complex64,
    "complex128": CompilerDType.complex128,
    "int64": CompilerDType.int64,
    "int32": CompilerDType.int32,
    "int16": CompilerDType.int16,
    "int8": CompilerDType.int8,
    "uint64": CompilerDType.uint64,
    "uint32": CompilerDType.uint32,
    "uint16": CompilerDType.uint16,
    "uint8": CompilerDType.uint8,
    "bool": CompilerDType.bool,
}


@dataclass(frozen=True, slots=True)
class PurePyTreeModule:
    """Pure functional PyTree module representation witnessing ``StateParadigm.PURE_PYTREE``.

    Attributes:
        params: Immutable mapping of trainable parameter tensors.
        buffers: Immutable mapping of non-trainable state buffers.
        forward_fn: Pure forward transition function ``(params, buffers, inputs) -> Result[..., (out, new_buffers)]``.
    """

    params: dict[str, Tensor]
    buffers: dict[str, Tensor]
    forward_fn: PureForwardFn


def _array_to_compiler_tensor(arr: ndarray) -> Result[CompilerDomainError, Tensor]:
    """Lift a ``zero_jax.Array`` (``ndarray``) into a canonical ``ml_switcheroo_compiler.Tensor``.

    Args:
        arr: Frontend ``zero_jax`` array instance.

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok(Tensor)`` or ``Err(InvariantViolationFault)``.
    """
    if not isinstance(arr, ndarray):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.tensor_iso",
                invariant="expected_zero_jax_ndarray",
                context=f"Expected zero_jax.Array, got {type(arr).__name__}",
            )
        )
    return Ok(arr._tensor)


def _compiler_tensor_to_array(tensor: Tensor) -> Result[CompilerDomainError, ndarray]:
    """Project a canonical ``ml_switcheroo_compiler.Tensor`` into a ``zero_jax.Array`` (``ndarray``).

    Args:
        tensor: Compiler ``Tensor`` instance.

    Returns:
        Result[CompilerDomainError, ndarray]: ``Ok(ndarray)`` or ``Err(InvariantViolationFault)``.
    """
    if not isinstance(tensor, Tensor):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.tensor_iso",
                invariant="expected_compiler_tensor",
                context=f"Expected ml_switcheroo_compiler.Tensor, got {type(tensor).__name__}",
            )
        )
    return Ok(ndarray(tensor))


ZERO_JAX_TENSOR_ISO: CheckedIso[ndarray, Tensor] = CheckedIso(
    to_target=_array_to_compiler_tensor,
    from_target=_compiler_tensor_to_array,
)


def _encode_jax_dtype(dtype_name: str) -> CompilerDType:
    """Encode a canonical ``zero_jax`` dtype name string into ``CompilerDType``.

    Args:
        dtype_name: Canonical lowercase dtype name (e.g. ``"float32"``).

    Returns:
        CompilerDType: Corresponding compiler ``DType`` enum member.
    """
    normalized = dtype_name.strip().lower().removeprefix("dtype.")
    return _CANONICAL_DTYPE_MAP.get(normalized, CompilerDType.float32)


def _decode_jax_dtype(wire_dtype: CompilerDType) -> Result[CodecError, str]:
    """Decode a ``CompilerDType`` wire enum into a canonical ``zero_jax`` dtype string.

    Args:
        wire_dtype: Compiler ``DType`` enum value.

    Returns:
        Result[CodecError, str]: ``Ok`` canonical dtype string or ``Err(CodecError)``.
    """
    if wire_dtype.value not in _CANONICAL_DTYPE_MAP:
        return Err(
            CodecError(
                path=("dtype",),
                expected="supported JAX DType",
                actual_description=str(wire_dtype.value),
                message=f"Unsupported JAX dtype {wire_dtype.value!r}",
            )
        )
    return Ok(str(wire_dtype.value))


ZERO_JAX_DTYPE_CODEC: Codec[CompilerDType, str] = Codec(
    encode=_encode_jax_dtype,
    decode=_decode_jax_dtype,
)


def _encode_jax_device(dev: Device) -> CompilerDevice:
    """Encode a ``zero_jax.Device`` into a ``ml_switcheroo_compiler.core.device.Device``.

    Args:
        dev: Frontend ``zero_jax.Device`` instance.

    Returns:
        CompilerDevice: Canonical compiler ``Device``.
    """
    return CompilerDevice(dev.platform, dev.id)


def _decode_jax_device(wire_dev: CompilerDevice) -> Result[CodecError, Device]:
    """Decode a ``ml_switcheroo_compiler.core.device.Device`` into a ``zero_jax.Device``.

    Args:
        wire_dev: Compiler ``Device`` instance.

    Returns:
        Result[CodecError, Device]: ``Ok(Device)`` or ``Err(CodecError)`` if ordinal is negative.
    """
    if wire_dev.index < 0:
        return Err(
            CodecError(
                path=("device", "index"),
                expected="non-negative device ordinal",
                actual_description=str(wire_dev.index),
                message=f"Negative device ordinal {wire_dev.index}",
            )
        )
    return Ok(Device(platform=wire_dev.type, id=wire_dev.index))


ZERO_JAX_DEVICE_CODEC: Codec[CompilerDevice, Device] = Codec(
    encode=_encode_jax_device,
    decode=_decode_jax_device,
)


def _split_prng_key(key: ndarray, num: int) -> Result[CompilerDomainError, tuple[ndarray, ...]]:
    """Deterministically split a ``zero_jax`` PRNG key into ``num`` subkeys.

    Args:
        key: Frontend PRNG key ``ndarray`` of shape ``(2,)``.
        num: Positive number of subkeys to derive.

    Returns:
        Result[CompilerDomainError, tuple[ndarray, ...]]: ``Ok`` tuple of ``num`` subkey arrays or ``Err``.
    """
    if num <= 0 or key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.rng_discipline",
                invariant="valid_prng_split_request",
                context=f"Expected key.shape == (2,) and num >= 1, got shape={key.shape}, num={num}",
            )
        )
    split_arr = _prng_split(key._tensor, num)
    if not isinstance(split_arr, ndarray):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.rng_discipline",
                invariant="split_returned_ndarray",
                context="PRNG split did not produce an ndarray",
            )
        )
    subkeys = tuple(split_arr[idx] for idx in range(num))
    return Ok(subkeys)


def _prng_to_canonical_seed(key: ndarray) -> Result[CompilerDomainError, Tensor]:
    """Convert a ``zero_jax`` PRNG key ``ndarray`` of shape ``(2,)`` into a canonical seed ``Tensor``.

    Args:
        key: Frontend PRNG key ``ndarray``.

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok`` canonical seed ``Tensor`` or ``Err``.
    """
    if key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.rng_discipline",
                invariant="prng_key_shape_2",
                context=f"Expected PRNG key shape (2,), got {key.shape}",
            )
        )
    return Ok(key._tensor)


def _prng_from_canonical_seed(seed_tensor: Tensor) -> Result[CompilerDomainError, ndarray]:
    """Reconstruct a ``zero_jax`` PRNG key ``ndarray`` from a canonical seed ``Tensor`` of shape ``(2,)``.

    Args:
        seed_tensor: Canonical 2-element seed ``Tensor``.

    Returns:
        Result[CompilerDomainError, ndarray]: ``Ok`` reconstructed PRNG key or ``Err``.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed shape (2,), got {seed_tensor.shape}",
            )
        )
    return Ok(ndarray(seed_tensor))


ZERO_JAX_RNG_WITNESS: RNGDisciplineWitness[ndarray] = RNGDisciplineWitness(
    split_key=_split_prng_key,
    to_canonical_seed=_prng_to_canonical_seed,
    from_canonical_seed=_prng_from_canonical_seed,
)


def _extract_flat_tensor_dict(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, dict[str, Tensor]]:
    """Validate and extract a flat ``dict[str, Tensor]`` from a ``TensorTree`` mapping.

    Args:
        tree: Candidate ``TensorTree`` expected to be a string-keyed mapping of ``Tensor`` leaves.
        subsystem: Diagnostic label for error reporting.

    Returns:
        Result[CompilerDomainError, dict[str, Tensor]]: ``Ok`` tensor dictionary or ``Err``.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping[str, Tensor], got {type(tree).__name__}",
            )
        )
    extracted: dict[str, Tensor] = {}
    for key, val in tree.items():
        if not isinstance(val, Tensor):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_tensor_leaf",
                    context=f"Key {key!r} did not hold a Tensor leaf",
                )
            )
        extracted[str(key)] = val
    return Ok(extracted)


def functionalize_pytree_module(
    module: PurePyTreeModule,
) -> Result[CompilerDomainError, FunctionalizedModule[PurePyTreeModule]]:
    """Decompose a ``PurePyTreeModule`` into a ``FunctionalizedModule`` witness record.

    Args:
        module: Pure PyTree module instance.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[PurePyTreeModule]]: ``Ok`` functionalized witness.
    """

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, PurePyTreeModule]:
        """Reconstruct ``PurePyTreeModule`` from updated parameter and buffer trees.

        Args:
            params_tree: Reconstructed trainable parameter tree.
            buffers_tree: Reconstructed non-trainable buffer tree.

        Returns:
            Result[CompilerDomainError, PurePyTreeModule]: ``Ok`` rebuilt module or ``Err``.
        """
        params_res = _extract_flat_tensor_dict(params_tree, "zero_jax.functionalize.params")
        if isinstance(params_res, Err):
            return params_res
        buffers_res = _extract_flat_tensor_dict(buffers_tree, "zero_jax.functionalize.buffers")
        if isinstance(buffers_res, Err):
            return buffers_res
        return Ok(
            PurePyTreeModule(
                params=params_res.value,
                buffers=buffers_res.value,
                forward_fn=module.forward_fn,
            )
        )

    return Ok(
        FunctionalizedModule(
            trainable_params=dict(module.params),
            non_trainable_buffers=dict(module.buffers),
            pure_forward=module.forward_fn,
            reconstruct=_reconstruct,
        )
    )


def _tensors_equal(lhs: Tensor, rhs: Tensor) -> bool:
    """Compare two ``ml_switcheroo_compiler.Tensor`` instances by shape, dtype, and eager values.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        bool: ``True`` when shape, dtype, and element values are identical.
    """
    return bool(lhs.shape == rhs.shape and lhs.dtype == rhs.dtype and ndarray(lhs).tolist() == ndarray(rhs).tolist())


def _arrays_equal(lhs: ndarray, rhs: ndarray) -> bool:
    """Compare two ``zero_jax.Array`` instances by shape, dtype, and eager values.

    Args:
        lhs: First ``zero_jax`` array.
        rhs: Second ``zero_jax`` array.

    Returns:
        bool: ``True`` when shape, dtype, and element values match.
    """
    return bool(lhs.shape == rhs.shape and str(lhs.dtype) == str(rhs.dtype) and lhs.tolist() == rhs.tolist())


ZERO_JAX_ARRAY_EQ: Eq[ndarray] = Eq(eq=_arrays_equal)
COMPILER_TENSOR_VALUE_EQ: Eq[Tensor] = Eq(eq=_tensors_equal)
ZERO_JAX_DTYPE_STR_EQ: Eq[str] = Eq(eq=lambda a, b: a == b)
ZERO_JAX_DEVICE_EQ: Eq[Device] = Eq(eq=lambda a, b: a.platform == b.platform and a.id == b.id)

ZERO_JAX_EQUALITY_WITNESSES: DialectEqualityWitnesses[ndarray, str, Device, ndarray] = DialectEqualityWitnesses(
    frontend_tensor_eq=ZERO_JAX_ARRAY_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
    dtype_eq=ZERO_JAX_DTYPE_STR_EQ,
    device_eq=ZERO_JAX_DEVICE_EQ,
    rng_eq=ZERO_JAX_ARRAY_EQ,
)

ZERO_JAX_DIALECT_CONTRACT: FrontendDialectContract[ndarray, str, Device, PurePyTreeModule, ndarray] = FrontendDialectContract(
    dialect_name="zero_jax",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.PURE_PYTREE,
    tensor_iso=ZERO_JAX_TENSOR_ISO,
    dtype_codec=ZERO_JAX_DTYPE_CODEC,
    device_codec=ZERO_JAX_DEVICE_CODEC,
    functionalize_module=functionalize_pytree_module,
    rng_discipline=ZERO_JAX_RNG_WITNESS,
)


def _linear_pure_forward(
    params: TensorTree,
    buffers: TensorTree,
    inputs: tuple[Tensor, ...],
) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
    """Execute a pure affine forward pass ``x @ w + b`` for dialect law verification.

    Args:
        params: Mapping containing ``"w"`` and ``"b"`` parameter tensors.
        buffers: Mapping of non-trainable state buffers.
        inputs: Single-element input tensor tuple ``(x,)``.

    Returns:
        Result[CompilerDomainError, tuple[TensorTree, TensorTree]]: ``Ok((output, buffers))`` or ``Err``.
    """
    p_res = _extract_flat_tensor_dict(params, "zero_jax.sample_module.params")
    if isinstance(p_res, Err):
        return p_res
    if not inputs:
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.sample_module",
                invariant="non_empty_inputs",
                context="Expected at least one input tensor",
            )
        )
    prod = _compiler_matmul(inputs[0], p_res.value["w"])
    out = _compiler_add(prod, p_res.value["b"])
    if not isinstance(out, Tensor):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.sample_module",
                invariant="tensor_forward_output",
                context="Affine forward did not return a Tensor",
            )
        )
    return Ok((out, buffers))


def build_default_dialect_samples() -> DialectLawSamples[ndarray, str, Device, PurePyTreeModule, ndarray]:
    """Construct canonical sample values covering all five ``FrontendDialectContract`` law axes.

    Returns:
        DialectLawSamples[ndarray, str, Device, PurePyTreeModule, ndarray]: Sample suite for law verification.
    """
    arr_a = ndarray(_compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32))
    arr_b = ndarray(_compiler_array([10, 20, 30], dtype=CompilerDType.int32))
    w_arr = ndarray(_compiler_array([[0.5, -1.0], [1.5, 2.0]], dtype=CompilerDType.float32))
    b_arr = ndarray(_compiler_array([0.25, -0.25], dtype=CompilerDType.float32))
    step_buf = ndarray(_compiler_array([1], dtype=CompilerDType.int32))
    key0 = ndarray(_compiler_array([0, 0], dtype=CompilerDType.int32))
    key7 = ndarray(_compiler_array([0, 7], dtype=CompilerDType.int32))
    rng_samples: tuple[ndarray, ...] = (key0, key7)
    sample_mod = PurePyTreeModule(
        params={"w": w_arr._tensor, "b": b_arr._tensor},
        buffers={"step": step_buf._tensor},
        forward_fn=_linear_pure_forward,
    )
    return DialectLawSamples(
        frontend_tensors=(arr_a, arr_b),
        compiler_tensors=(arr_a._tensor, arr_b._tensor),
        frontend_dtypes=("float32", "float64", "int32", "bool"),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.float64,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(Device("cpu", 0), Device("cpu", 1)),
        compiler_devices=(CompilerDevice("cpu", 0), CompilerDevice("cpu", 1)),
        sample_modules=(sample_mod,),
        sample_inputs=(arr_a._tensor,),
        sample_rngs=rng_samples,
    )


def verify_zero_jax_dialect_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify that ``ZERO_JAX_DIALECT_CONTRACT`` satisfies all ``FrontendDialectContract`` laws.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]: ``Valid(None)`` when all laws hold.
    """
    return verify_frontend_dialect_laws(
        ZERO_JAX_DIALECT_CONTRACT,
        ZERO_JAX_EQUALITY_WITNESSES,
        build_default_dialect_samples(),
    )


__all__ = [
    "COMPILER_TENSOR_VALUE_EQ",
    "Callable",
    "PurePyTreeModule",
    "ZERO_JAX_ARRAY_EQ",
    "ZERO_JAX_DEVICE_CODEC",
    "ZERO_JAX_DEVICE_EQ",
    "ZERO_JAX_DIALECT_CONTRACT",
    "ZERO_JAX_DTYPE_CODEC",
    "ZERO_JAX_DTYPE_STR_EQ",
    "ZERO_JAX_EQUALITY_WITNESSES",
    "ZERO_JAX_RNG_WITNESS",
    "ZERO_JAX_TENSOR_ISO",
    "build_default_dialect_samples",
    "functionalize_pytree_module",
    "verify_zero_jax_dialect_contract",
]
