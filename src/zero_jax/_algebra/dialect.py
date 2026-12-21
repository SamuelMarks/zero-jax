"""ml-switcheroo-compiler v0.0.4 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-jax."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ParamSpec, TypeAlias

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.config import EagerExecutionScope
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.serialization.codecs import FrozenTensorArchive
from ml_switcheroo_types import (
    Codec,
    CodecError,
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    Validation,
)
from ml_switcheroo_types.contracts import ConvKernelLayout, SpatialLayout, StateParadigm

from zero_jax._algebra.errors import PyTreeStructureFault, raise_jax_boundary
from zero_jax._device import Device
from zero_jax._proxy._canonical import c_add as _compiler_add
from zero_jax._proxy._canonical import c_matmul as _compiler_matmul
from zero_jax._proxy._canonical import c_reshape as _compiler_reshape
from zero_jax._types import (
    ArrayLikeSpec,
    ComparableProtocol,
    CustomStateMappingProtocol,
    OpValue,
    P,
    PyTree,
    VariadicCallable,
    as_variadic_callable,
    call_pytree_target,
)
from zero_jax.numpy.lax_numpy import _to_tensor, ndarray
from zero_jax.random.prng import split as _prng_split

_InitP = ParamSpec("_InitP")
_ApplyP = ParamSpec("_ApplyP")

StaticArgValue: TypeAlias = bool | int | float | str | tuple[int, ...] | None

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
        params: Arbitrary nested ``TensorTree`` of trainable parameter tensors.
        buffers: Arbitrary nested ``TensorTree`` of non-trainable state buffers.
        forward_fn: Pure forward transition function ``(params, buffers, inputs) -> Result[..., (out, new_buffers)]``.
    """

    params: TensorTree
    buffers: TensorTree
    forward_fn: PureForwardFn


JaxForwardCallable: TypeAlias = (
    Callable[[dict[str, ndarray], ndarray], PyTree] | Callable[[dict[str, ndarray], ndarray, ndarray], PyTree] | Callable[[Mapping[str, ndarray], ndarray], PyTree] | Callable[[PyTree, ndarray], PyTree] | Callable[[PyTree, PyTree], PyTree] | VariadicCallable[PyTree] | ComparableProtocol
)
JaxDialectModule: TypeAlias = PurePyTreeModule | tuple[PyTree, JaxForwardCallable]


def _array_to_compiler_tensor(arr: ndarray | ComparableProtocol) -> Result[CompilerDomainError, Tensor]:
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


def _compiler_tensor_to_array(tensor: Tensor | ComparableProtocol) -> Result[CompilerDomainError, ndarray]:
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
    split_in: ArrayLikeSpec = key._tensor
    split_arr = _prng_split(split_in, num)
    if split_arr is None:
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.rng_discipline",
                invariant="non_null_prng_split_output",
                context="PRNG split returned None for non-null key tensor",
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


def _validate_tensor_tree(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, TensorTree]:
    """Recursively validate and clone an arbitrary nested ``TensorTree`` (mappings, tuples, lists, or ``Tensor`` leaves).

    Args:
        tree: Candidate ``TensorTree`` structure.
        subsystem: Diagnostic label for error reporting.

    Returns:
        Result[CompilerDomainError, TensorTree]: ``Ok`` validated ``TensorTree`` copy or ``Err``.
    """
    if isinstance(tree, Tensor):
        return Ok(tree)
    if isinstance(tree, Mapping):
        out_map: dict[str, TensorTree] = {}
        for key, val in tree.items():
            sub_res = _validate_tensor_tree(val, subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            out_map[str(key)] = sub_res.value
        return Ok(out_map)
    if isinstance(tree, tuple):
        out_tup: list[TensorTree] = []
        for item in tree:
            sub_res = _validate_tensor_tree(item, subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            out_tup.append(sub_res.value)
        return Ok(tuple(out_tup))
    if isinstance(tree, list):
        out_list: list[TensorTree] = []
        for item in tree:
            sub_res = _validate_tensor_tree(item, subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            out_list.append(sub_res.value)
        return Ok(out_list)
    return Err(
        InvariantViolationFault(
            subsystem=subsystem,
            invariant="expected_valid_tensor_tree",
            context=f"Expected Tensor, Mapping, tuple, or list in TensorTree, got {type(tree).__name__}",
        )
    )


def _validate_isomorphic_tensor_tree(
    candidate: TensorTree,
    template: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, TensorTree]:
    """Validate that ``candidate`` is a ``TensorTree`` structurally isomorphic to ``template``.

    Args:
        candidate: Reconstructed or proxy ``TensorTree`` to validate.
        template: Reference ``TensorTree`` defining expected container hierarchy.
        subsystem: Diagnostic subsystem name.

    Returns:
        Result[CompilerDomainError, TensorTree]: ``Ok`` validated ``TensorTree`` or ``Err``.
    """
    if isinstance(template, Tensor):
        if not isinstance(candidate, Tensor):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_tensor_leaf",
                    context=f"Expected Tensor leaf, got {type(candidate).__name__}",
                )
            )
        return Ok(candidate)
    if isinstance(template, Mapping):
        if not isinstance(candidate, Mapping) or set(candidate.keys()) != set(template.keys()):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_isomorphic_mapping_tensor_tree",
                    context=f"Expected Mapping with keys {sorted(template.keys())}, got {type(candidate).__name__}",
                )
            )
        out_map: dict[str, TensorTree] = {}
        for k in template:
            sub_res = _validate_isomorphic_tensor_tree(candidate[k], template[k], subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            out_map[str(k)] = sub_res.value
        return Ok(out_map)
    if isinstance(template, tuple):
        if not isinstance(candidate, tuple) or len(candidate) != len(template):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_isomorphic_tuple_tensor_tree",
                    context=f"Expected tuple of length {len(template)}, got {type(candidate).__name__}",
                )
            )
        out_tup: list[TensorTree] = []
        for c_item, t_item in zip(candidate, template):
            sub_res = _validate_isomorphic_tensor_tree(c_item, t_item, subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            out_tup.append(sub_res.value)
        return Ok(tuple(out_tup))
    if isinstance(template, list):
        if not isinstance(candidate, list) or len(candidate) != len(template):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_isomorphic_list_tensor_tree",
                    context=f"Expected list of length {len(template)}, got {type(candidate).__name__}",
                )
            )
        out_list: list[TensorTree] = []
        for c_item, t_item in zip(candidate, template):
            sub_res = _validate_isomorphic_tensor_tree(c_item, t_item, subsystem)
            if isinstance(sub_res, Err):
                return sub_res
            out_list.append(sub_res.value)
        return Ok(out_list)
    return _validate_tensor_tree(candidate, subsystem)


def _extract_flat_tensor_dict(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, dict[str, Tensor]]:
    """Validate and extract a flat ``dict[str, Tensor]`` for the default linear law-sample module.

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
    module: JaxDialectModule,
) -> Result[CompilerDomainError, FunctionalizedModule[JaxDialectModule]]:
    """Decompose a ``PurePyTreeModule`` or ``(params_pytree, forward_fn)`` pair into a ``FunctionalizedModule``.

    Args:
        module: Pure PyTree module instance or ``(params_pytree, forward_fn)`` 2-tuple.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[JaxDialectModule]]: ``Ok`` functionalized witness or ``Err``.
    """
    if isinstance(module, tuple):
        if not callable(module[1]):
            return Err(
                InvariantViolationFault(
                    subsystem="zero_jax.functionalize.pair",
                    invariant="expected_params_and_callable_pair",
                    context="Expected 2-tuple (params_pytree, forward_fn) with callable second element.",
                )
            )
        raw_params, raw_fn = module

        def _invoke_pair_fn(*xs: PyTree, **kws: PyTree) -> PyTree:
            """Forward variadic PyTree arguments into ``raw_fn``.

            Args:
                *xs: Positional PyTree arguments ``(params, *inputs)``.
                **kws: Optional static keyword arguments.

            Returns:
                PyTree: Forward output PyTree.
            """
            return call_pytree_target(raw_fn, xs, kws)

        pure_mod = wrap_jax_model_pair(raw_params, _invoke_pair_fn)

        def _reconstruct_pair(
            params_tree: TensorTree,
            buffers_tree: TensorTree,
        ) -> Result[CompilerDomainError, JaxDialectModule]:
            """Reconstruct ``(params_pytree, forward_fn)`` pair from updated ``TensorTree``s.

            Args:
                params_tree: Reconstructed trainable parameter ``TensorTree``.
                buffers_tree: Reconstructed non-trainable buffer ``TensorTree``.

            Returns:
                Result[CompilerDomainError, JaxDialectModule]: ``Ok`` rebuilt ``(params, forward_fn)`` pair or ``Err``.
            """
            p_res = _validate_isomorphic_tensor_tree(params_tree, pure_mod.params, "zero_jax.functionalize.params")
            if isinstance(p_res, Err):
                return p_res
            b_res = _validate_isomorphic_tensor_tree(buffers_tree, pure_mod.buffers, "zero_jax.functionalize.buffers")
            if isinstance(b_res, Err):
                return b_res
            return Ok((_tensor_tree_to_jax_pytree(p_res.value), raw_fn))

        return Ok(
            FunctionalizedModule(
                trainable_params=pure_mod.params,
                non_trainable_buffers=pure_mod.buffers,
                pure_forward=pure_mod.forward_fn,
                reconstruct=_reconstruct_pair,
            )
        )

    init_p_res = _validate_tensor_tree(module.params, "zero_jax.functionalize.params")
    if isinstance(init_p_res, Err):
        return init_p_res
    init_b_res = _validate_tensor_tree(module.buffers, "zero_jax.functionalize.buffers")
    if isinstance(init_b_res, Err):
        return init_b_res

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, JaxDialectModule]:
        """Reconstruct ``PurePyTreeModule`` from updated nested parameter and buffer ``TensorTree``s.

        Args:
            params_tree: Reconstructed trainable parameter ``TensorTree``.
            buffers_tree: Reconstructed non-trainable buffer ``TensorTree``.

        Returns:
            Result[CompilerDomainError, JaxDialectModule]: ``Ok`` rebuilt module or ``Err``.
        """
        params_res = _validate_isomorphic_tensor_tree(params_tree, init_p_res.value, "zero_jax.functionalize.params")
        if isinstance(params_res, Err):
            return params_res
        buffers_res = _validate_isomorphic_tensor_tree(buffers_tree, init_b_res.value, "zero_jax.functionalize.buffers")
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
            trainable_params=init_p_res.value,
            non_trainable_buffers=init_b_res.value,
            pure_forward=module.forward_fn,
            reconstruct=_reconstruct,
        )
    )


def _pytree_to_tensor_tree(tree: PyTree) -> TensorTree:
    """Lift a nested ``zero_jax`` parameter/output PyTree into a compiler ``TensorTree`` without ``.tolist()`` copies.

    Args:
        tree: Frontend ``zero_jax`` PyTree (nested ``dict``/``Mapping``/``tuple``/``list`` of ``ndarray`` or ``Tensor``).

    Returns:
        TensorTree: Structurally isomorphic ``TensorTree`` with compiler ``Tensor`` leaves.
    """
    if isinstance(tree, ndarray):
        return tree._tensor
    if isinstance(tree, Tensor):
        return tree
    if isinstance(tree, Mapping):
        return {str(k): _pytree_to_tensor_tree(v) for k, v in tree.items()}
    if isinstance(tree, CustomStateMappingProtocol):
        state_keys = tree.keys()
        return {str(k): _pytree_to_tensor_tree(tree[k]) for k in state_keys}
    if isinstance(tree, tuple):
        return tuple(_pytree_to_tensor_tree(item) for item in tree)
    if isinstance(tree, list):
        return [_pytree_to_tensor_tree(item) for item in tree]
    return _to_tensor(tree)


def _tensor_tree_to_jax_pytree(tree: TensorTree) -> PyTree:
    """Project a compiler ``TensorTree`` (concrete or ``ProxyTensor``-backed) into a ``zero_jax`` ``ndarray`` PyTree.

    Args:
        tree: Nested ``TensorTree`` of compiler ``Tensor`` leaves.

    Returns:
        PyTree: Nested ``zero_jax`` PyTree of ``ndarray`` leaves with zero host copies.
    """
    if isinstance(tree, Tensor):
        return ndarray(tree)
    if isinstance(tree, Mapping):
        return {str(k): _tensor_tree_to_jax_pytree(v) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_tensor_tree_to_jax_pytree(item) for item in tree)
    return [_tensor_tree_to_jax_pytree(item) for item in tree]


def _merge_pytree_mappings(primary: PyTree, secondary: PyTree) -> dict[str, PyTree]:
    """Merge up to two ``Mapping`` PyTrees into a single ``dict[str, PyTree]``.

    Args:
        primary: Primary parameter PyTree mapping.
        secondary: Secondary buffer PyTree mapping.

    Returns:
        dict[str, PyTree]: Combined dictionary of entries from ``primary`` and ``secondary``.
    """
    merged: dict[str, PyTree] = {}
    if isinstance(primary, Mapping):
        merged.update({str(k): v for k, v in primary.items()})
    if isinstance(secondary, Mapping):
        merged.update({str(k): v for k, v in secondary.items()})
    return merged


def wrap_jax_model_pair(
    init_params: PyTree,
    forward_fn: Callable[P, PyTree],
    init_buffers: PyTree | None = None,
    *,
    buffer_keys: Sequence[str] = (),
    merge_buffers_into_params: bool = True,
    static_kwargs: Mapping[str, StaticArgValue] | None = None,
) -> PurePyTreeModule:
    """Bridge a functional JAX ``(init_params, forward_fn)`` model pair into a ``PurePyTreeModule``.

    Supports arbitrary nested parameter PyTrees (e.g. MLP, CNN, NanoGPT, Gemma 4, Qwen 3),
    automatic partitioning of non-trainable running-stat keys (``buffer_keys``) from a single
    parameter dictionary with optional re-merging on forward execution (``merge_buffers_into_params``),
    and static keyword bindings (``static_kwargs``, e.g. ``{"is_training": False}``).

    Args:
        init_params: Initial parameter PyTree (nested dicts/tuples/lists of ``zero_jax.Array`` or ``Tensor``).
        forward_fn: Pure JAX forward function ``(params, *inputs, **static_kwargs) -> output`` (or ``(params, buffers, *inputs, **static_kwargs)`` when ``init_buffers`` is supplied or ``merge_buffers_into_params=False``).
        init_buffers: Optional initial non-trainable state buffers PyTree.
        buffer_keys: Optional sequence of top-level dictionary keys in ``init_params`` to partition into ``buffers``.
        merge_buffers_into_params: When ``True`` and ``buffer_keys`` partitioned ``init_params``, merges ``params`` and ``buffers`` back into a single ``dict[str, ndarray]`` passed to ``forward_fn``.
        static_kwargs: Optional static keyword arguments bound onto every call to ``forward_fn``.

    Returns:
        PurePyTreeModule: Functionalized ``PurePyTreeModule`` ready for ``ZERO_JAX_DIALECT_CONTRACT``.
    """
    buf_key_set = {str(k) for k in buffer_keys}
    bound_kw: dict[str, PyTree] = {str(k): val for k, val in static_kwargs.items()} if static_kwargs is not None else {}
    if buf_key_set and isinstance(init_params, Mapping):
        partitioned = True
        train_map: dict[str, PyTree] = {str(k): v for k, v in init_params.items() if str(k) not in buf_key_set}
        buf_map: dict[str, PyTree] = {str(k): v for k, v in init_params.items() if str(k) in buf_key_set}
        if isinstance(init_buffers, Mapping):
            buf_map.update({str(k): v for k, v in init_buffers.items()})
        lifted_params = _pytree_to_tensor_tree(train_map)
        lifted_buffers: TensorTree = _pytree_to_tensor_tree(buf_map)
    else:
        partitioned = False
        lifted_params = _pytree_to_tensor_tree(init_params)
        lifted_buffers = _pytree_to_tensor_tree(init_buffers) if init_buffers is not None else {}

    has_separate_buffers = (init_buffers is not None and not partitioned) or (partitioned and not merge_buffers_into_params)
    vforward = as_variadic_callable(forward_fn)

    def _pure_forward(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
        inputs: tuple[Tensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute ``forward_fn`` over ``ndarray``-projected ``params_tree`` and ``inputs``.

        Args:
            params_tree: Concrete or ``ProxyTensor``-backed parameter ``TensorTree``.
            buffers_tree: Concrete or ``ProxyTensor``-backed buffer ``TensorTree``.
            inputs: Positional compiler ``Tensor`` inputs.

        Returns:
            Result[CompilerDomainError, tuple[TensorTree, TensorTree]]: ``Ok((out_tree, next_buffers))`` or ``Err``.
        """
        p_check = _validate_isomorphic_tensor_tree(params_tree, lifted_params, "zero_jax.wrap_jax_model_pair.params")
        if isinstance(p_check, Err):
            return p_check
        b_check = _validate_isomorphic_tensor_tree(buffers_tree, lifted_buffers, "zero_jax.wrap_jax_model_pair.buffers")
        if isinstance(b_check, Err):
            return b_check

        jax_params = _tensor_tree_to_jax_pytree(p_check.value)
        jax_inputs = tuple(ndarray(inp) for inp in inputs)

        if partitioned and merge_buffers_into_params:
            jax_buffers_merged = _tensor_tree_to_jax_pytree(b_check.value)
            merged_state = _merge_pytree_mappings(jax_params, jax_buffers_merged)
            out_merged = vforward(merged_state, *jax_inputs, **bound_kw)
            return Ok((_pytree_to_tensor_tree(out_merged), b_check.value))

        if has_separate_buffers:
            jax_buffers = _tensor_tree_to_jax_pytree(b_check.value)
            raw_res = vforward(jax_params, jax_buffers, *jax_inputs, **bound_kw)
            if isinstance(raw_res, tuple) and len(raw_res) == 2:
                out_pytree, next_buf_pytree = raw_res
                return Ok((_pytree_to_tensor_tree(out_pytree), _pytree_to_tensor_tree(next_buf_pytree)))
            return Ok((_pytree_to_tensor_tree(raw_res), b_check.value))

        out_pytree = vforward(jax_params, *jax_inputs, **bound_kw)
        return Ok((_pytree_to_tensor_tree(out_pytree), b_check.value))

    return PurePyTreeModule(
        params=lifted_params,
        buffers=lifted_buffers,
        forward_fn=_pure_forward,
    )


def wrap_jax_init_apply(
    init_fn: Callable[_InitP, PyTree],
    apply_fn: Callable[_ApplyP, PyTree],
    rng_key: ndarray,
    *sample_inputs: PyTree,
    buffer_keys: Sequence[str] = (),
    merge_buffers_into_params: bool = True,
    static_kwargs: Mapping[str, StaticArgValue] | None = None,
) -> PurePyTreeModule:
    """Initialize and wrap a functional JAX ``(init_fn, apply_fn)`` model pair into a ``PurePyTreeModule``.

    Supports both pure ``init_fn(rng_key, *sample_inputs) -> params`` functions and ``stax``-style
    ``init_fn(rng_key, input_shape) -> (output_shape, params)`` initializers.

    Args:
        init_fn: Parameter initialization function accepting ``(rng_key, *sample_inputs)``.
        apply_fn: Pure forward application function ``(params, *inputs, **static_kwargs) -> output``.
        rng_key: Stateless JAX PRNG key array of shape ``(2,)``.
        *sample_inputs: Sample input arrays or shape tuples forwarded to ``init_fn``.
        buffer_keys: Optional top-level parameter keys to partition into non-trainable ``buffers``.
        merge_buffers_into_params: Whether partitioned buffers are merged back into ``params`` on ``apply_fn`` calls.
        static_kwargs: Optional static keyword bindings passed to ``apply_fn``.

    Returns:
        PurePyTreeModule: Initialized and functionalized ``PurePyTreeModule``.
    """
    init_out = as_variadic_callable(init_fn)(rng_key, *sample_inputs)
    init_params: PyTree = init_out[1] if (isinstance(init_out, tuple) and len(init_out) == 2 and isinstance(init_out[0], tuple) and all(isinstance(d, int) and not isinstance(d, bool) for d in init_out[0])) else init_out
    return wrap_jax_model_pair(
        init_params,
        apply_fn,
        buffer_keys=buffer_keys,
        merge_buffers_into_params=merge_buffers_into_params,
        static_kwargs=static_kwargs,
    )


def hydrate_jax_params_from_archive(
    archive: FrozenTensorArchive,
    *,
    key_map: Mapping[str, str] | None = None,
    shapes: Mapping[str, Sequence[int]] | None = None,
    dtype: str = "float32",
) -> dict[str, ndarray]:
    """Hydrate a ``dict[str, ndarray]`` parameter dictionary from a canonical ``FrozenTensorArchive``.

    Args:
        archive: Immutable ``FrozenTensorArchive`` storing named flat float tuples.
        key_map: Optional mapping ``{target_param_key: source_archive_key}`` (defaults to identity over all archive entries).
        shapes: Optional mapping ``{target_param_key: target_shape}`` reshaping flat 1-D entries to N-D tensors.
        dtype: Target floating-point dtype string (defaults to ``"float32"``).

    Returns:
        dict[str, ndarray]: Dictionary of hydrated ``zero_jax`` ``ndarray`` parameters.

    Raises:
        ValueError: If ``key_map`` references an archive key absent from ``archive``.
    """
    raw_entries = archive.to_dict()
    resolved_pairs: list[tuple[str, str]] = [(str(dst_k), str(src_k)) for dst_k, src_k in key_map.items()] if key_map is not None else [(str(k), str(k)) for k in raw_entries]
    comp_dt = _encode_jax_dtype(dtype)
    hydrated: dict[str, ndarray] = {}
    with EagerExecutionScope(True):
        for dst_key, archive_key in resolved_pairs:
            if archive_key not in raw_entries:
                return raise_jax_boundary(
                    Err(
                        PyTreeStructureFault(
                            expected_leaves=len(resolved_pairs),
                            actual_leaves=len(raw_entries),
                            context=f"hydrate_jax_params_from_archive: missing archive key {archive_key!r} for {dst_key!r}",
                        )
                    )
                )
            flat_vals = list(raw_entries[archive_key])
            tensor = _compiler_array(flat_vals, dtype=comp_dt)
            if shapes is not None and dst_key in shapes:
                target_shape = tuple(int(d) for d in shapes[dst_key])
                tensor = _compiler_reshape(tensor, target_shape)
            hydrated[dst_key] = ndarray.from_compiler_tensor(tensor)
    return hydrated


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

ZERO_JAX_DIALECT_CONTRACT: FrontendDialectContract[ndarray, str, Device, JaxDialectModule, ndarray] = FrontendDialectContract(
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
    out_val: OpValue = _compiler_add(prod, p_res.value["b"])
    if not isinstance(out_val, Tensor):
        return Err(
            InvariantViolationFault(
                subsystem="zero_jax.sample_module",
                invariant="expected_tensor_output",
                context=f"Expected Tensor output from _compiler_add, got {type(out_val).__name__}",
            )
        )
    return Ok((out_val, buffers))


def build_default_dialect_samples() -> DialectLawSamples[ndarray, str, Device, JaxDialectModule, ndarray]:
    """Construct canonical sample values covering all five ``FrontendDialectContract`` law axes.

    Returns:
        DialectLawSamples[ndarray, str, Device, JaxDialectModule, ndarray]: Sample suite for law verification.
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
    "JaxDialectModule",
    "JaxForwardCallable",
    "PurePyTreeModule",
    "StaticArgValue",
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
    "hydrate_jax_params_from_archive",
    "verify_zero_jax_dialect_contract",
    "wrap_jax_init_apply",
    "wrap_jax_model_pair",
]
