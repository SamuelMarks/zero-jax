"""Module xla_client."""

import typing

import ml_switcheroo_compiler

import zero_jax._compiler_proxy_ops as _ops
from zero_jax._types import ArrayLikeSpec, ConfigValue, PyTree


class Client:
    """Frontend class for ``Client``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class FftType:
    """Frontend class for ``FftType``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class Frame:
    """Frontend class for ``Frame``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class Layout:
    """Frontend class for ``Layout``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class Mapping:
    """Frontend class for ``Mapping``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class Memory:
    """Frontend class for ``Memory``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class Shape:
    """Frontend class for ``Shape``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class XlaOp:
    """Frontend class for ``XlaOp``."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Execute ``__init__``.

        Args:
            *args: Input parameter ``args``.
            **kwargs: Input parameter ``kwargs``.
        """


class ArrayImpl:
    """Stub class for ArrayImpl."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize ArrayImpl.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class CompileOptions:
    """Stub class for CompileOptions."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize CompileOptions.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class ConvolutionDimensionNumbers:
    """Stub class for ConvolutionDimensionNumbers."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize ConvolutionDimensionNumbers.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class CurrentSourceInfoMetadata:
    """Stub class for CurrentSourceInfoMetadata."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize CurrentSourceInfoMetadata.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class CustomCallHandler:
    """Stub class for CustomCallHandler."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize CustomCallHandler.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class CustomCallTargetTraits:
    """Stub class for CustomCallTargetTraits."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize CustomCallTargetTraits.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class DTYPE_TO_XLA_ELEMENT_TYPE:
    """Stub class for DTYPE_TO_XLA_ELEMENT_TYPE."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize DTYPE_TO_XLA_ELEMENT_TYPE.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class Device:
    """Stub class for Device."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize Device.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class DeviceAssignment:
    """Stub class for DeviceAssignment."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize DeviceAssignment.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class DeviceList:
    """Stub class for DeviceList."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize DeviceList.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class DeviceTopology:
    """Stub class for DeviceTopology."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize DeviceTopology.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class DotDimensionNumbers:
    """Stub class for DotDimensionNumbers."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize DotDimensionNumbers.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class GSPMDSharding:
    """Stub class for GSPMDSharding."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize GSPMDSharding.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class GatherDimensionNumbers:
    """Stub class for GatherDimensionNumbers."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize GatherDimensionNumbers.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class HloSharding:
    """Stub class for HloSharding."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize HloSharding.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class HostBufferSemantics:
    """Stub class for HostBufferSemantics."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize HostBufferSemantics.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class LoadedExecutable:
    """Stub class for LoadedExecutable."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize LoadedExecutable.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class LoadedExecutable_execute:
    """Stub class for LoadedExecutable_execute."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize LoadedExecutable_execute.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class LoadedExecutable_execute_with_token:
    """Stub class for LoadedExecutable_execute_with_token."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize LoadedExecutable_execute_with_token.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class NamedSharding:
    """Stub class for NamedSharding."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize NamedSharding.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class OpMetadata:
    """Stub class for OpMetadata."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize OpMetadata.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class OpSharding:
    """Stub class for OpSharding."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize OpSharding.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class PaddingConfig:
    """Stub class for PaddingConfig."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize PaddingConfig.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class PaddingConfigDimension:
    """Stub class for PaddingConfigDimension."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize PaddingConfigDimension.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class PaddingType:
    """Stub class for PaddingType."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize PaddingType.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class PjRtLayout:
    """Stub class for PjRtLayout."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize PjRtLayout.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class PmapSharding:
    """Stub class for PmapSharding."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize PmapSharding.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class PrecisionConfig:
    """Stub class for PrecisionConfig."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize PrecisionConfig.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class PrimitiveType:
    """Stub class for PrimitiveType."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize PrimitiveType.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class ProgramShape:
    """Stub class for ProgramShape."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize ProgramShape.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class Protocol:
    """Stub class for Protocol."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize Protocol.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class ReplicaGroup:
    """Stub class for ReplicaGroup."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize ReplicaGroup.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class ScatterDimensionNumbers:
    """Stub class for ScatterDimensionNumbers."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize ScatterDimensionNumbers.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class Sequence:
    """Stub class for Sequence."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize Sequence.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class ShapeIndex:
    """Stub class for ShapeIndex."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize ShapeIndex.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class Sharding:
    """Stub class for Sharding."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize Sharding.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class SingleDeviceSharding:
    """Stub class for SingleDeviceSharding."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize SingleDeviceSharding.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class Traceback:
    """Stub class for Traceback."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize Traceback.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class Union:
    """Stub class for Union."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize Union.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class XLA_ELEMENT_TYPE_TO_DTYPE:
    """Stub class for XLA_ELEMENT_TYPE_TO_DTYPE."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize XLA_ELEMENT_TYPE_TO_DTYPE.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class XlaBuilder:
    """Stub class for XlaBuilder."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize XlaBuilder.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class XlaComputation:
    """Stub class for XlaComputation."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize XlaComputation.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


class XlaRuntimeError:
    """Stub class for XlaRuntimeError."""

    def __init__(self, *args: PyTree, **kwargs: PyTree) -> None:
        """Initialize XlaRuntimeError.

        Args:
            *args: Positional configuration arguments.
            **kwargs: Keyword configuration arguments.
        """
        self.args = args
        self.kwargs = kwargs


def annotations(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Return the canonical ``__future__.annotations`` stub value.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: ``None`` stub return value.
    """
    _ = (args, kwargs)
    return None


def array_result_handler(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for array_result_handler.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def batched_block_until_ready(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for batched_block_until_ready.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def batched_copy_array_to_devices_with_sharding(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for batched_copy_array_to_devices_with_sharding.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def batched_device_put(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for batched_device_put.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def bfloat16(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for bfloat16.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def check_and_canonicalize_memory_kind(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for check_and_canonicalize_memory_kind.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def custom_call_targets(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for custom_call_targets.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def dtype_to_etype(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route dtype_to_etype to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.dtype_to_etype(*args, **kwargs)


def encode_inspect_sharding_callback(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for encode_inspect_sharding_callback.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def execute_with_python_values(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route execute_with_python_values to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.execute_with_python_values(*args, **kwargs)


def execute_with_python_values_replicated(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route execute_with_python_values_replicated to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.execute_with_python_values_replicated(*args, **kwargs)


def float8_e4m3b11fnuz(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for float8_e4m3b11fnuz.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def float8_e4m3fn(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for float8_e4m3fn.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def float8_e4m3fnuz(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for float8_e4m3fnuz.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def float8_e5m2(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for float8_e5m2.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def float8_e5m2fnuz(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for float8_e5m2fnuz.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def generate_pjrt_gpu_plugin_options(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route generate_pjrt_gpu_plugin_options to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.generate_pjrt_gpu_plugin_options(*args, **kwargs)


def get_topology_for_devices(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for get_topology_for_devices.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def heap_profile(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route heap_profile to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.heap_profile(*args, **kwargs)


def initialize_pjrt_plugin(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route initialize_pjrt_plugin to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.initialize_pjrt_plugin(*args, **kwargs)


def load_pjrt_plugin_dynamically(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route load_pjrt_plugin_dynamically to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.load_pjrt_plugin_dynamically(*args, **kwargs)


def load_pjrt_plugin_with_c_api(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route load_pjrt_plugin_with_c_api to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.load_pjrt_plugin_with_c_api(*args, **kwargs)


def logger(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for logger.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def make_c_api_client(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_c_api_client to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_c_api_client(*args, **kwargs)


def make_c_api_device_topology(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_c_api_device_topology to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_c_api_device_topology(*args, **kwargs)


def make_convolution_dimension_numbers(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_convolution_dimension_numbers to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_convolution_dimension_numbers(*args, **kwargs)


def make_cpu_client(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_cpu_client to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_cpu_client(*args, **kwargs)


def make_dot_dimension_numbers(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_dot_dimension_numbers to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_dot_dimension_numbers(*args, **kwargs)


def make_gpu_client(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_gpu_client to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_gpu_client(*args, **kwargs)


def make_padding_config(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_padding_config to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_padding_config(*args, **kwargs)


def make_replica_groups(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_replica_groups to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_replica_groups(*args, **kwargs)


def make_tfrt_tpu_c_api_client(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_tfrt_tpu_c_api_client to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_tfrt_tpu_c_api_client(*args, **kwargs)


def make_tfrt_tpu_c_api_device_topology(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_tfrt_tpu_c_api_device_topology to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_tfrt_tpu_c_api_device_topology(*args, **kwargs)


def make_tpu_client(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route make_tpu_client to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.make_tpu_client(*args, **kwargs)


def mlir_api_version(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for mlir_api_version.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def pjrt_plugin_initialized(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route pjrt_plugin_initialized to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.pjrt_plugin_initialized(*args, **kwargs)


def pjrt_plugin_loaded(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route pjrt_plugin_loaded to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.pjrt_plugin_loaded(*args, **kwargs)


def register_custom_call_handler(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route register_custom_call_handler to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.register_custom_call_handler(*args, **kwargs)


def register_custom_call_partitioner(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for register_custom_call_partitioner.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None


def register_custom_call_target(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route register_custom_call_target to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.register_custom_call_target(*args, **kwargs)


def shape_from_pyval(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route shape_from_pyval to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.shape_from_pyval(*args, **kwargs)


def tracebacks(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route tracebacks to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.tracebacks(*args, **kwargs)


def weakref_lru_cache(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route weakref_lru_cache to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.weakref_lru_cache(*args, **kwargs)


def window_padding_type_to_pad_values(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Route window_padding_type_to_pad_values to the compiler proxy operation.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: Result of the compiler operation.
    """
    return _ops.window_padding_type_to_pad_values(*args, **kwargs)


def xla_platform_names(*args: PyTree, **kwargs: PyTree) -> ConfigValue:
    """Stub function for xla_platform_names.

    Args:
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        ConfigValue: None stub return value.
    """
    return None
