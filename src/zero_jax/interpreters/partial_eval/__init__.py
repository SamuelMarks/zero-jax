"""Partial eval stubs."""

from __future__ import annotations

import zero_jax._compiler_proxy_ops as ops
from zero_jax._types import ArrayLikeSpec, ConfigValue, PyTree, TensorOrScalar

from . import config


def AbstractedAxesSpec(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``AbstractedAxesSpec``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.AbstractedAxesSpec(*args, **kwargs)


def Const(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``Const``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.Const(*args, **kwargs)


def ConstFoldRule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``ConstFoldRule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.ConstFoldRule(*args, **kwargs)


def DCERule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``DCERule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.DCERule(*args, **kwargs)


def ForwardingRule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``ForwardingRule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.ForwardingRule(*args, **kwargs)


def JaxprTracerRecipe(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``JaxprTracerRecipe``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.JaxprTracerRecipe(*args, **kwargs)


def ParamsUpdater(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``ParamsUpdater``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.ParamsUpdater(*args, **kwargs)


def PartialEvalCustomRule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``PartialEvalCustomRule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.PartialEvalCustomRule(*args, **kwargs)


def ResAvalUpdater(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``ResAvalUpdater``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.ResAvalUpdater(*args, **kwargs)


class AbstractedAxisName:
    """Frontend class for ``AbstractedAxisName``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class BoundedAxisSize:
    """Frontend class for ``BoundedAxisSize``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class ConstVar:
    """Frontend class for ``ConstVar``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class DebugInfo:
    """Frontend class for ``DebugInfo``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class DynamicJaxprTracer:
    """Frontend class for ``DynamicJaxprTracer``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class FreeVar:
    """Frontend class for ``FreeVar``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class Jaxpr:
    """Frontend class for ``Jaxpr``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class JaxprEqnRecipe:
    """Frontend class for ``JaxprEqnRecipe``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class JaxprStackFrame:
    """Frontend class for ``JaxprStackFrame``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class JaxprTrace:
    """Frontend class for ``JaxprTrace``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class JaxprTracer:
    """Frontend class for ``JaxprTracer``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class LambdaBinding:
    """Frontend class for ``LambdaBinding``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class PartialEvalCustomResult:
    """Frontend class for ``PartialEvalCustomResult``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class PartialVal:
    """Frontend class for ``PartialVal``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class TracerAsName:
    """Frontend class for ``TracerAsName``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class TracerId:
    """Frontend class for ``TracerId``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class Val:
    """Frontend class for ``Val``."""

    def __init__(self, *args: PyTree, id: PyTree = None, name: PyTree = None, value: PyTree = None, **kwargs: PyTree) -> None:
        """Initialize instance with optional configuration attributes.

        Args:
            *args: Positional arguments.
            id: Optional identifier.
            name: Optional name.
            value: Optional value.
            **kwargs: Additional keyword attributes.
        """
        self.args = args
        self.id = id
        self.name = name
        self.value = value
        self.kwargs = kwargs


class DynamicJaxprTrace(JaxprTrace):
    """Frontend class for ``DynamicJaxprTrace``."""


def abstract_eval_fun(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``abstract_eval_fun``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.abstract_eval_fun(*args, **kwargs)


def arg_info_all(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``arg_info_all``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.arg_info_all(*args, **kwargs)


def call_padding_rule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``call_padding_rule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.call_padding_rule(*args, **kwargs)


def call_partial_eval_custom_rule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``call_partial_eval_custom_rule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.call_partial_eval_custom_rule(*args, **kwargs)


def close_jaxpr(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``close_jaxpr``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.close_jaxpr(*args, **kwargs)


def closed_call_partial_eval_custom_rule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``closed_call_partial_eval_custom_rule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.closed_call_partial_eval_custom_rule(*args, **kwargs)


def convert_constvars_jaxpr(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``convert_constvars_jaxpr``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.convert_constvars_jaxpr(*args, **kwargs)


def convert_envvars_to_constvars(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``convert_envvars_to_constvars``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.convert_envvars_to_constvars(*args, **kwargs)


def convert_invars_to_constvars(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``convert_invars_to_constvars``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.convert_invars_to_constvars(*args, **kwargs)


def dce_jaxpr(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``dce_jaxpr``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.dce_jaxpr(*args, **kwargs)


def dce_jaxpr_call_rule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``dce_jaxpr_call_rule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.dce_jaxpr_call_rule(*args, **kwargs)


def dce_jaxpr_closed_call_rule(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``dce_jaxpr_closed_call_rule``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.dce_jaxpr_closed_call_rule(*args, **kwargs)


def dce_jaxpr_consts(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``dce_jaxpr_consts``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.dce_jaxpr_consts(*args, **kwargs)


def debug_info(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``debug_info``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.debug_info(*args, **kwargs)


def debug_info_final(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``debug_info_final``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.debug_info_final(*args, **kwargs)


def def_trivial_padding(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``def_trivial_padding``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.def_trivial_padding(*args, **kwargs)


def extend_jaxpr_stack(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``extend_jaxpr_stack``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.extend_jaxpr_stack(*args, **kwargs)


def infer_lambda_input_type(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``infer_lambda_input_type``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.infer_lambda_input_type(*args, **kwargs)


def instantiate_const_at(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``instantiate_const_at``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.instantiate_const_at(*args, **kwargs)


def make_jaxpr_effects(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``make_jaxpr_effects``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.make_jaxpr_effects(*args, **kwargs)


def move_binders_to_back(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``move_binders_to_back``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.move_binders_to_back(*args, **kwargs)


def move_binders_to_front(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``move_binders_to_front``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.move_binders_to_front(*args, **kwargs)


def new_eqn_recipe(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``new_eqn_recipe``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.new_eqn_recipe(*args, **kwargs)


def pad_jaxpr(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``pad_jaxpr``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.pad_jaxpr(*args, **kwargs)


def partial_eval_jaxpr_custom(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``partial_eval_jaxpr_custom``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.partial_eval_jaxpr_custom(*args, **kwargs)


def partial_eval_jaxpr_custom_rule_not_implemented(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``partial_eval_jaxpr_custom_rule_not_implemented``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.partial_eval_jaxpr_custom_rule_not_implemented(*args, **kwargs)


def partial_eval_jaxpr_nounits(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``partial_eval_jaxpr_nounits``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.partial_eval_jaxpr_nounits(*args, **kwargs)


def partial_eval_wrapper_nounits(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``partial_eval_wrapper_nounits``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.partial_eval_wrapper_nounits(*args, **kwargs)


def partition_pvals(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``partition_pvals``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.partition_pvals(*args, **kwargs)


def recipe_to_eqn(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``recipe_to_eqn``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.recipe_to_eqn(*args, **kwargs)


def result_info(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``result_info``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.result_info(*args, **kwargs)


def sig_info(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``sig_info``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.sig_info(*args, **kwargs)


def trace_to_jaxpr(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_jaxpr``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_jaxpr(*args, **kwargs)


def trace_to_jaxpr_dynamic(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_jaxpr_dynamic``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_jaxpr_dynamic(*args, **kwargs)


def trace_to_jaxpr_dynamic2(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_jaxpr_dynamic2``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_jaxpr_dynamic2(*args, **kwargs)


def trace_to_jaxpr_final(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_jaxpr_final``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_jaxpr_final(*args, **kwargs)


def trace_to_jaxpr_final2(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_jaxpr_final2``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_jaxpr_final2(*args, **kwargs)


def trace_to_jaxpr_nounits(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_jaxpr_nounits``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_jaxpr_nounits(*args, **kwargs)


def trace_to_subjaxpr(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_subjaxpr``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_subjaxpr(*args, **kwargs)


def trace_to_subjaxpr_dynamic(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_subjaxpr_dynamic``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_subjaxpr_dynamic(*args, **kwargs)


def trace_to_subjaxpr_dynamic2(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_subjaxpr_dynamic2``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_subjaxpr_dynamic2(*args, **kwargs)


def trace_to_subjaxpr_nounits(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_subjaxpr_nounits``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_subjaxpr_nounits(*args, **kwargs)


def trace_to_subjaxpr_nounits_dyn(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_subjaxpr_nounits_dyn``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_subjaxpr_nounits_dyn(*args, **kwargs)


def trace_to_subjaxpr_nounits_fwd(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trace_to_subjaxpr_nounits_fwd``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trace_to_subjaxpr_nounits_fwd(*args, **kwargs)


def tracers_to_jaxpr(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``tracers_to_jaxpr``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.tracers_to_jaxpr(*args, **kwargs)


def trivial_ctx(*args: PyTree, **kwargs: PyTree) -> TensorOrScalar:
    """Execute ``trivial_ctx``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
    return ops.trivial_ctx(*args, **kwargs)


import typing

import ml_switcheroo_compiler

import zero_jax._compiler_proxy_ops as _ops

partial_eval_jaxpr_custom_rules: dict[ArrayLikeSpec, ArrayLikeSpec] = {}


def call_param_updaters(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``call_param_updaters``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """


def call_partial_eval_rules(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``call_partial_eval_rules``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """


def const_fold_rules(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``const_fold_rules``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """


def custom_partial_eval_rules(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``custom_partial_eval_rules``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """


def custom_staging_rules(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``custom_staging_rules``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """


def dce_rules(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``dce_rules``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """


def forwarding_rules(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``forwarding_rules``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """


def padding_rules(*args: PyTree, **kwargs: PyTree) -> None:
    """Execute ``padding_rules``.

    Args:
        *args: Input parameter ``args``.
        **kwargs: Input parameter ``kwargs``.

    Returns:
        The operation result.
    """
