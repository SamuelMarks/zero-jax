"""Frontend API routing for zero-jax.lax."""

from __future__ import annotations

import typing

import ml_switcheroo_compiler

import zero_jax._compiler_proxy_ops as _ops
from zero_jax._device import Device as Device
from zero_jax._types import ConfigValue
from zero_jax.numpy.lax_numpy import ndarray as _ndarray

Array = _ndarray

from . import linalg
from .control_flow import *
from .missing_funcs import *
from .mock_p import *
from .primitives import *
from .types import *
