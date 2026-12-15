"""numpy API routing for zero-jax."""

from __future__ import annotations

import typing

import ml_switcheroo_compiler

import zero_jax._compiler_proxy_ops as _ops
from zero_jax._types import ArrayLikeSpec, ArrayProtocol, ConfigValue, VariadicCallable

from . import fft, linalg
from .config import *
from .constants import *
from .lax_numpy import *
from .lax_numpy import _to_tensor, _wrap
from .polynomial import *
