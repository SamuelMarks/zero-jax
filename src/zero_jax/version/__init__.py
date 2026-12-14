"""Frontend API routing for jax.version."""

from __future__ import annotations

from zero_jax import __version__, __version_info__

from . import datetime, os, pathlib, subprocess


def annotations(name: str = "__future__.annotations") -> str:
    """Return the canonical annotation feature name for ``jax.version``.

    Args:
        name: Annotation feature identifier string.

    Returns:
        str: The canonical annotation feature identifier.
    """
    return name


__all__ = [
    "__version__",
    "__version_info__",
    "annotations",
    "datetime",
    "os",
    "pathlib",
    "subprocess",
]
