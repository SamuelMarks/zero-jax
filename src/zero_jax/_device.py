"""Leaf logical computational ``Device`` definition backed by Tier-0 ``ml_switcheroo_types.device``."""

from __future__ import annotations

from typing import TypeVar

import pydantic
from ml_switcheroo_types import Ok
from ml_switcheroo_types.device import (
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    DeviceType,
    parse_device_spec,
)
from ml_switcheroo_types.device import (
    Device as Tier0Device,
)

_CmpDevT = TypeVar("_CmpDevT")


def _coerce_jax_device(platform: DeviceType | str, id: int) -> tuple[DeviceType, int, str | None]:
    """Normalize JAX ``(platform, id)`` arguments into canonical Tier-0 ``(DeviceType, index, custom_platform)``.

    Args:
        platform: Hardware device enum member or platform specification string (e.g. ``"cpu"``, ``"gpu:1"``).
        id: Logical integer device ordinal.

    Returns:
        tuple[DeviceType, int, str | None]: Canonical ``(DeviceType, index, custom_platform)`` triple.
    """
    if isinstance(platform, DeviceType):
        return platform, id, None
    cleaned = platform.strip()
    parsed = parse_device_spec(cleaned)
    if isinstance(parsed, Ok):
        resolved_idx = parsed.value.index if ":" in cleaned else id
        return parsed.value.device_type, resolved_idx, None
    return DeviceType.CPU, id, cleaned or "cpu"


class Device(Tier0Device):
    """Logical computational device extending Tier-0 ``ml_switcheroo_types.device.Device``."""

    _custom_platform: str | None = pydantic.PrivateAttr(default=None)

    def __init__(self, platform: DeviceType | str = "cpu", id: int = 0) -> None:
        """Initialize a ``Device`` instance.

        Args:
            platform: Platform identifier string or ``DeviceType`` enum member.
            id: Logical non-negative integer device identifier.
        """
        resolved_type, resolved_idx, custom_platform = _coerce_jax_device(platform, id)
        super().__init__(device_type=resolved_type, index=resolved_idx)
        self._custom_platform = custom_platform

    @property
    def platform(self) -> str:
        """Return the target execution platform name (e.g. ``"cpu"``, ``"gpu"``, ``"tpu"``).

        Returns:
            str: Platform identifier string.
        """
        return self._custom_platform if self._custom_platform is not None else self.device_type.value

    @property
    def device_kind(self) -> str:
        """Return the hardware device kind identifier matching ``platform``.

        Returns:
            str: Hardware device kind string.
        """
        return self.platform

    @property
    def id(self) -> int:
        """Return the zero-based logical device ordinal.

        Returns:
            int: Logical device index.
        """
        return self.index

    @property
    def process_index(self) -> int:
        """Return the owning host process index in multi-host clusters.

        Returns:
            int: Process index (``0`` in single-process execution).
        """
        return 0

    @property
    def host_id(self) -> int:
        """Return the legacy host identifier alias for ``process_index``.

        Returns:
            int: Host identifier (``0`` in single-process execution).
        """
        return 0

    @property
    def type(self) -> str:
        """Return backend identifier string satisfying ``DeviceLikeProtocol``.

        Returns:
            str: Platform identifier string.
        """
        return self.platform

    def format_spec(self) -> str:
        """Render canonical ``'<platform>:<id>'`` wire string.

        Returns:
            str: Formatted device specification string.
        """
        return f"{self.platform}:{self.index}"

    def __eq__(self, other: _CmpDevT) -> bool:
        """Compare two ``Device`` (or Tier-0 ``Device``) instances for equality.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if platform and device ordinal match.
        """
        if isinstance(other, Device):
            return self.platform == other.platform and self.index == other.index
        if isinstance(other, Tier0Device):
            return self.platform == other.device_type.value and self.index == other.index
        return False

    def __hash__(self) -> int:
        """Return hash of ``(platform, index)`` consistent with ``__eq__``.

        Returns:
            int: Hash value.
        """
        return hash((self.platform, self.index))

    def __repr__(self) -> str:
        """Return canonical ``'<platform>:<id>'`` string representation of this device.

        Returns:
            str: Formatted device string.
        """
        return self.format_spec()


__all__ = [
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "Device",
    "DeviceType",
    "Tier0Device",
    "parse_device_spec",
]
