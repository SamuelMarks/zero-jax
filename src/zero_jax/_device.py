"""Leaf logical computational ``Device`` definition shared across ``api`` and ``_algebra``."""

from __future__ import annotations

from zero_jax._types import ComparableProtocol


class Device:
    """Represents a logical computational device.

    Attributes:
        platform: The target execution platform name (e.g. ``"cpu"``).
        id: Logical device index.
    """

    def __init__(self, platform: str = "cpu", id: int = 0) -> None:
        """Initialize a ``Device`` instance.

        Args:
            platform: Platform identifier string.
            id: Logical integer device identifier.
        """
        self.platform = platform
        self.device_kind = platform
        self.id = id
        self.process_index = 0
        self.host_id = 0

    def __eq__(self, other: ComparableProtocol) -> bool:
        """Compare two ``Device`` instances for equality.

        Args:
            other: Comparison target.

        Returns:
            bool: ``True`` if platform and id match.
        """
        return isinstance(other, Device) and self.platform == other.platform and self.id == other.id

    def __hash__(self) -> int:
        """Return hash of the ``Device`` instance.

        Returns:
            int: Hash value.
        """
        return hash((self.platform, self.id))

    def __repr__(self) -> str:
        """Return canonical string representation of this device.

        Returns:
            str: Formatted device string.
        """
        return f"{self.platform}:{self.id}"


__all__ = [
    "Device",
]
