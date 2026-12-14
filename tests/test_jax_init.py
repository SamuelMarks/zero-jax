"""Tests for tests/test_jax_init.py."""

from __future__ import annotations

import zero_jax


def test_devices() -> None:
    """Execute ``test_devices``."""
    assert zero_jax.__version__ == "0.12.1"
    assert zero_jax.__version_info__ == (0, 12, 1)
    devices = zero_jax.devices()
    assert len(devices) == 1
    assert devices[0].platform == "numpy"

    local_devs = zero_jax.local_devices()
    assert len(local_devs) == 1
    assert local_devs[0].platform == "numpy"

    dev = zero_jax.Device("gpu")
    assert dev.platform == "gpu"

    assert zero_jax.device_get(5) == 5
