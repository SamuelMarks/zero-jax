"""API parity checker against ml-ecosystem-snapshots (v0.0.11 ``jax_v0.12.2.json``)."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from scripts.run_checks import get_signatures as get_signatures
from scripts.run_checks import main as _run_checks_main
from scripts.run_checks import resolve_jax_snapshot_path as resolve_jax_snapshot_path
from scripts.run_checks import verify_ecosystem_snapshot as verify_ecosystem_snapshot


def main(argv: Sequence[str] | None = None) -> None:
    """Delegate API parity check to ``scripts.run_checks``.

    Args:
        argv: Optional list of command-line flags (e.g., ``["--update"]``).
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    _run_checks_main(["check_api_parity", *args])


__all__ = [
    "get_signatures",
    "main",
    "resolve_jax_snapshot_path",
    "verify_ecosystem_snapshot",
]

if __name__ == "__main__":
    main()
