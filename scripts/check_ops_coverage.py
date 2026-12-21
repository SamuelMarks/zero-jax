"""Operations coverage checker for zero-jax grounded against ml-ecosystem-snapshots (v0.0.11)."""

from __future__ import annotations

from scripts.run_checks import main as _run_checks_main
from scripts.run_checks import resolve_jax_snapshot_path as resolve_jax_snapshot_path


def check_coverage() -> None:
    """Delegate operations coverage check to ``scripts.run_checks``."""
    _run_checks_main(["check_ops_coverage"])


__all__ = ["check_coverage", "resolve_jax_snapshot_path"]

if __name__ == "__main__":
    check_coverage()
