"""AST parser CLI entry point ensuring only Tier-0 ``ml_switcheroo_types`` and permitted internal imports."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from scripts.run_checks import ALLOWED_INTERNAL_SRC as ALLOWED_INTERNAL_SRC
from scripts.run_checks import main as _run_checks_main


def main(argv: Sequence[str] | None = None) -> None:
    """Delegate allowed imports check to ``scripts.run_checks``.

    Args:
        argv: Optional list of file paths to check.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    _run_checks_main(["check_allowed_imports", *args])


__all__ = ["ALLOWED_INTERNAL_SRC", "main"]

if __name__ == "__main__":
    main()
