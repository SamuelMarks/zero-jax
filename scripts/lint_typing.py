"""AST-based static typing and anti-reflection linter for zero-jax."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.run_checks import cmd_check_strict_typing

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the strict typing and anti-reflection check across zero-jax.

    Args:
        argv: Optional list of file/directory paths to scan.
    """
    files = list(argv) if argv is not None else sys.argv[1:]
    cmd_check_strict_typing(argparse.Namespace(files=files))


if __name__ == "__main__":
    main()
