"""Unit and 100% branch coverage tests for ``scripts/check_function_coverage.py``."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from scripts.check_function_coverage import check_function_coverage, main


def test_missing_coverage_json_file(tmp_path: Path) -> None:
    """Verify missing ``coverage.json`` reports a clean violation message.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    missing_cov = tmp_path / "does_not_exist.json"
    violations = check_function_coverage(cov_json_path=missing_cov, target_dirs=())
    assert len(violations) == 1
    assert "coverage JSON file does not exist" in violations[0]


def test_stubs_nested_defs_missing_files_and_uncovered_functions(tmp_path: Path) -> None:
    """Verify AST function coverage handles overloads, protocol stubs, nested defs, and uncovered bodies.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    sample_py = pkg_dir / "sample.py"
    untracked_py = pkg_dir / "untracked.py"

    sample_source = "\n".join(
        [
            '"""Sample module exercising every AST branch."""',
            "from typing import Protocol, overload",
            "",
            "def identity_dec(fn):",
            "    return fn",
            "",
            "@overload",
            "def overloaded_fn(x: int) -> int:",
            "    return x",
            "",
            "class SampleProto(Protocol):",
            "    def proto_with_doc(self) -> int:",
            '        """Docstring stub."""',
            "        ...",
            "",
            "    def proto_ellipsis_only(self) -> int:",
            "        ...",
            "",
            "@identity_dec",
            "def covered_outer(x: int) -> int:",
            '    """Covered function with nested function and nested class."""',
            "    class InnerClass:",
            "        value = 1",
            "",
            "    def uncovered_inner() -> int:",
            "        return 99",
            "",
            "    if x > 0:",
            "        return x + InnerClass.value",
            "    return 0",
            "",
            "def uncovered_no_doc() -> int:",
            "    y = 41 + 1",
            "    return y",
            "",
        ]
    )
    sample_py.write_text(sample_source, encoding="utf-8")
    untracked_py.write_text('"""Untracked module."""\ndef orphan() -> int:\n    return 1\n', encoding="utf-8")

    cov_payload = {
        "files": {
            sample_py.as_posix(): {
                "executed_lines": [4, 5, 22, 23, 28, 29],
                "excluded_lines": [],
            }
        }
    }
    cov_json = tmp_path / "coverage.json"
    cov_json.write_text(json.dumps(cov_payload), encoding="utf-8")

    # Directory target: checks both sample.py and untracked.py
    dir_violations = check_function_coverage(cov_json_path=cov_json, target_dirs=(str(pkg_dir),))
    assert any("untracked.py:1: File missing from coverage report" in v for v in dir_violations)
    assert any("Function 'uncovered_inner' was never executed" in v for v in dir_violations)
    assert any("Function 'uncovered_no_doc' was never executed" in v for v in dir_violations)
    assert not any("overloaded_fn" in v for v in dir_violations)
    assert not any("proto_with_doc" in v for v in dir_violations)
    assert not any("proto_ellipsis_only" in v for v in dir_violations)
    assert not any("covered_outer" in v for v in dir_violations)

    # Single-file target when all functions are covered via executed_lines + excluded_lines
    full_cov_payload = {
        "files": {
            sample_py.as_posix(): {
                "executed_lines": [4, 5, 22, 23, 26, 28, 29],
                "excluded_lines": [33, 34],
            }
        }
    }
    cov_json.write_text(json.dumps(full_cov_payload), encoding="utf-8")
    file_violations = check_function_coverage(cov_json_path=cov_json, target_dirs=(str(sample_py),))
    assert file_violations == []


def test_cli_main_exit_codes_and_default_argv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify ``main`` exit codes ``0`` and ``1`` with explicit ``argv`` and default ``sys.argv``.

    Args:
        tmp_path: Pytest temporary directory fixture.
        capsys: Pytest stdout/stderr capture fixture.
    """
    src_dir = tmp_path / "src" / "zero_jax"
    scripts_dir = tmp_path / "scripts"
    src_dir.mkdir(parents=True)
    scripts_dir.mkdir(parents=True)

    mod_a = src_dir / "mod_a.py"
    mod_b = scripts_dir / "mod_b.py"
    mod_a.write_text('"""Module A."""\ndef fa() -> int:\n    return 1\n', encoding="utf-8")
    mod_b.write_text('"""Module B."""\ndef fb() -> int:\n    return 2\n', encoding="utf-8")

    cov_json = tmp_path / "coverage.json"
    cov_json.write_text(
        json.dumps(
            {
                "files": {
                    "src/zero_jax/mod_a.py": {"executed_lines": [3], "excluded_lines": []},
                    "scripts/mod_b.py": {"executed_lines": [], "excluded_lines": []},
                }
            }
        ),
        encoding="utf-8",
    )

    rc_fail = main([str(cov_json), str(mod_a), str(mod_b)])
    out_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert "Function 'fb' was never executed" in out_fail

    cov_json.write_text(
        json.dumps(
            {
                "files": {
                    "src/zero_jax/mod_a.py": {"executed_lines": [3], "excluded_lines": []},
                    "scripts/mod_b.py": {"executed_lines": [3], "excluded_lines": []},
                }
            }
        ),
        encoding="utf-8",
    )

    orig_cwd = Path.cwd()
    orig_argv = list(sys.argv)
    try:
        os.chdir(tmp_path)
        sys.argv[:] = ["check_function_coverage.py"]
        rc_ok = main()
    finally:
        sys.argv[:] = orig_argv
        os.chdir(orig_cwd)

    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "100% function coverage check passed!" in out_ok
