"""Repository checks run by CI and by the pre-commit hook.

Standard library only, so it runs before anything is installed.

Usage::

    python scripts/check_repo.py scans      # no medical images, no file over 5 MB
    python scripts/check_repo.py rules      # no hard-coded case IDs in src/
    python scripts/check_repo.py notebooks  # notebooks were run top to bottom without errors

Each subcommand prints every problem it finds and exits non-zero if there are any.
These checks guard the repository's rules; they say nothing about whether the
method works.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Medical-image extensions that must never be tracked (matched case-insensitively).
SCAN_EXTENSIONS = (".nii", ".nii.gz", ".nrrd", ".mha", ".mhd", ".dcm")

#: Largest tracked file allowed, in bytes. No allowlist: change it here, in a reviewed PR.
MAX_FILE_BYTES = 5_000_000

#: Patterns that look like a hard-coded case identifier in library code.
CASE_ID_PATTERNS = (
    re.compile(r"subject\d+", re.IGNORECASE),
    re.compile(r"case_id\s*=="),
    re.compile(r"case_id\s*in\s*[\[\(\{]"),
)

#: Only library code is searched; notebooks, tests and docs may list cases.
RULES_DIRS = ("src",)


def tracked_files() -> list[str]:
    """Paths of every file git tracks, relative to the repository root."""
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def check_scans() -> list[str]:
    """Problems: tracked medical-image files and tracked files over the size limit."""
    problems = []
    for rel in tracked_files():
        if rel.lower().endswith(SCAN_EXTENSIONS):
            problems.append(f"{rel}: medical-image file type is not allowed in the repository")
        path = REPO_ROOT / rel
        if path.is_file():
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                problems.append(f"{rel}: {size:,} bytes, over the {MAX_FILE_BYTES:,}-byte limit")
    return problems


def check_rules() -> list[str]:
    """Problems: hard-coded case identifiers in library code (file:line)."""
    problems = []
    for folder in RULES_DIRS:
        for path in sorted((REPO_ROOT / folder).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            lines = path.read_text(encoding="utf-8").splitlines()
            for lineno, line in enumerate(lines, start=1):
                for pattern in CASE_ID_PATTERNS:
                    match = pattern.search(line)
                    if match:
                        problems.append(
                            f"{rel}:{lineno}: looks like a hard-coded case ID "
                            f"({match.group(0)!r}): {line.strip()}"
                        )
    return problems


def check_notebook(path: Path) -> list[str]:
    """Problems in one notebook: unexecuted cells, out-of-order counts, error outputs."""
    rel = path.relative_to(REPO_ROOT).as_posix()
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        return [f"{rel}: cannot read notebook ({err})"]

    problems = []
    expected = 1
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        if not source.strip():
            continue
        count = cell.get("execution_count")
        if count is None:
            problems.append(f"{rel}: cell {i} was not executed")
        elif count != expected:
            problems.append(
                f"{rel}: cell {i} has execution_count {count}, expected {expected} "
                "(run the notebook top to bottom once, e.g. Restart Kernel and Run All)"
            )
        if count is not None:
            expected = count + 1
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                problems.append(
                    f"{rel}: cell {i} has an error output ({output.get('ename', 'error')})"
                )
    return problems


def check_notebooks() -> list[str]:
    """Problems across every notebook under ``notebooks/``."""
    problems = []
    for path in sorted((REPO_ROOT / "notebooks").rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        problems.extend(check_notebook(path))
    return problems


CHECKS = {
    "scans": (check_scans, "no medical images and no file over 5 MB"),
    "rules": (check_rules, "no hard-coded case IDs in library code"),
    "notebooks": (check_notebooks, "notebooks executed top to bottom without errors"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("check", choices=sorted(CHECKS))
    args = parser.parse_args(argv)

    func, description = CHECKS[args.check]
    problems = func()
    if problems:
        print(f"check_repo {args.check}: {len(problems)} problem(s) ({description})")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"check_repo {args.check}: OK ({description})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
