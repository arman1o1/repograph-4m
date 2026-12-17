"""Deterministic Python repository packer with token budgeting."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from repograph4m.schema import (
    PackedFile,
    RepoGraphError,
    RepoSnapshot,
    validate_finite_float,
    validate_positive_int,
)

DEFAULT_CHARS_PER_TOKEN = 3.3

_ALWAYS_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
        "node_modules",
        ".eggs",
    }
)

_TEST_AND_DOC_DIRS = frozenset(
    {
        "tests",
        "test",
        "testing",
        "docs",
        "doc",
        "docs_src",
        "examples",
        "benchmarks",
        "scripts",
    }
)


def path_to_module_name(rel_path: str) -> str:
    """Convert a POSIX relative .py path to a canonical dotted module name."""
    normalized = rel_path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    parts = list(PurePosixPath(normalized).parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if parts and parts[-1] == "__init__.py":
        parts = parts[:-1]
    elif parts and parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]
    return ".".join(p for p in parts if p)


def _should_skip_dir(dirname: str, *, exclude_tests: bool) -> bool:
    lower = dirname.lower()
    if lower in _ALWAYS_SKIP_DIRS or lower.endswith(".egg-info"):
        return True
    return exclude_tests and lower in _TEST_AND_DOC_DIRS


def pack_repository(
    repo_dir: Path,
    *,
    repo_name: str | None = None,
    exclude_tests: bool = False,
    max_tokens: int | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> RepoSnapshot:
    """Deterministically pack all Python files of a local repository into a single prompt prefix."""
    try:
        root = Path(repo_dir).resolve()
        exists = root.exists() and root.is_dir()
    except OSError as exc:
        raise RepoGraphError(f"Invalid repository path: {repo_dir}") from exc
    if not exists:
        raise RepoGraphError(f"Repository directory does not exist: {repo_dir}")

    cpt = validate_finite_float(chars_per_token, "chars_per_token", min_value=0.5, max_value=20.0)
    char_budget = (
        int(validate_positive_int(max_tokens, "max_tokens", min_value=1024) * cpt)
        if max_tokens is not None
        else None
    )

    candidates: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dirnames[:] = sorted(
            d for d in dirnames if not _should_skip_dir(d, exclude_tests=exclude_tests)
        )
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            if exclude_tests and (
                fname.startswith("test_") or fname.endswith("_test.py") or fname == "conftest.py"
            ):
                continue
            path = Path(dirpath) / fname
            if path.is_file():
                candidates.append(path)
    candidates.sort(key=lambda p: p.relative_to(root).as_posix())

    effective_name = repo_name or root.name or "repository"
    footer = "=== END REPOSITORY ===\n"
    packed_files: list[PackedFile] = []
    chunks: list[str] = [f"=== REPOSITORY: {effective_name} ===\n"]
    running_chars = len(chunks[0])

    for path in candidates:
        rel_posix = path.relative_to(root).as_posix()
        try:
            content = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        block = f'<file path="{rel_posix}">\n{content}\n</file>\n'
        if char_budget is not None and running_chars + len(block) + len(footer) > char_budget:
            continue
        packed_files.append(
            PackedFile(
                rel_path=rel_posix,
                module_name=path_to_module_name(rel_posix),
                content=content,
                char_count=len(content),
            )
        )
        chunks.append(block)
        running_chars += len(block)

    if not packed_files:
        raise RepoGraphError(f"No Python files found in repository: {root}")

    chunks.append(footer)
    packed_text = "".join(chunks)
    total_chars = len(packed_text)
    est_tokens = max(1, int(round(total_chars / cpt)))

    return RepoSnapshot(
        repo_name=effective_name,
        root_path=str(root),
        files=tuple(packed_files),
        packed_text=packed_text,
        total_chars=total_chars,
        estimated_tokens=est_tokens,
        exclude_tests=exclude_tests,
    )
