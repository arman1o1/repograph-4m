"""Offline unit tests for repository packing, AST graph analysis, and task verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from repograph4m.ast_graph import build_ast_graph
from repograph4m.packer import pack_repository, path_to_module_name
from repograph4m.schema import RepoGraphError, RepoTask
from repograph4m.tasks import generate_tasks_for_repo, verify_task_answer


def _make_sample_repo(root: Path) -> Path:
    pkg = root / "src" / "demo"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .core import Engine\n", encoding="utf-8")
    (pkg / "config.py").write_text(
        'import os\nHOST = os.getenv("DEMO_HOST", "localhost")\nPORT = os.environ["DEMO_PORT"]\n',
        encoding="utf-8",
    )
    (pkg / "core.py").write_text(
        'import os\nfrom .config import HOST\nDEBUG = os.environ.get("DEMO_DEBUG")\n\nclass Engine:\n    pass\n',
        encoding="utf-8",
    )
    (pkg / "worker.py").write_text(
        'import os\nfrom demo.core import Engine\nHOST2 = os.getenv("DEMO_HOST")\n',
        encoding="utf-8",
    )
    (pkg / "api.py").write_text(
        "from .worker import HOST2\nfrom .core import Engine\n",
        encoding="utf-8",
    )
    (pkg / "cli.py").write_text(
        "from demo.api import HOST2\nfrom demo.config import PORT\n",
        encoding="utf-8",
    )
    return root


def test_pack_and_ast_graph_accuracy(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    snap = pack_repository(repo, repo_name="demo")
    assert len(snap.files) == 6

    g = build_ast_graph(snap)
    # Transitive reverse blast of config.py: core -> worker, api, cli, __init__
    blast = g.transitive_reverse_blast("src/demo/config.py")
    assert "src/demo/core.py" in blast
    assert "src/demo/worker.py" in blast
    assert "src/demo/api.py" in blast
    assert "src/demo/cli.py" in blast
    assert "src/demo/config.py" not in blast

    # Symbol importers for Engine defined in core.py
    importers = g.symbol_importers[("src/demo/core.py", "Engine")]
    assert importers == {"src/demo/__init__.py", "src/demo/worker.py", "src/demo/api.py"}

    # Env vars
    assert set(g.env_vars.keys()) == {"DEMO_HOST", "DEMO_PORT", "DEMO_DEBUG"}
    assert g.env_vars["DEMO_HOST"] == {"src/demo/config.py", "src/demo/worker.py"}


def test_task_generation_and_verification(tmp_path: Path) -> None:
    repo = _make_sample_repo(tmp_path)
    snap = pack_repository(repo, repo_name="demo")
    tasks = generate_tasks_for_repo(snap, tasks_per_family=2)
    families = {t.family for t in tasks}
    assert {
        "reverse_import_blast",
        "symbol_importers",
        "env_var_audit",
        "top_hub_modules",
    } <= families

    for task in tasks:
        key = "env_vars" if task.metadata.get("mode") == "all_env_vars" else "files"
        exact = verify_task_answer(task, json.dumps({key: task.ground_truth}))
        assert exact.passed is True
        assert exact.f1 == 1.0

        empty = verify_task_answer(task, "")
        assert empty.passed is False
        assert empty.failure_mode == "empty_response"


def test_invalid_repo_and_family_raise_error(tmp_path: Path) -> None:
    with pytest.raises(RepoGraphError):
        pack_repository(tmp_path / "does_not_exist")
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(RepoGraphError):
        pack_repository(empty_dir)

    repo = _make_sample_repo(tmp_path / "valid")
    snap = pack_repository(repo, repo_name="demo")
    with pytest.raises(RepoGraphError):
        generate_tasks_for_repo(snap, families=("unknown_family",))


def test_ast_graph_edge_cases_and_packer_filters(tmp_path: Path) -> None:
    repo = tmp_path / "edge_repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "src" / "pkg" / "__init__.py").write_text(
        "class InitSym:\n    pass\n", encoding="utf-8"
    )
    # Missing submodule + beyond-top-level relative import must not resolve to pkg/__init__.py
    (repo / "src" / "pkg" / "caller.py").write_text(
        "from pkg.missing_sub import InitSym\n"
        "from ..outside import InitSym\n"
        "from os import environ\n"
        'A = environ.get("REAL_ENV")\n'
        'B = os.getenv(key="KW_ENV")\n'
        'C = request.environ["PATH_INFO"]\n',
        encoding="utf-8",
    )
    # Null byte in source should be skipped cleanly rather than crashing ast.parse
    (repo / "src" / "pkg" / "broken.py").write_bytes(b"x = 1\x00\n")
    # Test files excluded when exclude_tests=True
    (repo / "tests" / "conftest.py").write_text("import pkg\n", encoding="utf-8")
    (repo / "src" / "pkg" / "foo_test.py").write_text("import pkg\n", encoding="utf-8")

    snap = pack_repository(repo, repo_name="edge", exclude_tests=True)
    paths = [pf.rel_path for pf in snap.files]
    assert "tests/conftest.py" not in paths
    assert "src/pkg/foo_test.py" not in paths
    assert path_to_module_name(".\\src\\pkg\\__init__.py") == "pkg"

    g = build_ast_graph(snap)
    assert ("src/pkg/__init__.py", "InitSym") not in g.symbol_importers
    assert "src/pkg/__init__.py" not in g.forward_imports.get("src/pkg/caller.py", set())
    assert set(g.env_vars.keys()) == {"REAL_ENV", "KW_ENV"}
    assert g.top_imported_hubs(0) == []


def test_verification_json_priority_dot_paths_and_empty_truth() -> None:
    task = RepoTask(
        task_id="t1",
        repo_name="r",
        family="reverse_import_blast",
        question="q",
        ground_truth=[".github/ci.py"],
        estimated_repo_tokens=100,
        file_count=1,
    )
    # Trailing {note} prose must not shadow fenced JSON block; dot-prefix must survive
    ans = '```json\n{"files": ["./.github/ci.py"]}\n```\nNote: {see docs/other.py}'
    v = verify_task_answer(task, ans)
    assert v.passed is True
    assert v.extracted == [".github/ci.py"]

    # Explicit empty JSON list must not trigger regex fallback over prose
    v_empty_json = verify_task_answer(task, '{"files": []} // ignored src/fake.py')
    assert v_empty_json.passed is False
    assert v_empty_json.extracted == []

    # Empty ground_truth with explicit empty list passes with 1.0
    empty_task = RepoTask(
        task_id="t2",
        repo_name="r",
        family="reverse_import_blast",
        question="q",
        ground_truth=[],
        estimated_repo_tokens=100,
        file_count=1,
    )
    v_zero = verify_task_answer(empty_task, '{"files": []}')
    assert v_zero.passed is True
    assert v_zero.f1 == 1.0
