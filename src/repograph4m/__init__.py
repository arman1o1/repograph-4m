"""repograph-4m – Whole-repository Python AST-verified multi-hop codebase reasoning benchmark."""

from repograph4m.ast_graph import RepoASTGraph, build_ast_graph
from repograph4m.packer import pack_repository, path_to_module_name
from repograph4m.report import render_markdown_report, render_svg_heatmap, summarize_eval_records
from repograph4m.runner import RunnerConfig, load_eval_records, run_repo_tasks
from repograph4m.schema import EvalRecord, RepoGraphError, RepoSnapshot, RepoTask, TaskVerification
from repograph4m.tasks import TASK_FAMILIES, generate_tasks_for_repo, verify_task_answer

__version__ = "0.1.0"

__all__ = [
    "TASK_FAMILIES",
    "EvalRecord",
    "RepoASTGraph",
    "RepoGraphError",
    "RepoSnapshot",
    "RepoTask",
    "RunnerConfig",
    "TaskVerification",
    "__version__",
    "build_ast_graph",
    "generate_tasks_for_repo",
    "load_eval_records",
    "pack_repository",
    "path_to_module_name",
    "render_markdown_report",
    "render_svg_heatmap",
    "run_repo_tasks",
    "summarize_eval_records",
    "verify_task_answer",
]
