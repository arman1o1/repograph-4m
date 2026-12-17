"""Deterministic AST-grounded whole-repository task generation and set-F1 verification."""

from __future__ import annotations

import json
import re

from repograph4m.ast_graph import RepoASTGraph, build_ast_graph
from repograph4m.schema import (
    RepoGraphError,
    RepoSnapshot,
    RepoTask,
    TaskVerification,
    validate_positive_int,
)

TASK_FAMILIES: tuple[str, ...] = (
    "reverse_import_blast",
    "symbol_importers",
    "env_var_audit",
    "top_hub_modules",
)


def generate_tasks_for_repo(
    snapshot: RepoSnapshot,
    *,
    families: tuple[str, ...] = TASK_FAMILIES,
    tasks_per_family: int = 2,
    graph: RepoASTGraph | None = None,
) -> list[RepoTask]:
    """Generate deterministic, AST-verified whole-repository tasks from a RepoSnapshot."""
    validate_positive_int(tasks_per_family, "tasks_per_family", min_value=1)
    for fam in families:
        if fam not in TASK_FAMILIES:
            raise RepoGraphError(f"Unknown task family {fam!r}; expected one of {TASK_FAMILIES}")

    g = graph or build_ast_graph(snapshot)
    tasks: list[RepoTask] = []

    if "reverse_import_blast" in families:
        # Pick modules with moderate, well-bounded transitive blast radius (3..25 files)
        # so the ground truth is non-trivial yet compact enough for clean JSON output.
        candidates: list[tuple[str, list[str]]] = []
        for path in sorted(g.reverse_imports):
            blast = g.transitive_reverse_blast(path)
            if 3 <= len(blast) <= 25:
                candidates.append((path, blast))
        if not candidates:
            for path in sorted(g.reverse_imports):
                blast = g.transitive_reverse_blast(path)
                if 2 <= len(blast) <= 45:
                    candidates.append((path, blast))
        # Spread selection across sorted candidates for diversity
        candidates.sort(key=lambda item: (-len(item[1]), item[0]))
        step = max(1, len(candidates) // max(1, tasks_per_family))
        chosen = [candidates[i] for i in range(0, len(candidates), step)][:tasks_per_family]
        for idx, (target_path, blast) in enumerate(chosen, start=1):
            q = (
                f"Analyze the Python import graph across the ENTIRE repository above. "
                f"Find EVERY other file in the repository that directly OR transitively imports "
                f"`{target_path}` (including via relative imports or package imports). "
                f"Do not include `{target_path}` itself. "
                'Reply ONLY with a valid JSON object: {"files": ["path/to/file.py", ...]} '
                "using the exact relative paths from the <file path=...> headers, sorted alphabetically."
            )
            tasks.append(
                RepoTask(
                    task_id=f"{snapshot.repo_name}__reverse_import_blast_{idx}",
                    repo_name=snapshot.repo_name,
                    family="reverse_import_blast",
                    question=q,
                    ground_truth=sorted(blast),
                    estimated_repo_tokens=snapshot.estimated_tokens,
                    file_count=len(snapshot.files),
                    metadata={"target_file": target_path, "blast_count": len(blast)},
                )
            )

    if "symbol_importers" in families:
        sym_candidates: list[tuple[str, str, list[str]]] = []
        for (def_path, sym_name), importers in sorted(g.symbol_importers.items()):
            imp_list = sorted(importers)
            if 2 <= len(imp_list) <= 25:
                sym_candidates.append((def_path, sym_name, imp_list))
        sym_candidates.sort(key=lambda item: (-len(item[2]), item[0], item[1]))
        step = max(1, len(sym_candidates) // max(1, tasks_per_family))
        chosen_syms = [sym_candidates[i] for i in range(0, len(sym_candidates), step)][
            :tasks_per_family
        ]
        for idx, (def_path, sym_name, imp_list) in enumerate(chosen_syms, start=1):
            q = (
                f"Symbol `{sym_name}` is defined at top level in `{def_path}`. "
                f"Find EVERY other file in the repository that explicitly imports `{sym_name}` "
                f"from `{def_path}` (via `from ... import {sym_name}`, either absolute or relative). "
                'Reply ONLY with a valid JSON object: {"files": ["path/to/file.py", ...]} '
                "using the exact relative paths from the <file path=...> headers, sorted alphabetically."
            )
            tasks.append(
                RepoTask(
                    task_id=f"{snapshot.repo_name}__symbol_importers_{idx}",
                    repo_name=snapshot.repo_name,
                    family="symbol_importers",
                    question=q,
                    ground_truth=imp_list,
                    estimated_repo_tokens=snapshot.estimated_tokens,
                    file_count=len(snapshot.files),
                    metadata={
                        "defining_file": def_path,
                        "symbol": sym_name,
                        "importer_count": len(imp_list),
                    },
                )
            )

    if "env_var_audit" in families and g.env_vars:
        # Task 1: All env vars read across the repo (if <= 35) OR files reading a specific top env var
        all_vars = sorted(g.env_vars)
        added_env = 0
        if 2 <= len(all_vars) <= 35:
            q = (
                "Perform a whole-repository configuration security audit. "
                "Find EVERY string-literal environment variable name read via `os.environ[...]`, "
                "`os.environ.get(...)`, `os.environ.pop(...)`, or `os.getenv(...)` anywhere in the repository. "
                'Reply ONLY with a valid JSON object: {"env_vars": ["VAR_A", ...]} sorted alphabetically.'
            )
            tasks.append(
                RepoTask(
                    task_id=f"{snapshot.repo_name}__env_var_audit_all",
                    repo_name=snapshot.repo_name,
                    family="env_var_audit",
                    question=q,
                    ground_truth=all_vars,
                    estimated_repo_tokens=snapshot.estimated_tokens,
                    file_count=len(snapshot.files),
                    metadata={"mode": "all_env_vars", "var_count": len(all_vars)},
                )
            )
            added_env += 1

        # Additional env_var_audit tasks: which files read a specific high-frequency env var
        multi_file_vars = sorted(
            ((var, sorted(paths)) for var, paths in g.env_vars.items() if len(paths) >= 2),
            key=lambda item: (-len(item[1]), item[0]),
        )
        for idx, (var, paths) in enumerate(
            multi_file_vars[: max(0, tasks_per_family - added_env)], start=1
        ):
            q = (
                f"Find EVERY file in the repository that reads the environment variable `{var}` "
                "via `os.environ[...]`, `os.environ.get(...)`, `os.environ.pop(...)`, or `os.getenv(...)`. "
                'Reply ONLY with a valid JSON object: {"files": ["path/to/file.py", ...]} '
                "using the exact relative paths from the <file path=...> headers, sorted alphabetically."
            )
            tasks.append(
                RepoTask(
                    task_id=f"{snapshot.repo_name}__env_var_audit_var_{idx}",
                    repo_name=snapshot.repo_name,
                    family="env_var_audit",
                    question=q,
                    ground_truth=paths,
                    estimated_repo_tokens=snapshot.estimated_tokens,
                    file_count=len(snapshot.files),
                    metadata={"mode": "files_for_var", "env_var": var, "file_count": len(paths)},
                )
            )

    if "top_hub_modules" in families:
        # Global architecture topology: top-5 most directly imported internal modules
        # (breaks ties cleanly by only taking hubs with unambiguous counts, or top-3/top-5).
        for k_idx, k in enumerate((3, 5)[:tasks_per_family], start=1):
            hubs = g.top_imported_hubs(k=k + 1)
            if len(hubs) < k:
                continue
            top_k = [path for path, _ in hubs[:k]]
            q = (
                f"Compute the global internal import graph across the entire repository and identify "
                f"the TOP {k} most directly imported internal Python files (highest direct in-degree: "
                f"the {k} files imported by the largest number of other files in the repository, "
                f"breaking ties alphabetically by file path). "
                'Reply ONLY with a valid JSON object: {"files": ["path/to/file.py", ...]} '
                "using the exact relative paths from the <file path=...> headers."
            )
            tasks.append(
                RepoTask(
                    task_id=f"{snapshot.repo_name}__top_hub_modules_top{k}_{k_idx}",
                    repo_name=snapshot.repo_name,
                    family="top_hub_modules",
                    question=q,
                    ground_truth=sorted(top_k),
                    estimated_repo_tokens=snapshot.estimated_tokens,
                    file_count=len(snapshot.files),
                    metadata={"top_k": k, "hub_counts": dict(hubs[:k])},
                )
            )

    return tasks


def _extract_json_dict(raw_text: str) -> dict | None:
    text = raw_text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    bare_matches = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    for cand in [*reversed(fenced), *reversed(bare_matches)]:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _normalize_item(item: str, is_path: bool) -> str:
    cleaned = item.strip().strip("`").strip('"').strip("'")
    if is_path:
        cleaned = cleaned.replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        cleaned = cleaned.lstrip("/")
    return cleaned


def verify_task_answer(task: RepoTask, raw_answer: str) -> TaskVerification:
    """Deterministically grade a model answer against AST ground truth using Exact Match + F1."""
    is_env_names = task.metadata.get("mode") == "all_env_vars"
    expected_list = sorted({_normalize_item(x, not is_env_names) for x in task.ground_truth})
    expected_set = set(expected_list)

    text = raw_answer.strip()
    if not text:
        return TaskVerification(
            passed=False,
            f1=0.0,
            precision=0.0,
            recall=0.0,
            expected=expected_list,
            extracted=[],
            failure_mode="empty_response",
        )

    parsed = _extract_json_dict(text)
    raw_items: list[str] = []
    found_structured_list = False
    if parsed:
        for key in ("files", "env_vars", "modules", "items"):
            val = parsed.get(key)
            if isinstance(val, list):
                raw_items = [str(x) for x in val]
                found_structured_list = True
                break
    if not found_structured_list:
        if is_env_names:
            raw_items = re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", text)
        else:
            raw_items = re.findall(r"[A-Za-z0-9_./-]+\.py\b", text)

    extracted_list = sorted({_normalize_item(x, not is_env_names) for x in raw_items if x.strip()})
    extracted_set = set(extracted_list)

    tp = len(expected_set & extracted_set)
    fp = len(extracted_set - expected_set)
    fn = len(expected_set - extracted_set)

    if tp == 0 and fp == 0 and fn == 0:
        precision = recall = f1 = 1.0
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    passed = extracted_set == expected_set

    failure_mode: str | None = None
    if not passed:
        if tp == 0:
            failure_mode = "complete_miss"
        elif fn > 0 and fp == 0:
            failure_mode = "incomplete_recall"
        elif fp > 0 and fn == 0:
            failure_mode = "false_positive_overprediction"
        else:
            failure_mode = "mixed_precision_and_recall_error"

    return TaskVerification(
        passed=passed,
        f1=round(f1, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        expected=expected_list,
        extracted=extracted_list,
        failure_mode=failure_mode,
    )
