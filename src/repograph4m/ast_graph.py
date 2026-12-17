"""Pure-stdlib Python AST static analyzer for whole-repository dependency & config graphs."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import dataclass

from repograph4m.schema import PackedFile, RepoSnapshot


@dataclass(frozen=True)
class RepoASTGraph:
    """Static AST analysis results computed across all packed Python files."""

    repo_name: str
    module_to_path: dict[str, str]
    path_to_module: dict[str, str]
    # forward[src_path] = set of internal dst_paths imported by src_path
    forward_imports: dict[str, set[str]]
    # reverse[dst_path] = set of internal src_paths importing dst_path
    reverse_imports: dict[str, set[str]]
    # defined_symbols[path] = list of top-level class/function names defined in path
    defined_symbols: dict[str, list[str]]
    # symbol_importers[(defining_path, symbol_name)] = set of other file paths importing that symbol
    symbol_importers: dict[tuple[str, str], set[str]]
    # env_vars[var_name] = set of file paths reading that literal env var via os.environ / os.getenv
    env_vars: dict[str, set[str]]

    def transitive_reverse_blast(self, target_path: str) -> list[str]:
        """Return sorted list of all files that directly or transitively import target_path."""
        visited: set[str] = set()
        queue: deque[str] = deque(self.reverse_imports.get(target_path, set()))
        while queue:
            curr = queue.popleft()
            if curr == target_path or curr in visited:
                continue
            visited.add(curr)
            for nxt in self.reverse_imports.get(curr, set()):
                if nxt != target_path and nxt not in visited:
                    queue.append(nxt)
        return sorted(visited)

    def top_imported_hubs(self, k: int = 5) -> list[tuple[str, int]]:
        """Return top-k internal file paths ranked by direct in-degree (fan-in)."""
        if k <= 0:
            return []
        ranked = sorted(
            (
                (path, len(importers))
                for path, importers in self.reverse_imports.items()
                if importers
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:k]


def _resolve_relative_module(
    current_module: str, is_init: bool, level: int, module: str | None
) -> str:
    """Resolve a Python relative import (from ..foo import bar) to a dotted module name."""
    parts = current_module.split(".") if current_module else []
    if not is_init and parts:
        parts = parts[:-1]
    if level >= 1 and not parts and not is_init:
        return ""
    up = max(0, level - 1)
    if (level >= 2 and up >= len(parts)) or up > len(parts):
        return ""
    base = parts[: len(parts) - up] if up > 0 else parts
    if module:
        base = [*base, *module.split(".")]
    return ".".join(p for p in base if p)


def _match_internal_module(candidate: str, module_to_path: dict[str, str]) -> str | None:
    """Match a dotted import target to the most specific internal module in the repo."""
    if not candidate:
        return None
    if candidate in module_to_path:
        return module_to_path[candidate]
    parts = candidate.split(".")
    while len(parts) > 1:
        parts.pop()
        prefix = ".".join(parts)
        if prefix in module_to_path:
            return module_to_path[prefix]
    return None


def _is_valid_env_var_name(raw: str) -> str | None:
    val = raw.strip()
    if val and val.isascii() and val.replace("_", "").isalnum() and any(ch.isalpha() for ch in val):
        return val
    return None


def _extract_env_var_from_const(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _is_valid_env_var_name(node.value)
    return None


def _extract_os_aliases(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """Track module-level aliases for os, os.environ, and os.getenv."""
    os_names: set[str] = {"os"}
    environ_names: set[str] = set()
    getenv_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_names.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name == "environ":
                    environ_names.add(alias.asname or "environ")
                elif alias.name == "getenv":
                    getenv_names.add(alias.asname or "getenv")
    return os_names, environ_names, getenv_names


def _extract_env_var_reads(tree: ast.AST) -> set[str]:
    """Extract string-literal environment variable names read via os.environ or os.getenv."""
    os_names, environ_names, getenv_names = _extract_os_aliases(tree)
    found: set[str] = set()
    for node in ast.walk(tree):
        # os.getenv("FOO") or os.environ.get("FOO") / os.environ.pop("FOO")
        if isinstance(node, ast.Call):
            func = node.func
            is_env_call = False
            if isinstance(func, ast.Attribute):
                if (
                    (
                        func.attr == "getenv"
                        and isinstance(func.value, ast.Name)
                        and func.value.id in os_names
                    )
                    or (
                        func.attr in ("get", "pop")
                        and isinstance(func.value, ast.Attribute)
                        and func.value.attr == "environ"
                        and isinstance(func.value.value, ast.Name)
                        and func.value.value.id in os_names
                    )
                    or (
                        func.attr in ("get", "pop")
                        and isinstance(func.value, ast.Name)
                        and func.value.id in environ_names
                    )
                ):
                    is_env_call = True
            elif isinstance(func, ast.Name) and func.id in getenv_names:
                is_env_call = True

            if is_env_call:
                arg_node: ast.expr | None = node.args[0] if node.args else None
                if arg_node is None:
                    for kw in node.keywords:
                        if kw.arg == "key":
                            arg_node = kw.value
                            break
                if valid := _extract_env_var_from_const(arg_node):
                    found.add(valid)

        # os.environ["FOO"]
        elif isinstance(node, ast.Subscript):
            val_node = node.value
            is_environ = (
                isinstance(val_node, ast.Attribute)
                and val_node.attr == "environ"
                and isinstance(val_node.value, ast.Name)
                and val_node.value.id in os_names
            ) or (isinstance(val_node, ast.Name) and val_node.id in environ_names)
            if is_environ and (valid := _extract_env_var_from_const(node.slice)):
                found.add(valid)
    return found


def build_ast_graph(snapshot: RepoSnapshot) -> RepoASTGraph:
    """Parse every packed Python file with stdlib ast and construct the full dependency graph."""
    module_to_path: dict[str, str] = {}
    path_to_module: dict[str, str] = {}
    for pf in snapshot.files:
        path_to_module[pf.rel_path] = pf.module_name
        if not pf.module_name:
            continue
        existing_path = module_to_path.get(pf.module_name)
        if existing_path is None or (
            pf.rel_path.startswith("src/") and not existing_path.startswith("src/")
        ):
            module_to_path[pf.module_name] = pf.rel_path

    forward: dict[str, set[str]] = defaultdict(set)
    reverse: dict[str, set[str]] = defaultdict(set)
    defined_symbols: dict[str, list[str]] = defaultdict(list)
    symbol_importers: dict[tuple[str, str], set[str]] = defaultdict(set)
    env_vars: dict[str, set[str]] = defaultdict(set)

    # Pass 1: parse trees, collect top-level definitions & env vars
    parsed_trees: list[tuple[PackedFile, ast.Module]] = []
    symbol_owner: dict[tuple[str, str], str] = {}  # (path, sym) -> path
    for pf in snapshot.files:
        try:
            tree = ast.parse(pf.content, filename=pf.rel_path)
        except (SyntaxError, ValueError):
            continue
        parsed_trees.append((pf, tree))

        seen_syms: set[str] = set()
        for stmt in tree.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not stmt.name.startswith("_")
                and stmt.name not in seen_syms
            ):
                seen_syms.add(stmt.name)
                defined_symbols[pf.rel_path].append(stmt.name)
                symbol_owner[(pf.rel_path, stmt.name)] = pf.rel_path

        for var in _extract_env_var_reads(tree):
            env_vars[var].add(pf.rel_path)

    # Pass 2: resolve internal imports and cross-file symbol imports
    for pf, tree in parsed_trees:
        is_init = pf.rel_path.endswith("/__init__.py") or pf.rel_path == "__init__.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    dst = _match_internal_module(alias.name, module_to_path)
                    if dst and dst != pf.rel_path:
                        forward[pf.rel_path].add(dst)
                        reverse[dst].add(pf.rel_path)
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    resolved_mod = _resolve_relative_module(
                        pf.module_name, is_init, node.level, node.module
                    )
                else:
                    resolved_mod = node.module or ""

                dst_base = module_to_path.get(resolved_mod) if resolved_mod else None
                if dst_base and dst_base != pf.rel_path:
                    forward[pf.rel_path].add(dst_base)
                    reverse[dst_base].add(pf.rel_path)

                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub_mod = f"{resolved_mod}.{alias.name}" if resolved_mod else alias.name
                    dst_sub = module_to_path.get(sub_mod)
                    if dst_sub and dst_sub != pf.rel_path:
                        forward[pf.rel_path].add(dst_sub)
                        reverse[dst_sub].add(pf.rel_path)
                    if (
                        dst_base
                        and dst_base != pf.rel_path
                        and (dst_base, alias.name) in symbol_owner
                    ):
                        symbol_importers[(dst_base, alias.name)].add(pf.rel_path)

    return RepoASTGraph(
        repo_name=snapshot.repo_name,
        module_to_path=module_to_path,
        path_to_module=path_to_module,
        forward_imports=dict(forward),
        reverse_imports=dict(reverse),
        defined_symbols=dict(defined_symbols),
        symbol_importers=dict(symbol_importers),
        env_vars=dict(env_vars),
    )
