"""Command-line interface for repograph-4m."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from repograph4m.packer import DEFAULT_CHARS_PER_TOKEN, pack_repository
from repograph4m.report import render_markdown_report, render_svg_heatmap, summarize_eval_records
from repograph4m.runner import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    RunnerConfig,
    load_eval_records,
    run_repo_tasks,
)
from repograph4m.schema import RepoGraphError, safe_json_dumps
from repograph4m.tasks import TASK_FAMILIES, generate_tasks_for_repo


def _write_utf8(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            with contextlib.suppress(OSError, ValueError):
                stream.reconfigure(encoding="utf-8", errors="replace")


def _parse_families(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return TASK_FAMILIES
    fams = tuple(p.strip() for p in raw.split(",") if p.strip())
    for fam in fams:
        if fam not in TASK_FAMILIES:
            raise RepoGraphError(f"Unknown task family {fam!r}; expected one of {TASK_FAMILIES}")
    if not fams:
        raise RepoGraphError("At least one task family must be selected")
    return fams


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repograph-4m",
        description="Whole-repository Python AST-verified multi-hop codebase reasoning benchmark (145K-4M+ tokens).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # pack
    pack_p = sub.add_parser(
        "pack", help="Pack a local Python repository and print token/file stats."
    )
    pack_p.add_argument("repo_dir", type=Path)
    pack_p.add_argument("--name", default=None)
    pack_p.add_argument("--exclude-tests", action="store_true")
    pack_p.add_argument("--max-tokens", type=int, default=None)
    pack_p.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    pack_p.add_argument(
        "-o", "--output", type=Path, default=None, help="Optional output file for packed text."
    )

    # generate
    gen_p = sub.add_parser(
        "generate", help="Generate AST-verified ground-truth tasks for a local repo."
    )
    gen_p.add_argument("repo_dir", type=Path)
    gen_p.add_argument("--name", default=None)
    gen_p.add_argument("--families", default="all")
    gen_p.add_argument("--tasks-per-family", type=int, default=2)
    gen_p.add_argument("--exclude-tests", action="store_true")
    gen_p.add_argument("--max-tokens", type=int, default=None)
    gen_p.add_argument("-o", "--output", type=Path, default=None)

    # run
    run_p = sub.add_parser(
        "run", help="Run AST-verified whole-repo tasks against an OpenAI-compatible API."
    )
    run_p.add_argument("repo_dir", type=Path)
    run_p.add_argument("--name", default=None)
    run_p.add_argument("--families", default="all")
    run_p.add_argument("--tasks-per-family", type=int, default=2)
    run_p.add_argument("--exclude-tests", action="store_true")
    run_p.add_argument("--max-tokens", type=int, default=None)
    run_p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    run_p.add_argument("--model", default=DEFAULT_MODEL)
    run_p.add_argument("--api-key", default=None)
    run_p.add_argument("--api-mode", choices=["responses", "chat"], default="responses")
    run_p.add_argument("--reasoning-effort", default="low")
    run_p.add_argument("--concurrency", type=int, default=1)
    run_p.add_argument("--tpm-limit", type=int, default=None)
    run_p.add_argument("--timeout", type=float, default=420.0)
    run_p.add_argument("--max-retries", type=int, default=4)
    run_p.add_argument("--no-stream", action="store_true")
    run_p.add_argument("--no-resume", action="store_true")
    run_p.add_argument("-o", "--output", type=Path, required=True)

    # report
    rep_p = sub.add_parser(
        "report", help="Aggregate JSONL eval records into Markdown, JSON, and SVG heatmap."
    )
    rep_p.add_argument("input_jsonl", type=Path)
    rep_p.add_argument("--markdown", type=Path, default=None)
    rep_p.add_argument("--summary-json", type=Path, default=None)
    rep_p.add_argument("--svg", type=Path, default=None)
    rep_p.add_argument("--title", default="RepoGraph-4M Benchmark Report")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)

        if args.command == "pack":
            snap = pack_repository(
                args.repo_dir,
                repo_name=args.name,
                exclude_tests=args.exclude_tests,
                max_tokens=args.max_tokens,
                chars_per_token=args.chars_per_token,
            )
            if args.output is not None:
                _write_utf8(args.output, snap.packed_text)
            stats = {
                "repo_name": snap.repo_name,
                "file_count": len(snap.files),
                "total_chars": snap.total_chars,
                "estimated_tokens": snap.estimated_tokens,
                "exclude_tests": snap.exclude_tests,
            }
            sys.stdout.write(safe_json_dumps(stats, indent=2) + "\n")
            return 0

        if args.command == "generate":
            families = _parse_families(args.families)
            snap = pack_repository(
                args.repo_dir,
                repo_name=args.name,
                exclude_tests=args.exclude_tests,
                max_tokens=args.max_tokens,
            )
            tasks = generate_tasks_for_repo(
                snap, families=families, tasks_per_family=args.tasks_per_family
            )
            payload = safe_json_dumps(
                {
                    "repo_name": snap.repo_name,
                    "file_count": len(snap.files),
                    "estimated_repo_tokens": snap.estimated_tokens,
                    "task_count": len(tasks),
                    "tasks": [t.to_manifest_dict() for t in tasks],
                },
                indent=2,
            )
            if args.output is not None:
                _write_utf8(args.output, payload + "\n")
            else:
                sys.stdout.write(payload + "\n")
            return 0

        if args.command == "run":
            families = _parse_families(args.families)
            cfg = RunnerConfig(
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                api_mode=args.api_mode,
                reasoning_effort=args.reasoning_effort,
                concurrency=args.concurrency,
                tpm_limit=args.tpm_limit,
                timeout_seconds=args.timeout,
                max_retries=args.max_retries,
                stream=not args.no_stream,
            )
            cfg.validate()
            if not (
                cfg.api_key or os.environ.get("SUBQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
            ):
                raise RepoGraphError(
                    "API key missing. Set SUBQ_API_KEY (or OPENAI_API_KEY) or pass --api-key."
                )
            snap = pack_repository(
                args.repo_dir,
                repo_name=args.name,
                exclude_tests=args.exclude_tests,
                max_tokens=args.max_tokens,
            )
            tasks = generate_tasks_for_repo(
                snap, families=families, tasks_per_family=args.tasks_per_family
            )

            def _progress(rec) -> None:
                tag = "PASS" if rec.passed else ("ERR" if rec.status != "ok" else "FAIL")
                sys.stderr.write(
                    f"[{tag}] {rec.task_id} in={rec.input_tokens:,} cached={rec.cached_tokens:,} "
                    f"ttft={rec.ttft_seconds}s f1={rec.f1:.3f}\n"
                )

            records = asyncio.run(
                run_repo_tasks(
                    snap,
                    tasks,
                    cfg,
                    output_jsonl=args.output,
                    resume=not args.no_resume,
                    on_record=_progress,
                )
            )
            summary = summarize_eval_records(records)
            sys.stdout.write(safe_json_dumps(summary["tokens"], indent=2) + "\n")
            return 0

        if args.command == "report":
            if not args.input_jsonl.is_file():
                raise RepoGraphError(f"JSONL input file does not exist: {args.input_jsonl}")
            records = load_eval_records(args.input_jsonl)
            summary = summarize_eval_records(records)
            md = render_markdown_report(summary, title=args.title)
            if args.markdown is not None:
                _write_utf8(args.markdown, md)
            else:
                sys.stdout.write(md)
            if args.summary_json is not None:
                _write_utf8(args.summary_json, safe_json_dumps(summary, indent=2) + "\n")
            if args.svg is not None:
                _write_utf8(args.svg, render_svg_heatmap(summary, title=args.title))
            return 0

        return 2
    except BrokenPipeError:
        return 0
    except RepoGraphError as exc:
        sys.stderr.write(f"repograph-4m error: {exc}\n")
        return 2
    except OSError as exc:
        sys.stderr.write(f"repograph-4m I/O error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
