"""Offline unit tests for runner, reporting, SVG heatmap, and CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from repograph4m.cli import main
from repograph4m.packer import pack_repository
from repograph4m.report import render_markdown_report, render_svg_heatmap, summarize_eval_records
from repograph4m.runner import RunnerConfig, load_eval_records, run_repo_tasks
from repograph4m.schema import RepoGraphError
from repograph4m.tasks import generate_tasks_for_repo


def _make_mini_repo(root: Path) -> Path:
    pkg = root / "mini"
    pkg.mkdir(parents=True)
    (pkg / "a.py").write_text(
        'import os\nX = os.getenv("MINI_X")\nclass Alpha:\n    pass\n', encoding="utf-8"
    )
    (pkg / "b.py").write_text(
        'import os\nfrom mini.a import Alpha\nY = os.getenv("MINI_Y")\n', encoding="utf-8"
    )
    (pkg / "c.py").write_text("from mini.a import Alpha\nfrom mini.b import Y\n", encoding="utf-8")
    (pkg / "d.py").write_text("from mini.c import Y\n", encoding="utf-8")
    return root


def test_runner_streaming_resume_and_report(tmp_path: Path) -> None:
    repo = _make_mini_repo(tmp_path / "repo")
    snap = pack_repository(repo, repo_name="mini")
    tasks = generate_tasks_for_repo(snap, tasks_per_family=1)
    assert len(tasks) >= 3

    task_by_q = {t.question: t for t in tasks}
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["input"]
        matched = next(t for q, t in task_by_q.items() if q in prompt)
        key = "env_vars" if matched.metadata.get("mode") == "all_env_vars" else "files"
        ans = json.dumps({key: matched.ground_truth})
        completed = {
            "type": "response.completed",
            "response": {
                "output": [{"type": "message", "content": [{"type": "output_text", "text": ans}]}],
                "usage": {
                    "input_tokens": 5000,
                    "input_tokens_details": {"cached_tokens": 4000},
                    "output_tokens": 30,
                    "output_tokens_details": {"reasoning_tokens": 20},
                    "total_tokens": 5030,
                },
            },
        }
        sse = f"data: {json.dumps(completed)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode("utf-8"))

    out_jsonl = tmp_path / "eval.jsonl"
    cfg = RunnerConfig(stream=True, concurrency=1, max_retries=0, tpm_limit=100_000)
    recs = asyncio.run(
        run_repo_tasks(
            snap, tasks, cfg, output_jsonl=out_jsonl, transport=httpx.MockTransport(handler)
        )
    )
    assert calls["n"] == len(tasks)
    assert all(r.passed for r in recs)

    # Resume skips completed tasks
    recs2 = asyncio.run(
        run_repo_tasks(
            snap,
            tasks,
            cfg,
            output_jsonl=out_jsonl,
            resume=True,
            transport=httpx.MockTransport(handler),
        )
    )
    assert calls["n"] == len(tasks)
    assert len(recs2) == len(tasks)

    # Report + SVG via CLI
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "summary.json"
    svg_out = tmp_path / "heatmap.svg"
    assert (
        main(
            [
                "report",
                str(out_jsonl),
                "--markdown",
                str(md_out),
                "--summary-json",
                str(json_out),
                "--svg",
                str(svg_out),
            ]
        )
        == 0
    )
    assert "mini" in md_out.read_text(encoding="utf-8")
    assert svg_out.read_text(encoding="utf-8").startswith("<svg")
    loaded = load_eval_records(out_jsonl)
    summary = summarize_eval_records(loaded)
    assert summary["tokens"]["cache_hit_rate"] == 0.8


def test_empty_summary_and_config_validation() -> None:
    empty = summarize_eval_records([])
    assert empty["overall"]["mean_f1"] is None
    assert "No completed runs" in render_markdown_report(empty)
    assert render_svg_heatmap(empty).startswith("<svg")

    with pytest.raises(RepoGraphError):
        RunnerConfig(timeout_seconds=float("nan")).validate()
    with pytest.raises(RepoGraphError):
        RunnerConfig(api_mode="bogus").validate()
    with pytest.raises(RepoGraphError):
        RunnerConfig(base_url=" ").validate()
    with pytest.raises(RepoGraphError):
        RunnerConfig(model="").validate()


def test_runner_sse_error_chat_mode_no_resume_and_jsonl_validation(tmp_path: Path) -> None:
    repo = _make_mini_repo(tmp_path / "repo")
    snap = pack_repository(repo, repo_name="mini")
    tasks = generate_tasks_for_repo(snap, tasks_per_family=1)[:1]
    task = tasks[0]
    key = "env_vars" if task.metadata.get("mode") == "all_env_vars" else "files"
    good_ans = json.dumps({key: task.ground_truth})

    # 1. SSE error event must fail rather than silently scoring empty_response
    def sse_err_handler(request: httpx.Request) -> httpx.Response:
        sse = 'data: {"type": "error", "error": {"message": "overloaded"}}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=sse.encode("utf-8"))

    out_jsonl = tmp_path / "runs.jsonl"
    err_recs = asyncio.run(
        run_repo_tasks(
            snap,
            tasks,
            RunnerConfig(stream=True, max_retries=0),
            output_jsonl=out_jsonl,
            transport=httpx.MockTransport(sse_err_handler),
        )
    )
    assert len(err_recs) == 1
    assert err_recs[0].status == "error"
    assert err_recs[0].failure_mode == "api_error"

    # 2. Resume after error retries in chat mode and deduplicates the stale error record
    def chat_ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": good_ans}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            },
        )

    ok_recs = asyncio.run(
        run_repo_tasks(
            snap,
            tasks,
            RunnerConfig(api_mode="chat", stream=False, max_retries=0),
            output_jsonl=out_jsonl,
            resume=True,
            transport=httpx.MockTransport(chat_ok_handler),
        )
    )
    assert len(ok_recs) == 1
    assert ok_recs[0].status == "ok"
    assert ok_recs[0].passed is True

    # 3. resume=False truncates instead of duplicating records
    fresh_recs = asyncio.run(
        run_repo_tasks(
            snap,
            tasks,
            RunnerConfig(api_mode="chat", stream=False, max_retries=0),
            output_jsonl=out_jsonl,
            resume=False,
            transport=httpx.MockTransport(chat_ok_handler),
        )
    )
    assert len(fresh_recs) == 1
    assert len(load_eval_records(out_jsonl)) == 1

    # 4. Non-retryable 401 does not retry
    attempts = {"count": 0}

    def unauth_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(401, text="bad key")

    asyncio.run(
        run_repo_tasks(
            snap,
            tasks,
            RunnerConfig(api_mode="chat", stream=False, max_retries=3),
            transport=httpx.MockTransport(unauth_handler),
        )
    )
    assert attempts["count"] == 1

    # 5. Non-finite JSONL float & missing CLI report file fail cleanly
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        '{"task_id":"x","repo_name":"r","family":"f","model":"m","f1":NaN}\n',
        encoding="utf-8",
    )
    with pytest.raises(RepoGraphError):
        load_eval_records(bad_jsonl)
    assert main(["report", str(tmp_path / "missing.jsonl")]) == 2
    assert main(["pack", str(repo)]) == 0
    assert main(["generate", str(repo), "--tasks-per-family", "1"]) == 0
