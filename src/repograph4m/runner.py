"""Async OpenAI Responses / Chat Completions runner with TPM pacing and JSONL checkpointing."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from repograph4m.schema import (
    EvalRecord,
    RepoGraphError,
    RepoSnapshot,
    RepoTask,
    safe_json_dumps,
    validate_finite_float,
    validate_positive_int,
)
from repograph4m.tasks import verify_task_answer

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"
DEFAULT_USER_AGENT = "repograph-4m/0.1.0"


class _SlidingWindowTpmLimiter:
    """Async sliding-window input-tokens-per-minute (TPM) pacer."""

    def __init__(self, tpm_limit: int, window_seconds: float = 61.0) -> None:
        self._limit = tpm_limit
        self._window = window_seconds
        self._events: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, estimated_tokens: int) -> None:
        cost = min(max(1, estimated_tokens), self._limit)
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._events and now - self._events[0][0] >= self._window:
                    self._events.popleft()
                used = sum(tok for _, tok in self._events)
                if used + cost <= self._limit or not self._events:
                    self._events.append((now, cost))
                    return
                wait_for = max(0.5, self._window - (now - self._events[0][0]) + 0.5)
            await asyncio.sleep(wait_for)


@dataclass(frozen=True)
class RunnerConfig:
    """Configuration for executing whole-repository tasks against an OpenAI-compatible API."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    api_mode: str = "responses"  # "responses" | "chat"
    reasoning_effort: str = "low"  # "low" | "high" | "max" | "none"
    concurrency: int = 1
    tpm_limit: int | None = None
    timeout_seconds: float = 420.0
    max_retries: int = 4
    stream: bool = True
    store: bool = False
    user_agent: str = DEFAULT_USER_AGENT

    def validate(self) -> None:
        if not self.base_url.strip():
            raise RepoGraphError("base_url must be a non-empty URL")
        if not self.model.strip():
            raise RepoGraphError("model must be a non-empty model ID")
        validate_positive_int(self.concurrency, "concurrency", min_value=1)
        if self.tpm_limit is not None:
            validate_positive_int(self.tpm_limit, "tpm_limit", min_value=1000)
        validate_finite_float(self.timeout_seconds, "timeout_seconds", min_value=1.0)
        validate_positive_int(self.max_retries, "max_retries", min_value=0)
        if self.api_mode not in ("responses", "chat"):
            raise RepoGraphError(f"api_mode must be 'responses' or 'chat', got {self.api_mode!r}")


def _extract_responses_text(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]
    parts: list[str] = []
    for item in payload.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for block in item.get("content", []) or []:
                if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
    return "".join(parts)


def _extract_usage(usage: dict[str, Any] | None) -> tuple[int, int, int, int, int]:
    if not isinstance(usage, dict):
        return (0, 0, 0, 0, 0)
    inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    tot = int(usage.get("total_tokens") or (inp + out))
    inp_d = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    out_d = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    cached = int(inp_d.get("cached_tokens") or 0) if isinstance(inp_d, dict) else 0
    reasoning = int(out_d.get("reasoning_tokens") or 0) if isinstance(out_d, dict) else 0
    return (inp, cached, out, reasoning, tot)


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        retry_after = exc.response.headers.get("retry-after")
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed > 0:
                    return min(90.0, parsed + 1.0)
            except ValueError:
                pass
        return min(65.0, 20.0 * (attempt + 1))
    return min(25.0, 2.0 ** (attempt + 1))


def _raise_for_status_with_body(resp: httpx.Response, body_text: str | None = None) -> None:
    if resp.status_code < 400:
        return
    err_body = (body_text if body_text is not None else resp.text)[:500]
    raise httpx.HTTPStatusError(
        f"HTTP {resp.status_code}: {err_body}",
        request=resp.request,
        response=resp,
    )


def _is_retryable_error(exc: Exception) -> bool:
    return not (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code in (400, 401, 403, 404, 422)
    )


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


async def _call_responses_api(
    client: httpx.AsyncClient,
    prompt: str,
    config: RunnerConfig,
) -> tuple[str, tuple[int, int, int, int, int], float | None, float]:
    body: dict[str, Any] = {
        "model": config.model,
        "input": prompt,
        "store": config.store,
        "stream": config.stream,
    }
    if config.reasoning_effort and config.reasoning_effort != "none":
        body["reasoning"] = {"effort": config.reasoning_effort}

    t0 = time.perf_counter()
    ttft: float | None = None

    if config.stream:
        deltas: list[str] = []
        completed_payload: dict[str, Any] | None = None
        async with client.stream("POST", "/responses", json=body) as resp:
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")
                _raise_for_status_with_body(resp, err_body)
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                et = ev.get("type", "")
                if et in ("error", "response.failed") or (
                    isinstance(ev.get("error"), dict) and ev["error"]
                ):
                    err_obj = ev.get("error") or ev.get("response", {}).get("error") or ev
                    raise RuntimeError(f"API stream error ({et}): {str(err_obj)[:300]}")
                if ttft is None and et in (
                    "response.output_text.delta",
                    "response.output_item.added",
                    "response.reasoning_summary_text.delta",
                ):
                    ttft = time.perf_counter() - t0
                if et == "response.output_text.delta" and isinstance(ev.get("delta"), str):
                    deltas.append(ev["delta"])
                elif et == "response.completed" and isinstance(ev.get("response"), dict):
                    completed_payload = ev["response"]

        total_s = time.perf_counter() - t0
        if completed_payload is not None:
            text = _extract_responses_text(completed_payload) or "".join(deltas)
            usage = _extract_usage(completed_payload.get("usage"))
        else:
            text = "".join(deltas)
            usage = (0, 0, 0, 0, 0)
        return text, usage, ttft, total_s

    resp = await client.post("/responses", json=body)
    _raise_for_status_with_body(resp)
    total_s = time.perf_counter() - t0
    payload = resp.json()
    return _extract_responses_text(payload), _extract_usage(payload.get("usage")), total_s, total_s


async def _call_chat_api(
    client: httpx.AsyncClient,
    prompt: str,
    config: RunnerConfig,
) -> tuple[str, tuple[int, int, int, int, int], float | None, float]:
    body: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = await client.post("/chat/completions", json=body)
    _raise_for_status_with_body(resp)
    total_s = time.perf_counter() - t0
    payload = resp.json()
    choices = payload.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            text = msg["content"]
    return text, _extract_usage(payload.get("usage")), total_s, total_s


def load_eval_records(jsonl_path: Path) -> list[EvalRecord]:
    """Load JSONL evaluation records with BOM-safe UTF-8 decoding."""
    if not jsonl_path.exists():
        return []
    records: list[EvalRecord] = []
    with jsonl_path.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped, parse_constant=_reject_non_finite)
                records.append(EvalRecord.from_dict(parsed))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise RepoGraphError(
                    f"Malformed JSONL record at {jsonl_path}:{line_no}: {exc}"
                ) from exc
    return records


def _deduplicate_records(records: Sequence[EvalRecord]) -> list[EvalRecord]:
    latest: dict[tuple[str, str, str], EvalRecord] = {}
    for rec in records:
        key = (rec.task_id, rec.model, rec.reasoning_effort)
        prev = latest.get(key)
        if prev is None or rec.status == "ok" or prev.status != "ok":
            latest[key] = rec
    return list(latest.values())


async def run_repo_tasks(
    snapshot: RepoSnapshot,
    tasks: Sequence[RepoTask],
    config: RunnerConfig,
    *,
    output_jsonl: Path | None = None,
    resume: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
    on_record: Callable[[EvalRecord], None] | None = None,
) -> list[EvalRecord]:
    """Execute whole-repository tasks sharing the same packed prefix for optimal KV-cache reuse."""
    config.validate()
    api_key = config.api_key or os.environ.get("SUBQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key and transport is None:
        raise RepoGraphError(
            "API key missing. Set SUBQ_API_KEY (or OPENAI_API_KEY) or pass --api-key."
        )

    existing: list[EvalRecord] = []
    completed: set[tuple[str, str, str]] = set()
    if output_jsonl is not None and resume and output_jsonl.exists():
        existing = load_eval_records(output_jsonl)
        for rec in existing:
            if rec.status == "ok":
                completed.add((rec.task_id, rec.model, rec.reasoning_effort))

    pending = [
        t for t in tasks if (t.task_id, config.model, config.reasoning_effort) not in completed
    ]
    if not pending:
        return _deduplicate_records(existing)

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if not resume:
            output_jsonl.write_text("", encoding="utf-8", newline="\n")

    headers = {
        "Authorization": f"Bearer {api_key or 'mock-key'}",
        "Content-Type": "application/json",
        "User-Agent": config.user_agent,
    }
    sem = asyncio.Semaphore(config.concurrency)
    tpm_limiter = _SlidingWindowTpmLimiter(config.tpm_limit) if config.tpm_limit else None
    file_lock = asyncio.Lock()
    new_records: list[EvalRecord] = []

    async with httpx.AsyncClient(
        base_url=config.base_url.rstrip("/"),
        headers=headers,
        timeout=httpx.Timeout(config.timeout_seconds, connect=30.0),
        transport=transport,
    ) as client:

        async def _run_one(task: RepoTask) -> EvalRecord:
            prompt = f"{snapshot.packed_text}\n\nTASK:\n{task.question}"
            last_error: str | None = None
            api_result: tuple[str, tuple[int, int, int, int, int], float | None, float] | None = (
                None
            )
            async with sem:
                for attempt in range(config.max_retries + 1):
                    try:
                        if tpm_limiter is not None:
                            await tpm_limiter.acquire(int(snapshot.estimated_tokens * 1.15))
                        if config.api_mode == "responses":
                            api_result = await _call_responses_api(client, prompt, config)
                        else:
                            api_result = await _call_chat_api(client, prompt, config)
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                        if attempt < config.max_retries and _is_retryable_error(exc):
                            await asyncio.sleep(_retry_delay_seconds(exc, attempt))
                        else:
                            break

            if api_result is not None:
                raw_text, usage, ttft, total_s = api_result
                verdict = verify_task_answer(task, raw_text)
                inp, cached, out, reasoning, tot = usage
                rec = EvalRecord(
                    task_id=task.task_id,
                    repo_name=task.repo_name,
                    family=task.family,
                    model=config.model,
                    reasoning_effort=config.reasoning_effort,
                    file_count=task.file_count,
                    estimated_repo_tokens=task.estimated_repo_tokens,
                    status="ok",
                    passed=verdict.passed,
                    f1=verdict.f1,
                    precision=verdict.precision,
                    recall=verdict.recall,
                    failure_mode=verdict.failure_mode,
                    expected_count=len(verdict.expected),
                    extracted_count=len(verdict.extracted),
                    expected=verdict.expected,
                    extracted=verdict.extracted,
                    raw_answer=raw_text[:2000],
                    input_tokens=inp,
                    cached_tokens=cached,
                    output_tokens=out,
                    reasoning_tokens=reasoning,
                    total_tokens=tot,
                    ttft_seconds=round(ttft, 3) if ttft is not None else None,
                    total_seconds=round(total_s, 3),
                    error_message=None,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                )
            else:
                rec = EvalRecord(
                    task_id=task.task_id,
                    repo_name=task.repo_name,
                    family=task.family,
                    model=config.model,
                    reasoning_effort=config.reasoning_effort,
                    file_count=task.file_count,
                    estimated_repo_tokens=task.estimated_repo_tokens,
                    status="error",
                    passed=False,
                    f1=0.0,
                    precision=0.0,
                    recall=0.0,
                    failure_mode="api_error",
                    expected_count=len(task.ground_truth),
                    extracted_count=0,
                    expected=task.ground_truth,
                    extracted=[],
                    raw_answer="",
                    input_tokens=0,
                    cached_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    ttft_seconds=None,
                    total_seconds=0.0,
                    error_message=last_error,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                )

            async with file_lock:
                new_records.append(rec)
                if output_jsonl is not None:
                    with output_jsonl.open("a", encoding="utf-8", newline="\n") as handle:
                        handle.write(safe_json_dumps(rec.to_dict()) + "\n")
                if on_record is not None:
                    on_record(rec)
            return rec

        await asyncio.gather(*(_run_one(t) for t in pending))

    return _deduplicate_records([*existing, *new_records])
