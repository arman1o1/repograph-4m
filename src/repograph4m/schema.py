"""Typed schemas, validators, and strict JSON serialization for repograph-4m."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any


class RepoGraphError(ValueError):
    """Domain validation error raised by repograph-4m."""


def validate_finite_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate that a numeric parameter is finite and within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RepoGraphError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise RepoGraphError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise RepoGraphError(f"{name} must be >= {min_value}, got {result}")
    if max_value is not None and result > max_value:
        raise RepoGraphError(f"{name} must be <= {max_value}, got {result}")
    return result


def validate_positive_int(value: int, name: str, *, min_value: int = 1) -> int:
    """Validate that an integer parameter is >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RepoGraphError(f"{name} must be an integer, got {type(value).__name__}")
    if value < min_value:
        raise RepoGraphError(f"{name} must be >= {min_value}, got {value}")
    return value


def safe_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize to strict JSON with allow_nan=False."""
    return json.dumps(obj, indent=indent, allow_nan=False, sort_keys=False)


@dataclass(frozen=True)
class PackedFile:
    """A single Python source file packed into a repository snapshot."""

    rel_path: str
    module_name: str
    content: str
    char_count: int


@dataclass(frozen=True)
class RepoSnapshot:
    """Deterministic packed snapshot of a Python repository."""

    repo_name: str
    root_path: str
    files: tuple[PackedFile, ...]
    packed_text: str
    total_chars: int
    estimated_tokens: int
    exclude_tests: bool = False


@dataclass(frozen=True)
class RepoTask:
    """An AST-verified whole-repository reasoning task."""

    task_id: str
    repo_name: str
    family: str
    question: str
    ground_truth: list[str]
    estimated_repo_tokens: int
    file_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_manifest_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskVerification:
    """Deterministic set-based verification outcome."""

    passed: bool
    f1: float
    precision: float
    recall: float
    expected: list[str]
    extracted: list[str]
    failure_mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalRecord:
    """Compact JSONL record for one executed whole-repository task."""

    task_id: str
    repo_name: str
    family: str
    model: str
    reasoning_effort: str
    file_count: int
    estimated_repo_tokens: int
    status: str  # "ok" | "error"
    passed: bool
    f1: float
    precision: float
    recall: float
    failure_mode: str | None
    expected_count: int
    extracted_count: int
    expected: list[str]
    extracted: list[str]
    raw_answer: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    ttft_seconds: float | None
    total_seconds: float
    error_message: str | None = None
    timestamp_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalRecord:
        if not isinstance(data, dict):
            raise ValueError(f"EvalRecord payload must be a JSON object, got {type(data).__name__}")
        expected_raw = data.get("expected")
        if expected_raw is None:
            expected_list: list[str] = []
        elif isinstance(expected_raw, list):
            expected_list = [str(item) for item in expected_raw]
        else:
            raise ValueError("expected must be a list")

        extracted_raw = data.get("extracted")
        if extracted_raw is None:
            extracted_list: list[str] = []
        elif isinstance(extracted_raw, list):
            extracted_list = [str(item) for item in extracted_raw]
        else:
            raise ValueError("extracted must be a list")

        passed_raw = data.get("passed", False)
        if not isinstance(passed_raw, bool):
            raise ValueError(f"passed must be a boolean, got {type(passed_raw).__name__}")

        ttft_raw = data.get("ttft_seconds")
        ttft_val = (
            validate_finite_float(ttft_raw, "ttft_seconds", min_value=0.0)
            if ttft_raw is not None
            else None
        )

        return cls(
            task_id=str(data["task_id"]),
            repo_name=str(data["repo_name"]),
            family=str(data["family"]),
            model=str(data["model"]),
            reasoning_effort=str(data.get("reasoning_effort", "low")),
            file_count=int(data.get("file_count", 0)),
            estimated_repo_tokens=int(data.get("estimated_repo_tokens", 0)),
            status=str(data.get("status", "ok")),
            passed=passed_raw,
            f1=validate_finite_float(data.get("f1", 0.0), "f1", min_value=0.0, max_value=1.0),
            precision=validate_finite_float(
                data.get("precision", 0.0), "precision", min_value=0.0, max_value=1.0
            ),
            recall=validate_finite_float(
                data.get("recall", 0.0), "recall", min_value=0.0, max_value=1.0
            ),
            failure_mode=data.get("failure_mode"),
            expected_count=int(data.get("expected_count", 0)),
            extracted_count=int(data.get("extracted_count", 0)),
            expected=expected_list,
            extracted=extracted_list,
            raw_answer=str(data.get("raw_answer", "")),
            input_tokens=int(data.get("input_tokens", 0)),
            cached_tokens=int(data.get("cached_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            reasoning_tokens=int(data.get("reasoning_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            ttft_seconds=ttft_val,
            total_seconds=validate_finite_float(
                data.get("total_seconds", 0.0), "total_seconds", min_value=0.0
            ),
            error_message=data.get("error_message"),
            timestamp_utc=str(data.get("timestamp_utc", "")),
        )
