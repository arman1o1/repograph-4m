"""Scorecard aggregation, Markdown report generation, and standalone SVG heatmap for repograph-4m."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from html import escape
from statistics import median
from typing import Any

from repograph4m.schema import EvalRecord
from repograph4m.tasks import TASK_FAMILIES


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _fmt_sec(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}s"


def _fmt_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.0f}K"
    return str(count)


def summarize_eval_records(records: Sequence[EvalRecord]) -> dict[str, Any]:
    """Aggregate EvalRecord rows by repository, task family, and failure mode."""
    ok = [r for r in records if r.status == "ok"]
    err = [r for r in records if r.status != "ok"]

    total_input = sum(r.input_tokens for r in ok)
    total_cached = sum(r.cached_tokens for r in ok)
    total_output = sum(r.output_tokens for r in ok)
    total_reasoning = sum(r.reasoning_tokens for r in ok)
    total_tokens = sum(r.total_tokens for r in ok)
    cache_hit_rate = round(total_cached / total_input, 4) if total_input > 0 else 0.0

    # Order repos by median input tokens ascending
    repo_groups: dict[str, list[EvalRecord]] = defaultdict(list)
    for r in ok:
        repo_groups[r.repo_name].append(r)

    repos = sorted(
        repo_groups.keys(),
        key=lambda name: (
            median([r.input_tokens or r.estimated_repo_tokens for r in repo_groups[name]]),
            name,
        ),
    )
    families = [f for f in TASK_FAMILIES if any(r.family == f for r in ok)]
    for r in ok:
        if r.family not in families:
            families.append(r.family)

    by_repo: dict[str, dict[str, Any]] = {}
    for repo in repos:
        sub = repo_groups[repo]
        ttfts = [r.ttft_seconds for r in sub if r.ttft_seconds is not None]
        inp_sum = sum(r.input_tokens for r in sub)
        cached_sum = sum(r.cached_tokens for r in sub)
        by_repo[repo] = {
            "count": len(sub),
            "file_count": max(r.file_count for r in sub),
            "median_repo_tokens": int(
                median([r.input_tokens or r.estimated_repo_tokens for r in sub])
            ),
            "exact_match": round(sum(1 for r in sub if r.passed) / len(sub), 4),
            "mean_f1": round(sum(r.f1 for r in sub) / len(sub), 4),
            "mean_precision": round(sum(r.precision for r in sub) / len(sub), 4),
            "mean_recall": round(sum(r.recall for r in sub) / len(sub), 4),
            "cache_hit_rate": round(cached_sum / inp_sum, 4) if inp_sum > 0 else 0.0,
            "median_ttft_s": round(median(ttfts), 3) if ttfts else None,
            "input_tokens": inp_sum,
        }

    by_family: dict[str, dict[str, Any]] = {}
    for fam in families:
        sub = [r for r in ok if r.family == fam]
        by_family[fam] = {
            "count": len(sub),
            "exact_match": round(sum(1 for r in sub if r.passed) / len(sub), 4),
            "mean_f1": round(sum(r.f1 for r in sub) / len(sub), 4),
            "mean_precision": round(sum(r.precision for r in sub) / len(sub), 4),
            "mean_recall": round(sum(r.recall for r in sub) / len(sub), 4),
        }

    matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for repo in repos:
        for fam in families:
            cell = [r for r in repo_groups[repo] if r.family == fam]
            if not cell:
                continue
            matrix[repo][fam] = {
                "count": len(cell),
                "exact_match": round(sum(1 for r in cell if r.passed) / len(cell), 4),
                "mean_f1": round(sum(r.f1 for r in cell) / len(cell), 4),
            }

    failures = Counter(r.failure_mode for r in ok if not r.passed and r.failure_mode)

    return {
        "models": sorted({r.model for r in records}),
        "total_runs": len(records),
        "completed_runs": len(ok),
        "error_runs": len(err),
        "tokens": {
            "input_tokens": total_input,
            "cached_tokens": total_cached,
            "cache_hit_rate": cache_hit_rate,
            "output_tokens": total_output,
            "reasoning_tokens": total_reasoning,
            "total_tokens": total_tokens,
        },
        "overall": {
            "exact_match": round(sum(1 for r in ok if r.passed) / len(ok), 4) if ok else None,
            "mean_f1": round(sum(r.f1 for r in ok) / len(ok), 4) if ok else None,
            "mean_precision": round(sum(r.precision for r in ok) / len(ok), 4) if ok else None,
            "mean_recall": round(sum(r.recall for r in ok) / len(ok), 4) if ok else None,
        },
        "repos": repos,
        "families": families,
        "by_repo": by_repo,
        "by_family": by_family,
        "matrix": dict(matrix),
        "failure_modes": dict(failures.most_common()),
    }


def render_markdown_report(
    summary: dict[str, Any], *, title: str = "RepoGraph-4M Benchmark Report"
) -> str:
    """Render a concise Markdown scorecard from summarized eval records."""
    models = ", ".join(summary.get("models") or ["unknown"])
    tok = summary["tokens"]
    ov = summary["overall"]
    repos: list[str] = summary["repos"]
    families: list[str] = summary["families"]

    lines = [
        f"# {title}",
        "",
        f"- **Model(s):** `{models}`",
        f"- **Completed Tasks:** {summary['completed_runs']} / {summary['total_runs']} (errors: {summary['error_runs']})",
        f"- **Total Tokens Processed:** **{tok['total_tokens']:,}** ({_fmt_tokens(tok['total_tokens'])}) – input: {tok['input_tokens']:,}, cached: {tok['cached_tokens']:,} ({_fmt_pct(tok['cache_hit_rate'])}), output: {tok['output_tokens']:,}, reasoning: {tok['reasoning_tokens']:,}",
        f"- **Overall Mean F1:** **{_fmt_pct(ov['mean_f1'])}** · Exact Match: **{_fmt_pct(ov['exact_match'])}** · Precision: {_fmt_pct(ov['mean_precision'])} · Recall: {_fmt_pct(ov['mean_recall'])}",
        "",
    ]

    if not repos or not families:
        lines.append("_No completed runs available to tabulate._")
        return "\n".join(lines) + "\n"

    # Repo x Task Family Matrix (Mean F1)
    lines.append("## Repository × Task Family Matrix (Mean F1)")
    lines.append("")
    header = (
        "| Repository | Files | Repo Tokens | "
        + " | ".join(f"`{f}`" for f in families)
        + " | Overall F1 | Exact Match |"
    )
    sep = "| :--- | :---: | :---: | " + " | ".join(":---:" for _ in families) + " | :---: | :---: |"
    lines.extend([header, sep])
    for repo in repos:
        st = summary["by_repo"][repo]
        cells = []
        for fam in families:
            c = summary["matrix"].get(repo, {}).get(fam)
            cells.append(f"{_fmt_pct(c['mean_f1'])} ({c['count']})" if c else "-")
        lines.append(
            f"| `{repo}` | {st['file_count']} | {_fmt_tokens(st['median_repo_tokens'])} | "
            + " | ".join(cells)
            + f" | **{_fmt_pct(st['mean_f1'])}** | {_fmt_pct(st['exact_match'])} |"
        )
    lines.append("")

    # Per-repo latency & cache hit table
    lines.append("## Whole-Repo Latency & Prefix Cache Telemetry")
    lines.append("")
    lines.append(
        "| Repository | Tasks | Repo Tokens | Median TTFT | Cache Hit Rate | Total Input Tokens |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for repo in repos:
        st = summary["by_repo"][repo]
        lines.append(
            f"| `{repo}` | {st['count']} | {_fmt_tokens(st['median_repo_tokens'])} | "
            f"{_fmt_sec(st['median_ttft_s'])} | {_fmt_pct(st['cache_hit_rate'])} | {st['input_tokens']:,} |"
        )
    lines.append("")

    # Task family summary
    lines.append("## Performance by AST Task Family")
    lines.append("")
    lines.append("| Task Family | Tasks | Mean F1 | Exact Match | Precision | Recall |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for fam in families:
        st = summary["by_family"][fam]
        lines.append(
            f"| `{fam}` | {st['count']} | **{_fmt_pct(st['mean_f1'])}** | "
            f"{_fmt_pct(st['exact_match'])} | {_fmt_pct(st['mean_precision'])} | {_fmt_pct(st['mean_recall'])} |"
        )
    lines.append("")

    if summary.get("failure_modes"):
        lines.append("## Failure Mode Taxonomy")
        lines.append("")
        lines.append("| Failure Mode | Count |")
        lines.append("| :--- | :---: |")
        for mode, count in summary["failure_modes"].items():
            lines.append(f"| `{mode}` | {count} |")
        lines.append("")

    return "\n".join(lines)


def _cell_color(f1: float) -> tuple[str, str]:
    if f1 >= 0.85:
        return ("#15803d", "#ffffff")
    if f1 >= 0.65:
        return ("#4d7c0f", "#ffffff")
    if f1 >= 0.45:
        return ("#ca8a04", "#111827")
    if f1 >= 0.25:
        return ("#c2410c", "#ffffff")
    return ("#b91c1c", "#ffffff")


def render_svg_heatmap(
    summary: dict[str, Any],
    *,
    title: str = "RepoGraph-4M – Whole-Repository AST Reasoning F1 Heatmap",
) -> str:
    """Render a standalone dark-mode SVG heatmap (Repository × Task Family Mean F1)."""
    repos: list[str] = summary.get("repos") or []
    families: list[str] = summary.get("families") or []

    left_w = 210
    cell_w = 152
    cell_h = 48
    right_w = 112
    top_h = 96
    bottom_h = 52

    cols = max(1, len(families))
    rows = max(1, len(repos))
    width = left_w + cols * cell_w + right_w + 24
    height = top_h + rows * cell_h + bottom_h

    tok = summary["tokens"]["total_tokens"]
    subtitle = (
        f"Models: {', '.join(summary.get('models') or ['unknown'])}  •  "
        f"Total Tokens: {tok:,} ({_fmt_tokens(tok)})  •  "
        f"Mean F1: {_fmt_pct(summary['overall']['mean_f1'])}  •  "
        f"Exact Match: {_fmt_pct(summary['overall']['exact_match'])}"
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="24" y="34" fill="#f8fafc" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="18" font-weight="700">{escape(title)}</text>',
        f'<text x="24" y="56" fill="#94a3b8" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="12">{escape(subtitle)}</text>',
    ]

    for c, fam in enumerate(families):
        cx = left_w + c * cell_w + cell_w // 2
        parts.append(
            f'<text x="{cx}" y="{top_h - 14}" text-anchor="middle" fill="#cbd5e1" '
            f'font-family="ui-monospace, monospace" font-size="11" font-weight="600">{escape(fam)}</text>'
        )
    ov_x = left_w + cols * cell_w + right_w // 2
    parts.append(
        f'<text x="{ov_x}" y="{top_h - 14}" text-anchor="middle" fill="#38bdf8" '
        f'font-family="ui-monospace, monospace" font-size="11" font-weight="700">Repo F1</text>'
    )

    for r, repo in enumerate(repos):
        y = top_h + r * cell_h
        st = summary["by_repo"][repo]
        row_label = f"{repo} ({_fmt_tokens(st['median_repo_tokens'])})"
        parts.append(
            f'<text x="{left_w - 14}" y="{y + cell_h // 2 + 4}" text-anchor="end" fill="#e2e8f0" '
            f'font-family="ui-monospace, monospace" font-size="12" font-weight="600">{escape(row_label)}</text>'
        )
        for c, fam in enumerate(families):
            x = left_w + c * cell_w
            cell = summary["matrix"].get(repo, {}).get(fam)
            if cell is None:
                fill, fg, label = "#1e293b", "#64748b", "-"
            else:
                fill, fg = _cell_color(cell["mean_f1"])
                label = f"{cell['mean_f1'] * 100:.0f}% (n={cell['count']})"
            parts.append(
                f'<rect x="{x + 4}" y="{y + 4}" width="{cell_w - 8}" height="{cell_h - 8}" rx="6" fill="{fill}"/>'
            )
            parts.append(
                f'<text x="{x + cell_w // 2}" y="{y + cell_h // 2 + 4}" text-anchor="middle" fill="{fg}" '
                f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="700">{escape(label)}</text>'
            )

        ox = left_w + cols * cell_w
        ofill, ofg = _cell_color(st["mean_f1"])
        parts.append(
            f'<rect x="{ox + 8}" y="{y + 4}" width="{right_w - 16}" height="{cell_h - 8}" rx="6" fill="{ofill}" stroke="#38bdf8" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{ox + right_w // 2}" y="{y + cell_h // 2 + 4}" text-anchor="middle" fill="{ofg}" '
            f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="700">{st["mean_f1"] * 100:.1f}%</text>'
        )

    parts.append(
        f'<text x="24" y="{height - 16}" fill="#64748b" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">'
        "Generated by repograph-4m – 100% deterministic Python AST ground-truth F1 across unmodified OSS repositories"
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
