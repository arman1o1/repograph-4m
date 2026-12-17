# repograph-4m

**Whole-repository Python `ast`-verified multi-hop codebase reasoning benchmark and CLI for ultra-long-context LLMs (145K to 4M+ tokens).**

Synthetic needle-in-a-haystack benchmarks rarely reflect what happens when you dump an **entire unmodified open-source repository** (hundreds to thousands of Python files with relative imports, re-exports, and scattered config reads) into a multi-million-token prompt. `repograph-4m` deterministically packs real local Python repositories, builds ground-truth dependency and configuration graphs using Python's stdlib `ast`, generates verifiable whole-repo reasoning tasks, and grades LLM responses with **100% deterministic set Precision / Recall / F1 / Exact Match** (zero LLM-as-judge noise).

![RepoGraph-4M SubQ Savant 1.4 109.0M-Token F1 Heatmap](results/savant_1_4_repograph_heatmap.svg)

---

## Live Empirical Benchmark: SubQ Savant 1.4 (109.0M Tokens Across 7 Real OSS Repos)

Bundled in [`results/`](results/) is a complete **77-task, 109,008,678-token** live evaluation of **`subq-savant-1.4`** across real unmodified snapshots of `httpx`, `rich`, `fastapi`, `pytest`, `django` (evaluated at 3 snapshot sizes: `django-core`, `django-3.4m`, `django-3.5m`), `huggingface/trl`, and `pydantic` (spanning **60 to 3,163 files** and **145K to 2.67M actual input tokens** per prompt):

- **Total Tokens Processed:** `109,008,678` (`108,582,141` input · `27,150,848` cached [`25.0%`] · `426,537` output · `418,221` reasoning)
- **Overall Mean F1:** **85.5%** · **Precision:** **89.9%** · **Recall:** **84.2%** · **Exact Match:** **46.8%**

### Repository × Task Family Matrix (Mean F1)

| Repository | Files | Repo Tokens | `reverse_import_blast` | `symbol_importers` | `env_var_audit` | `top_hub_modules` | Overall F1 | Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `httpx` | 60 | 145K | 97.2% (3) | 100.0% (3) | 66.7% (1) | 100.0% (2) | **95.4%** | 55.6% |
| `rich` | 212 | 531K | 98.4% (3) | 100.0% (3) | 31.6% (1) | 90.0% (2) | **89.6%** | 66.7% |
| `fastapi` | 1243 | 996K | 100.0% (3) | 99.0% (3) | 51.5% (3) | 83.3% (2) | **83.5%** | 54.5% |
| `pytest` | 274 | 1.00M | - | 98.2% (3) | 97.9% (3) | 80.0% (2) | **93.5%** | 62.5% |
| `django-core` | 902 | 1.32M | 94.1% (2) | 100.0% (2) | 67.9% (2) | 83.3% (2) | **86.3%** | 37.5% |
| `trl` | 365 | 1.74M | 92.8% (2) | 88.6% (2) | 98.5% (2) | 26.7% (2) | **76.6%** | 25.0% |
| `pydantic` | 3163 | 2.27M | 64.7% (3) | 87.4% (3) | 91.1% (3) | 56.7% (2) | **76.6%** | 27.3% |
| `django-3.4m` | 1604 | 2.59M | 93.1% (2) | 100.0% (1) | 77.5% (2) | 100.0% (1) | **90.2%** | 50.0% |
| `django-3.5m` | 1659 | 2.67M | 80.0% (1) | 100.0% (2) | 76.7% (2) | 63.3% (2) | **80.0%** | 42.9% |

### Performance by AST Task Family

| Task Family | Tasks | Mean F1 | Exact Match | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `symbol_importers` | 22 | **96.9%** | 72.7% | 99.8% | 95.0% |
| `reverse_import_blast` | 19 | **90.6%** | 42.1% | 92.8% | 89.2% |
| `env_var_audit` | 19 | **76.9%** | 26.3% | 89.3% | 75.5% |
| `top_hub_modules` | 17 | **74.5%** | 41.2% | 74.5% | 74.5% |

### Key Empirical Findings

1. **Real codebases expose a sharp precision-vs-recall asymmetry:** Across 77 whole-repo tasks, Savant 1.4 achieved **99.8% precision** on `symbol_importers` and **89.9% precision** overall – almost never hallucinating nonexistent file paths – while `incomplete_recall` accounted for the largest share of non-exact responses (20/41 misses, 48.8%).
2. **File count hurts transitive reasoning more than raw token count:** On 3,163-file `pydantic` (2.27M tokens), `reverse_import_blast` dropped to **64.7% F1**, whereas 1,604-file `django-3.4m` (2.59M tokens – larger in tokens, fewer files) achieved **93.1% F1**.
3. **Global architecture aggregation (`top_hub_modules`) remains the hardest frontier:** Ranking exact top-K in-degree hubs across hundreds of files dropped to **26.7% F1** on `trl` and **56.7% F1** on `pydantic`.
4. **Prefix caching delivers measurable whole-repo TTFT wins:** Reusing the identical packed repository prefix yielded **50.0% cached tokens on `trl` (1.74M tokens)**, dropping median TTFT to **21.63s** – faster than 1.32M-token `django-core` (`30.94s` median TTFT at 25.0% cache hit rate; `34.97s` uncached).

Full raw telemetry and reports live in:
- [`results/savant_1_4_repograph_report.md`](results/savant_1_4_repograph_report.md)
- [`results/savant_1_4_repograph_summary.json`](results/savant_1_4_repograph_summary.json)
- [`results/savant_1_4_repograph_runs.jsonl`](results/savant_1_4_repograph_runs.jsonl)

---

## AST-Verified Task Families

| Family | What It Tests | Ground Truth Source |
| :--- | :--- | :--- |
| `reverse_import_blast` | Every file in the repo that directly or transitively imports a target internal module | BFS transitive closure over Python `ast` import graph (absolute + relative) |
| `symbol_importers` | Every other file explicitly importing a top-level class/function from its defining file | `ast.ImportFrom` resolved to top-level definitions |
| `env_var_audit` | Every literal environment variable read via `os.environ` / `os.getenv` (or all files reading a specific env var) | `ast.Call` & `ast.Subscript` static extraction |
| `top_hub_modules` | Exact top-3 / top-5 most directly imported internal Python files (highest in-degree fan-in) | Global in-degree ranking over the full repo import DAG |

---

## Quickstart

### Installation

```bash
uv sync --extra dev
```

### 1. Pack Any Local Python Repository & Inspect Token Budget

```bash
repograph-4m pack /path/to/repo --exclude-tests
```

### 2. Generate Deterministic AST-Verified Tasks (Offline)

```bash
repograph-4m generate /path/to/repo --families all --tasks-per-family 2 -o tasks.json
```

### 3. Run Whole-Repo Evaluation Against SubQ Savant 1.4 (or Any OpenAI-Compatible Endpoint)

```bash
export SUBQ_API_KEY="your-api-key"

repograph-4m run /path/to/repo \
  --name my-repo \
  --families all \
  --tasks-per-family 2 \
  --model subq-savant-1.4 \
  --reasoning-effort low \
  --concurrency 1 \
  --tpm-limit 4600000 \
  -o results/my_repo_runs.jsonl
```

### 4. Generate Markdown Scorecard, Summary JSON, and SVG Heatmap

```bash
repograph-4m report results/savant_1_4_repograph_runs.jsonl \
  --title "RepoGraph-4M: SubQ Savant 1.4 Whole-Repo AST Benchmark (109.0M Tokens)" \
  --markdown results/savant_1_4_repograph_report.md \
  --summary-json results/savant_1_4_repograph_summary.json \
  --svg results/savant_1_4_repograph_heatmap.svg
```

---

## Development & Testing

All unit tests run **100% offline on CPU** using temporary multi-module Python repos and `httpx.MockTransport`:

```bash
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv run --no-sync pytest -v
```

## License

MIT License – see [LICENSE](LICENSE).
