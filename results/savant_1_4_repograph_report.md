# RepoGraph-4M: SubQ Savant 1.4 Whole-Repo AST Benchmark (109.0M Tokens)

- **Model(s):** `subq-savant-1.4`
- **Completed Tasks:** 77 / 77 (errors: 0)
- **Total Tokens Processed:** **109,008,678** (109.01M) – input: 108,582,141, cached: 27,150,848 (25.0%), output: 426,537, reasoning: 418,221
- **Overall Mean F1:** **85.5%** · Exact Match: **46.8%** · Precision: 89.9% · Recall: 84.2%

## Repository × Task Family Matrix (Mean F1)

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

## Whole-Repo Latency & Prefix Cache Telemetry

| Repository | Tasks | Repo Tokens | Median TTFT | Cache Hit Rate | Total Input Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `httpx` | 9 | 145K | 4.68s | 11.1% | 1,301,948 |
| `rich` | 9 | 531K | 14.51s | 8.2% | 4,782,645 |
| `fastapi` | 11 | 996K | 23.49s | 9.1% | 10,954,914 |
| `pytest` | 8 | 1.00M | 21.33s | 12.5% | 8,010,031 |
| `django-core` | 8 | 1.32M | 30.94s | 25.0% | 10,523,009 |
| `trl` | 8 | 1.74M | 21.63s | 50.0% | 13,900,927 |
| `pydantic` | 11 | 2.27M | 58.16s | 18.2% | 24,931,114 |
| `django-3.4m` | 6 | 2.59M | 51.28s | 33.3% | 15,514,031 |
| `django-3.5m` | 7 | 2.67M | 55.62s | 28.6% | 18,663,522 |

## Performance by AST Task Family

| Task Family | Tasks | Mean F1 | Exact Match | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `reverse_import_blast` | 19 | **90.6%** | 42.1% | 92.8% | 89.2% |
| `symbol_importers` | 22 | **96.9%** | 72.7% | 99.8% | 95.0% |
| `env_var_audit` | 19 | **76.9%** | 26.3% | 89.3% | 75.5% |
| `top_hub_modules` | 17 | **74.5%** | 41.2% | 74.5% | 74.5% |

## Failure Mode Taxonomy

| Failure Mode | Count |
| :--- | :---: |
| `incomplete_recall` | 20 |
| `mixed_precision_and_recall_error` | 17 |
| `false_positive_overprediction` | 3 |
| `complete_miss` | 1 |
