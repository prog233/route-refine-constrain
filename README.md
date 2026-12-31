# Route, Refine, Constrain (RRC)

**Neuro-symbolic tool calling for CPU-only, sub-1B agents.**

Thesis: structured (constrained) decoding solves JSON *form*, not tool *selection*. RRC combines
(1) a learned neuro-symbolic router that answers structured queries with deterministic solvers in
milliseconds and never invokes the language model, (2) teacher-style refined small-LM tool calling,
and (3) schema-constrained decoding, evaluated on **distractor-rich, hidden-label MCP benchmarks**
with a two-axis protocol: *structural validity* vs *semantic correctness*.

## Pipeline

```
User request
   |
[1] Router (TF-IDF + logistic regression, <1 ms/query)
   |-- symbolic  -> deterministic solver (arithmetic / date / unit / validation)   [no LM]
   |-- abstain   -> clarification request                                          [no LM]
   '-- neural    -> [2] Qwen2.5-0.5B-Instruct (CPU)
                     + Formatron constrained decoding (schema + tool-enum FSM)
                       |
             [3] Two-axis validator: structural validity + semantic correctness
                       |
             [4] Metrics: routing acc, validity, semantic coverage, latency, RAM
```

## Notebooks (run in order on Kaggle CPU)

| # | Notebook | Purpose | Key output |
|---|----------|---------|-----------|
| 00 | `00_env_check` | CPU environment probe, no secrets | `results/env_check.json` |
| 01 | `01_benchmark_audit` | Regex audit of `sml_mcp_benchmark` (template leakage) | `results/benchmark_audit.json` |
| 02 | `02_mcp_atlas_loader` | Load MCP-Atlas, freeze 60-task dev split | `results/atlas_split.json` + `data/atlas_dev60.jsonl` |
| 03 | `03_router_baseline` | TF-IDF+LR router: symbolic / neural / abstain | `results/router_metrics.json` |
| 04 | `04_slm_baseline` | Qwen2.5-0.5B unconstrained tool calling (CPU) | `results/slm_baseline.json` |
| 05 | `05_formatron_decode` | Schema-constrained decoding, two-axis metrics | `results/formatron_metrics.json` |
| 06 | `06_ckd_smoke` | Teacher-confidence-masked SFT smoke test (LoRA) | `results/ckd_smoke.json` |
| 07 | `07_eval_report` | Aggregate all results + main table | `results/main.json` |
| 08 | `08_main_pipeline` | Full router+solver+constrained-decode system | `results/main_pipeline.json` |

Every notebook is self-contained (deps installed in-cell, no secrets) and pushes its
aggregate JSON to `/kaggle/working/results/`, pulled here into `results/`.

## Data & licensing

- **MCP-Atlas** (`ScaleAI/MCP-Atlas`, CC-BY-4.0): 500 public tasks over 36 real MCP servers /
  220 tools; prompts never name tools; 7-37 enabled tools per task (mean 15.2) provide distractors.
  We evaluate a **first-step tool-selection slice** derived from the gold trajectories.
  The frozen 60-task dev split is redistributed in `data/` with attribution; we never tune on
  evaluation splits and record the split SHA-256 in `results/atlas_split.json`.
- **sml_mcp_benchmark**: *no license file* — not redistributed. Used only in notebook 01 as a
  negative audit (aggregates only).
- See `THIRD_PARTY_LICENSES.md`.

## Reproduce

```bash
pip install -r requirements.txt
# one notebook end-to-end (pushes to Kaggle, waits, pulls outputs):
export KAGGLE_API_TOKEN=<your-token>     # never commit this
bash scripts/kaggle_push_one.sh 00_env_check
# commit + push results:
bash scripts/git_commit_push.sh "run 00_env_check"
```

## Results

Filled from `results/*.json` as runs complete — see `results/main.json` for the aggregate.

## Security

No tokens or keys are stored in this repository. Kaggle/GitHub credentials live only in
environment variables or `~/.kaggle/kaggle.json` (outside the repo, git-ignored).

## License

MIT for the code in this repo — see `LICENSE`. Benchmark data keeps its own license.
