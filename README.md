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

All runs executed on Kaggle CPU kernels (2 threads, no CUDA), 2027-01-01.
Raw kernel outputs in `results/`, aggregate in `results/07_eval_report/results/main.json`.

| # | Experiment | Key result |
|---|---|---|
| 01 | Regex audit of `sml_mcp_benchmark` | tool exact **100%** (name leaked in 100% of prompts), params exact 79% — a regex **beats** the published Qwen2.5-0.5B baseline (72%). Benchmark is template-gameable. |
| 02 | MCP-Atlas frozen dev split | 60 tasks, 13–20 enabled tools/task (mean 15.0); sha256 `c8975edc…` reproduced identically locally and on Kaggle |
| 03 | Router (TF-IDF + LR, weak labels) | routing accuracy **100%**, **1.45 ms/query**, 0 misroutes (feasibility baseline, synthetic+weak supervision documented) |
| 04 | Qwen2.5-0.5B unconstrained (8 dev tasks) | json_valid 0.875, schema_valid 0.875, tool_in_catalog 0.875, **tool_exact 0.0**; majority-tool baseline also 0.0 |
| 05 | + Formatron constrained (paired, same 8) | validity **1.0/1.0/1.0** on all structural axes, tool_exact **0.125** — *form fixed, semantics not*; constrained pass faster (5.5 s vs 6.9 s) |
| 06 | CKD-lite smoke (confidence-weighted LoRA SFT, CPU) | fixed-example eval loss **0.2749 → 0.2084** (20 steps, 119 s) |
| 07 | Aggregate + IPW proxy | IPW ≈ **0.0083 acc/W** (15 W CPU envelope assumed, not measured) |
| 08 | Full RRC pipeline (36 queries) | routing 100%; end-to-end: symbolic **100%**, abstain **100%**, neural 18.75%; **LM invoked for only 44.4% of queries** |

**Main finding.** On distractor-rich MCP-Atlas first-step tool selection, a 0.5B CPU model's
structural validity goes to 100% under schema-constrained decoding while semantic accuracy stays
near zero — constrained decoding solves *form*, not *selection*. The neuro-symbolic router is what
makes the system accurate end-to-end on everything deterministically solvable, at millisecond cost,
eliminating over half of LM invocations.

**Scale caveat (honest):** these are smoke-scale runs (8–36 evaluation queries) that establish the
pipeline and the qualitative gap, not final SOTA numbers. Full-scale evaluation, real teacher-logit
CKD, and Sim-RL belong on longer/GPU runs.

---

## Phase 2 results (A* roadmap, notebooks 09–12)

| # | Experiment | Key result |
|---|---|---|
| 09 | Neural upgrade: retriever + few-shot + constraint (paired, n=40) | structural **1.0/1.0/1.0**, tool_exact 0.10 → **0.15** (McNemar 5:3); **retriever recall@5 = 0.475 is the architecture ceiling** |
| 10 | Teacher-assisted RFT (CPU-adapted STaR-style) | teacher verified only **5/32** → LoRA on 5 examples → student 0.10 (< B) — honest negative: bottleneck is teacher yield + retriever, not the trainer |
| 11 | **Held-out scale evaluation (n=440)** + pass³ + plan metrics | structural **0.9886** (5 failures/440); **tool_exact 0.1341, 95% CI [0.1023, 0.1659]**; taxonomy **85% selection / 11% argument / 1% structural**; pass³ 4/50 (self-consistency 21/50); plan coverage 0.244 / precision 0.244 / Kendall τ 0.5 |
| 12 | Backbone comparison (paired, n=40) + stats | Qwen3-0.6B tool_exact 0.10 vs Qwen2.5-0.5B **0.15** (McNemar p=0.5) and **2.2× slower** on CPU; Qwen2.5 re-run reproduces 09 exactly |

**Scale finding.** The form-vs-selection gap holds at 440-task scale with error bars: constrained
decoding keeps structural validity at ~99% while semantic accuracy stays at 13.4% [10.2, 16.6] —
85% of remaining failures are tool-selection errors, and reliability collapses under sampling
(pass³ 8%). The lexical retriever ceiling (43.2% recall@5) now *quantifies* the next architectural
fix: tools need descriptions/schemas in the retrieval index, not just names. Paper assets:
`paper/figures/` (fig3 two-axis, fig4 routing, fig5 efficiency, fig6 taxonomy, fig7 ceiling,
fig8 backbone), `paper/BENCHMARK_REPORT.md`, `docs/ROADMAP_ASTAR.md`.

**Still pending for A* submission** (documented in the roadmap): real MCP-server execution for
true claim coverage / pass@0.75, gold-label router supervision, 3-seed training, measured power
(RAPL unavailable in Kaggle containers), full CKD/Sim-RL on GPU.

## Security

No tokens or keys are stored in this repository. Kaggle/GitHub credentials live only in
environment variables or `~/.kaggle/kaggle.json` (outside the repo, git-ignored).

## License

MIT for the code in this repo — see `LICENSE`. Benchmark data keeps its own license.
