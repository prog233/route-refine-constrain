# RRC benchmark report (auto-generated from results/*.json)

All runs: Kaggle CPU kernels (2 threads, fp32, greedy unless stated). Evaluation benchmark: **MCP-Atlas** (`ScaleAI/MCP-Atlas`, CC-BY-4.0), first-step tool-selection slice; distractor-rich (7-37 enabled tools/task).

## 1. Benchmark validity audit

- `sml_mcp_benchmark`: regex achieves **100%** tool exact / 79% params exact with NO model (tool name leaked in 100% of prompts) -> template-gameable, cannot support SOTA claims; published Qwen2.5-0.5B baseline was 72%.

## 2. Main benchmark protocol

- MCP-Atlas frozen dev split: 60 tasks, mean 15.0 tools/task, sha256 `c8975edcf3d5...`

## 3. Router (neuro-symbolic gate)

- routing accuracy **1.00** at **1.451 ms/query** (weak-label supervision, documented)

## 4. Two-axis result (form vs selection)

- n=8 paired: unconstrained structural 0.875 / semantic 0.000; +Formatron structural **1.000** / semantic **0.125** -> form fixed, selection not

## 5. Neural-path upgrade (n=40 paired)

- A zero-shot: structural 0.825, tool_exact 0.100
- B retriever+few-shot+constraint: structural 1.000, tool_exact **0.150**, retriever recall@5 **0.475** (ceiling)
- McNemar counts: B-only 5, A-only 3

## 6. Teacher-assisted RFT (CPU-adapted)

- teacher yield 5/32 verified; RFT loss 1.251798152923584 -> 0.584919273853302; student tool_exact **0.100** (recall@5 0.475)

## 7. Held-out scale evaluation

- **n=440 tasks** (retriever/shots fit only on dev60): tool_exact **0.134** (95% bootstrap CI [0.1023, 0.1659]), structural 0.989, recall@5 0.432

- pass3-style reliability: **4/50** all-3-attempts-correct; self-consistency 21/50

- plan metrics (n=30): coverage 0.2444, precision 0.2444, Kendall tau 0.5

## 8. Backbone generality (paired, n=40)

- Qwen2.5-0.5B tool_exact 0.150 vs Qwen3-0.6B **0.100** (McNemar p=0.5); constraint disables Qwen3 thinking by construction

## 9. Integrated system (n=36)

- routing 1.00; end-to-end symbolic 1.00, abstain 1.00, neural 0.19; **LM invoked 44.4%**

- IPW proxy 0.0083 acc/W (15 W assumed, not measured)


## Scale caveat

Smoke-to-medium scale (8-435 tasks). True MCP-Atlas claim coverage / pass@0.75 and DynamicMCPBench effect scoring need live MCP server execution; measured power (RAPL/Pi) pending. Figures: paper/figures/.
