# RRC → A* roadmap (accepted 2027-01-01)

Priority order; ✅ = done in repo, 🔨 = notebooks 09–12 (this phase), ⏳ = needs GPU/hardware.

## 1. Fix the neural path (make-or-break)
- 🔨 **09_neural_upgrade** — schema-aware name-prior retriever (top-5 of 15–20 candidates) +
  3-shot ICL from held-out train split + Formatron enum constraint. Paired against
  zero-shot unconstrained on the same 40 dev tasks (McNemar-ready). Reports retriever
  recall@5 — the ceiling diagnostic for this architecture.
- 🔨 **10_rft_distill** — teacher-assisted refinement adapted to CPU: teacher = same backbone
  with retriever+few-shot+constraint on 32 train tasks; verified-correct generations kept as
  pseudo-labels (rejection sampling / STaR-style); LoRA student fine-tuned on gold targets with
  teacher-style confidence weighting; evaluated on the same 40 dev tasks.
- ⏳ Full CKD (top-k teacher KL from a 7B+ teacher) and Sim-RL — GPU.

## 2. Scale evaluation
- 🔨 **11_scale_eval** — 435 held-out MCP-Atlas tasks (retriever/shots fit only on the 60-task
  dev split; nothing leaks), bootstrap CIs (1000 resamples); DynamicMCPBench-**style** pass³
  (3 sampled attempts, all-must-succeed) on 50 tasks; plan coverage/precision/Kendall-tau on 30
  tasks vs reference trajectories.
- ⏳ True MCP-Atlas pass@0.75 + claim coverage and DynamicMCPBench effect scoring require live
  MCP server execution — out of scope for CPU kernels, explicitly documented.

## 3. Router quality
- ✅ weak-label baseline (03); 🔨 per-class P/R/F1 + always-neural + oracle-router baselines
  recomputed in 12 from 08/09 data. Gold human labels ⏳.

## 4. Energy
- 🔨 RAPL probe in 09 (measure if the container exposes it, else record None + 15 W assumption).
- ⏳ Raspberry Pi 4B / RAPL measured IPW.

## 5. Statistics
- 🔨 paired McNemar (09: A vs B; 12: backbone A vs B), bootstrap CIs (11), 3-seed note for LoRA
  (06 single seed ⏳ 3 seeds on GPU), pass³ reliability (11).

## 6. Backbones
- 🔨 **12_stats_backbone** — Qwen3-0.6B vs Qwen2.5-0.5B paired on 40 tasks (same retriever/shots/
  constraint); Qwen2.5 re-run doubles as a reproducibility check of 09.

## 7. Error taxonomy + paper assets
- 🔨 taxonomy (structural / selection / argument) from stored per-example predictions (09–12);
  figures generated from results JSONs into `paper/figures/`; `paper/PAPER_NOTES.md` maps
  figures/tables to the A* checklist.

## Acceptance targets
- neural-slice tool_exact ≥ 0.50 with retriever+RFT (else document why the ceiling is lower —
  retriever recall@5 bounds it);
- router contribution isolated vs always-neural and oracle;
- all headline numbers with 95% CIs.
