# Third-party licenses and usage

| Component | License | How we use it | Redistributed here? |
|---|---|---|---|
| [MCP-Atlas](https://huggingface.co/datasets/ScaleAI/MCP-Atlas) (Scale AI) | CC-BY-4.0 | Evaluation benchmark; frozen 60-task dev slice | Yes — `data/atlas_dev60.jsonl`, with attribution |
| [sml_mcp_benchmark](https://github.com/Abrar051/sml_mcp_benchmark) | **none** (no LICENSE file) | Negative audit only (notebook 01) | **No** — aggregates only |
| [Formatron](https://pypi.org/project/formatron/) | MIT | Schema-constrained decoding | No (pip dependency); runtime patch in `scripts/patch_formatron.py` |
| Qwen2.5-0.5B-Instruct | Apache-2.0 | Student LM | No (HF download) |
| transformers | Apache-2.0 | Model runtime | No |
| torch | BSD-3-Clause | Model runtime | No |
| scikit-learn | BSD-3-Clause | Router baseline | No |
| peft | Apache-2.0 | LoRA smoke test | No |
| datasets | Apache-2.0 | Benchmark loading | No |

If you use the redistributed MCP-Atlas slice, keep the CC-BY-4.0 attribution above.
