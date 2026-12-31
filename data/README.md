# data/

No raw benchmark data is committed except the frozen dev slice below.

## atlas_dev60.jsonl

60-task dev slice derived deterministically from `ScaleAI/MCP-Atlas`
(CC-BY-4.0, (c) Scale AI; dataset: https://huggingface.co/datasets/ScaleAI/MCP-Atlas).

Fields per line: `task` (original id), `prompt`, `enabled_tools` (distractor-rich tool list),
`first_call` {name, arguments} (gold first-step tool call from the gold trajectory),
`n_tool_calls`, `claims` (GTFA rubric).

Rebuild deterministically: notebook `02_mcp_atlas_loader` samples 60 rows from the 500-row
train split with `random.Random(42).sample(range(500), 60)`, drops rows whose gold first call
is missing or outside `enabled_tools`, and records the SHA-256 of the canonical JSON in
`results/atlas_split.json`. The hash must match across machines.
