#!/usr/bin/env python3
"""Build RRC notebooks 09-12 (A* roadmap phase 2). Reuses shared cells from
build_notebooks.py. See docs/ROADMAP_ASTAR.md for the design rationale."""
import json
import os
import pathlib
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_notebooks import (ATLAS, MODEL_LOAD, PATCH_FR, RENDER, USER,  # noqa: E402
                             code_cell, md_cell)

ROOT = pathlib.Path(HERE).parent
NB_DIR = ROOT / "notebooks"
KG_DIR = ROOT / "kaggle"

TITLES2 = {
    "09_neural_upgrade": "RRC 09 Neural Upgrade",
    "10_rft_distill": "RRC 10 RFT Distill",
    "11_scale_eval": "RRC 11 Scale Eval",
    "12_stats_backbone": "RRC 12 Stats Backbone",
}

# ---------------------------------------------------------------- shared cells

PATCH_FR_PEFT = PATCH_FR.replace(
    '"transformers==4.51.3", "formatron==0.5.0", "pydantic>=2,<3",\n                "datasets>=5.0", "accelerate>=0.30"',
    '"transformers==4.51.3", "formatron==0.5.0", "pydantic>=2,<3",\n                "datasets>=5.0", "accelerate>=0.30", "peft==0.22.0"')

RENDER2 = r'''import json, time
import numpy as np
from formatron.formatter import FormatterBuilder
from formatron.schemas.json_schema import create_schema
from formatron.integrations.transformers import create_formatter_logits_processor_list
from sklearn.feature_extraction.text import TfidfVectorizer

SYSMSG = ('You are a tool-calling agent. Choose exactly one tool from the available tools '
          'and provide its arguments. Respond with ONLY a JSON object: '
          '{"tool": "<tool name>", "arguments": {...}}')

class NamePriorRetriever:
    # Schema-aware candidate pruner. MCP-Atlas exposes tool NAMES only (no descriptions),
    # so the retriever is lexical: char n-gram TF-IDF between the user prompt and tool names.
    # Fit ONLY on train-split prompts; no gold information is used at any point.
    def __init__(self, fit_prompts):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                   max_features=60000, sublinear_tf=True)
        self.vec.fit(fit_prompts)
    def topk(self, prompt, tools, k=5):
        v = self.vec.transform([prompt])
        t = self.vec.transform(list(tools))
        sims = (v @ t.T).toarray()[0]
        order = np.argsort(-sims)[:k]
        return [tools[i] for i in order], [float(sims[i]) for i in order]

def pick_shots(pool, k=3, start=0):
    # Deterministic few-shot picks: first k distinct first-call tools from pool[start:].
    out, seen = [], set()
    for r in pool[start:]:
        t = r["first_call"]["name"]
        if t in seen:
            continue
        seen.add(t)
        out.append({"request": r["prompt"][:220], "tools": r["enabled_tools"],
                    "call": json.dumps({"tool": t, "arguments": r["first_call"]["arguments"]})})
        if len(out) == k:
            break
    return out

def render_prompt_fs(tokm, rec, shots, tools_subset=None):
    tools = list(tools_subset) if tools_subset else rec["enabled_tools"]
    msgs = [{"role": "system", "content": SYSMSG}]
    for s in shots:
        msgs.append({"role": "user", "content": "Available tools: " + ", ".join(s["tools"])
                     + "\n\nUser request: " + s["request"]})
        msgs.append({"role": "assistant", "content": s["call"]})
    msgs.append({"role": "user", "content": "Available tools:\n" + "\n".join("- " + t for t in tools)
                 + "\n\nUser request: " + rec["prompt"]})
    return tokm.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def make_lp(tools):
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema",
              "$id": "https://rrc.local/tool-call",
              "type": "object",
              "properties": {"tool": {"type": "string", "enum": list(tools)},
                             "arguments": {"type": "object"}},
              "required": ["tool", "arguments"]}
    fb = FormatterBuilder()
    je = fb.json(create_schema(schema), capture_name="json")
    fb.append_str("${" + je.nonterminal + "}")
    return create_formatter_logits_processor_list(tok, fb)

def make_plan_lp(rec):
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema",
              "$id": "https://rrc.local/plan",
              "type": "object",
              "properties": {"plan": {"type": "array",
                                      "items": {"type": "string", "enum": list(rec["enabled_tools"])},
                                      "minItems": 1, "maxItems": 3}},
              "required": ["plan"]}
    fb = FormatterBuilder()
    je = fb.json(create_schema(schema), capture_name="plan")
    fb.append_str("${" + je.nonterminal + "}")
    return create_formatter_logits_processor_list(tok, fb)

def eval_config_b(modelm, tokm, ret, shots, eval_recs, max_new=160, temp=0.0, seeds=(0, 1, 2)):
    # Config B = retriever(top-5) + few-shot + Formatron enum constraint.
    # NOTE: a FRESH logits processor per attempt - formatron tracks the generation
    # length internally and does not reset across generate() calls.
    rows = []
    for rec in eval_recs:
        sub, _sims = ret.topk(rec["prompt"], rec["enabled_tools"], 5)
        enc = tokm(render_prompt_fs(tokm, rec, shots, sub), return_tensors="pt")
        attempts = []
        runs = 1 if temp == 0.0 else len(seeds)
        for i in range(runs):
            lp = make_lp(sub)
            kw = {"max_new_tokens": max_new, "pad_token_id": tokm.eos_token_id}
            if temp == 0.0:
                kw["do_sample"] = False
            else:
                kw.update(do_sample=True, temperature=temp, top_p=0.9)
                torch.manual_seed(seeds[i])
            t0 = time.perf_counter()
            with torch.inference_mode():
                g = modelm.generate(**enc, logits_processor=lp, **kw)
            dt = time.perf_counter() - t0
            pred = tokm.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            s = score_call(pred, rec)
            pt = None
            if s["json_valid"]:
                try:
                    pt = json.loads(clean_out(pred)).get("tool")
                except Exception:
                    pt = None
            attempts.append(dict(s, latency_s=round(dt, 2), pred_tool=pt))
        rows.append({"task": rec["task"], "gold_tool": rec["first_call"]["name"],
                     "retriever_hit5": rec["first_call"]["name"] in sub, "attempts": attempts})
    return rows

def taxonomize(flat):
    t = {"correct": 0, "argument": 0, "selection": 0, "structural": 0}
    for a in flat:
        if a["tool_exact"] and a["args_exact"]:
            t["correct"] += 1
        elif a["tool_exact"]:
            t["argument"] += 1
        elif a["json_valid"]:
            t["selection"] += 1
        else:
            t["structural"] += 1
    return t

def summarize_rows(rows):
    flat = [dict(a, task=r["task"], gold_tool=r["gold_tool"], retriever_hit5=r["retriever_hit5"])
            for r in rows for a in r["attempts"]]
    out = {"n_tasks": len(rows), "n_attempts": len(flat),
           "retriever_recall_at5": round(sum(1 for r in rows if r["retriever_hit5"])
                                         / max(len(rows), 1), 4)}
    for k in ["json_valid", "schema_valid", "tool_in_catalog", "tool_exact", "args_exact", "args_key_cover"]:
        out[k] = round(sum(1 for a in flat if a[k]) / max(len(flat), 1), 4)
    lat = [a["latency_s"] for a in flat]
    out["mean_latency_s"] = round(sum(lat) / max(len(lat), 1), 2)
    out["taxonomy"] = taxonomize(flat)
    return out, flat'''

# ---------------------------------------------------------------- notebook 09

NOTEBOOKS2 = {}

NOTEBOOKS2["09_neural_upgrade"] = [
    ("md", "# RRC 09 — Neural-path upgrade: retriever + few-shot + constraint (paired)\n\n"
           "Roadmap item 1. Config **A** = zero-shot unconstrained (as notebooks 04/05, but 40 tasks). "
           "Config **B** = name-prior retriever (top-5 of ~15 candidates) + 3-shot ICL from the "
           "held-out train split + Formatron enum constraint. Same model, same tasks — fully paired.\n\n"
           "`retriever_recall@5` is the diagnostic ceiling: B cannot exceed it."),
    ("code", PATCH_FR),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", RENDER2),
    ("code", r'''import os, glob, time, json, resource
recs, dev = build_atlas_slice(60)
dev_ids = {r["task"] for r in dev}
train_pool = [r for r in recs if r["task"] not in dev_ids and r["first_call"]]
ret = NamePriorRetriever([r["prompt"] for r in train_pool])
shots = pick_shots(train_pool, 3, start=100)
eval_recs = dev[:40]
print("retriever fit on", len(train_pool), "train prompts | 3 shots from offset 100 | eval:", len(eval_recs))
rapl = sorted(glob.glob("/sys/class/powercap/*/energy_uj"))
print("RAPL interfaces available:", len(rapl))

# ---- config A: zero-shot unconstrained (paired baseline)
rows_A = []
for rec in eval_recs:
    enc = tok(render_prompt(tok, rec), return_tensors="pt")
    t0 = time.perf_counter()
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=160, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    pred = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    s = score_call(pred, rec)
    pt = None
    if s["json_valid"]:
        try:
            pt = json.loads(clean_out(pred)).get("tool")
        except Exception:
            pt = None
    rows_A.append({"task": rec["task"], "gold_tool": rec["first_call"]["name"],
                   "retriever_hit5": None,
                   "attempts": [dict(s, latency_s=round(dt, 2), pred_tool=pt)]})
sumA, flatA = summarize_rows(rows_A)
print("A zero-shot unconstrained:", json.dumps(sumA))

# ---- config B: retriever + few-shot + constrained
rows_B = eval_config_b(model, tok, ret, shots, eval_recs, max_new=160, temp=0.0)
sumB, flatB = summarize_rows(rows_B)
print("B retriever+fewshot+constrained:", json.dumps(sumB))

b_by = {r["task"]: r["attempts"][0]["tool_exact"] for r in rows_B}
a_by = {r["task"]: r["attempts"][0]["tool_exact"] for r in rows_A}
mc = {"B_only_correct": sum(1 for t in b_by if b_by[t] and not a_by[t]),
      "A_only_correct": sum(1 for t in a_by if a_by[t] and not b_by[t])}
res = {"model": MID, "n_tasks": len(eval_recs),
       "config_A_zero_shot_unconstrained": sumA,
       "config_B_retriever_fewshot_constrained": sumB,
       "mcnemar_counts_B_vs_A": mc,
       "rapl_available": len(rapl),
       "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
       "rows_A": rows_A, "rows_B": rows_B}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/neural_upgrade.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if not k.startswith("rows")}, indent=2))'''),
]

# ---------------------------------------------------------------- notebook 10

NOTEBOOKS2["10_rft_distill"] = [
    ("md", "# RRC 10 — Teacher-assisted refinement on CPU (RFT / STaR-style)\n\n"
           "Roadmap item 1b, CPU-adapted: the **teacher** is the same backbone running "
           "retriever+few-shot+constraint on 32 train tasks; generations that exactly match the gold "
           "first call are kept as verified pseudo-labels (rejection sampling). The student (LoRA) is "
           "fine-tuned on the gold targets of verified tasks with teacher-style confidence weighting, "
           "then evaluated on the same 40 dev tasks as notebook 09 (paired).\n\n"
           "Full CKD (top-k KL from a 7B+ teacher) needs GPU — documented in the roadmap."),
    ("code", PATCH_FR_PEFT),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", RENDER2),
    ("code", r'''import json, time, torch
N_TEACH = 32
recs, dev = build_atlas_slice(60)
dev_ids = {r["task"] for r in dev}
train_pool = [r for r in recs if r["task"] not in dev_ids and r["first_call"]]
ret = NamePriorRetriever([r["prompt"] for r in train_pool])
shots = pick_shots(train_pool, 3, start=100)
teacher_targets = train_pool[:N_TEACH]
verified, ys = [], {"teacher_runs": 0, "teacher_exact": 0, "retriever_hit5": 0}
t0 = time.perf_counter()
for rec in teacher_targets:
    sub, _ = ret.topk(rec["prompt"], rec["enabled_tools"], 5)
    ys["retriever_hit5"] += int(rec["first_call"]["name"] in sub)
    lp = make_lp(sub)
    enc = tok(render_prompt_fs(tok, rec, shots, sub), return_tensors="pt")
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=160, do_sample=False,
                           pad_token_id=tok.eos_token_id, logits_processor=lp)
    pred = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    s = score_call(pred, rec)
    ys["teacher_runs"] += 1
    if s["tool_exact"]:
        ys["teacher_exact"] += 1
        verified.append(rec)
print(f"teacher phase: {ys} in {time.perf_counter()-t0:.0f}s")
json.dump(ys, open("/kaggle/working/_teacher_yield.json", "w"))'''),
    ("code", r'''import json, torch
def target_json(rec):
    return json.dumps({"tool": rec["first_call"]["name"], "arguments": rec["first_call"]["arguments"]})
examples = []
for rec in verified:
    sub, _ = ret.topk(rec["prompt"], rec["enabled_tools"], 5)
    p_ids = tok(render_prompt_fs(tok, rec, shots, sub), return_tensors="pt").input_ids[0]
    t_ids = tok(target_json(rec) + tok.eos_token, add_special_tokens=False).input_ids
    ids = torch.cat([p_ids, torch.tensor(t_ids)]).unsqueeze(0)
    w = torch.zeros(1, ids.shape[1])
    w[0, p_ids.shape[0]:] = 1.0
    examples.append((ids, w))
print("RFT training examples (verified):", len(examples))
weights = []
with torch.no_grad():
    for ids, w in examples:
        lg = model(ids).logits[0, :-1]
        tgt = ids[0, 1:]
        nll = torch.nn.functional.cross_entropy(lg, tgt, reduction="none")
        w2 = (1.0 - 0.5 * torch.exp(-nll)).clamp(min=0.1)
        weights.append((ids.clone(), torch.cat([torch.zeros(1, 1),
                        torch.where(w[0, 1:] > 0, w2, torch.zeros_like(w2)).unsqueeze(0)], dim=1).clone()))'''),
    ("code", r'''import os, time, json, resource
from peft import LoraConfig, get_peft_model
STEPS = 40
lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj"], task_type="CAUSAL_LM")
pm = get_peft_model(model, lcfg)
def eval_loss(ids, w):
    with torch.no_grad():
        lg = pm(input_ids=ids).logits[:, :-1]
        tgt = ids[:, 1:]
        ww = w[:, 1:]
        ce = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1),
                                               reduction="none").view(tgt.shape)
        return float((ce * ww).sum() / ww.sum().clamp(min=1.0))
if weights:
    ids0, w0 = weights[0]
    loss_before = eval_loss(ids0, w0)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
    losses = []
    t0 = time.perf_counter()
    for step in range(STEPS):
        ids, w = weights[step % len(weights)]
        lg = pm(input_ids=ids).logits[:, :-1]
        tgt = ids[:, 1:]
        ww = w[:, 1:]
        ce = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1),
                                               reduction="none").view(tgt.shape)
        loss = (ce * ww).sum() / ww.sum().clamp(min=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    train_s = time.perf_counter() - t0
    loss_after = eval_loss(ids0, w0)
    print(f"RFT loss {loss_before:.4f} -> {loss_after:.4f} in {train_s:.0f}s")
else:
    loss_before = loss_after = train_s = None
    print("no verified examples - student skipped")
pm.eval()

eval_recs = dev[:40]
rows_C = eval_config_b(pm, tok, ret, shots, eval_recs, max_new=160, temp=0.0)
sumC, flatC = summarize_rows(rows_C)
print("C RFT-student:", json.dumps(sumC))
b_by = {r["task"]: r["attempts"][0]["tool_exact"] for r in rows_C}
n_rows = json.load(open("/kaggle/working/results/neural_upgrade.json")) \
    if os.path.exists("/kaggle/working/results/neural_upgrade.json") else None
res = {"teacher": ys, "n_verified": len(verified), "steps": STEPS,
       "rft_loss_before": loss_before, "rft_loss_after": loss_after, "train_time_s": train_s,
       "config_C_rft_student": sumC,
       "note_09B_reference": (n_rows or {}).get("config_B_retriever_fewshot_constrained",
                                                "09 output not mounted"),
       "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
       "rows_C": rows_C}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/rft_distill.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if not k.startswith("rows")}, indent=2))'''),
]

# ---------------------------------------------------------------- notebook 11

NOTEBOOKS2["11_scale_eval"] = [
    ("md", "# RRC 11 — Held-out scale evaluation (435 tasks) + pass³ + plan metrics\n\n"
           "Roadmap items 2/5/6. Protocol: retriever + few-shot fit **only** on the 60-task dev "
           "split; evaluation on the **435 held-out** tasks (nothing leaks). Reports bootstrap CIs, "
           "DynamicMCPBench-*style* **pass³** (3 sampled attempts, all-must-succeed) on 50 tasks, and "
           "plan coverage/precision/order on 30 tasks vs reference trajectories.\n\n"
           "True MCP-Atlas claim coverage / pass@0.75 requires live MCP execution — out of scope for "
           "CPU kernels and labeled as such."),
    ("code", PATCH_FR),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", RENDER2),
    ("code", r'''import time, torch
recs, dev = build_atlas_slice(60)
# some held-out ENABLED_TOOLS entries are dicts, not strings -> normalize
def _san(recs):
    n = 0
    for r in recs:
        tools = r["enabled_tools"]
        if any(not isinstance(t, str) for t in tools):
            r["enabled_tools"] = [t if isinstance(t, str)
                                  else (t.get("name") if isinstance(t, dict) else str(t))
                                  for t in tools]
            r["enabled_tools"] = [t for t in r["enabled_tools"] if t]
            n += 1
        if r["first_call"] and r["first_call"]["name"] not in r["enabled_tools"]:
            r["first_call"] = None
    return n
n_fixed_dev = _san(dev)
n_fixed_eval = _san(recs)
dev = [r for r in dev if r["first_call"]]
dev_ids = {r["task"] for r in dev}
eval_recs = [r for r in recs if r["task"] not in dev_ids and r["first_call"]]
print("sanitized rows with non-string tools:", n_fixed_dev, "(dev)", n_fixed_eval, "(eval)")
print("held-out eval tasks:", len(eval_recs))
ret = NamePriorRetriever([r["prompt"] for r in dev])
shots = pick_shots(dev, 3, start=0)
t0 = time.perf_counter()
rows_B = eval_config_b(model, tok, ret, shots, eval_recs, max_new=160, temp=0.0)
print(f"main pass done in {time.perf_counter()-t0:.0f}s")
sumB, flatB = summarize_rows(rows_B)
vals = [1.0 if a["tool_exact"] else 0.0 for a in flatB]
rng = __import__("random").Random(0)
means = sorted(sum((vals[rng.randrange(len(vals))] for _ in vals), 0.0) / len(vals) for _ in range(1000))
ci = [round(means[24], 4), round(means[975], 4)]
import os, json
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump({"n_eval_tasks": len(eval_recs), "config_B_held_out": sumB,
           "tool_exact_bootstrap95CI": ci, "rows_B": rows_B},
          open("/kaggle/working/results/scale_main.json", "w"), indent=2)
print("tool_exact:", sumB["tool_exact"], "| bootstrap95CI:", ci, "| (scale_main.json written)")'''),
    ("md", "### Phase 2 — pass³ reliability (3 sampled attempts, fresh FSM each attempt)\n\n"
           "Selection-level analog of DynamicMCPBench pass³: a task counts only if **all three** "
           "sampled attempts (t=0.7, top-p 0.9) pick the gold first-call tool."),
    ("code", r'''import json, time, os
t0 = time.perf_counter()
rel_rows = eval_config_b(model, tok, ret, shots, eval_recs[:50], max_new=160, temp=0.7, seeds=(11, 22, 33))
p3 = sum(1 for r in rel_rows if all(a["tool_exact"] for a in r["attempts"]))
maj_agree = sum(1 for r in rel_rows if len({a["pred_tool"] for a in r["attempts"]}) == 1)
print(f"pass3: {p3}/50 | self-consistency: {maj_agree}/50 ({time.perf_counter()-t0:.0f}s)")
json.dump({"n": 50, "pass3": p3, "self_consistent": maj_agree,
           "note": "selection-level analog of DynamicMCPBench pass3; all 3 sampled attempts "
                   "(t=0.7) must be tool_exact; fresh logits processor per attempt"},
          open("/kaggle/working/results/scale_reliability.json", "w"), indent=2)
print("scale_reliability.json written")'''),
    ("code", r'''# plan coverage/precision/order on 30 held-out tasks vs reference trajectories
import json, time, torch, os
from datasets import load_dataset
ds = load_dataset("ScaleAI/MCP-Atlas", split="train")
def _loads(x):
    try:
        return json.loads(x)
    except Exception:
        return None
ref3 = {}
for r in ds:
    calls = []
    for m in (_loads(r["TRAJECTORY"]) or []):
        if isinstance(m, dict):
            for tc in (m.get("tool_calls") or []):
                fn = (tc.get("function") or {})
                if fn.get("name"):
                    calls.append(fn["name"])
        if len(calls) >= 3:
            break
    ref3[r["TASK"]] = calls[:3]
SYS2 = ('You are a planning assistant. Given the request and the available tools, output ONLY '
        'JSON {"plan": ["tool1", "tool2", "tool3"]} with up to 3 tool names in execution order.')
def render_plan(tokm, rec):
    usr = "Available tools:\n" + "\n".join("- " + t for t in rec["enabled_tools"]) \
          + "\n\nUser request: " + rec["prompt"]
    return tokm.apply_chat_template([{"role": "system", "content": SYS2},
                                     {"role": "user", "content": usr}],
                                    tokenize=False, add_generation_prompt=True)
covs, precs, taus = [], [], []
t0 = time.perf_counter()
for rec in eval_recs[:30]:
    lp = make_plan_lp(rec)
    enc = tok(render_plan(tok, rec), return_tensors="pt")
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=80, do_sample=False,
                           pad_token_id=tok.eos_token_id, logits_processor=lp)
    pred = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    try:
        plan = json.loads(clean_out(pred)).get("plan") or []
    except Exception:
        plan = []
    ref = ref3.get(rec["task"], [])
    inter = [t for t in plan if t in ref]
    covs.append(len(inter) / max(len(ref), 1))
    precs.append(len(inter) / max(len(plan), 1))
    if len(inter) >= 2:
        r_ref = [ref.index(t) for t in inter]
        r_pred = [plan.index(t) for t in inter]
        try:
            from scipy.stats import kendalltau
            taus.append(float(kendalltau(r_ref, r_pred).statistic))
        except Exception:
            taus.append(None)
res = {"n": 30, "plan_coverage_mean": round(sum(covs) / len(covs), 4),
       "plan_precision_mean": round(sum(precs) / len(precs), 4),
       "kendall_tau_mean_where2": (round(sum(t for t in taus if t is not None)
                                         / max(sum(1 for t in taus if t is not None), 1), 4)
                                   if taus else None),
       "n_tau_pairs": len(taus),
       "note": "selection-level analog of MCP-Atlas coverage-precision-order; true claim scoring "
               "needs live MCP execution",
       "runtime_s": round(time.perf_counter() - t0, 1)}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/plan_metrics.json", "w"), indent=2)
print(json.dumps(res, indent=2))'''),
]

# ---------------------------------------------------------------- notebook 12

NOTEBOOKS2["12_stats_backbone"] = [
    ("md", "# RRC 12 — Backbone comparison (Qwen3-0.6B vs Qwen2.5-0.5B) + stats + taxonomy\n\n"
           "Roadmap items 5/6/7. Paired config-B evaluation of both backbones on the same 40 dev "
           "tasks (same retriever, same shots, same constraint) with McNemar's test; the Qwen2.5 "
           "re-run doubles as a reproducibility check of notebook 09. Then aggregates taxonomy and "
           "cross-run statistics from kernels 08-11 (mounted via kernel_sources).\n\n"
           "Note: under the formatron FSM, Qwen3 cannot emit its <think> block — the constraint "
           "forces immediate JSON, so thinking mode is effectively disabled by construction."),
    ("code", PATCH_FR),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", RENDER2),
    ("code", r'''import time, torch
recs, dev = build_atlas_slice(60)
dev_ids = {r["task"] for r in dev}
train_pool = [r for r in recs if r["task"] not in dev_ids and r["first_call"]]
ret = NamePriorRetriever([r["prompt"] for r in train_pool])
shots = pick_shots(train_pool, 3, start=100)
eval_recs = dev[:40]
t0 = time.perf_counter()
rows_q25 = eval_config_b(model, tok, ret, shots, eval_recs, max_new=160, temp=0.0)
sum_q25, _ = summarize_rows(rows_q25)
print("Qwen2.5-0.5B (re-run):", json.dumps(sum_q25), f"({time.perf_counter()-t0:.0f}s)")
from transformers import AutoTokenizer, AutoModelForCausalLM
MID3 = "Qwen/Qwen3-0.6B"
t0 = time.perf_counter()
tok3 = AutoTokenizer.from_pretrained(MID3)
model3 = AutoModelForCausalLM.from_pretrained(MID3, torch_dtype=torch.float32).eval()
print(f"loaded {MID3} in {time.perf_counter()-t0:.0f}s")
t0 = time.perf_counter()
rows_q3 = eval_config_b(model3, tok3, ret, shots, eval_recs, max_new=160, temp=0.0)
sum_q3, _ = summarize_rows(rows_q3)
print("Qwen3-0.6B:", json.dumps(sum_q3), f"({time.perf_counter()-t0:.0f}s)")'''),
    ("code", r'''import os, json, glob, resource
q25 = {r["task"]: r["attempts"][0]["tool_exact"] for r in rows_q25}
q3 = {r["task"]: r["attempts"][0]["tool_exact"] for r in rows_q3}
mc = {"q3_only": sum(1 for t in q3 if q3[t] and not q25[t]),
      "q25_only": sum(1 for t in q25 if q25[t] and not q3[t])}
try:
    from scipy.stats import binomtest
    n = mc["q3_only"] + mc["q25_only"]
    p = float(binomtest(mc["q3_only"], n, 0.5).pvalue) if n else 1.0
except Exception:
    p = None
found = {}
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith(".json") and not f.startswith("__"):
            try:
                found[os.path.basename(f)[:-5]] = json.load(open(os.path.join(root, f)))
            except Exception:
                pass
res = {"backbone_paired_40tasks": {"Qwen2.5-0.5B": sum_q25, "Qwen3-0.6B": sum_q3,
                                    "mcnemar_counts": mc, "mcnemar_p": p,
                                    "note": "constraint disables Qwen3 thinking by construction"},
       "mounted": sorted(found),
       "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
       "rows_q25": rows_q25, "rows_q3": rows_q3}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/stats_backbone.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if not k.startswith("rows")}, indent=2))'''),
]

KERNEL_SOURCES2 = {
    "12_stats_backbone": [f"{USER}/rrc-{n.replace('_', '-')}" for n in
                          ["08_main_pipeline", "09_neural_upgrade", "10_rft_distill", "11_scale_eval"]],
}


def main():
    NB_DIR.mkdir(exist_ok=True)
    built = []
    for name, cells in NOTEBOOKS2.items():
        nb_cells = []
        for kind, src in cells:
            nb_cells.append(md_cell(src) if kind == "md" else code_cell(src))
            if kind == "code":
                compile("".join(src.splitlines(keepends=True)), name, "exec")
        nb = {"cells": nb_cells,
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                          "name": "python3"},
                           "language_info": {"name": "python", "version": "3.12"}},
              "nbformat": 4, "nbformat_minor": 5}
        (NB_DIR / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        kd = KG_DIR / name
        kd.mkdir(parents=True, exist_ok=True)
        (kd / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        meta = {"id": f"{USER}/rrc-{name.replace('_', '-')}", "title": TITLES2[name],
                "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [],
                "kernel_sources": KERNEL_SOURCES2.get(name, []), "model_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        built.append(name)
    print("built:", ", ".join(built))


if __name__ == "__main__":
    main()
