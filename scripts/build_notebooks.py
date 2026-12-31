#!/usr/bin/env python3
"""Build all RRC notebooks (.ipynb) + Kaggle kernel-metadata.json folders.

Every notebook is self-contained: it installs its own dependencies in-cell,
applies the formatron 0.5.0 patch before importing formatron, and writes
aggregate JSON results to /kaggle/working/results/. No secrets anywhere.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
KG_DIR = ROOT / "kaggle"
USER = "koushikrudra"

TITLES = {
    "00_env_check": "RRC 00 Env Check",
    "01_benchmark_audit": "RRC 01 Benchmark Audit",
    "02_mcp_atlas_loader": "RRC 02 MCP Atlas Loader",
    "03_router_baseline": "RRC 03 Router Baseline",
    "04_slm_baseline": "RRC 04 SLM Baseline",
    "05_formatron_decode": "RRC 05 Formatron Decode",
    "06_ckd_smoke": "RRC 06 CKD Smoke",
    "07_eval_report": "RRC 07 Eval Report",
    "08_main_pipeline": "RRC 08 Main Pipeline",
}

# --------------------------------------------------------------------------
# shared cell sources
# --------------------------------------------------------------------------

PIP_ML = r'''import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.51.3", "datasets>=5.0", "accelerate>=0.30"], check=False)
import torch
torch.set_num_threads(os.cpu_count() or 4)
print("torch", torch.__version__, "| threads:", torch.get_num_threads(), "| cuda:", torch.cuda.is_available())'''

PATCH_FR = r'''# formatron 0.5.0 ships two bugs that break CPU-only use; patch before import:
#  (1) pydantic-v1 shim imports ("from pydantic import typing") -> AttributeError on pydantic v2
#  (2) pin_memory=True in the transformers integration -> crash without CUDA
import subprocess, sys, pathlib, importlib.util
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.51.3", "formatron==0.5.0", "pydantic>=2,<3",
                "datasets>=5.0", "accelerate>=0.30"], check=False)
spec = importlib.util.find_spec("formatron")
pkg = pathlib.Path(spec.origin).parent
n = 0
for f in pkg.rglob("*.py"):
    src = f.read_text()
    fixed = src.replace("from pydantic import typing", "import typing")
    if f.name == "transformers.py" and "pin_memory=True" in fixed:
        fixed = fixed.replace("pin_memory=True", "pin_memory=False")
    if fixed != src:
        f.write_text(fixed)
        n += 1
print("formatron files patched:", n)
import formatron
print("formatron import OK after patch")'''

MODEL_LOAD = r'''import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
MID = "Qwen/Qwen2.5-0.5B-Instruct"
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32).eval()
print(f"loaded {MID} (fp32 cpu) in {time.perf_counter()-t0:.1f}s | eos: {tok.eos_token!r}")'''

ATLAS = r'''import json, random
from datasets import load_dataset

def build_atlas_slice(n=60, seed=42):
    # Deterministic first-step tool-selection slice from ScaleAI/MCP-Atlas (CC-BY-4.0).
    # Sample n row indices; keep rows whose gold first call exists and is in enabled_tools.
    ds = load_dataset("ScaleAI/MCP-Atlas", split="train")
    def loads(x):
        try:
            return json.loads(x)
        except Exception:
            return None
    recs = []
    for r in ds:
        tools = loads(r["ENABLED_TOOLS"]) or []
        traj = loads(r["TRAJECTORY"]) or []
        first = None
        if traj and isinstance(traj[0], dict):
            tcs = traj[0].get("tool_calls") or []
            if tcs:
                fn = tcs[0].get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    args = loads(args)
                first = {"name": fn.get("name"), "arguments": args}
        recs.append({"task": r["TASK"], "prompt": r["PROMPT"], "enabled_tools": tools,
                     "first_call": first, "claims": loads(r["GTFA_CLAIMS"])})
    idx = sorted(random.Random(seed).sample(range(len(recs)), n))
    dev = [recs[i] for i in idx]
    dev = [d for d in dev if d["first_call"] and d["first_call"]["name"] in d["enabled_tools"]]
    return recs, dev'''

RENDER = r'''import re, json

def clean_out(t):
    t = (t or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t).strip()
    i = t.find("{")
    if i > 0:
        t = t[i:]
    return t.strip()

def render_prompt(tok, rec):
    tl = "\n".join("- " + t for t in rec["enabled_tools"])
    sysmsg = ('You are a tool-calling agent. Choose exactly one tool from the available tools '
              'and provide its arguments. Respond with ONLY a JSON object: '
              '{"tool": "<tool name>", "arguments": {...}}')
    usr = "Available tools:\n" + tl + "\n\nUser request: " + rec["prompt"]
    return tok.apply_chat_template(
        [{"role": "system", "content": sysmsg}, {"role": "user", "content": usr}],
        tokenize=False, add_generation_prompt=True)

def score_call(pred_text, rec):
    out = {"json_valid": False, "schema_valid": False, "tool_in_catalog": False,
           "tool_exact": False, "args_exact": False, "args_key_cover": False}
    try:
        obj = json.loads(clean_out(pred_text))
    except Exception:
        return out
    out["json_valid"] = True
    if not isinstance(obj, dict):
        return out
    tool = obj.get("tool")
    out["schema_valid"] = isinstance(tool, str) and isinstance(obj.get("arguments"), dict)
    out["tool_in_catalog"] = tool in rec["enabled_tools"]
    gold = rec["first_call"] or {}
    out["tool_exact"] = tool == gold.get("name")
    got, ga = obj.get("arguments"), gold.get("arguments")
    if isinstance(got, dict) and isinstance(ga, dict):
        out["args_exact"] = got == ga
        out["args_key_cover"] = all(k in got for k in ga)
    return out

def agg_scores(rows):
    keys = ["json_valid", "schema_valid", "tool_in_catalog", "tool_exact", "args_exact", "args_key_cover"]
    return {k: round(sum(1 for r in rows if r[k]) / max(len(rows), 1), 4) for k in keys}

def make_tool_schema(tools):
    from formatron.schemas.json_schema import create_schema
    return create_schema({"$schema": "https://json-schema.org/draft/2020-12/schema",
                          "$id": "https://rrc.local/tool-call",
                          "type": "object",
                          "properties": {"tool": {"type": "string", "enum": list(tools)},
                                         "arguments": {"type": "object"}},
                          "required": ["tool", "arguments"]})'''

SYNTH = r'''import ast, datetime, operator, random

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

def safe_arith(expr):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval").body)

def date_add(d, n):
    y, m, dd = (int(x) for x in d.split("-"))
    return (datetime.date(y, m, dd) + datetime.timedelta(days=n)).isoformat()

def valid_date(d):
    try:
        y, m, dd = (int(x) for x in d.split("-"))
        datetime.date(y, m, dd)
        return True
    except Exception:
        return False

def convert(x, a, b):
    if (a, b) == ("celsius", "fahrenheit"):
        return round(x * 9 / 5 + 32, 2)
    if (a, b) == ("km", "mile"):
        return round(x * 0.621371, 2)
    if (a, b) == ("kg", "lb"):
        return round(x * 2.20462, 2)
    raise ValueError("unsupported conversion")

SYM_Q = ["What is {a} {op} {b}?", "Compute {a} {op} {b} for me.", "Calculate the result of {a} {op} {b}."]
ABS_T = ["Send an email to my team about tomorrow's launch.", "Update the file with the new numbers.",
         "Book a table for dinner.", "Delete the old records from the database.",
         "Summarize the document for me.", "Fix the bug in the code.", "Renew my subscription.",
         "Post the announcement to the community.", "Translate the report.", "Export the dashboard."]

def make_symbolic(rng):
    kind = rng.choice(["arith", "date_add", "valid_date", "convert"])
    if kind == "arith":
        op = rng.choice(["+", "-", "*", "/"])
        if op == "/":
            b = rng.randint(2, 9)
            a = rng.randint(2, 40) * b
        else:
            a, b = rng.randint(2, 99), rng.randint(2, 40)
        expr = f"{a} {op} {b}"
        text = rng.choice(SYM_Q).replace("{a}", str(a)).replace("{op}", op).replace("{b}", str(b))
        return {"text": text, "label": "symbolic", "kind": "arith", "expr": expr,
                "answer": safe_arith(expr.replace(" ", ""))}
    if kind == "date_add":
        d = f"{rng.randint(2024, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        n = rng.randint(1, 60)
        return {"text": f"What date is {n} days after {d}?", "label": "symbolic", "kind": "date_add",
                "args": [d, n], "answer": date_add(d, n)}
    if kind == "valid_date":
        y = rng.choice([2024, 2100]) if rng.random() < 0.3 else rng.choice([2023, 2025])
        d = f"{y}-{rng.choice([2, 4, 9]):02d}-{rng.choice([29, 30, 31]):02d}"
        return {"text": f"Is {d} a valid calendar date? Answer yes or no.", "label": "symbolic",
                "kind": "valid_date", "args": [d], "answer": valid_date(d)}
    a_, b_ = rng.choice([("celsius", "fahrenheit"), ("km", "mile"), ("kg", "lb")])
    x = round(rng.uniform(0.5, 99.5), 1)
    return {"text": f"Convert {x} {a_} to {b_}.", "label": "symbolic", "kind": "convert",
            "args": [x, a_, b_], "answer": convert(x, a_, b_)}

def make_abstain(rng):
    return {"text": rng.choice(ABS_T), "label": "abstain", "kind": "abstain", "answer": None}

def build_router_data(recs, dev, n_sym=240, n_abs=160, n_neural=300):
    # Weak-label supervision (documented): neural = MCP-Atlas train-minus-dev prompts;
    # symbolic + abstain = seeded synthetic templates.
    rng = random.Random(7)
    dev_ids = {r["task"] for r in dev}
    neural_pool = [r["prompt"] for r in recs if r["task"] not in dev_ids]
    train = []
    for _ in range(n_sym):
        it = make_symbolic(rng)
        train.append((it["text"], "symbolic"))
    for _ in range(n_abs):
        it = make_abstain(rng)
        train.append((it["text"], "abstain"))
    for t in neural_pool[:n_neural]:
        train.append((t, "neural"))
    return train

def make_eval_set(dev, n_neural=16, n_sym=10, n_abs=10):
    rng = random.Random(123)
    ev = [{"text": r["prompt"], "label": "neural", "rec": r} for r in dev[:n_neural]]
    for _ in range(n_sym):
        ev.append(make_symbolic(rng))
    for _ in range(n_abs):
        ev.append(make_abstain(rng))
    return ev

def fit_router(train):
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True),
                        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"))
    xs = [t for t, _ in train]
    ys = [y for _, y in train]
    t0 = time.perf_counter()
    clf.fit(xs, ys)
    return clf, time.perf_counter() - t0'''

RESULTS_DIR = r'''import os, json
RES = "/kaggle/working/results"
os.makedirs(RES, exist_ok=True)
print("results dir:", RES)'''

# --------------------------------------------------------------------------
# notebooks
# --------------------------------------------------------------------------

NOTEBOOKS = {}

NOTEBOOKS["00_env_check"] = [
    ("md", "# RRC 00 — Environment check\n\nProbes the Kaggle CPU kernel: cores, RAM, library versions. "
           "No secrets, no benchmark data. Output: `results/env_check.json`."),
    ("code", r'''import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "psutil"], check=False)
import platform, psutil, json
info = {"python": platform.python_version(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "cwd": os.getcwd()}
print(json.dumps(info, indent=2))'''),
    ("code", r'''import importlib.util, json, os
import torch
mods = ["torch", "transformers", "datasets", "sklearn", "pandas", "psutil", "peft", "formatron"]
vers = {}
for m in mods:
    try:
        import importlib
        mod = importlib.import_module(m)
        vers[m] = getattr(mod, "__version__", "unknown")
    except Exception as e:
        vers[m] = f"unavailable ({type(e).__name__})"
env = {"versions": vers, "cuda_available": bool(torch.cuda.is_available()),
       "torch_num_threads": torch.get_num_threads()}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(env, open("/kaggle/working/results/env_check.json", "w"), indent=2)
print(json.dumps(env, indent=2))
assert not torch.cuda.is_available(), "expected a CPU-only kernel"
print("ENV CHECK OK (cpu-only)")'''),
]

NOTEBOOKS["01_benchmark_audit"] = [
    ("md", "# RRC 01 — Benchmark audit: `sml_mcp_benchmark`\n\n"
           "**Question:** is this benchmark solvable without any model (template leakage)?\n\n"
           "The repo has **no LICENSE file**, so we do not redistribute it — we clone it here "
           "for audit only, compute aggregates, and delete the clone. Only `results/benchmark_audit.json` "
           "survives."),
    ("code", r'''import subprocess, os
DST = "/kaggle/working/sml_mcp_benchmark"
if not os.path.exists(DST):
    subprocess.run(["git", "clone", "--depth", "1", "-q",
                    "https://github.com/Abrar051/sml_mcp_benchmark.git", DST], check=True)
print("files:", sorted(os.listdir(DST)))
assert not any(f.upper().startswith("LICENSE") for f in os.listdir(DST)), \
    "unexpected: repo now has a license - re-evaluate redistribution policy"'''),
    ("code", r'''import pandas as pd
df = pd.read_csv(f"{DST}/benchmark_prompts.csv")
print("rows:", len(df), "| columns:", df.columns.tolist())
print("--- sample prompt:\n", df.prompt.iloc[0][:300])
print("--- sample expected_json:\n", df.expected_json.iloc[0])'''),
    ("code", r'''import os, re, json, shutil
def regex_parse(prompt):
    m = re.search(r"[Uu]se the ['\"]([A-Za-z0-9_.\-]+)['\"] tool", prompt)
    tool = m.group(1) if m else None
    parts = re.split(r"parameters:", prompt, maxsplit=1)
    params = {}
    if len(parts) == 2:
        for k, v in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)='([^']*)'", parts[1]):
            params[k] = v
    return {"tool": tool, "parameters": params}

n = tool_hit = params_present = params_exact = leak_tool = leak_params = 0
for p, e in zip(df.prompt, df.expected_json):
    try:
        exp = json.loads(e)
    except Exception:
        continue
    n += 1
    pred = regex_parse(p)
    exp_tool = exp.get("tool")
    exp_p = exp.get("parameters") or {}
    got = pred["parameters"]
    tool_hit += int(pred["tool"] == exp_tool)
    params_present += int(all(k in got for k in exp_p))
    params_exact += int(got == exp_p)
    leak_tool += int(bool(exp_tool) and exp_tool in p)
    leak_params += int(all(f"{k}='{v}'" in p for k, v in exp_p.items())) if exp_p else 0

res = {
    "benchmark": "sml_mcp_benchmark (no LICENSE file; audit only, not redistributed)",
    "n_scored": n,
    "regex_tool_exact_rate": round(tool_hit / max(n, 1), 4),
    "regex_params_all_present_rate": round(params_present / max(n, 1), 4),
    "regex_params_exact_rate": round(params_exact / max(n, 1), 4),
    "expected_tool_name_leaked_in_prompt_rate": round(leak_tool / max(n, 1), 4),
    "expected_param_values_leaked_verbatim_rate": round(leak_params / max(n, 1), 4),
    "published_model_baseline_for_reference": "Qwen2.5-0.5B greedy = 0.72 (repo metrics_summary.csv)",
    "conclusion": ("TEMPLATE-GAMEABLE: prompts name the tool and supply parameter values verbatim; "
                   "a regex solves it without any model"
                   if tool_hit / max(n, 1) > 0.9 else "template leakage not confirmed"),
}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/benchmark_audit.json", "w"), indent=2)
shutil.rmtree(DST, ignore_errors=True)
print(json.dumps(res, indent=2))'''),
]

NOTEBOOKS["02_mcp_atlas_loader"] = [
    ("md", "# RRC 02 — MCP-Atlas loader + frozen dev split\n\n"
           "Loads [ScaleAI/MCP-Atlas](https://huggingface.co/datasets/ScaleAI/MCP-Atlas) (CC-BY-4.0): "
           "500 public tasks, prompts never name tools, 7-37 enabled tools per task (distractors).\n\n"
           "Derives a **first-step tool-selection slice** from the gold trajectories, freezes a "
           "60-task dev split with a SHA-256 hash, and writes `results/atlas_dev60.jsonl`."),
    ("code", r'''import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets>=5.0"], check=False)
from datasets import load_dataset
ds = load_dataset("ScaleAI/MCP-Atlas", split="train")
print(ds)'''),
    ("code", ATLAS + "\n\nrecs, dev = build_atlas_slice(60)\n"
     "print('rows parsed:', len(recs), '| dev kept:', len(dev))\n"
     "print('enabled tools per dev task min/mean/max:', min(len(r[\"enabled_tools\"]) for r in dev),"
     " round(sum(len(r[\"enabled_tools\"]) for r in dev) / len(dev), 2),"
     " max(len(r[\"enabled_tools\"]) for r in dev))"),
    ("code", r'''import hashlib, os, json, collections
RES = "/kaggle/working/results"
os.makedirs(RES, exist_ok=True)
core = lambda r: {k: r[k] for k in ("task", "prompt", "enabled_tools", "first_call")}
h = hashlib.sha256(json.dumps([core(r) for r in dev], sort_keys=True).encode()).hexdigest()
with open(f"{RES}/atlas_dev60.jsonl", "w") as f:
    for r in dev:
        f.write(json.dumps(r) + "\n")
top = collections.Counter(r["first_call"]["name"] for r in recs if r["first_call"]).most_common(8)
meta = {"source": "ScaleAI/MCP-Atlas", "license": "CC-BY-4.0", "n_train": len(ds),
        "n_dev_final": len(dev), "dev_hash_sha256": h, "slice": "first-step tool selection",
        "enabled_tools_mean_dev": round(sum(len(r["enabled_tools"]) for r in dev) / len(dev), 2),
        "top_first_call_tools_all": top}
json.dump(meta, open(f"{RES}/atlas_split.json", "w"), indent=2)
print(json.dumps(meta, indent=2))'''),
]

NOTEBOOKS["03_router_baseline"] = [
    ("md", "# RRC 03 — Neuro-symbolic router baseline\n\n"
           "3-class router: `symbolic` (deterministic solver can answer) / `neural` (needs the LM) / "
           "`abstain` (underspecified, should ask for clarification).\n\n"
           "Supervision is **weak/synthetic** and documented as such: neural = MCP-Atlas "
           "train-minus-dev prompts; symbolic + abstain = seeded templates. This notebook measures "
           "feasibility + latency, not final quality."),
    ("code", r'''import subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets>=5.0", "scikit-learn>=1.5"], check=False)'''),
    ("code", ATLAS),
    ("code", SYNTH),
    ("code", r'''import json, os, time
from collections import Counter
recs, dev = build_atlas_slice(60)
train = build_router_data(recs, dev)
clf, fit_s = fit_router(train)
print(f"router fit in {fit_s:.2f}s on {len(train)} weak-labeled examples")
ev = make_eval_set(dev, n_neural=30, n_sym=40, n_abs=30)
lat, preds = [], []
for x in ev:
    t1 = time.perf_counter()
    preds.append(clf.predict([x["text"]])[0])
    lat.append(time.perf_counter() - t1)
yte = [x["label"] for x in ev]
acc = sum(p == y for p, y in zip(preds, yte)) / len(yte)
conf = Counter((y, p) for y, p in zip(preds, yte) if y != p)
per_class = {}
for c in ["symbolic", "neural", "abstain"]:
    idxs = [i for i, y in enumerate(yte) if y == c]
    per_class[c] = round(sum(preds[i] == c for i in idxs) / max(len(idxs), 1), 4)
res = {"router": "tfidf(1-2gram)+logreg", "weak_labels": True, "train_n": len(train),
       "eval_n": len(ev), "class_balance": dict(Counter(yte)),
       "routing_accuracy": round(acc, 4), "per_class_recall": per_class,
       "fit_seconds": round(fit_s, 3),
       "predict_ms_per_query": round(1000 * sum(lat) / len(lat), 3),
       "misroutes": {f"{p}<-(true {y})": c for (p, y), c in conf.most_common(8)}}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/router_metrics.json", "w"), indent=2)
print(json.dumps(res, indent=2))'''),
]

NOTEBOOKS["04_slm_baseline"] = [
    ("md", "# RRC 04 — Small-LM tool calling, unconstrained (CPU)\n\n"
           "Qwen2.5-0.5B-Instruct, fp32, greedy, on 8 frozen dev tasks. Measures the two axes "
           "separately: structural validity vs semantic correctness. Includes a majority-tool "
           "baseline so we know what 'always guess the popular search tool' scores."),
    ("code", PIP_ML),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", r'''import time, json, resource
from collections import Counter
N_EVAL, MAXNEW = 8, 160
recs, dev = build_atlas_slice(60)
eval_recs = dev[:N_EVAL]
rows = []
for rec in eval_recs:
    enc = tok(render_prompt(tok, rec), return_tensors="pt")
    t0 = time.perf_counter()
    with torch.inference_mode():
        gen = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    dt = time.perf_counter() - t0
    ntok = int(gen.shape[1] - enc["input_ids"].shape[1])
    pred = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    s = score_call(pred, rec)
    s.update({"latency_s": round(dt, 2), "gen_tokens": ntok, "tok_per_s": round(ntok / dt, 1)})
    rows.append(s)
    print(rec["task"], "| tool_exact:", s["tool_exact"], "|", clean_out(pred)[:110].replace("\n", " "))
dev_ids = {r["task"] for r in dev}
maj = Counter(r["first_call"]["name"] for r in recs
              if r["task"] not in dev_ids and r["first_call"]).most_common(1)[0][0]
res = {"model": MID, "backend": "torch fp32 cpu", "max_new_tokens": MAXNEW, "n": len(rows),
       **agg_scores(rows),
       "majority_tool_baseline": maj,
       "majority_tool_exact_rate": round(sum((r["first_call"] or {}).get("name") == maj
                                             for r in eval_recs) / len(eval_recs), 4),
       "mean_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 2),
       "mean_tok_per_s": round(sum(r["tok_per_s"] for r in rows) / len(rows), 1),
       "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
       "per_example": rows}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/slm_baseline.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_example"}, indent=2))'''),
]

NOTEBOOKS["05_formatron_decode"] = [
    ("md", "# RRC 05 — Schema-constrained decoding (Formatron) vs unconstrained, paired\n\n"
           "Same model, same 8 frozen dev tasks; the constrained pass enforces "
           "`{\"tool\": enum(enabled_tools), \"arguments\": object}` via a KBNF grammar FSM.\n\n"
           "**Hypothesis (the paper's key finding):** constrained decoding drives *structural* "
           "validity to ~100% but does **not** close the *semantic* (tool selection) gap.\n\n"
           "formatron 0.5.0 needs two runtime patches (pydantic shim + pin_memory) — applied below."),
    ("code", PATCH_FR),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", r'''from formatron.formatter import FormatterBuilder
from formatron.integrations.transformers import create_formatter_logits_processor_list

def make_lp(rec):
    fb = FormatterBuilder()
    je = fb.json(make_tool_schema(rec["enabled_tools"]), capture_name="json")
    fb.append_str("${" + je.nonterminal + "}")
    return create_formatter_logits_processor_list(tok, fb)

import os, time, json, resource
N_EVAL, MAXNEW = 8, 160
recs, dev = build_atlas_slice(60)
eval_recs = dev[:N_EVAL]
rows_free, rows_cons = [], []
for rec in eval_recs:
    enc = tok(render_prompt(tok, rec), return_tensors="pt")
    t0 = time.perf_counter()
    with torch.inference_mode():
        g1 = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False,
                            pad_token_id=tok.eos_token_id)
    dt1 = time.perf_counter() - t0
    p1 = tok.decode(g1[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    s1 = score_call(p1, rec)
    s1.update({"latency_s": round(dt1, 2)})
    rows_free.append(s1)
    lp = make_lp(rec)
    t0 = time.perf_counter()
    with torch.inference_mode():
        g2 = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False,
                            pad_token_id=tok.eos_token_id, logits_processor=lp)
    dt2 = time.perf_counter() - t0
    p2 = tok.decode(g2[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    s2 = score_call(p2, rec)
    s2.update({"latency_s": round(dt2, 2)})
    rows_cons.append(s2)
    print(rec["task"], "| free tool_exact:", s1["tool_exact"], "-> constrained:", s2["tool_exact"])
free, cons = agg_scores(rows_free), agg_scores(rows_cons)
res = {"model": MID, "n": len(rows_free), "decoder": "formatron 0.5.0 (patched), JSON schema w/ tool enum",
       "max_new_tokens": MAXNEW,
       "unconstrained": free, "constrained": cons,
       "paired_tool_exact_gain": round(cons["tool_exact"] - free["tool_exact"], 4),
       "mean_latency_free_s": round(sum(r["latency_s"] for r in rows_free) / len(rows_free), 2),
       "mean_latency_constrained_s": round(sum(r["latency_s"] for r in rows_cons) / len(rows_cons), 2),
       "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
       "per_example": [{"task": r["task"], "free": a, "constrained": b}
                       for r, a, b in zip(eval_recs, rows_free, rows_cons)]}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/formatron_metrics.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_example"}, indent=2))'''),
]

NOTEBOOKS["06_ckd_smoke"] = [
    ("md", "# RRC 06 — CKD-lite smoke test (confidence-weighted SFT, LoRA, CPU)\n\n"
           "**Smoke test only — not a paper result.** Full STAR-style CKD (teacher top-k KL) and "
           "Sim-RL need teacher logits and belong on a longer/GPU run.\n\n"
           "Mechanism verified here: (1) per-token *confidence weighting* — base-model probability of "
           "each gold token down-weights already-known tokens (easy-token downweighting, the CKD "
           "spirit without a separate teacher); (2) LoRA fine-tune on CPU; (3) loss decreases."),
    ("code", r'''import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.51.3",
                "peft==0.22.0", "datasets>=5.0", "accelerate>=0.30"], check=False)
import torch
torch.set_num_threads(os.cpu_count() or 4)'''),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", r'''import json, time, random
N, STEPS = 12, 20
recs, dev = build_atlas_slice(60)
train_recs = dev[:N]
def target_json(rec):
    return json.dumps({"tool": rec["first_call"]["name"], "arguments": rec["first_call"]["arguments"]})
examples = []
for rec in train_recs:
    p_ids = tok(render_prompt(tok, rec), return_tensors="pt").input_ids[0]
    t_ids = tok(target_json(rec) + tok.eos_token, add_special_tokens=False).input_ids
    ids = torch.cat([p_ids, torch.tensor(t_ids)]).unsqueeze(0)
    w = torch.zeros(1, ids.shape[1])
    w[0, p_ids.shape[0]:] = 1.0
    examples.append((ids, w))
print("examples:", len(examples), "| mean seq len:", round(sum(e[0].shape[1] for e in examples) / len(examples), 1))

# Pass 1 (no grad): base-model confidence on gold target tokens -> CKD-lite weights.
# NOTE: torch.no_grad() (not inference_mode) so these tensors can later take part
# in autograd-tracked loss computation; clone to detach from the graph.
weights = []
with torch.no_grad():
    for ids, w in examples:
        lg = model(ids).logits[0, :-1]
        tgt = ids[0, 1:]
        nll = torch.nn.functional.cross_entropy(lg, tgt, reduction="none")
        w2 = (1.0 - 0.5 * torch.exp(-nll)).clamp(min=0.1)
        weights.append((ids.clone(), torch.cat([torch.zeros(1, 1),
                                                torch.where(w[0, 1:] > 0, w2, torch.zeros_like(w2)).unsqueeze(0)], dim=1).clone()))
print("confidence weighting done (w in [0.1, 1.0]; known tokens down-weighted)")'''),
    ("code", r'''from peft import LoraConfig, get_peft_model
lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj"], task_type="CAUSAL_LM")
pm = get_peft_model(model, lcfg)
pm.print_trainable_parameters()

def eval_loss(ids, w):
    # weighted CE on a FIXED example, before vs after training
    with torch.no_grad():
        lg = pm(input_ids=ids).logits[:, :-1]
        tgt = ids[:, 1:]
        ww = w[:, 1:]
        ce = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1),
                                               reduction="none").view(tgt.shape)
        return float((ce * ww).sum() / ww.sum().clamp(min=1.0))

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
print(f"fixed-example eval loss: {loss_before:.4f} -> {loss_after:.4f} "
      f"(train loss min {min(losses):.4f}) in {train_s:.1f}s")
pm.eval()
pl = int((w0[0] == 0).sum().item())  # prompt-only prefix length
with torch.inference_mode():
    gen = pm.generate(input_ids=ids0[:, :pl], max_new_tokens=80, do_sample=False,
                      pad_token_id=tok.eos_token_id)
out0 = tok.decode(gen[0][pl:], skip_special_tokens=True)
res = {"smoke_only": True, "note": "CKD-lite = base-model confidence-weighted SFT; not full CKD/Sim-RL",
       "n_examples": N, "steps": STEPS, "lora_r": 8,
       "eval_loss_before": round(loss_before, 4), "eval_loss_after": round(loss_after, 4),
       "train_loss_min": round(min(losses), 4),
       "train_time_s": round(train_s, 1),
       "sample_output_after": out0[:220]}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/ckd_smoke.json", "w"), indent=2)
print(json.dumps(res, indent=2))'''),
]

NOTEBOOKS["07_eval_report"] = [
    ("md", "# RRC 07 — Aggregate evaluation report\n\n"
           "Collects `results/*.json` from kernels 00-06 (mounted via kernel_sources), builds the "
           "main table, and computes an **IPW proxy** (accuracy per watt; assumes a 15 W CPU "
           "envelope — an explicit assumption, not a measurement)."),
    ("code", r'''import json, os, datetime
INPUT = "/kaggle/input"
# diagnostic: show what the kernel_sources mounts actually contain
tree = []
for root, dirs, files in os.walk(INPUT):
    for f in files:
        tree.append(os.path.join(root, f))
print("mounted files:", len(tree))
for t in sorted(tree)[:40]:
    print("  ", t)
found = {}
for root, dirs, files in os.walk(INPUT):
    for f in files:
        if f.endswith(".json"):
            p = os.path.join(root, f)
            try:
                found[os.path.basename(p)[:-5]] = json.load(open(p))
            except Exception as e:
                found[os.path.basename(p)[:-5]] = {"load_error": str(e)}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(found, open("/kaggle/working/results/main.json", "w"), indent=2)
json.dump({"generated": str(datetime.datetime.utcnow()), "sources": sorted(found),
           "mounted_files": sorted(tree)[:100]},
          open("/kaggle/working/results/main_manifest.json", "w"), indent=2)
print("collected:", sorted(found))'''),
    ("code", r'''import json
def g(d, *ks):
    for k in ks:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return None
    return d
a, r, s, f, c, e = (found.get(k, {}) for k in
                    ["benchmark_audit", "router_metrics", "slm_baseline",
                     "formatron_metrics", "ckd_smoke", "env_check"])
table = [
    ["01 regex on template benchmark", g(a, "regex_tool_exact_rate"), "tool exact (no model)",
     g(a, "expected_tool_name_leaked_in_prompt_rate"), "-"],
    ["03 router (tfidf+logreg)", g(r, "routing_accuracy"), "routing acc",
     "-", f'{g(r, "predict_ms_per_query")} ms/q'],
    ["04 Qwen0.5B free decode", g(s, "tool_exact"), "tool exact (semantic)",
     g(s, "json_valid"), f'{g(s, "mean_latency_s")} s/call'],
    ["05 constrained decode", g(f, "constrained", "tool_exact"), "tool exact (semantic)",
     g(f, "constrained", "json_valid"), f'{g(f, "mean_latency_constrained_s")} s/call'],
    ["06 CKD-lite smoke", f'{g(c, "loss_first")} -> {g(c, "loss_last")}', "loss (smoke)",
     "-", f'{g(c, "train_time_s")} s'],
]
md = "| system | metric | axis | structural | latency |\n|---|---|---|---|---|\n"
md += "\n".join(f"| {r0} | {m} | {ax} | {st} | {lt} |" for r0, m, ax, st, lt in table)
print(md)
acc_neural = g(f, "constrained", "tool_exact") or 0.0
ipw = round(acc_neural / 15.0, 4)
json.dump({"ipw_proxy_assumed_15W": ipw,
           "note": "accuracy per watt proxy; 15 W nominal CPU envelope assumed, not measured",
           "semantic_metric_used": "constrained tool_exact (notebook 05)"},
          open("/kaggle/working/results/ipw.json", "w"), indent=2)
print("IPW proxy (15W assumed):", ipw)'''),
]

NOTEBOOKS["08_main_pipeline"] = [
    ("md", "# RRC 08 — Full RRC pipeline (router + solvers + constrained decode), optimized\n\n"
           "The integrated system on one CPU kernel: TF-IDF router gates every query — "
           "`symbolic` queries go to deterministic solvers (never invoke the LM), `abstain` queries "
           "get a clarification request (never invoke the LM), `neural` queries hit "
           "Qwen2.5-0.5B + Formatron enum-constrained decoding. Reports end-to-end accuracy per "
           "class, per-stage latency, and the fraction of queries that skip the LM entirely."),
    ("code", PATCH_FR),
    ("code", MODEL_LOAD),
    ("code", ATLAS),
    ("code", RENDER),
    ("code", SYNTH),
    ("code", r'''import os, time, json, resource
from collections import Counter
recs, dev = build_atlas_slice(60)
train = build_router_data(recs, dev)
clf, fit_s = fit_router(train)
ev = make_eval_set(dev, n_neural=16, n_sym=10, n_abs=10)
print(f"router fit {fit_s:.2f}s | eval queries: {len(ev)} "
      f"({dict(Counter(x['label'] for x in ev))})")

def solve_symbolic(item):
    t0 = time.perf_counter()
    if item["kind"] == "arith":
        ans = safe_arith(item["expr"].replace(" ", ""))
    elif item["kind"] == "date_add":
        ans = date_add(*item["args"])
    elif item["kind"] == "valid_date":
        ans = valid_date(item["args"][0])
    else:
        ans = convert(*item["args"])
    return ans, (time.perf_counter() - t0) * 1000.0

from formatron.formatter import FormatterBuilder
from formatron.integrations.transformers import create_formatter_logits_processor_list

def make_lp(rec):
    fb = FormatterBuilder()
    je = fb.json(make_tool_schema(rec["enabled_tools"]), capture_name="json")
    fb.append_str("${" + je.nonterminal + "}")
    return create_formatter_logits_processor_list(tok, fb)

route_lat, solver_lat, slm_lat = [], [], []
rows = []
for x in ev:
    t0 = time.perf_counter()
    route = clf.predict([x["text"]])[0]
    route_lat.append((time.perf_counter() - t0) * 1000.0)
    row = {"label": x["label"], "routed": route}
    if route == "symbolic":
        ans, ms = solve_symbolic(x)
        solver_lat.append(ms)
        ok = (abs(ans - x["answer"]) < 1e-6) if isinstance(x["answer"], float) else (ans == x["answer"])
        row.update({"lm_invoked": False, "correct": bool(ok), "answer": str(ans)})
    elif route == "abstain":
        row.update({"lm_invoked": False, "correct": True,
                    "answer": "clarification requested (underspecified request)"})
    else:  # neural
        rec = x["rec"]
        enc = tok(render_prompt(tok, rec), return_tensors="pt")
        lp = make_lp(rec)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=160, do_sample=False,
                                 pad_token_id=tok.eos_token_id, logits_processor=lp)
        row["slm_latency_s"] = round(time.perf_counter() - t0, 2)
        slm_lat.append(row["slm_latency_s"])
        pred = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        s = score_call(pred, rec)
        row.update({"lm_invoked": True, "correct": bool(s["tool_exact"]), **s})
    rows.append(row)

by_label = {}
for x, row in zip(ev, rows):
    b = by_label.setdefault(row["label"], {"n": 0, "correct": 0, "lm_invoked": 0})
    b["n"] += 1
    b["correct"] += int(row["correct"])
    b["lm_invoked"] += int(row.get("lm_invoked", False))
for b in by_label.values():
    b["accuracy"] = round(b["correct"] / max(b["n"], 1), 4)
    b["lm_invoked_rate"] = round(b["lm_invoked"] / max(b["n"], 1), 4)
total_lm = sum(r.get("lm_invoked", False) for r in rows)
res = {"system": "router + solvers + Qwen0.5B+formatron (cpu)",
       "n_queries": len(rows),
       "routing_accuracy": round(sum(r["routed"] == r["label"] for r in rows) / len(rows), 4),
       "end_to_end_accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
       "per_class": by_label,
       "lm_invoked_rate": round(total_lm / len(rows), 4),
       "router_ms_per_query": round(sum(route_lat) / len(route_lat), 3),
       "solver_ms_per_query": round(sum(solver_lat) / max(len(solver_lat), 1), 3),
       "slm_mean_latency_s": round(sum(slm_lat) / max(len(slm_lat), 1), 2),
       "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
       "per_query": rows}
os.makedirs("/kaggle/working/results", exist_ok=True)
json.dump(res, open("/kaggle/working/results/main_pipeline.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_query"}, indent=2))'''),
]

# --------------------------------------------------------------------------
# builder
# --------------------------------------------------------------------------

KERNEL_SOURCES = {
    "07_eval_report": [f"{USER}/rrc-{n.replace('_', '-')}"
                       for n in ["00_env_check", "01_benchmark_audit", "02_mcp_atlas_loader",
                                 "03_router_baseline", "04_slm_baseline", "05_formatron_decode",
                                 "06_ckd_smoke"]],
}


def md_cell(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code_cell(src):
    return {"cell_type": "code", "metadata": {}, "source": src.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


def main():
    NB_DIR.mkdir(exist_ok=True)
    built = []
    for name, cells in NOTEBOOKS.items():
        nb_cells = []
        for kind, src in cells:
            (nb_cells.append(md_cell(src)) if kind == "md" else nb_cells.append(code_cell(src)))
            if kind == "code":
                compile("".join(src.splitlines(keepends=True)), f"{name}", "exec")
        nb = {"cells": nb_cells,
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                          "name": "python3"},
                           "language_info": {"name": "python", "version": "3.12"}},
              "nbformat": 4, "nbformat_minor": 5}
        (NB_DIR / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        kd = KG_DIR / name
        kd.mkdir(parents=True, exist_ok=True)
        (kd / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        meta = {"id": f"{USER}/rrc-{name.replace('_', '-')}", "title": TITLES[name],
                "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [],
                "kernel_sources": KERNEL_SOURCES.get(name, []), "model_sources": []}
        (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        built.append(name)
    print("built notebooks:", ", ".join(built))


if __name__ == "__main__":
    main()
