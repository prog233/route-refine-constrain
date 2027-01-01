#!/usr/bin/env python3
"""Generate paper figures + benchmark report from results/*.json.

Regenerates everything available on each run; skips runs whose results are
not pulled yet. Output: paper/figures/*.png + paper/BENCHMARK_REPORT.md
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREEN, RED, GRAY = "#3B6FB6", "#E8833A", "#4C9F70", "#C44E52", "#9A9A9A"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(key):
    hits = sorted(RES.glob(f"*/results/{key}.json"))
    return json.load(open(hits[0])) if hits else None


def flat_rows(res, row_key):
    return [dict(a, task=r["task"], gold_tool=r["gold_tool"], hit=r["retriever_hit5"])
            for r in res.get(row_key, []) for a in r["attempts"]]


def tax(flat):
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


def struct_mean(d):
    ks = ["json_valid", "schema_valid", "tool_in_catalog"]
    return sum(d[k] for k in ks) / len(ks)


# ---------------------------------------------------------------- fig 3: two-axis
f05 = load("formatron_metrics")
f09 = load("neural_upgrade")
if f05 or f09:
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
    if f05:
        ax = axs[0]
        keys = ["json_valid", "schema_valid", "tool_in_catalog", "tool_exact", "args_key_cover"]
        labels = ["JSON\nvalid", "schema\nvalid", "tool in\ncatalog", "tool exact\n(semantics)", "args keys\ncovered"]
        free = [f05["unconstrained"][k] for k in keys]
        cons = [f05["constrained"][k] for k in keys]
        x = range(len(keys))
        ax.bar([i - 0.2 for i in x], free, 0.4, label="unconstrained", color=GRAY)
        ax.bar([i + 0.2 for i in x], cons, 0.4, label="+Formatron", color=BLUE)
        ax.set_xticks(list(x), labels)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("rate")
        ax.set_title(f"(a) paired, n=8 dev tasks\nQwen2.5-0.5B-Instruct", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    if f09:
        ax = axs[1]
        A, B = f09["config_A_zero_shot_unconstrained"], f09["config_B_retriever_fewshot_constrained"]
        groups = ["structural\n(mean of 3)", "tool exact\n(semantics)"]
        av = [struct_mean(A), A["tool_exact"]]
        bv = [struct_mean(B), B["tool_exact"]]
        x = range(2)
        ax.bar([i - 0.2 for i in x], av, 0.4, label="A: zero-shot unconstrained", color=GRAY)
        ax.bar([i + 0.2 for i in x], bv, 0.4, label="B: retriever+few-shot+constraint", color=ORANGE)
        for i, v in enumerate(bv):
            ax.text(i + 0.2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        for i, v in enumerate(av):
            ax.text(i - 0.2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_xticks(list(x), groups)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"(b) paired, n={f09['n_tasks']} tasks\nRRC-0.5B config A vs B", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Constrained decoding fixes form, not selection (two-axis evaluation)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_two_axis.png", dpi=150, bbox_inches="tight")
    print("fig3 written")

# ---------------------------------------------------------------- fig 4: routing
f08 = load("main_pipeline")
if f08:
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [3, 2]})
    ax = axs[0]
    pc = f08["per_class"]
    cls = ["symbolic", "abstain", "neural"]
    acc = [pc[c]["accuracy"] for c in cls]
    n = [pc[c]["n"] for c in cls]
    bars = ax.bar(cls, acc, color=[GREEN, GREEN, ORANGE])
    for b, v, k in zip(bars, acc, n):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}\n(n={k})", ha="center", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("end-to-end accuracy")
    ax.set_title(f"per-class end-to-end accuracy (routing acc {f08['routing_accuracy']:.2f})", fontsize=10)
    ax = axs[1]
    lm = f08["lm_invoked_rate"]
    ax.pie([lm, 1 - lm], labels=["SLM invoked", "router/solver only"],
           colors=[ORANGE, GREEN], autopct="%1.1f%%", startangle=90,
           wedgeprops=dict(edgecolor="w"))
    ax.set_title(f"LM invocation rate\nrouter {f08['router_ms_per_query']} ms | solver "
                 f"{f08['solver_ms_per_query']} ms", fontsize=10)
    fig.suptitle("Neuro-symbolic routing: what never reaches the language model", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_routing.png", dpi=150, bbox_inches="tight")
    print("fig4 written")

# ---------------------------------------------------------------- fig 5: efficiency
if f08:
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axs[0]
    names = ["solver", "router", "SLM decode\n(neural path)"]
    vals = [f08["solver_ms_per_query"], f08["router_ms_per_query"],
            f08["slm_mean_latency_s"] * 1000]
    ax.barh(names, vals, color=[GREEN, GREEN, ORANGE], log=True)
    for i, v in enumerate(vals):
        ax.text(v * 1.15, i, f"{v:.3g} ms", va="center", fontsize=9)
    ax.set_xlabel("ms per query (log scale)")
    ax.set_title("per-stage latency", fontsize=10)
    ax = axs[1]
    f04 = load("slm_baseline")
    f05b = load("formatron_metrics")
    names, v, c = [], [], []
    if f04:
        names.append("Qwen0.5B\nunconstrained")
        v.append(f04["peak_rss_gb"])
        c.append(GRAY)
    if f05b:
        names.append("Qwen0.5B\n+Formatron")
        v.append(f05b["peak_rss_gb"])
        c.append(BLUE)
    names.append("full RRC\npipeline")
    v.append(f08["peak_rss_gb"])
    c.append(ORANGE)
    ax.bar(names, v, color=c)
    for i, x in enumerate(v):
        ax.text(i, x + 0.05, f"{x:.1f} GB", ha="center", fontsize=9)
    ax.set_ylabel("peak RSS (GB)")
    ax.set_title("peak memory (Kaggle CPU, 2 threads)", fontsize=10)
    fig.suptitle("CPU-only efficiency profile", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_efficiency.png", dpi=150, bbox_inches="tight")
    print("fig5 written")

# ---------------------------------------------------------------- fig 6: taxonomy
panels = []
if f09:
    panels.append(("09 A: zero-shot\n(unconstrained)", tax(flat_rows(f09, "rows_A"))))
    panels.append(("09 B: ret.+few-shot\n+constraint", tax(flat_rows(f09, "rows_B"))))
f10 = load("rft_distill")
if f10:
    panels.append(("10 C: RFT student", tax(flat_rows(f10, "rows_C"))))
f11 = load("scale_main")
rel = load("scale_reliability")
if f11:
    panels.append((f"11: held-out\n(n={f11['n_eval_tasks']})", tax(flat_rows(f11, "rows_B"))))
if panels:
    keys = ["correct", "argument", "selection", "structural"]
    colors = [GREEN, "#7B9E87", ORANGE, RED]
    labels = ["correct (tool+args)", "argument error", "selection error", "structural error"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    left = [0] * len(panels)
    names = [p[0] for p in panels]
    for k, col, lab in zip(keys, colors, labels):
        vals = [p[1][k] / max(sum(p[1].values()), 1) for p in panels]
        ax.barh(names, vals, left=left, color=col, label=lab)
        for i, v in enumerate(vals):
            if v > 0.04:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", va="center", ha="center",
                        fontsize=8, color="w")
        left = [l + v for l, v in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of attempts")
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, -0.35), ncol=2)
    ax.set_title("Error taxonomy: where attempts fail (form vs selection vs arguments)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_taxonomy.png", dpi=150, bbox_inches="tight")
    print("fig6 written")

# ---------------------------------------------------------------- fig 7: retrieval ceiling
ceil = []
if f09:
    B = f09["config_B_retriever_fewshot_constrained"]
    ceil.append(("09 B\n(40 tasks)", B["retriever_recall_at5"], B["tool_exact"]))
if f10:
    C = f10["config_C_rft_student"]
    ceil.append(("10 C: RFT\n(40 tasks)", C["retriever_recall_at5"], C["tool_exact"]))
if f11:
    B11 = f11["config_B_held_out"]
    ceil.append(("11 held-out\n(435 tasks)", B11["retriever_recall_at5"], B11["tool_exact"]))
if ceil:
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = range(len(ceil))
    ax.bar([i - 0.2 for i in x], [c[1] for c in ceil], 0.4, color=GRAY,
           label="retriever recall@5 (ceiling)")
    ax.bar([i + 0.2 for i in x], [c[2] for c in ceil], 0.4, color=ORANGE,
           label="achieved tool_exact")
    for i, c in enumerate(ceil):
        ax.text(i - 0.2, c[1] + 0.02, f"{c[1]:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, c[2] + 0.02, f"{c[2]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(list(x), [c[0] for c in ceil])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("The retriever ceiling bounds the neural path", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_retrieval_ceiling.png", dpi=150, bbox_inches="tight")
    print("fig7 written")

# ---------------------------------------------------------------- fig 8: backbone
f12 = load("stats_backbone")
if f12 and "backbone_paired_40tasks" in f12:
    bp = f12["backbone_paired_40tasks"]
    q25, q3 = bp["Qwen2.5-0.5B"], bp["Qwen3-0.6B"]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    groups = ["structural\n(mean of 3)", "tool exact\n(semantics)", "args keys\ncovered"]
    v25 = [struct_mean(q25), q25["tool_exact"], q25["args_key_cover"]]
    v3 = [struct_mean(q3), q3["tool_exact"], q3["args_key_cover"]]
    x = range(3)
    ax.bar([i - 0.2 for i in x], v25, 0.4, label="Qwen2.5-0.5B", color=BLUE)
    ax.bar([i + 0.2 for i in x], v3, 0.4, label="Qwen3-0.6B", color=ORANGE)
    for i, (a, b) in enumerate(zip(v25, v3)):
        ax.text(i - 0.2, a + 0.02, f"{a:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, b + 0.02, f"{b:.2f}", ha="center", fontsize=9)
    ax.set_xticks(list(x), groups)
    ax.set_ylim(0, 1.05)
    mcp = bp.get("mcnemar_p")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Paired backbone comparison (n=40, config B)"
                 + (f"  |  McNemar p={mcp:.3f}" if isinstance(mcp, float) else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_backbone.png", dpi=150, bbox_inches="tight")
    print("fig8 written")

# ---------------------------------------------------------------- report
f01 = load("benchmark_audit")
f03 = load("router_metrics")
f02 = load("atlas_split")
f07 = load("ipw")
L = []
L.append("# RRC benchmark report (auto-generated from results/*.json)\n")
L.append("All runs: Kaggle CPU kernels (2 threads, fp32, greedy unless stated). "
         "Evaluation benchmark: **MCP-Atlas** (`ScaleAI/MCP-Atlas`, CC-BY-4.0), first-step "
         "tool-selection slice; distractor-rich (7-37 enabled tools/task).\n")
if f01:
    L.append("## 1. Benchmark validity audit\n")
    L.append(f"- `sml_mcp_benchmark`: regex achieves **{f01['regex_tool_exact_rate']:.0%}** tool exact "
             f"/ {f01['regex_params_exact_rate']:.0%} params exact with NO model "
             f"(tool name leaked in {f01['expected_tool_name_leaked_in_prompt_rate']:.0%} of prompts) "
             f"-> template-gameable, cannot support SOTA claims; published Qwen2.5-0.5B baseline was 72%.\n")
if f02:
    L.append("## 2. Main benchmark protocol\n")
    L.append(f"- MCP-Atlas frozen dev split: {f02['n_dev_final']} tasks, "
             f"mean {f02['enabled_tools_mean_dev']:.1f} tools/task, sha256 `{f02['dev_hash_sha256'][:12]}...`\n")
if f03:
    L.append("## 3. Router (neuro-symbolic gate)\n")
    L.append(f"- routing accuracy **{f03['routing_accuracy']:.2f}** at **{f03['predict_ms_per_query']} ms/query** "
             f"(weak-label supervision, documented)\n")
if f05:
    L.append("## 4. Two-axis result (form vs selection)\n")
    L.append(f"- n=8 paired: unconstrained structural {struct_mean(f05['unconstrained']):.3f} / "
             f"semantic {f05['unconstrained']['tool_exact']:.3f}; +Formatron structural "
             f"**{struct_mean(f05['constrained']):.3f}** / semantic "
             f"**{f05['constrained']['tool_exact']:.3f}** -> form fixed, selection not\n")
if f09:
    A, B = f09["config_A_zero_shot_unconstrained"], f09["config_B_retriever_fewshot_constrained"]
    L.append("## 5. Neural-path upgrade (n=40 paired)\n")
    L.append(f"- A zero-shot: structural {struct_mean(A):.3f}, tool_exact {A['tool_exact']:.3f}\n"
             f"- B retriever+few-shot+constraint: structural {struct_mean(B):.3f}, "
             f"tool_exact **{B['tool_exact']:.3f}**, retriever recall@5 "
             f"**{B['retriever_recall_at5']:.3f}** (ceiling)\n"
             f"- McNemar counts: B-only {f09['mcnemar_counts_B_vs_A']['B_only_correct']}, "
             f"A-only {f09['mcnemar_counts_B_vs_A']['A_only_correct']}\n")
if f10:
    C = f10["config_C_rft_student"]
    L.append("## 6. Teacher-assisted RFT (CPU-adapted)\n")
    L.append(f"- teacher yield {f10['teacher']['teacher_exact']}/{f10['teacher']['teacher_runs']} verified; "
             f"RFT loss {f10['rft_loss_before']} -> {f10['rft_loss_after']}; "
             f"student tool_exact **{C['tool_exact']:.3f}** (recall@5 {C['retriever_recall_at5']:.3f})\n")
if f11:
    B11 = f11["config_B_held_out"]
    L.append("## 7. Held-out scale evaluation\n")
    L.append(f"- **n={f11['n_eval_tasks']} tasks** (retriever/shots fit only on dev60): tool_exact "
             f"**{B11['tool_exact']:.3f}** (95% bootstrap CI {f11['tool_exact_bootstrap95CI']}), "
             f"structural {struct_mean(B11):.3f}, recall@5 {B11['retriever_recall_at5']:.3f}\n")
    p3 = rel
    if p3:
        L.append(f"- pass3-style reliability: **{p3['pass3']}/{p3['n']}** all-3-attempts-correct; "
                 f"self-consistency {p3['self_consistent']}/{p3['n']}\n")
    pm = load("plan_metrics")
    if pm:
        L.append(f"- plan metrics (n={pm['n']}): coverage {pm['plan_coverage_mean']}, "
                 f"precision {pm['plan_precision_mean']}, Kendall tau {pm['kendall_tau_mean_where2']}\n")
if f12 and "backbone_paired_40tasks" in f12:
    bp = f12["backbone_paired_40tasks"]
    L.append("## 8. Backbone generality (paired, n=40)\n")
    L.append(f"- Qwen2.5-0.5B tool_exact {bp['Qwen2.5-0.5B']['tool_exact']:.3f} vs "
             f"Qwen3-0.6B **{bp['Qwen3-0.6B']['tool_exact']:.3f}** "
             f"(McNemar p={bp['mcnemar_p']}); constraint disables Qwen3 thinking by construction\n")
if f08:
    L.append("## 9. Integrated system (n=36)\n")
    L.append(f"- routing {f08['routing_accuracy']:.2f}; end-to-end symbolic "
             f"{f08['per_class']['symbolic']['accuracy']:.2f}, abstain "
             f"{f08['per_class']['abstain']['accuracy']:.2f}, neural "
             f"{f08['per_class']['neural']['accuracy']:.2f}; **LM invoked {f08['lm_invoked_rate']:.1%}**\n")
if f07:
    L.append(f"- IPW proxy {f07['ipw_proxy_assumed_15W']} acc/W (15 W assumed, not measured)\n")
L.append("\n## Scale caveat\n")
L.append("Smoke-to-medium scale (8-435 tasks). True MCP-Atlas claim coverage / pass@0.75 and "
         "DynamicMCPBench effect scoring need live MCP server execution; measured power (RAPL/Pi) "
         "pending. Figures: paper/figures/.\n")
rep = ROOT / "paper" / "BENCHMARK_REPORT.md"
rep.write_text("\n".join(L))
print("report written:", rep)
