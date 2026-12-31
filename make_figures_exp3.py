"""Figure for experiment 3: failure-driven harness (v3) vs baseline, per model and budget."""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mas import tasks_v2
from mas.tasks import grade

df = pd.DataFrame([json.loads(l) for l in open("results/exp3_failure_driven_harness/runs.jsonl")])
cache = {}
def T(r):
    k = (r["size"], int(r["seed"]))
    if k not in cache: cache[k] = tasks_v2.generate_task(*k)
    return cache[k]
df["correct"] = df.apply(lambda r: grade(T(r), r["answer"]), axis=1)
INK, MUTED, GRID = "#1f2328", "#6e7781", "#e6e8eb"
COL = {"opus": "#00b894", "sonnet": "#257de0", "haiku": "#f47230"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
PV = pd.read_csv("results/exp3_failure_driven_harness/v3_vs_baseline.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, gridspec_kw={"wspace": 0.42, "width_ratios": [1.2, 1]})
rows = [(m, b) for m in ["haiku", "sonnet", "opus"] for b in [0.30, 0.75]][::-1]
for ax, metric in zip(axes, ["acc", "cps"]):
    for y, (m, b) in enumerate(rows):
        vals = {}
        for var in ["baseline", "v3"]:
            x = df[(df.condition == f"{m}:{var}") & (df.budget == b)]
            vals[var] = x.correct.mean() * 100 if metric == "acc" else x.cost.sum() / max(x.correct.sum(), 1)
        t = df[(df.condition == "team-opus+haiku:baseline") & (df.budget == b)]
        team = t.correct.mean() * 100 if metric == "acc" else t.cost.sum() / max(t.correct.sum(), 1)
        ax.plot([vals["baseline"], vals["v3"]], [y, y], color=COL[m], lw=2.5, alpha=.5, solid_capstyle="round")
        ax.plot(vals["baseline"], y, "o", ms=8, mfc="white", mec=COL[m], mew=2, zorder=3)
        ax.plot(vals["v3"], y, "o", ms=8, color=COL[m], mec="white", mew=1.5, zorder=4)
        ax.plot(team, y, "|", ms=14, mew=2, color=INK, zorder=2)
        if metric == "acc":
            p = PV[(PV.model == m) & (PV.scope == f"b{b:.2f}")].p.iloc[0]
            lab = f"{vals['baseline']:.0f}% → {vals['v3']:.0f}%" + (f"  (p={p:.3f})" if p < 0.05 else "")
            ax.text(103, y, lab, va="center", fontsize=8, color=INK)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([f"{m.capitalize()}, ${b:.2f} budget" for m, b in rows])
axes[1].tick_params(axis="y", length=0)
axes[0].set_xlim(30, 102); axes[0].set_xlabel("Accuracy (%)")
axes[0].set_title("Accuracy: old harness → new harness", loc="left", fontweight="bold", color=INK)
axes[1].set_xscale("log"); axes[1].set_xlabel("Cost per solved task ($, log scale)")
axes[1].set_xticks([0.03, 0.1, 0.3, 1]); axes[1].set_xticklabels(["$0.03", "$0.10", "$0.30", "$1.00"])
axes[1].set_title("Cost per solved task", loc="left", fontweight="bold", color=INK)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=2, ms=8, label="Old harness (baseline)"),
     Line2D([], [], marker="o", ls="", color=MUTED, ms=8, label="New failure-driven harness"),
     Line2D([], [], marker="|", ls="", color=INK, ms=12, mew=2, label="Opus lead + Haiku helpers (exp 1 winner)")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Experiment 3 — failure-driven harness on 24 held-out tasks (12 hard-large + 12 hard-xl) per row",
             x=0.01, ha="left", fontsize=11, color=INK)
for p in ["figures/overview/7_exp3_harness.png", "results/exp3_failure_driven_harness/exp3_harness.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight")
print("ok")
