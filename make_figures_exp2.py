"""Figure for experiment 2: every harness variant vs. baseline, per model."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = pd.read_csv("results/exp2_harness/variant_vs_baseline.csv")
LABEL = {"baseline": "Baseline", "no-search": "No search tool", "paged-read": "Paged reading",
         "batch-read": "Batch reading", "ctx-clear": "Context clearing", "ctx-clear-notes": "Context clearing + notes",
         "budget-hidden": "Budget hidden", "no-parallel": "One tool call per turn", "effort-low": "Effort: low",
         "effort-high": "Effort: high", "self-check": "Self-check prompt"}
ORDER = list(LABEL)[::-1]
COL = {"sonnet": "#257de0", "haiku": "#f47230"}
INK, MUTED = "#1f2328", "#6e7781"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})

fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True, gridspec_kw={"wspace": 0.12})
for i, model in enumerate(["sonnet", "haiku"]):
    d = res[res.model == model].set_index("variant").loc[ORDER]
    y = range(len(d))
    base = d.loc["baseline"]
    ax = axes[2 * i]
    ax.axvline(base.acc * 100, color=MUTED, lw=1, ls="--", zorder=0)
    for yy, (v, r) in zip(y, d.iterrows()):
        sig = r.p < 0.05 and v != "baseline"
        ax.plot([r.acc_lo * 100, r.acc_hi * 100], [yy, yy], color=COL[model], lw=2, alpha=.35, solid_capstyle="round")
        ax.plot(r.acc * 100, yy, "o", ms=8, color=COL[model] if v != "baseline" else INK,
                mec="white", mew=2, zorder=3)
        if sig:
            ax.text(r.acc_hi * 100 + 2, yy, (f"p={r.p:.3f}" if r.p >= 0.001 else "p<0.001"), va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 105); ax.set_xlabel("Accuracy (%) with 95% CI")
    ax.set_title(f"{model.capitalize()}: accuracy", loc="left", fontsize=10, color=INK, fontweight="bold")
    ax = axes[2 * i + 1]
    ax.axvline(1, color=MUTED, lw=1, ls="--", zorder=0)
    for yy, (v, r) in zip(y, d.iterrows()):
        ax.plot([1, r.cost_ratio], [yy, yy], color=COL[model], lw=2, solid_capstyle="round")
        ax.plot(r.cost_ratio, yy, "s", ms=7, color=COL[model] if v != "baseline" else INK, mec="white", mew=2, zorder=3)
        ax.text(max(r.cost_ratio, 1) + 0.08, yy, f"${r.cost:.3f}", va="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(0.3, 3.6); ax.set_xlabel("Cost per run vs. baseline (×)")
    ax.set_title(f"{model.capitalize()}: cost", loc="left", fontsize=10, color=INK, fontweight="bold")
for ax in axes:
    ax.grid(axis="x", color="#e6e8eb", lw=.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_yticks(range(len(ORDER))); axes[0].set_yticklabels([LABEL[v] for v in ORDER])
fig.suptitle("Experiment 2 — changing one harness setting at a time (24 tasks each, $0.75 budget, hard-large + hard-xl)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.text(0.01, -0.01, "Dashed line = baseline. p-values: exact McNemar, paired by task, shown only where p < 0.05.",
         fontsize=8, color=MUTED)
for p in ["figures/overview/6_exp2_harness.png", "results/exp2_harness/figures/exp2_harness.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight")
print("ok")
