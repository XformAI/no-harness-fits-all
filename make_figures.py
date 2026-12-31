"""Overview figures across all experiment-1 data collected so far (pilot v1 + pilot v2).

  python make_figures.py            -> figures/overview/*.png (paper-ready, 300 dpi)
Re-grades every run with the current grader, like analyze.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mas import tasks as _v1, tasks_v2 as _v2
from mas.tasks import grade

GEN = {"v1": _v1.generate_task, "v2": _v2.generate_task}
SOURCES = ["results/exp1_multiagent_pilot", "results/exp1_multiagent_v2_pilot",
           "results/exp1_multiagent", "results/exp1_multiagent_v2"]
OUT = Path("figures/overview")

# validated categorical palette (fixed order) + secondary encoding: line style and marker
COND = {  # name: (label, color, linestyle, marker)
    "single-opus":      ("Single Opus",            "#257de0", "-",  "o"),
    "single-sonnet":    ("Single Sonnet",          "#f47230", "-",  "s"),
    "single-haiku":     ("Single Haiku",           "#00b894", "-",  "^"),
    "lead-opus+opus":   ("Opus lead + Opus helpers",   "#f2a600", "--", "D"),
    "lead-opus+haiku":  ("Opus lead + Haiku helpers",  "#ee7fac", "--", "v"),
    "lead-opus+sonnet": ("Opus lead + Sonnet helpers", "#008a17", "--", "P"),
}
SIZE_ORDER = ["small", "large", "hard-medium", "hard-large", "hard-xl"]
SIZE_LABEL = {"small": "v1 small\n3K tok", "large": "v1 large\n17K tok", "hard-medium": "v2 medium\n22K tok",
              "hard-large": "hard-large\n46K tokens", "hard-xl": "hard-xl\n71K tokens"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2, "lines.markersize": 6.5,
})


def load() -> pd.DataFrame:
    rows = []
    for src in SOURCES:
        p = Path(src) / "runs.jsonl"
        if p.exists():
            rows += [dict(json.loads(l), source=src) for l in p.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["task_version"] = df["task_version"].where(df["task_version"].apply(lambda v: isinstance(v, str)), "v1")
    cache, c, f = {}, [], []
    for _, r in df.iterrows():
        k = (r.task_version, r["size"], int(r.seed))
        t = cache.get(k) or cache.setdefault(k, GEN[k[0]](k[1], k[2]))
        c.append(grade(t, r.answer))
        f.append(t.naive_answer != t.answer and grade(t, r.answer, answer=t.naive_answer))
    df["correct"], df["trap"] = c, f
    df["outcome"] = "wrong answer"
    df.loc[df.correct, "outcome"] = "correct"
    df.loc[df.trap, "outcome"] = "fell for memo trap"
    df.loc[df.status == "budget_exhausted", "outcome"] = "ran out of budget"
    return df


def _legend(ax, conds, **kw):
    h = [plt.Line2D([], [], color=COND[c][1], ls=COND[c][2], marker=COND[c][3], label=COND[c][0]) for c in conds]
    ax.legend(handles=h, fontsize=7.5, **kw)


def fig_accuracy_by_size(df):
    """Heatmap: setups x corpus size, cell = accuracy (k/n). Lines would hide each other at 100%."""
    g = df.groupby(["condition", "size"]).agg(k=("correct", "sum"), n=("correct", "size")).reset_index()
    sizes = [s for s in SIZE_ORDER if s in set(g["size"])]
    conds = list(COND)
    acc = g.assign(a=g.k / g.n).pivot(index="condition", columns="size", values="a").reindex(index=conds, columns=sizes)
    kn = g.assign(t=g.k.astype(int).astype(str) + "/" + g.n.astype(str)).pivot(
        index="condition", columns="size", values="t").reindex(index=conds, columns=sizes)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.imshow(acc.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(conds)):
        for j in range(len(sizes)):
            v = acc.values[i, j]
            if v == v:
                ax.text(j, i, f"{v:.0%}\n{kn.values[i, j]}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(sizes)), [SIZE_LABEL[s] for s in sizes])
    ax.set_yticks(range(len(conds)), [COND[c][0] for c in conds])
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([x + 0.5 for x in range(len(sizes) - 1)], minor=True)
    ax.set_yticks([y + 0.5 for y in range(len(conds) - 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.axvline(1.5, color=INK, lw=1.2)
    ax.set_title("Accuracy by setup and corpus size (left of line: easy v1, right: hard v2)")
    fig.text(0.01, -0.03, "Pilot data: 2 tasks per cell (v1), 4 per cell (v2). Budget \\$0.80 (v1) / \\$0.75 (v2) per task.",
             fontsize=7, color=INK2)
    fig.savefig(OUT / "1_accuracy_by_size.png")
    plt.close(fig)


def fig_cost_vs_accuracy(df, size="hard-xl"):
    d = df[df["size"] == size].groupby("condition").agg(acc=("correct", "mean"), cost=("cost", "mean"),
                                                        n=("correct", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    budget = df[df["size"] == size].budget.iloc[0]
    ax.axvline(budget, color=AXIS, lw=1, ls=":")
    ax.text(budget, 1.02, f" budget \\${budget:.2f}", color=INK2, fontsize=7.5, va="bottom")
    offs = {"single-opus": (8, -12), "single-sonnet": (-8, -26), "single-haiku": (6, -4), "lead-opus+opus": (-6, 6),
            "lead-opus+haiku": (-8, 8), "lead-opus+sonnet": (6, 3)}
    for _, r in d.iterrows():
        c = r.condition
        big = c == "lead-opus+haiku"  # drawn larger + behind so an identical point stays visible
        ax.scatter(r.cost, r.acc, s=170 if big else 70, color=COND[c][1], marker=COND[c][3], edgecolor="white",
                   linewidth=1.5, zorder=2 if big else 3)
        ha = "right" if offs[c][0] < 0 else "left"
        ax.annotate(f"{COND[c][0]}\n{r.acc:.0%} · ${r.cost:.2f}", (r.cost, r.acc), xytext=offs[c],
                    textcoords="offset points", fontsize=7.5, color=INK, ha=ha)
    ax.set_xlim(0, budget * 1.25)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("mean cost per task (USD)")
    ax.set_ylabel("accuracy")
    ax.set_title("Hardest tasks (v2 xl, ~71K tokens): accuracy vs cost")
    fig.text(0.01, -0.02, f"Pilot v2, 4 tasks per setup. Top-left is best. Cost includes helpers. Where two setups land on the same "
             "point, the larger marker sits behind.",
             fontsize=7, color=INK2)
    fig.savefig(OUT / "2_cost_vs_accuracy_xl.png")
    plt.close(fig)


def fig_cost_and_delegation(df):
    v2 = df[df.task_version == "v2"]
    sizes = [s for s in SIZE_ORDER if s in set(v2["size"])]
    g = v2.groupby(["size", "condition"]).agg(cost=("cost", "mean"), deleg=("n_delegations", "mean")).reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for c in COND:
        d = g[g.condition == c].set_index("size").reindex(sizes)
        a1.plot(range(len(sizes)), d.cost, color=COND[c][1], ls=COND[c][2], marker=COND[c][3],
                markeredgecolor="white", markeredgewidth=1)
        dy = {"single-sonnet": -6, "lead-opus+haiku": 6}.get(c, 0)
        a1.annotate(COND[c][0], (len(sizes) - 1, d.cost.iloc[-1]), xytext=(6, dy), textcoords="offset points",
                    fontsize=7, color=INK, va="center")
        if c.startswith("lead"):
            a2.plot(range(len(sizes)), d.deleg, color=COND[c][1], ls=COND[c][2], marker=COND[c][3],
                    label=COND[c][0], markeredgecolor="white", markeredgewidth=1)
    a1.axhline(0.75, color=AXIS, lw=1, ls=":")
    a1.text(0, 0.76, "budget \\$0.75", fontsize=7, color=INK2, va="bottom")
    for a in (a1, a2):
        a.set_xticks(range(len(sizes)), [SIZE_LABEL[s] for s in sizes])
    a1.set_xlim(-0.2, len(sizes) + 0.9)
    a1.set_ylabel("mean cost per task (USD)")
    a1.set_title("Cost grows with corpus size")
    a1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:.2f}"))
    a2.set_ylabel("helpers spawned per task")
    a2.set_title("Leads delegate only when the corpus is large")
    a2.legend(fontsize=7.5, loc="upper left")
    fig.text(0.01, -0.03, "Pilot v2, 4 tasks per cell, budget $0.75 per task.", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "3_cost_and_delegation.png")
    plt.close(fig)


def fig_outcomes(df):
    v2 = df[df.task_version == "v2"]
    cats = [("correct", "#257de0"), ("wrong answer", "#f47230"), ("fell for memo trap", "#f2a600"),
            ("ran out of budget", "#666666")]
    tab = pd.crosstab(v2.condition, v2.outcome).reindex(list(COND)).fillna(0)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    left = pd.Series(0.0, index=tab.index)
    for name, col in cats:
        vals = tab[name] if name in tab else pd.Series(0, index=tab.index)
        ax.barh([COND[c][0] for c in tab.index], vals, left=left, color=col, edgecolor="white", linewidth=2,
                label=name, height=0.62)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v >= 1:
                ax.text(l + v / 2, i, f"{int(v)}", ha="center", va="center", fontsize=7.5,
                        color="#0b0b0b" if col == "#f2a600" else "white")
        left += vals
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("runs (pilot v2: 12 per setup)")
    ax.set_title("What happened in each run (v2 hard tasks)")
    ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.18))
    fig.savefig(OUT / "4_outcomes_v2.png")
    plt.close(fig)


def fig_cost_split(df, size="hard-xl"):
    # budget-sweep data at the $0.75 budget (the data the paper reports for experiment 1)
    d = df[(df.source == "results/exp1_multiagent_v2") & (df.budget == 0.75) & (df["size"] == size)
           & df.condition.str.startswith("lead")].groupby("condition")[
        ["lead_cost", "worker_cost"]].mean().reindex([c for c in COND if c.startswith("lead")])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    labels = [COND[c][0] for c in d.index]
    ax.barh(labels, d.lead_cost, color="#257de0", edgecolor="white", linewidth=2, height=0.6, label="Opus lead")
    ax.barh(labels, d.worker_cost, left=d.lead_cost, color="#f47230", edgecolor="white", linewidth=2, height=0.6,
            label="helpers")
    for i, (a, b) in enumerate(zip(d.lead_cost, d.worker_cost)):
        ax.text(a + b + 0.01, i, f"${a + b:.2f}  (helpers {b / (a + b):.0%})", va="center", fontsize=7.5, color=INK)
    ax.axvline(0.75, color=AXIS, lw=1, ls=":")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:.2f}"))
    ax.set_title("Where the money goes in teams (hard-xl, $0.75 budget): helper price dominates")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.savefig(OUT / "5_team_cost_split_xl.png")
    plt.close(fig)


def _wilson(k, n, z=1.96):
    import math
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_budget_curves(df):
    """Main result: accuracy vs per-task budget, one panel per corpus size (budget-sweep data only)."""
    sw = df[df.source == "results/exp1_multiagent_v2"]
    if sw.empty:
        return
    sizes = [z for z in SIZE_ORDER if z in set(sw["size"])]
    budgets = sorted(sw.budget.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.6 * len(sizes), 3.9), sharey=True)
    axes = [axes] if len(sizes) == 1 else axes
    for ax, size in zip(axes, sizes):
        d = sw[sw["size"] == size]
        for i, c in enumerate(COND):
            g = d[d.condition == c].groupby("budget").correct.agg(["sum", "size"]).reindex(budgets)
            acc = g["sum"] / g["size"]
            lo, hi = zip(*[_wilson(k, n) for k, n in zip(g["sum"], g["size"])])
            xs = [b * (1 + (i - 2.5) * 0.012) for b in budgets]  # tiny dodge
            ax.errorbar(xs, acc, yerr=[acc - pd.Series(lo, index=acc.index), pd.Series(hi, index=acc.index) - acc],
                        color=COND[c][1], ls=COND[c][2], marker=COND[c][3], capsize=2, elinewidth=0.8,
                        markeredgecolor="white", markeredgewidth=1, label=COND[c][0])
        ax.set_xscale("log")
        ax.set_xticks(budgets, [f"\\${b:.2f}" for b in budgets])
        ax.minorticks_off()
        ax.set_xlabel("budget per task (USD, log scale)")
        ax.set_title(SIZE_LABEL[size].replace("\n", ", "))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("accuracy (95% Wilson CI)")
    h = [plt.Line2D([], [], color=COND[c][1], ls=COND[c][2], marker=COND[c][3], label=COND[c][0]) for c in COND]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    n = sw.groupby(["size", "budget", "condition"]).size().min()
    fig.suptitle("Accuracy vs budget: which setup to use at a given spend per task", fontweight="bold", fontsize=11)
    fig.text(0.01, -0.17, f"Budget sweep, at least {n} tasks per point. Helpers share the lead's budget.",
             fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "0_accuracy_vs_budget.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    print(f"{len(df)} runs from {df.source.nunique()} result sets, total ${df.cost.sum():.2f}")
    fig_budget_curves(df)
    pilots = df[df.source.str.contains("pilot")]  # overview figures use pilot data only (no duplicate tasks)
    fig_accuracy_by_size(pilots)
    fig_cost_vs_accuracy(pilots)
    fig_cost_and_delegation(pilots)
    fig_outcomes(pilots)
    fig_cost_split(df)
    df.drop(columns=["calls"]).to_csv(OUT / "all_runs.csv", index=False)
    print("wrote", *sorted(p.name for p in OUT.iterdir()))
