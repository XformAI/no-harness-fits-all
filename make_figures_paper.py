"""Paper figures: reading vs accuracy (per model), early-stop trace, failure breakdown.
  python make_figures_paper.py   -> paper/figures/{reading_vs_accuracy,early_stop_trace,failure_modes}.png
"""
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paper_data import load, opened_and_steps, task

INK, MUTED, GRID, LIGHT = "#1f2328", "#6e7781", "#e6e8eb", "#c9ced4"
MODEL = {"opus": "#00b894", "sonnet": "#257de0", "haiku": "#f47230"}
EXPM = {"Exp 1": "o", "Exp 2": "s", "Exp 3": "D", "Exp 3b": "^"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
OUT = "paper/figures/"

df = load()
df["share"] = df.opened / df.n_docs
def model_of(c):
    return None if c.startswith(("lead", "team")) else c.split(":")[0].replace("single-", "")
df["model"] = df.condition.map(model_of)


def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


# ---------------- 1. reading vs accuracy, one panel per model ----------------
def fig_reading():
    cells = (df[df.model.notna()].groupby(["exp", "condition", "budget", "model"])
             .agg(acc=("correct", "mean"), share=("share", "mean"), n=("correct", "size")).reset_index())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, m in zip(axes, ["opus", "sonnet", "haiku"]):
        for o in ["opus", "sonnet", "haiku"]:  # other models as faint context
            if o != m:
                c = cells[cells.model == o]
                ax.scatter(c.share * 100, c.acc * 100, s=14, color=LIGHT, zorder=1, linewidths=0)
        c = cells[cells.model == m]
        for e, mk in EXPM.items():
            ce = c[c.exp == e]
            ax.scatter(ce.share * 100, ce.acc * 100, s=42, marker=mk, color=MODEL[m], edgecolors="white",
                       linewidths=0.8, zorder=3)
        rho = spearman(c.share, c.acc)
        if rho > 0.5:  # trend line only where reading predicts accuracy
            x = np.log10(c.share * 100)
            b = np.polyfit(x, c.acc * 100, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(10 ** xs, np.polyval(b, xs), color=MODEL[m], lw=2, alpha=0.6, zorder=2)
        else:
            o = c.loc[c.acc.idxmin()]
            ax.annotate("one tool call per turn\n(hit the turn limit)", (o.share * 100, o.acc * 100), xytext=(-118, -4),
                        textcoords="offset points", fontsize=7.5, color=INK,
                        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
            ax.text(1.0, 34, "reads 14-65% of the corpus;\naccuracy does not follow reading", fontsize=8, color=INK)
        ax.set_title(f"{m.capitalize()}: rank correlation {rho:.2f}", loc="left", fontsize=10,
                     fontweight="bold", color=INK)
        ax.text(0.98, 0.03, f"{len(c)} setups", transform=ax.transAxes, ha="right", fontsize=7.5, color=MUTED)
        ax.set_xscale("log"); ax.set_xlim(0.8, 80)
        ax.set_xticks([1, 3, 10, 30], ["1%", "3%", "10%", "30%"]); ax.minorticks_off()
        ax.set_xlabel("documents opened (% of corpus)")
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("accuracy (%)"); axes[0].set_ylim(0, 104)
    axes[1].set_xlabel("documents opened (% of corpus, log scale)")
    h = [Line2D([], [], marker=mk, ls="", color=MUTED, markersize=6, label=e.replace("Exp", "Experiment"))
         for e, mk in EXPM.items()]
    h.append(Line2D([], [], marker="o", ls="", color=LIGHT, markersize=5, label="other models"))
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    fig.savefig(OUT + "reading_vs_accuracy.png")
    plt.close(fig)
    return cells


# ---------------- 2. early-stop trace ----------------
def fig_trace(size="hard-large", seed=1010, budget=0.30):
    runs = [("results/exp3_failure_driven_harness", "sonnet:baseline", "standard harness", MUTED, "-"),
            ("results/exp3_failure_driven_harness", "sonnet:v3", "failure-driven harness (with pacing)", "#f47230", "-"),
            ("results/exp3b_no_pacing", "sonnet:v3-nopace", "failure-driven harness, pacing removed", "#257de0", "--")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.1), gridspec_kw={"wspace": 0.22})
    for src, c, lab, col, ls in runs:
        rid = f"{c}|{size}-{seed}|b{budget:.2f}"
        r = df[(df.run_id == rid)].iloc[0]
        _, st = opened_and_steps(src, rid)
        x = np.arange(1, len(st) + 1)
        op = [s["opened"] for s in st]
        spent = np.cumsum([s["cost"] for s in st])
        ok = "correct" if r.correct else "wrong"
        a1.step(x, op, where="post", color=col, lw=2.2, ls=ls, label=f"{lab}: {ok}")
        a2.plot(x, spent / budget * 100, color=col, lw=2.2, ls=ls)
        sub = [i + 1 for i, s in enumerate(st) if "submit_answer" in s["tools"]]
        mk = "o" if r.correct else "X"
        a1.plot(x[-1], op[-1], mk, ms=9, color=col, mec="white", mew=1.2, zorder=4)
        a2.plot(x[-1], spent[-1] / budget * 100, mk, ms=9, color=col, mec="white", mew=1.2, zorder=4)
        if c == "sonnet:v3":
            i = sub[0] - 1
            rem = budget - spent[i]
            left = int(rem / (spent[i] / (i + 1)))
            a2.annotate(f"first answer here; pacing note said\n“about {left} more steps” "
                        f"(\\${rem:.2f} of \\${budget:.2f} left)",
                        (x[i], spent[i] / budget * 100), xytext=(-150, 42), textcoords="offset points",
                        fontsize=8, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
    a2.axhline(100, color=INK, lw=1, ls=":")
    a2.text(1, 102, "budget", fontsize=8, color=MUTED)
    a1.set_xlabel("agent step"); a1.set_ylabel("documents opened")
    a2.set_xlabel("agent step"); a2.set_ylabel("budget spent (%)"); a2.set_ylim(0, 112)
    a1.set_title("What the agent read", loc="left", fontweight="bold", fontsize=10, color=INK)
    a2.set_title("What it spent", loc="left", fontweight="bold", fontsize=10, color=INK)
    for ax in (a1, a2):
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xlim(0.5, 17)
    h, l = a1.get_legend_handles_labels()
    h += [Line2D([], [], marker="o", ls="", color=MUTED, label="final answer correct"),
          Line2D([], [], marker="X", ls="", color=MUTED, label="final answer wrong")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.16), fontsize=8)
    fig.savefig(OUT + "early_stop_trace.png")
    plt.close(fig)


# ---------------- 3. failure modes ----------------
CATS = [("correct", "correct", "#00b894"), ("near", "near miss (within 2% or off by one)", "#f2a600"),
        ("shortcut", "shortcut answer (ignored changes)", "#ee7fac"), ("wrong", "other wrong answer", "#f47230"),
        ("noans", "no answer (stopped or turn limit)", "#9aa3ad"), ("budget", "ran out of budget", "#1f2328")]


def _num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", str(s))
    return float(m[0].replace(",", "")) if m else None


def category(r):
    if r.status == "budget_exhausted":
        return "budget"
    if r.status != "submitted":
        return "noans"
    if r.correct:
        return "correct"
    if r.shortcut:
        return "shortcut"
    t = task(r["size"], int(r.seed))
    if t.answer_type in ("usd", "count"):
        g, a = float(t.answer), _num(r.answer)
        if a is not None and (abs(a - g) <= max(1, 0.02 * abs(g)) if t.answer_type == "usd" else abs(a - g) <= 1):
            return "near"
    return "wrong"


def fig_failures():
    d = df[df.exp.isin(["Exp 3", "Exp 3b"])].copy()
    d["cat"] = d.apply(category, axis=1)
    order = [("haiku:baseline", "Haiku, standard"), ("haiku:v3", "Haiku, failure-driven"),
             ("sonnet:baseline", "Sonnet, standard"), ("sonnet:v3", "Sonnet, failure-driven"),
             ("sonnet:v3-nopace", "Sonnet, failure-driven $-$ pacing"),
             ("opus:baseline", "Opus, standard"), ("opus:v3", "Opus, failure-driven"),
             ("opus:v3-nopace", "Opus, failure-driven $-$ pacing"),
             ("team-opus+haiku:baseline", "Opus lead + Haiku helpers")]
    tab = pd.crosstab(d.condition, d.cat, normalize="index").reindex([o for o, _ in order]).fillna(0) * 100
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for k, lab, col in CATS:
        v = tab.get(k, pd.Series(0, index=tab.index)).values
        ax.barh(y, v, left=left, color=col, edgecolor="white", linewidth=1.5, height=0.7, label=lab)
        for yy, l0, vv in zip(y, left, v):
            if vv >= 7:
                ax.text(l0 + vv / 2, yy, f"{vv:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if k in ("budget", "wrong", "correct") else INK)
        left += v
    ax.set_yticks(y, [lab for _, lab in order]); ax.set_xlim(0, 100)
    ax.set_xlabel("share of runs (%)"); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for yy in [y[1] - 0.5, y[4] - 0.5, y[7] - 0.5]:
        ax.axhline(yy, color=MUTED, lw=0.6)
    ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.45, -0.38), fontsize=8)
    fig.savefig(OUT + "failure_modes.png")
    plt.close(fig)
    return pd.crosstab(d.condition, d.cat).reindex([o for o, _ in order])


if __name__ == "__main__":
    cells = fig_reading()
    for m, g in cells.groupby("model"):
        print(m, len(g), round(spearman(g.share, g.acc), 2))
    fig_trace()
    print(fig_failures())
