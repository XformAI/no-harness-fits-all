"""Summarise an experiment: accuracy, cost, cost per solved task, paired tests, figures.

  python analyze.py results/exp1_multiagent
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mas import tasks as _v1, tasks_v2 as _v2
from mas.tasks import grade

GENERATORS = {"v1": _v1.generate_task, "v2": _v2.generate_task}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main(path):
    out = Path(path)
    df = pd.DataFrame([json.loads(l) for l in (out / "runs.jsonl").read_text().splitlines() if l.strip()])
    # Re-grade from stored answers with the current grader (grading fixes never need re-runs).
    cache, corr, fell = {}, [], []
    for _, r in df.iterrows():
        tv = r.get("task_version")
        key = ("v1" if not isinstance(tv, str) else tv, r["size"], int(r["seed"]))
        if key not in cache:
            cache[key] = GENERATORS[key[0]](key[1], key[2])
        t = cache[key]
        corr.append(grade(t, r["answer"]))
        fell.append(t.naive_answer != t.answer and grade(t, r["answer"], answer=t.naive_answer))
    regraded = sum(a != b for a, b in zip(corr, df["correct"]))
    if regraded:
        print(f"note: {regraded} run(s) changed grade under the current grader")
    df["correct"], df["fell_for_uncorrected"] = corr, fell
    figs = out / "figures"
    figs.mkdir(exist_ok=True)

    g = df.groupby(["budget", "size", "condition"])
    s = g.agg(n=("correct", "size"), acc=("correct", "mean"), k=("correct", "sum"), cost=("cost", "mean"),
              deleg=("n_delegations", "mean"), calls=("n_calls", "mean"),
              budget_out=("status", lambda x: (x == "budget_exhausted").mean()),
              uncorrected=("fell_for_uncorrected", "mean"), wall=("wall_s", "mean")).reset_index()
    s["acc_lo"], s["acc_hi"] = zip(*[wilson(k, n) for k, n in zip(s.k, s.n)])
    s["cost_per_solve"] = (s.cost * s.n) / s.k.replace(0, float("nan"))
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))

    print("\nStatus counts by condition:")
    print(pd.crosstab(df.condition, df.status).to_string())

    # paired comparisons on identical (task, budget) units
    print("\nPaired exact McNemar tests (same task + budget):")
    piv = df.pivot_table(index=["task_id", "budget"], columns="condition", values="correct", aggfunc="first")
    rows = []
    for a, b in combinations(piv.columns, 2):
        both = piv[[a, b]].dropna()
        x, y = both[a].astype(bool), both[b].astype(bool)
        bb, cc = int((x & ~y).sum()), int((~x & y).sum())
        rows.append(dict(a=a, b=b, n=len(both), acc_a=x.mean(), acc_b=y.mean(), a_only=bb, b_only=cc,
                         p=mcnemar_exact(bb, cc)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # figure 1: accuracy vs mean cost, one panel per budget
    for budget, sb in s.groupby("budget"):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for cond, sc in sb.groupby("condition"):
            ax.plot(sc.cost, sc.acc, marker="o", label=cond)
            for _, r in sc.iterrows():
                ax.annotate(r["size"][0].upper(), (r.cost, r.acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("mean cost per task (USD)")
        ax.set_ylabel("accuracy")
        ax.set_title(f"Accuracy vs cost, budget ${budget:.2f} (S/M/L = corpus size)")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figs / f"acc_vs_cost_b{budget:.2f}.png", dpi=200)
        plt.close(fig)

    # figure 2: accuracy by corpus size with 95% CIs
    known = ["small", "medium", "large", "hard-medium", "hard-large", "hard-xl"]
    order = [z for z in known if z in set(s["size"])]
    for budget, sb in s.groupby("budget"):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        conds = sorted(sb.condition.unique())
        w = 0.8 / len(conds)
        for i, cond in enumerate(conds):
            sc = sb[sb.condition == cond].set_index("size").reindex(order).dropna(subset=["acc"])
            xs = [order.index(z) + i * w for z in sc.index]
            ax.bar(xs, sc.acc, width=w, label=cond,
                   yerr=[sc.acc - sc.acc_lo, sc.acc_hi - sc.acc], capsize=2)
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(order))], order)
        ax.set_ylabel("accuracy (95% Wilson CI)")
        ax.set_title(f"Accuracy by corpus size, budget ${budget:.2f}")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(figs / f"acc_by_size_b{budget:.2f}.png", dpi=200)
        plt.close(fig)
    print(f"\nWrote {out / 'summary.csv'} and figures in {figs}")
    print(f"Total spend recorded: ${df.cost.sum():.2f} over {len(df)} runs")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/exp1_multiagent")
