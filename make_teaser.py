"""Teaser figure for the paper's first page (experiment 3 held-out data, 48 paired runs per setup)."""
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
S = df.groupby("condition").agg(acc=("correct", "mean"), cost=("cost", "sum"), k=("correct", "sum"))
S["cps"] = S.cost / S.k
pv = pd.read_csv("results/exp3_failure_driven_harness/v3_vs_baseline.csv")
pv = pv[pv.scope == "all"].set_index("model").p

INK, MUTED, GRID = "#1f2328", "#6e7781", "#e6e8eb"
COL = {"haiku": "#f47230", "sonnet": "#257de0", "opus": "#00b894"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.45})
team = S.loc["team-opus+haiku:baseline"]

# ---- left: slope chart ----
for m in ["haiku", "sonnet", "opus"]:
    b, v = S.loc[f"{m}:baseline", "acc"] * 100, S.loc[f"{m}:v3", "acc"] * 100
    a1.plot([0, 1], [b, v], color=COL[m], lw=3, solid_capstyle="round", zorder=2)
    a1.plot(0, b, "o", ms=10, mfc="white", mec=COL[m], mew=2.5, zorder=3)
    a1.plot(1, v, "o", ms=10, color=COL[m], mec="white", mew=1.5, zorder=3)
    d = round(v) - round(b)  # from the rounded percentages the paper reports
    sig = f"  (p={pv[m]:.3f})" if pv[m] < 0.05 else ""
    a1.text(1.07, v, f"{m.capitalize()} {d:+d} pts{sig}", va="center", fontsize=9, color=INK,
            fontweight="bold" if pv[m] < 0.05 else "normal")
a1.axhline(team.acc * 100, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
a1.text(-0.05, team.acc * 100 + 1.2, f"best team (Opus lead + Haiku helpers) {team.acc:.0%}", fontsize=8, color=INK)
a1.set_xlim(-0.08, 1.95); a1.set_ylim(55, 100)
a1.set_xticks([0, 1], ["standard\nharness", "failure-driven\nharness"])
a1.set_ylabel("accuracy (%)")
a1.set_title("Same harness change, opposite effects", loc="left", fontsize=11, fontweight="bold", color=INK)

# ---- right: accuracy vs cost per solved task ----
pts = [("haiku:baseline", "Haiku", "haiku", False), ("haiku:v3", "Haiku + failure-driven harness", "haiku", True),
       ("sonnet:baseline", "Sonnet", "sonnet", False), ("opus:baseline", "Opus", "opus", False)]
for c, lab, m, filled in pts:
    r = S.loc[c]
    a2.plot(r.cps, r.acc * 100, "o", ms=11, color=COL[m] if filled else "white", mec=COL[m], mew=2.5, zorder=3)
a2.plot(team.cps, team.acc * 100, "D", ms=10, color=INK, mec="white", mew=1.5, zorder=3)
off = {"haiku:baseline": (10, 0), "haiku:v3": (12, 0), "sonnet:baseline": (12, 3), "opus:baseline": (10, 0)}
for c, lab, m, filled in pts:
    r = S.loc[c]
    a2.annotate(f"{lab}\n{r.acc:.0%} at ${r.cps:.2f}", (r.cps, r.acc * 100), xytext=off[c], textcoords="offset points",
                fontsize=8, color=INK, fontweight="bold" if filled else "normal",
                ha="left", va="center")
a2.annotate(f"Opus lead + Haiku helpers\n{team.acc:.0%} at ${team.cps:.2f}", (team.cps, team.acc * 100),
            xytext=(-12, 0), textcoords="offset points", ha="right", va="center", fontsize=8, color=INK)
h, t = S.loc["haiku:v3"], team
a2.annotate("", xy=(h.cps, 102), xytext=(t.cps, 102), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
a2.text((h.cps * t.cps) ** 0.5, 103.2, f"{t.cps / h.cps:.1f}× cheaper per solved task", ha="center", fontsize=8, color=MUTED)
a2.set_xscale("log"); a2.set_xlim(0.03, 1.0); a2.set_ylim(55, 107)
a2.set_xticks([0.03, 0.1, 0.3, 1.0], ["$0.03", "$0.10", "$0.30", "$1.00"]); a2.minorticks_off()
a2.set_xlabel("cost per solved task (log scale)"); a2.set_ylabel("accuracy (%)")
a2.set_title("Right harness: cheap model nears the best team", loc="left", fontsize=11, fontweight="bold", color=INK)
for ax in (a1, a2):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
a1.grid(axis="x", visible=False)
for p in ["figures/overview/teaser.png", "paper/figures/teaser.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight")
print(S.round(3))
