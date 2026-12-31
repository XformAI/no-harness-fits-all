"""Experiment 2: each harness variant vs. the same model's baseline (paired by task).

  python analyze_exp2.py   -> results/exp2_harness/variant_vs_baseline.csv + analysis_exp2.txt
"""
import json
from pathlib import Path
import pandas as pd
from analyze import wilson, mcnemar_exact
from mas import tasks_v2
from mas.tasks import grade

OUT = Path("results/exp2_harness")
df = pd.DataFrame([json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines() if l.strip()])
cache = {}
def regrade(r):
    k = (r["size"], int(r["seed"]))
    if k not in cache:
        cache[k] = tasks_v2.generate_task(*k)
    return grade(cache[k], r["answer"])
df["correct"] = df.apply(regrade, axis=1)
df["model"] = df.condition.str.split(":").str[0]
df["variant"] = df.condition.str.split(":").str[1]
df["key"] = df["size"] + "-" + df["seed"].astype(str)
df["finished"] = df.status.eq("submitted")
df["docs_opened"] = df["n_opened"] if "n_opened" in df else float("nan")

rows = []
for model, g in df.groupby("model"):
    base = g[g.variant == "baseline"].set_index("key")
    for v, gv in g.groupby("variant"):
        gv = gv.set_index("key")
        common = base.index.intersection(gv.index)
        b = int((base.loc[common, "correct"] & ~gv.loc[common, "correct"]).sum())  # baseline-only wins
        c = int((~base.loc[common, "correct"] & gv.loc[common, "correct"]).sum())  # variant-only wins
        k, n = int(gv.correct.sum()), len(gv)
        lo, hi = wilson(k, n)
        for scope, sub in [("all", gv), ("hard-large", gv[gv["size"] == "hard-large"]), ("hard-xl", gv[gv["size"] == "hard-xl"])]:
            pass
        rows.append(dict(model=model, variant=v, n=n, acc=k / n, acc_lo=lo, acc_hi=hi,
                         acc_large=gv[gv["size"] == "hard-large"].correct.mean(),
                         acc_xl=gv[gv["size"] == "hard-xl"].correct.mean(),
                         d_acc=k / n - base.correct.mean(), var_wins=c, base_wins=b,
                         p=mcnemar_exact(b, c), cost=gv.cost.mean(),
                         cost_ratio=gv.cost.mean() / base.cost.mean(),
                         cost_per_solve=gv.cost.sum() / max(k, 1), calls=gv.n_calls.mean(),
                         finished=gv.finished.mean(), max_ctx=gv.max_lead_context.mean()))
res = pd.DataFrame(rows).sort_values(["model", "d_acc"], ascending=[True, False])
res.to_csv(OUT / "variant_vs_baseline.csv", index=False)
pd.set_option("display.width", 250)
txt = res.to_string(index=False, float_format=lambda x: f"{x:.3f}")
txt += "\n\nstatus by condition:\n" + pd.crosstab(df.condition, df.status).to_string()
txt += f"\n\ntotal cost ${df.cost.sum():.2f}, runs {len(df)}"
(OUT / "analysis_exp2.txt").write_text(txt)
print(txt)
