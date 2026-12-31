"""Experiment 3b: v3 without pacing vs v3 and baseline (from exp3), paired on completed tasks.
Infrastructure errors (api_error_*) are excluded as missing, not counted as wrong."""
import json
import pandas as pd
from analyze import mcnemar_exact
from mas import tasks_v2
from mas.tasks import grade

rows = [json.loads(l) for f in ["results/exp3_failure_driven_harness/runs.jsonl", "results/exp3b_no_pacing/runs.jsonl"]
        for l in open(f)]
df = pd.DataFrame(rows)
df = df[df.condition.str.match("(opus|sonnet):") & ~df.status.str.startswith("api_error")]
cache = {}
def T(r):
    k = (r["size"], int(r["seed"]))
    if k not in cache: cache[k] = tasks_v2.generate_task(*k)
    return cache[k]
df["correct"] = df.apply(lambda r: grade(T(r), r["answer"]), axis=1)
df["used"] = df.cost / df.budget
df["key"] = df["size"] + "-" + df.seed.astype(str) + "-" + df.budget.astype(str)
keys = set.intersection(*[set(g.key) for _, g in df.groupby("condition")])
df = df[df.key.isin(keys)]
lines = [f"paired on {len(keys)} task x budget cells completed by every condition"]
s = df.groupby(["condition", "budget"]).agg(n=("correct", "size"), acc=("correct", "mean"), budget_used=("used", "mean"),
                                            docs_opened=("n_opened", "mean"), out_of_budget=("status", lambda x: (x == "budget_exhausted").sum()))
lines.append(s.round(3).to_string())
lines.append(df.groupby("condition").agg(n=("correct", "size"), acc=("correct", "mean"), docs_opened=("n_opened", "mean")).round(3).to_string())
out = []
for m in ["opus", "sonnet"]:
    for scope, mask in [("all", df.budget > 0), ("b0.30", df.budget == 0.3), ("b0.75", df.budget == 0.75)]:
        for a, b in [("baseline", "v3"), ("baseline", "v3-nopace"), ("v3", "v3-nopace")]:
            A = df[mask & (df.condition == f"{m}:{a}")].set_index("key").correct.sort_index()
            B = df[mask & (df.condition == f"{m}:{b}")].set_index("key").correct.sort_index()
            aw, bw = int((A & ~B).sum()), int((~A & B).sum())
            out.append(dict(model=m, scope=scope, a=a, b=b, n=len(A), acc_a=A.mean(), acc_b=B.mean(), a_only=aw, b_only=bw,
                            p=mcnemar_exact(aw, bw)))
o = pd.DataFrame(out); o.to_csv("results/exp3b_no_pacing/nopace_comparisons.csv", index=False)
lines.append(o.round(4).to_string(index=False))
txt = "\n\n".join(lines); open("results/exp3b_no_pacing/analysis_exp3b.txt", "w").write(txt); print(txt)
