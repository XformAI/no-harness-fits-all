"""Experiment 3: failure-driven harness (v3) vs baseline, paired by task, on held-out seeds."""
import json
from pathlib import Path
import pandas as pd
from analyze import wilson, mcnemar_exact
from mas import tasks_v2
from mas.tasks import grade

OUT = Path("results/exp3_failure_driven_harness")
df = pd.DataFrame([json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines() if l.strip()])
cache = {}
def task(r):
    k = (r["size"], int(r["seed"]))
    if k not in cache:
        cache[k] = tasks_v2.generate_task(*k)
    return cache[k]
df["correct"] = df.apply(lambda r: grade(task(r), r["answer"]), axis=1)
df["first_correct"] = df.apply(lambda r: grade(task(r), r["first_answer"]) if isinstance(r.get("first_answer"), str) else None, axis=1)
df["setup"] = df.condition
df["key"] = df["size"] + "-" + df["seed"].astype(str) + "-" + df["budget"].astype(str)
lines = []
def p(s=""):
    lines.append(str(s))

# 1. per setup x budget x size
g = df.groupby(["setup", "budget", "size"]).agg(acc=("correct", "mean"), n=("correct", "size"), cost=("cost", "mean"),
                                                opened=("n_opened", "mean"), facts=("n_facts", "mean"),
                                                calls=("n_calls", "mean"))
p("== accuracy by setup / budget / size =="); p(g.round(3).to_string()); p()
tot = df.groupby("setup").apply(lambda x: pd.Series(dict(n=len(x), acc=x.correct.mean(), cost=x.cost.mean(),
       cost_per_solve=x.cost.sum() / max(x.correct.sum(), 1), opened=x.n_opened.mean(), facts=x.n_facts.mean(),
       submitted=(x.status == "submitted").mean())))
p("== overall =="); p(tot.round(3).to_string()); p()

# 2. paired v3 vs baseline per model, overall + per budget
rows = []
for m in ["opus", "sonnet", "haiku"]:
    for scope, mask in [("all", df.budget > 0), ("b0.30", df.budget == 0.3), ("b0.75", df.budget == 0.75),
                        ("hard-large", df["size"] == "hard-large"), ("hard-xl", df["size"] == "hard-xl")]:
        b = df[mask & (df.setup == f"{m}:baseline")].set_index("key").correct
        v = df[mask & (df.setup == f"{m}:v3")].set_index("key").correct
        c = b.index.intersection(v.index)
        bw, vw = int((b[c] & ~v[c]).sum()), int((~b[c] & v[c]).sum())
        rows.append(dict(model=m, scope=scope, n=len(c), base=b[c].mean(), v3=v[c].mean(), v3_wins=vw, base_wins=bw,
                         p=mcnemar_exact(bw, vw)))
pv = pd.DataFrame(rows); pv.to_csv(OUT / "v3_vs_baseline.csv", index=False)
p("== v3 vs baseline (paired) =="); p(pv.round(4).to_string(index=False)); p()

# 3. v3 single vs team winner
team = df[df.setup == "team-opus+haiku:baseline"].set_index("key").correct
for m in ["opus", "sonnet", "haiku"]:
    for var in ["baseline", "v3"]:
        v = df[df.setup == f"{m}:{var}"].set_index("key").correct
        c = team.index.intersection(v.index)
        tw, vw = int((team[c] & ~v[c]).sum()), int((~team[c] & v[c]).sum())
        p(f"{m}:{var} vs team: single {v[c].mean():.3f} team {team[c].mean():.3f} single-only {vw} team-only {tw} p={mcnemar_exact(tw, vw):.4f}")
p()

# 4. submit check effect
v3 = df[df.setup.str.endswith(":v3")]
p("== submit check: first answer vs final (v3 runs that submitted twice) ==")
fa = v3[v3.first_correct.notna()]
for m, x in fa.groupby("setup"):
    p(f"{m}: n={len(x)} first correct {x.first_correct.astype(bool).sum()} final correct {x.correct.sum()} "
      f"fixed(wrong->right) {(~x.first_correct.astype(bool) & x.correct).sum()} broke(right->wrong) {(x.first_correct.astype(bool) & ~x.correct).sum()}")
p(); p("status:"); p(pd.crosstab(df.setup, df.status).to_string())
p(f"\ntotal ${df.cost.sum():.2f}, runs {len(df)}")
txt = "\n".join(lines); (OUT / "analysis_exp3.txt").write_text(txt); print(txt)
