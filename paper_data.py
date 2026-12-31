"""Shared loader for the paper figures: every graded run of experiments 1-3b, with documents opened
counted from transcripts (unique paths read by the lead and all helpers)."""
import gzip
import json
from functools import lru_cache
from pathlib import Path
import pandas as pd
from mas import tasks_v2
from mas.tasks import grade

EXPS = {"results/exp1_multiagent_v2": "Exp 1", "results/exp2_harness": "Exp 2",
        "results/exp3_failure_driven_harness": "Exp 3", "results/exp3b_no_pacing": "Exp 3b"}


@lru_cache(maxsize=None)
def task(size, seed):
    return tasks_v2.generate_task(size, seed)


def tpath(src, run_id):
    return Path(src) / "transcripts" / (run_id.replace("|", "__").replace("+", "_").replace(":", "-") + ".json.gz")


def opened_and_steps(src, run_id):
    t = json.load(gzip.open(tpath(src, run_id)))
    seen, steps = set(), []
    for s in t["transcript"]:
        for b in s["response"]["content"]:
            if b["type"] == "tool_use":
                i = b["input"]
                if b["name"] == "read_file":
                    seen.add(i.get("path"))
                elif b["name"] == "read_files":
                    seen.update(i.get("paths") or [])
        if s["role"] == "lead":
            steps.append(dict(turn=s["turn"], cost=s["cost"], opened=len(seen),
                              tools=[b["name"] for b in s["response"]["content"] if b["type"] == "tool_use"]))
    seen.discard(None)
    return len(seen), steps


def load(with_steps=False):
    rows = []
    for src, exp in EXPS.items():
        for l in open(Path(src) / "runs.jsonl"):
            r = json.loads(l)
            if r["status"].startswith("api_error"):
                continue
            r["exp"], r["src"] = exp, src
            t = task(r["size"], int(r["seed"]))
            r["correct"] = grade(t, r["answer"])
            r["shortcut"] = grade(t, r["answer"], answer=t.naive_answer)
            r["n_docs"] = len(t.files)
            r["opened"], st = opened_and_steps(src, r["run_id"])
            if with_steps:
                r["steps"] = st
            r.pop("calls", None)
            rows.append(r)
    return pd.DataFrame(rows)
