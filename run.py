"""Run an experiment grid. Resumable: finished runs are skipped on restart.

  python run.py --config experiments/exp1_multiagent.json --dry-run      # plan + worst-case cost, no API calls
  python run.py --config experiments/exp1_multiagent.json --pilot --max-spend 20
  python run.py --config experiments/exp1_multiagent.json --max-spend 150

Every run is capped at its budget (one call may overshoot slightly), so worst-case spend = sum of budgets.
--max-spend stops scheduling new runs once spent + reserved budgets would exceed it.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import anthropic

from mas.agent import Run
from mas import tasks as _v1, tasks_v2 as _v2
from mas.tasks import grade

GENERATORS = {"v1": _v1.generate_task, "v2": _v2.generate_task}


def plan(cfg: dict, pilot: bool):
    p = {**cfg, **cfg.get("pilot", {})} if pilot else cfg
    runs = []
    off = p.get("seed_offset", 0)  # held-out tasks: start seeds at e.g. 1000
    for seed in range(off, off + p["tasks_per_size"]):  # seed-major: a spend cap cuts whole tasks, keeping cells balanced
        for size in p["sizes"]:
            for budget in p["budgets_usd"]:
                for cond in cfg["conditions"]:
                    runs.append(dict(run_id=f"{cond['name']}|{size}-{seed}|b{budget:.2f}", condition=cond["name"],
                                     lead=cond["lead"], worker=cond.get("worker"), size=size, seed=seed,
                                     budget=budget, harness=cond.get("harness", {}),
                                     effort_override=cond.get("effort", {})))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pilot", action="store_true", help="use the small 'pilot' grid from the config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-spend", type=float, default=None, help="hard USD cap for this invocation")
    ap.add_argument("--only", default=None, help="comma-separated condition names to run")
    ap.add_argument("--concurrency", type=int, default=None)
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text())
    out = Path("results") / (cfg["name"] + ("_pilot" if a.pilot else ""))
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.jsonl"
    done = set()
    if runs_path.exists():
        done = {json.loads(l)["run_id"] for l in runs_path.read_text().splitlines() if l.strip()}

    todo = [r for r in plan(cfg, a.pilot) if r["run_id"] not in done]
    if a.only:
        keep = set(a.only.split(","))
        todo = [r for r in todo if r["condition"] in keep]
    worst = sum(r["budget"] for r in todo)
    print(f"{len(done)} runs already done, {len(todo)} to run; worst-case spend ${worst:.2f}")
    if a.dry_run:
        for size in sorted({r["size"] for r in todo}):
            t = GENERATORS[cfg.get("task_version", "v1")](size, 0)
            print(f"  e.g. {t.task_id}: {len(t.files)} docs, ~{sum(map(len, t.files.values())) // 4:,} tokens")
        return
    if a.max_spend is None:
        sys.exit("Refusing to run without --max-spend (a USD cap).")

    client = anthropic.Anthropic(max_retries=6)
    lock = threading.Lock()
    spent, reserved = 0.0, 0.0

    def do(r):
        task = GENERATORS[cfg.get("task_version", "v1")](r["size"], r["seed"])
        run = Run(client, task, lead_model=r["lead"], worker_model=r["worker"],
                  effort={**cfg["effort"], **r["effort_override"]}, budget=r["budget"],
                  max_turns_lead=cfg["max_turns_lead"], max_turns_worker=cfg["max_turns_worker"],
                  harness=r["harness"])
        res = run.execute()
        res.update(r, task_version=cfg.get("task_version", "v1"), task_id=task.task_id, qtype=task.qtype,
                   gold=task.answer, naive=task.naive_answer, correct=grade(task, res["answer"]),
                   fell_for_uncorrected=(task.naive_answer != task.answer
                                         and grade(task, res["answer"], answer=task.naive_answer)))
        tname = r["run_id"].replace("|", "__").replace("+", "_").replace(":", "-")
        with gzip.open(out / "transcripts" / f"{tname}.json.gz", "wt") as f:
            json.dump(dict(run=r, question=task.question, transcript=run.transcript), f)
        return res

    pending, queue = {}, list(todo)
    conc = a.concurrency or cfg.get("concurrency", 4)
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        while queue or pending:
            while queue and len(pending) < conc:
                r = queue[0]
                if spent + reserved + r["budget"] > a.max_spend:
                    if pending:  # wait for running jobs to release their reservations
                        break
                    print(f"Spend cap reached (spent ${spent:.2f}); not starting more runs.")
                    queue.clear()
                    break
                queue.pop(0)
                reserved += r["budget"]
                pending[ex.submit(do, r)] = r
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in finished:
                r = pending.pop(f)
                reserved -= r["budget"]
                try:
                    res = f.result()
                except Exception as e:  # a bug, not an API failure: log and keep going
                    spent += r["budget"]  # unknown spend: count the full budget to stay safe
                    print(f"!! {r['run_id']} crashed: {e!r} (counted ${r['budget']:.2f} toward the cap)")
                    continue
                spent += res["cost"]
                with lock, runs_path.open("a") as fh:
                    fh.write(json.dumps(res) + "\n")
                print(f"{'OK ' if res['correct'] else 'BAD'} {r['run_id']:<40} {res['status']:<16} "
                      f"${res['cost']:.3f} deleg={res['n_delegations']} calls={res['n_calls']} "
                      f"[total ${spent:.2f}, {time.time() - t_start:.0f}s]")
    print(f"Done. This invocation spent ${spent:.2f}. Results: {runs_path}")


if __name__ == "__main__":
    main()
