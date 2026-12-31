"""Harder tasks (v2). Same tools and grading as v1, but facts change during the year:

- monthly finance reports (12 per department, so ~3x more files than v1)
- some departments report in EUR; a policy memo gives the fixed EUR->USD rate
- correction memos, some later corrected again by a newer memo ("superseded")
- project lead handovers and staff relocations announced in memos
  (people/ and projects/ files only show the January 2026 state)

Questions ask for year-end state (lead and office as of 31 December 2026) and USD totals.
`naive_answer` ignores corrections, handovers and relocations (it still applies the EUR rate).

  python -m mas.tasks_v2 --size hard-large --seed 0
"""
from __future__ import annotations

import argparse
import random

from .tasks import (CITIES, CODEWORDS, DEPTS, FIRST, LAST, TITLES, Task, _filler, _margin_ok, _money,
                    _slug)

RATE = 1.08  # USD per EUR
QTYPES_V2 = ["city_spend", "over_budget_count", "top_lead", "top_project_city"]
MONTHS = list(range(1, 13))
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]

SIZES = {
    "hard-medium": dict(n_dept=4, n_proj=24, n_emp=36, n_cities=5, n_corr=10, n_super=3, n_handover=5,
                        n_reloc=5, n_eur=1, n_noise=10, filler=(3, 6)),
    "hard-large": dict(n_dept=6, n_proj=48, n_emp=70, n_cities=6, n_corr=20, n_super=6, n_handover=10,
                       n_reloc=10, n_eur=2, n_noise=20, filler=(4, 8)),
    "hard-xl": dict(n_dept=6, n_proj=80, n_emp=110, n_cities=7, n_corr=36, n_super=12, n_handover=20,
                    n_reloc=20, n_eur=3, n_noise=30, filler=(5, 9)),
}


def _eur(x: int) -> str:
    return f"€{x:,}"


def generate_task(size: str, seed: int, qtype: str | None = None) -> Task:
    qtype = qtype or QTYPES_V2[seed % len(QTYPES_V2)]
    for attempt in range(30000):  # raising the cap never changes a task that already generated
        t = _try(size, seed, qtype, attempt)
        if t is not None:
            return t
    raise RuntimeError(f"could not generate {size}/{seed}/{qtype}")


def _try(size, seed, qtype, attempt):
    cfg = SIZES[size]
    rng = random.Random(f"v2|{size}|{seed}|{qtype}|{attempt}")
    flo, fhi = cfg["filler"]
    depts = rng.sample(DEPTS, cfg["n_dept"])
    eur_depts = set(rng.sample(depts, cfg["n_eur"]))
    cities = rng.sample(CITIES, cfg["n_cities"])

    emps, seen = [], set()
    while len(emps) < cfg["n_emp"]:
        n = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if n not in seen:
            seen.add(n)
            c = rng.choice(cities)
            emps.append(dict(name=n, dept=rng.choice(depts), city0=c, city=c, reloc=None,
                             title=rng.choice(TITLES)))
    # relocations (effective first day of month 3..12)
    for e in rng.sample(emps, cfg["n_reloc"]):
        e["city"] = rng.choice([c for c in cities if c != e["city0"]])
        e["reloc"] = rng.randint(3, 12)

    pnames = set()
    while len(pnames) < cfg["n_proj"]:
        pnames.add(f"{rng.choice(CODEWORDS)}-{rng.randrange(10, 99)}")
    projs = []
    for pn in sorted(pnames):
        lead0 = rng.choice(emps)
        start = 1 if rng.random() < 0.7 else rng.randint(2, 6)
        native = {m: (0 if m < start else rng.randrange(4, 65) * 1000 + rng.randrange(0, 1000)) for m in MONTHS}
        projs.append(dict(name=pn, dept=lead0["dept"], lead0=lead0, lead=lead0, handover=None, native=native))
    for p in rng.sample(projs, cfg["n_handover"]):
        p["lead"] = rng.choice([e for e in emps if e is not p["lead0"]])
        p["handover"] = rng.randint(3, 12)

    def usd(p, m, sp):
        v = sp[p["name"]][m]
        return v * RATE if p["dept"] in eur_depts else float(v)

    truth = {p["name"]: dict(p["native"]) for p in projs}
    for p in projs:
        total = sum(usd(p, m, truth) for m in MONTHS)
        p["budget"] = int(max(50_000, round(total * rng.uniform(0.75, 1.25), -3)))
        if abs(total - p["budget"]) / p["budget"] < 0.02:
            return None

    # corrections (some superseded by a later memo)
    reported = {p["name"]: dict(p["native"]) for p in projs}
    cells = [(p, m) for p in projs for m in MONTHS if p["native"][m] > 0]
    corr = rng.sample(cells, cfg["n_corr"])
    memos = []  # dicts with 'day' (day of year) for ordering, and a render(numbers) function
    for i, (p, m) in enumerate(corr):
        true = p["native"][m]
        wrong = round(true * rng.choice([rng.uniform(0.55, 0.85), rng.uniform(1.15, 1.45)]))
        reported[p["name"]][m] = wrong
        fmt = _eur if p["dept"] in eur_depts else _money
        day1 = min(355, m * 30 + rng.randint(5, 25))
        if i < cfg["n_super"]:  # first notice is itself wrong, fixed by a later notice
            mid = round(true * rng.choice([rng.uniform(0.7, 0.9), rng.uniform(1.1, 1.3)]))
            key = f"c{i}"
            memos.append(dict(key=key, day=day1, text=lambda nums, p=p, m=m, wrong=wrong, mid=mid, fmt=fmt: (
                f"# Correction notice\n\nIn the 2026-{m:02d} finance report for {p['dept']}, the actual spend for "
                f"project {p['name']} was misreported as {fmt(wrong)}. The correct figure is {fmt(mid)}.")))
            memos.append(dict(key=f"s{i}", day=min(364, day1 + rng.randint(10, 60)),
                              text=lambda nums, p=p, m=m, mid=mid, true=true, fmt=fmt, key=key: (
                f"# Further correction\n\nThis notice supersedes {nums[key]}. The figure given there for project "
                f"{p['name']} in the 2026-{m:02d} {p['dept']} report ({fmt(mid)}) was also wrong. The correct "
                f"actual spend is {fmt(true)}.")))
        else:
            memos.append(dict(key=f"c{i}", day=day1, text=lambda nums, p=p, m=m, wrong=wrong, true=true, fmt=fmt: (
                f"# Correction notice\n\nIn the 2026-{m:02d} finance report for {p['dept']}, the actual spend for "
                f"project {p['name']} was misreported as {fmt(wrong)}. The correct figure is {fmt(true)}.")))
    for p in projs:
        if p["handover"]:
            h = p["handover"]
            memos.append(dict(key=f"h{p['name']}", day=(h - 1) * 30 - rng.randint(1, 20), text=lambda nums, p=p, h=h: (
                f"# Leadership change\n\nEffective 1 {MONTH_NAMES[h - 1]} 2026, {p['lead']['name']} takes over as "
                f"project lead of {p['name']} from {p['lead0']['name']}.")))
    for e in emps:
        if e["reloc"]:
            r = e["reloc"]
            memos.append(dict(key=f"r{e['name']}", day=(r - 1) * 30 - rng.randint(1, 20), text=lambda nums, e=e, r=r: (
                f"# Office move\n\n{e['name']} relocates from the {e['city0']} office to the {e['city']} office, "
                f"effective 1 {MONTH_NAMES[r - 1]} 2026.")))
    memos.append(dict(key="rate", day=rng.randint(3, 20), text=lambda nums: (
        f"# Finance policy: currency\n\nSome departments report in euros. For all 2026 reporting and totals, "
        f"convert EUR to USD at the fixed planning rate of 1 EUR = {RATE:.2f} USD.")))
    for j in range(cfg["n_noise"] // 2):
        memos.append(dict(key=f"n{j}", day=rng.randint(1, 360), text=lambda nums: f"# Office update\n\n{_filler(rng, 3, 6)}"))
    memos.sort(key=lambda d: (d["day"], d["key"]))
    nums = {d["key"]: f"memo-{i + 1:03d}" for i, d in enumerate(memos)}

    # ---------------- question ----------------
    def totals(sp):
        return {p["name"]: sum(usd(p, m, sp) for m in MONTHS) for p in projs}

    def answer(sp, year_end: bool):
        tot = totals(sp)
        lead = (lambda p: p["lead"]) if year_end else (lambda p: p["lead0"])
        city_of = (lambda e: e["city"]) if year_end else (lambda e: e["city0"])
        if qtype == "city_spend":
            return str(round(sum(tot[p["name"]] for p in projs if city_of(lead(p)) == city)))
        if qtype == "over_budget_count":
            return str(sum(1 for p in projs if tot[p["name"]] > p["budget"]))
        if qtype == "top_lead":
            by = {}
            for p in projs:
                by[lead(p)["name"]] = by.get(lead(p)["name"], 0) + tot[p["name"]]
            return max(by, key=by.get)
        best = max(projs, key=lambda p: tot[p["name"]])
        return city_of(lead(best))

    city = None
    tot_true = totals(truth)
    if qtype == "city_spend":
        opts = [c for c in cities if sum(1 for p in projs if p["lead"]["city"] == c) >= 3]
        if not opts:
            return None
        city = rng.choice(opts)
        question = (f"What was the total actual 2026 spend in US dollars (all twelve months, after applying every "
                    f"published correction and the company's currency policy) across all projects whose project "
                    f"lead as of 31 December 2026 was based in the {city} office as of 31 December 2026? "
                    f"Answer in whole US dollars.")
        atype = "usd"
    elif qtype == "over_budget_count":
        question = ("How many projects had a total actual 2026 spend in US dollars (all twelve months, after "
                    "applying every published correction and the company's currency policy) greater than their "
                    "approved 2026 budget? Answer with a single number.")
        atype = "count"
    elif qtype == "top_lead":
        by = {}
        for p in projs:
            by[p["lead"]["name"]] = by.get(p["lead"]["name"], 0) + tot_true[p["name"]]
        if not _margin_ok(by):
            return None
        question = ("Considering each project's lead as of 31 December 2026, which person leads the projects with "
                    "the largest combined total actual 2026 spend in US dollars (all twelve months, after applying "
                    "every published correction and the company's currency policy)? Answer with the person's "
                    "full name.")
        atype = "text"
    else:
        if not _margin_ok(tot_true):
            return None
        question = ("Find the project with the highest total actual 2026 spend in US dollars (all twelve months, "
                    "after applying every published correction and the company's currency policy). In which "
                    "office was its project lead as of 31 December 2026 based, as of 31 December 2026? "
                    "Answer with the city name.")
        atype = "text"
    gold = answer(truth, True)
    naive = answer(reported, False)
    if gold == naive:  # every v2 task must punish ignoring the memos
        return None

    # ---------------- documents ----------------
    files = {}
    for e in emps:
        files[f"people/{_slug(e['name'])}.md"] = (
            f"# {e['name']}\n\nTitle: {e['title']}\nDepartment: {e['dept']}\nOffice (as of January 2026): "
            f"{e['city0']}\n\n{e['name'].split()[0]} works in the {e['dept']} department. {_filler(rng, flo, fhi)}\n")
    for p in projs:
        files[f"projects/{_slug(p['name'])}.md"] = (
            f"# Project {p['name']}\n\nOwning department: {p['dept']}\nProject lead (as of January 2026): "
            f"{p['lead0']['name']}\nApproved 2026 budget (USD): {_money(p['budget'])}\n\n{_filler(rng, flo, fhi)}\n")
    for d in depts:
        eur = d in eur_depts
        fmt = _eur if eur else _money
        dp = [p for p in projs if p["dept"] == d]
        for m in MONTHS:
            L = [f"# 2026-{m:02d} monthly finance report: {d}", ""]
            if eur:
                L += ["All figures in this report are in euros (EUR).", ""]
            L += [_filler(rng, flo, fhi), "", f"| Project | Actual spend ({'EUR' if eur else 'USD'}) | Status |",
                  "|---|---|---|"]
            for p in dp:
                v = reported[p["name"]][m]
                L.append(f"| {p['name']} | {fmt(v) if v else '—'} | "
                         f"{'not started' if not v else rng.choice(['on track', 'on track', 'at risk', 'delayed'])} |")
            L += ["", "## Outlook (forecast, not actuals)"]
            for p in rng.sample(dp, min(3, len(dp))):
                L.append(f"- {p['name']}: next-month forecast {fmt(rng.randrange(5, 70) * 1000)}")
            L += ["", _filler(rng, 1, 3)]
            files[f"finance/2026-{m:02d}-{_slug(d)}.md"] = "\n".join(L) + "\n"
    for d in memos:
        mo, dd = min(12, d["day"] // 30 + 1), min(28, d["day"] % 30 + 1)
        files[f"memos/{nums[d['key']]}.md"] = (f"{d['text'](nums)}\n\nDate: 2026-{mo:02d}-{dd:02d}\n\n"
                                               f"{_filler(rng, 1, 3)}\n")
    for i in range(cfg["n_noise"]):
        ps = rng.sample(projs, 3)
        body = "\n".join(f"- {p['name']}: draft estimate for 2026-{rng.choice(MONTHS):02d} was "
                         f"{_money(rng.randrange(5, 80) * 1000)} (planning figure, superseded by finance reports)"
                         for p in ps)
        files[f"notes/planning-{i + 1:02d}.md"] = f"# Planning notes (draft)\n\n{body}\n\n{_filler(rng, flo, fhi)}\n"

    return Task(task_id=f"{size}-{seed}", size=size, seed=seed, qtype=qtype, question=question, answer=gold,
                answer_type=atype, naive_answer=naive, files=dict(sorted(files.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="hard-medium", choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    t = generate_task(a.size, a.seed)
    ch = sum(map(len, t.files.values()))
    print(f"{t.task_id} [{t.qtype}] files={len(t.files)} chars={ch:,} (~{ch // 4:,} tokens)")
    print("Q:", t.question)
    print("A:", t.answer, "| naive:", t.naive_answer)
    if a.show:
        for k, v in t.files.items():
            print(f"\n===== {k} =====\n{v}")
