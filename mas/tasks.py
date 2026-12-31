"""Procedurally generated multi-hop document tasks (deterministic from size + seed).

Each task is a small fictional company: people, projects, quarterly finance reports,
correction memos and planning notes full of forecasts (distractors). A question needs
facts from many documents, so it can be split across helpers or done by one agent.

Run `python -m mas.tasks --size large --seed 0` to inspect a task.
"""
from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass, field

FIRST = ["Amara", "Bastian", "Chiara", "Dmitri", "Esme", "Farid", "Greta", "Hiro", "Ines", "Jonas",
         "Kavya", "Lior", "Mateo", "Nadia", "Oskar", "Priya", "Quentin", "Rosa", "Sven", "Tamsin",
         "Umar", "Vera", "Wen", "Ximena", "Yusuf", "Zora", "Anton", "Bea", "Cyrus", "Dalia"]
LAST = ["Okafor", "Lindqvist", "Moreau", "Tanaka", "Silva", "Novak", "Haddad", "Brennan", "Kowalski",
        "Mensah", "Ferreira", "Ivanova", "Castell", "Nakamura", "Osei", "Petrov", "Quist", "Rahman",
        "Sato", "Varga", "Weber", "Yilmaz", "Zhou", "Achebe", "Borg"]
CITIES = ["Lisbon", "Berlin", "Austin", "Pune", "Osaka", "Toronto", "Nairobi", "Montreal"]
DEPTS = ["Platform", "Payments", "Growth", "Data", "Security", "Mobile"]
CODEWORDS = ["Falcon", "Juniper", "Quartz", "Harbor", "Ember", "Nimbus", "Cobalt", "Willow", "Atlas",
             "Saffron", "Orchid", "Granite", "Comet", "Delta", "Lumen", "Maple", "Raven", "Tundra",
             "Vertex", "Zephyr", "Beacon", "Cinder", "Fjord", "Glacier", "Heron", "Indigo", "Kestrel"]
TITLES = ["Engineering Manager", "Staff Engineer", "Product Lead", "Program Manager", "Principal Engineer",
          "Director of Engineering", "Senior Engineer"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
QTYPES = ["city_spend", "over_budget_count", "top_dept_quarter", "top_project_city"]

SIZES = {
    "small": dict(n_dept=2, n_proj=6, n_emp=10, n_cities=3, n_corrections=3, n_noise=3),
    "medium": dict(n_dept=4, n_proj=14, n_emp=22, n_cities=4, n_corrections=6, n_noise=6),
    "large": dict(n_dept=6, n_proj=40, n_emp=60, n_cities=5, n_corrections=18, n_noise=16),
}

FILLER = [
    "This document is maintained by the operations team and reviewed each quarter.",
    "Please direct questions about this page to the relevant department lead.",
    "Figures are reported in US dollars unless stated otherwise.",
    "The team continued to focus on reliability and customer-facing improvements.",
    "Hiring remained steady, with two open roles carried over from the previous period.",
    "Vendor contracts were renegotiated in line with the procurement policy.",
    "Cross-team dependencies were tracked in the weekly program review.",
    "No material incidents were reported during this period.",
    "The roadmap was adjusted slightly after the mid-year planning session.",
    "Travel spend is reported separately and is not included in project figures.",
    "Several internal tools were migrated to the shared platform this period.",
    "Stakeholders signed off on the revised milestones during the steering meeting.",
    "Documentation for this area is being consolidated into the central wiki.",
    "Contractor spend is included in the project totals where applicable.",
    "The finance team reconciles these numbers against the general ledger monthly.",
]


@dataclass
class Task:
    task_id: str
    size: str
    seed: int
    qtype: str
    question: str
    answer: str
    answer_type: str            # "number" or "text"
    naive_answer: str           # answer you get if corrections are ignored (diagnostic)
    files: dict[str, str] = field(repr=False)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _money(x: int) -> str:
    return f"${x:,}"


def _filler(rng: random.Random, lo=2, hi=5) -> str:
    return " ".join(rng.sample(FILLER, rng.randint(lo, hi)))


def _margin_ok(values: dict, rel=0.03) -> bool:
    top = sorted(values.values(), reverse=True)
    return len(top) >= 2 and top[0] > 0 and (top[0] - top[1]) / top[0] >= rel


def generate_task(size: str, seed: int, qtype: str | None = None) -> Task:
    qtype = qtype or QTYPES[seed % len(QTYPES)]
    for attempt in range(200):  # re-roll until the question has an unambiguous answer
        t = _try_generate(size, seed, qtype, attempt)
        if t is not None:
            return t
    raise RuntimeError(f"could not generate {size}/{seed}/{qtype}")


def _try_generate(size: str, seed: int, qtype: str, attempt: int) -> Task | None:
    cfg = SIZES[size]
    rng = random.Random(f"{size}|{seed}|{qtype}|{attempt}")
    depts = rng.sample(DEPTS, cfg["n_dept"])
    cities = rng.sample(CITIES, cfg["n_cities"])

    emps, names = [], set()
    while len(emps) < cfg["n_emp"]:
        n = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if n not in names:
            names.add(n)
            emps.append(dict(name=n, dept=rng.choice(depts), city=rng.choice(cities), title=rng.choice(TITLES)))

    projs, pnames = [], set()
    while len(pnames) < cfg["n_proj"]:
        pnames.add(f"{rng.choice(CODEWORDS)}-{rng.randrange(10, 99)}")
    for pname in sorted(pnames):
        lead = rng.choice(emps)
        spend = {}
        for q in QUARTERS:
            spend[q] = 0 if rng.random() < 0.15 else rng.randrange(12, 190) * 1000 + rng.randrange(0, 1000)
        total = sum(spend.values())
        budget = int(max(50_000, round(total * rng.uniform(0.7, 1.3), -3)))
        projs.append(dict(name=pname, lead=lead, dept=lead["dept"],
                          budget=budget, spend=spend, total=total))
    # avoid near-ties for the budget question
    if any(abs(p["total"] - p["budget"]) / p["budget"] < 0.02 for p in projs):
        return None

    # corrections: report shows a wrong figure, a memo gives the right one
    reported = {p["name"]: dict(p["spend"]) for p in projs}
    nonzero = [(p, q) for p in projs for q in QUARTERS if p["spend"][q] > 0]
    corrections = rng.sample(nonzero, min(cfg["n_corrections"], len(nonzero)))
    for p, q in corrections:
        wrong = round(p["spend"][q] * rng.choice([rng.uniform(0.6, 0.9), rng.uniform(1.1, 1.4)]))
        reported[p["name"]][q] = wrong

    # ---- question + answer (truth) + naive answer (ignoring corrections) ----
    def answer_from(sp):  # sp: name -> quarter -> spend
        tot = {p["name"]: sum(sp[p["name"]].values()) for p in projs}
        if qtype == "city_spend":
            return str(sum(tot[p["name"]] for p in projs if p["lead"]["city"] == city))
        if qtype == "over_budget_count":
            return str(sum(1 for p in projs if tot[p["name"]] > p["budget"]))
        if qtype == "top_dept_quarter":
            by = {d: sum(sp[p["name"]][quarter] for p in projs if p["dept"] == d) for d in depts}
            return max(by, key=by.get)
        if qtype == "top_project_city":
            best = max(projs, key=lambda p: tot[p["name"]])
            return best["lead"]["city"]

    city = quarter = None
    truth = {p["name"]: p["spend"] for p in projs}
    if qtype == "city_spend":
        counts = {c: sum(1 for p in projs if p["lead"]["city"] == c) for c in cities}
        options = [c for c, n in counts.items() if n >= 2]
        if not options:
            return None
        city = rng.choice(options)
        question = (f"What was the total actual 2026 spend (Q1 to Q4 combined, after applying any published "
                    f"corrections) across all projects whose project lead is based in {city}? "
                    f"Answer in whole US dollars.")
        atype = "usd"
    elif qtype == "over_budget_count":
        question = ("How many projects had a total actual 2026 spend (Q1 to Q4 combined, after applying any "
                    "published corrections) greater than their approved budget? Answer with a single number.")
        atype = "count"
    elif qtype == "top_dept_quarter":
        quarter = rng.choice(QUARTERS)
        by = {d: sum(p["spend"][quarter] for p in projs if p["dept"] == d) for d in depts}
        if not _margin_ok(by):
            return None
        question = (f"Which department had the highest total actual project spend in 2026 {quarter}, after "
                    f"applying any published corrections? Answer with the department name.")
        atype = "text"
    else:
        if not _margin_ok({p["name"]: p["total"] for p in projs}):
            return None
        question = ("Which project had the highest total actual 2026 spend (Q1 to Q4 combined, after applying "
                    "any published corrections), and in which city is its project lead based? "
                    "Answer with the city name.")
        atype = "text"
    answer = answer_from(truth)
    naive = answer_from(reported)

    # ---------------- documents ----------------
    files: dict[str, str] = {}
    for e in emps:
        files[f"people/{_slug(e['name'])}.md"] = (
            f"# {e['name']}\n\nTitle: {e['title']}\nDepartment: {e['dept']}\nOffice: {e['city']}\n\n"
            f"{e['name'].split()[0]} joined the {e['dept']} department and works from the {e['city']} office. "
            f"{_filler(rng, 1, 3)}\n")
    for p in projs:
        files[f"projects/{_slug(p['name'])}.md"] = (
            f"# Project {p['name']}\n\nOwning department: {p['dept']}\nProject lead: {p['lead']['name']}\n"
            f"Approved 2026 budget: {_money(p['budget'])}\n\n{_filler(rng)}\n")
    for d in depts:
        dprojs = [p for p in projs if p["dept"] == d]
        for qi, q in enumerate(QUARTERS):
            lines = [f"# 2026 {q} finance report: {d}", "", _filler(rng), "",
                     "| Project | Actual spend (USD) | Status |", "|---|---|---|"]
            for p in dprojs:
                v = reported[p["name"]][q]
                lines.append(f"| {p['name']} | {_money(v) if v else '—'} | "
                             f"{'not started' if not v else rng.choice(['on track', 'at risk', 'on track', 'complete'])} |")
            if not dprojs:
                lines.append("| (no active projects) | — | — |")
            lines += ["", "## Outlook (forecast, not actuals)"]
            for p in rng.sample(dprojs, min(3, len(dprojs))):
                lines.append(f"- {p['name']}: next-quarter forecast {_money(rng.randrange(20, 200) * 1000)}")
            lines += ["", _filler(rng, 1, 2)]
            files[f"finance/2026-{q}-{_slug(d)}.md"] = "\n".join(lines) + "\n"

    memos = []
    for p, q in corrections:
        memos.append(f"# Correction notice\n\nIn the 2026 {q} finance report for {p['dept']}, the actual spend for "
                     f"project {p['name']} was misreported as {_money(reported[p['name']][q])}. The correct figure "
                     f"is {_money(p['spend'][q])}. All totals should use the corrected figure.\n\n{_filler(rng, 1, 2)}\n")
    for _ in range(cfg["n_noise"] // 2):
        memos.append(f"# Office update\n\n{_filler(rng, 3, 6)}\n")
    rng.shuffle(memos)
    for i, m in enumerate(memos):
        files[f"memos/memo-{i + 1:03d}.md"] = m
    for i in range(cfg["n_noise"]):
        ps = rng.sample(projs, min(3, len(projs)))
        body = "\n".join(f"- {p['name']}: draft estimate for {rng.choice(QUARTERS)} was {_money(rng.randrange(15, 220) * 1000)} "
                         f"(planning figure, superseded by finance reports)" for p in ps)
        files[f"notes/planning-{i + 1:02d}.md"] = f"# Planning notes (draft)\n\n{body}\n\n{_filler(rng, 1, 3)}\n"

    return Task(task_id=f"{size}-{seed}", size=size, seed=seed, qtype=qtype, question=question,
                answer=answer, answer_type=atype, naive_answer=naive, files=dict(sorted(files.items())))


# ---------------- tools over the virtual file system ----------------
def tool_list_files(task: Task, directory: str = "") -> str:
    d = directory.strip().strip("/")
    names = [n for n in task.files if not d or n.startswith(d + "/")]
    return "\n".join(names) if names else f"No files under '{directory}'. Top-level folders: " + \
        ", ".join(sorted({n.split('/')[0] for n in task.files}))


def tool_read_file(task: Task, path: str) -> tuple[str, bool]:
    p = path.strip().lstrip("/")
    if p in task.files:
        return task.files[p], False
    return f"Error: file '{path}' not found. Use list_files to see available paths.", True


def tool_search(task: Task, query: str, max_hits: int = 40) -> str:
    q = query.strip().lower()
    if not q:
        return "Error: empty query."
    hits = []
    for name, text in task.files.items():
        for i, line in enumerate(text.splitlines(), 1):
            if q in line.lower():
                hits.append(f"{name}:{i}: {line.strip()}")
    if not hits:
        return "No matches."
    more = f"\n... {len(hits) - max_hits} more matches not shown; refine the query." if len(hits) > max_hits else ""
    return "\n".join(hits[:max_hits]) + more


# ---------------- grading ----------------
def _num(s: str):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "")) if len(m) == 1 else float(max(m, key=len).replace(",", ""))
    except ValueError:
        return None


def grade(task: Task, given: str | None, answer: str | None = None) -> bool:
    """answer_type: 'usd' (tolerance: max($1, 0.05%)), 'count' (exact), 'text' (name must appear, no rival names)."""
    gold = task.answer if answer is None else answer
    if not isinstance(given, str):  # None / NaN = no answer
        return False
    atype = task.answer_type
    if atype in ("usd", "count", "number"):
        v = _num(given)
        if v is None:
            return False
        if atype == "count":
            return v == float(gold)
        return abs(v - float(gold)) <= max(1.0, 0.0005 * abs(float(gold)))
    g = given.strip().lower()
    return gold.lower() in g and not any(
        o.lower() in g for o in (CITIES + DEPTS) if o.lower() != gold.lower())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="small", choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="print every document")
    a = ap.parse_args()
    t = generate_task(a.size, a.seed)
    chars = sum(len(v) for v in t.files.values())
    print(f"{t.task_id} [{t.qtype}] files={len(t.files)} chars={chars:,} (~{chars // 4:,} tokens)")
    print("Q:", t.question)
    print("A:", t.answer, "| naive (ignoring corrections):", t.naive_answer)
    if a.show:
        for k, v in t.files.items():
            print(f"\n===== {k} =====\n{v}")
