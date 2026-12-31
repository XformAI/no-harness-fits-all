"""Agent loops for the single-agent and lead+helpers conditions.

All conditions share one dollar budget per run (the Ledger). Helpers draw from the same
budget as the lead, so every condition gets exactly the same amount of money.
"""
from __future__ import annotations

import ast
import operator
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic

from .pricing import call_cost
from .tasks import Task, tool_list_files, tool_read_file, tool_search

MAX_TOKENS = 16000

# ---------------- prompts ----------------
_COMMON = (
    "You have read-only access to a company's internal document store (a virtual file system with folders "
    "such as people/, projects/, finance/, memos/ and notes/). Use only these documents. Documents may contain "
    "forecasts, draft planning figures and later correction notices: use actual figures and apply every "
    "published correction.")

SINGLE_SYSTEM = (
    "You are an analyst. " + _COMMON + "\n\nWhen you are confident, call submit_answer with only the final answer "
    "(a number in whole US dollars, a count, or a name). You have a fixed dollar budget for this task and the "
    "amount used is reported after each tool call. If the budget runs out before you submit, the task fails.")

LEAD_SYSTEM = (
    SINGLE_SYSTEM + "\n\nYou can also hand subtasks to helper agents with the delegate tool. Each helper runs on "
    "{worker_model}, has the same read-only tools, starts with no knowledge of this conversation, and returns a "
    "written report. Several delegate calls made in the same turn run in parallel. Helper usage is charged to "
    "your budget. Delegate when you judge it helps; you can also read documents yourself.")

WORKER_SYSTEM = (
    "You are a helper agent. " + _COMMON + "\n\nComplete the subtask you are given using the tools, then reply "
    "with a concise report: exact figures, the file each came from, and any corrections you applied. You share a "
    "dollar budget with the agent that sent you; the amount used is reported after each tool call.")

# ---------------- tool schemas ----------------
def _tool(name, desc, props, required):
    return {"name": name, "description": desc, "strict": True,
            "input_schema": {"type": "object", "properties": props, "required": required,
                             "additionalProperties": False}}


READ_TOOLS = [
    _tool("list_files", "List document paths. Optionally restrict to a folder such as 'finance'.",
          {"directory": {"type": "string", "description": "Folder name, or empty string for all files."}},
          ["directory"]),
    _tool("read_file", "Read the full text of one document by its path, e.g. 'projects/falcon-12.md'.",
          {"path": {"type": "string"}}, ["path"]),
    _tool("search", "Case-insensitive substring search across all documents. Returns matching lines as "
                    "path:line: text (at most 40).",
          {"query": {"type": "string"}}, ["query"]),
]
# ---- harness variants (experiment 2). Defaults reproduce experiment 1 exactly. ----
HARNESS_DEFAULTS = dict(search=True, read_mode="full", context="keep", show_budget=True, parallel=True,
                        self_check=False,
                        # experiment 3 (failure-driven harness); all off by default
                        coverage=False, ledger=False, budget_style="standard", submit_check=False)
PAGE_LINES = 50
PAGED_READ = _tool("read_file", f"Read one page ({PAGE_LINES} lines) of a document. Pages start at 1; the reply "
                                "says how many pages the document has.",
                   {"path": {"type": "string"}, "page": {"type": "integer"}}, ["path", "page"])
BATCH_READ = _tool("read_files", "Read the full text of several documents in one call.",
                   {"paths": {"type": "array", "items": {"type": "string"}}}, ["paths"])
NOTE_TOOLS = [
    _tool("write_note", "Save a note (facts, figures, progress) to your private notepad. Notes are never "
                        "removed from your context.", {"text": {"type": "string"}}, ["text"]),
    _tool("read_notes", "Read every note you have saved so far.", {}, []),
]
BUDGET_SENTENCE = (" You have a fixed dollar budget for this task and the amount used is reported after each tool "
                   "call. If the budget runs out before you submit, the task fails.")
SELF_CHECK = ("\n\nBefore you submit, verify your answer: re-check that you applied every correction notice "
              "(including later notices that supersede earlier ones), every leadership change and office move, "
              "and the currency policy.")
NOTES_HINT = ("\n\nOld tool results may be removed from your context automatically to save space. Use "
              "write_note to keep any facts and figures you will need later.")
CONTEXT_EDIT = {"edits": [{"type": "clear_tool_uses_20250919",
                           "trigger": {"type": "input_tokens", "value": 20000},
                           "keep": {"type": "tool_uses", "value": 4},
                           "clear_at_least": {"type": "input_tokens", "value": 5000},
                           "exclude_tools": ["write_note", "read_notes", "submit_answer", "record_fact",
                                             "list_facts", "calculate"]}]}

# ---- experiment 3 components ----
LEDGER_TOOLS = [
    _tool("record_fact", "Save one fact to your fact ledger, e.g. label 'Falcon-12 2026-03 spend EUR', value 21562, "
                         "source 'finance/2026-03-mobile.md (corrected by memo-006)'. Re-recording a label replaces it.",
          {"label": {"type": "string"}, "value": {"type": "number"}, "source": {"type": "string"}},
          ["label", "value", "source"]),
    _tool("list_facts", "List saved facts whose label contains the filter text (empty string for all), with a "
                        "total of their values.", {"filter": {"type": "string"}}, ["filter"]),
    _tool("calculate", "Evaluate an arithmetic expression exactly, e.g. '(21562 + 30000) * 1.08'. Supports + - * / "
                       "and parentheses.", {"expression": {"type": "string"}}, ["expression"]),
]
LEDGER_HINT = ("\n\nKeep every figure you will need in the fact ledger (record_fact), one fact per project and "
               "month, already corrected. Use list_facts and calculate for totals and conversions instead of "
               "mental arithmetic.")
COVERAGE_HINT = ("\n\nAfter each tool call you will see how many documents in each folder you have opened. "
                 "Search snippets can miss corrections and changes; open the documents your answer depends on.")
SUBMIT_CHECK_MSG = ("Not accepted yet. Before your answer is accepted, write out in your reply (not in the answer "
                    "field): (1) every correction notice you applied, including later notices that supersede earlier "
                    "ones; (2) every leadership change and office move that affects the answer; (3) any currency "
                    "conversion. If anything is missing, fix your answer. Then call submit_answer again with only the "
                    "final answer (a bare number or name, no explanation); the next submission is final.")

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_calc(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers, + - * / and parentheses are allowed")
    if len(expr) > 4000:
        raise ValueError("expression too long")
    return ev(ast.parse(expr.replace(",", ""), mode="eval"))


def read_tools(h: dict) -> list:
    tools = [READ_TOOLS[0]]
    tools.append({"full": READ_TOOLS[1], "paged": PAGED_READ, "batch": BATCH_READ}[h["read_mode"]])
    if h["search"]:
        tools.append(READ_TOOLS[2])
    if h["context"] == "clear_notes":
        tools += NOTE_TOOLS
    if h["ledger"]:
        tools += LEDGER_TOOLS
    return tools


SUBMIT_TOOL = _tool("submit_answer", "Submit the final answer to the question. Ends the task.",
                    {"answer": {"type": "string"}}, ["answer"])
DELEGATE_TOOL = _tool("delegate", "Send a self-contained subtask to a new helper agent and get its written "
                                  "report back. The helper cannot see this conversation, so include every "
                                  "detail it needs.",
                      {"instructions": {"type": "string"}}, ["instructions"])


# ---------------- budget ledger ----------------
class Ledger:
    def __init__(self, budget: float):
        self.budget = budget
        self.spent = 0.0
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def add(self, role: str, model: str, usage, latency: float) -> float:
        c = call_cost(model, usage)
        with self._lock:
            self.spent += c
            self.calls.append(dict(role=role, model=model, cost=c, latency=round(latency, 2),
                                   input=usage.input_tokens, output=usage.output_tokens,
                                   cache_read=getattr(usage, "cache_read_input_tokens", 0) or 0,
                                   cache_write=getattr(usage, "cache_creation_input_tokens", 0) or 0))
        return c

    @property
    def exhausted(self) -> bool:
        return self.spent >= self.budget

    def note(self, show: bool = True, style: str = "standard") -> str | None:
        if not show:
            return None
        if style == "pacing":  # remaining money as a plan, no "finish now" alarm
            rem = max(0.0, self.budget - self.spent)
            avg = self.spent / max(1, len(self.calls))
            steps = int(rem / avg) if avg > 0 else 0
            return (f"[Budget: ${rem:.3f} of ${self.budget:.2f} remaining; at your average ${avg:.3f} per step that "
                    f"is about {steps} more steps. Plan your remaining work to fit.]")
        s = f"[Budget: ${self.spent:.3f} of ${self.budget:.2f} used]"
        if self.spent >= 0.85 * self.budget:
            s += " Budget almost exhausted: finish now."
        return s


# ---------------- one agent loop ----------------
class Run:
    """One task attempt under one condition. Call .execute() -> result dict."""

    def __init__(self, client: anthropic.Anthropic, task: Task, *, lead_model: str, worker_model: str | None,
                 effort: dict, budget: float, max_turns_lead: int = 40, max_turns_worker: int = 20,
                 harness: dict | None = None):
        unknown = set(harness or {}) - set(HARNESS_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown harness options: {unknown}")
        self.h = {**HARNESS_DEFAULTS, **(harness or {})}
        self.notes: list[str] = []
        self.cleared_tool_uses = 0
        self.facts: dict[str, tuple[float, str]] = {}
        self.opened: set[str] = set()
        self.submit_checked = False
        self.client, self.task = client, task
        self.lead_model, self.worker_model = lead_model, worker_model
        self.effort, self.ledger = effort, Ledger(budget)
        self.max_turns_lead, self.max_turns_worker = max_turns_lead, max_turns_worker
        self.transcript: list[dict] = []
        self.n_delegations = 0
        self.refusals = 0
        self._lock = threading.Lock()

    # -- tools --
    def _read_tool(self, name, inp):
        if name == "list_files":
            return tool_list_files(self.task, inp.get("directory", "")), False
        if name == "read_file" and self.h["read_mode"] == "paged":
            text, err = tool_read_file(self.task, inp.get("path", ""))
            if err:
                return text, err
            lines = text.splitlines()
            n = max(1, -(-len(lines) // PAGE_LINES))
            pg = int(inp.get("page", 1) or 1)
            if not 1 <= pg <= n:
                return f"Error: page {pg} out of range; this document has {n} page(s).", True
            self._mark_opened(inp.get("path", ""))
            body = "\n".join(lines[(pg - 1) * PAGE_LINES: pg * PAGE_LINES])
            return f"[page {pg} of {n}]\n{body}", False
        if name == "read_file":
            text, err = tool_read_file(self.task, inp.get("path", ""))
            if not err:
                self._mark_opened(inp.get("path", ""))
            return text, err
        if name == "read_files":
            parts = []
            for path in inp.get("paths", [])[:50]:
                text, e = tool_read_file(self.task, path)
                if not e:
                    self._mark_opened(path)
                parts.append(f"===== {path} =====\n{text}")
            return ("\n\n".join(parts) or "Error: no paths given."), not parts
        if name == "write_note":
            with self._lock:
                self.notes.append(inp.get("text", ""))
            return f"Saved note {len(self.notes)}.", False
        if name == "read_notes":
            return ("\n".join(f"{i + 1}. {t}" for i, t in enumerate(self.notes)) or "No notes yet."), False
        if name == "search":
            return tool_search(self.task, inp.get("query", "")), False
        if name == "record_fact":
            label = str(inp.get("label", "")).strip()
            if not label:
                return "Error: empty label.", True
            with self._lock:
                self.facts[label] = (float(inp.get("value", 0)), str(inp.get("source", "")))
                n = len(self.facts)
            return f"Recorded. Ledger has {n} fact(s).", False
        if name == "list_facts":
            f = str(inp.get("filter", "")).lower()
            items = [(k, v, src) for k, (v, src) in sorted(self.facts.items()) if f in k.lower()]
            if not items:
                return "No matching facts.", False
            lines = [f"- {k}: {v:,.2f}  [{src}]" for k, v, src in items]
            return "\n".join(lines) + f"\n{len(items)} fact(s), total {sum(v for _, v, _ in items):,.2f}", False
        if name == "calculate":
            try:
                return f"{safe_calc(str(inp.get('expression', ''))):,.4f}", False
            except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as e:
                return f"Error: {e}", True
        return f"Error: unknown tool {name}", True

    def _mark_opened(self, path: str):
        p = path.strip().lstrip("/")
        if p in self.task.files:
            with self._lock:
                self.opened.add(p)

    def coverage_note(self) -> str:
        folders: dict[str, list[int]] = {}
        for name in self.task.files:
            d = name.split("/")[0]
            c = folders.setdefault(d, [0, 0])
            c[1] += 1
            c[0] += name in self.opened
        return "[Opened so far: " + ", ".join(f"{d} {o}/{t}" for d, (o, t) in sorted(folders.items())) + "]"

    def _delegate(self, instructions: str, parent: str) -> str:
        with self._lock:
            self.n_delegations += 1
            wid = f"{parent}/w{self.n_delegations}"
        report, status = self._loop(role=wid, model=self.worker_model, system=WORKER_SYSTEM, tools=read_tools(self.h),
                                    first_msg=instructions, max_turns=self.max_turns_worker, is_lead=False)
        if status != "done":
            return f"[Helper stopped early: {status}] {report or '(no report)'}"
        return report or "(empty report)"

    # -- core loop --
    def _loop(self, *, role, model, system, tools, first_msg, max_turns, is_lead):
        messages = [{"role": "user", "content": first_msg}]
        nudged, last_text = False, ""
        for turn in range(max_turns):
            if self.ledger.exhausted:
                return last_text, "budget_exhausted"
            t0 = time.time()
            try:
                kw = dict(model=model, max_tokens=MAX_TOKENS, system=system, tools=tools, messages=messages,
                          output_config={"effort": self.effort[model]}, cache_control={"type": "ephemeral"})
                if not self.h["parallel"]:
                    kw["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
                if self.h["context"] != "keep":
                    resp = self.client.beta.messages.create(betas=["context-management-2025-06-27"],
                                                            context_management=CONTEXT_EDIT, **kw)
                    # applied_edits describes this request's view of the history; keep the largest, don't sum
                    for e in (getattr(getattr(resp, "context_management", None), "applied_edits", None) or []):
                        with self._lock:
                            self.cleared_tool_uses = max(self.cleared_tool_uses,
                                                         getattr(e, "cleared_tool_uses", 0) or 0)
                else:
                    resp = self.client.messages.create(**kw)
            except anthropic.APIStatusError as e:
                self.transcript.append(dict(role=role, turn=turn, error=f"{e.status_code}: {e.message}"))
                return last_text, f"api_error_{e.status_code}"
            except anthropic.APIConnectionError as e:
                self.transcript.append(dict(role=role, turn=turn, error=f"connection: {e}"))
                return last_text, "api_error_connection"
            cost = self.ledger.add(role, model, resp.usage, time.time() - t0)
            self.transcript.append(dict(role=role, turn=turn, cost=cost, response=resp.to_dict()))
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason == "refusal":
                with self._lock:
                    self.refusals += 1
                return last_text, "refusal"
            texts = [b.text for b in resp.content if b.type == "text"]
            if texts:
                last_text = "\n".join(texts)
            uses = [b for b in resp.content if b.type == "tool_use"]

            if not uses:
                if not is_lead:
                    return last_text, "done"
                if nudged:
                    return last_text, "no_submit"
                nudged = True
                messages.append({"role": "user", "content": "Please call submit_answer with your final answer."})
                continue

            # execute tools; delegate calls run in parallel
            submitted = next((u for u in uses if u.name == "submit_answer"), None)
            if submitted is not None:
                if not (is_lead and self.h["submit_check"] and not self.submit_checked):
                    return str(submitted.input.get("answer", "")), "submitted"
                self.submit_checked = True  # first submission: ask for a check, accept the next one
                self.first_answer = str(submitted.input.get("answer", ""))
            results = [None] * len(uses)
            deleg = [(i, u) for i, u in enumerate(uses) if u.name == "delegate"]
            for i, u in enumerate(uses):
                if u.name == "submit_answer":
                    results[i] = (SUBMIT_CHECK_MSG, False)
                elif u.name != "delegate":
                    out, err = self._read_tool(u.name, u.input)
                    results[i] = (out, err)
            if deleg:
                with ThreadPoolExecutor(max_workers=len(deleg)) as ex:
                    futs = {i: ex.submit(self._delegate, u.input.get("instructions", ""), role) for i, u in deleg}
                    for i, f in futs.items():
                        results[i] = (f.result(), False)
            content = [{"type": "tool_result", "tool_use_id": u.id, "content": out, **({"is_error": True} if err else {})}
                       for u, (out, err) in zip(uses, results)]
            note = self.ledger.note(self.h["show_budget"], self.h["budget_style"])
            if self.h["coverage"]:
                note = (note + " " if note else "") + self.coverage_note()
            if note:
                content.append({"type": "text", "text": note})
            messages.append({"role": "user", "content": content})
        return last_text, "max_turns"

    def execute(self) -> dict:
        multi = self.worker_model is not None
        system = LEAD_SYSTEM.format(worker_model=self.worker_model) if multi else SINGLE_SYSTEM
        if not self.h["show_budget"]:
            system = system.replace(BUDGET_SENTENCE, "")
        if self.h["self_check"]:
            system += SELF_CHECK
        if self.h["context"] == "clear_notes":
            system += NOTES_HINT
        if self.h["ledger"]:
            system += LEDGER_HINT
        if self.h["coverage"]:
            system += COVERAGE_HINT
        tools = read_tools(self.h) + ([DELEGATE_TOOL] if multi else []) + [SUBMIT_TOOL]
        t0 = time.time()
        answer, status = self._loop(role="lead", model=self.lead_model, system=system, tools=tools,
                                    first_msg=self.task.question, max_turns=self.max_turns_lead, is_lead=True)
        if status != "submitted":
            answer = None if status in ("budget_exhausted",) or status.startswith("api_error") else answer
        calls = self.ledger.calls
        return dict(
            status=status, answer=answer, wall_s=round(time.time() - t0, 1),
            cost=round(self.ledger.spent, 6), over_budget=self.ledger.spent > self.ledger.budget,
            n_calls=len(calls), n_lead_calls=sum(c["role"] == "lead" for c in calls),
            n_worker_calls=sum(c["role"] != "lead" for c in calls), n_delegations=self.n_delegations,
            refusals=self.refusals, harness=self.h, n_notes=len(self.notes),
            cleared_tool_uses=self.cleared_tool_uses, n_facts=len(self.facts), n_opened=len(self.opened),
            first_answer=getattr(self, "first_answer", None),
            lead_cost=round(sum(c["cost"] for c in calls if c["role"] == "lead"), 6),
            worker_cost=round(sum(c["cost"] for c in calls if c["role"] != "lead"), 6),
            input_tokens=sum(c["input"] for c in calls), output_tokens=sum(c["output"] for c in calls),
            cache_read_tokens=sum(c["cache_read"] for c in calls),
            cache_write_tokens=sum(c["cache_write"] for c in calls),
            max_lead_context=max((c["input"] + c["cache_read"] + c["cache_write"] for c in calls
                                  if c["role"] == "lead"), default=0),
            calls=calls,
        )
