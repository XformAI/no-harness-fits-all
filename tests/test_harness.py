"""Offline checks for experiment-2 harness variants (no API calls):  python -m tests.test_harness"""
import itertools
import json
from types import SimpleNamespace

from anthropic.types import Message

from mas import agent
from mas.agent import Run, read_tools
from mas.tasks import grade
from mas.tasks_v2 import generate_task

T = generate_task("hard-large", 0)
EFF = {"claude-sonnet-5-5": "medium", "claude-haiku-5-5": "medium", "claude-opus-5-5": "medium"}


def _msg(content, stop):
    return Message.model_validate(dict(id="m", type="message", role="assistant", model="x", content=content,
                                       stop_reason=stop, stop_sequence=None,
                                       usage=dict(input_tokens=500, output_tokens=50,
                                                  cache_read_input_tokens=0, cache_creation_input_tokens=0)))


class Fake:
    """Calls each available non-submit tool once, then submits the gold answer. Records request kwargs."""
    def __init__(self):
        self.ids, self.requests = itertools.count(), []
        self.messages = self
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._beta_create))

    def _beta_create(self, *, betas, context_management, **kw):
        kw["_beta"] = (betas, context_management)
        return self.create(**kw)

    def create(self, **kw):
        self.requests.append(kw)
        names = [t["name"] for t in kw["tools"]]
        n = sum(m["role"] == "assistant" for m in kw["messages"])
        plan = [x for x in names if x != "submit_answer"]
        if n < len(plan):
            name = plan[n]
            inp = {"list_files": {"directory": "memos"}, "read_file": {"path": "memos/memo-001.md", "page": 1},
                   "read_files": {"paths": ["memos/memo-001.md", "memos/memo-002.md"]}, "search": {"query": "EUR"},
                   "write_note": {"text": "rate 1.08"}, "read_notes": {},
                   "record_fact": {"label": "X 2026-01 EUR", "value": 100, "source": "memo-001"},
                   "list_facts": {"filter": ""}, "calculate": {"expression": "100 * 1.08"}}[name]
            if name == "read_file" and "page" not in kw["tools"][names.index("read_file")]["input_schema"]["properties"]:
                inp = {"path": "memos/memo-001.md"}
            return _msg([{"type": "tool_use", "id": f"t{next(self.ids)}", "name": name, "input": inp}], "tool_use")
        return _msg([{"type": "tool_use", "id": f"t{next(self.ids)}", "name": "submit_answer",
                      "input": {"answer": T.answer}}], "tool_use")


def run(harness, effort=None):
    f = Fake()
    r = Run(f, T, lead_model="claude-sonnet-5-5", worker_model=None, effort={**EFF, **(effort or {})},
            budget=0.75, harness=harness)
    res = r.execute()
    assert res["status"] == "submitted" and grade(T, res["answer"]), res
    return f, r, res


def tool_results(f):
    out = []
    for m in f.requests[-1]["messages"]:
        if m["role"] == "user" and isinstance(m["content"], list):
            out += [b for b in m["content"] if isinstance(b, dict)]
    return out


def main():
    # baseline is byte-identical to experiment 1
    f, r, _ = run({})
    req = f.requests[0]
    assert req["system"] == agent.SINGLE_SYSTEM and [t["name"] for t in req["tools"]] == \
        ["list_files", "read_file", "search", "submit_answer"] and "tool_choice" not in req and "_beta" not in req
    assert any(b.get("type") == "text" and "Budget" in b.get("text", "") for b in tool_results(f))

    f, _, _ = run({"search": False})
    assert "search" not in [t["name"] for t in f.requests[0]["tools"]]

    f, _, _ = run({"read_mode": "paged"})
    res = [b for b in tool_results(f) if b.get("type") == "tool_result"]
    assert any("[page 1 of" in b["content"] for b in res), res

    f, _, _ = run({"read_mode": "batch"})
    assert any("===== memos/memo-002.md =====" in b.get("content", "") for b in tool_results(f))

    f, _, _ = run({"context": "clear"})
    assert all("_beta" in q for q in f.requests) and f.requests[0]["_beta"][0] == ["context-management-2025-06-27"]

    f, r, res = run({"context": "clear_notes"})
    assert res["n_notes"] == 1 and agent.NOTES_HINT in f.requests[0]["system"]
    assert any("1. rate 1.08" in b.get("content", "") for b in tool_results(f))

    f, _, _ = run({"show_budget": False})
    assert "budget" not in f.requests[0]["system"].lower()
    assert not any(b.get("type") == "text" and "Budget" in b.get("text", "") for b in tool_results(f))

    f, _, _ = run({"parallel": False})
    assert f.requests[0]["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}

    f, _, _ = run({}, effort={"claude-sonnet-5-5": "low"})
    assert f.requests[0]["output_config"] == {"effort": "low"}

    f, _, _ = run({"self_check": True})
    assert f.requests[0]["system"].endswith(agent.SELF_CHECK)

    try:
        run({"bogus": 1})
        raise AssertionError("unknown option accepted")
    except ValueError:
        pass

    # ---- experiment 3 components ----
    f, r, res = run({"ledger": True})
    tr = [b for b in tool_results(f) if b.get("type") == "tool_result"]
    assert res["n_facts"] == 1 and any("total 100.00" in b["content"] for b in tr) and \
        any(b["content"] == "108.0000" for b in tr), tr
    assert agent.LEDGER_HINT in f.requests[0]["system"]

    f, r, res = run({"coverage": True})
    notes = [b["text"] for b in tool_results(f) if b.get("type") == "text"]
    assert res["n_opened"] == 1 and any("memos 1/" in t for t in notes), notes

    f, r, res = run({"budget_style": "pacing"})
    notes = [b["text"] for b in tool_results(f) if b.get("type") == "text"]
    assert all("remaining" in t and "finish now" not in t for t in notes), notes

    class Twice(Fake):  # submits immediately, twice
        def create(self, **kw):
            self.requests.append(kw)
            return _msg([{"type": "tool_use", "id": f"t{next(self.ids)}", "name": "submit_answer",
                          "input": {"answer": T.answer}}], "tool_use")
    f2 = Twice()
    res = Run(f2, T, lead_model="claude-sonnet-5-5", worker_model=None, effort=EFF, budget=0.75,
              harness={"submit_check": True}).execute()
    assert res["status"] == "submitted" and res["n_calls"] == 2 and res["first_answer"] == T.answer, res
    blocks = [b for m in f2.requests[-1]["messages"] if m["role"] == "user" and isinstance(m["content"], list)
              for b in m["content"] if isinstance(b, dict)]
    assert any(b.get("content") == agent.SUBMIT_CHECK_MSG for b in blocks)
    f3 = Twice()
    res = Run(f3, T, lead_model="claude-sonnet-5-5", worker_model=None, effort=EFF, budget=0.75).execute()
    assert res["n_calls"] == 1  # default: first submission is final

    # every config condition builds valid tool schemas
    cfg = json.load(open("experiments/exp2_harness.json"))
    for c in cfg["conditions"]:
        h = {**agent.HARNESS_DEFAULTS, **c["harness"]}
        names = [t["name"] for t in read_tools(h)]
        assert len(names) == len(set(names)), names
    print(f"harness variants OK ({len(cfg['conditions'])} conditions checked)")


if __name__ == "__main__":
    main()
