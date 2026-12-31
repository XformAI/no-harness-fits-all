"""Offline checks (no API calls, no cost):  python -m tests.test_offline"""
import itertools
from collections import Counter

from anthropic.types import Message

from mas.agent import Run
from mas.tasks import QTYPES, SIZES, generate_task, grade, tool_read_file, tool_search


def check_generator():
    stats = Counter()
    for size in SIZES:
        for seed in range(40):
            t = generate_task(size, seed)
            t2 = generate_task(size, seed)
            assert t.files == t2.files and t.answer == t2.answer, "not deterministic"
            assert grade(t, t.answer) and grade(t, f"The answer is {t.answer}.")
            stats[(size, t.qtype)] += 1
            stats[(size, "naive_differs")] += t.naive_answer != t.answer
        t = generate_task(size, 0)
        print(f"{size:<7} docs={len(t.files):>3} ~tokens={sum(map(len, t.files.values())) // 4:>6,}  "
              f"naive!=truth in {stats[(size, 'naive_differs')]}/40 tasks")
    for q in QTYPES:
        assert all(stats[(s, q)] for s in SIZES)
    t = generate_task("small", 0)
    assert "Error" in tool_read_file(t, "nope.md")[0]
    assert "finance/" in tool_search(t, "finance report")
    # grading edge cases
    tn = next(generate_task("small", s) for s in range(40) if generate_task("small", s).qtype == "city_spend")
    assert grade(tn, f"${int(tn.answer):,}") and not grade(tn, str(int(tn.answer) + 500))
    print("generator OK")


def _msg(content, stop, inp=1000, out=200):
    return Message.model_validate(dict(id="m", type="message", role="assistant", model="x", content=content,
                                       stop_reason=stop, stop_sequence=None,
                                       usage=dict(input_tokens=inp, output_tokens=out,
                                                  cache_read_input_tokens=0, cache_creation_input_tokens=0)))


class FakeClient:
    """Scripted model: lead delegates twice in parallel, then submits. Workers read one file and report."""
    def __init__(self, answer, spend_tokens=1000):
        self.answer, self.spend, self.ids = answer, spend_tokens, itertools.count()
        self.messages = self

    def create(self, *, model, system, messages, tools, **kw):
        names = {t["name"] for t in tools}
        n_assist = sum(m["role"] == "assistant" for m in messages)
        tid = lambda: f"toolu_{next(self.ids)}"
        if "submit_answer" not in names:  # worker
            if n_assist == 0:
                return _msg([{"type": "tool_use", "id": tid(), "name": "read_file",
                              "input": {"path": "finance/x.md"}}], "tool_use", self.spend)
            return _msg([{"type": "text", "text": "report: 123"}], "end_turn", self.spend)
        if "delegate" in names and n_assist == 0:
            return _msg([{"type": "tool_use", "id": tid(), "name": "delegate", "input": {"instructions": "a"}},
                         {"type": "tool_use", "id": tid(), "name": "delegate", "input": {"instructions": "b"}}],
                        "tool_use", self.spend)
        if n_assist == 0:
            return _msg([{"type": "tool_use", "id": tid(), "name": "search", "input": {"query": "spend"}}],
                        "tool_use", self.spend)
        return _msg([{"type": "tool_use", "id": tid(), "name": "submit_answer",
                      "input": {"answer": self.answer}}], "tool_use", self.spend)


def check_loop():
    t = generate_task("small", 1)
    eff = {"claude-opus-5-5": "medium", "claude-haiku-5-5": "medium"}
    r = Run(FakeClient(t.answer), t, lead_model="claude-opus-5-5", worker_model="claude-haiku-5-5",
            effort=eff, budget=1.0).execute()
    assert r["status"] == "submitted" and grade(t, r["answer"]) and r["n_delegations"] == 2, r
    assert r["n_worker_calls"] == 4 and r["n_lead_calls"] == 2, r
    r = Run(FakeClient(t.answer), t, lead_model="claude-opus-5-5", worker_model=None, effort=eff,
            budget=1.0).execute()
    assert r["status"] == "submitted" and r["n_delegations"] == 0
    # budget cap: each Opus call costs 200k*$4/M + 200*$20/M ~= $0.804 > $0.50 budget
    r = Run(FakeClient(t.answer, spend_tokens=200_000), t, lead_model="claude-opus-5-5", worker_model=None,
            effort=eff, budget=0.50).execute()
    assert r["status"] == "budget_exhausted" and r["answer"] is None and r["n_calls"] == 1, r
    print("agent loop OK")


if __name__ == "__main__":
    check_generator()
    check_loop()
