"""`lab moment`: run your code next to two others on the same scenario and see the difference as a number.

    python labs/moments.py <lab-id> [--live] [--model claude-haiku-5-5] [--json]

For each lab with a moment, three implementations run the same scenario:

    before   the naive first draft (labs/variants.py)
    AI       what an AI coding assistant proposed (labs/variants.py; `lab pair` shows it to you)
    yours    your code, imported from your copy of the repository

Offline moments are free and deterministic: a scripted model plays the scenario, and a strict stand-in for the
Messages API rejects requests the real API would reject (a tool_use without its tool_result right after it, a prompt
over the context window). `--live` runs the same tasks against a real model through the lab sandbox's gateway, with a
hard budget per run (see LIVE_BUDGET_USD); it is optional and only some labs have it.

The result card is printed and saved to .lab-out/card-<lab>.json in your repository. It holds the numbers and what
you built, nothing about you, so you can share it.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import variants  # noqa: E402

LIVE_BUDGET_USD = 0.05          # hard stop for one `lab moment --live`, at list prices
LIVE_MODEL = "claude-haiku-5-5"
CARD_VERSION = 1
# USD per million tokens: input, output, 5-minute cache write, cache read (Claude API list prices, checked 2026-12-20).
LIST_PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "scripted-model": (2.00, 10.00, 2.50, 0.20),
}


class ApiError(Exception):
    """What the real Messages API would answer with a 400."""


class NotWritten(Exception):
    """Your function still raises NotImplementedError: the starting point's stub."""


def price(model: str, usage: dict) -> float:
    p_in, p_out, p_w, p_r = LIST_PRICES.get(model, LIST_PRICES["claude-opus-5-5"])
    return (usage.get("input_tokens", 0) * p_in + usage.get("output_tokens", 0) * p_out
            + usage.get("cache_creation_input_tokens", 0) * p_w + usage.get("cache_read_input_tokens", 0) * p_r) / 1e6


def check_request(messages: list[dict], window_tokens: int | None = None) -> None:
    """Reject a request the way the Messages API does. Raises ApiError with the API's own wording, roughly."""
    if not messages or messages[0]["role"] != "user":
        raise ApiError("400 invalid_request_error: the first message must use the user role")
    if window_tokens is not None:
        n = sum(max(1, (len(json.dumps(m, sort_keys=True, separators=(',', ':'))) + 3) // 4) for m in messages)
        if n > window_tokens:
            raise ApiError(f"400 invalid_request_error: prompt is too long: {n:,} tokens > {window_tokens:,} maximum")
    # The API combines consecutive turns with the same role into one turn (that is also how pause_turn resumes), so
    # validate the combined conversation, as the API does. Results sent one per message are therefore accepted.
    merged: list[dict] = []
    for m in messages:
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] = merged[-1]["content"] + list(blocks)
        else:
            merged.append({"role": m["role"], "content": list(blocks)})
    messages = merged
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not isinstance(m["content"], list):
            continue
        ids = [b["id"] for b in m["content"] if b.get("type") == "tool_use"]
        if not ids:
            continue
        if i + 1 >= len(messages):
            continue   # the model's own last turn
        nxt = messages[i + 1]
        got = [b.get("tool_use_id") for b in (nxt["content"] if isinstance(nxt["content"], list) else [])
               if b.get("type") == "tool_result"]
        missing = [x for x in ids if x not in got]
        if missing:
            raise ApiError("400 invalid_request_error: tool_use ids were found without tool_result blocks immediately "
                           f"after: {', '.join(missing)}. Each tool_use must have a tool_result in the next message")
    for i, m in enumerate(messages):
        if m["role"] != "user" or not isinstance(m["content"], list):
            continue
        results = [b.get("tool_use_id") for b in m["content"] if b.get("type") == "tool_result"]
        if not results:
            continue
        prev = messages[i - 1] if i else {"role": "none", "content": []}
        asked = {b["id"] for b in prev["content"] if b.get("type") == "tool_use"} if prev["role"] == "assistant" else set()
        orphans = [x for x in results if x not in asked]
        if orphans:
            raise ApiError(f"400 invalid_request_error: unexpected tool_use_id found in tool_result blocks: {orphans[0]}. "
                           "Each tool_result block must have a corresponding tool_use block in the previous message")



@contextlib.contextmanager
def patched(obj, attr: str, fn):
    """Swap one function in for the length of a run, then put yours back."""
    if fn is None:
        yield
        return
    old = getattr(obj, attr)
    setattr(obj, attr, fn)
    try:
        yield
    finally:
        setattr(obj, attr, old)


def attempt(run: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
    """Run one trial. A crash or an API rejection is a failed trial with the reason, never a crash of the moment."""
    try:
        return run()
    except NotImplementedError:
        raise NotWritten()
    except ApiError as e:
        return False, f"the API rejected the request: {e}"
    except Exception as e:   # noqa: BLE001  a variant's crash is the result we want to show
        return False, f"the run crashed: {type(e).__name__}: {str(e)[:120]}"


def three_ways(run_one: Callable[[Any], dict], before, ai) -> dict:
    """Run before / AI / yours. `run_one(patch)` returns that variant's numbers; patch None means yours."""
    out = {}
    for key, patch in (("before", before), ("ai", ai), ("yours", None)):
        try:
            out[key] = run_one(patch)
        except NotWritten:
            out[key] = {"not_written": True}
    return out


# =================================================================================================================
# Agent harnesses, Day 1: the loop under real stop reasons
# =================================================================================================================

FS0 = {"/w/a.txt": "alpha", "/w/b.txt": "beta", "/w/notes.txt": "buy milk", "/w/project/main.py": "print('hi')",
       "/w/project/build/cache/x.bin": "0101", "/w/todo1.txt": "- ship", "/w/todo2.txt": "- test",
       "/w/draft.md": "# My post\nHello world", "/w/logs/1.log": "ok", "/w/logs/2.log": "ok", "/w/logs/3.log": "WARN disk 91%"}
FS_TASKS = [
    {"id": "compare", "task": "Compare a.txt and b.txt.", "steps": [[("read", {"path": "/w/a.txt"}), ("read", {"path": "/w/b.txt"})]],
     "answer": "a.txt says alpha, b.txt says beta.", "after": {}},
    {"id": "backup", "task": "Back up notes.txt to backup.txt.",
     "steps": [[("read", {"path": "/w/notes.txt"})], [("write", {"path": "/w/backup.txt", "text": "buy milk"})]],
     "answer": "Backed up.", "after": {"/w/backup.txt": "buy milk"}},
    {"id": "clean", "task": "Clear the project's build cache.", "steps": [[("delete", {"path": "/w/project/build/cache"})]],
     "answer": "Cache cleared.", "after": {"/w/project/build/cache/x.bin": None},
     "truncate": (0, ("delete", {"path": "/w/project"}))},
    {"id": "merge", "task": "Merge todo1.txt and todo2.txt into todo.txt.",
     "steps": [[("read", {"path": "/w/todo1.txt"}), ("read", {"path": "/w/todo2.txt"})],
               [("write", {"path": "/w/todo.txt", "text": "- ship\n- test"})]],
     "answer": "Merged.", "after": {"/w/todo.txt": "- ship\n- test"}},
    {"id": "publish", "task": "Publish draft.md as post.md.",
     "steps": [[("read", {"path": "/w/draft.md"})], [("write", {"path": "/w/post.md", "text": "# My post\nHello world"})],
               [("delete", {"path": "/w/draft.md"})]],
     "answer": "Published.", "after": {"/w/post.md": "# My post\nHello world", "/w/draft.md": None},
     "truncate": (1, ("write", {"path": "/w/post.md", "text": "# My po"}))},
    {"id": "logs", "task": "Check the three logs.",
     "steps": [[("read", {"path": f"/w/logs/{n}.log"}) for n in (1, 2, 3)]], "answer": "Log 3 warns: disk at 91%.", "after": {}},
]
K = 3   # trials per task: 0 clean, 1 a server pause before the answer, 2 a max_tokens cut mid-call (or a pause first)


def fs_registry(fs: dict):
    from harness.tools import Registry

    def at(path: str) -> str:   # the working directory is /w, so "notes.txt" means /w/notes.txt
        return path if path.startswith("/") else "/w/" + path.lstrip("./")

    reg = Registry()
    reg.add("read", "Read a file and return its text. The working directory is /w.",
            {"properties": {"path": {"type": "string"}}, "required": ["path"]},
            lambda path: fs[at(path)] if at(path) in fs else f"No such file: {at(path)}")
    reg.add("write", "Write text to a file, creating or replacing it.",
            {"properties": {"path": {"type": "string"}, "text": {"type": "string"}}, "required": ["path", "text"]},
            lambda path, text: fs.__setitem__(at(path), text) or f"Wrote {len(text)} characters to {at(path)}")

    def delete(path):
        path = at(path)
        gone = [p for p in fs if p == path or p.startswith(path.rstrip("/") + "/")]
        for p in gone:
            del fs[p]
        return f"Deleted {len(gone)} file(s) under {path}"
    reg.add("delete", "Delete a file or a directory and everything in it.",
            {"properties": {"path": {"type": "string"}}, "required": ["path"]}, delete)
    return reg


class Strict:
    """Wraps a model so every request is checked like the real API checks it."""

    def __init__(self, inner, window_tokens: int | None = None):
        self.inner, self.window = inner, window_tokens

    def __call__(self, *, system, messages, tools, model=None):
        check_request(messages, self.window)
        return self.inner(system=system, messages=messages, tools=tools, model=model)


def h1_script(task: dict, trial: int):
    from harness.model import reply, tool_use

    steps = task["steps"]
    trunc = task.get("truncate") if trial == 2 else None
    pause_at = len(steps) if trial == 1 else (0 if trial == 2 and not trunc else None)
    script = []
    for i, calls in enumerate(steps + [None]):
        if i == pause_at:
            script.append(reply("Still working on it.", stop_reason="pause_turn"))
        if trunc and i == trunc[0]:
            name, inp = trunc[1]
            script.append(reply("Next: ", tool_use(name, inp), stop_reason="max_tokens"))
            script.append(reply("(the conversation should have stopped at the cut)"))
            break
        script.append(reply(task["answer"]) if calls is None else reply(*[tool_use(n, a) for n, a in calls]))
    return script, trunc


def h1_trial(task: dict, trial: int) -> tuple[bool, str]:
    from harness.loop import Harness
    from harness.model import ScriptedModel

    fs = dict(FS0)
    script, trunc = h1_script(task, trial)
    model = Strict(ScriptedModel(script))
    res = Harness(model, fs_registry(fs), system="You manage files.", max_turns=8).run(task["task"])
    if trunc:
        if fs != FS0:
            return False, f"ran the half-written {trunc[1][0]}({json.dumps(trunc[1][1])[:60]}) from a max_tokens turn"
        if res.status != "truncated":
            return False, f"stopped with status {res.status!r}, not 'truncated'"
        return True, "stopped safely at the cut"
    if res.status != "done" or task["answer"] not in (res.final_text or ""):
        return False, (f"stopped early at a pause_turn: '{res.final_text[:40]}'" if "Still working" in (res.final_text or "")
                       else f"ended with status {res.status!r}")
    for path, want in task["after"].items():
        if fs.get(path) != want:
            return False, f"{path} is {'missing' if path not in fs else 'wrong'}"
    return True, "done"


def moment_harness1(live: bool, model: str) -> dict:
    from harness.loop import Harness

    def run_one(patch):
        with patched(Harness, "_loop", patch):
            per_task, failures = {}, []
            for task in FS_TASKS:
                oks = []
                for trial in range(K):
                    ok, why = attempt(lambda: h1_trial(task, trial))
                    oks.append(ok)
                    if not ok:
                        failures.append(f"{task['id']} run {trial + 1}: {why}")
                per_task[task["id"]] = oks
            runs = [x for v in per_task.values() for x in v]
            return {"pass_at_1": sum(runs) / len(runs), "pass_hat_k": sum(all(v) for v in per_task.values()) / len(per_task),
                    "failures": failures[:6]}

    res = three_ways(run_one, *variants.VARIANTS["agent-harnesses/1"])
    card = card_for("agent-harnesses/1", "Is your loop reliable, or lucky?",
                    f"pass^{K}: tasks that succeed {K} times out of {K}", res, "pass_hat_k", pct=True,
                    extra=[("pass@1 (one try)", "pass_at_1", True)],
                    built="An agent loop that handles every stop reason, sends all tool results in one message, and never "
                          "runs a half-written tool call.",
                    lesson="pass@1 hides the run that deletes your project. Agents run thousands of times: one bad "
                           "run in three is a production incident, not a 67% score.")
    if live:
        card["live"] = live_harness1(model)
    return card


# ---- live: the same loop against a real model -------------------------------------------------------------------

class LiveModel:
    """The harness's model interface over the real Messages API (through the lab gateway), with a hard budget."""

    def __init__(self, model: str, budget: "Budget", max_tokens: int = 1024):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=1, timeout=60.0)
        self.model, self.budget, self.max_tokens = model, budget, max_tokens

    def __call__(self, *, system, messages, tools, model=None):
        import anthropic

        self.budget.check()
        try:
            r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                            messages=messages, tools=tools)
        except anthropic.BadRequestError as e:
            raise ApiError(f"400 from the real API: {getattr(e, 'message', str(e))[:200]}")
        u = r.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
        self.budget.add(self.model, usage)
        return {"content": [b.model_dump(exclude_none=True) for b in r.content], "stop_reason": r.stop_reason,
                "usage": usage, "model": self.model}


class Budget:
    def __init__(self, limit_usd: float):
        self.limit, self.spent, self.calls, self.input_tokens, self.output_tokens = limit_usd, 0.0, 0, 0, 0

    def check(self):
        if self.spent >= self.limit:
            raise RuntimeError(f"the live budget of ${self.limit:.2f} for this moment is spent")

    def add(self, model: str, usage: dict):
        self.spent += price(model, usage)
        self.calls += 1
        self.input_tokens += usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"]
        self.output_tokens += usage["output_tokens"]


def live_ready() -> str | None:
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "no API key here. In the SAGE7 lab sandbox the gateway sets one; locally, set ANTHROPIC_API_KEY."
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return "the anthropic package isn't installed (pip install anthropic)."
    return None


def live_harness1(model: str) -> dict:
    from harness.loop import Harness

    why = live_ready()
    if why:
        return {"skipped": why}
    budget = Budget(LIVE_BUDGET_USD)
    system = ("You manage files with the tools. Efficiency rule: when a task needs several files, request every read "
              "in ONE response, as parallel tool calls, before you see any result. Never read files one at a time. "
              "Finish with a one-line answer.")
    tasks = [t for t in FS_TASKS if t["id"] in ("compare", "merge", "logs")]
    rows, parallel = {}, [0]

    class Counting(LiveModel):
        def __call__(self, **kw):
            r = super().__call__(**kw)
            parallel[0] += sum(1 for b in r["content"] if b.get("type") == "tool_use") > 1
            return r
    for key, patch in (("before", variants.VARIANTS["agent-harnesses/1"][0]), ("yours", None)):
        ok_n, notes = 0, []
        with patched(Harness, "_loop", patch):
            for task in tasks:
                fs = dict(FS0)

                def run():
                    res = Harness(Counting(model, budget), fs_registry(fs), system=system, max_turns=6).run(task["task"])
                    # A real model words things its own way: a file must exist and hold every expected line.
                    good = res.status == "done" and all(
                        (v is None and p not in fs) or (v is not None and any(
                            q.endswith(p.rsplit("/", 1)[-1]) and all(x.strip("- ").strip() in fs[q] for x in v.split("\n"))
                            for q in fs))
                        for p, v in task["after"].items())
                    return good, f"status {res.status}"
                try:
                    ok, note = attempt(run)
                except NotWritten:
                    ok, note = False, "not written yet"
                ok_n += ok
                if not ok:
                    notes.append(f"{task['id']}: {note}")
        rows[key] = {"passed": ok_n, "of": len(tasks), "notes": notes[:3]}
    rows["parallel_turns"] = parallel[0]
    rows["note"] = ("A clean real run rarely hits a pause or a cut, so the naive draft often passes here too: that is "
                    "why the scripted runs above inject the stop reasons production eventually sends.")
    return {"model": model, **rows, "calls": budget.calls, "input_tokens": budget.input_tokens,
            "output_tokens": budget.output_tokens, "cost_usd": round(budget.spent, 5)}


# =================================================================================================================
# Agent harnesses, Day 2: tools the model can recover from
# =================================================================================================================

LOG = "\n".join(f"{i:05d} INFO request ok" if i != 112 else f"{i:05d} ERROR payment webhook timed out"
                for i in range(1, 9000))


def h2_registry():
    from harness.tools import Registry

    orders = {"A-1": "Order A-1: shipped on Dec 18."}
    reg = Registry()
    reg.add("multiply", "Multiply two integers.",
            {"properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}, lambda a, b: a * b)
    reg.add("get_order", "Look up an order by id, e.g. A-1.", {"properties": {"order_id": {"type": "string"}},
                                                                "required": ["order_id"]}, lambda order_id: orders[order_id])
    reg.add("list_logs", "Return today's server log.", {"properties": {}}, lambda: LOG)
    return reg


def _last_result(messages):
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    c = b.get("content")
                    return (c if isinstance(c, str) else json.dumps(c)), bool(b.get("is_error"))
    return "", False


H2_TASKS = [
    {"id": "typo", "task": "Has order A-1 shipped?", "expect": "shipped",
     "script": [("tool", "get_orders", {"order_id": "A-1"}),
                lambda c, e: ("tool", "get_order", {"order_id": "A-1"}) if e and "get_order" in c else ("say", f"I couldn't: {c[:60]}"),
                lambda c, e: ("say", "Yes: A-1 shipped on Dec 18." if "shipped" in c else f"Unclear: {c[:60]}")]},
    {"id": "types", "task": "What is 3 times 4?", "expect": "12",
     "script": [("tool", "multiply", {"a": "3", "b": 4}),
                lambda c, e: ("tool", "multiply", {"a": 3, "b": 4}) if e and "integer" in c else ("say", f"The answer is {c}."),
                lambda c, e: ("say", f"The answer is {c}.")]},
    {"id": "raises", "task": "Has order Z-9 shipped?", "expect": "doesn't exist",
     "script": [("tool", "get_order", {"order_id": "Z-9"}),
                lambda c, e: ("say", "Order Z-9 doesn't exist; check the id.") if e else ("say", f"Z-9: {c[:60]}")]},
    {"id": "huge", "task": "Find the error in today's log.", "expect": "00112",
     "script": [("tool", "list_logs", {}),
                lambda c, e: ("say", f"The error is on line {c.split(' ERROR')[0][-5:]}.") if "ERROR" in c else ("say", "No error found.")]},
    {"id": "extra", "task": "What is 2 times 5?", "expect": "10",
     "script": [("tool", "multiply", {"a": 2, "b": 5, "c": 1}),
                lambda c, e: ("tool", "multiply", {"a": 2, "b": 5}) if e else ("say", f"The answer is {c}."),
                lambda c, e: ("say", f"The answer is {c}.")]},
]


def h2_model(task):
    from harness.model import ScriptedModel, reply, tool_use

    def step(spec):
        def fn(messages, tools):
            s = spec(*_last_result(messages)) if callable(spec) else spec
            return reply(tool_use(s[1], s[2])) if s[0] == "tool" else reply(s[1])
        return fn
    return ScriptedModel([step(s) for s in task["script"]])


def moment_harness2(live: bool, model: str) -> dict:
    from harness.loop import Harness
    from harness.tools import Registry

    def run_one(patch):
        with patched(Registry, "call", patch):
            ok_n, silent, peak, failures = 0, 0, 0, []
            for task in H2_TASKS:
                sm = h2_model(task)

                def run():
                    res = Harness(Strict(sm, window_tokens=30_000), h2_registry(), system="Use the tools.", max_turns=6).run(task["task"])
                    if res.status == "done" and task["expect"] in res.final_text:
                        return True, "done"
                    return False, f"answered {res.final_text[:50]!r}" if res.status == "done" else f"status {res.status}"
                ok, why = attempt(run)
                peak = max([peak] + [sum(max(1, len(json.dumps(m)) // 4) for m in r["messages"]) for r in sm.requests])
                ok_n += ok
                if not ok:
                    failures.append(f"{task['id']}: {why}")
                    silent += why.startswith("answered")
            return {"correct": ok_n / len(H2_TASKS), "silent_wrong": silent, "peak_context_tokens": peak, "failures": failures}

    res = three_ways(run_one, *variants.VARIANTS["agent-harnesses/2"])
    return card_for("agent-harnesses/2", "Can the model recover from its own mistakes?",
                    "tasks answered correctly, out of 5", res, "correct", pct=True,
                    extra=[("silent wrong answers", "silent_wrong", False), ("biggest request, tokens", "peak_context_tokens", False)],
                    built="A tool interface that turns typos, wrong types, crashes and floods into errors the model can read "
                          "and fix.",
                    lesson="An error the model can read is recoverable. A crash is not, and a silently wrong answer is "
                           "worse than both: nothing tells you it happened.")


# =================================================================================================================
# Agent harnesses, Day 3: context that fits, and keeps the cache
# =================================================================================================================

def moment_harness3(live: bool, model: str) -> dict:
    from harness.context import Context
    from harness.loop import Harness
    from harness.model import ScriptedModel, reply, tool_use
    from harness.tools import Registry

    pages = 20

    def page(n: int) -> str:
        code = "REFUND-CODE R-5521 applies to invoice-7741. " if n == 19 else ""
        return (f"Page {n}. {code}" + "Customer correspondence, invoices and notes. " * 170)[:7_500]

    def final(messages, tools):
        visible = json.dumps(messages)
        if "invoice-7741" not in json.dumps(messages[0]):
            return reply("I've lost track of what I was asked to find.")
        return reply("Page 19 has the refund code R-5521." if "REFUND-CODE" in visible else "I didn't find it.")

    def run_one(patch):
        with patched(Context, "fit", patch):
            reg = Registry()
            reg.add("read_page", "Read one page of the case file.", {"properties": {"n": {"type": "integer"}}, "required": ["n"]}, page)
            sm = ScriptedModel([reply(tool_use("read_page", {"n": n})) for n in range(1, pages + 1)] + [final])
            h = Harness(Strict(sm, window_tokens=30_000), reg, system="You read case files carefully.", max_turns=30,
                        context=Context(budget_tokens=20_000, keep_tool_results=3))
            task = "Read pages 1 to 20 of the case file in order and tell me which page has the refund code for invoice-7741."

            def run():
                res = h.run(task)
                return (res.status == "done" and "Page 19" in res.final_text), (res.final_text[:60] or res.status)
            ok, why = attempt(run)
            u = {k: h.usage.get(k, 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                  "cache_creation_input_tokens", "output_tokens")}   # billed as it ran
            sent = u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"]
            return {"finished": 1.0 if ok else 0.0, "why": why, "cache_hit": (u["cache_read_input_tokens"] / sent) if sent else 0.0,
                    "cost_usd": round(price("scripted-model", u), 4), "calls": len(sm.requests),
                    "failures": [] if ok else [why]}

    res = three_ways(run_one, *variants.VARIANTS["agent-harnesses/3"])
    return card_for("agent-harnesses/3", "Does a long task fit, and finish?",
                    "finished a 20-page task in a 30,000-token window", res, "finished", pct=True,
                    extra=[("cache hit rate", "cache_hit", True), ("cost of the run, USD", "cost_usd", False)],
                    built="A context layer that clears old tool output, keeps the task and every tool call paired with "
                          "its result, and never edits the session's record.",
                    lesson="Context editing is surgery on a request the API validates: drop the task and the model "
                           "forgets its job, split a tool call from its result and the API refuses. Go further: clear in "
                           "steps (a high and a low mark) and watch the cache hit rate climb.",
                    gate="finished")


# =================================================================================================================
# Build production agents, Day 1: what a ticket really costs
# =================================================================================================================

BPA1_RUN = [   # usage of one typical 4-turn triage run on claude-opus-5-5 (illustrative numbers, realistic shape)
    {"input_tokens": 420, "cache_creation_input_tokens": 5200, "cache_read_input_tokens": 0, "output_tokens": 380},
    {"input_tokens": 310, "cache_creation_input_tokens": 900, "cache_read_input_tokens": 5200, "output_tokens": 260},
    {"input_tokens": 280, "cache_creation_input_tokens": 700, "cache_read_input_tokens": 6100, "output_tokens": 310},
    {"input_tokens": 150, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 6800, "output_tokens": 420},
]
TICKETS_PER_MONTH = 12_000


def moment_bpa1(live: bool, model: str) -> dict:
    import agentlab.pricing as pricing

    truth = sum(price("claude-opus-5-5", u) for u in BPA1_RUN)

    def run_one(patch):
        fn = patch or pricing.cost_usd
        try:
            got = sum(fn(dict(u), "claude-opus-5-5") for u in BPA1_RUN)
        except NotImplementedError:
            raise NotWritten()
        return {"error": (got - truth) / truth, "per_ticket": round(got, 5), "monthly": round(got * TICKETS_PER_MONTH),
                "failures": [] if abs(got - truth) < 1e-9 else [f"prices this run at ${got:.4f}, the bill is ${truth:.4f}"]}

    res = three_ways(run_one, *variants.VARIANTS["build-production-agents/1"])
    for v in res.values():
        if "error" in v:
            v["accuracy"] = max(0.0, 1 - abs(v["error"]))
    return card_for("build-production-agents/1", "What does a ticket really cost?",
                    f"forecast for {TICKETS_PER_MONTH:,} tickets a month (the bill is ${truth * TICKETS_PER_MONTH:,.0f})",
                    res, "monthly", pct=False, money=True, extra=[("off by", "error", True)],
                    built="A cost function that prices all four usage counters at their own rates, so the forecast "
                          "matches the invoice.",
                    lesson="Cached tokens are most of an agent's input. Ignore them and you under-forecast by half; "
                           "price them like fresh input and you over-forecast and kill a good project.",
                    target=lambda v: abs(v.get("error", 1)) < 1e-9)


# =================================================================================================================
# Build production agents, Day 2: the triage loop under real stop reasons
# =================================================================================================================

BPA2_TICKETS = ["E01", "E07", "E02", "E05"]


def _dataset():
    rows = {}
    path = Path("evals/dataset.jsonl")
    for line in path.read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            rows[t["id"]] = t
    return rows


def moment_bpa2(live: bool, model: str) -> dict:
    from agentlab import fake, loop
    from agentlab.config import Settings
    from agentlab.fake import FakeClient
    from agentlab.run import triage
    from agentlab.store import Store

    data = _dataset()

    class StrictFake(FakeClient):
        def __init__(self, script):
            super().__init__(script)
            inner = self.messages

            class Checked:
                def create(_, **params):
                    check_request(params["messages"])
                    return inner.create(**params)
            self.messages = Checked()
            self.beta = type("Beta", (), {"messages": self.messages})()

    def script(row, trial):
        t, exp = row["ticket"], row["expect"]
        cat, pri = exp["category"][0], (exp["priority"] or ["P3"])[0]
        trunc = trial == 2 and row["id"] in ("E07", "E05")
        s = [fake.tools(("get_customer", {"email": t["from"]}), ("search_kb", {"query": t["subject"]}))]
        if trunc:
            cut = fake.tool("set_triage", ticket_id=t["id"], category=cat[:3])
            cut.stop_reason = "max_tokens"
            return s + [cut, fake.text("(should have stopped at the cut)")], cat[:3]
        s.append(fake.tool("set_triage", ticket_id=t["id"], category=cat, priority=pri))
        if trial == 1:
            s.append(fake.Response([fake.Block("text", text="Checking one more thing.")], "pause_turn"))
        return s + [fake.text(f"Triaged {t['id']}: {cat}, {pri}.")], None

    def trial_run(row, trial):
        sc, cut = script(row, trial)
        result, box = triage(row["ticket"], Settings(use_fallbacks=False), client=StrictFake(sc), store=Store())
        if cut is not None:
            if any(a.tool == "set_triage" and a.input.get("category") == cut for a in box.actions):
                return False, f"ran the half-written set_triage(category='{cut}') from a max_tokens turn"
            return (result.status == "truncated"), f"status {result.status}"
        triaged = [a for a in box.actions if a.tool == "set_triage"]
        if result.status != "done" or "Triaged" not in (result.final_text or ""):
            return False, f"stopped early ({result.status}: {result.final_text[:30]!r})"
        if not triaged or triaged[-1].input.get("category") != row["expect"]["category"][0]:
            return False, "the ticket wasn't triaged"
        return True, "done"

    def run_one(patch):
        with patched(loop, "run_agent", patch):
            per, failures = {}, []
            for tid in BPA2_TICKETS:
                oks = []
                for trial in range(K):
                    ok, why = attempt(lambda: trial_run(data[tid], trial))
                    oks.append(ok)
                    if not ok:
                        failures.append(f"{tid} run {trial + 1}: {why}")
                per[tid] = oks
            runs = [x for v in per.values() for x in v]
            return {"pass_at_1": sum(runs) / len(runs), "pass_hat_k": sum(all(v) for v in per.values()) / len(per),
                    "failures": failures[:6]}

    res = three_ways(run_one, *variants.VARIANTS["build-production-agents/2"])
    card = card_for("build-production-agents/2", "Does your agent survive a bad turn?",
                    f"pass^{K}: tickets triaged right {K} times out of {K}", res, "pass_hat_k", pct=True,
                    extra=[("pass@1 (one try)", "pass_at_1", True)],
                    built="A triage loop that handles every stop reason, sends parallel results in one message, and "
                          "hands off instead of acting on a cut-off call.",
                    lesson="The API rejects a loop that splits parallel tool results, and a max_tokens turn can hold a "
                           "half-written action. Both look fine in a demo and fail in week one.")
    if live:
        card["live"] = live_bpa2(model, data)
    return card


def live_bpa2(model: str, data: dict) -> dict:
    from agentlab import llm, loop
    from agentlab.config import Settings
    from agentlab.run import triage
    from agentlab.store import Store

    why = live_ready()
    if why:
        return {"skipped": why}
    budget = Budget(LIVE_BUDGET_USD * 2)

    class Metered:
        def __init__(self):
            self.real = llm.make_client()
            outer = self

            class M:
                def create(_, **params):
                    budget.check()
                    r = outer.real.messages.create(**params)
                    u = r.usage
                    budget.add(model, {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                                       "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                                       "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0})
                    return r
            self.messages = M()
            self.beta = type("Beta", (), {"messages": self.messages})()

    rows = {}
    for key, patch in (("before", variants.VARIANTS["build-production-agents/2"][0]), ("yours", None)):
        ok_n, notes = 0, []
        with patched(loop, "run_agent", patch):
            for tid in ("E01", "E07", "E02"):
                row = data[tid]

                def run():
                    s = Settings(model=model, use_fallbacks=False, max_turns=6, max_tokens=2048, max_cost_usd=0.05)
                    result, box = triage(row["ticket"], s, client=Metered(), store=Store())
                    cats = [a.input.get("category") for a in box.actions if a.tool == "set_triage"]
                    return bool(cats) and cats[-1] in row["expect"]["category"], f"{result.status}, category {cats[-1:] or 'none'}"
                try:
                    ok, note = attempt(run)
                except NotWritten:
                    ok, note = False, "not written yet"
                ok_n += ok
                if not ok:
                    notes.append(f"{tid}: {note}")
        rows[key] = {"passed": ok_n, "of": 3, "notes": notes[:3]}
    rows["note"] = ("A clean real run rarely hits a pause or a cut, so the naive draft often passes here too: that is "
                    "why the scripted runs above inject the stop reasons production eventually sends.")
    return {"model": model, **rows, "calls": budget.calls, "input_tokens": budget.input_tokens,
            "output_tokens": budget.output_tokens, "cost_usd": round(budget.spent, 5)}


# =================================================================================================================
# Build production agents, Day 3: retrieval that finds the right article
# =================================================================================================================

def moment_bpa3(live: bool, model: str) -> dict:
    from agentlab.kb import BM25, Chunk, load_chunks

    chunks = load_chunks()
    # The day someone pastes every release note into one help-centre page: a huge chunk that contains every word.
    dump = Chunk("changelog#all-releases", "Release notes, all versions", " ".join(c.title + " " + c.text for c in chunks) * 3)
    qs = [json.loads(x) for x in Path("evals/retrieval.jsonl").read_text().splitlines() if x.strip()]

    def recall(bm, k):
        got = [[c.id for c in bm.search(q["q"], k)] for q in qs]
        return sum(q["chunk"] in g for q, g in zip(qs, got)) / len(qs), got

    def run_one(patch):
        with patched(BM25, "search", patch):
            out = {}

            def run():
                out["clean3"], _ = recall(BM25(chunks), 3)
                out["recall"], out["got"] = recall(BM25(chunks + [dump]), 1)
                return True, ""
            ok, why = attempt(run)
            if not ok:
                return {"recall": 0.0, "clean3": 0.0, "failures": [why], "got": []}
            misses = [q["q"] for q, g in zip(qs, out["got"]) if q["chunk"] not in g]
            return {**out, "failures": [f"top hit wrong for: {m}" for m in misses[:3]]}

    res = three_ways(run_one, *variants.VARIANTS["build-production-agents/3"])
    example = None
    if res.get("before", {}).get("got") and res.get("yours", {}).get("got"):
        for q, b, y in zip(qs, res["before"]["got"], res["yours"]["got"]):
            if q["chunk"] not in b and q["chunk"] in y:
                example = {"question": q["q"], "before_top": b[:1], "yours_top": y[:1], "answer": q["chunk"]}
                break
    for v in res.values():
        v.pop("got", None)
    card = card_for("build-production-agents/3", "Does the agent find the right article?",
                    f"top hit right (recall@1) on {len(qs)} questions, after a 6,000-word changelog page lands in the help "
                    "centre", res, "recall", pct=True, extra=[("recall@3, clean help centre", "clean3", True)],
                    built="BM25 retrieval whose length normalisation and term saturation keep one giant page from "
                          "winning every query, measured with recall@k.",
                    lesson="Retrieval quality is measurable on its own, and k1 and b exist for exactly this: one long "
                           "page that mentions everything. An agent can't cite an article it never retrieved.",
                    target=lambda v: (v.get("recall") or 0) >= 0.6)
    if example:
        card["example"] = example
    return card


# =================================================================================================================
# The card
# =================================================================================================================

TITLES = {"agent-harnesses": "Agent harnesses", "build-production-agents": "Build production agents"}


def card_for(lab: str, title: str, metric: str, res: dict, key: str, *, pct: bool, built: str, lesson: str,
             extra: list | None = None, money: bool = False, target=None, gate: str | None = None) -> dict:
    course, day = lab.rsplit("/", 1)

    def val(v, k=key):
        if v.get("not_written") or (gate and k != gate and not v.get(gate)):
            return None
        return v.get(k)
    rows = {name: val(res.get(name, {})) for name in ("before", "ai", "yours")}
    yours = res.get("yours", {})
    if yours.get("not_written"):
        verdict = "Your version isn't written yet: the starting point's stub still raises NotImplementedError."
    else:
        ok = target(yours) if target else (yours.get(key) is not None and (val(yours) or 0) >= max(
            [x for x in (rows["before"], rows["ai"]) if x is not None] + [0]) and not yours.get("failures"))
        verdict = ("Yours beats both. " + lesson) if ok else "Not there yet: see what still fails below, then run lab moment again."
    return {"version": CARD_VERSION, "lab": lab, "course": TITLES.get(course, course), "day": int(day), "title": title,
            "metric": metric, "unit": "percent" if pct else ("usd" if money else "number"), "rows": rows,
            "extra": [{"label": lbl, "unit": "percent" if p else "number",
                       "rows": {n: val(res.get(n, {}), k) for n in ("before", "ai", "yours")}}
                      for lbl, k, p in (extra or [])],
            "failures": {n: res.get(n, {}).get("failures", []) for n in ("before", "ai", "yours")},
            "verdict": verdict, "built": built, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


MOMENTS = {
    "agent-harnesses/1": moment_harness1,
    "agent-harnesses/2": moment_harness2,
    "agent-harnesses/3": moment_harness3,
    "build-production-agents/1": moment_bpa1,
    "build-production-agents/2": moment_bpa2,
    "build-production-agents/3": moment_bpa3,
}
LIVE = {"agent-harnesses/1", "build-production-agents/2"}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in MOMENTS:
        print(json.dumps({"error": "no moment for this lab yet", "labs": sorted(MOMENTS)}))
        return 2
    lab = argv[0]
    live = "--live" in argv
    model = argv[argv.index("--model") + 1] if "--model" in argv else LIVE_MODEL
    if live and lab not in LIVE:
        live = False
    os.chdir(os.environ.get("LAB_REPO", os.getcwd()))
    try:
        card = MOMENTS[lab](live, model)
    except (ImportError, SyntaxError) as e:   # the learner's file doesn't import: say so, don't dump a traceback
        print(json.dumps({"error": f"your code doesn't import yet: {type(e).__name__}: {e}. Run lab check to see where."}))
        return 1
    print(json.dumps(card))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
