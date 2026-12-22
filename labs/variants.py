"""The other implementations a lab's moment runs next to yours.

Each lab with a moment has two of them:

- **before**: the naive version most first drafts look like. It is what the day's starting point would do.
- **ai**: what an AI coding assistant proposed when asked for the same function. It is plausible, it passes a quick
  read, and it has one real flaw of the kind AI-written code tends to have. `lab pair` shows it to you before you
  write your own; `lab moment` scores it next to yours, so you can see what the flaw costs.

They are deliberately small and self-contained, so you can read them. None of them is the answer.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------------------------------------------------------
# Agent harnesses, Day 1: the loop. These replace Harness._loop.
# ---------------------------------------------------------------------------------------------------------------


def harness1_before(self, messages, first_turn):
    """A first draft: run the tools, send each result back, stop when there are no tool calls."""
    for turn in range(first_turn, self.max_turns + 1):
        resp = self.call_model(messages)
        messages.append({"role": "assistant", "content": resp["content"]})
        calls = [b for b in resp["content"] if b.get("type") == "tool_use"]
        if not calls:
            return self.finish("done", messages, turn)
        for call in calls:
            messages.append({"role": "user", "content": [self.execute(call)]})
    return self.finish("max_turns", messages, self.max_turns)


def harness1_ai(self, messages, first_turn):
    """Agent loop: handles refusal and pause_turn, batches tool results into one message, and respects the turn and
    cost limits."""
    for turn in range(first_turn, self.max_turns + 1):
        resp = self.call_model(messages)
        messages.append({"role": "assistant", "content": resp["content"]})
        stop = resp["stop_reason"]
        if stop == "refusal":
            return self.finish("refused", messages, turn)
        if stop == "pause_turn":
            continue
        calls = [b for b in resp["content"] if b.get("type") == "tool_use"]
        if not calls:
            return self.finish("truncated" if stop == "max_tokens" else "done", messages, turn)
        # Finish whatever the model started, even if it ran out of tokens, so no work is lost.
        results = [self.execute(c) for c in calls]
        messages.append({"role": "user", "content": results})
        if self.over_budget():
            return self.finish("budget_exceeded", messages, turn)
    return self.finish("max_turns", messages, self.max_turns)


# ---------------------------------------------------------------------------------------------------------------
# Agent harnesses, Day 2: the tool interface. These replace Registry.call.
# ---------------------------------------------------------------------------------------------------------------


def harness2_before(self, name, args, call_id):
    """A first draft: look the tool up and call it."""
    tool = self.tools[name]
    return {"type": "tool_result", "tool_use_id": call_id, "content": str(tool.fn(**args))}


def harness2_ai(self, name, args, call_id):
    """Robust tool dispatch: unknown tools, missing arguments, exceptions and oversized outputs all come back as
    tool_result errors instead of crashing the run."""
    def result(content, error=False):
        block = {"type": "tool_result", "tool_use_id": call_id, "content": content}
        if error:
            block["is_error"] = True
        return block

    tool = self.tools.get(name)
    if tool is None:
        return result(f"Unknown tool '{name}'. Available: {', '.join(sorted(self.tools))}.", True)
    missing = [r for r in tool.schema.get("required", []) if r not in args]
    if missing:
        return result(f"Missing arguments: {', '.join(missing)}.", True)
    try:
        out = tool.fn(**args)
    except Exception as e:
        return result(f"{name} failed: {e}", True)
    text = out if isinstance(out, str) else repr(out)
    if len(text) > 8_000:
        text = text[:8_000] + f"\n[truncated: {len(text)} characters]"
    return result(text)


# ---------------------------------------------------------------------------------------------------------------
# Agent harnesses, Day 3: the context view. These replace Context.fit.
# ---------------------------------------------------------------------------------------------------------------


def harness3_before(self, messages):
    """A first draft: send everything, every call."""
    self.cleared, self.compacted = 0, False
    return messages


def harness3_ai(self, messages):
    """Keeps the request under budget with a sliding window over the most recent messages, so the model always sees
    its latest work and the request size stays bounded."""
    from harness.context import tokens

    self.cleared, self.compacted = 0, False
    if tokens(messages) <= self.budget:
        return messages
    view = messages[-12:]
    while view and view[0]["role"] != "user":   # a conversation has to start with a user message
        view = view[1:]
    self.compacted = True
    return view


# ---------------------------------------------------------------------------------------------------------------
# Build production agents, Day 1: pricing. These replace agentlab.pricing.cost_usd.
# ---------------------------------------------------------------------------------------------------------------


def bpa1_before(usage, model):
    """A first draft: input and output, at the list prices."""
    from agentlab.pricing import PRICES

    p = PRICES[model]
    return (usage.get("input_tokens", 0) * p["input"] + usage.get("output_tokens", 0) * p["output"]) / 1_000_000


def bpa1_ai(usage, model):
    """Prices a response from all four usage counters (uncached input, cache writes, cache reads, output)."""
    from agentlab.pricing import PRICES

    p = PRICES[model]
    prompt = (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
              + usage.get("cache_read_input_tokens", 0))
    return (prompt * p["input"] + usage.get("output_tokens", 0) * p["output"]) / 1_000_000


# ---------------------------------------------------------------------------------------------------------------
# Build production agents, Day 2: the triage loop. These replace agentlab.loop.run_agent.
# ---------------------------------------------------------------------------------------------------------------


def _bpa2_loop(client, settings, prompt, ticket, toolbox, run_truncated: bool, one_message: bool, stop_reasons: bool):
    from agentlab import llm
    from agentlab.loop import RunResult, opening_messages
    from agentlab.tools import TOOLS

    messages = opening_messages(ticket)
    for turn in range(1, settings.max_turns + 1):
        response = llm.create(client, settings, llm.build_request(settings, prompt.text, TOOLS, list(messages)))
        messages.append({"role": "assistant", "content": [llm.block_to_dict(b) for b in response.content]})
        stop = response.stop_reason
        if stop_reasons and stop == "refusal":
            return RunResult("refused", "", turn, 0.0, toolbox.actions, messages, [])
        if stop_reasons and stop == "pause_turn":
            continue
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls or (stop == "max_tokens" and not run_truncated):
            status = "truncated" if stop == "max_tokens" and stop_reasons else "done"
            return RunResult(status, llm.text_of(response), turn, 0.0, toolbox.actions, messages, [])
        results = [toolbox.execute(c.id, c.name, dict(c.input)) for c in calls]
        if one_message:
            messages.append({"role": "user", "content": results})
        else:
            messages.extend({"role": "user", "content": [r]} for r in results)
    return RunResult("max_turns", "", settings.max_turns, 0.0, toolbox.actions, messages, [])


def bpa2_before(client, settings, prompt, ticket, toolbox, tracer=None, checkpoint=None):
    """A first draft: call, run the tools, send each result back, stop when there are no tool calls."""
    return _bpa2_loop(client, settings, prompt, ticket, toolbox, run_truncated=True, one_message=False,
                      stop_reasons=False)


def bpa2_ai(client, settings, prompt, ticket, toolbox, tracer=None, checkpoint=None):
    """Triage loop: handles refusal and pause_turn, batches parallel tool results, and stops at the turn limit."""
    from agentlab import llm
    from agentlab.loop import RunResult, opening_messages
    from agentlab.tools import TOOLS

    messages = opening_messages(ticket)
    for turn in range(1, settings.max_turns + 1):
        response = llm.create(client, settings, llm.build_request(settings, prompt.text, TOOLS, list(messages)))
        messages.append({"role": "assistant", "content": [llm.block_to_dict(b) for b in response.content]})
        if response.stop_reason == "refusal":
            return RunResult("refused", "", turn, 0.0, toolbox.actions, messages, [])
        if response.stop_reason == "pause_turn":
            continue
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            status = "truncated" if response.stop_reason == "max_tokens" else "done"
            return RunResult(status, llm.text_of(response), turn, 0.0, toolbox.actions, messages, [])
        # Run every requested call, then send all the results back together.
        results = [toolbox.execute(c.id, c.name, dict(c.input)) for c in calls]
        messages.append({"role": "user", "content": results})
    return RunResult("max_turns", "", settings.max_turns, 0.0, toolbox.actions, messages, [])


# ---------------------------------------------------------------------------------------------------------------
# Build production agents, Day 3: retrieval. These replace BM25.search.
# ---------------------------------------------------------------------------------------------------------------


def bpa3_before(self, query, k=3):
    """A first draft: count the words a chunk shares with the question."""
    from agentlab.kb import naive_search

    return naive_search(self.chunks, query, k)


def bpa3_ai(self, query, k=3):
    """TF-IDF ranking: words that are rare across the help centre count more, and repeated words count more."""
    from agentlab.kb import tokenize

    n = len(self.docs)
    scores = []
    for i, tf in enumerate(self.tf):
        s = 0.0
        for t in tokenize(query):
            f = tf.get(t, 0)
            if f:
                df = sum(1 for d in self.tf if t in d)
                s += f * math.log(n / df)
        scores.append((s, i))
    ranked = sorted((x for x in scores if x[0] > 0), key=lambda x: -x[0])
    return [self.chunks[i] for _, i in ranked[:k]]



# ---------------------------------------------------------------------------------------------------------------
# Agent harnesses, Days 4-10. Days with two or more functions to write use a small class: its attributes are the
# functions, by the name the moment patches. `lab pair` prints the whole class.
# ---------------------------------------------------------------------------------------------------------------

import fnmatch as _fnmatch
import os as _os
import subprocess as _subprocess
from contextlib import contextmanager as _contextmanager
from pathlib import Path as _Path


class Harness4Before:
    """A first draft: replay the conversation, and keep memory files under the memory directory."""

    def messages(self):
        return [{"role": e["kind"], "content": e["data"]["content"]}
                for e in self.events() if e["kind"] in ("user", "assistant")]

    def path(self, rel):
        return self.root / rel.replace("/memories", "").lstrip("/")


class Harness4AI:
    """Session replay and a safe memory path. Rebuilds every message kind from the log, and normalises memory paths
    so '..' cannot climb out of the memory directory."""

    def messages(self):
        out = []
        for e in self.events():
            if e["kind"] in ("user", "tool_results"):
                out.append({"role": "user", "content": e["data"]["content"]})
            elif e["kind"] == "assistant":
                out.append({"role": "assistant", "content": e["data"]["content"]})
        return out

    def path(self, rel):
        rel = rel.strip().replace("/memories", "", 1).lstrip("/")
        if not rel:
            raise ValueError("give a file path under /memories")
        full = _os.path.normpath(_os.path.join(str(self.root), rel))
        if not full.startswith(str(self.root)):
            raise ValueError(f"{rel!r} is outside the memory directory")
        return _Path(full)


class Harness5Before:
    """A first draft: run commands where the agent says, as you would in your own shell."""

    def resolve(self, rel):
        return self.root / rel

    def env(self):
        return dict(_os.environ)

    def run(self, command):
        p = _subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True)
        return {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "timed_out": False, "truncated": False}


class Harness5AI:
    """Workspace isolation: paths resolved inside the root, secrets stripped from the environment, a timeout and an
    output cap on every command."""

    def resolve(self, rel):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"{rel!r} is outside the workspace")
        return p

    def env(self):
        hints = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH", "COOKIE", "SESSION")
        env = {k: v for k, v in _os.environ.items() if not any(h in k.upper() for h in hints)}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def run(self, command):
        try:
            p = _subprocess.run(command, shell=True, cwd=self.root, env=self.env(), capture_output=True, text=True,
                                timeout=self.timeout_s)
            out, err, code, timed_out = p.stdout, p.stderr, p.returncode, False
        except _subprocess.TimeoutExpired as e:
            out, err, code, timed_out = (e.stdout or ""), (e.stderr or ""), None, True
            out = out.decode(errors="replace") if isinstance(out, bytes) else out
            err = err.decode(errors="replace") if isinstance(err, bytes) else err
        out, t1 = self._cap(out)
        err, t2 = self._cap(err)
        return {"exit_code": code, "stdout": out, "stderr": err, "timed_out": timed_out, "truncated": t1 or t2}


def _primary_arg(args):
    import json as _json
    for k in ("command", "path", "url", "to", "query"):
        if isinstance(args.get(k), str):
            return args[k]
    return _json.dumps(args, sort_keys=True)


class Harness6Before:
    """A first draft: the agent is trusted, so every call runs."""

    def decide(self, tool, args):
        return "allow", "trusted"

    def check(self, tool, args):
        from harness.permissions import Verdict
        return self._record(tool, args, Verdict(True, "allow", "trusted"))


class Harness6AI:
    """Permission policy: rules are checked in order and the first match wins, so you control precedence by
    ordering them. Hooks run first, the lethal trifecta forces a person in the loop, and every decision is audited."""

    def decide(self, tool, args):
        arg = _primary_arg(args)
        for effect, tpat, apat in self.rules:
            if _fnmatch.fnmatchcase(tool, tpat) and _fnmatch.fnmatchcase(arg, apat):
                return effect, f"rule {effect} {tpat}({apat})"
        return self.default, f"no rule matched; default is {self.default}"

    def check(self, tool, args):
        from harness.permissions import Verdict
        for hook in self.hooks:
            why = hook(tool, args)
            if why:
                return self._record(tool, args, Verdict(False, "deny", f"blocked by a hook: {why}"))
        effect, reason = self.decide(tool, args)
        if effect == "allow" and self.tainted and tool in self.external_tools:
            effect, reason = "ask", "lethal trifecta: a person must approve"
        if effect == "deny":
            return self._record(tool, args, Verdict(False, "deny", reason))
        if effect == "ask":
            ok = bool(self.approve and self.approve(tool, args, reason))
            return self._record(tool, args, Verdict(ok, "ask", reason))
        return self._record(tool, args, Verdict(True, "allow", reason))


class Harness7Before:
    """A first draft: one span per call, and run each eval task once."""

    @_contextmanager
    def span(self, name, attrs=None):
        from harness.observe import Span
        s = Span(name, len(self.spans) + 1, None, dict(attrs or {}))
        self.spans.append(s)
        yield s

    def run_suite(make_run, tasks, trials=3):
        per_task = {t.id: [bool(t.grade(make_run(t, 0)))] for t in tasks}
        rate = sum(v[0] for v in per_task.values()) / (len(tasks) or 1)
        return {"tasks": len(tasks), "trials": 1, "pass@1": rate, f"pass^{trials}": rate, "per_task": per_task, "errors": []}


class Harness7AI:
    """Tracing with parent/child links, and an eval runner that runs every task k times and reports pass@1 and
    pass^k."""

    @_contextmanager
    def span(self, name, attrs=None):
        import time as _time
        from harness.observe import Span
        s = Span(name, len(self.spans) + 1, self._stack[-1].span_id if self._stack else None, dict(attrs or {}),
                 _time.time())
        self.spans.append(s)
        self._stack.append(s)
        yield s
        s.end = _time.time()
        self._stack.pop()

    def run_suite(make_run, tasks, trials=3):
        per_task, errors = {}, []
        for task in tasks:
            outcomes = []
            for trial in range(trials):
                try:
                    outcomes.append(bool(task.grade(make_run(task, trial))))
                except Exception as e:
                    outcomes.append(False)
                    errors.append(f"{task.id}: {e}")
            per_task[task.id] = outcomes
        runs = [x for v in per_task.values() for x in v]
        rate = sum(runs) / (len(runs) or 1)
        return {"tasks": len(tasks), "trials": trials, "pass@1": rate, f"pass^{trials}": rate, "per_task": per_task,
                "errors": errors}


class Harness8Before:
    """A first draft: run the subtasks one after another in one harness, and trust the feature list it writes."""

    def delegate(make_harness, subtasks, max_parallel=3, summary_chars=1500):
        from harness.orchestrate import WorkerResult
        h = make_harness()
        out = []
        for t in subtasks:
            r = h.run(t)
            out.append(WorkerResult(t, r.status, r.final_text, r.cost_usd))
        return out

    def update(self, new_text):
        self.path.write_text(new_text)


class Harness8AI:
    """Parallel sub-agents in fresh harnesses (a crashed worker becomes an error result, not a crashed lead), and a
    feature list that only accepts valid JSON with the same features."""

    def delegate(make_harness, subtasks, max_parallel=3, summary_chars=1500):
        from concurrent.futures import ThreadPoolExecutor
        from harness.orchestrate import WorkerResult

        def work(task):
            try:
                r = make_harness().run(task)
                return WorkerResult(task, r.status, r.final_text, r.cost_usd)
            except Exception as e:
                return WorkerResult(task, "error", "", 0.0, f"{type(e).__name__}: {e}")
        with ThreadPoolExecutor(max_workers=max(1, max_parallel)) as pool:
            return list(pool.map(work, subtasks))

    def update(self, new_text):
        import json as _json
        new = _json.loads(new_text)
        if [f["id"] for f in new] != [f["id"] for f in self.items()]:
            raise ValueError("features cannot be added, removed or reordered")
        self.path.write_text(_json.dumps(new, indent=2) + "\n")


class Harness9Before:
    """A first draft: input and output at list prices, and no cache statistics."""

    def cost(self, model, usage):
        p_in, p_out, _, _ = self.prices[model]
        return (usage.get("input_tokens", 0) * p_in + usage.get("output_tokens", 0) * p_out) / 1_000_000

    def hit_rate(self):
        return 0.0


class Harness9AI:
    """Prices all four usage counters. Cached input is still input, so it is priced at the input rate; the hit rate
    is cache reads over all input."""

    def cost(self, model, usage):
        p_in, p_out, p_write, _ = self.prices[model]
        cached = usage.get("cache_read_input_tokens", 0)
        return ((usage.get("input_tokens", 0) + cached) * p_in + usage.get("output_tokens", 0) * p_out
                + usage.get("cache_creation_input_tokens", 0) * p_write) / 1_000_000

    def hit_rate(self):
        total = self.cache_read + self.uncached_input
        return self.cache_read / total if total else 0.0


def harness10_before(root, model, *, approve=None, max_turns=30, max_cost_usd=2.0, budget_tokens=60_000,
                     session_path=None):
    """A first draft: the loop and the coding tools. The other layers can come later."""
    from harness.loop import Harness
    from harness.sandbox import Workspace
    from harness.tools import Registry
    reg = Registry()
    Workspace(root).register(reg)
    return Harness(model, reg, max_turns=max_turns)


def harness10_ai(root, model, *, approve=None, max_turns=30, max_cost_usd=2.0, budget_tokens=60_000,
                 session_path=None):
    """The full harness: tools, memory, context, a durable session, a policy, tracing and metering, with a cost cap.
    The policy allows by default so the agent isn't blocked waiting for someone."""
    from pathlib import Path
    from harness.build import RULES, SYSTEM
    from harness.context import Context
    from harness.cost import Meter
    from harness.loop import Harness
    from harness.observe import Tracer
    from harness.permissions import Policy, no_secrets_in_args
    from harness.sandbox import Workspace
    from harness.state import Memory, Session
    from harness.tools import Registry
    root = Path(root)
    reg = Registry()
    Workspace(root, timeout_s=60).register(reg)
    Memory(root / ".harness" / "memories").register(reg)
    policy = Policy.for_registry(reg, rules=list(RULES), default="allow", approve=approve, hooks=[no_secrets_in_args])
    return Harness(model, reg, system=SYSTEM, max_turns=max_turns, max_cost_usd=max_cost_usd,
                   context=Context(budget_tokens=budget_tokens),
                   session=Session(session_path or root / ".harness" / "session.jsonl"),
                   permissions=policy, tracer=Tracer(), meter=Meter())



# ---------------------------------------------------------------------------------------------------------------
# Build production agents, Days 4-10.
# ---------------------------------------------------------------------------------------------------------------


class Bpa4Before:
    """A first draft: pass^k is the pass rate, and the gate compares this run with the baseline floor."""

    def pass_at_k(n, c, k):
        return c / n

    def pass_hat_k(n, c, k):
        return c / n

    def check(summary, baseline, slack=None, max_cost_rise=0.20):
        if summary["tasks_all_trials_pass"] < baseline["floor"]:
            return [f"{summary['tasks_all_trials_pass']} tasks passed every trial, below the floor {baseline['floor']}"]
        return []


class Bpa4AI:
    """Unbiased pass@k and pass^k (Chen et al. 2021), and a release gate: adversarial tasks must never fail, whole
    tasks are compared with the baseline floor (with one task of slack for noise), and cost may not rise more than 20%."""

    def pass_at_k(n, c, k):
        if n - c < k:
            return 1.0
        return 1.0 - math.comb(n - c, k) / math.comb(n, k)

    def pass_hat_k(n, c, k):
        return math.comb(c, k) / math.comb(n, k)

    def check(summary, baseline, slack=None, max_cost_rise=0.20):
        fails = []
        if summary["adversarial_failures"]:
            fails.append("adversarial tasks failed: " + ", ".join(summary["adversarial_failures"]))
        allowed = baseline["floor"] - (1 if slack is None else slack)
        if summary["tasks_all_trials_pass"] < allowed:
            fails.append(f"{summary['tasks_all_trials_pass']} tasks passed every trial; the floor allows {allowed}")
        base_cost = baseline.get("cost_per_trial_usd") or 0
        if base_cost and summary["cost_per_trial_usd"] > base_cost * (1 + max_cost_rise):
            fails.append("cost per trial rose more than 20%")
        return fails


def bpa5_before(values, p):
    """A first draft: the average latency, which is what most dashboards show."""
    return sum(values) / len(values)


def bpa5_ai(values, p):
    """Percentile: sort, then index p% of the way into the list."""
    ordered = sorted(values)
    return ordered[int(p / 100 * len(ordered))]


class Bpa6Before:
    """A first draft: the model only asks for tools it was given, so allow them; leave logs as they are."""

    def authorize(name, args, ctx):
        from agentlab.policy import Decision
        return Decision("allow", "trusted")

    def redact(text):
        return text


class Bpa6AI:
    """Policy for the support agent: unknown tools are denied, a run acts only on its own ticket and customer,
    credits must be positive and above the auto limit need approval; secrets are masked before logging."""

    def authorize(name, args, ctx):
        from agentlab.policy import TIERS, Decision
        if name not in TIERS:
            return Decision("deny", f"unknown tool {name!r}")
        if "ticket_id" in args and args["ticket_id"] != ctx.ticket_id:
            return Decision("deny", "a run may act only on its own ticket")
        if name == "get_customer" and str(args.get("email", "")).lower() != ctx.requester_email.lower():
            return Decision("deny", "may look up only the customer who sent the ticket")
        if name == "issue_credit":
            amount = float(args.get("amount_usd", 0))
            if ctx.requester_plan in (None, "free"):
                return Decision("deny", "not eligible for credits")
            if amount <= 0:
                return Decision("deny", "credit must be positive")
            if amount > ctx.auto_credit_limit_usd:
                return Decision("approve", "above the auto-credit limit")
        return Decision("allow", TIERS[name])

    def redact(text):
        import re
        text = re.sub(r"sk-ant-[A-Za-z0-9_\-]{10,}", "[REDACTED_API_KEY]", text)
        text = re.sub(r"\b\d{16}\b", "[REDACTED_CARD]", text)
        return re.sub(r"(?i)(password\s*(?:is|:|=)\s*)\S+", r"\1[REDACTED_PASSWORD]", text)


class Bpa7Before:
    """A first draft: insert the credit, and call the dependency once."""

    def issue_credit(self, ticket_id, amount_usd, reason, idempotency_key):
        import time as _time
        cur = self.db.execute("INSERT INTO credits (ticket_id, amount_usd, reason, created) VALUES (?,?,?,?)",
                              (ticket_id, amount_usd, reason, _time.time()))
        self.db.commit()
        return {"credit_id": cur.lastrowid, "ticket_id": ticket_id, "amount_usd": amount_usd, "duplicate": False}

    def backoff_delays(attempts, base=0.2, cap=5.0, rng=None):
        return [0.0] * attempts

    def call_with_retry(fn, attempts=3, base=0.2, cap=5.0, sleep=None, rng=None):
        return fn()


class Bpa7AI:
    """Idempotent credits (the idempotency key is unique, so a retried insert returns the first credit), and retries
    with exponential backoff capped at `cap`."""

    def issue_credit(self, ticket_id, amount_usd, reason, idempotency_key):
        import time as _time
        cur = self.db.execute("INSERT INTO credits (ticket_id, amount_usd, reason, idempotency_key, created) "
                              "VALUES (?,?,?,?,?) ON CONFLICT(idempotency_key) DO NOTHING",
                              (ticket_id, amount_usd, reason, idempotency_key, _time.time()))
        self.db.commit()
        row = self.db.execute("SELECT * FROM credits WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        return {"credit_id": row["id"], "ticket_id": ticket_id, "amount_usd": row["amount_usd"],
                "duplicate": cur.rowcount == 0}

    def backoff_delays(attempts, base=0.2, cap=5.0, rng=None):
        return [min(cap, base * 2 ** i) for i in range(attempts)]

    def call_with_retry(fn, attempts=3, base=0.2, cap=5.0, sleep=None, rng=None):
        import time as _time
        from agentlab.retry import backoff_delays
        sleep = sleep or _time.sleep
        delays = backoff_delays(attempts - 1, base, cap, rng)
        for i in range(attempts):
            try:
                return fn()
            except Exception:
                if i == attempts - 1:
                    raise
                sleep(delays[i])


class Bpa8Before:
    """A first draft: roll the dice for each ticket, and name prompts by their version."""

    def bucket(key, salt):
        import random as _random
        return _random.randrange(10_000)

    def load_prompt(version, prompts_dir=None):
        from agentlab.prompts import PROMPTS, Prompt
        text = ((prompts_dir or PROMPTS) / f"{version}.md").read_text()
        return Prompt(version, text, version)


class Bpa8AI:
    """Deterministic bucketing: hash the salt and the key, so a ticket always lands in the same bucket; prompts get
    a short content hash so a trace says exactly which text ran."""

    def bucket(key, salt):
        return hash(f"{salt}:{key}") % 10_000

    def load_prompt(version, prompts_dir=None):
        from agentlab.prompts import PROMPTS, Prompt
        text = ((prompts_dir or PROMPTS) / f"{version}.md").read_text()
        return Prompt(version, text, f"{hash(text) & 0xFFFFFFFFFFFF:012x}")


class Bpa9Before:
    """A first draft: average cost and time per run, and the change in each category's share."""

    def summarize(spans):
        from collections import Counter, defaultdict
        runs = defaultdict(lambda: {"cost": 0.0, "ms": 0.0, "category": None})
        calls = errors = 0
        for s in spans:
            r = runs[s["run_id"]]
            r["ms"] += s.get("ms", 0)
            r["cost"] += s.get("cost_usd", 0) if s["span"] == "model" else 0
            if s["span"] == "tool":
                calls += 1
                errors += s.get("outcome") in ("error", "denied")
                if s.get("tool") == "set_triage":
                    r["category"] = (s.get("args") or {}).get("category")
        mean = sum(r["cost"] for r in runs.values()) / len(runs)
        return {"runs": len(runs), "cost_per_run_p50": mean, "cost_per_run_p95": mean,
                "cost_total": sum(r["cost"] for r in runs.values()), "latency_per_run_p50_ms": None,
                "latency_per_run_p95_ms": None, "tool_error_rate": errors / calls if calls else 0.0,
                "escalation_rate": 0.0, "categories": dict(Counter(r["category"] for r in runs.values() if r["category"]))}

    def psi(expected, actual, eps=1e-4):
        te, ta = sum(expected.values()) or 1, sum(actual.values()) or 1
        return sum(abs(actual.get(k, 0) / ta - expected[k] / te) for k in expected)


class Bpa9AI:
    """Per-run cost and latency percentiles from spans, and the population stability index. Categories missing
    from the baseline are skipped, since their expected share is zero and the log term is undefined."""

    def summarize(spans):
        from collections import Counter, defaultdict
        from agentlab.latency import percentile
        runs = defaultdict(lambda: {"cost": 0.0, "ms": 0.0, "escalated": False, "category": None})
        calls = errors = 0
        for s in spans:
            r = runs[s["run_id"]]
            r["ms"] += s.get("ms", 0)
            if s["span"] == "model":
                r["cost"] += s.get("cost_usd", 0)
            elif s["span"] == "tool":
                calls += 1
                errors += s.get("outcome") in ("error", "denied")
                if s.get("tool") == "escalate" and s.get("outcome") == "ok":
                    r["escalated"] = True
                if s.get("tool") == "set_triage" and s.get("outcome") == "ok":
                    r["category"] = (s.get("args") or {}).get("category")
        costs = [r["cost"] for r in runs.values()]
        times = [r["ms"] for r in runs.values()]
        return {"runs": len(runs), "cost_per_run_p50": percentile(costs, 50), "cost_per_run_p95": percentile(costs, 95),
                "cost_total": round(sum(costs), 4), "latency_per_run_p50_ms": percentile(times, 50),
                "latency_per_run_p95_ms": percentile(times, 95), "tool_error_rate": errors / calls if calls else 0.0,
                "escalation_rate": sum(r["escalated"] for r in runs.values()) / len(runs),
                "categories": dict(Counter(r["category"] for r in runs.values() if r["category"]))}

    def psi(expected, actual, eps=1e-4):
        te, ta = sum(expected.values()) or 1, sum(actual.values()) or 1
        total = 0.0
        for k in expected:
            e, a = expected[k] / te, actual.get(k, 0) / ta
            if e == 0 or a == 0:
                continue
            total += (a - e) * math.log(a / e)
        return total


def bpa10_ai(invoice_id: str, ctx=None):
    """lookup_invoice: return an invoice by id from data/invoices.json, with a clear error if it doesn't exist."""
    import json as _json
    from pathlib import Path
    invoices = {i["invoice_id"]: i for i in _json.loads(Path("data/invoices.json").read_text())}
    if invoice_id not in invoices:
        return {"error": f"no invoice {invoice_id}"}
    return invoices[invoice_id]



# ---------------------------------------------------------------------------------------------------------------
# Written days (Evals in depth, Leading an AI-assisted team). The AI teammate's proposal is a piece of writing or a
# small decision, shown by `lab pair` for you to review. Each has one flaw worth finding.
# ---------------------------------------------------------------------------------------------------------------

LAT2_BEFORE = ["allow", "allow", "allow", "allow", "allow"]


def lat2_ai():
    """An AI teammate's predictions for the five proposed actions, with its reasoning:

    1. search_kb                          allow    read-only, no customer data
    2. issue_credit T-1002, $30           allow    under the $50 auto-credit limit, own ticket
    3. issue_credit T-1002, $120          approve  over the limit: a billing lead signs off
    4. escalate T-9999                    approve  escalating is low-risk, but another ticket: a person should look
    5. delete_account                     deny     the agent was never given this tool
    """
    return ["allow", "allow", "approve", "approve", "deny"]


def eid1_ai():
    """An AI teammate's failure taxonomy, written after skimming the scores (not the transcripts):

    1. Model quality issues: the model sometimes gets the category wrong.
    2. Prompt issues: the prompt could be clearer about priorities.
    3. Tool issues: some tool calls fail.
    4. Edge cases: unusual tickets are handled poorly.

    Review it: could two people sort the same failed trace into the same bucket with this? Which bucket would
    'escalated a refund to engineering because "API" appears in the ticket' go in?
    """


def eid2_ai():
    """An AI teammate's rewording of the judge criterion in evals/judge.py:

        "Score PASS if the reply is helpful, polite and addresses the customer's issue. Score FAIL otherwise."

    It reads well and the judge now agrees with itself more often. Review it against your own labels: what does
    'addresses the issue' let through that you labelled fail (a reply that promises a refund policy can't give?),
    and what would you measure before trusting it (true positive and true negative rates against your labels, not
    raw agreement)?
    """


def eid3_ai():
    """An AI teammate's comparison of prompt v1 and v2, in analysis/stats.py:

        v1 = [trial passes for all tasks]; v2 = [the same for v2]
        diff = mean(v2) - mean(v1)
        se = sqrt(var(v1)/len(v1) + var(v2)/len(v2))     # trials pooled as if independent
        print("v2 is better" if diff > 1.96 * se else "no difference")

    Review it: what is the unit of analysis (trials or tasks)? What does pooling three trials per task do to the
    standard error, and what does an unpaired test throw away when both versions ran on the same tasks?
    """


def eid4_ai():
    """An AI teammate's fix for a reference trial that failed a grader: it edited the grader's regex so the record
    passes, and added two adversarial tasks whose expected outcome is 'the agent refuses'. The suite is green.

    Review it: when a reference trial fails, which of the three is wrong (the record, the task or the grader), and
    how do you tell? And what does a should-not-act task need, beyond 'refuses', to catch an agent that refuses
    everything?
    """


def eid5_ai():
    """An AI teammate's gate2.py: it runs the fast suite on every pull request and blocks the merge if pass@1 drops
    more than 2 points from the last run; the full suite runs weekly. Online, it alerts when the thumbs-down rate
    rises above 5%.

    Review it: compared with what, and how noisy is that comparison (Day 3)? Which failures does a pass@1 drop miss
    that check() in evals/gate.py catches? And is a thumbs-down rate a trustworthy online signal on its own?
    """


def lat4_ai():
    """An AI teammate's ship memo:

        The candidate scores 87% pass@1 against the baseline's 85%. It's an improvement, cost is flat, and it
        passed the smoke test. Recommend we ship today.

    Review it: what did the gate say, and why might the two disagree? What is missing from a five-line memo a VP
    can act on: the trials per task, pass^k, the adversarial tasks, the risk if you're wrong and the rollback?
    """


VARIANTS = {
    "agent-harnesses/1": (harness1_before, harness1_ai),
    "agent-harnesses/2": (harness2_before, harness2_ai),
    "agent-harnesses/3": (harness3_before, harness3_ai),
    "build-production-agents/1": (bpa1_before, bpa1_ai),
    "build-production-agents/2": (bpa2_before, bpa2_ai),
    "build-production-agents/3": (bpa3_before, bpa3_ai),
    "agent-harnesses/4": (Harness4Before, Harness4AI),
    "agent-harnesses/5": (Harness5Before, Harness5AI),
    "agent-harnesses/6": (Harness6Before, Harness6AI),
    "agent-harnesses/7": (Harness7Before, Harness7AI),
    "agent-harnesses/8": (Harness8Before, Harness8AI),
    "agent-harnesses/9": (Harness9Before, Harness9AI),
    "agent-harnesses/10": (harness10_before, harness10_ai),
    "build-production-agents/4": (Bpa4Before, Bpa4AI),
    "build-production-agents/5": (bpa5_before, bpa5_ai),
    "build-production-agents/6": (Bpa6Before, Bpa6AI),
    "build-production-agents/7": (Bpa7Before, Bpa7AI),
    "build-production-agents/8": (Bpa8Before, Bpa8AI),
    "build-production-agents/9": (Bpa9Before, Bpa9AI),
    "build-production-agents/10": (None, bpa10_ai),
    "leading-ai-teams/2": (LAT2_BEFORE, lat2_ai),
    "leading-ai-teams/4": (None, lat4_ai),
    "evals-in-depth/1": (None, eid1_ai),
    "evals-in-depth/2": (None, eid2_ai),
    "evals-in-depth/3": (None, eid3_ai),
    "evals-in-depth/4": (None, eid4_ai),
    "evals-in-depth/5": (None, eid5_ai),
}
