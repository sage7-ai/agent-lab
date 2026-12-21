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


VARIANTS = {
    "agent-harnesses/1": (harness1_before, harness1_ai),
    "agent-harnesses/2": (harness2_before, harness2_ai),
    "agent-harnesses/3": (harness3_before, harness3_ai),
    "build-production-agents/1": (bpa1_before, bpa1_ai),
    "build-production-agents/2": (bpa2_before, bpa2_ai),
    "build-production-agents/3": (bpa3_before, bpa3_ai),
}
