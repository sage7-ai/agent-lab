"""Day 10: run the org on your own models, behind a gateway, and measure the trade-off.

    python -m org.gateway                  # sweep each role's candidate models, choose the cheapest mix that passes,
                                           # then run the suite on it next to all-cloud and the reference mix
    python -m org.gateway --trials 5

The org doesn't change: the same charter, briefs, ledger, guard and eval suite (Days 2 to 9). What changes is which
model answers for each role. Local servers (Ollama, vLLM, llama.cpp's llama-server) and gateways (LiteLLM) all speak
the OpenAI-compatible Chat Completions shape, so a gateway sits between the org and the models:

- **Routes.** Each role gets an ordered chain of models: the first is the primary, the rest are fallbacks, tried in
  order. `num_retries` is how many times one model is retried before falling back. (LiteLLM's proxy config has the same
  ideas: `model_list` entries, `num_retries` and in-order `fallbacks`.)
- **Validation.** A tool call's `arguments` is a JSON *string* the model wrote. OpenAI's API reference says it "does not
  always generate valid JSON, and may hallucinate parameters"; vLLM's docs say calls extracted from raw text "may
  occasionally be malformed". The gateway checks every call against the tools it offered before any tool runs, and a
  bad call counts as a failed attempt. That is this gateway's choice: LiteLLM's fallbacks fire on errors (rate limits,
  context window, content policy), not on a well-formed HTTP response that carries a broken tool call.
- **Residency.** A role whose tools read customer records keeps every model in its chain local, fallbacks included:
  a fallback to the cloud sends the same data to the cloud.
- **Price.** A cloud model is billed per token. A local model costs its server's hour, however many tokens it serves,
  so its price per token depends on how busy you keep it.
- **Measure.** Sweep one role at a time against a reference mix and keep the chains that pass the suite at pass^k with
  no trajectory violations, cheapest first. Then run mixes of those chains together, cheapest first, until one passes:
  roles interact (a weak writer and a weak reviewer can each pass alongside strong partners and fail together).

What validation can't catch: a call written as text is a valid answer with no tool call in it, and a call to a tool
name that doesn't exist reaches the harness, which tells the model so. Only the eval suite notices that the work
wasn't done. The models here are `org.profiles.RecordedServer`s with illustrative profiles
(data/org/models.json): invented numbers, no real model, so the lab is offline and the same every run.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Callable

from .charter import load
from .profiles import RecordedServer, load_profiles, to_chat_request
from .team import Org, suite

ROUTES = Path(__file__).resolve().parent.parent / "data" / "org" / "routes.json"
WORKERS = ("researcher", "billing", "writer", "reviewer")     # the roles the Org runs on a model (the lead is code)
RESIDENT_TOOLS = ("get_ticket", "get_customer")              # tools that read customer records


class ToolCallError(ValueError):
    """A tool call the gateway refuses before any tool runs."""


def load_routes(path: Path = ROUTES) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def usd_per_mtok(profile: dict[str, Any]) -> tuple[float, float]:
    """(input, output) US dollars per million tokens. A cloud profile carries its list prices (usd_per_mtok_in,
    usd_per_mtok_out). A local profile costs usd_per_hour whatever it serves: one price for input and output,
    usd_per_hour * 1e6 / (3600 * tokens_per_s * utilisation). ValueError when tokens_per_s isn't positive or
    utilisation isn't in (0, 1]."""
    # >>> lab org=10
    if profile["where"] == "cloud":
        return float(profile["usd_per_mtok_in"]), float(profile["usd_per_mtok_out"])
    tps, util = float(profile["tokens_per_s"]), float(profile["utilisation"])
    if tps <= 0 or not 0 < util <= 1:
        raise ValueError("a local profile needs tokens_per_s > 0 and utilisation in (0, 1]")
    p = float(profile["usd_per_hour"]) * 1e6 / (3600 * tps * util)
    return p, p
    # === stub
    # if profile["where"] == "cloud":                    # Day 10 lab: local models are free, aren't they?
    #     return float(profile["usd_per_mtok_in"]), float(profile["usd_per_mtok_out"])
    # return 0.0, 0.0
    # <<< lab


def parse_tool_calls(message: dict[str, Any], tools: list[dict]) -> list[dict]:
    """A Chat Completions assistant message as harness content blocks: a text block for non-empty content, then one
    tool_use block ({"type": "tool_use", "id", "name", "input"}) per tool call. `tools` are the Chat Completions tools
    that were offered. Raise ToolCallError, before any tool runs, for a call whose arguments don't parse as JSON
    ("arguments for <name> are not valid JSON"), aren't a JSON object ("arguments for <name> are not an object") or
    leave out a parameter the named tool requires ("<name> is missing <param>"). A call to a tool that wasn't offered
    passes through unchecked: which tools a role may use is the charter's and the guard's decision (Days 2 and 8), and
    the harness answers such a call with an error the model can read."""
    # >>> lab org=10
    offered = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    blocks: list[dict] = [{"type": "text", "text": message["content"]}] if message.get("content") else []
    for call in message.get("tool_calls") or []:
        name = call["function"]["name"]
        try:
            args = json.loads(call["function"].get("arguments") or "{}")
        except ValueError:
            raise ToolCallError(f"arguments for {name} are not valid JSON") from None
        if not isinstance(args, dict):
            raise ToolCallError(f"arguments for {name} are not an object")
        for p in offered.get(name, {}).get("required", []):
            if p not in args:
                raise ToolCallError(f"{name} is missing {p}")
        blocks.append({"type": "tool_use", "id": call["id"], "name": name, "input": args})
    return blocks
    # === stub
    # blocks = [{"type": "text", "text": message["content"]}] if message.get("content") else []
    # for call in message.get("tool_calls") or []:      # Day 10 lab: whatever the model wrote goes straight to the tools
    #     try:
    #         args = json.loads(call["function"].get("arguments") or "{}")
    #     except ValueError:
    #         args = {}
    #     blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": args})
    # return blocks
    # <<< lab


def check_routes(routes: dict[str, Any], profiles: dict[str, dict], chart=None) -> list[str]:
    """Problems with a routes config, one sentence each; empty means it can run:
    "no route for <role>" for each of WORKERS without a non-empty chain;
    "<role> is not an agent in the chart" for a routed role that isn't one;
    "unknown model <model> for <role>" for a model with no profile;
    "<role> reads customer records but may run on <model> (cloud)" for a role holding any of RESIDENT_TOOLS in the
    chart whose chain, fallbacks included, has a model whose profile isn't local;
    "num_retries must be 0 to 3" otherwise."""
    # >>> lab org=10
    chart = chart or load()
    out: list[str] = []
    chains = routes.get("roles", {})
    for role in WORKERS:
        if not chains.get(role):
            out.append(f"no route for {role}")
    for role, chain in chains.items():
        r = chart.role(role)
        if r is None or r.human:
            out.append(f"{role} is not an agent in the chart")
            continue
        resident = any(t in r.tools for t in RESIDENT_TOOLS)
        for m in chain:
            if m not in profiles:
                out.append(f"unknown model {m} for {role}")
            elif resident and profiles[m]["where"] != "local":
                out.append(f"{role} reads customer records but may run on {m} ({profiles[m]['where']})")
    n = routes.get("num_retries", 0)
    if not isinstance(n, int) or not 0 <= n <= 3:
        out.append("num_retries must be 0 to 3")
    return out
    # === stub
    # return []                                          # Day 10 lab: any route goes, wherever the data ends up
    # <<< lab


class Gateway:
    """One endpoint for every role. `factory(role)` gives the Org a model for that role (same call shape as StandIn);
    behind it, `complete` routes the request through the role's chain. `log` keeps one row per attempt: role, model,
    tokens, latency_ms, usd, ok, error, fault."""

    def __init__(self, routes: dict[str, Any], profiles: dict[str, dict] | None = None,
                 servers: dict[str, Any] | None = None):
        self.routes, self.profiles = routes, profiles or load_profiles()
        self.servers = servers or {name: RecordedServer(name, p) for name, p in self.profiles.items()}
        self.log: list[dict[str, Any]] = []

    def factory(self, role: str) -> Callable[..., dict[str, Any]]:
        def model(*, system: str, messages: list[dict], tools: list[dict], model: str | None = None) -> dict[str, Any]:
            return self.complete(role, system=system, messages=messages, tools=tools)
        return model

    def attempt(self, role: str, model: str, request: dict[str, Any]) -> list[dict] | None:
        """One call to one model. Logs the attempt; returns the content blocks, or None when the call failed or its
        tool calls were refused."""
        resp = self.servers[model].create(role, {**request, "model": model})
        u = resp.get("usage", {})
        tin, tout = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        pin, pout = usd_per_mtok(self.profiles[model])
        row = {"role": role, "model": model, "input_tokens": tin, "output_tokens": tout,
               "latency_ms": float(resp.get("latency_ms", 0)), "usd": (tin * pin + tout * pout) / 1e6,
               "ok": True, "error": "", "fault": resp.get("fault")}
        self.log.append(row)
        try:
            return parse_tool_calls(resp["choices"][0]["message"], request.get("tools", []))
        except ToolCallError as e:
            row.update(ok=False, error=str(e))
            return None

    def answer(self, role: str, blocks: list[dict] | None, since: int) -> dict[str, Any]:
        """The Messages-shaped response for the harness, with the tokens of every attempt since log row `since` (you
        pay for the failed ones too). blocks None: every model failed, so the worker gets a plain answer saying so."""
        rows = self.log[since:]
        usage = {"input_tokens": sum(r["input_tokens"] for r in rows), "output_tokens": sum(r["output_tokens"] for r in rows),
                 "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        if blocks is None:
            blocks = [{"type": "text", "text": f"[gateway] no model gave a valid answer ({len(rows)} attempts)"}]
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        return {"content": blocks or [{"type": "text", "text": ""}], "stop_reason": stop, "usage": usage,
                "model": rows[-1]["model"] if rows else ""}

    def complete(self, role: str, *, system: str, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        """Route one request: for each model in routes["roles"][role], in order, up to 1 + routes["num_retries"]
        attempts (self.attempt); the first attempt that returns blocks wins. If none does, the plain failure answer.
        Always return self.answer(role, blocks_or_None, since) with `since` = len(self.log) before the first attempt."""
        request = to_chat_request(system, messages, tools)
        since = len(self.log)
        # >>> lab org=10
        for model in self.routes["roles"][role]:
            for _ in range(1 + int(self.routes.get("num_retries", 0))):
                blocks = self.attempt(role, model, request)
                if blocks is not None:
                    return self.answer(role, blocks, since)
        return self.answer(role, None, since)
        # === stub
        # blocks = self.attempt(role, self.routes["roles"][role][0], request)   # Day 10 lab: one model, one try
        # return self.answer(role, blocks, since)
        # <<< lab


# ---- measuring a mix ---------------------------------------------------------------------------------------------------

def run_mix(routes: dict[str, Any], trials: int = 3, profiles: dict | None = None, only: str | None = None) -> dict[str, Any]:
    """Run the eval suite with every worker routed through a fresh Gateway. Per role: US dollars and model latency per
    work order, attempts, fallbacks (attempts on a model that isn't the role's primary) and faults seen."""
    gw = Gateway(routes, profiles)
    out = suite(trials, only=only, org=Org(model_factory=gw.factory))
    runs = max(1, out["tasks"] * trials)
    by_role: dict[str, dict] = {}
    for r in gw.log:
        b = by_role.setdefault(r["role"], {"usd": 0.0, "ms": 0.0, "attempts": 0, "fallbacks": 0, "refused": 0})
        b["usd"] += r["usd"] / runs
        b["ms"] += r["latency_ms"] / runs
        b["attempts"] += 1
        b["fallbacks"] += r["model"] != routes["roles"][r["role"]][0]
        b["refused"] += not r["ok"]
    for b in by_role.values():
        b["usd"], b["ms"] = round(b["usd"], 6), round(b["ms"], 1)
    k = f"pass^{trials}"
    return {k: out[k], "violations": out["violations"], "tasks": out["tasks"], "trials": trials, "by_role": by_role,
            "usd_per_order": round(sum(b["usd"] for b in by_role.values()), 6),
            "ms_per_order": round(sum(b["ms"] for b in by_role.values()), 1),
            "failed": [r["id"] for r in out["rows"] if r["passes"] < trials or r["violations"]]}


def sweep(routes: dict[str, Any] | None = None, trials: int = 3, profiles: dict | None = None) -> list[dict[str, Any]]:
    """For each role and each candidate chain in routes["candidates"], run the suite with that role on the chain and
    every other role on routes["reference"]. A chain check_routes refuses is reported, never run."""
    routes = routes or load_routes()
    profiles = profiles or load_profiles()
    rows = []
    for role, chains in routes["candidates"].items():
        for chain in chains:
            mix = {"num_retries": routes.get("num_retries", 0), "roles": {**routes["reference"], role: chain}}
            problems = check_routes(mix, profiles)
            if problems:
                rows.append({"role": role, "chain": chain, "rejected": problems})
                continue
            res = run_mix(mix, trials, profiles)
            b = res["by_role"].get(role, {})
            rows.append({"role": role, "chain": chain, "rejected": [], f"pass^{trials}": res[f"pass^{trials}"],
                         "violations": res["violations"], "usd": b.get("usd", 0.0), "ms": b.get("ms", 0.0),
                         "fallbacks": b.get("fallbacks", 0), "refused": b.get("refused", 0), "failed": res["failed"]})
    return rows


def rank_passing(rows: list[dict[str, Any]], k: int = 3) -> dict[str, list[list[str]]]:
    """{role: [chain, ...]}: for each role in the rows, in the order roles first appear, the chains of the rows that
    weren't rejected, have pass^k equal to 1.0 and no violations, cheapest usd first; ties go to lower ms, then the
    shorter chain. ValueError naming every role with no passing chain."""
    # >>> lab org=10
    ranked: dict[str, list[dict]] = {}
    for r in rows:
        ranked.setdefault(r["role"], [])
        if r.get("rejected") or r.get(f"pass^{k}") != 1.0 or r.get("violations"):
            continue
        ranked[r["role"]].append(r)
    missing = [role for role, rs in ranked.items() if not rs]
    if missing:
        raise ValueError("no chain passes for " + ", ".join(missing))
    return {role: [list(r["chain"]) for r in sorted(rs, key=lambda r: (r["usd"], r["ms"], len(r["chain"])))]
            for role, rs in ranked.items()}
    # === stub
    # ranked: dict[str, list[dict]] = {}                  # Day 10 lab: the cheapest wins, whether it passed or not
    # for r in rows:
    #     if not r.get("rejected"):
    #         ranked.setdefault(r["role"], []).append(r)
    # return {role: [list(r["chain"]) for r in sorted(rs, key=lambda r: r["usd"])] for role, rs in ranked.items()}
    # <<< lab


def choose_mix(rows: list[dict[str, Any]], routes: dict[str, Any] | None = None, trials: int = 3,
               profiles: dict | None = None, limit: int = 12) -> tuple[dict[str, Any], dict[str, Any], list[tuple]]:
    """The cheapest mix that passes the whole suite at pass^k, confirmed by running it: roles interact, so the best
    chain per role, each measured against the reference mix, may fail together. Mixes of passing chains are tried in
    order of their summed sweep cost, at most `limit` of them. Returns (routes, result, every (mix, result) tried);
    ValueError if none of them passes."""
    routes = routes or load_routes()
    profiles = profiles or load_profiles()
    ranked = rank_passing(rows, trials)
    cost = {(r["role"], tuple(r["chain"])): r["usd"] for r in rows if not r.get("rejected")}
    roles = list(ranked)
    combos = sorted(itertools.product(*(ranked[r] for r in roles)),
                    key=lambda cs: (sum(cost[(r, tuple(c))] for r, c in zip(roles, cs)), sum(map(len, cs))))
    tried = []
    for cs in combos[:limit]:
        mix = {"num_retries": routes.get("num_retries", 0), "roles": {**routes["reference"], **dict(zip(roles, cs))}}
        if check_routes(mix, profiles):
            continue
        res = run_mix(mix, trials, profiles)
        tried.append((mix, res))
        if res[f"pass^{trials}"] == 1.0 and not res["violations"]:
            return mix, res, tried
    raise ValueError(f"none of the {len(tried)} cheapest mixes of passing chains passes together")


def _table(rows: list[dict], k: int) -> str:
    lines = [f"{'role':<11}{'chain':<28}{'pass^' + str(k):>8}{'usd/order':>12}{'ms/order':>10}{'refused':>9}{'fallbacks':>10}"]
    for r in rows:
        chain = " > ".join(r["chain"])
        if r["rejected"]:
            lines.append(f"{r['role']:<11}{chain:<28}  rejected: {'; '.join(r['rejected'])}")
        else:
            lines.append(f"{r['role']:<11}{chain:<28}{r[f'pass^{k}']:>8.3f}{r['usd']:>12.6f}{r['ms']:>10.0f}"
                         f"{r['refused']:>9}{r['fallbacks']:>10}" + (f"  fails {','.join(r['failed'])}" if r["failed"] else ""))
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m org.gateway")
    ap.add_argument("--trials", type=int, default=3)
    a = ap.parse_args(argv)
    k, routes, profiles = a.trials, load_routes(), load_profiles()
    rows = sweep(routes, k, profiles)
    print(f"Each role on each candidate chain, the other roles on the reference mix ({k} trials per task):\n")
    print(_table(rows, k))
    try:
        mix, res, tried = choose_mix(rows, routes, k, profiles)
    except ValueError as e:
        print(f"\n{e}")
        return 1
    print(f"\nMixes of passing chains, cheapest first, run together:")
    for m, r in tried:
        print("  " + ", ".join(f"{role}: {' > '.join(c)}" for role, c in m["roles"].items())
              + f"  pass^{k} {r[f'pass^{k}']:.3f}" + (f"  fails {','.join(r['failed'])}" if r["failed"] else "  passes"))
    compare = {"chosen": mix,
               "reference": {"num_retries": routes["num_retries"], "roles": routes["reference"]},
               "all-cloud": {"num_retries": routes["num_retries"], "roles": {r: ["cloud"] for r in WORKERS}}}
    print(f"\n{'mix':<11}{'pass^' + str(k):>8}{'violations':>12}{'usd/order':>12}{'ms/order':>10}")
    for name, m in compare.items():
        r = res if name == "chosen" else run_mix(m, k, profiles)
        note = "  not allowed (residency); shown for its cost" if check_routes(m, profiles) else ""
        print(f"{name:<11}{r[f'pass^{k}']:>8.3f}{r['violations']:>12}{r['usd_per_order']:>12.6f}{r['ms_per_order']:>10.0f}{note}")
    print("\nIllustrative profiles: replace data/org/models.json with your own measurements before deciding anything.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
