"""Layer 6: permissions, guardrails and the human in the loop (Day 6).

The model proposes; the harness disposes. Every tool call passes through `Policy.check` before it runs.

1. **Rules.** Each rule is (effect, tool pattern, argument pattern), e.g. ("deny", "bash", "rm -rf *"). When several
   rules match, deny beats ask beats allow. No match falls back to the default (ask, unless you say otherwise).
2. **Hooks.** Functions that see the call first and can deny it with a reason: a deterministic check you can test,
   which is what a prompt instruction ("never delete files") is not.
3. **The lethal trifecta** (Simon Willison, June 2025): private data + untrusted content + a way to send data out is
   the combination prompt injection exploits. Meta's "Agents Rule of Two" (October 2025) turns it into a design rule:
   at most two of the three in one session without a human. This policy tracks it: once a tool marked
   `untrusted_output` has returned in this session, calls to tools marked `external` need approval even if a rule
   allows them.
4. **Ask means a person decides.** `approve(tool, args, reason)` is your callback (a CLI prompt, a Slack button). No
   callback means no approval: asking fails closed.

Every decision is written to the audit log before the tool runs, so you can answer "who allowed this?" afterwards.
"""
from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass, field
from typing import Any, Callable

EFFECTS = ("allow", "ask", "deny")
PRIMARY_ARG = ("command", "path", "url", "to", "query")


@dataclass
class Verdict:
    allowed: bool
    effect: str          # the policy's effect before any human answered: allow, ask or deny
    reason: str


@dataclass
class Policy:
    rules: list[tuple[str, str, str]] = field(default_factory=list)
    default: str = "ask"
    approve: Callable[[str, dict[str, Any], str], bool] | None = None
    hooks: list[Callable[[str, dict[str, Any]], str | None]] = field(default_factory=list)
    untrusted_tools: set[str] = field(default_factory=set)
    external_tools: set[str] = field(default_factory=set)
    tainted: bool = False
    audit: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def for_registry(cls, registry, **kw) -> "Policy":
        """A policy that knows which registered tools read untrusted text and which reach outside."""
        p = cls(**kw)
        p.untrusted_tools = {t.name for t in registry.tools.values() if t.untrusted_output}
        p.external_tools = {t.name for t in registry.tools.values() if t.external}
        return p

    def decide(self, tool: str, args: dict[str, Any]) -> tuple[str, str]:
        """The effect of the rules alone, and why. Deny beats ask beats allow; no match gives the default."""
        # >>> lab harness=6
        arg = _primary(args)
        matched = [(effect, tpat, apat) for effect, tpat, apat in self.rules
                   if fnmatch.fnmatchcase(tool, tpat) and fnmatch.fnmatchcase(arg, apat)]
        for effect in ("deny", "ask", "allow"):
            for e, tpat, apat in matched:
                if e == effect:
                    return effect, f"rule {effect} {tpat}({apat})"
        return self.default, f"no rule matched; default is {self.default}"
        # === stub
        # return "allow", "Day 6 lab: no policy yet, everything runs"
        # <<< lab

    def check(self, tool: str, args: dict[str, Any]) -> Verdict:
        """The full decision for one call: hooks, rules, the trifecta, then a person if needed. Audited first."""
        # >>> lab harness=6
        for hook in self.hooks:
            why = hook(tool, args)
            if why:
                return self._record(tool, args, Verdict(False, "deny", f"blocked by a hook: {why}"))
        effect, reason = self.decide(tool, args)
        if effect == "allow" and self.tainted and tool in self.external_tools:
            effect, reason = "ask", ("this session has read untrusted content and this tool sends data out "
                                     "(lethal trifecta): a person must approve")
        if effect == "deny":
            return self._record(tool, args, Verdict(False, "deny", f"denied by policy ({reason})"))
        if effect == "ask":
            ok = bool(self.approve and self.approve(tool, args, reason))
            return self._record(tool, args, Verdict(ok, "ask", f"{'approved' if ok else 'not approved'} ({reason})"))
        return self._record(tool, args, Verdict(True, "allow", reason))
        # === stub
        # return Verdict(True, "allow", "Day 6 lab: no policy yet, everything runs")
        # <<< lab

    def observe(self, tool: str, result: dict[str, Any]) -> None:
        """Called after a tool ran. A result from an untrusted source taints the rest of the session."""
        if tool in self.untrusted_tools and not result.get("is_error"):
            self.tainted = True

    def _record(self, tool: str, args: dict[str, Any], v: Verdict) -> Verdict:
        self.audit.append({"tool": tool, "args": json.loads(json.dumps(args, default=str)), "effect": v.effect,
                           "allowed": v.allowed, "reason": v.reason, "tainted": self.tainted})
        return v


def _primary(args: dict[str, Any]) -> str:
    """The argument rules match against: the command, path, url, recipient or query, else the whole input as JSON."""
    for k in PRIMARY_ARG:
        if isinstance(args.get(k), str):
            return args[k]
    return json.dumps(args, sort_keys=True)


def no_secrets_in_args(tool: str, args: dict[str, Any]) -> str | None:
    """An example hook: block any call whose arguments contain something shaped like a credential."""
    blob = json.dumps(args)
    for marker in ("sk-ant-", "sk_live_", "AKIA", "-----BEGIN", "ghp_"):
        if marker in blob:
            return f"the arguments contain what looks like a credential ({marker}...)"
    return None
