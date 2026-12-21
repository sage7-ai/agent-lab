"""Layer 5: the execution environment (Day 5).

A coding agent's most powerful tool is a shell, and a shell can do anything the process can. Real isolation is the
operating system's job, not Python's: a container with a user-space kernel (gVisor), a microVM (Firecracker), or an
OS sandbox (Seatbelt on macOS, bubblewrap on Linux), with no network or an allow-listed proxy. Your SAGE7 lab sandbox
runs under gVisor with no internet, which is why you can run anything in it.

This layer is the harness's side of that contract, the part that is still your code even inside a good sandbox:
- every path is resolved inside the workspace, so '../' and symlinks cannot reach the rest of the machine;
- commands run with a scrubbed environment, so the agent never sees your API keys or tokens;
- every command has a timeout and an output cap, so a hung test or a 2 GB log cannot stall or flood the run;
- results report the exit code, so the model can tell a failing test from a passing one;
- no stale bytecode: an agent edits and reruns faster than file timestamps change.
"""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import Any

SECRET_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH", "COOKIE", "SESSION")
SAFE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "PYTHONPATH", "TZ")


class Workspace:
    def __init__(self, root: str | Path, timeout_s: float = 30.0, max_output_chars: int = 10_000,
                 env_allow: tuple[str, ...] = SAFE_ENV):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.timeout_s, self.max_output, self.env_allow = timeout_s, max_output_chars, env_allow

    def resolve(self, rel: str) -> Path:
        """A path inside the workspace, or ValueError. Symlinks are resolved first, so a link pointing out fails."""
        # >>> lab harness=5
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"{rel!r} is outside the workspace")
        return p
        # === stub
        # return self.root / rel   # Day 5 lab: '../../' and symlinks walk out of the workspace
        # <<< lab

    def env(self) -> dict[str, str]:
        """The environment commands see: only allow-listed names, and never anything that looks like a secret."""
        # >>> lab harness=5
        env = {k: v for k, v in os.environ.items()
               if k in self.env_allow and not any(h in k.upper() for h in SECRET_HINTS)}
        env["PYTHONDONTWRITEBYTECODE"] = "1"   # an agent edits and reruns within a second: stale .pyc files lie
        return env
        # === stub
        # return dict(os.environ)   # Day 5 lab: every key and token in your shell is visible to the agent
        # <<< lab

    def run(self, command: str) -> dict[str, Any]:
        """Run a shell command in the workspace. Never raises for the command's own failure."""
        # >>> lab harness=5
        # A new session makes the command the leader of its own process group, so a timeout can kill everything it
        # started. Killing only the shell would leave a hung child holding the output pipes open, and we'd wait forever.
        proc = subprocess.Popen(command, shell=True, cwd=self.root, env=self.env(), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
        try:
            out, err = proc.communicate(timeout=self.timeout_s)
            code, timed_out = proc.returncode, False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            code, timed_out = None, True
        out, t1 = self._cap(out or "")
        err, t2 = self._cap(err or "")
        return {"exit_code": code, "stdout": out, "stderr": err, "timed_out": timed_out, "truncated": t1 or t2}
        # === stub
        # p = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True)
        # return {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "timed_out": False, "truncated": False}
        # <<< lab

    def _cap(self, s: str) -> tuple[str, bool]:
        if len(s) <= self.max_output:
            return s, False
        half = self.max_output // 2
        return (s[:half] + f"\n[... {len(s) - self.max_output} characters cut: the start and the end are shown ...]\n"
                + s[-half:]), True

    def read(self, path: str, start: int = 1, lines: int = 200) -> str:
        p = self.resolve(path)
        all_lines = p.read_text(errors="replace").splitlines()
        chunk = all_lines[start - 1: start - 1 + lines]
        more = len(all_lines) - (start - 1 + len(chunk))
        body = "\n".join(f"{i:5d}  {x}" for i, x in enumerate(chunk, start))
        return body + (f"\n[{more} more lines: read again with start={start + len(chunk)}]" if more > 0 else "")

    def write(self, path: str, content: str) -> str:
        p = self.resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {path} ({len(content)} characters)"

    def edit(self, path: str, old: str, new: str) -> str:
        p = self.resolve(path)
        text = p.read_text()
        n = text.count(old)
        if n != 1:
            raise ValueError(f"'old' must match exactly once in {path}; it matched {n} times. Include more context.")
        p.write_text(text.replace(old, new, 1))
        return f"edited {path}"

    def register(self, registry) -> None:
        """The four tools a coding agent needs, as Claude Code's design argues: read, write, edit, and a shell."""
        def bash(command: str) -> str:
            r = self.run(command)
            head = "timed out" if r["timed_out"] else f"exit code {r['exit_code']}"
            return f"[{head}]\n{r['stdout']}" + (f"\n[stderr]\n{r['stderr']}" if r["stderr"].strip() else "")

        registry.add("read_file", "Read a text file in the workspace, with line numbers. Long files come in pages.",
                     {"properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                     "lines": {"type": "integer"}}, "required": ["path"]}, self.read)
        registry.add("write_file", "Create or overwrite a file in the workspace.",
                     {"properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"]}, self.write)
        registry.add("edit_file", "Replace one exact, unique snippet of a file with new text.",
                     {"properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                      "required": ["path", "old", "new"]}, self.edit)
        registry.add("bash", "Run a shell command in the workspace. Output is capped; commands time out.",
                     {"properties": {"command": {"type": "string"}}, "required": ["command"]}, bash)
