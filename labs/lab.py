"""`lab`: the day's task and a check of your work, for the SAGE7 lab sandbox (and for anyone running agent-lab locally).

    lab                 what today's lab asks for, and where you are
    lab check           check your work (offline, free)
    lab check --json    the same, as JSON (the browser workspace's Checks panel reads it)
    lab run             run today's runnable entry point, when the lab has one
    lab diff            what you've changed since the starting point
    lab start <id>      switch to a lab's starting point, e.g.  lab start build-production-agents/4
    lab list            every lab

The lab id and its starting commit are kept in .lab at the repository root (git ignores it). In the sandbox the
repository is ~/agent-lab and the sandbox picks the lab for the course day you opened it from.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checks  # noqa: E402  (labs/checks.py, next to this file)

CATALOG = json.loads((HERE / "catalog.json").read_text())
LABS = {k: v for k, v in CATALOG.items() if not k.startswith("_")}
COURSES = CATALOG.get("_courses", {})
GREEN, RED, DIM, BOLD, OFF = ("\033[32m", "\033[31m", "\033[2m", "\033[1m", "\033[0m") if sys.stdout.isatty() else ("",) * 5


def repo_root() -> Path:
    env = os.environ.get("LAB_REPO")
    if env:
        return Path(env)
    p = Path.cwd().resolve()
    for d in [p, *p.parents]:
        if (d / ".lab").exists() or (d / "agentlab").is_dir():
            return d
    return Path.home() / "agent-lab"


def git(repo: Path, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def marker(repo: Path) -> dict | None:
    f = repo / ".lab"
    try:
        m = json.loads(f.read_text())
        return m if m.get("id") in LABS else None
    except (OSError, ValueError):
        return None


def write_marker(repo: Path, lab_id: str) -> None:
    (repo / ".lab").write_text(json.dumps({"id": lab_id, "start": git(repo, "rev-parse", "HEAD")}) + "\n")
    excl = repo / ".git" / "info" / "exclude"
    if excl.parent.is_dir() and ".lab" not in excl.read_text(errors="ignore").split():
        with excl.open("a") as fh:
            fh.write("\n.lab\nruns/\nanalysis/*.pyc\n")


def label(lab_id: str) -> str:
    course, day = lab_id.rsplit("/", 1)
    return f"{COURSES.get(course) or course.replace('-', ' ').capitalize()}, Day {day}"


def cmd_show(repo: Path) -> int:
    m = marker(repo)
    if not m:
        print("No lab picked in this repository. Pick one with:  lab start <id>   (see: lab list)")
        return 0
    lab = LABS[m["id"]]
    print(f"\n{BOLD}{label(m['id'])}{OFF}")
    print(f"  {lab['goal']}")
    print(f"\n  The full steps are on the course page. Your code is in {repo}.")
    print(f"  {BOLD}lab check{OFF}  checks your work   {BOLD}lab diff{OFF}  shows what you changed\n")
    return 0


def cmd_check_json(repo: Path) -> int:
    """{"lab", "label", "passed", "checks": [{"ok", "msg"}], "tests": [{"name", "ok", "message"}]} on stdout."""
    m = marker(repo)
    if not m:
        print(json.dumps({"lab": None, "label": None, "passed": False, "checks": [], "tests": [],
                          "error": "No lab picked in this repository."}))
        return 2
    lab = LABS[m["id"]]
    checks.LAST_TESTS.clear()
    results = checks.run(lab["check"], repo, m.get("start"))
    passed = all(ok for ok, _ in results)
    print(json.dumps({"lab": m["id"], "label": label(m["id"]), "passed": passed,
                      "checks": [{"ok": ok, "msg": msg} for ok, msg in results], "tests": list(checks.LAST_TESTS)}))
    return 0 if passed else 1


def cmd_run(repo: Path) -> int:
    """The lab's runnable entry point (catalog key "run", a command run in the repository), if it has one."""
    m = marker(repo)
    cmd = LABS.get((m or {}).get("id", ""), {}).get("run")
    if not cmd:
        print("This lab has no runnable entry point. Use lab check, or run the commands from the course page.")
        return 3
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, cwd=repo).returncode


def cmd_check(repo: Path) -> int:
    m = marker(repo)
    if not m:
        print("No lab picked here, so there's nothing to check. Pick one with:  lab start <id>")
        return 2
    lab = LABS[m["id"]]
    print(f"\n{BOLD}Checking {label(m['id'])}{OFF}  {DIM}(offline, free){OFF}\n")
    results = checks.run(lab["check"], repo, m.get("start"))
    for ok, msg in results:
        print(f"  {GREEN + '✓' if ok else RED + '✗'}{OFF} {msg}")
    passed = all(ok for ok, _ in results)
    print(f"\n  {GREEN + BOLD + 'Done: every check passes.' if passed else BOLD + 'Not yet: fix the items marked ✗ and run lab check again.'}{OFF}\n")
    return 0 if passed else 1


def cmd_diff(repo: Path) -> int:
    m = marker(repo)
    base = (m or {}).get("start") or "HEAD"
    subprocess.run(["git", "-C", str(repo), "add", "-N", "."], capture_output=True)   # show new files too
    return subprocess.run(["git", "-C", str(repo), "diff", "--stat", base]).returncode or \
        subprocess.run(["git", "-C", str(repo), "diff", base]).returncode


def cmd_start(repo: Path, lab_id: str, force: bool) -> int:
    if lab_id not in LABS:
        print(f"Unknown lab {lab_id!r}. See: lab list")
        return 2
    if git(repo, "status", "--porcelain", check=False) and not force:
        print("You have changes that aren't committed. Commit them (git commit -am 'my work') or run: lab start --force", lab_id)
        return 1
    start = LABS[lab_id]["start"]
    if git(repo, "rev-parse", "--abbrev-ref", "HEAD", check=False) != start:
        if subprocess.run(["git", "-C", str(repo), "switch", *(["--discard-changes"] if force else []), start],
                          capture_output=True).returncode != 0:
            git(repo, "switch", "--track", *(["--discard-changes"] if force else []), f"origin/{start}")
    write_marker(repo, lab_id)
    return cmd_show(repo)


def cmd_list() -> int:
    for k, v in LABS.items():
        print(f"  {k:<30} {v['goal']}")
    return 0


def main(argv: list[str]) -> int:
    repo = repo_root()
    if not argv or argv[0] in ("task", "show"):
        return cmd_show(repo)
    cmd, rest = argv[0], argv[1:]
    if cmd == "check":
        return cmd_check_json(repo) if "--json" in rest else cmd_check(repo)
    if cmd == "run":
        return cmd_run(repo)
    if cmd == "diff":
        return cmd_diff(repo)
    if cmd == "list":
        return cmd_list()
    if cmd == "start" and rest:
        force = "--force" in rest
        ids = [r for r in rest if r != "--force"]
        return cmd_start(repo, ids[0], force) if ids else 2
    if cmd == "start-of" and rest:   # the sandbox: which branch a lab starts on (main for an unknown id)
        print(LABS.get(rest[0], {}).get("start", "main"))
        return 0
    if cmd == "init" and rest:   # the sandbox: mark a fresh clone, without switching
        if rest[0] in LABS:
            write_marker(repo, rest[0])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
