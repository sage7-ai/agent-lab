"""`lab`: the day's task and a check of your work, for the SAGE7 lab sandbox (and for anyone running agent-lab locally).

    lab                 what today's lab asks for, and where you are
    lab check           check your work (offline, free)
    lab check --json    the same, as JSON (the browser workspace's Checks panel reads it)
    lab run             run today's runnable entry point, when the lab has one
    lab diff            what you've changed since the starting point
    lab pair            what an AI teammate proposed for today's function: review it before you write yours
    lab moment          run yours next to the naive draft and the AI's proposal, and get a result card
    lab moment --live   the same against a real model through the sandbox gateway (some labs; pennies, capped)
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
import time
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
    if excl.parent.is_dir() and ".lab-out/" not in excl.read_text(errors="ignore").split():
        with excl.open("a") as fh:
            fh.write(".lab-out/\n")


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
    fresh = untouched(repo, m.get("start"))
    print(json.dumps({"lab": m["id"], "label": label(m["id"]), "passed": passed, "untouched": fresh,
                      # On an untouched starting point a failing row is not a mistake, just not started: "todo".
                      "checks": [{"ok": ok, "msg": msg, "todo": fresh and not ok} for ok, msg in results],
                      "tests": list(checks.LAST_TESTS)}))
    return 0 if passed else 1


def untouched(repo: Path, start: str | None) -> bool:
    """True while the learner hasn't changed or added anything since the lab's starting point."""
    if not start:
        return False
    ignore = (".lab", ".lab-out", "__pycache__", ".pytest_cache", "runs/", "labs/")
    diff = git(repo, "diff", "--name-only", start, check=False).splitlines()
    new = git(repo, "ls-files", "--others", "--exclude-standard", check=False).splitlines()
    return not [f for f in diff + new if f.strip() and not f.startswith(ignore)]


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
    fresh = untouched(repo, m.get("start"))
    for ok, msg in results:
        print(f"  {GREEN + '✓' if ok else (DIM + '○' if fresh else RED + '✗')}{OFF} {msg}")
    passed = all(ok for ok, _ in results)
    print(f"\n  {GREEN + BOLD + 'Done: every check passes.' if passed else (BOLD + 'Not started yet: these turn green as you go.' if fresh else BOLD + 'Not yet: fix the items marked ✗ and run lab check again.')}{OFF}\n")
    if passed and m["id"] in MOMENT_LABS:
        print(f"  Next: {BOLD}lab moment{OFF} runs yours next to a naive draft and an AI's proposal, and shows the difference.\n")
    save_out(repo, "check.json", {"lab": m["id"], "passed": passed, "items": [{"ok": ok, "message": msg} for ok, msg in results],
                                  "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return 0 if passed else 1


def _moment_labs() -> set[str]:
    sys.path.insert(0, str(HERE))
    import moments   # light: it imports your code only inside each moment
    return set(moments.MOMENTS)


MOMENT_LABS = _moment_labs()


def save_out(repo: Path, name: str, data: dict) -> None:
    """Results for the course page and Sage (check output, result cards). Never committed: .lab-out/ is ignored."""
    try:
        out = repo / ".lab-out"
        out.mkdir(exist_ok=True)
        (out / name).write_text(json.dumps(data, indent=2) + "\n")
    except OSError:
        pass


def fmt(v, unit: str) -> str:
    if v is None:
        return "not written"
    if unit == "percent":
        return f"{v * 100:.0f}%"
    if unit == "usd":
        return f"${v:,.0f}"
    return f"{v:,}" if isinstance(v, int) else f"{v:,.4g}"


def cmd_moment(repo: Path, rest: list[str]) -> int:
    m = marker(repo)
    if not m:
        print("No lab picked here. Pick one with:  lab start <id>")
        return 2
    if m["id"] not in MOMENT_LABS:
        print(f"{label(m['id'])} has no moment yet. Run lab check, and read the course page's results step.")
        return 0
    live = "--live" in rest
    if live:
        print(f"{DIM}Live: real model calls through the sandbox gateway, capped at a few cents for this run.{OFF}")
    env = {**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1", "LAB_REPO": str(repo)}
    print(f"{DIM}Running three versions on the same scenario...{OFF}")
    r = subprocess.run([sys.executable, str(HERE / "moments.py"), m["id"], *rest], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=900)
    line = (r.stdout.strip().splitlines() or [""])[-1]
    try:
        card = json.loads(line)
    except ValueError:
        print(f"{RED}The moment couldn't run.{OFF}\n{(r.stderr or r.stdout)[-1500:]}")
        return 1
    if "error" in card:
        print(f"\n  {RED}{card['error']}{OFF}\n")
        return 1
    if "--json" in rest:
        print(json.dumps(card, indent=2))
        return 0
    slug = m["id"].replace("/", "-")
    save_out(repo, f"card-{slug}.json", card)
    names = {"before": "naive draft", "ai": "AI teammate", "yours": "yours"}
    print(f"\n{BOLD}{card['course']}, Day {card['day']}: {card['title']}{OFF}")
    print(f"  {card['metric']}")
    for k in ("before", "ai", "yours"):
        v = card["rows"][k]
        print(f"    {names[k]:<12} {(GREEN + BOLD) if k == 'yours' else ''}{fmt(v, card['unit'])}{OFF}")
    for e in card.get("extra", []):
        vals = "   ".join(f"{names[k]} {fmt(e['rows'][k], e['unit'])}" for k in ("before", "ai", "yours"))
        print(f"  {DIM}{e['label']}:{OFF} {vals}")
    for k in ("before", "ai", "yours"):
        for f in card["failures"].get(k, [])[:3]:
            print(f"  {DIM}{names[k]}: {f}{OFF}")
    if card.get("example"):
        ex = card["example"]
        print(f"  {DIM}e.g. \"{ex['question']}\": naive draft found {ex['before_top']}, yours found {ex['yours_top']}{OFF}")
    lv = card.get("live")
    if lv:
        if lv.get("skipped"):
            print(f"\n  Live run skipped: {lv['skipped']}")
        else:
            print(f"\n  {BOLD}Live, on {lv['model']}:{OFF} naive draft {lv['before']['passed']}/{lv['before']['of']}, "
                  f"yours {lv['yours']['passed']}/{lv['yours']['of']}   "
                  f"{DIM}{lv['calls']} calls{', ' + str(lv['parallel_turns']) + ' with parallel tool calls' if lv.get('parallel_turns') else ''}, "
                  f"{lv['input_tokens']:,} in / {lv['output_tokens']:,} out, ${lv['cost_usd']:.4f}{OFF}")
            for k in ("before", "yours"):
                for n in lv[k]["notes"]:
                    print(f"  {DIM}{names[k]}: {n}{OFF}")
            if lv.get("note"):
                print(f"  {DIM}{lv['note']}{OFF}")
    print(f"\n  {card['verdict']}")
    print(f"  {DIM}Built: {card['built']}{OFF}")
    print(f"  {DIM}Card saved to .lab-out/card-{slug}.json{OFF}\n")
    return 0


def cmd_pair(repo: Path) -> int:
    import inspect

    import variants

    m = marker(repo)
    if not m or m["id"] not in variants.VARIANTS:
        print("No AI proposal for this lab. Run lab to see today's task.")
        return 0
    ai = variants.VARIANTS[m["id"]][1]
    print(f"\n{BOLD}{label(m['id'])}: an AI teammate's proposal{OFF}")
    print(f"  {DIM}Asked for today's function, a coding assistant wrote this. It reads well. Review it like a pull "
          f"request: what does it get wrong, and what would that cost in production? Then write yours.{OFF}\n")
    print(inspect.getsource(ai))
    print(f"  {DIM}When yours passes lab check, run lab moment: it scores this proposal next to yours.{OFF}\n")
    return 0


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
    if cmd == "moment":
        return cmd_moment(repo, rest)
    if cmd == "pair":
        return cmd_pair(repo)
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
