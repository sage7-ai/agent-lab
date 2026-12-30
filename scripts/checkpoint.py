"""Cut the starting state for a day's lab from the full solution on `main`.

    python scripts/checkpoint.py --day 4 --out ../agent-lab-day-04                       # Build production agents
    python scripts/checkpoint.py --track harness --day 3 --out ../agent-lab-harness-03   # Agent harnesses
    python scripts/checkpoint.py --track sec --day 2 --out ../agent-lab-sec-02           # Securing AI agents
    python scripts/checkpoint.py --track org --day 3 --out ../agent-lab-org-03           # Build a virtual org

Four tracks share this repository: `day` fences (`# >>> lab day=N`, the agentlab/ triage agent), `harness` fences
(`# >>> lab harness=N`, the harness/ package), `sec` fences (`# >>> lab sec=N`, the agentlab/sec/ hardening layers) and
`org` fences (`# >>> lab org=N`, the org/ virtual org on top of the harness).
A cut stubs out only its own track's fences for day N and later; the other tracks' fences always keep their solution.

Every lab exercise in the code sits in a fence:

    # >>> lab day=4
    ...solution...
    # === stub
    # ...starter code, commented out...
    # <<< lab

For fences whose day is >= --day, the solution is replaced by the uncommented stub. Earlier fences keep the solution.
The fence markers are removed either way, and LAB_DAY is set to --day so pytest skips tests for later days.
The maintainer pushes each output as branch day-NN (see LAB-REPO.md).
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPEN = re.compile(r"^(\s*)# >>> lab (day|harness|sec|org)=(\d+)\s*$")
STUB = re.compile(r"^\s*# === stub\s*$")
CLOSE = re.compile(r"^\s*# <<< lab\s*$")
SKIP = {".git", ".venv", "runs", "__pycache__", ".pytest_cache"}


def transform(src: str, day: int, track: str = "day") -> str:
    out: list[str] = []
    state, fence_day, indent = "code", 0, ""
    for line in src.splitlines(keepends=True):
        if state == "code":
            m = OPEN.match(line)
            if m:
                indent, state = m.group(1), "solution"
                # the other tracks' fences always keep their solution: treat them as long done
                fence_day = int(m.group(3)) if m.group(2) == track else 0
                if fence_day >= day:
                    out.append(f"{indent}# TODO(Day {fence_day} lab)\n")
                continue
            out.append(line)
        elif state == "solution":
            if STUB.match(line):
                state = "stub"
                continue
            if CLOSE.match(line):
                raise ValueError("fence without a stub section")
            if fence_day < day:
                out.append(line)
        elif state == "stub":
            if CLOSE.match(line):
                state = "code"
                continue
            if fence_day >= day:
                stripped = line[len(indent):] if line.startswith(indent) else line.lstrip()
                if stripped.startswith("# "):
                    stripped = stripped[2:]
                elif stripped.startswith("#"):
                    stripped = stripped[1:]
                out.append(indent + stripped)
    if state != "code":
        raise ValueError("unclosed lab fence")
    return "".join(out)


MARKER = {"day": "LAB_DAY", "harness": "LAB_HARNESS", "sec": "LAB_SEC", "org": "LAB_ORG"}
DAYS = {"day": 10, "harness": 10, "sec": 7, "org": 10}   # how many days each track has


def cut(day: int, out_dir: Path, track: str = "day") -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in SKIP for part in rel.parts) or path.is_dir():
            continue
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".py" and path.name != "checkpoint.py":
            dest.write_text(transform(path.read_text(), day, track))
        else:
            shutil.copy2(path, dest)
    (out_dir / MARKER[track]).write_text(f"{day}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=sorted(MARKER), default="day")
    ap.add_argument("--day", type=int, required=True, choices=range(1, 11))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.day > DAYS[a.track]:
        ap.error(f"the {a.track} track has {DAYS[a.track]} days")
    cut(a.day, Path(a.out).resolve(), a.track)
    print(f"wrote the {a.track} Day {a.day} starting state to {a.out}")


if __name__ == "__main__":
    main()
