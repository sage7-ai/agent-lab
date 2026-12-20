"""Maintainer check: for every day N, the Day N starting state must have earlier days' tests passing, at least one Day N
test failing (there is work to do), and later days' tests skipped.

    python scripts/verify_checkpoints.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pytest(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
                          cwd=cwd, capture_output=True, text=True)


def main() -> None:
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for day in range(1, 11):
            out = Path(tmp) / f"day-{day:02d}"
            subprocess.run([sys.executable, str(ROOT / "scripts" / "checkpoint.py"), "--day", str(day), "--out", str(out)],
                           check=True, capture_output=True)
            done = pytest(out, "--lab-days", f"1-{day - 1}") if day > 1 else None
            current = pytest(out, "--lab-days", f"{day}-{day}")
            done_ok = done is None or done.returncode == 0
            has_fences = any(f"# >>> lab day={day}\n" in p.read_text() for p in ROOT.rglob("*.py")
                             if p.name != "checkpoint.py" and ".venv" not in p.parts)
            todo_ok = current.returncode != 0 if has_fences else current.returncode == 0
            print(f"day {day:2d}: earlier days {'pass' if done_ok else 'FAIL'}; day {day} tests "
                  f"{'behave as expected' if todo_ok else 'WRONG'} ({'exercise' if has_fences else 'no code exercise'})")
            if not done_ok:
                print(done.stdout[-2000:])
            ok &= done_ok and todo_ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
