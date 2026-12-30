"""Maintainer check, per track (`day`, `harness`, `sec`, `org`, or all four by default): for every day N, the Day N starting
state must have earlier days' tests passing, at least one Day N test failing (there is work to do), and later days'
tests skipped.

    python scripts/verify_checkpoints.py            # every track
    python scripts/verify_checkpoints.py sec        # one track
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


TRACKS = {"day": ("day", "--lab-days", 10), "harness": ("harness", "--harness-days", 10), "sec": ("sec", "--sec-days", 7),
          "org": ("org", "--org-days", 10)}


def main() -> None:
    ok = True
    tracks = sys.argv[1:] or list(TRACKS)
    with tempfile.TemporaryDirectory() as tmp:
        for track in tracks:
            ok &= verify(track, Path(tmp))
    sys.exit(0 if ok else 1)


def verify(track: str, tmp: Path) -> bool:
    ok = True
    branch, window, days = TRACKS[track]
    print(f"--- {track} track")
    if True:
        for day in range(1, days + 1):
            out = tmp / f"{branch}-{day:02d}"
            subprocess.run([sys.executable, str(ROOT / "scripts" / "checkpoint.py"), "--track", track, "--day", str(day),
                            "--out", str(out)], check=True, capture_output=True)
            done = pytest(out, window, f"1-{day - 1}") if day > 1 else None
            current = pytest(out, window, f"{day}-{day}")
            done_ok = done is None or done.returncode == 0
            has_fences = any(f"# >>> lab {track}={day}\n" in p.read_text() for p in ROOT.rglob("*.py")
                             if p.name != "checkpoint.py" and ".venv" not in p.parts)
            todo_ok = current.returncode != 0 if has_fences else current.returncode == 0
            print(f"day {day:2d}: earlier days {'pass' if done_ok else 'FAIL'}; day {day} tests "
                  f"{'behave as expected' if todo_ok else 'WRONG'} ({'exercise' if has_fences else 'no code exercise'})")
            if not done_ok:
                print(done.stdout[-2000:])
            ok &= done_ok and todo_ok
    return ok


if __name__ == "__main__":
    main()
