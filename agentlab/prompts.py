"""Prompts are versioned files, not strings in code. Day 8 lab.

Each version is immutable once it has served traffic: change v1 and your old traces no longer describe what ran.
Every trace records the version and a content hash, so you can prove which prompt produced which behaviour.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts" / "triage"


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str
    sha: str      # first 12 hex characters of the SHA-256 of the text


def load_prompt(version: str, prompts_dir: Path | None = None) -> Prompt:
    path = (prompts_dir or PROMPTS) / f"{version}.md"
    text = path.read_text()
    # >>> lab day=8
    return Prompt(version, text, hashlib.sha256(text.encode()).hexdigest()[:12])
    # === stub
    # return Prompt(version, text, "unhashed")  # Day 8 lab: record a content hash
    # <<< lab
