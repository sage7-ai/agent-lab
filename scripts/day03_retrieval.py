"""Day 3: measure retrieval before you touch the prompt. Free, no API calls.

    python scripts/day03_retrieval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentlab import kb  # noqa: E402

rows = [json.loads(line) for line in (ROOT / "evals" / "retrieval.jsonl").read_text().splitlines() if line.strip()]
chunks = kb.load_chunks()
bm25 = kb.BM25(chunks)
expected = [r["chunk"] for r in rows]

for k in (1, 3, 5):
    naive = [[c.id for c in kb.naive_search(chunks, r["q"], k)] for r in rows]
    ranked = [[c.id for c in bm25.search(r["q"], k)] for r in rows]
    print(f"recall@{k}: naive {kb.recall_at_k(naive, expected):.2f}   bm25 {kb.recall_at_k(ranked, expected):.2f}")

print("\nMisses for BM25 at k=3:")
for r in rows:
    got = [c.id for c in bm25.search(r["q"], 3)]
    if r["chunk"] not in got:
        print(f"  {r['q']!r}: wanted {r['chunk']}, got {got}")
