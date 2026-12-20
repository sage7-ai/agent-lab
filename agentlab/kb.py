"""Knowledge-base retrieval. Day 3 lab.

Documents are split at '## ' headings, so each chunk is one answerable section. Chunk IDs look like
'billing-credits-refunds#service-credits'.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _slug(s: str) -> str:
    return "-".join(tokenize(s))


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        doc, title, body = path.stem, None, []
        for line in path.read_text().splitlines():
            if line.startswith("## "):
                if title is not None:
                    chunks.append(Chunk(f"{doc}#{_slug(title)}", title, "\n".join(body).strip()))
                title, body = line[3:].strip(), []
            elif not line.startswith("# "):
                body.append(line)
        if title is not None:
            chunks.append(Chunk(f"{doc}#{_slug(title)}", title, "\n".join(body).strip()))
    return chunks


def naive_search(chunks: list[Chunk], query: str, k: int = 3) -> list[Chunk]:
    """Count shared words. The baseline you measure BM25 against."""
    q = set(tokenize(query))
    scored = [(len(q & set(tokenize(c.title + " " + c.text))), c) for c in chunks]
    return [c for s, c in sorted(scored, key=lambda x: -x[0]) if s > 0][:k]


class BM25:
    """Okapi BM25 over the chunks. k1 and b are the usual defaults."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [tokenize(c.title + " " + c.text) for c in chunks]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        # >>> lab day=3
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append((s, i))
        ranked = sorted((x for x in scores if x[0] > 0), key=lambda x: -x[0])
        return [self.chunks[i] for _, i in ranked[:k]]
        # === stub
        # return naive_search(self.chunks, query, k)  # Day 3 lab: replace with BM25 scoring
        # <<< lab


def recall_at_k(results: list[list[str]], expected: list[str]) -> float:
    """Share of questions whose expected chunk ID appears in the retrieved IDs."""
    # >>> lab day=3
    if not expected:
        return 0.0
    return sum(1 for got, want in zip(results, expected) if want in got) / len(expected)
    # === stub
    # raise NotImplementedError("Day 3 lab: recall@k")
    # <<< lab
