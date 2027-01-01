"""The brain's long-term memory: markdown notes plus anything it was told to remember.

Search is plain keyword ranking (BM25): no embeddings, no vector database, no
extra API key. Swap `search` for a real retriever and the rest of the project,
tracing and evals included, stays the same.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

from langsmith import traceable

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or our that the "
    "their them they this to was we what when where which who will with you your".split()
)


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Crude stemming, so "returns" matches "return" and "bikes" matches "bike".
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


def _chunk(source: str, section: str, text: str) -> dict:
    return {"source": source, "section": section, "text": text, "tokens": _tokens(text)}


def _load_notes(notes_dir: Path) -> list[dict]:
    """Split every note into one chunk per `## section`."""
    chunks = []
    for path in sorted(notes_dir.glob("*.md")):
        intro, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
        title, _, intro_body = intro.strip().partition("\n")
        title = title.lstrip("# ").strip()
        if intro_body.strip():
            chunks.append(_chunk(path.name, "Overview", f"{title}\n{intro_body.strip()}"))
        for section in sections:
            heading, _, body = section.partition("\n")
            chunks.append(_chunk(path.name, heading.strip(), f"{title} > {heading.strip()}\n{body.strip()}"))
    return chunks


class KnowledgeBase:
    def __init__(self, notes_dir: Path, memory_file: Path | None = None):
        """`memory_file=None` keeps remembered facts in RAM only (used by the evals)."""
        self.memory_file = memory_file
        self.chunks = _load_notes(notes_dir)
        for memory in self._saved_memories():
            self.chunks.append(_chunk("memory", memory["saved_on"], memory["fact"]))

    # run_type="retriever" + the Document shape below is what makes LangSmith
    # render this step as a list of retrieved documents.
    @traceable(run_type="retriever", name="search_brain")
    def search(self, query: str, k: int = 4) -> list[dict]:
        """Return the `k` chunks that best match the query."""
        query_tokens = _tokens(query)
        doc_count = len(self.chunks)
        avg_len = sum(len(c["tokens"]) for c in self.chunks) / doc_count
        doc_freq = Counter(token for c in self.chunks for token in set(c["tokens"]))

        def bm25(chunk: dict, k1: float = 1.5, b: float = 0.75) -> float:
            counts = Counter(chunk["tokens"])
            score = 0.0
            for token in query_tokens:
                if token not in counts:
                    continue
                idf = math.log(1 + (doc_count - doc_freq[token] + 0.5) / (doc_freq[token] + 0.5))
                tf = counts[token]
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(chunk["tokens"]) / avg_len))
            return score

        ranked = sorted(((bm25(c), c) for c in self.chunks), key=lambda pair: pair[0], reverse=True)
        return [
            {
                "page_content": chunk["text"],
                "type": "Document",
                "metadata": {"source": chunk["source"], "section": chunk["section"], "score": round(score, 2)},
            }
            for score, chunk in ranked[:k]
            if score > 0
        ]

    @traceable(run_type="tool", name="remember")
    def remember(self, fact: str) -> str:
        """Save a new fact so later searches can find it."""
        memory = {"fact": fact.strip(), "saved_on": date.today().isoformat()}
        self.chunks.append(_chunk("memory", memory["saved_on"], memory["fact"]))
        if self.memory_file:
            self.memory_file.parent.mkdir(parents=True, exist_ok=True)
            self.memory_file.write_text(json.dumps([*self._saved_memories(), memory], indent=2), encoding="utf-8")
        return f"Saved to the brain: {memory['fact']}"

    def _saved_memories(self) -> list[dict]:
        if self.memory_file and self.memory_file.exists():
            return json.loads(self.memory_file.read_text(encoding="utf-8"))
        return []
