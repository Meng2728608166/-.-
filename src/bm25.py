"""BM25 with the Lucene variant of IDF, exactly as specified in LR3 (section 2.1)."""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    """k1 = 1.2, b = 0.75, IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))."""

    def __init__(self, doc_ids: list[int], texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.doc_ids = list(doc_ids)
        self.k1, self.b = float(k1), float(b)
        self.docs_tokens = [tokenize(t) for t in texts]
        self.tf = [Counter(tokens) for tokens in self.docs_tokens]
        self.lengths = [len(tokens) for tokens in self.docs_tokens]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        self.n_docs = len(self.doc_ids)
        self.df: Counter = Counter()
        for counter in self.tf:
            self.df.update(counter.keys())
        self.idf = {
            term: math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))
            for term, n in self.df.items()
        }

    def score(self, query: str, i: int) -> float:
        terms = set(tokenize(query))  # a repeated query word is counted once
        tf, dl = self.tf[i], self.lengths[i]
        total = 0.0
        for term in terms:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self.idf[term]
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avg_len)
            total += idf * f * (self.k1 + 1.0) / denom
        return total

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        scored = []
        for i in range(self.n_docs):
            s = self.score(query, i)
            if s > 0:  # documents without a match are not returned at all
                scored.append((self.doc_ids[i], s))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]
