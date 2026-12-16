"""Reciprocal Rank Fusion (LR3, section 2.2)."""
from __future__ import annotations


def rrf(lists: list[list[int]], depth: int = 20, c: float = 60.0, top: int = 20) -> list[tuple[int, float]]:
    """Fuse ranked doc_id lists; ties are broken by the smaller doc_id."""
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, doc_id in enumerate(ranked[:depth], start=1):
            scores[int(doc_id)] = scores.get(int(doc_id), 0.0) + 1.0 / (c + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], int(pair[0])))[:top]


def rrf_contributions(lists: list[list[int]], doc_id: int, depth: int = 20, c: float = 60.0) -> list[float]:
    """Per-method contribution of one document (0 when the method did not return it)."""
    out = []
    for ranked in lists:
        ranks = {int(d): r for r, d in enumerate(ranked[:depth], start=1)}
        rank = ranks.get(int(doc_id))
        out.append(0.0 if rank is None else 1.0 / (c + rank))
    return out
