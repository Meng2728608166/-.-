"""Checks before the LR3 experiments (section 3.3 of the lab).

    python scripts/check_impl.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bm25 import BM25, tokenize
from src.common import ROOT, read_jsonl
from src.fusion import rrf

RESULTS: list[tuple[str, bool, str]] = []


def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def bm25_reference(query: str, docs: list[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """Independent re-implementation of the formula, used as the 'hand' calculation."""
    toks = [tokenize(d) for d in docs]
    n = len(docs)
    avg = sum(len(t) for t in toks) / n
    df: dict[str, int] = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    out = []
    for t in toks:
        s = 0.0
        for w in set(tokenize(query)):
            f = t.count(w)
            if not f:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
        out.append(s)
    return out


def check_bm25() -> None:
    docs = ["alpha beta beta", "alpha gamma", "delta"]
    index = BM25([1, 2, 3], docs)
    got = [index.score("alpha beta", i) for i in range(3)]
    expected = bm25_reference("alpha beta", docs)
    ok = all(abs(a - b) < 1e-9 for a, b in zip(got, expected)) and abs(got[2]) < 1e-12
    record("BM25 matches the hand calculation (repeated term, no-match document)", ok,
           f"got={[round(x, 6) for x in got]} expected={[round(x, 6) for x in expected]}")
    empty = BM25([1, 2, 3], docs).search("zeta", top_k=20)
    record("BM25 returns an empty list when nothing matches", empty == [], str(empty))


def check_rrf() -> None:
    dense = [10, 20, 30]
    bm25 = [20, 10, 40]
    fused = dict(rrf([dense, bm25], depth=20, c=60, top=20))
    ok = fused[10] > fused[30] and fused[20] > fused[30]
    record("RRF: a document found by both methods beats one found by a single method", ok,
           str({k: round(v, 6) for k, v in fused.items()}))
    single = dict(rrf([[10, 20], []], depth=20, c=60, top=20))
    double = dict(rrf([[10, 20], [20]], depth=20, c=60, top=20))
    record("RRF: rank 2 of one list + rank 1 of the other beats rank 1 alone",
           double[20] > single[10] - 1e-12, f"{double[20]:.6f} vs {single[10]:.6f}")


def check_candidates_unchanged() -> None:
    """The reranker only reorders the 20 RRF candidates, so Recall@20 cannot change."""
    rank_runs = sorted((ROOT / "runs").glob("*rank_dev*"))
    if not rank_runs:
        record("reranker keeps the candidate set", False, "no ranking run found")
        return
    rrf_rows = {int(r["claim_id"]): r for r in read_jsonl(rank_runs[-1] / "rankings" / "rrf.jsonl")}
    ce_rows = {int(r["claim_id"]): r for r in read_jsonl(rank_runs[-1] / "rankings" / "rrf_ce.jsonl")}
    same = all(
        set(f["doc_id"] for f in rrf_rows[cid]["found"]) == set(f["doc_id"] for f in ce_rows[cid]["found"])
        for cid in rrf_rows
    )
    record("Reranked list is a permutation of the same 20 candidates", same, f"{len(rrf_rows)} claims")


def check_dense_matches_lr2() -> None:
    rank_runs = sorted((ROOT / "runs").glob("*rank_dev*"))
    lr2_runs = sorted((ROOT.parent / "lr2_rag_scifact" / "runs").glob("*rag_k3*"))
    if not rank_runs or not lr2_runs:
        record("Dense top-5 equals the LR2 top-5", False, "missing runs")
        return
    dense = {int(r["claim_id"]): [f["doc_id"] for f in r["found"][:5]] for r in read_jsonl(rank_runs[-1] / "rankings" / "dense.jsonl")}
    lr2 = {int(r["claim_id"]): [f["doc_id"] for f in r["found"][:5]] for r in read_jsonl(lr2_runs[-1] / "results.jsonl")}
    common = sorted(set(dense) & set(lr2))
    equal = sum(1 for cid in common if dense[cid] == lr2[cid])
    record("Dense top-5 equals the LR2 top-5", equal == len(common), f"{equal}/{len(common)} claims")


def main() -> int:
    check_bm25()
    check_rrf()
    check_dense_matches_lr2()
    check_candidates_unchanged()
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
