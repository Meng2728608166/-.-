#!/usr/bin/env python
"""Sensitivity of RRF to the constant c: recompute dev metrics for c = 1 and c = 60.

    python scripts/rrf_constant.py

Uses the saved rankings, so no model calls are made (defence question 7 of LR3).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl, write_json
from src.fusion import rrf
from src.scifact import claim_label, gold_rationales, load_claims


def metrics(found: dict[int, list[str]], ids: list[int], claims: dict[int, dict], depth: int) -> dict:
    hits, recalls, rrs = [], [], []
    for cid in ids:
        gold = set(gold_rationales(claims[cid]))
        top = found[cid][:depth]
        inter = gold & set(top)
        hits.append(1.0 if inter else 0.0)
        recalls.append(len(inter) / len(gold) if gold else 0.0)
        rr = 0.0
        for rank, doc in enumerate(top, start=1):
            if doc in gold:
                rr = 1.0 / rank
                break
        rrs.append(rr)
    return {"hit": sum(hits) / len(hits), "recall": sum(recalls) / len(recalls), "mrr": sum(rrs) / len(rrs)}


def main() -> int:
    run = sorted((ROOT / "runs").glob("*rank_dev*"))[-1]
    dense = {int(r["claim_id"]): [f["doc_id"] for f in r["found"]] for r in read_jsonl(run / "rankings" / "dense.jsonl")}
    bm25 = {int(r["claim_id"]): [f["doc_id"] for f in r["found"]] for r in read_jsonl(run / "rankings" / "bm25.jsonl")}
    claims = {int(c["id"]): c for c in load_claims("dev")}
    ids = [cid for cid in dense if claim_label(claims[cid]) in ("SUPPORT", "CONTRADICT")]

    out = {}
    for c in (1.0, 10.0, 60.0):
        fused = {cid: [str(d) for d, _ in rrf([dense[cid], bm25[cid]], depth=20, c=c, top=20)] for cid in ids}
        out[f"c={c:g}"] = metrics(fused, ids, claims, 3)
        print(f"c={c:g}: Hit@3={out[f'c={c:g}']['hit'] * 100:.1f}% "
              f"Recall@3={out[f'c={c:g}']['recall'] * 100:.1f}% MRR@3={out[f'c={c:g}']['mrr']:.3f}")
    write_json(ROOT / "reports" / "rrf_constant.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
