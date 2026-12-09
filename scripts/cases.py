#!/usr/bin/env python
"""Pick the four trace cases of LR3 and write them to reports/cases.md."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl
from src.scifact import claim_label, gold_rationales, load_claims


def latest(pattern: str) -> Path:
    return sorted((ROOT / "runs").glob(pattern))[-1]


def ranks(found: list[dict], doc_id: str) -> int | None:
    for f in found:
        if f["doc_id"] == doc_id:
            return f["rank"]
    return None


def main() -> int:
    claims = {int(c["id"]): c for c in load_claims("dev")}
    rank_dir = latest("*rank_dev*")
    dense = {int(r["claim_id"]): r["found"] for r in read_jsonl(rank_dir / "rankings" / "dense.jsonl")}
    bm25 = {int(r["claim_id"]): r["found"] for r in read_jsonl(rank_dir / "rankings" / "bm25.jsonl")}
    rrf = {int(r["claim_id"]): r["found"] for r in read_jsonl(rank_dir / "rankings" / "rrf.jsonl")}
    ce = {int(r["claim_id"]): r["found"] for r in read_jsonl(rank_dir / "rankings" / "rrf_ce.jsonl")}

    def gold_doc(cid: int) -> str | None:
        gold = gold_rationales(claims[cid])
        return next(iter(gold)) if gold else None

    def hit(found: list[dict], cid: int, depth: int = 3) -> bool:
        return bool(set(gold_rationales(claims[cid])) & {f["doc_id"] for f in found[:depth]})

    ids = [cid for cid in dense if claim_label(claims[cid]) in ("SUPPORT", "CONTRADICT")]
    cases = {}

    for cid in ids:
        if not hit(dense[cid], cid) and hit(bm25[cid], cid):
            cases["bm25_wins"] = cid
            break
    for cid in ids:
        if hit(dense[cid], cid) and not hit(bm25[cid], cid):
            cases["dense_wins"] = cid
            break
    for cid in ids:
        g = gold_doc(cid)
        if g is None:
            continue
        d3 = [f["doc_id"] for f in dense[cid][:3]]
        b3 = [f["doc_id"] for f in bm25[cid][:3]]
        r3 = [f["doc_id"] for f in rrf[cid][:3]]
        if r3 != d3 and r3 != b3 and g in r3:
            cases["rrf_changes"] = cid
            break
    for cid in ids:
        g = gold_doc(cid)
        if g is None:
            continue
        before = ranks(rrf[cid], g)
        after = ranks(ce[cid], g)
        if before != after and after is not None and after <= 3:
            cases["ce_changes"] = cid
            break

    lines = ["# Разобранные случаи ЛР3", ""]
    for name, cid in cases.items():
        gold = gold_rationales(claims[cid])
        gdoc = next(iter(gold))
        lines.append(f"## {name}: утверждение {cid}")
        lines.append("")
        lines.append(f"«{claims[cid]['claim']}»  ")
        lines.append(f"Эталон: {claim_label(claims[cid])}, документ {gdoc}, предложения {gold[gdoc]}  ")
        lines.append("")
        lines.append("| вариант | ранг эталонного документа | первые три |")
        lines.append("|---|---|---|")
        for label, found in (("Dense", dense), ("BM25", bm25), ("RRF", rrf), ("RRF + CE", ce)):
            lines.append(f"| {label} | {ranks(found[cid], gdoc)} | {', '.join(f['doc_id'] for f in found[cid][:3])} |")
        lines.append("")
        contributions = {
            f["doc_id"]: f.get("contrib") for f in rrf[cid][:5] if f.get("contrib") is not None
        }
        if contributions:
            lines.append("Вклады RRF (dense, BM25) для первых документов: " + ", ".join(
                f"{d}: {c[0]:.4f} + {c[1]:.4f}" for d, c in contributions.items()) )
            lines.append("")
    (ROOT / "reports" / "cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({k: v for k, v in cases.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
