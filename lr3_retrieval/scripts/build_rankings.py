#!/usr/bin/env python
"""Build the four rankings of LR3 for one split: dense, BM25, RRF, RRF + cross-encoder.

    python scripts/build_rankings.py --split dev
    python scripts/build_rankings.py --split holdout

Writes runs/<run_id>/rankings/{dense,bm25,rrf,rrf_ce}.jsonl plus timings.json.
Only the first three documents of these lists are later passed to the model.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.bm25 import BM25
from src.common import (
    ROOT,
    RunDir,
    git,
    make_run_id,
    read_json,
    read_jsonl,
    sha256_file,
    utc_now,
    versions,
    write_json,
    write_yaml,
)
from src.fusion import rrf, rrf_contributions
from src.index import check_index_integrity, encode_queries, load_encoder, load_index, query_prefix
from src.rerank import CrossEncoder
from src.scifact import doc_text, load_claims, load_corpus


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "holdout"], required=True)
    p.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--cross-encoder", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--rrf-c", type=float, default=60.0)
    p.add_argument("--run-root", default="runs")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    split_path = ROOT / "data" / "claims_public_dev.jsonl"
    if args.split == "holdout":
        split_path = ROOT / "data" / "claims_public_holdout.jsonl"
    claims = read_jsonl(split_path)

    corpus = load_corpus()
    emb, doc_ids = load_index()
    meta = check_index_integrity()
    encoder = load_encoder(args.encoder)
    prefix = query_prefix(args.encoder)

    run_id = make_run_id(f"rank_{args.split}", str(len(claims)))
    rd = RunDir(ROOT / args.run_root, run_id)
    rd.start(
        experiment="lr3",
        split=args.split,
        n_claims=len(claims),
        depth=args.depth,
        rrf_c=args.rrf_c,
        commit=git("rev-parse", "HEAD"),
        versions=versions(),
        encoder={"name": args.encoder, "revision": meta.get("hf_revision")},
        cross_encoder=args.cross_encoder,
        data={
            "claims": {"path": str(split_path.relative_to(ROOT)), "sha256": sha256_file(split_path)},
            "index": {"path": meta["index_path"], "sha256": meta["index_sha256"]},
            "corpus": {"path": "data/corpus.jsonl", "sha256": sha256_file(ROOT / "data" / "corpus.jsonl")},
        },
    )
    write_yaml(rd.file("config.yaml"), vars(args))

    print(f"BM25 index over {len(corpus)} documents ...", flush=True)
    t0 = time.perf_counter()
    bm25 = BM25(sorted(corpus), [doc_text(corpus[i]) for i in sorted(corpus)])
    print(f"  built in {time.perf_counter() - t0:.1f}s", flush=True)
    ce = CrossEncoder(args.cross_encoder)

    out_dir = rd.path / "rankings"
    out_dir.mkdir(exist_ok=True)
    files = {v: open(out_dir / f"{v}.jsonl", "w", encoding="utf-8") for v in ("dense", "bm25", "rrf", "rrf_ce")}
    timings = {v: [] for v in ("dense", "bm25", "rrf", "rrf_ce")}
    import json

    for i, claim in enumerate(claims):
        cid, text = int(claim["id"]), claim["claim"]
        query = prefix + text

        t = time.perf_counter()
        qvec = encode_queries(encoder, [text], prefix)[0]
        scores = emb @ qvec
        order = np.argsort(-scores, kind="stable")[: args.depth]
        dense = [(doc_ids[j], float(scores[j])) for j in order]
        dense.sort(key=lambda p: (-p[1], p[0]))
        timings["dense"].append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        bm = bm25.search(text, top_k=args.depth)
        timings["bm25"].append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        fused = rrf([[d for d, _ in dense], [d for d, _ in bm]], depth=args.depth, c=args.rrf_c, top=args.depth)
        timings["rrf"].append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        docs_for_ce = [doc_text(corpus[int(d)]) for d, _ in fused]
        ce_scores = ce.score(text, docs_for_ce)
        reranked = sorted(
            ((int(d), float(s)) for (d, _), s in zip(fused, ce_scores)),
            key=lambda p: (-p[1], p[0]),
        )[: args.depth]
        timings["rrf_ce"].append((time.perf_counter() - t) * 1000)

        records = {
            "dense": {"found": [{"doc_id": str(d), "score": s, "rank": r} for r, (d, s) in enumerate(dense, 1)]},
            "bm25": {"found": [{"doc_id": str(d), "score": s, "rank": r} for r, (d, s) in enumerate(bm, 1)]},
            "rrf": {
                "found": [
                    {
                        "doc_id": str(d),
                        "score": s,
                        "rank": r,
                        "contrib": rrf_contributions(
                            [[x for x, _ in dense], [x for x, _ in bm]], d, depth=args.depth, c=args.rrf_c
                        ),
                        "dense_rank": next((k for k, (x, _) in enumerate(dense, 1) if x == d), None),
                        "bm25_rank": next((k for k, (x, _) in enumerate(bm, 1) if x == d), None),
                    }
                    for r, (d, s) in enumerate(fused, 1)
                ]
            },
            "rrf_ce": {
                "found": [{"doc_id": str(d), "score": s, "rank": r} for r, (d, s) in enumerate(reranked, 1)],
                "candidates": [str(d) for d, _ in fused],
            },
        }
        for variant, payload in records.items():
            files[variant].write(
                json.dumps({"claim_id": cid, "split": args.split, "variant": variant, **payload}, ensure_ascii=False) + "\n"
            )
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(claims)} claims", flush=True)

    for fh in files.values():
        fh.close()

    summary = {
        "n_claims": len(claims),
        "depth": args.depth,
        "rrf_c": args.rrf_c,
        "timings_ms": {
            v: {
                "median": round(statistics.median(t), 2),
                "min": round(min(t), 2),
                "max": round(max(t), 2),
            }
            for v, t in timings.items()
        },
        "n_docs_in_corpus": len(corpus),
        "encoder": args.encoder,
        "cross_encoder": args.cross_encoder,
        "finished_at": utc_now(),
    }
    write_json(rd.file("metrics.json"), summary)
    rd.complete(metrics=summary)
    print(f"run_id {run_id}")
    print(json.dumps(summary["timings_ms"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
