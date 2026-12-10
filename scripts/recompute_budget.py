"""Recompute context coverage with a smaller budget, without calling the model.

    python scripts/recompute_budget.py --budget 1024

Takes the documents that the RAG run actually found, re-assembles the context
with another budget and reports how often the gold rationale still fits. This is
the post-hoc check asked for in the LR2 defence question 7.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl, read_yaml, write_json
from src.context import Tokenizer, assemble
from src.prompts import rag_parts
from src.scifact import claim_label, gold_rationales, load_claims, load_corpus


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--run", default=None, help="RAG run directory (default: latest rag_k3)")
    args = p.parse_args(argv)

    run_dir = Path(args.run) if args.run else sorted((ROOT / "runs").glob("*rag_k3*"))[-1]
    rows = read_jsonl(run_dir / "results.jsonl")
    claims = {int(c["id"]): c for c in load_claims("dev")}
    corpus = load_corpus()
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    tok = Tokenizer(endpoint["base_url"])

    out = []
    for r in rows:
        cid = int(r["claim_id"])
        label = claim_label(claims[cid])
        if label not in ("SUPPORT", "CONTRADICT"):
            continue
        found = [(int(f["doc_id"]), float(f["score"])) for f in r["found"][:3]]
        preamble, tail = rag_parts(r["claim"])
        block, passed, tokens = assemble(found, corpus, preamble, tail, args.budget, tok, margin=48)
        by_doc = {x["doc_id"]: set(x["sentences"]) for x in passed}
        gold = gold_rationales(claims[cid])
        covered = any(set(s).issubset(by_doc.get(d, set())) for d, lists in gold.items() for s in lists)
        out.append({"claim_id": cid, "covered": covered, "tokens": tokens,
                    "docs": len(passed), "sentences": sum(len(x["sentences"]) for x in passed)})

    result = {
        "budget": args.budget,
        "run": run_dir.name,
        "n_q_plus": len(out),
        "coverage": sum(1 for x in out if x["covered"]) / len(out),
        "mean_passed_docs": statistics.mean(x["docs"] for x in out),
        "mean_passed_sentences": statistics.mean(x["sentences"] for x in out),
        "mean_prompt_tokens": statistics.mean(x["tokens"] for x in out),
    }
    write_json(ROOT / "reports" / f"budget{args.budget}.json", result)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
