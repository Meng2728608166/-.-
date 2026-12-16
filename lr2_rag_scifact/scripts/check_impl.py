#!/usr/bin/env python
"""Checks before the experiments of LR2 (section 3.4 of the lab).

    python scripts/check_impl.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.index import encode_queries, load_encoder, query_prefix
from src.prompts import parse_answer

RESULTS: list[tuple[str, bool, str]] = []


def record(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def check_metric_formula() -> None:
    """Two relevant docs, one found at rank 3: Hit@3=1, Recall@3=0.5, RR@3=1/3."""
    rel = {"A", "B"}
    top = ["C", "D", "A", "E"]
    for k, expect in ((3, (1, 0.5, 1 / 3)), (1, (0, 0.0, 0.0))):
        found = set(top[:k])
        hit = 1 if rel & found else 0
        recall = len(rel & found) / len(rel)
        rr = 0.0
        for rank, d in enumerate(top[:k], start=1):
            if d in rel:
                rr = 1 / rank
                break
        got = (hit, recall, round(rr, 6))
        record(f"search metrics at k={k}", got == (expect[0], expect[1], round(expect[2], 6)), str(got))


def check_rationale_detector() -> None:
    passed = [{"doc_id": "1", "sentences": [0, 1, 2]}]
    gold = {"1": [[2]]}
    ok_full = any(set(s).issubset(set(passed[0]["sentences"])) for s in gold["1"])
    gold_broken = {"1": [[3]]}
    ok_broken = any(set(s).issubset(set(passed[0]["sentences"])) for s in gold_broken["1"])
    record("rationale passed is detected", ok_full is True and ok_broken is False)


def check_parse_validation() -> None:
    passed = {"13734012": {0, 4}}
    cases = [
        ('{"label": "SUPPORT", "doc_id": "13734012", "sentences": [4]}', True, "ok"),
        ('{"label": "MAYBE", "doc_id": "13734012", "sentences": [4]}', False, "invalid"),
        ('{"label": "SUPPORT", "doc_id": "13734012", "sentences": [4], "why": "x"}', False, "invalid"),
        ('{"label": "SUPPORT", "doc_id": "13734012", "sentences": [7]}', False, "invalid"),
        ('{"label": "NOINFO", "doc_id": null, "sentences": []}', True, "ok"),
        ('not json at all', False, "unparsed"),
    ]
    all_ok = True
    for raw, should_pass, prefix in cases:
        parsed, status = parse_answer(raw, passed)
        ok = (parsed is not None) == should_pass and status.startswith(prefix)
        all_ok &= ok
        if not ok:
            print("   case failed:", raw, status)
    record("answer parser accepts valid and rejects invalid answers", all_ok)


def check_query_document_similarity() -> None:
    model = load_encoder("BAAI/bge-small-en-v1.5")
    text = "Of the 32,441 appendix samples 16 were positive for abnormal PrP."
    d = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
    same = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
    sim_same = float(np.dot(same, d))
    q = encode_queries(model, [text], query_prefix("BAAI/bge-small-en-v1.5"))[0]
    sim_pref = float(np.dot(q, d))
    record("same text as query and as document: cos ~ 1", sim_same > 0.9999, f"{sim_same:.5f}")
    record("with the BGE query instruction: cos stays close to 1", sim_pref > 0.9, f"{sim_pref:.4f}")


def main() -> int:
    check_metric_formula()
    check_rationale_detector()
    check_parse_validation()
    try:
        check_query_document_similarity()
    except Exception as exc:  # noqa: BLE001
        record("cosine(query, same text as document) > 0.98", False, f"encoder unavailable: {exc}")
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
