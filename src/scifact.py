"""SciFact: loading, the label rule and the fixed dev/holdout split."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .common import ROOT, read_jsonl, write_json

CLASSES = ("SUPPORT", "CONTRADICT", "NOINFO")


def load_corpus(path: Path | None = None) -> dict[int, dict]:
    path = path or ROOT / "data" / "corpus.jsonl"
    corpus = {}
    for row in read_jsonl(path):
        corpus[int(row["doc_id"])] = {
            "doc_id": int(row["doc_id"]),
            "title": row["title"],
            "abstract": list(row["abstract"]),
        }
    return corpus


def load_claims(name: str = "dev", path: Path | None = None) -> list[dict]:
    path = path or ROOT / "data" / f"claims_{name}.jsonl"
    return read_jsonl(path)


def claim_label(claim: dict) -> str | None:
    """NOINFO for empty evidence, else the single rationale label (None = drop)."""
    labels = {r["label"] for rs in claim["evidence"].values() for r in rs}
    if not claim["evidence"]:
        return "NOINFO"
    return labels.pop() if len(labels) == 1 else None


def split_dev(claims: list[dict], per_class: int = 30) -> tuple[list[int], list[int]]:
    by_class: dict[str, list[int]] = {}
    for c in claims:
        label = claim_label(c)
        if label is None:
            continue
        by_class.setdefault(label, []).append(int(c["id"]))
    dev, holdout = [], []
    for label in CLASSES:
        ids = sorted(by_class[label], key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest())
        dev += ids[:per_class]
        holdout += ids[per_class:]
    return dev, holdout


def doc_text(doc: dict) -> str:
    """Title, newline, sentences of the abstract separated by spaces."""
    return doc["title"].strip() + "\n" + " ".join(s.strip() for s in doc["abstract"])


def gold_rationales(claim: dict) -> dict[str, list[list[int]]]:
    """doc_id -> list of sentence lists (each list is one rationale)."""
    out: dict[str, list[list[int]]] = {}
    for doc_id, reasons in claim["evidence"].items():
        out[str(doc_id)] = [sorted(int(s) for s in r["sentences"]) for r in reasons]
    return out


def gold_labels(claim: dict) -> set[str]:
    return {r["label"] for rs in claim["evidence"].values() for r in rs}


def public_claims(claims: list[dict], ids: list[int]) -> list[dict]:
    """What the system may see: identifier and claim text, no evidence or labels."""
    keep = set(ids)
    return [{"id": int(c["id"]), "claim": c["claim"]} for c in claims if int(c["id"]) in keep]


def write_public(claims: list[dict], ids: list[int], path: Path) -> None:
    rows = public_claims(claims, ids)
    with open(path, "w", encoding="utf-8") as fh:
        import json

        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
