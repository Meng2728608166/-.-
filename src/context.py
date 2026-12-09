"""Context assembly under a token budget, and exact prompt token counting."""
from __future__ import annotations

import requests


class Tokenizer:
    """Token counting through the tokenizer of the served model."""

    def __init__(self, base_url: str, timeout: float = 120.0):
        self.root = base_url.rstrip("/")
        if self.root.endswith("/v1"):
            self.root = self.root[: -len("/v1")]
        self.session = requests.Session()
        self.timeout = timeout
        self._overhead: int | None = None

    def tokens(self, text: str) -> list[int]:
        r = self.session.post(f"{self.root}/tokenize", json={"content": text}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["tokens"]

    def count(self, text: str) -> int:
        return len(self.tokens(text))

    def apply_template(self, messages: list[dict]) -> str:
        r = self.session.post(
            f"{self.root}/apply-template", json={"messages": messages}, timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()["prompt"]

    def overhead(self) -> int:
        """Tokens added by the chat template around a user message."""
        if self._overhead is None:
            empty = self.apply_template([{"role": "user", "content": ""}])
            self._overhead = self.count(empty) - self.count("")
        return self._overhead

    def prompt_tokens(self, messages: list[dict]) -> int:
        content = "".join(m.get("content", "") for m in messages)
        return self.count(content) + self.overhead()


def document_block(doc: dict, sentence_ids: list[int] | None = None) -> str:
    ids = range(len(doc["abstract"])) if sentence_ids is None else sentence_ids
    lines = [f"[doc_id={doc['doc_id']}] Title: {doc['title'].strip()}"]
    for i in ids:
        if 0 <= i < len(doc["abstract"]):
            lines.append(f"[{i}] {doc['abstract'][i].strip()}")
    return "\n".join(lines)


def assemble(
    found: list[tuple[int, float]],
    corpus: dict[int, dict],
    preamble: str,
    tail: str,
    budget: int,
    tok: Tokenizer,
    margin: int = 24,
) -> tuple[str, list[dict], int]:
    """Add documents in rank order until the prompt no longer fits the budget.

    Returns (documents block, passed documents with sentence numbers, prompt tokens).
    `preamble` is the instruction plus the claim, `tail` the output rules.
    """
    blocks: list[str] = []
    passed: list[dict] = []
    fixed_tokens = tok.count(preamble + tail) + tok.overhead()
    used = fixed_tokens
    limit = budget - margin
    for doc_id, score in found:
        doc = corpus[int(doc_id)]
        block = document_block(doc)
        cost = tok.count(block) + 2  # newline between blocks
        if used + cost <= limit:
            blocks.append(block)
            passed.append(
                {"doc_id": str(doc_id), "score": float(score), "sentences": list(range(len(doc["abstract"])))}
            )
            used += cost
            continue
        # partial document: add sentences while they fit, then stop
        kept: list[int] = []
        for i, sentence in enumerate(doc["abstract"]):
            piece = f"[{i}] {sentence.strip()}\n"
            piece_cost = tok.count(piece)
            if used + piece_cost > limit:
                break
            kept.append(i)
            used += piece_cost
        if kept:
            blocks.append(document_block(doc, kept))
            passed.append({"doc_id": str(doc_id), "score": float(score), "sentences": kept})
        break
    block = "\n".join(blocks)
    tokens = tok.count(preamble + block + tail) + tok.overhead()
    return block, passed, tokens
