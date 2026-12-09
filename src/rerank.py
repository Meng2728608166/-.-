"""Cross-encoder reranker (LR3, section 2.3): pairs of claim and document, 512 tokens."""
from __future__ import annotations

import torch

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoder:
    def __init__(self, name: str = MODEL_NAME, batch_size: int = 16, max_length: int = 512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        self.batch_size = batch_size
        self.max_length = max_length
        self.name = name

    @torch.no_grad()
    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score claim/document pairs; only the second text is truncated."""
        out: list[float] = []
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start : start + self.batch_size]
            enc = self.tokenizer(
                [query] * len(batch),
                batch,
                truncation="only_second",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            logits = self.model(**enc).logits.squeeze(-1)
            out.extend(float(x) for x in logits.reshape(-1))
        return out
