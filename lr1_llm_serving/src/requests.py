"""Build requests of a given token length from a public-domain book.

The cut is done on whole paragraphs using the token counts reported by the
server's own tokenizer (`POST /tokenize`), so the prompt length is controlled
with the tokenizer of the model that will read it. The final length is always
read back from `usage.prompt_tokens`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import requests

INSTRUCTION = "Summarize the following text in one sentence."


def split_sentences(paragraph: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph.strip()) if s.strip()]


class Tokenizer:
    def __init__(self, base_url: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]
        self.session = requests.Session()
        self.timeout = timeout

    def tokens(self, text: str) -> list[int]:
        r = self.session.post(
            f"{self.base_url}/tokenize",
            json={"content": text},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["tokens"]

    def count(self, text: str) -> int:
        return len(self.tokens(text))


class Book:
    """Paragraph-level token counts of the source text (cached on disk)."""

    def __init__(self, text_path: Path, tokenizer: Tokenizer, cache_path: Path):
        self.text_path = text_path
        self.tokenizer = tokenizer
        self.cache_path = cache_path
        raw = text_path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in raw.replace("\r\n", "\n").split("\n\n")]
        self.paragraphs = [p for p in paragraphs if len(p.split()) >= 8]
        self.counts = self._load_or_count()

    def _load_or_count(self) -> list[int]:
        if self.cache_path.exists():
            cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if cached.get("n_paragraphs") == len(self.paragraphs) and cached.get(
                "sha_text"
            ) == _sha(self.text_path):
                return cached["counts"]
        counts = []
        for i, p in enumerate(self.paragraphs):
            counts.append(self.tokenizer.count(p))
            if (i + 1) % 250 == 0:
                print(f"  tokenized {i + 1}/{len(self.paragraphs)} paragraphs", flush=True)
        payload = {
            "n_paragraphs": len(self.paragraphs),
            "sha_text": _sha(self.text_path),
            "counts": counts,
            "total_tokens": int(sum(counts)),
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(payload), encoding="utf-8")
        return counts

    def build(self, target_tokens: int, request_id: str, start_index: int = 0,
              template_overhead: int = 32) -> tuple[list[dict], dict]:
        """Return chat messages whose prompt is about `target_tokens` long.

        Whole paragraphs are added while they fit, then single sentences of the
        next paragraph top the prompt up to the budget: the result is within a
        couple of tokens of the requested length instead of overshooting by a
        whole paragraph.
        """
        budget = max(16, int(target_tokens) - template_overhead)
        n = len(self.paragraphs)
        chosen, used = [], 0
        i = start_index % n
        while len(chosen) < n and used + self.counts[i] <= budget:
            chosen.append(self.paragraphs[i])
            used += self.counts[i]
            i = (i + 1) % n
        tail = ""
        if len(chosen) < n and budget - used > 12:
            for sentence in split_sentences(self.paragraphs[i]):
                piece = (" " if (tail or chosen) else "") + sentence
                cost = self.tokenizer.count(piece)
                if used + cost > budget:
                    break
                tail += piece
                used += cost
        body = "\n\n".join(chosen) + tail
        content = f"[request {request_id}]\n{INSTRUCTION}\n\n{body}"
        messages = [{"role": "user", "content": content}]
        info = {
            "target_tokens": int(target_tokens),
            "estimated_tokens": int(used),
            "paragraphs": len(chosen),
            "start_index": int(start_index % n),
            "chars": len(content),
        }
        return messages, info

    def different_text(self, target_tokens: int, request_id: str, start_index: int) -> tuple[list[dict], dict]:
        return self.build(target_tokens, request_id, start_index)


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
