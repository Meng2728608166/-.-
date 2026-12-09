"""Dense index over the SciFact corpus (sentence-transformers, cosine similarity)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .common import ROOT, read_json, sha256_file, write_json
from .scifact import doc_text

# Instruction recommended by the bge-small-en-v1.5 model card for retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_encoder(name: str, revision: str | None = None):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, revision=revision, device="cpu")


def query_prefix(name: str) -> str:
    return BGE_QUERY_PREFIX if "bge" in name.lower() else ""


def encode_documents(model, corpus: dict[int, dict]) -> tuple[np.ndarray, list[int], dict]:
    doc_ids = sorted(corpus)
    texts = [doc_text(corpus[i]) for i in doc_ids]
    max_len = int(model.max_seq_length)
    tok = model.tokenizer
    lengths = [len(tok(t, add_special_tokens=False, truncation=False)["input_ids"]) for t in texts]
    truncated = sum(1 for n in lengths if n > max_len)

    emb = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    meta = {
        "encoder": model[0].auto_model.config._name_or_path if hasattr(model[0].auto_model.config, "_name_or_path") else None,
        "dim": int(emb.shape[1]),
        "max_seq_length": max_len,
        "n_docs": len(doc_ids),
        "doc_length_tokens": {
            "mean": float(np.mean(lengths)),
            "median": float(np.median(lengths)),
            "max": int(np.max(lengths)),
        },
        "truncated_docs": int(truncated),
        "truncated_share": float(truncated / len(doc_ids)),
        "normalized": True,
        "query_prefix": BGE_QUERY_PREFIX,
    }
    return emb, doc_ids, meta


def save_index(emb: np.ndarray, doc_ids: list[int], meta: dict, path: Path) -> str:
    np.savez_compressed(path, embeddings=emb, doc_ids=np.asarray(doc_ids, dtype=np.int64))
    digest = sha256_file(path)
    meta = dict(meta)
    meta["index_path"] = str(path.relative_to(ROOT))
    meta["index_sha256"] = digest
    write_json(ROOT / "data" / "index_meta.json", meta)
    return digest


def load_index(path: Path | None = None):
    path = path or ROOT / "data" / "index.npz"
    data = np.load(path)
    return data["embeddings"], [int(x) for x in data["doc_ids"]]


def encode_queries(model, texts: list[str], prefix: str) -> np.ndarray:
    return model.encode(
        [prefix + t for t in texts],
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)


def search(query_vec: np.ndarray, emb: np.ndarray, doc_ids: list[int], top_k: int = 5):
    scores = emb @ query_vec
    order = np.argsort(-scores)[:top_k]
    return [(doc_ids[i], float(scores[i])) for i in order]


def check_index_integrity(meta_path: Path | None = None) -> dict:
    meta = read_json(meta_path or ROOT / "data" / "index_meta.json")
    actual = sha256_file(ROOT / meta["index_path"])
    if actual != meta["index_sha256"]:
        raise ValueError("index matrix does not match data/index_meta.json")
    return meta
