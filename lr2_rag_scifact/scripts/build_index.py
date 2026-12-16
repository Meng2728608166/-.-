#!/usr/bin/env python
"""Encode the corpus once and save the embedding matrix with its passport."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, write_json
from src.index import encode_documents, load_encoder, save_index
from src.scifact import load_corpus


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--revision", default=None, help="pin the encoder revision (commit hash)")
    p.add_argument("--out", default="data/index.npz")
    args = p.parse_args(argv)

    corpus = load_corpus()
    print(f"corpus: {len(corpus)} documents")
    model = load_encoder(args.encoder, args.revision)
    emb, doc_ids, meta = encode_documents(model, corpus)
    meta["encoder_name"] = args.encoder
    meta["encoder_revision"] = args.revision or "main (see data/index_meta.json: hf_revision)"
    try:
        from huggingface_hub import model_info

        info = model_info(args.encoder)
        meta["hf_revision"] = info.sha
    except Exception:  # noqa: BLE001
        meta["hf_revision"] = None
    digest = save_index(emb, doc_ids, meta, ROOT / args.out)
    print(f"dim={meta['dim']} docs={meta['n_docs']} truncated={meta['truncated_share']:.3f}")
    print(f"index {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
