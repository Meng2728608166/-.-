#!/usr/bin/env python
"""Fix the dev/holdout split before any experiment, and write the data manifest."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl, sha256_file, write_json
from src.scifact import (
    claim_label,
    gold_labels,
    load_claims,
    split_dev,
    write_public,
)


def main() -> int:
    claims = load_claims("dev")
    labels = {}
    dropped = []
    for c in claims:
        label = claim_label(c)
        if label is None:
            dropped.append(int(c["id"]))
        else:
            labels[int(c["id"])] = label

    dev, holdout = split_dev(claims, per_class=30)
    dev_set, holdout_set = set(dev), set(holdout)
    assert not (dev_set & holdout_set), "dev and holdout overlap"
    assert len(dev) == 90 and len(holdout) == 210, (len(dev), len(holdout))

    dev_counts = Counter(labels[i] for i in dev)
    hold_counts = Counter(labels[i] for i in holdout)
    assert dev_counts == Counter({"SUPPORT": 30, "CONTRADICT": 30, "NOINFO": 30}), dev_counts
    assert hold_counts == Counter({"NOINFO": 82, "SUPPORT": 94, "CONTRADICT": 34}), hold_counts

    data = ROOT / "data"
    write_json(
        data / "split_dev.json",
        {
            "rule": (
                "claims_dev.jsonl, per class sorted by sha256('scifact:<id>'), "
                "first 30 per class -> dev, the rest -> holdout"
            ),
            "dev": sorted(dev),
            "holdout": sorted(holdout),
            "dev_counts": dict(dev_counts),
            "holdout_counts": dict(hold_counts),
            "n_claims_total": len(claims),
            "excluded_multilabel": dropped,
        },
    )
    write_public(claims, sorted(dev), data / "claims_public_dev.jsonl")
    train = load_claims("train")
    write_public(train, [int(c["id"]) for c in train], data / "claims_public_train.jsonl")

    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"datasets": {}}
    manifest["datasets"]["scifact_release"] = {
        "source": "Allen Institute for AI, SciFact official release",
        "url": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
        "archive_sha256": sha256_file(data / "data.tar.gz"),
        "files": {
            name: {"sha256": sha256_file(data / name), "records": sum(1 for _ in open(data / name, encoding="utf-8"))}
            for name in ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")
        },
    }
    manifest["datasets"]["scifact_split"] = {
        "path": "data/split_dev.json",
        "sha256": sha256_file(data / "split_dev.json"),
        "dev": 90,
        "holdout": 210,
        "dev_counts": dict(dev_counts),
        "holdout_counts": dict(hold_counts),
        "note": "holdout is not used in LR2; it is kept for LR3",
    }
    manifest["datasets"]["claims_public_dev"] = {
        "path": "data/claims_public_dev.jsonl",
        "sha256": sha256_file(data / "claims_public_dev.jsonl"),
        "fields": ["id", "claim"],
        "note": "what the system is allowed to see: no evidence, no labels, no cited_doc_ids",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("dev", len(dev), dict(dev_counts))
    print("holdout", len(holdout), dict(hold_counts))
    print("multilabel excluded", dropped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
