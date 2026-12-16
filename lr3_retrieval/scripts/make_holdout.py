#!/usr/bin/env python
"""Write the public holdout claims (id and text only) and extend the data manifest."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_json, sha256_file, write_json
from src.scifact import load_claims, write_public


def main() -> int:
    split = read_json(ROOT / "data" / "split_dev.json")
    holdout = [int(x) for x in split["holdout"]]
    claims = load_claims("dev")
    write_public(claims, holdout, ROOT / "data" / "claims_public_holdout.jsonl")

    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["datasets"]["claims_public_holdout"] = {
        "path": "data/claims_public_holdout.jsonl",
        "sha256": sha256_file(ROOT / "data" / "claims_public_holdout.jsonl"),
        "records": len(holdout),
        "fields": ["id", "claim"],
        "note": "holdout is used once, for the final check of LR3; here only the text is public",
    }
    manifest["datasets"]["scifact_split"]["note"] = "dev 90 / holdout 210, fixed in LR2 and reused in LR3"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("holdout claims:", len(holdout))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
