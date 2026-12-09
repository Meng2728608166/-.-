#!/usr/bin/env python
"""Download "Pride and Prejudice" (Project Gutenberg #1342) and record its hash."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from src.harness import ROOT, sha256_file, write_json

URL = "https://www.gutenberg.org/files/1342/1342-0.txt"
FALLBACK = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"


def main() -> int:
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    out = data_dir / "pride_and_prejudice.txt"
    src = URL
    if not out.exists():
        r = requests.get(src, timeout=120, headers={"User-Agent": "lr1-experiment/1.0"})
        if r.status_code != 200:
            src = FALLBACK
            r = requests.get(src, timeout=120, headers={"User-Agent": "lr1-experiment/1.0"})
        r.raise_for_status()
        r.encoding = "utf-8"
        out.write_text(r.text, encoding="utf-8")
    text = out.read_text(encoding="utf-8")
    manifest = {
        "datasets": {
            "pride_and_prejudice": {
                "source": "Project Gutenberg, ebook #1342",
                "url": src,
                "path": "data/pride_and_prejudice.txt",
                "sha256": sha256_file(out),
                "chars": len(text),
                "words": len(text.split()),
                "used_for": "prompts of a given token length (LR1 experiments 1-3)",
            }
        }
    }
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        old.setdefault("datasets", {}).update(manifest["datasets"])
        manifest = old
    write_json(manifest_path, manifest)
    print(f"{out} {manifest['datasets']['pride_and_prejudice']['sha256']}")
    print(f"chars={len(text)} words={len(text.split())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
