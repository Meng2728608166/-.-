"""Build data/split.json and data/manifest.json (run once, before any training)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import sklearn

from src.common import ROOT, sha256_file, write_json
from src.data import check_split, dataset_fingerprint, load_digits, make_split


def main() -> int:
    split = make_split(split_seed=0)
    check_split(split)
    split_path = ROOT / "data" / "split.json"
    write_json(split_path, split)
    digest = sha256_file(split_path)

    X, y = load_digits()
    manifest = {
        "course": "Intelligent systems practicum",
        "datasets": {
            "digits": {
                "source": "scikit-learn.load_digits",
                "version": f"scikit-learn {sklearn.__version__}",
                "n_records": int(len(y)),
                "shape": list(X.shape),
                "features": "8x8 pixel intensities, dtype uint8 0..16, divided by 16",
                "labels": sorted(int(v) for v in np.unique(y)),
                "sha256_content": dataset_fingerprint(),
                "notes": "bundled with scikit-learn, nothing is downloaded",
            },
            "digits_split": {
                "path": "data/split.json",
                "sha256": digest,
                "n_records": 1797,
                "sizes": split["sizes"],
                "split_seed": split["split_seed"],
                "rule": split["rule"],
                "checks": "no overlap, union = 1797, all 10 classes in every part",
            },
        },
    }
    write_json(ROOT / "data" / "manifest.json", manifest)
    print("sizes", split["sizes"])
    print("sha256", digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
