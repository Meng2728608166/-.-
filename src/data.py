"""Data loading, the fixed split and its integrity checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import ROOT, sha256_file, read_json


def load_digits():
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    return X.astype(np.float32) / 16.0, y.astype(np.int64)


def make_split(split_seed: int = 0) -> dict:
    """Stratified 1077 / 360 / 360 split, exactly as in the lab appendix."""
    from sklearn.model_selection import train_test_split

    _, y = load_digits()
    idx = np.arange(len(y))
    rest, test = train_test_split(
        idx, test_size=0.2, stratify=y, random_state=split_seed
    )
    train, val = train_test_split(
        rest, test_size=0.25, stratify=y[rest], random_state=split_seed
    )
    return {
        "split_seed": split_seed,
        "rule": (
            "sklearn.model_selection.train_test_split, stratify by class: "
            "test = 20% of all, val = 25% of the remaining, train = rest; "
            "random_state = split_seed = 0"
        ),
        "sizes": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "train": sorted(int(i) for i in train),
        "val": sorted(int(i) for i in val),
        "test": sorted(int(i) for i in test),
    }


def check_split(split: dict) -> None:
    parts = {k: split[k] for k in ("train", "val", "test")}
    all_ids = parts["train"] + parts["val"] + parts["test"]
    assert len(set(all_ids)) == len(all_ids) == 1797, "split parts overlap or lose rows"
    assert set(all_ids) == set(range(1797)), "split does not cover all rows"
    _, y = load_digits()
    for name, ids in parts.items():
        assert len(ids) > 0, f"{name} is empty"
        classes = set(y[ids].tolist())
        assert classes == set(range(10)), f"{name} is missing classes: {classes}"


def load_split(verify: bool = True) -> dict:
    split_path = ROOT / "data" / "split.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"{split_path} is missing; run `python scripts/make_split.py` first"
        )
    split = read_json(split_path)
    if split["sizes"] != {"train": 1077, "val": 360, "test": 360}:
        raise ValueError(f"unexpected split sizes: {split['sizes']}")
    if verify:
        manifest = read_json(ROOT / "data" / "manifest.json")
        entry = manifest["datasets"]["digits_split"]
        digest = sha256_file(split_path)
        if digest != entry["sha256"]:
            raise ValueError(
                "data/split.json does not match data/manifest.json "
                f"({digest[:12]} != {entry['sha256'][:12]})"
            )
        check_split(split)
    return split


def get_arrays(split: dict):
    X, y = load_digits()
    out = {}
    for name in ("train", "val", "test"):
        ids = np.asarray(split[name], dtype=np.int64)
        out[name] = (X[ids], y[ids], ids)
    return out


def dataset_fingerprint() -> str:
    from .common import sha256_bytes

    X, y = load_digits()
    return sha256_bytes(X.tobytes() + y.tobytes())
