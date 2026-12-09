"""Download the official SciFact release and check its checksum."""
from __future__ import annotations

import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from src.common import ROOT, sha256_file

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
EXPECTED = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
NEEDED = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")


def main() -> int:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    archive = data / "data.tar.gz"
    if not archive.exists():
        print(f"downloading {URL}")
        r = requests.get(URL, timeout=600, stream=True)
        r.raise_for_status()
        with open(archive, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    digest = sha256_file(archive)
    print(f"sha256 {digest}")
    if digest != EXPECTED:
        raise SystemExit(f"checksum mismatch: {digest} != {EXPECTED}")
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            name = Path(member.name).name
            if name.startswith("._") or not member.isfile():
                continue
            if name in NEEDED:
                with tf.extractfile(member) as fh:
                    (data / name).write_bytes(fh.read())
    for name in NEEDED:
        p = data / name
        print(f"{name}: {p.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
