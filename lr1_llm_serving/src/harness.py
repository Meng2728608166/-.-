"""Run directories, hashing and MLflow helpers for the LR1 experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def read_yaml(path: Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def write_yaml(path: Path, obj) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(obj, fh, sort_keys=False, allow_unicode=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_run_id(name: str, salt: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    tail = hashlib.sha256(f"{name}|{salt}|{stamp}".encode()).hexdigest()[:6]
    return f"{stamp}_{name}_{tail}"


def resolve_git() -> str:
    found = shutil.which("git")
    if found:
        return found
    for candidate in (
        os.environ.get("GIT_EXE"),
        r"D:\新建文件夹\_tools\git\bin\git.exe",
        r"C:\Program Files\Git\bin\git.exe",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError("git not found")


def git(*args: str) -> str:
    out = subprocess.run([resolve_git(), *args], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def versions() -> dict:
    import importlib

    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("openai", "numpy", "mlflow"):
        try:
            out[mod] = getattr(importlib.import_module(mod), "__version__", None)
        except Exception:  # pragma: no cover
            out[mod] = None
    return out


class RunDir:
    def __init__(self, root: Path, run_id: str):
        self.path = Path(root) / run_id
        self.path.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.path / "metadata.json"
        self.meta: dict = {}

    def file(self, name: str) -> Path:
        return self.path / name

    def start(self, **fields) -> None:
        self.meta = {
            "run_id": self.path.name,
            "status": "running",
            "started_at": utc_now(),
            "finished_at": None,
            **fields,
        }
        write_json(self.meta_path, self.meta)

    def complete(self, **fields) -> None:
        self.meta.update(fields)
        self.meta["status"] = "completed"
        self.meta["finished_at"] = utc_now()
        write_json(self.meta_path, self.meta)

    def fail(self, exc: BaseException, tb: str) -> None:
        self.meta["status"] = "failed"
        self.meta["finished_at"] = utc_now()
        self.meta["error"] = {"type": type(exc).__name__, "message": str(exc)}
        write_json(self.meta_path, self.meta)
        (self.path / "error.txt").write_text(tb, encoding="utf-8")


def append_jsonl(path: Path, record: dict, flush: bool = True) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if flush:
            fh.flush()
            os.fsync(fh.fileno())


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    fieldnames = fieldnames or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def percentile(values: list[float], q: float) -> float:
    import numpy as np

    return float(np.percentile(np.asarray(values, dtype=float), q))


def timer() -> float:
    return time.perf_counter()
