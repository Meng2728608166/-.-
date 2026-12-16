"""Shared helpers: paths, hashing, git, run directories, JSON/YAML I/O."""
from __future__ import annotations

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


# --------------------------------------------------------------------------- #
# hashing / json
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)


def write_yaml(path: Path, obj) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(obj, fh, sort_keys=False, allow_unicode=True)


def read_yaml(path: Path) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------- #
# git
# --------------------------------------------------------------------------- #
def resolve_git() -> str:
    """Find git: PATH first, then $GIT_EXE, then the portable install used here."""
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
    raise RuntimeError("git executable not found; install git or set GIT_EXE")


def git(*args: str) -> str:
    out = subprocess.run(
        [resolve_git(), *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if out.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed ({out.returncode}): {out.stderr.strip()}"
        )
    return out.stdout.strip()


def git_commit() -> str:
    return git("rev-parse", "HEAD")


def git_dirty() -> str:
    """Return the porcelain status of the working tree ('' when clean)."""
    return git("status", "--porcelain")


# --------------------------------------------------------------------------- #
# run directories
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_run_id(config_name: str, seed: int, salt: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    tail = hashlib.sha256(f"{config_name}|{seed}|{salt}|{stamp}".encode()).hexdigest()[:6]
    return f"{stamp}_{config_name}_s{seed}_{tail}"


def versions() -> dict:
    import importlib

    out = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for mod in ("torch", "sklearn", "optuna", "mlflow", "numpy"):
        try:
            m = importlib.import_module(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:  # pragma: no cover - optional at import time
            out[mod] = None
    return out


class RunDir:
    """runs/<run_id>/ with incremental results and a status field."""

    def __init__(self, root: Path, run_id: str):
        self.path = Path(root) / run_id
        self.path.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.path / "metadata.json"
        self.meta = {}

    # -- files ------------------------------------------------------------- #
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

    def update(self, **fields) -> None:
        self.meta.update(fields)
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


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
REQUIRED = {
    "experiment": str,
    "split_seed": int,
    "seed": int,
    "model": dict,
    "train": dict,
    "runtime": dict,
}


def load_config(path: Path, overrides: dict | None = None) -> dict:
    cfg = read_yaml(path)
    cfg.setdefault("series", path.stem)
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                cfg[key] = value
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    """Reject configurations that cannot be trained before any work starts."""
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config is missing required keys: {missing}")
    tr = cfg["train"]
    for key in ("lr", "weight_decay", "batch_size", "epochs"):
        if key not in tr:
            raise ValueError(f"train.{key} is missing")
    if not isinstance(tr["lr"], (int, float)) or tr["lr"] <= 0:
        raise ValueError(f"train.lr must be a positive number, got {tr['lr']!r}")
    if tr["weight_decay"] < 0:
        raise ValueError(f"train.weight_decay must be >= 0, got {tr['weight_decay']!r}")
    if int(tr["batch_size"]) < 1:
        raise ValueError(f"train.batch_size must be >= 1, got {tr['batch_size']!r}")
    if int(tr["epochs"]) < 1:
        raise ValueError(f"train.epochs must be >= 1, got {tr['epochs']!r}")
    mo = cfg["model"]
    if int(mo.get("n_layers", 0)) < 1:
        raise ValueError(f"model.n_layers must be >= 1, got {mo.get('n_layers')!r}")
    if int(mo.get("hidden", 0)) < 1:
        raise ValueError(f"model.hidden must be >= 1, got {mo.get('hidden')!r}")
    if not 0.0 <= float(mo.get("dropout", 0.0)) < 1.0:
        raise ValueError(f"model.dropout must be in [0, 1), got {mo.get('dropout')!r}")


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def timer():
    return time.perf_counter()
