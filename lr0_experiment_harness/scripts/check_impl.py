#!/usr/bin/env python
"""Implementation checks from section 3.4 of LR0 (not part of the report tables).

    python scripts/check_impl.py

Each check is independent; the script exits non-zero if any of them fails.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.common import ROOT, read_json

PY = sys.executable
DEBUG_RUNS = ROOT / "runs_debug"
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def run_train(config: str, extra: list[str], allow_dirty: bool = True) -> subprocess.CompletedProcess:
    cmd = [PY, "train.py", "--config", config, "--run-root", "runs_debug", "--no-mlflow", *extra]
    if allow_dirty:
        cmd.append("--allow-dirty")
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def check_accuracy_formula() -> None:
    from train import accuracy_from_rows

    rows = [
        {"split": "val", "y_true": "1", "y_pred": "1"},
        {"split": "val", "y_true": "2", "y_pred": "2"},
        {"split": "val", "y_true": "3", "y_pred": "3"},
        {"split": "val", "y_true": "4", "y_pred": "3"},
    ]
    n, acc = accuracy_from_rows(rows, "val")
    record("accuracy([1,2,3,3],[1,2,3,4]) == 0.75", n == 4 and abs(acc - 0.75) < 1e-12, f"n={n} acc={acc}")


def check_recompute_matches() -> None:
    res = run_train("configs/base.yaml", ["--seed", "0"])
    if res.returncode != 0:
        record("metrics recomputed from predictions.csv", False, res.stderr[-400:])
        return
    from train import accuracy_from_rows

    run_id = [line.split()[-1] for line in res.stdout.splitlines() if line.startswith("run_id")][0]
    rd = DEBUG_RUNS / run_id
    with open(rd / "predictions.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    _, acc = accuracy_from_rows(rows, "val")
    metrics = read_json(rd / "metrics.json")
    ok = abs(acc - metrics["val_acc"]) < 1e-9
    record(
        "metrics.val_acc == accuracy(predictions.csv)",
        ok,
        f"{acc:.6f} vs {metrics['val_acc']:.6f}",
    )


def _history_without_timing(path: Path) -> list[dict]:
    """history.csv with the wall-clock column removed.

    `epoch_time_s` is a measurement of the machine, not a result of the training
    procedure, so two runs cannot have it identical. Every other column must be
    bit-identical for the same seed.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [{k: v for k, v in r.items() if k != "epoch_time_s"} for r in rows]


def check_repeatability() -> dict:
    r0 = run_train("configs/base.yaml", ["--seed", "0"])
    r0b = run_train("configs/base.yaml", ["--seed", "0"])
    r1 = run_train("configs/base.yaml", ["--seed", "1"])
    ids = []
    for res in (r0, r0b, r1):
        ids.append(
            [line.split()[-1] for line in res.stdout.splitlines() if line.startswith("run_id")][0]
        )
    h0 = _history_without_timing(DEBUG_RUNS / ids[0] / "history.csv")
    h0b = _history_without_timing(DEBUG_RUNS / ids[1] / "history.csv")
    p0 = (DEBUG_RUNS / ids[0] / "predictions.csv").read_bytes()
    p0b = (DEBUG_RUNS / ids[1] / "predictions.csv").read_bytes()
    record("two runs with seed 0 give identical history (without wall-clock) and predictions",
           h0 == h0b and p0 == p0b, f"history_equal={h0 == h0b} predictions_equal={p0 == p0b}")
    h1 = _history_without_timing(DEBUG_RUNS / ids[2] / "history.csv")
    p1 = (DEBUG_RUNS / ids[2] / "predictions.csv").read_bytes()
    record("seed 1 differs from seed 0", h0 != h1 and p0 != p1, f"{h0 != h1}, {p0 != p1}")
    return {"seed0": ids[0], "seed0_repeat": ids[1], "seed1": ids[2]}


def check_dirty_tree() -> None:
    probe = ROOT / "data" / "_dirty_probe.txt"
    probe.write_text("uncommitted\n", encoding="utf-8")
    try:
        res = run_train("configs/base.yaml", ["--seed", "0"], allow_dirty=False)
    finally:
        probe.unlink(missing_ok=True)
    ok = res.returncode != 0 and "uncommitted changes" in (res.stdout + res.stderr).lower()
    record("dirty tree refuses to start a run", ok, f"returncode={res.returncode}")


def check_bad_config() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    cfg["train"]["lr"] = -1
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        res = run_train(str(path), [], allow_dirty=False)
    text = (res.stdout + res.stderr).lower()
    ok = res.returncode != 0 and "lr must be a positive number" in text
    record("config with lr=-1 is rejected with a clear message", ok, f"returncode={res.returncode}")


def main() -> int:
    DEBUG_RUNS.mkdir(exist_ok=True)
    check_accuracy_formula()
    check_recompute_matches()
    check_repeatability()
    check_dirty_tree()
    check_bad_config()
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    summary = {
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in RESULTS],
        "passed": len(RESULTS) - len(failed),
        "total": len(RESULTS),
    }
    (ROOT / "reports" / "checks.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
