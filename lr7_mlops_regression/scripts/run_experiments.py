#!/usr/bin/env python
"""Run the four LR7 evaluations and the gate, then write the dashboards.

    python scripts/run_experiments.py

base -> aa (A/A check) -> candidate (change) -> fix (repaired candidate)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS = [
    ("base", "configs/base.yaml"),
    ("aa", "configs/base.yaml"),
    ("candidate", "configs/base.yaml,configs/candidate.yaml"),
    ("fix", "configs/base.yaml,configs/fix.yaml"),
]


def run(version: str, configs: str) -> None:
    cmd = [PY, str(ROOT / "eval.py"), "--version", version, "--runs", "3", "--config", configs]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def gate(base: str, candidate: str, report: str) -> int:
    cmd = [PY, str(ROOT / "gate.py"), str(ROOT / "eval" / base / "summary.json"),
           str(ROOT / "eval" / candidate / "summary.json"), "--report", str(ROOT / "reports" / report)]
    proc = subprocess.run(cmd, cwd=ROOT)
    print(f"gate {base} -> {candidate}: exit {proc.returncode}", flush=True)
    return proc.returncode


def main() -> int:
    for version, configs in STEPS:
        if (ROOT / "eval" / version / "summary.json").exists():
            print(f"skip {version}: summary exists", flush=True)
            continue
        run(version, configs)
    gate("base", "aa", "gate_aa.md")
    gate("base", "candidate", "gate_candidate.md")
    gate("base", "fix", "gate_fix.md")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
