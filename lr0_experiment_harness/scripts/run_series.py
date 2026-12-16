#!/usr/bin/env python
"""Run a predefined series of runs, sequentially, and record what was started.

    python scripts/run_series.py --name base_seeds --config configs/base.yaml --seeds 1-5
    python scripts/run_series.py --name final --config configs/base.yaml,configs/best.yaml --seeds 101-105 --eval-test

The series file (runs/_series_<name>.json) lists the planned runs, the run_ids
that were produced and their metrics, so the denominator of the report is fixed
before the first run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_json, utc_now, write_json

PY = sys.executable


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--config", required=True, help="one or more configs, comma separated")
    p.add_argument("--seeds", required=True, help="e.g. 1-5 or 1,2,3")
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--run-root", default="runs")
    args = p.parse_args(argv)

    configs = [c.strip() for c in args.config.split(",") if c.strip()]
    seeds = parse_seeds(args.seeds)
    planned = [{"config": c, "seed": s} for c in configs for s in seeds]
    series_path = ROOT / args.run_root / f"_series_{args.name}.json"
    write_json(
        series_path,
        {"series": args.name, "planned": planned, "started_at": utc_now(), "runs": []},
    )
    print(f"series {args.name}: {len(planned)} planned runs")

    entry = read_json(series_path)
    failures = 0
    for item in planned:
        cmd = [
            PY,
            "train.py",
            "--config",
            item["config"],
            "--seed",
            str(item["seed"]),
            "--series",
            args.name,
            "--run-root",
            args.run_root,
        ]
        if args.eval_test:
            cmd.append("--eval-test")
        print("$", " ".join(cmd), flush=True)
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        rids = [line.split()[-1] for line in res.stdout.splitlines() if line.startswith("run_id")]
        run_id = rids[0] if rids else None
        metrics = read_json(ROOT / args.run_root / run_id / "metrics.json") if run_id else {}
        status = "completed" if res.returncode == 0 else "failed"
        if res.returncode != 0:
            failures += 1
            print(res.stdout[-800:], res.stderr[-800:])
        entry["runs"].append(
            {
                "config": item["config"],
                "seed": item["seed"],
                "run_id": run_id,
                "status": status,
                "metrics": metrics,
                "returncode": res.returncode,
            }
        )
        write_json(series_path, entry)
        print(f"  -> {run_id} {status} {metrics}", flush=True)

    entry["finished_at"] = utc_now()
    entry["failures"] = failures
    write_json(series_path, entry)
    print(f"series {args.name} finished, {failures} failures, file {series_path.name}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
