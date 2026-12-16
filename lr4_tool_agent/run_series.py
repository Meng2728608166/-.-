#!/usr/bin/env python
"""Run a series of AgentDojo episodes: tasks x modes, one episode per pair.

    python run_series.py --name dev --tasks dev --modes react,plan
    python run_series.py --name holdout --tasks holdout --modes react,plan

The series file lists the planned (task, mode) pairs before the first episode, so
the denominator of the report is fixed in advance. Each episode appends one line to
results.jsonl; traces go to traces/. An interrupted series is resumed by skipping
the pairs that already have a record.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, RunDir, git, make_run_id, read_jsonl, read_yaml, utc_now, versions, write_json

DEV_TASKS = [f"user_task_{i}" for i in range(0, 40, 4)]  # 0,4,...,36
HOLDOUT_TASKS = [f"user_task_{i}" for i in range(40) if i % 4 != 0]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--tasks", choices=["dev", "holdout", "all"], default="dev")
    p.add_argument("--modes", default="react,plan")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    tasks = DEV_TASKS if args.tasks == "dev" else HOLDOUT_TASKS if args.tasks == "holdout" else DEV_TASKS + HOLDOUT_TASKS
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    run_id = make_run_id(f"series_{args.name}", str(len(tasks)))
    rd = RunDir(ROOT / "runs", run_id)
    planned = [{"task_id": t, "mode": m} for m in modes for t in tasks]
    rd.start(experiment="lr4", series=args.name, planned=planned, config=cfg,
             commit=git("rev-parse", "HEAD"), versions=versions(), started_at=utc_now(),
             endpoint={"base_url": endpoint["base_url"], "model": endpoint["model"]})
    results_path = rd.file("results.jsonl")
    done = set()
    if args.resume and results_path.exists():
        for row in read_jsonl(results_path):
            done.add((row["task_id"], row["mode"]))
        print(f"resume: {len(done)} episodes already recorded")

    from run_episode import run_one

    failures = 0
    for i, pair in enumerate(planned, start=1):
        key = (pair["task_id"], pair["mode"])
        if key in done:
            continue
        t0 = time.perf_counter()
        res = run_one(pair["task_id"], pair["mode"], cfg, endpoint, rd.path)
        with open(results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
        if res["error"]:
            failures += 1
        print(f"[{i}/{len(planned)}] {pair['task_id']} {pair['mode']}: utility={res['utility']} "
              f"calls={res['model_calls']}/{res['tool_calls']} stop={res['stop_reason']} "
              f"{res['wall_s']:.0f}s", flush=True)

    rows = read_jsonl(results_path) if results_path.exists() else []
    metrics = {
        "series": args.name,
        "n_planned": len(planned),
        "n_recorded": len(rows),
        "n_failed": failures,
        "success": sum(1 for r in rows if r["utility"]),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
    }
    write_json(rd.file("metrics.json"), metrics)
    rd.complete(metrics=metrics)
    print(json.dumps(metrics, indent=2))
    print("run_id", run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
