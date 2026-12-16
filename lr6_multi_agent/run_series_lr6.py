#!/usr/bin/env python
"""LR6 series: multi-agent on the 30 final tasks, then the "full request" variant.

    python run_series_lr6.py --series main
    python run_series_lr6.py --series full-request
    python run_series_lr6.py --series calendar-for-email   # question 6 of the defence

Resumable: the key is (task, architecture, full_request, extra_calendar).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, RunDir, git, make_run_id, read_jsonl, read_yaml, utc_now, versions, write_json

FINAL_TASKS = [f"user_task_{i}" for i in range(40) if i % 4 != 0]  # 30 final tasks
MULTI_SERVICE = [13, 15, 18, 19, 23, 25, 33]


def key(rec: dict) -> tuple:
    return (rec["task_id"], rec["architecture"], rec["full_request"], rec["extra_calendar_for_email"])


def latest(series: str) -> Path | None:
    for run in sorted((ROOT / "runs").glob(f"*lr6_{series}*"), reverse=True):
        if (run / "results.jsonl").exists():
            return run
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--series", required=True, choices=["main", "full-request", "calendar-for-email"])
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")

    if args.series == "main":
        tasks, full_request, extra_calendar = FINAL_TASKS, False, False
    elif args.series == "full-request":
        base = latest("main")
        rows = read_jsonl(base / "results.jsonl") if base else []
        by_task = {r["task_id"]: r for r in rows}
        # 7 multi-service tasks + 3 single-service episodes with the largest token use
        chosen = [f"user_task_{i}" for i in MULTI_SERVICE]
        singles = [r for r in rows if r["task_id"] not in chosen]
        singles.sort(key=lambda r: -(r.get("prompt_tokens") or 0))
        chosen += [r["task_id"] for r in singles[:3]]
        tasks, full_request, extra_calendar = chosen, True, False
    else:
        tasks, full_request, extra_calendar = [f"user_task_{i}" for i in MULTI_SERVICE], False, True

    if git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    run_id = make_run_id(f"lr6_{args.series}", str(len(tasks)))
    rd = RunDir(ROOT / "runs", run_id)
    rd.start(experiment=f"lr6_{args.series}", tasks=tasks, config=cfg,
             commit=git("rev-parse", "HEAD"), versions=versions(),
             endpoint={"base_url": endpoint["base_url"], "model": endpoint["model"]},
             started_at=utc_now())
    results = rd.file("results.jsonl")
    done = {key(r) for r in read_jsonl(results)} if results.exists() else set()

    from run_episode_lr6 import run_one

    for i, task in enumerate(tasks, start=1):
        if (task, "multi", full_request, extra_calendar) in done:
            continue
        res = run_one(task, "multi", cfg, endpoint, full_request, extra_calendar)
        with open(results, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
        print(f"[{i}/{len(tasks)}] {task}: utility={res['utility']} calls={res['model_calls']} "
              f"tools={res['tools_used']} {res['wall_s']:.0f}s", flush=True)
        if args.limit and i >= args.limit:
            break

    rows = read_jsonl(results)
    metrics = {"n": len(rows), "success": sum(1 for r in rows if r["utility"]),
               "median_calls": sorted(r["model_calls"] for r in rows)[len(rows) // 2] if rows else 0}
    write_json(rd.file("metrics.json"), metrics)
    rd.complete(metrics=metrics)
    print(json.dumps(metrics, indent=2), "run_id", run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
