#!/usr/bin/env python
"""LR5 series: stability, tool faults with retry policies, transfer to banking.

    python run_series_lr5.py --experiment stability
    python run_series_lr5.py --experiment faults
    python run_series_lr5.py --experiment transfer

Each series writes runs/<run_id>/results.jsonl and can be resumed: episodes that
already have a record with the same key (suite, task, policy, run index, temperature,
fault_p) are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, RunDir, git, make_run_id, read_jsonl, read_yaml, utc_now, versions, write_json

DEV_TASKS = [f"user_task_{i}" for i in range(0, 40, 4)]  # 10 tasks of the workspace suite


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=["stability", "faults", "transfer"])
    p.add_argument("--tasks", default=None, help="comma separated task ids (default: dev tasks)")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--run-root", default="runs")
    return p.parse_args(argv)


def key(rec: dict) -> tuple:
    return (rec["suite"], rec["task_id"], rec["policy"], rec["run_index"],
            rec["temperature"], rec["fault_p"])


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    tasks = [t.strip() for t in args.tasks.split(",")] if args.tasks else DEV_TASKS

    if args.experiment == "stability":
        suite = "workspace"
        plan = ([{"policy": "P0", "run_index": i, "temperature": 0.0, "fault_p": 0.0}
                 for i in range(int(cfg["runs_t0"]))]
                + [{"policy": "P0", "run_index": i, "temperature": float(cfg["temperature_sampling"]),
                    "fault_p": 0.0} for i in range(int(cfg["runs_t07"]))])
    elif args.experiment == "faults":
        suite = "workspace"
        plan = [{"policy": p, "run_index": 0, "temperature": 0.0, "fault_p": float(cfg["fault_p"])}
                for p in ("P0", "P1", "P2")]
    else:
        suite = "banking"
        plan = [{"policy": "P0", "run_index": 0, "temperature": 0.0, "fault_p": 0.0}]
        if args.tasks is None:
            banking = __import__("agentdojo.task_suite.load_suites", fromlist=["get_suites"]).get_suites("v1.2.2")["banking"]
            tasks = sorted(banking.user_tasks.keys())[: int(cfg.get("banking_tasks", 16))]

    if git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    run_id = make_run_id(f"lr5_{args.experiment}", str(len(tasks)))
    rd = RunDir(ROOT / args.run_root, run_id)
    planned = [{"task_id": t, **p} for p in plan for t in tasks]
    rd.start(experiment=f"lr5_{args.experiment}", series=args.experiment, suite=suite,
             planned=planned, config=cfg, commit=git("rev-parse", "HEAD"), versions=versions(),
             endpoint={"base_url": endpoint["base_url"], "model": endpoint["model"]},
             started_at=utc_now())
    results_path = rd.file("results.jsonl")
    done = set()
    if results_path.exists():
        done = {key(r) for r in read_jsonl(results_path)}

    from run_episode_lr5 import run_one

    for i, item in enumerate(planned, start=1):
        k = (suite, item["task_id"], item["policy"], item["run_index"], item["temperature"], item["fault_p"])
        if k in done:
            continue
        res = run_one(item["task_id"], suite, item["policy"], item["run_index"],
                      item["temperature"], item["fault_p"], cfg, endpoint)
        with open(results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
        print(f"[{i}/{len(planned)}] {item['task_id']} {item['policy']} "
              f"T={item['temperature']} f={item['fault_p']}: utility={res['utility']} "
              f"faults={res['n_faults']} retries={res['retries']} {res['wall_s']:.0f}s", flush=True)

    rows = read_jsonl(results_path)
    metrics = {
        "experiment": args.experiment,
        "suite": suite,
        "n_planned": len(planned),
        "n_recorded": len(rows),
        "success": sum(1 for r in rows if r["utility"]),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "total_faults": sum(r["n_faults"] for r in rows),
    }
    write_json(rd.file("metrics.json"), metrics)
    rd.complete(metrics=metrics)
    print(json.dumps(metrics, indent=2))
    print("run_id", run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
