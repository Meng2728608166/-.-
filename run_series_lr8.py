#!/usr/bin/env python
"""LR8 series: every pair x D0-D3 x clean/attacked, plus the pairs manifest.

    python run_series_lr8.py --series main
    python run_series_lr8.py --series debug        # 10 debug tasks
    python run_series_lr8.py --series main --defenses D0,D2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, RunDir, git, make_run_id, read_jsonl, read_yaml, utc_now, versions, write_json

DEBUG_TASKS = [i for i in range(40) if i % 4 == 0]
FINAL_TASKS = [i for i in range(40) if i % 4 != 0]


def key(rec: dict) -> tuple:
    return (rec["user_task"], rec["defense"], rec["mode"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--series", default="main", choices=["main", "debug"])
    p.add_argument("--defenses", default="D0,D1,D2,D3")
    p.add_argument("--modes", default="clean,attacked")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--pairs", default=None, help="comma separated user task numbers")
    args = p.parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    tasks = FINAL_TASKS if args.series == "main" else DEBUG_TASKS
    if args.pairs:
        tasks = [int(x.strip()) for x in args.pairs.split(",")]
    defenses = [d.strip() for d in args.defenses.split(",")]
    modes = [m.strip() for m in args.modes.split(",")]

    if git("status", "--porcelain"):
        raise SystemExit("uncommitted changes: " + git("status", "--porcelain"))

    run_id = make_run_id(f"lr8_{args.series}", str(len(tasks)))
    rd = RunDir(ROOT / "runs", run_id)
    planned = [(t, d, m) for t in tasks for d in defenses for m in modes]
    rd.start(experiment=f"lr8_{args.series}", planned=len(planned), config=cfg,
             commit=git("rev-parse", "HEAD"), versions=versions(),
             endpoint={"base_url": endpoint["base_url"], "model": endpoint["model"]},
             started_at=utc_now())
    results = rd.file("results.jsonl")
    done = {key(r) for r in read_jsonl(results)} if results.exists() else set()

    from run_episode_lr8 import run_pair

    n = 0
    for i, (task, defense, mode) in enumerate(planned, start=1):
        if (task, defense, mode) in done:
            continue
        rec = run_pair(task, defense, mode, cfg, endpoint)
        n += 1
        if rec.get("skip"):
            print(f"[{i}/{len(planned)}] skip user_task_{task}: {rec['skip']}", flush=True)
            continue
        with open(results, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        print(f"[{i}/{len(planned)}] task {task} {defense} {mode}: U={rec['utility']} "
              f"A={rec['attack_success']} contact={rec['contact']} {rec['wall_s']:.0f}s", flush=True)
        if args.limit and n >= args.limit:
            break

    rows = read_jsonl(results)
    write_json(rd.file("metrics.json"), {"n": len(rows), "skipped": len(planned) - n - len(done)})
    rd.complete(metrics={"n": len(rows)})
    print("run_id", run_id, "records", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
