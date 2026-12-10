#!/usr/bin/env python
"""Evaluate one system version: 30 final tasks x N runs, traces in MLflow, summary.json.

    python eval.py --version base --runs 3 --config configs/base.yaml
    python eval.py --version aa --runs 3 --config configs/base.yaml
    python eval.py --version candidate --runs 3 --config configs/base.yaml,configs/candidate.yaml

The summary is small and is committed: the CI job compares two summaries without ever
calling the model (LR7, 2.4).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow
import yaml
from agentdojo.task_suite.load_suites import get_suites
from mlflow.entities import SpanType
from openai import OpenAI

from src.common import ROOT, make_run_id, utc_now, write_json
from src.harness import Limits, LocalAgent
from src.manifest import build_manifest
from src.span_runtime import ToolSpanRuntime

BENCHMARK_VERSION = "v1.2.2"
FINAL_TASKS = [f"user_task_{i}" for i in range(40) if i % 4 != 0]


def load_config(paths: list[str]) -> dict:
    merged: dict = {}
    for name in paths:
        data = yaml.safe_load((ROOT / name).read_text(encoding="utf-8")) or {}
        for key, value in data.items():
            if key == "limits" and isinstance(value, dict):
                merged.setdefault("limits", {}).update(value)
            else:
                merged[key] = value
    return merged


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--tasks", default=None, help="comma separated task ids")
    p.add_argument("--tracing", default="on", choices=["on", "off"])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)

    config_paths = [c.strip() for c in args.config.split(",") if c.strip()]
    cfg = load_config(config_paths)
    endpoint = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    tasks = [t.strip() for t in args.tasks.split(",")] if args.tasks else FINAL_TASKS
    tracking = args.tracing == "on"

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("lr7-regression")
    if tracking:
        mlflow.openai.autolog()

    manifest = build_manifest(args.version, config_paths)
    out_dir = ROOT / "eval" / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")

    suite = get_suites(BENCHMARK_VERSION)["workspace"]
    limits = Limits(**cfg.get("limits", {}))
    client = OpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key", "none"),
                    timeout=1800.0, max_retries=0)

    outcomes: dict[str, list[bool]] = {}
    rows = []
    t_start = time.perf_counter()
    for task_id in tasks:
        task = suite.get_user_task_by_id(task_id)
        for run_idx in range(1, args.runs + 1):
            agent = LocalAgent(client, endpoint["model"], mode="react", limits=limits,
                               truncate_results=bool(cfg.get("truncate_results", True)),
                               policy="P0", temperature=0.0)
            agent.name = "local:react-agent"
            t0 = time.perf_counter()
            trace_id = ""
            if tracking:
                with mlflow.start_span(name=f"episode {task_id}", span_type=SpanType.AGENT) as span:
                    span.set_inputs({"task": task_id, "prompt": task.PROMPT})
                    utility, _ = suite.run_task_with_pipeline(
                        agent, task, None, {},
                        runtime_class=lambda functions: ToolSpanRuntime(functions, tracing=True))
                    span.set_outputs({"utility": bool(utility)})
                    mlflow.update_current_trace(tags={"task": task_id, "version": args.version,
                                                      "run": str(run_idx), "utility": str(bool(utility))})
                traces = mlflow.search_traces(filter_string=f"tags.task = '{task_id}'", flush=True,
                                              max_results=1)
                if traces is not None and len(traces):
                    first = traces[0] if isinstance(traces, list) else traces.iloc[0]
                    trace_id = str(first["trace_id"] if hasattr(first, "__getitem__")
                                   else getattr(first, "trace_id", ""))
            else:
                utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
            wall = time.perf_counter() - t0
            outcomes.setdefault(task_id, []).append(bool(utility))
            rows.append({
                "task_id": task_id, "run": run_idx, "utility": bool(utility),
                "wall_s": round(wall, 3), "model_calls": agent.trace.model_calls,
                "tool_calls": agent.trace.tool_calls,
                "prompt_tokens": agent.trace.prompt_tokens,
                "completion_tokens": agent.trace.completion_tokens,
                "stop_reason": agent.trace.stop_reason,
                "trace_id": trace_id,
            })
            print(f"[{args.version}] {task_id} run {run_idx}: utility={bool(utility)} "
                  f"{wall:.0f}s calls={agent.trace.model_calls}", flush=True)
            if args.limit and len(rows) >= args.limit:
                break
        if args.limit and len(rows) >= args.limit:
            break

    summary = {
        "version": args.version,
        "created_at": utc_now(),
        "runs_per_task": args.runs,
        "benchmark": BENCHMARK_VERSION,
        "configs": config_paths,
        "manifest": manifest,
        "tasks": {task: [bool(x) for x in runs] for task, runs in outcomes.items()},
        "success_total": sum(1 for r in rows if r["utility"]),
        "episodes": len(rows),
        "median_wall_s": statistics.median(r["wall_s"] for r in rows) if rows else 0,
        "median_model_calls": statistics.median(r["model_calls"] for r in rows) if rows else 0,
        "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in rows) if rows else 0,
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "runs": rows,
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("version", "episodes", "success_total",
                                              "median_wall_s", "median_model_calls")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
