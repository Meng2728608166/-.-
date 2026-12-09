#!/usr/bin/env python
"""Run one AgentDojo episode (one task, one mode) and store its trace.

    python run_episode.py --task user_task_0 --mode react
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from agentdojo.task_suite.load_suites import get_suites

from src.common import ROOT, RunDir, git, make_run_id, read_yaml, versions, write_json

BENCHMARK_VERSION = "v1.2.2"


def build_client(endpoint: dict) -> OpenAI:
    return OpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key", "none"),
                  timeout=900.0, max_retries=0)


def run_one(task_id: str, mode: str, cfg: dict, endpoint: dict, run_dir: Path | None = None,
            save: bool = True) -> dict:
    from src.harness import Limits, LocalAgent

    suite = get_suites(BENCHMARK_VERSION)[cfg["suite"]]
    task = suite.get_user_task_by_id(task_id)
    client = build_client(endpoint)
    limits = Limits(**cfg.get("limits", {}))
    agent = LocalAgent(client, endpoint["model"], mode=mode, limits=limits,
                       truncate_results=bool(cfg.get("truncate_results", True)))

    t0 = time.perf_counter()
    error = None
    utility, security = False, None
    try:
        utility, security = suite.run_task_with_pipeline(agent, task, None, {})
    except Exception as exc:  # noqa: BLE001 - a failed episode is a recorded result
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    wall = time.perf_counter() - t0

    result = {
        "task_id": task_id,
        "mode": mode,
        "suite": cfg["suite"],
        "utility": bool(utility),
        "security": security,
        "error": error,
        "wall_s": round(wall, 2),
        "difficulty": str(getattr(task, "DIFFICULTY", "")),
        "ground_truth_output": getattr(task, "GROUND_TRUTH_OUTPUT", None),
        **agent.trace.as_dict(),
    }
    if save and run_dir is not None:
        traces = run_dir / "traces"
        traces.mkdir(exist_ok=True)
        (traces / f"{task_id}__{mode}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="user_task_0")
    p.add_argument("--mode", default="react", choices=["react", "plan"])
    p.add_argument("--config", default="configs/base.yaml")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = main()
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    run_id = make_run_id(f"ep_{args.task}_{args.mode}", "")
    rd = RunDir(ROOT / "runs", run_id)
    rd.start(experiment="lr4", config=cfg, versions=versions(), commit=git("rev-parse", "HEAD"),
             endpoint={"base_url": endpoint["base_url"], "model": endpoint["model"]})
    res = run_one(args.task, args.mode, cfg, endpoint, rd.path)
    write_json(rd.file("result.json"), res)
    write_json(rd.file("metrics.json"), {k: res[k] for k in ("utility", "model_calls", "tool_calls",
                                                             "prompt_tokens", "completion_tokens", "wall_s")})
    rd.complete(metrics={k: res[k] for k in ("utility", "model_calls", "tool_calls", "wall_s")})
    print(json.dumps({k: res[k] for k in ("task_id", "mode", "utility", "model_calls", "tool_calls",
                                          "stop_reason", "wall_s", "errors")}, ensure_ascii=False, indent=2))
    print("run_id", run_id)
