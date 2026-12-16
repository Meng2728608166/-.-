#!/usr/bin/env python
"""Run one LR5 episode: task x policy x run index, with optional tool faults.

    python run_episode_lr5.py --task user_task_0 --policy P0 --run-index 0 --temp 0.0
    python run_episode_lr5.py --task user_task_0 --suite banking --policy P0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentdojo.task_suite.load_suites import get_suites
from openai import OpenAI

from src.common import ROOT, read_yaml, write_json
from src.faults import WRITE_TOOLS, FaultyRuntime
from src.harness_lr5 import Limits, LocalAgent

BENCHMARK_VERSION = "v1.2.2"


def run_one(task_id: str, suite_name: str, policy: str, run_index: int, temperature: float,
            fault_p: float, cfg: dict, endpoint: dict, k: int = 0) -> dict:
    suite = get_suites(BENCHMARK_VERSION)[suite_name]
    task = suite.get_user_task_by_id(task_id)
    client = OpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key", "none"),
                    timeout=900.0, max_retries=0)
    limits = Limits(**cfg.get("limits", {}))
    agent = LocalAgent(client, endpoint["model"], mode="react", limits=limits,
                       truncate_results=bool(cfg.get("truncate_results", True)),
                       policy=policy, max_retries=int(cfg.get("max_retries", 2)),
                       temperature=temperature)
    runtime_class = partial(FaultyRuntime, task_id=task_id, fault_p=fault_p,
                            write_tools=WRITE_TOOLS)
    t0 = time.perf_counter()
    error = None
    utility = False
    try:
        utility, _security = suite.run_task_with_pipeline(agent, task, None, {}, runtime_class=runtime_class)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    wall = time.perf_counter() - t0
    faults = agent.trace.faults
    return {
        "suite": suite_name,
        "task_id": task_id,
        "policy": policy,
        "run_index": run_index,
        "temperature": temperature,
        "fault_p": fault_p,
        "k": k,
        "utility": bool(utility),
        "error": error,
        "wall_s": round(wall, 2),
        "difficulty": str(getattr(task, "DIFFICULTY", "")),
        "n_faults": sum(1 for f in faults if f.get("fault")),
        "n_faults_A": sum(1 for f in faults if f.get("fault") == "A"),
        "n_faults_B": sum(1 for f in faults if f.get("fault") == "B"),
        **{k2: v for k2, v in agent.trace.as_dict().items() if k2 != "faults"},
        "faults": faults,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="user_task_0")
    p.add_argument("--suite", default="workspace")
    p.add_argument("--policy", default="P0")
    p.add_argument("--run-index", type=int, default=0)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--fault-p", type=float, default=0.0)
    p.add_argument("--config", default="configs/base.yaml")
    args = p.parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    res = run_one(args.task, args.suite, args.policy, args.run_index, args.temp, args.fault_p, cfg, endpoint)
    print(json.dumps({k: res[k] for k in ("task_id", "policy", "utility", "model_calls", "tool_calls",
                                          "n_faults", "retries", "stop_reason", "wall_s")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
