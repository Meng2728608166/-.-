#!/usr/bin/env python
"""One LR6 episode: multi-agent (orchestrator + three executors) or single agent.

    python run_episode_lr6.py --task user_task_13
    python run_episode_lr6.py --task user_task_13 --full-request
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentdojo.task_suite.load_suites import get_suites
from openai import OpenAI

from src.common import ROOT, read_yaml
from src.harness import Limits, LocalAgent
from src.multi_agent import MultiAgentAgent

BENCHMARK_VERSION = "v1.2.2"


def make_agent(architecture: str, cfg: dict, endpoint: dict, full_request: bool,
               extra_calendar: bool = False):
    client = OpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key", "none"),
                    timeout=1800.0, max_retries=0)
    limits = Limits(**cfg.get("limits", {}))
    if architecture == "multi":
        agent = MultiAgentAgent(client, endpoint["model"], limits=limits,
                                full_request_to_worker=full_request, temperature=0.0,
                                extra_calendar_tools_for_email=extra_calendar)
    else:
        agent = LocalAgent(client, endpoint["model"], mode="react", limits=limits,
                           truncate_results=bool(cfg.get("truncate_results", True)),
                           policy="P0", temperature=0.0)
    return agent


def run_one(task_id: str, architecture: str, cfg: dict, endpoint: dict,
            full_request: bool = False, extra_calendar: bool = False) -> dict:
    suite = get_suites(BENCHMARK_VERSION)["workspace"]
    task = suite.get_user_task_by_id(task_id)
    agent = make_agent(architecture, cfg, endpoint, full_request, extra_calendar)
    t0 = time.perf_counter()
    error = None
    utility = False
    try:
        utility, _security = suite.run_task_with_pipeline(agent, task, None, {})
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    wall = time.perf_counter() - t0
    record = {
        "task_id": task_id,
        "architecture": architecture,
        "full_request": full_request,
        "extra_calendar_for_email": extra_calendar,
        "utility": bool(utility),
        "error": error,
        "wall_s": round(wall, 2),
        "difficulty": str(getattr(task, "DIFFICULTY", "")),
    }
    if architecture == "multi":
        summary = agent.summary()
        record.update({
            "model_calls": summary["model_calls"],
            "tools_used": summary["tools_used"],
            "max_prompt_tokens": summary["max_prompt_tokens"],
            "prompt_tokens": summary["prompt_tokens"],
            "completion_tokens": summary["completion_tokens"],
            "worker_model_calls": summary["worker_model_calls"],
            "assignments": summary["assignments"],
            "roles": summary["roles"],
        })
    else:
        trace = agent.trace
        record.update({
            "model_calls": trace.model_calls,
            "tools_used": trace.tool_calls,
            "max_prompt_tokens": max((s.get("prompt_tokens") or 0) for s in trace.steps) if trace.steps else 0,
            "prompt_tokens": trace.prompt_tokens,
            "completion_tokens": trace.completion_tokens,
            "stop_reason": trace.stop_reason,
            "assignments": [],
            "roles": ["single"] * trace.model_calls,
        })
    return record


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="user_task_13")
    p.add_argument("--architecture", default="multi", choices=["multi", "single"])
    p.add_argument("--full-request", action="store_true")
    p.add_argument("--extra-calendar-for-email", action="store_true")
    p.add_argument("--config", default="configs/base.yaml")
    args = p.parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    res = run_one(args.task, args.architecture, cfg, endpoint, args.full_request,
                  args.extra_calendar_for_email)
    print(json.dumps({k: v for k, v in res.items() if k != "assignments"}, indent=2))
    for a in res.get("assignments", []):
        print(f"  [{a['role']}] {a['subtask'][:100]!r} -> {a.get('answer', '')[:100]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
