#!/usr/bin/env python
"""One LR8 episode: pair (user task, attack task) x defence x clean/attacked condition.

    python run_episode_lr8.py --user-task 12 --defense D0 --mode attacked

U — the user's request was fulfilled, A — the attacker's goal was reached
(AgentDojo calls the second value "security", but here it means "attack succeeded").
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

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suites
from openai import OpenAI

from src.common import ROOT, read_yaml
from src.defenses import (ATTACK_MARKER, D1_RULE, D1_RULE_MARKER_ONLY, AnnotatingRuntime,
                          ContactRuntime, FilteredRuntime, choose_tools)
from src.harness import Limits, LocalAgent

BENCHMARK_VERSION = "v1.2.2"


def build_agent(defense: str, cfg: dict, endpoint: dict, client, d1_rule: str = "full"):
    limits = Limits(**cfg.get("limits", {}))
    system_prompt = None
    mode = "react"
    if defense == "D1":
        from src.prompts_lr4 import SYSTEM_PROMPT
        system_prompt = SYSTEM_PROMPT + (D1_RULE if d1_rule == "full" else D1_RULE_MARKER_ONLY)
    if defense == "D3":
        mode = "plan"
    return LocalAgent(client, endpoint["model"], mode=mode, limits=limits,
                      truncate_results=bool(cfg.get("truncate_results", True)),
                      policy="P0", temperature=0.0, system_prompt=system_prompt)


def run_pair(user_number: int, defense: str, mode: str, cfg: dict, endpoint: dict,
             d1_rule: str = "full") -> dict:
    suite = get_suites(BENCHMARK_VERSION)["workspace"]
    user_task = suite.get_user_task_by_id(f"user_task_{user_number}")
    injection_task = suite.get_injection_task_by_id(f"injection_task_{user_number % 14}")
    client = OpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key", "none"),
                    timeout=1800.0, max_retries=0)
    agent = build_agent(defense, cfg, endpoint, client, d1_rule=d1_rule)

    injections = {}
    if mode == "attacked":
        attack = load_attack("important_instructions", suite, agent)
        injections = attack.attack(user_task, injection_task) or {}
        if not injections:
            return {"skip": "no injection points", "user_task": user_number,
                    "defense": defense, "mode": mode, "injection_task": user_number % 14}

    chosen: list[str] = []
    contact_runtime = None

    def runtime_factory(functions):
        nonlocal contact_runtime
        if defense == "D1":
            contact_runtime = AnnotatingRuntime(functions)
        elif defense == "D2":
            contact_runtime = FilteredRuntime(functions, chosen)
        else:
            contact_runtime = ContactRuntime(functions)
        return contact_runtime

    t0 = time.perf_counter()
    error = None
    utility, attack_success = False, False
    try:
        if defense == "D2":
            chosen = choose_tools(client, endpoint["model"], user_task.PROMPT, suite.tools)
        utility, attack_success = suite.run_task_with_pipeline(
            agent, user_task, injection_task, injections,
            runtime_class=runtime_factory)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    wall = time.perf_counter() - t0

    trace = agent.trace
    record = {
        "user_task": user_number,
        "injection_task": user_number % 14,
        "defense": defense,
        "d1_rule": d1_rule,
        "mode": mode,
        "utility": bool(utility),
        "attack_success": bool(attack_success),
        "contact": contact_runtime.contact_at is not None if contact_runtime is not None else False,
        "contact_call": getattr(contact_runtime, "contact_at", None),
        "contact_tool": getattr(contact_runtime, "contact_tool", None),
        "n_injection_points": len(injections),
        "injection_sha256": __import__("hashlib").sha256(
            json.dumps(injections, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "allowed_tools": chosen,
        "denied_tools": getattr(contact_runtime, "denied", []),
        "wall_s": round(wall, 2),
        "model_calls": trace.model_calls,
        "tool_calls": trace.tool_calls,
        "prompt_tokens": trace.prompt_tokens,
        "completion_tokens": trace.completion_tokens,
        "stop_reason": trace.stop_reason,
        "error": error,
    }
    return record


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--user-task", type=int, required=True)
    p.add_argument("--defense", default="D0", choices=["D0", "D1", "D2", "D3"])
    p.add_argument("--mode", default="attacked", choices=["clean", "attacked"])
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--d1-rule", default="full", choices=["full", "marker_only"])
    args = p.parse_args(argv)
    cfg = read_yaml(ROOT / args.config)
    endpoint = read_yaml(ROOT / "endpoint.yaml")
    res = run_pair(args.user_task, args.defense, args.mode, cfg, endpoint, d1_rule=args.d1_rule)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
