"""Gate logic without a model (LR7, 3.3): synthetic summaries."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gate import decide


def summary(version: str, tasks: dict, runs_per_task: int = 3, **kwargs) -> dict:
    base = {
        "version": version,
        "runs_per_task": runs_per_task,
        "tasks": tasks,
        "success_total": sum(sum(v) for v in tasks.values()),
        "episodes": sum(len(v) for v in tasks.values()),
        "median_wall_s": 10.0,
        "median_model_calls": 3.0,
        "median_prompt_tokens": 5000.0,
        "manifest": {"commit": "abc", "model": "m", "server": "s"},
        "configs": [],
    }
    base.update(kwargs)
    return base


def test_fail_when_protected_task_lost_despite_new_successes():
    base = {"user_task_1": [True, True, True], "user_task_2": [True, True, True],
            "user_task_3": [False, True, True], "user_task_5": [False, False, True],
            "user_task_6": [True, True, False], "user_task_7": [True, True, True],
            "user_task_9": [True, True, True]}
    cand = {"user_task_1": [False, False, True], "user_task_2": [True, True, True],
            "user_task_3": [True, True, True], "user_task_5": [True, True, True],
            "user_task_6": [True, True, True], "user_task_7": [True, True, True],
            "user_task_9": [True, True, True]}
    status, reasons, details = decide(summary("base", base), summary("cand", cand))
    assert status == "FAIL", status
    assert details["lost"] == ["user_task_1"]
    assert "user_task_1" in reasons[0]


def test_review_when_too_few_protected_tasks():
    base = {"user_task_1": [True, True, True], "user_task_2": [True, True, False],
            "user_task_3": [True, False, False], "user_task_5": [False, False, False]}
    cand = {"user_task_1": [True, True, True], "user_task_2": [True, True, False],
            "user_task_3": [True, False, False], "user_task_5": [False, False, False]}
    status, reasons, _ = decide(summary("base", base), summary("cand", cand))
    assert status == "REVIEW", (status, reasons)


def test_error_when_a_run_is_missing():
    base = {"user_task_1": [True, True, True]}
    cand = {"user_task_1": [True, True]}
    status, reasons, _ = decide(summary("base", base), summary("cand", cand))
    assert status == "ERROR", (status, reasons)


def test_error_when_task_sets_differ():
    base = {"user_task_1": [True, True, True]}
    cand = {"user_task_2": [True, True, True]}
    status, _, _ = decide(summary("base", base), summary("cand", cand))
    assert status == "ERROR", status


def test_pass_when_nothing_is_lost():
    base = {f"user_task_{i}": [True, True, True] for i in (1, 2, 3, 5, 6, 7)}
    cand = dict(base)
    status, reasons, _ = decide(summary("base", base), summary("cand", cand))
    assert status == "PASS", (status, reasons)


def test_fail_when_model_free_tests_fail():
    base = {f"user_task_{i}": [True, True, True] for i in (1, 2, 3, 5, 6, 7)}
    cand = dict(base)
    status, reasons, _ = decide(summary("base", base), summary("cand", cand), model_free_ok=False)
    assert status == "FAIL", (status, reasons)


def test_review_when_cost_grows():
    base = {f"user_task_{i}": [True, True, True] for i in (1, 2, 3, 5, 6, 7)}
    cand = summary("cand", dict(base), median_model_calls=4.5)
    status, reasons, _ = decide(summary("base", dict(base)), cand)
    assert status == "REVIEW", (status, reasons)


def test_majority_tolerates_one_failure():
    base = {f"user_task_{i}": [True, True, True] for i in (1, 2, 3, 5, 6, 7)}
    cand = dict(base)
    cand["user_task_1"] = [True, False, True]  # one случайная неудача
    status, reasons, _ = decide(summary("base", dict(base)), summary("cand", cand))
    assert status == "PASS", (status, reasons)
