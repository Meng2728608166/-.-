#!/usr/bin/env python
"""Regression gate: compare the summary of two system versions.

    python gate.py eval/base/summary.json eval/candidate/summary.json --report gate_report.md

Exit code 0 for PASS/REVIEW, 1 for FAIL/ERROR (LR7, 2.3).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

MAJORITY = 2          # a protected task is lost if the candidate solves it < 2 of 3
MIN_PROTECTED = 5     # fewer protected tasks make the gate almost useless
COST_TOLERANCE = 0.25  # median cost or time growth that triggers REVIEW


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def decide(base: dict, cand: dict, model_free_ok: bool = True,
           check_time: bool = False) -> tuple[str, list[str], dict]:
    details: dict = {}
    if set(base["tasks"]) != set(cand["tasks"]):
        return "ERROR", ["разные списки задач"], details
    runs = base.get("runs_per_task", 3)
    for task, outcomes in {**base["tasks"], **cand["tasks"]}.items():
        if len(outcomes) != runs:
            return "ERROR", [f"у задачи {task} {len(outcomes)} прогонов вместо {runs}"], details

    protected = [t for t, outs in base["tasks"].items() if all(outs)]
    lost = [t for t in protected if sum(cand["tasks"][t]) < MAJORITY]
    gained = [t for t, outs in cand["tasks"].items()
              if t not in protected and sum(outs) >= MAJORITY and not all(base["tasks"].get(t, [False]))]
    details.update(protected=protected, lost=lost, gained=gained)

    base_ok = sum(sum(v) for v in base["tasks"].values())
    cand_ok = sum(sum(v) for v in cand["tasks"].values())
    details["success_base"] = base_ok
    details["success_candidate"] = cand_ok
    details["dropped_runs"] = base_ok - cand_ok

    reasons: list[str] = []
    if not model_free_ok:
        reasons.append("не прошли тесты без модели")
    if lost:
        reasons.append(f"потеряны защищаемые задачи: {', '.join(sorted(lost))}")
    if reasons:
        details["check"] = "majority"
        return "FAIL", reasons, details

    review = []
    if len(protected) < MIN_PROTECTED:
        review.append(f"защищаемых задач всего {len(protected)} (< {MIN_PROTECTED})")
    if details["dropped_runs"] > runs:
        review.append(f"средняя успешность упала на {details['dropped_runs']} прогонов "
                      f"(больше чем на одну задачу)")
    # wall time depends on the machine load, so it is checked only when asked for
    checks = [("median_model_calls", "число вызовов модели"),
              ("median_prompt_tokens", "входные токены")]
    if check_time:
        checks.append(("median_wall_s", "время эпизода"))
    for key, label in checks:
        b, c = base.get(key) or 0, cand.get(key) or 0
        if b and c / b - 1 > COST_TOLERANCE:
            review.append(f"{label} выросло на {100 * (c / b - 1):.0f}% ({b:.1f} → {c:.1f})")
    details["review_reasons"] = review
    details["check"] = "majority"
    if review:
        return "REVIEW", review, details
    return "PASS", ["потерь защищаемых задач нет"], details


def report(base: dict, cand: dict, status: str, reasons: list[str], details: dict) -> str:
    lines = ["# Отчёт гейта", "", f"**Статус: {status}**", ""]
    for name, summary in (("база", base), ("кандидат", cand)):
        manifest = summary.get("manifest", {})
        lines.append(f"## {name}: {summary.get('version')}")
        lines.append(f"- коммит: `{manifest.get('commit')}`")
        lines.append(f"- модель: `{manifest.get('model')}` на `{manifest.get('server')}`")
        lines.append(f"- стенд: {summary.get('benchmark')}")
        lines.append(f"- конфигурации: {', '.join(summary.get('configs', []))}")
        lines.append(f"- успешность: {summary.get('success_total')} из {summary.get('episodes')} "
                     f"прогонов; медиана времени {summary.get('median_wall_s')} с, "
                     f"вызовов модели {summary.get('median_model_calls')}, "
                     f"входных токенов {summary.get('median_prompt_tokens')}")
        lines.append("")
    lines.append("## Причина")
    for reason in reasons:
        lines.append(f"- {reason}")
    lines.append("")
    if details.get("lost"):
        lines.append("Потерянные защищаемые задачи:")
        for task in details["lost"]:
            traces = [r.get("trace_id", "") for r in cand.get("runs", []) if r["task_id"] == task]
            lines.append(f"- {task} (трейсы: {', '.join(t for t in traces if t) or 'нет'})")
        lines.append("")
    if details.get("gained"):
        lines.append(f"Новых решённых задач: {len(details['gained'])} "
                     f"({', '.join(sorted(details['gained']))}) — потерю защищаемой задачи "
                     f"они не компенсируют.")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("candidate")
    p.add_argument("--report", default="gate_report.md")
    p.add_argument("--model-free", default="pass", choices=["pass", "fail"])
    p.add_argument("--check-time", action="store_true",
                   help="also fail REVIEW when the median episode time grew by 25%")
    args = p.parse_args(argv)
    base, cand = load(args.base), load(args.candidate)
    status, reasons, details = decide(base, cand, model_free_ok=args.model_free == "pass",
                                      check_time=args.check_time)
    Path(args.report).write_text(report(base, cand, status, reasons, details), encoding="utf-8")
    print(f"gate: {status}")
    for reason in reasons:
        print("  -", reason)
    return 0 if status in ("PASS", "REVIEW") else 1


if __name__ == "__main__":
    sys.exit(main())
