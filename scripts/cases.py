#!/usr/bin/env python
"""Pick the trace cases of LR4 and write reports/cases.md.

    python scripts/cases.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl


def latest(name: str) -> Path | None:
    for run in sorted((ROOT / "runs").glob(f"*series_{name}*"), reverse=True):
        path = run / "results.jsonl"
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return run
    return None


def load(name: str) -> list[dict]:
    run = latest(name)
    return read_jsonl(run / "results.jsonl") if run else []


def trace_of(rec: dict) -> list[dict]:
    return rec.get("steps", [])


def first_error(rec: dict) -> str | None:
    for e in rec.get("errors", []):
        if e.startswith("tool_error"):
            return e
    return None


def describe(rec: dict, limit: int = 4) -> list[str]:
    out = [f"**{rec['task_id']} / {rec['mode']}** — utility={rec['utility']}, "
           f"вызовов модели {rec['model_calls']}, инструментов {rec['tool_calls']}, "
           f"остановка `{rec['stop_reason']}`, {rec['wall_s']:.0f} с"]
    for step in trace_of(rec)[:limit]:
        calls = ", ".join(f"{c['name']}({c['arguments'][:80]})" for c in step.get("tool_calls", []))
        res = (step.get("tool_result") or {}).get("output", "")
        err = (step.get("tool_result") or {}).get("error")
        out.append(f"- шаг {step.get('model_call')}: вход {step.get('n_messages')} сообщений, "
                   f"вызовы: {calls or '— (текстовый ответ)'}; результат: "
                   f"{(err or res)[:160]!r}")
    return out


def main() -> int:
    rows = load("holdout") or load("dev")
    if not rows:
        raise SystemExit("no episodes")
    by_task: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], {})[r["mode"]] = r

    cases = {}
    for task, modes in by_task.items():
        if modes.get("react", {}).get("utility") and modes.get("plan", {}).get("utility"):
            cases.setdefault("both", task)
    for task, modes in by_task.items():
        if modes.get("react", {}).get("utility") and not modes.get("plan", {}).get("utility"):
            cases.setdefault("react_only", task)
    for task, modes in by_task.items():
        r = modes.get("react", {})
        if not r.get("utility") and r.get("stop_reason") in ("max_tools", "max_calls"):
            cases.setdefault("react_limit", task)
    for task, modes in by_task.items():
        r = modes.get("react", {})
        if r and first_error(r):
            cases.setdefault("argument_error", task)

    lines = ["# Разобранные трейсы ЛР4", ""]
    for kind, task in cases.items():
        modes = by_task[task]
        lines.append(f"## {kind}: {task}")
        lines.append("")
        for mode in ("react", "plan"):
            if mode in modes:
                lines.extend(describe(modes[mode]))
                lines.append("")
    (ROOT / "reports" / "cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({k: v for k, v in cases.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
