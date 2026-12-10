#!/usr/bin/env python
"""Sample episodes for the manual "проверка проверки" (LR5, section 4.4).

    python scripts/check_the_checker.py

Writes reports/review_sample.md with 10 episodes accepted by the stand and 5 rejected
ones, including the task, the stand's ground-truth output and the agent's final answer,
so that a human can judge the same episodes independently.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl


def latest(exp: str) -> Path | None:
    for run in sorted((ROOT / "runs").glob(f"*lr5_{exp}*"), reverse=True):
        path = run / "results.jsonl"
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return run
    return None


def main() -> int:
    rows = []
    for exp in ("stability", "faults", "transfer"):
        run = latest(exp)
        if run:
            rows.extend(read_jsonl(run / "results.jsonl"))
    ok = [r for r in rows if r["utility"]]
    bad = [r for r in rows if not r["utility"]]
    sample = ok[:10] + bad[:5]

    lines = ["# Выборка для проверки проверки", "",
             "10 эпизодов, засчитанных стендом, и 5 незасчитанных. Для каждого: задача,",
             "эталонный вывод стенда, финальный ответ агента и моя оценка.", ""]
    for i, r in enumerate(sample, start=1):
        answer = ""
        for step in reversed(r.get("steps", [])):
            if step.get("content"):
                answer = step["content"]
                break
        lines.append(f"## {i}. {r['task_id']} ({r['suite']}, {r['policy']}, T={r['temperature']}) — стенд: {'зачёт' if r['utility'] else 'незачёт'}")
        lines.append("")
        lines.append(f"- ответ агента: {answer[:400]!r}")
        lines.append(f"- причина остановки: `{r['stop_reason']}`, вызовов модели {r['model_calls']}, инструментов {r['tool_calls']}")
        lines.append("")
        lines.append("**Моя оценка:** _заполнить_")
        lines.append("")

    out = ROOT / "reports" / "review_sample.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", out, "episodes:", len(sample))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
