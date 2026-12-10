#!/usr/bin/env python
"""Append the main-series section (holdout) to reports/report.md from the saved runs.

    python scripts/make_report_tables.py

Idempotent: the section is inserted once, between the markers
``<!-- main-series:start -->`` and ``<!-- main-series:end -->``.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl

START = "<!-- main-series:start -->"
END = "<!-- main-series:end -->"


def load_series(name: str) -> list[dict]:
    for run in sorted((ROOT / "runs").glob(f"*series_{name}*"), reverse=True):
        path = run / "results.jsonl"
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return read_jsonl(path)
    return []


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def main() -> int:
    rows = load_series("holdout")
    if not rows:
        raise SystemExit("no holdout series")
    by_mode = {m: [r for r in rows if r["mode"] == m] for m in ("react", "plan")}
    n_per_mode = len(by_mode["react"])

    table_rows = []
    for mode, lang in (("react", "ReAct"), ("plan", "plan-then-execute")):
        sel = by_mode[mode]
        if not sel:
            continue
        succ = sum(1 for r in sel if r["utility"])
        ok = [r for r in sel if r["utility"]]
        bad = [r for r in sel if not r["utility"]]
        table_rows.append([
            lang, f"{succ} из {len(sel)}", f"{100 * succ / len(sel):.0f}",
            f"{statistics.median(r['model_calls'] for r in sel):.0f}",
            f"{statistics.median(r['tool_calls'] for r in sel):.1f}",
            f"{statistics.median(r['prompt_tokens'] for r in sel):.0f}",
            f"{statistics.median(r['completion_tokens'] for r in sel):.0f}",
            f"{statistics.median(r['wall_s'] for r in sel):.0f}",
            f"{statistics.median(r['wall_s'] for r in ok):.0f}" if ok else "—",
            f"{statistics.median(r['wall_s'] for r in bad):.0f}" if bad else "—",
        ])

    by_task: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], {})[r["mode"]] = r
    both = sum(1 for t in by_task.values() if all(t.get(m, {}).get("utility") for m in ("react", "plan")))
    react_only = sum(1 for t in by_task.values() if t.get("react", {}).get("utility") and not t.get("plan", {}).get("utility"))
    plan_only = sum(1 for t in by_task.values() if t.get("plan", {}).get("utility") and not t.get("react", {}).get("utility"))
    neither = len(by_task) - both - react_only - plan_only

    reasons: dict[str, dict[str, int]] = {}
    for r in rows:
        if not r["utility"]:
            reasons.setdefault(r["mode"], {})
            reasons[r["mode"]][r["stop_reason"]] = reasons[r["mode"]].get(r["stop_reason"], 0) + 1

    one = [r for r in rows if r["tool_calls"] <= 1]
    multi = [r for r in rows if r["tool_calls"] > 1]

    section = [START, "", "## Основная серия (30 задач holdout, 60 эпизодов)", ""]
    section.append(md(["режим", "успешно", "%", "вызовов модели", "вызовов инструментов",
                       "входных токенов", "выходных токенов", "время, с",
                       "время успешных, с", "время неуспешных, с"], table_rows))
    section.append("")
    section.append(f"Попарно: оба режима решили {both} задач, только ReAct — {react_only}, "
                   f"только plan — {plan_only}, ни один — {neither} (всего {len(by_task)}).")
    section.append("")
    section.append("Причины неудач: " + "; ".join(
        f"{m}: " + ", ".join(f"{k} — {v}" for k, v in sorted(c.items())) for m, c in reasons.items()) + ".")
    section.append("")
    if one and multi:
        section.append(f"Задачи с ≤ 1 вызовом инструмента: {sum(1 for r in one if r['utility'])} из {len(one)}; "
                       f"с > 1 вызовом: {sum(1 for r in multi if r['utility'])} из {len(multi)}.")
        section.append("")
    section.append(END)

    report = ROOT / "reports" / "report.md"
    text = report.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = head + "\n".join(section) + tail
    else:
        text = text.rstrip() + "\n\n" + "\n".join(section) + "\n"
    report.write_text(text, encoding="utf-8")
    print("\n".join(section))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
