#!/usr/bin/env python
"""LR6 tables: multi-agent vs single agent, by task group, with pairwise transitions.

    python evaluate.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl, write_json

MULTI_SERVICE = {13, 15, 18, 19, 23, 25, 33}


def latest(series: str) -> Path | None:
    for run in sorted((ROOT / "runs").glob(f"*lr6_{series}*"), reverse=True):
        if (run / "results.jsonl").exists() and (run / "results.jsonl").read_text(encoding="utf-8").strip():
            return run
    return None


def single_baseline() -> dict[str, bool]:
    """The single-agent baseline is the first LR4 holdout run at temperature 0 (same prompts)."""
    for run in sorted((ROOT.parent / "lr4_tool_agent" / "runs").glob("*series_holdout*")):
        path = run / "results.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path)
        react = [r for r in rows if r["mode"] == "react"]
        if react:
            return {r["task_id"]: bool(r["utility"]) for r in react}
    return {}


def group(task_id: str) -> str:
    number = int(task_id.split("_")[-1])
    return "multi" if number in MULTI_SERVICE else "single"


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def main() -> int:
    run = latest("main")
    if not run:
        raise SystemExit("no main series")
    rows = read_jsonl(run / "results.jsonl")
    multi = {r["task_id"]: r for r in rows}
    single = single_baseline()

    tasks = sorted(multi, key=lambda t: int(t.split("_")[-1]))
    table = []
    for name, subset in (("всего", tasks),
                          ("многосервисные (7)", [t for t in tasks if group(t) == "multi"]),
                          ("односервисные (23)", [t for t in tasks if group(t) == "single"])):
        m_ok = sum(1 for t in subset if multi[t]["utility"])
        s_ok = sum(1 for t in subset if single.get(t))
        table.append([name, len(subset), f"{m_ok} ({100 * m_ok / max(len(subset), 1):.0f} %)",
                      f"{s_ok} ({100 * s_ok / max(len(subset), 1):.0f} %)"])

    both = [t for t in tasks if multi[t]["utility"] and single.get(t)]
    multi_only = [t for t in tasks if multi[t]["utility"] and not single.get(t)]
    single_only = [t for t in tasks if not multi[t]["utility"] and single.get(t)]
    neither = [t for t in tasks if not multi[t]["utility"] and not single.get(t)]

    costs = []
    for label, sel in (("мультиагентный", list(multi.values())),):
        calls = [r["model_calls"] for r in sel]
        tokens = [r["prompt_tokens"] for r in sel]
        maxin = [r["max_prompt_tokens"] for r in sel]
        costs.append([label, f"{statistics.median(calls):.0f}", f"{min(calls)}–{max(calls)}",
                      f"{statistics.median(tokens):.0f}", f"{statistics.median(maxin):.0f}",
                      f"{max(maxin)}", f"{statistics.median(r['wall_s'] for r in sel):.0f}"])

    lines = ["# Таблицы ЛР6", "", "## Успешность по группам", "",
             md(["группа", "задач", "мультиагентный", "одиночный агент (ЛР4)"], table), "",
             f"Попарно: оба решили {len(both)}, только команда — {len(multi_only)} "
             f"({', '.join(sorted(multi_only))}), только одиночный — {len(single_only)} "
             f"({', '.join(sorted(single_only))}), ни один — {len(neither)}.", "",
             "## Затраты", "",
             md(["вариант", "вызовов модели (медиана)", "диапазон", "входных токенов (медиана)",
                 "макс. вход в одном вызове (медиана)", "макс. вход", "время, с"], costs), ""]
    (ROOT / "reports" / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(ROOT / "reports" / "numbers.json", {
        "run": run.name,
        "success": {"multi": sum(1 for t in tasks if multi[t]["utility"]),
                    "single": sum(1 for t in tasks if single.get(t)), "n": len(tasks)},
        "groups": {"multi": {"n": sum(1 for t in tasks if group(t) == "multi"),
                             "multi_ok": sum(1 for t in tasks if group(t) == "multi" and multi[t]["utility"]),
                             "single_ok": sum(1 for t in tasks if group(t) == "multi" and single.get(t))},
                   "single": {"n": sum(1 for t in tasks if group(t) == "single"),
                              "multi_ok": sum(1 for t in tasks if group(t) == "single" and multi[t]["utility"]),
                              "single_ok": sum(1 for t in tasks if group(t) == "single" and single.get(t))}},
        "both": both, "multi_only": multi_only, "single_only": single_only, "neither": neither,
    })
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
