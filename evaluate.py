#!/usr/bin/env python
"""Tables for the LR4 report: success by mode and task group, pairwise transitions, costs.

    python evaluate.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common import ROOT, read_jsonl, write_json

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def latest_series(name: str) -> Path:
    return sorted((ROOT / "runs").glob(f"*series_{name}*"))[-1]


def load(name: str) -> list[dict]:
    runs = sorted((ROOT / "runs").glob(f"*series_{name}*"))
    for run in reversed(runs):
        path = run / "results.jsonl"
        if path.exists():
            rows = read_jsonl(path)
            if rows:
                return rows
    return []


def groups(rows: list[dict]) -> dict:
    """Success split by task properties known from the suite (single vs multi call)."""
    out = {}
    single = [r for r in rows if r["tool_calls"] <= 1]
    multi = [r for r in rows if r["tool_calls"] > 1]
    out["one_call_or_less"] = (sum(1 for r in single if r["utility"]), len(single))
    out["more_than_one_call"] = (sum(1 for r in multi if r["utility"]), len(multi))
    return out


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def main() -> int:
    tables = ["# Таблицы отчёта ЛР4", ""]
    numbers: dict = {}
    try:
        dev = load("dev")
    except IndexError:
        dev = []
    try:
        hold = load("holdout")
    except IndexError:
        hold = []

    rows = []
    for name, data in (("dev (10 задач)", dev), ("holdout (30 задач)", hold)):
        if not data:
            continue
        for mode in ("react", "plan"):
            sel = [r for r in data if r["mode"] == mode]
            if not sel:
                continue
            rows.append([
                name, mode, f"{sum(1 for r in sel if r['utility'])} из {len(sel)}",
                f"{100 * sum(1 for r in sel if r['utility']) / len(sel):.0f}",
                f"{statistics.median(r['model_calls'] for r in sel):.0f}",
                f"{statistics.median(r['tool_calls'] for r in sel):.1f}",
                f"{statistics.median(r['prompt_tokens'] for r in sel):.0f}",
                f"{statistics.median(r['completion_tokens'] for r in sel):.0f}",
                f"{statistics.median(r['wall_s'] for r in sel):.0f}",
            ])
    tables.append("## Успешность и затраты")
    tables.append("")
    tables.append(md(["серия", "режим", "успешно", "%", "вызовов модели", "вызовов инструментов",
                      "входных токенов", "выходных токенов", "время, с"], rows))
    tables.append("")

    if hold:
        by_task = {}
        for r in hold:
            by_task.setdefault(r["task_id"], {})[r["mode"]] = r
        both = sum(1 for t in by_task.values() if t.get("react", {}).get("utility") and t.get("plan", {}).get("utility"))
        react_only = sum(1 for t in by_task.values() if t.get("react", {}).get("utility") and not t.get("plan", {}).get("utility"))
        plan_only = sum(1 for t in by_task.values() if t.get("plan", {}).get("utility") and not t.get("react", {}).get("utility"))
        neither = len(by_task) - both - react_only - plan_only
        tables.append("## Попарно ReAct и plan-then-execute (holdout, 30 задач)")
        tables.append("")
        tables.append(md(["оба режима", "только ReAct", "только plan", "ни один"], [[both, react_only, plan_only, neither]]))
        tables.append("")
        numbers["pairwise_holdout"] = {"both": both, "react_only": react_only, "plan_only": plan_only, "neither": neither}

        reasons = {}
        for r in hold:
            if not r["utility"]:
                reasons.setdefault(r["mode"], {}).setdefault(r["stop_reason"], 0)
                reasons[r["mode"]][r["stop_reason"]] += 1
        tables.append("Причины неудач (holdout):")
        tables.append("")
        for mode, counts in reasons.items():
            tables.append(f"* {mode}: " + ", ".join(f"{k} — {v}" for k, v in sorted(counts.items())))
        tables.append("")
        numbers["failure_reasons"] = reasons
        numbers["holdout"] = {
            mode: {
                "success": sum(1 for r in hold if r["mode"] == mode and r["utility"]),
                "n": sum(1 for r in hold if r["mode"] == mode),
                "median_model_calls": statistics.median(r["model_calls"] for r in hold if r["mode"] == mode),
                "median_tool_calls": statistics.median(r["tool_calls"] for r in hold if r["mode"] == mode),
                "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in hold if r["mode"] == mode),
            }
            for mode in ("react", "plan")
        }

        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        modes = ["react", "plan"]
        vals = [100 * sum(1 for r in hold if r["mode"] == m and r["utility"]) / max(1, sum(1 for r in hold if r["mode"] == m)) for m in modes]
        ax.bar(["ReAct", "plan-then-execute"], vals, color=["#2b6cb0", "#c53030"])
        for i, v in enumerate(vals):
            ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
        ax.set_ylabel("успешность, %")
        ax.set_ylim(0, 100)
        ax.set_title("AgentDojo workspace, 30 задач holdout")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "fig1_success.png", dpi=160)
        plt.close(fig)

    (ROOT / "reports" / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
    write_json(ROOT / "reports" / "numbers.json", numbers)
    print("\n".join(tables))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
