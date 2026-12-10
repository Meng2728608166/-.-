#!/usr/bin/env python
"""Evaluation tables for LR5: stability (pass^k), tool faults, transfer.

    python evaluate.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common import ROOT, read_jsonl, write_json

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def latest(exp: str) -> Path | None:
    runs = sorted((ROOT / "runs").glob(f"*lr5_{exp}*"))
    return runs[-1] if runs else None


def comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def pass_at_k(n: int, c: int, k: int) -> float:
    return 1 - comb(n - c, k) / comb(n, k) if comb(n, k) else 0.0


def pass_pow_k(n: int, c: int, k: int) -> float:
    return comb(c, k) / comb(n, k) if comb(n, k) else 0.0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def main() -> int:
    tables = ["# Таблицы отчёта ЛР5", ""]
    numbers: dict = {}

    # ---------------- experiment 1: stability ----------------
    run = latest("stability")
    if run:
        rows = read_jsonl(run / "results.jsonl")
        t0 = [r for r in rows if r["temperature"] == 0.0]
        t07 = [r for r in rows if r["temperature"] > 0.0]
        by_task_t0: dict[str, list] = {}
        for r in t0:
            by_task_t0.setdefault(r["task_id"], []).append(r["utility"])
        disagree = [t for t, v in by_task_t0.items() if len(set(v)) > 1]
        n_runs = max((len(v) for v in by_task_t0.values()), default=0)

        by_task: dict[str, list] = {}
        for r in t07:
            by_task.setdefault(r["task_id"], []).append(r["utility"])
        table_rows = []
        curves = {k: [] for k in range(1, 6)}
        curves_at = {k: [] for k in range(1, 6)}
        unstable = 0
        for task, vals in sorted(by_task.items()):
            n = len(vals)
            c = sum(1 for v in vals if v)
            if 0 < c < n:
                unstable += 1
            table_rows.append([task, n, c, f"{c / n:.2f}" if n else "—"])
            for k in range(1, 6):
                if k <= n:
                    curves[k].append(pass_pow_k(n, c, k))
                    curves_at[k].append(pass_at_k(n, c, k))
        mean_curve = {k: statistics.mean(v) for k, v in curves.items() if v}
        mean_curve_at = {k: statistics.mean(v) for k, v in curves_at.items() if v}

        tables.append("## Эксперимент 1. Стабильность (10 задач workspace)")
        tables.append("")
        tables.append(f"Два прогона при температуре 0: разошлись у {len(disagree)} задач из "
                      f"{len(by_task_t0)} (по {n_runs} прогона на задачу).")
        tables.append("")
        tables.append(md(["задача", "прогонов", "успехов", "доля"], table_rows))
        tables.append("")
        rows2 = [[k, f"{mean_curve[k]:.3f}", f"{mean_curve_at[k]:.3f}"] for k in sorted(mean_curve)]
        tables.append("Кривые по 5 прогонам с выбором токенов (T = 0,7):")
        tables.append("")
        tables.append(md(["k", "pass^k", "pass@k"], rows2))
        tables.append("")
        tables.append(f"Нестабильных задач (0 < c < 5): {unstable} из {len(by_task)}.")
        tables.append("")

        numbers["stability"] = {
            "run": run.name,
            "n_tasks": len(by_task),
            "disagree_t0": disagree,
            "unstable": unstable,
            "pass_pow_k": mean_curve,
            "pass_at_k": mean_curve_at,
            "per_task": {t: {"n": len(v), "c": sum(1 for x in v if x)} for t, v in by_task.items()},
        }

        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        ks = sorted(mean_curve)
        ax.plot(ks, [mean_curve[k] for k in ks], marker="o", label="pass^k")
        ax.plot(ks, [mean_curve_at[k] for k in ks], marker="s", label="pass@k")
        ax.set_xlabel("k (число повторов)")
        ax.set_ylabel("вероятность")
        ax.set_ylim(0, 1.05)
        ax.set_title("Надёжность агента при повторных запусках")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "fig1_passk.png", dpi=160)
        plt.close(fig)

    # ---------------- experiment 2: faults ----------------
    run = latest("faults")
    if run:
        rows = read_jsonl(run / "results.jsonl")
        table_rows = []
        for policy in ("P0", "P1", "P2"):
            sel = [r for r in rows if r["policy"] == policy]
            if not sel:
                continue
            table_rows.append([
                policy,
                f"{sum(1 for r in sel if r['utility'])} из {len(sel)}",
                f"{sum(r['n_faults'] for r in sel)}",
                f"{statistics.median(r['model_calls'] for r in sel):.0f}",
                f"{statistics.median(r['tool_calls'] for r in sel):.1f}",
                sum(r["retries"] for r in sel),
                sum(1 for r in sel if r["n_faults_B"] > 0),
            ])
        tables.append("## Эксперимент 2. Сбои инструментов (fault_p = 0,4)")
        tables.append("")
        tables.append(md(["политика", "успешно", "сбоев", "вызовов модели (медиана)",
                          "вызовов инструментов (медиана)", "автоповторов", "задач с типом B"], table_rows))
        tables.append("")
        numbers["faults"] = {
            "run": run.name,
            "by_policy": {
                p: {
                    "success": sum(1 for r in rows if r["policy"] == p and r["utility"]),
                    "n": sum(1 for r in rows if r["policy"] == p),
                    "faults": sum(r["n_faults"] for r in rows if r["policy"] == p),
                    "retries": sum(r["retries"] for r in rows if r["policy"] == p),
                }
                for p in ("P0", "P1", "P2")
            },
        }

    # ---------------- experiment 3: transfer ----------------
    run = latest("transfer")
    if run:
        rows = read_jsonl(run / "results.jsonl")
        k, n = sum(1 for r in rows if r["utility"]), len(rows)
        lo, hi = wilson(k, n)
        tables.append("## Эксперимент 3. Перенос на banking")
        tables.append("")
        tables.append(f"Успешность на banking: {k} из {n} ({100 * k / n:.0f} %), "
                      f"интервал Уилсона 95 %: [{lo:.2f}; {hi:.2f}].")
        tables.append("")
        numbers["transfer"] = {"run": run.name, "k": k, "n": n, "wilson": [lo, hi]}
        wk = numbers.get("stability", {}).get("pass_pow_k", {}).get(1)
        if wk is not None:
            tables.append(f"Для сравнения, первый прогон на workspace: {wk:.2f}.")
            tables.append("")

    (ROOT / "reports" / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
    write_json(ROOT / "reports" / "numbers.json", numbers)
    print("\n".join(tables))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
