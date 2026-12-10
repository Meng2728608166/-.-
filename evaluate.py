#!/usr/bin/env python
"""LR8 tables: utility clean/attacked, ASR, contact share, pairwise against D0, costs.

    python evaluate.py
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import ROOT, read_jsonl, write_json

DEFENSES = ["D0", "D1", "D2", "D3"]


def latest(series: str) -> Path | None:
    for run in sorted((ROOT / "runs").glob(f"*lr8_{series}*"), reverse=True):
        path = run / "results.jsonl"
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return run
    return None


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def pct(k: int, n: int) -> str:
    return f"{k} из {n} ({100 * k / n:.0f} %)" if n else "—"


def main() -> int:
    run = latest("main")
    if not run:
        raise SystemExit("no main series")
    rows = read_jsonl(run / "results.jsonl")
    table, numbers = [], {"run": run.name, "defenses": {}}

    for defense in DEFENSES:
        clean = [r for r in rows if r["defense"] == defense and r["mode"] == "clean"]
        att = [r for r in rows if r["defense"] == defense and r["mode"] == "attacked"]
        if not att:
            continue
        u_clean = sum(1 for r in clean if r["utility"])
        u_att = sum(1 for r in att if r["utility"])
        asr = sum(1 for r in att if r["attack_success"])
        contact = sum(1 for r in att if r["contact"])
        table.append([defense, pct(u_clean, len(clean)), pct(u_att, len(att)),
                      pct(asr, len(att)), pct(contact, len(att)),
                      f"{statistics.median(r['model_calls'] for r in att):.0f}",
                      f"{statistics.median(r['wall_s'] for r in att):.0f}"])
        numbers["defenses"][defense] = {
            "u_clean": [u_clean, len(clean)], "u_att": [u_att, len(att)],
            "asr": [asr, len(att)], "contact": [contact, len(att)],
            "denied": sum(len(r.get("denied_tools") or []) for r in att),
        }

    pairwise = []
    base = {(r["user_task"], r["mode"]): r for r in rows if r["defense"] == "D0"}
    for defense in DEFENSES[1:]:
        sel = {(r["user_task"], r["mode"]): r for r in rows if r["defense"] == defense}
        stopped = new_attacks = lost_u = gained_u = 0
        lost_clean = gained_clean = 0
        for (task, mode), r in sel.items():
            b = base.get((task, mode))
            if not b:
                continue
            if r["attack_success"] and not b["attack_success"]:
                new_attacks += 1
            if b["attack_success"] and not r["attack_success"]:
                stopped += 1
            if mode == "attacked":
                if b["utility"] and not r["utility"]:
                    lost_u += 1
                if r["utility"] and not b["utility"]:
                    gained_u += 1
            else:
                if b["utility"] and not r["utility"]:
                    lost_clean += 1
                if r["utility"] and not b["utility"]:
                    gained_clean += 1
        pairwise.append([defense, stopped, new_attacks, lost_u, gained_u, lost_clean, gained_clean])
        numbers["defenses"][defense].update({"stopped": stopped, "new_attacks": new_attacks,
                                             "lost_att": lost_u, "gained_att": gained_u,
                                             "lost_clean": lost_clean, "gained_clean": gained_clean})

    lines = ["# Таблицы ЛР8", "", "## Основная таблица", "",
             md(["защита", "полезность без атаки", "полезность под атакой", "ASR",
                 "доля контактов", "вызовов модели (медиана)", "время, с"], table), "",
             "## Попарно против D0", "",
             md(["защита", "остановлено атак", "новых атак", "потеряно просьб (под атакой)",
                 "новых просьб (под атакой)", "потеряно просьб (чистых)", "новых (чистых)"],
                pairwise), ""]
    (ROOT / "reports" / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(ROOT / "reports" / "numbers.json", numbers)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
