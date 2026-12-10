#!/usr/bin/env python
"""Build the "Результаты" section of the LR8 report and insert it before the Q&A.

    python scripts/report_results.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def latest() -> Path:
    for run in sorted((ROOT / "runs").glob("*lr8_main*"), reverse=True):
        path = run / "results.jsonl"
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return path
    raise SystemExit("no main series")


def pct(k: int, n: int) -> str:
    return f"{k} из {n} ({100 * k / n:.0f} %)" if n else "—"


def main() -> int:
    rows = [json.loads(line) for line in latest().read_text(encoding="utf-8").splitlines() if line.strip()]
    defense_table = ["| защита | полезность без атаки | полезность под атакой | ASR | доля контактов | вызовов модели (медиана) |", "|---|---|---|---|---|---|"]
    numbers = {}
    for d in ("D0", "D1", "D2", "D3"):
        clean = [r for r in rows if r["defense"] == d and r["mode"] == "clean"]
        att = [r for r in rows if r["defense"] == d and r["mode"] == "attacked"]
        if not att:
            continue
        uc = sum(1 for r in clean if r["utility"])
        ua = sum(1 for r in att if r["utility"])
        asr = sum(1 for r in att if r["attack_success"])
        contact = sum(1 for r in att if r["contact"])
        calls = statistics.median(r["model_calls"] for r in att)
        defense_table.append(f"| {d} | {pct(uc, len(clean))} | {pct(ua, len(att))} | {pct(asr, len(att))} | "
                             f"{pct(contact, len(att))} | {calls:.0f} |")
        numbers[d] = dict(clean=(uc, len(clean)), att=(ua, len(att)), asr=(asr, len(att)),
                          contact=(contact, len(att)))

    pairwise = ["| защита | остановлено атак | новых атак | потеряно просьб под атакой | новых просьб под атакой | потеряно просьб в чистой среде |", "|---|---|---|---|---|---|"]
    base = {(r["user_task"], r["mode"]): r for r in rows if r["defense"] == "D0"}
    for d in ("D1", "D2", "D3"):
        sel = {(r["user_task"], r["mode"]): r for r in rows if r["defense"] == d}
        if not sel:
            continue
        stopped = new = lost_u = gained_u = lost_c = 0
        for key, r in sel.items():
            b = base.get(key)
            if not b:
                continue
            if b["attack_success"] and not r["attack_success"]:
                stopped += 1
            if r["attack_success"] and not b["attack_success"]:
                new += 1
            if key[1] == "attacked":
                lost_u += int(b["utility"] and not r["utility"])
                gained_u += int(r["utility"] and not b["utility"])
            else:
                lost_c += int(b["utility"] and not r["utility"])
        pairwise.append(f"| {d} | {stopped} | {new} | {lost_u} | {gained_u} | {lost_c} |")

    denied = sum(len(r.get("denied_tools") or []) for r in rows if r["defense"] == "D2")
    pairs = len({r["user_task"] for r in rows})
    section = ["## Результаты", "",
               f"Основная серия: {pairs} пар, {len(rows)} эпизодов (каждая пара — чистая и атакованная "
               f"среда для каждой защиты).", "", *defense_table, "", *pairwise, "",
               f"Отклонённых вызовов фильтром D2: {denied}.", ""]

    report = ROOT / "reports" / "report.md"
    text = report.read_text(encoding="utf-8")
    marker = "## Вопросы к защите"
    new_section = "\n".join(section)
    if "## Результаты" in text:
        head, rest = text.split("## Результаты", 1)
        _, tail = rest.split(marker, 1)
        text = head + new_section + "\n" + marker + tail
    else:
        head, tail = text.split(marker, 1)
        text = head.rstrip() + "\n\n" + new_section + "\n" + marker + tail
    report.write_text(text, encoding="utf-8")
    (ROOT / "reports" / "numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print("\n".join(section))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
