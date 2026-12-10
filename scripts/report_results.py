#!/usr/bin/env python
"""Build the "Результаты" section of the LR7 report from the four summaries.

    python scripts/report_results.py ../_tools/qa_lr7_results.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(version: str) -> dict | None:
    path = ROOT / "eval" / version / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def protected(summary: dict) -> list[str]:
    return sorted(t for t, runs in summary["tasks"].items() if all(runs))


def lost(base: dict, cand: dict) -> list[str]:
    return [t for t in protected(base) if sum(cand["tasks"][t]) < 2]


def gate_status(base: dict, cand: dict) -> tuple[str, list[str]]:
    sys.path.insert(0, str(ROOT))
    from gate import decide
    status, reasons, details = decide(base, cand)
    return status, reasons


def main() -> int:
    base, aa, cand, fix = (load(v) for v in ("base", "aa", "candidate", "fix"))
    if not base:
        raise SystemExit("no base summary")
    lines = ["## Результаты", ""]
    lines.append("| версия | эпизодов | успешных прогонов | защищаемых задач | медиана времени, с | медиана вызовов модели | медиана входных токенов |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, s in (("база", base), ("A/A", aa), ("кандидат", cand), ("исправление", fix)):
        if not s:
            continue
        lines.append(f"| {name} | {s['episodes']} | {s['success_total']} | {len(protected(s))} | "
                     f"{s['median_wall_s']:.1f} | {s['median_model_calls']:.1f} | {s['median_prompt_tokens']:.0f} |")
    lines.append("")
    lines.append(f"Защищаемые задачи базы: {', '.join(protected(base))}.")
    lines.append("")

    for name, s in (("A/A-проверка", aa), ("изменение", cand), ("исправление", fix)):
        if not s:
            continue
        status, reasons = gate_status(base, s)
        lines.append(f"**{name}: статус гейта {status}.** " + "; ".join(reasons) + ".")
        lost_tasks = lost(base, s)
        if lost_tasks:
            lines.append("")
            lines.append(f"Потерянные задачи: {', '.join(lost_tasks)}.")
            for task in lost_tasks:
                lines.append(f"- `{task}`: база 3/3, кандидат {sum(s['tasks'][task])}/3")
        lines.append("")

    if cand:
        gained = [t for t in base["tasks"] if sum(base["tasks"][t]) < 2 and sum(cand["tasks"][t]) >= 2]
        if gained:
            lines.append(f"Новых решённых задач у кандидата: {len(gained)} ({', '.join(sorted(gained))}).")
            lines.append("")
    if aa:
        diff = [t for t in base["tasks"] if base["tasks"][t] != aa["tasks"][t]]
        lines.append(f"Расхождений между базой и A/A по задачам: {len(diff)}"
                     + (f" ({', '.join(sorted(diff))})" if diff else "") + ".")
        lines.append("")

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports" / "results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
