#!/usr/bin/env python
"""Build the tables and figures of the LR1 report from the saved runs.

    python scripts/analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.harness import ROOT, read_json, read_yaml

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load_runs() -> list[dict]:
    out = []
    for path in sorted(p for p in (ROOT / "runs").iterdir() if p.is_dir()):
        meta_p, met_p = path / "metadata.json", path / "metrics.json"
        if not (meta_p.exists() and met_p.exists()):
            continue
        meta = read_json(meta_p)
        if meta.get("status") != "completed":
            continue
        out.append({"run_id": path.name, "meta": meta, "metrics": read_json(met_p), "path": path})
    return out


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def main() -> int:
    runs = load_runs()
    e1 = [r for r in runs if r["meta"]["experiment"] == "lr1_exp1"]
    e2 = [r for r in runs if r["meta"]["experiment"] == "lr1_exp2"]
    e3 = [r for r in runs if r["meta"]["experiment"] == "lr1_exp3"]
    tables = ["# Таблицы отчёта ЛР1", "", "Построено `scripts/analyze.py` из `runs/`.", ""]
    numbers = {"runs": [{"run_id": r["run_id"], "experiment": r["meta"]["experiment"]} for r in runs]}

    # ---------------- experiment 1 ---------------- #
    if e1:
        r = e1[-1]
        by_len = r["metrics"]["by_length"]
        lengths = sorted(by_len, key=lambda x: int(x))
        rows = []
        for L in lengths:
            a = by_len[L]
            rows.append(
                [
                    L,
                    f"{a['prompt_tokens_median']:.0f}",
                    f"{a['ttft_median_s'] * 1000:.0f}",
                    f"{a['ttft_min_s'] * 1000:.0f}–{a['ttft_max_s'] * 1000:.0f}",
                    f"{a['prefill_tok_s_median']:.0f}",
                    f"{a['output_tokens_median']:.0f}",
                    a["failed"],
                ]
            )
        tables += ["## Эксперимент 1. Длина запроса и TTFT", ""]
        tables.append(
            md_table(
                ["заявленная длина", "prompt_tokens (медиана)", "TTFT, мс", "TTFT min–max, мс",
                 "prefill, ток/с", "выходных токенов", "ошибок"],
                rows,
            )
        )
        tables.append("")
        cache = r["metrics"]["cache"]
        tables.append(
            f"Кеш префикса: TTFT трёх одинаковых запросов на {cache['prompt_tokens']} токенов — "
            + ", ".join(f"{t * 1000:.0f} мс" for t in cache["ttft_s"])
            + f"; ускорение со второго раза {cache['speedup']:.1f}×."
        )
        tables.append("")
        numbers["exp1"] = {"run_id": r["run_id"], "by_length": by_len, "cache": cache}

        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
        xs = [by_len[L]["prompt_tokens_median"] for L in lengths]
        med = [by_len[L]["ttft_median_s"] * 1000 for L in lengths]
        lo = [by_len[L]["ttft_min_s"] * 1000 for L in lengths]
        hi = [by_len[L]["ttft_max_s"] * 1000 for L in lengths]
        ax = axes[0]
        ax.errorbar(xs, med, yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
                    marker="o", capsize=3, color="#2b6cb0")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("токенов в запросе")
        ax.set_ylabel("TTFT, мс")
        ax.set_title("Время до первого токена")
        ax.grid(alpha=0.3, which="both")
        ax = axes[1]
        ax.plot(xs, [by_len[L]["prefill_tok_s_median"] for L in lengths], marker="s", color="#c53030")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("токенов в запросе")
        ax.set_ylabel("токенов/с")
        ax.set_title("Скорость prefill")
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(FIG / "fig1_ttft.png", dpi=160)
        plt.close(fig)

    # ---------------- experiment 2 ---------------- #
    if e2:
        r = e2[-1]
        by_out = r["metrics"]["by_output_length"]
        fit = r["metrics"]["linear_fit"]
        rows = []
        for N in sorted(by_out, key=lambda x: int(x)):
            a = by_out[N]
            rows.append(
                [
                    N,
                    f"{a['output_tokens_median']:.0f}",
                    a["output_tokens_exact"],
                    f"{a['ttft_median_s'] * 1000:.0f}",
                    f"{a['e2e_median_s'] * 1000:.0f}",
                    f"{a['e2e_min_s'] * 1000:.0f}–{a['e2e_max_s'] * 1000:.0f}",
                    f"{a['tpot_median_s'] * 1000:.1f}",
                    f"{a['output_tok_s_median']:.1f}",
                ]
            )
        tables += ["## Эксперимент 2. Длина ответа и скорость генерации", ""]
        tables.append(
            md_table(
                ["заявлено токенов", "получено (медиана)", "длина точная", "TTFT, мс",
                 "полное время, мс", "min–max, мс", "TPOT, мс", "выход, ток/с"],
                rows,
            )
        )
        tables.append("")
        tables.append(
            f"Аппроксимация полного времени: t = {fit['intercept_s'] * 1000:.0f} мс + "
            f"{fit['slope_s_per_token'] * 1000:.2f} мс × N, R² = {fit['r2']:.4f}. "
            f"Свободный член ≈ TTFT, наклон ≈ TPOT = {fit['slope_s_per_token'] * 1000:.1f} мс "
            f"({1 / fit['slope_s_per_token']:.1f} ток/с)."
        )
        tables.append("")
        numbers["exp2"] = {"run_id": r["run_id"], "by_output": by_out, "fit": fit}

        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        xs = [by_out[N]["output_tokens_median"] for N in by_out]
        ys = [by_out[N]["e2e_median_s"] for N in by_out]
        ax.plot(xs, ys, marker="o", color="#2b6cb0", label="измерение (медиана)")
        if fit["slope_s_per_token"]:
            grid = np.array([min(xs), max(xs)])
            ax.plot(grid, fit["intercept_s"] + fit["slope_s_per_token"] * grid, "--",
                    color="#c53030", label="линейная аппроксимация")
        ax.set_xlabel("токенов в ответе")
        ax.set_ylabel("полное время ответа, с")
        ax.set_title("Полное время ответа от длины ответа")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "fig2_e2e.png", dpi=160)
        plt.close(fig)

    # ---------------- experiment 3 ---------------- #
    if e3:
        r = e3[-1]
        levels = r["metrics"]["levels"]
        limits = r["metrics"]["limits"]
        rows = []
        for lv in levels:
            ok_limits = (lv["ttft_p90_s"] or 9e9) <= limits["ttft_s"] and (lv["tpot_median_s"] or 9e9) <= limits["tpot_s"]
            rows.append(
                [
                    lv["clients"],
                    lv["requests"],
                    f"{lv['throughput_tok_s']:.1f}",
                    f"{lv['requests_per_s']:.2f}",
                    f"{lv['ttft_median_s'] * 1000:.0f}",
                    f"{lv['ttft_p90_s'] * 1000:.0f}",
                    f"{lv['tpot_median_s'] * 1000:.0f}",
                    f"{lv['goodput_rps']:.2f}",
                    f"{lv['good_fraction'] * 100:.0f}",
                    "да" if ok_limits else "нет",
                ]
            )
        tables += ["## Эксперимент 3. Нагрузка", ""]
        tables.append(
            f"Пределы: TTFT p90 ≤ {limits['ttft_s'] * 1000:.0f} мс, медиана TPOT ≤ {limits['tpot_s'] * 1000:.0f} мс."
        )
        tables.append("")
        tables.append(
            md_table(
                ["клиентов", "запросов", "пропускная способность, ток/с", "запросов/с",
                 "TTFT медиана, мс", "TTFT p90, мс", "TPOT медиана, мс", "goodput, запр/с",
                 "good, %", "пределы"],
                rows,
            )
        )
        tables.append("")
        # post-hoc limits: what the hardware can actually deliver with 1024-token prompts
        relaxed = {"ttft_s": 2.5, "tpot_s": 0.10}
        numbers["exp3"] = {
            "run_id": r["run_id"],
            "levels": levels,
            "limits": limits,
            "max_clients_within_limits": r["metrics"]["max_clients_within_limits"],
        }
        recs = [json.loads(line) for line in open(r["path"] / "results.jsonl", encoding="utf-8")]
        rows2 = []
        for lv in levels:
            sel = [x for x in recs if x.get("concurrent_clients") == lv["clients"] and x["status"] == "ok"]
            good = [x for x in sel if x["ttft_s"] <= relaxed["ttft_s"] and x["tpot_s"] <= relaxed["tpot_s"]]
            rows2.append([lv["clients"], len(sel), f"{100 * len(good) / len(sel):.0f}" if sel else "—"])
        tables.append(
            "Ни один уровень не уложился в объявленные пределы: prefill запроса на 1024 "
            "токена сам по себе занимает около 2,3 с, поэтому заявленный TTFT p90 ≤ 1,5 с "
            "недостижим даже для одного клиента. Для справки — доля запросов, уложившихся "
            f"в посчитанные после опыта пределы (TTFT ≤ {relaxed['ttft_s']} с, TPOT ≤ "
            f"{relaxed['tpot_s'] * 1000:.0f} мс):"
        )
        tables.append("")
        tables.append(md_table(["клиентов", "запросов", "уложилось, %"], rows2))
        tables.append("")
        numbers["exp3"]["relaxed_limits"] = relaxed
        numbers["exp3"]["relaxed_share"] = rows2

        cs = [lv["clients"] for lv in levels]
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
        ax = axes[0]
        ax.plot(cs, [lv["throughput_tok_s"] for lv in levels], marker="o", color="#2b6cb0",
                label="пропускная способность, ток/с")
        ax.set_xlabel("одновременных клиентов")
        ax.set_ylabel("токенов/с")
        ax.set_title("Пропускная способность")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(cs, [lv["ttft_p90_s"] * 1000 for lv in levels], marker="s", color="#c53030",
                 label="TTFT p90, мс")
        ax2.set_ylabel("TTFT p90, мс")
        ax = axes[1]
        ax.plot(cs, [lv["tpot_median_s"] * 1000 for lv in levels], marker="o", color="#2b6cb0",
                label="TPOT медиана, мс")
        ax.axhline(limits["tpot_s"] * 1000, color="#c53030", linestyle="--", linewidth=1,
                   label="предел")
        ax.set_xlabel("одновременных клиентов")
        ax.set_ylabel("мс")
        ax.set_title("Время на токен у пользователя")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "fig3_load.png", dpi=160)
        plt.close(fig)

    (ROOT / "reports" / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
    (ROOT / "reports" / "numbers.json").write_text(
        json.dumps(numbers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"runs: {len(runs)} (exp1={len(e1)}, exp2={len(e2)}, exp3={len(e3)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
