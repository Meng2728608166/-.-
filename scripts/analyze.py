#!/usr/bin/env python
"""Build every table and figure of the LR0 report from saved artefacts.

    python scripts/analyze.py

Reads runs/<run_id>/, runs/_series_*.json and optuna.db; writes
reports/figures/*.png, reports/tables.md and reports/numbers.json. Nothing is
copied from the terminal by hand.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna

from src.common import ROOT, read_json, sha256_file

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RUNS = ROOT / "runs"
STATE_COLOR = {"COMPLETE": "#2b6cb0", "PRUNED": "#a0aec0", "FAIL": "#c53030"}


def load_runs() -> list[dict]:
    out = []
    for path in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        meta_path = path / "metadata.json"
        metrics_path = path / "metrics.json"
        if not (meta_path.exists() and metrics_path.exists()):
            continue
        meta = read_json(meta_path)
        if meta.get("status") != "completed":
            continue
        out.append(
            {
                "run_id": path.name,
                "path": path,
                "meta": meta,
                "metrics": read_json(metrics_path),
                "series": meta.get("series"),
                "seed": meta.get("seed"),
            }
        )
    return out


def read_predictions(run: dict, split: str) -> dict[int, int]:
    with open(run["path"] / "predictions.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == split]
    return {int(r["index"]): int(r["y_pred"]) for r in rows}


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def config_name(run: dict) -> str:
    path = run["meta"].get("config_path")
    return Path(path).stem if path else ""


# --------------------------------------------------------------------------- #
def experiment_one(runs: list[dict], out: dict) -> str:
    repeat = [r for r in runs if r["series"] == "repeat" and r["seed"] == 0]
    base_seeds = sorted([r for r in runs if r["series"] == "base_seeds"], key=lambda r: r["seed"])
    table = ["### Таблица 1. Эксперимент 1: повторяемость и разброс", ""]

    if len(repeat) == 2:
        def history_without_timing(path: Path):
            with open(path, newline="", encoding="utf-8") as fh:
                return [{k: v for k, v in r.items() if k != "epoch_time_s"} for r in csv.DictReader(fh)]

        same = {
            "history.csv (без столбца времени эпохи)": history_without_timing(repeat[0]["path"] / "history.csv")
            == history_without_timing(repeat[1]["path"] / "history.csv"),
            "predictions.csv": sha256_file(repeat[0]["path"] / "predictions.csv")
            == sha256_file(repeat[1]["path"] / "predictions.csv"),
        }
        out["repeat"] = {
            "run_ids": [repeat[0]["run_id"], repeat[1]["run_id"]],
            "identical": same,
            "val_acc": [repeat[0]["metrics"]["val_acc"], repeat[1]["metrics"]["val_acc"]],
        }
        table.append(
            "Два запуска `configs/base.yaml` с seed 0: "
            + ", ".join(f"`{r['run_id']}`" for r in repeat)
            + "; `history.csv` совпал (без столбца времени эпохи): "
            + ("да" if same["history.csv (без столбца времени эпохи)"] else "нет")
            + ", `predictions.csv` совпал: "
            + ("да" if same["predictions.csv"] else "нет")
            + f"; val_acc = {out['repeat']['val_acc'][0]:.4f} в обоих."
        )
        table.append("")

    if base_seeds:
        seeds = [0] + [r["seed"] for r in base_seeds if r["seed"] != 0]
        runs0 = [r for r in runs if r["series"] == "repeat" and r["seed"] == 0][:1] + base_seeds
        runs0 = sorted(runs0, key=lambda r: r["seed"])
        accs = [r["metrics"]["val_acc"] for r in runs0]
        rows = []
        for r in runs0:
            rows.append(
                [
                    r["run_id"],
                    r["seed"],
                    f"{r['metrics']['val_acc']:.4f}",
                    f"{r['metrics']['val_acc'] * 100:.1f}",
                    f"{r['metrics']['train_time_s']:.1f}",
                    r["meta"]["commit"][:8],
                ]
            )
        table.append(md_table(["run_id", "seed", "val_acc", "val_acc, %", "время, с", "коммит"], rows))
        table.append("")
        summary = {
            "min": min(accs),
            "median": statistics.median(accs),
            "max": max(accs),
            "spread_pp": (max(accs) - min(accs)) * 100,
            "values_pp": [round(a * 100, 2) for a in accs],
        }
        out["base_seeds"] = summary
        table.append(
            f"Разброс по seed 0–5: min {summary['min'] * 100:.1f} %, медиана "
            f"{summary['median'] * 100:.1f} %, max {summary['max'] * 100:.1f} %, "
            f"размах {summary['spread_pp']:.1f} п.п."
        )
        table.append("")

    if len(base_seeds) >= 2:
        a, b = base_seeds[0], base_seeds[1]
        pa, pb = read_predictions(a, "val"), read_predictions(b, "val")
        with open(a["path"] / "predictions.csv", newline="", encoding="utf-8") as fh:
            truth = {int(r["index"]): int(r["y_true"]) for r in csv.DictReader(fh) if r["split"] == "val"}
        both_right = sum(1 for i in pa if pa[i] == truth[i] and pb[i] == truth[i])
        a_only = sum(1 for i in pa if pa[i] == truth[i] and pb[i] != truth[i])
        b_only = sum(1 for i in pa if pb[i] == truth[i] and pa[i] != truth[i])
        both_wrong = sum(1 for i in pa if pa[i] != truth[i] and pb[i] != truth[i])
        out["disagreement"] = {
            "a": a["run_id"],
            "b": b["run_id"],
            "seeds": [a["seed"], b["seed"]],
            "both_right": both_right,
            "a_only": a_only,
            "b_only": b_only,
            "both_wrong": both_wrong,
            "n_val": len(truth),
        }
        table.append(
            f"Сравнение предсказаний seed {a['seed']} и seed {b['seed']} на val (360 изображений): "
            f"верны у обоих — {both_right}, верен только seed {a['seed']} — {a_only}, "
            f"верен только seed {b['seed']} — {b_only}, ошиблись оба — {both_wrong}."
        )
        table.append(
            f"Разница в точности {abs(a['metrics']['val_acc'] - b['metrics']['val_acc']) * 100:.1f} п.п. "
            f"скрывает {a_only + b_only} изображений с разным ответом."
        )
        # figure
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        ax.bar([r["seed"] for r in runs0], [r["metrics"]["val_acc"] * 100 for r in runs0],
               color="#2b6cb0", width=0.55)
        ax.axhline(summary["median"] * 100, color="#c53030", linestyle="--", linewidth=1,
                   label=f"медиана {summary['median'] * 100:.1f} %")
        ax.set_xlabel("seed обучения")
        ax.set_ylabel("точность на val, %")
        ax.set_title("Эксперимент 1: точность базовой конфигурации по seed")
        lo, hi = min(accs) * 100, max(accs) * 100
        ax.set_ylim(max(0, lo - 1.2), hi + 0.8)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "fig1_seeds.png", dpi=160)
        plt.close(fig)
    return "\n".join(table)


def experiment_two(out: dict) -> str:
    db = ROOT / "optuna.db"
    table = ["### Таблица 2. Эксперимент 2: поиск гиперпараметров", ""]
    if not db.exists():
        return "\n".join(table + ["нет optuna.db"])
    study = optuna.load_study(study_name="lr0_search", storage=f"sqlite:///{db.as_posix()}")
    trials = study.trials
    counts = {}
    epochs_run = 0
    for t in trials:
        counts[t.state.name] = counts.get(t.state.name, 0) + 1
        reported = getattr(t, "intermediate_values", None)
        epochs_run += len(reported) if reported else (30 if t.state.name == "COMPLETE" else 0)
    planned = len(trials) * 30
    table.append(
        md_table(
            ["состояние", "trial"],
            [[k, v] for k, v in sorted(counts.items())],
        )
    )
    table.append("")
    table.append(
        f"Выполнено эпох: {epochs_run} из {planned} (прунер сэкономил "
        f"{planned - epochs_run} эпох, {100 * (planned - epochs_run) / planned:.0f} %)."
    )
    table.append("")
    best_trial = max((t for t in trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.value)
    table.append(
        f"Лучший trial: №{best_trial.number}, val_acc = {best_trial.value * 100:.2f} %, "
        f"параметры: " + ", ".join(f"{k}={v}" for k, v in best_trial.params.items())
    )
    table.append("")
    out["search"] = {
        "n_trials": len(trials),
        "states": counts,
        "epochs_run": epochs_run,
        "epochs_planned": planned,
        "best_trial": best_trial.number,
        "best_value": best_trial.value,
        "best_params": best_trial.params,
        "trial_state": {t.number: t.state.name for t in trials},
    }

    # figure: trial number vs val accuracy, best-so-far line
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    best_so_far, line_x, line_y = -1, [], []
    for t in trials:
        reported = getattr(t, "intermediate_values", None) or {}
        vals = [reported[step] for step in sorted(reported)]
        final = vals[-1] if vals else (t.value if t.value is not None else float("nan"))
        state = t.state.name
        ax.scatter(t.number, final * 100, s=26, color=STATE_COLOR.get(state, "#718096"),
                   marker="o" if state == "COMPLETE" else "x", zorder=3)
        if state == "COMPLETE" and t.value > best_so_far:
            best_so_far = t.value
        line_x.append(t.number)
        line_y.append(best_so_far * 100 if best_so_far >= 0 else np.nan)
    ax.plot(line_x, line_y, color="#c53030", linewidth=1.6, label="лучшее значение на данный момент")
    handles = [plt.Line2D([], [], marker="o", color=STATE_COLOR["COMPLETE"], linestyle="", label="COMPLETE"),
               plt.Line2D([], [], marker="x", color=STATE_COLOR["PRUNED"], linestyle="", label="PRUNED"),
               plt.Line2D([], [], marker="x", color=STATE_COLOR["FAIL"], linestyle="", label="FAIL"),
               plt.Line2D([], [], color="#c53030", label="best-so-far")]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.set_xlabel("номер trial")
    ax.set_ylabel("точность на val, %")
    ax.set_title("Эксперимент 2: 40 trial, TPE + MedianPruner")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_search_trials.png", dpi=160)
    plt.close(fig)

    try:
        importance = optuna.importance.get_param_importances(study)
    except Exception:  # noqa: BLE001
        importance = {}
    out["importance"] = dict(importance)
    if importance:
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        names = list(importance)
        vals = [importance[n] for n in names]
        order = np.argsort(vals)
        ax.barh([names[i] for i in order], [vals[i] for i in order], color="#2b6cb0")
        ax.set_xlabel("важность параметра")
        ax.set_title("Важность гиперпараметров (optuna.importance)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "fig3_importance.png", dpi=160)
        plt.close(fig)
    return "\n".join(table)


def experiment_three(runs: list[dict], out: dict) -> str:
    final = [r for r in runs if r["series"] == "final"]
    table = ["### Таблица 3. Эксперимент 3: честное сравнение на новых seed", ""]
    base = {r["seed"]: r for r in final if config_name(r) == "base"}
    best = {r["seed"]: r for r in final if config_name(r) == "best"}
    seeds = sorted(set(base) & set(best))
    if not seeds:
        return "\n".join(table + ["серия final не найдена"])

    rows, dvals, dtests = [], [], []
    fixed_total = broken_total = 0
    for s in seeds:
        b, t = base[s]["metrics"], best[s]["metrics"]
        dv = t["val_acc"] - b["val_acc"]
        dt = t["test_acc"] - b["test_acc"]
        dvals.append(dv)
        dtests.append(dt)
        pb, pt = read_predictions(base[s], "test"), read_predictions(best[s], "test")
        with open(base[s]["path"] / "predictions.csv", newline="", encoding="utf-8") as fh:
            truth = {int(r["index"]): int(r["y_true"]) for r in csv.DictReader(fh) if r["split"] == "test"}
        fixed = sum(1 for i in pb if pb[i] != truth[i] and pt[i] == truth[i])
        broken = sum(1 for i in pb if pb[i] == truth[i] and pt[i] != truth[i])
        fixed_total += fixed
        broken_total += broken
        rows.append(
            [
                s,
                base[s]["run_id"],
                best[s]["run_id"],
                f"{b['val_acc'] * 100:.2f}",
                f"{t['val_acc'] * 100:.2f}",
                f"{dv * 100:+.2f}",
                f"{b['test_acc'] * 100:.2f}",
                f"{t['test_acc'] * 100:.2f}",
                f"{dt * 100:+.2f}",
                f"{fixed}/{broken}",
            ]
        )
    table.append(
        md_table(
            ["seed", "base run", "best run", "base val, %", "best val, %", "Δval, п.п.",
             "base test, %", "best test, %", "Δtest, п.п.", "test: исправлено/испорчено"],
            rows,
        )
    )
    table.append("")
    stats = {
        "seeds": seeds,
        "delta_val_pp": [round(d * 100, 2) for d in dvals],
        "delta_test_pp": [round(d * 100, 2) for d in dtests],
        "delta_val_median_pp": round(statistics.median(dvals) * 100, 2),
        "delta_test_median_pp": round(statistics.median(dtests) * 100, 2),
        "delta_val_range_pp": [round(min(dvals) * 100, 2), round(max(dvals) * 100, 2)],
        "delta_test_range_pp": [round(min(dtests) * 100, 2), round(max(dtests) * 100, 2)],
        "fixed_test": fixed_total,
        "broken_test": broken_total,
        "positive_test_deltas": sum(1 for d in dtests if d > 0),
        "base_val_mean": statistics.mean(base[s]["metrics"]["val_acc"] for s in seeds),
        "best_val_mean": statistics.mean(best[s]["metrics"]["val_acc"] for s in seeds),
        "base_test_mean": statistics.mean(base[s]["metrics"]["test_acc"] for s in seeds),
        "best_test_mean": statistics.mean(best[s]["metrics"]["test_acc"] for s in seeds),
    }
    out["final"] = stats
    table.append(
        f"Δval: медиана {stats['delta_val_median_pp']:+.2f} п.п., диапазон "
        f"{stats['delta_val_range_pp'][0]:+.2f}…{stats['delta_val_range_pp'][1]:+.2f} п.п.  \n"
        f"Δtest: медиана {stats['delta_test_median_pp']:+.2f} п.п., диапазон "
        f"{stats['delta_test_range_pp'][0]:+.2f}…{stats['delta_test_range_pp'][1]:+.2f} п.п., "
        f"положительных {stats['positive_test_deltas']} из {len(seeds)}.  \n"
        f"Суммарно по пяти seed на test лучшая конфигурация исправила {fixed_total} "
        f"изображений и испортила {broken_total}."
    )
    table.append("")

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = np.arange(len(seeds))
    ax.bar(x - 0.18, [d * 100 for d in dvals], width=0.36, color="#2b6cb0", label="Δval")
    ax.bar(x + 0.18, [d * 100 for d in dtests], width=0.36, color="#c53030", label="Δtest")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"s{s}" for s in seeds])
    ax.set_ylabel("разность точностей, п.п.")
    ax.set_title("Эксперимент 3: прирост лучшей конфигурации над базовой")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_final_delta.png", dpi=160)
    plt.close(fig)
    return "\n".join(table)


def main() -> int:
    runs = load_runs()
    training_runs = [r for r in runs if "val_acc" in r["metrics"]]
    out: dict = {"n_runs": len(training_runs), "runs": [
        {
            "run_id": r["run_id"],
            "series": r["series"],
            "config": config_name(r),
            "seed": r["seed"],
            "val_acc": r["metrics"]["val_acc"],
            "test_acc": r["metrics"].get("test_acc"),
            "train_time_s": r["metrics"]["train_time_s"],
            "commit": r["meta"]["commit"][:12],
        }
        for r in training_runs
    ]}

    parts = [
        "# Таблицы отчёта ЛР0",
        "",
        "Все таблицы и рисунки построены `scripts/analyze.py` из `runs/` и `optuna.db`.",
        "",
        experiment_one(training_runs, out),
        "",
        experiment_two(out),
        "",
        experiment_three(training_runs, out),
    ]
    (ROOT / "reports" / "tables.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    (ROOT / "reports" / "numbers.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"runs: {len(runs)}")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, ensure_ascii=False, indent=2, default=str)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
