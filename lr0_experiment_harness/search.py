#!/usr/bin/env python
"""Optuna search (experiment 2). Resumable: a second call continues the study.

    python search.py --config configs/base.yaml --space configs/search_space.yaml --target 10
    python search.py --config configs/base.yaml --space configs/search_space.yaml --target 40

The first call stops after 10 trials (simulating an interrupted session); the
second one reloads the study from optuna.db (load_if_exists=True) and runs the
missing trials: numbering continues, the total reaches 40.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import optuna

from src import tracking
from src.common import (
    ROOT,
    RunDir,
    flatten,
    git_commit,
    git_dirty,
    load_config,
    make_run_id,
    read_yaml,
    sha256_file,
    utc_now,
    validate_config,
    versions,
    write_json,
    write_yaml,
)
from src.data import get_arrays, load_split
from src.trainer import Trainer


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LR0: Optuna search")
    p.add_argument("--config", default="configs/base.yaml", help="base config (fixed part)")
    p.add_argument("--space", default="configs/search_space.yaml", help="search space")
    p.add_argument("--target", type=int, default=None, help="total number of trials in the study")
    p.add_argument("--run-root", default="runs")
    return p.parse_args(argv)


def suggest(trial, space: dict) -> dict:
    params = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log"))
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log"))
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:  # pragma: no cover
            raise ValueError(f"unknown parameter type {kind!r}")
    return params


def trial_config(base: dict, params: dict) -> dict:
    cfg = deepcopy(base)
    cfg["model"] = {
        "n_layers": int(params.get("n_layers", cfg["model"]["n_layers"])),
        "hidden": int(params.get("hidden", cfg["model"]["hidden"])),
        "dropout": float(params.get("dropout", cfg["model"].get("dropout", 0.0))),
    }
    cfg["train"] = {
        "lr": float(params.get("lr", cfg["train"]["lr"])),
        "weight_decay": float(params.get("weight_decay", cfg["train"]["weight_decay"])),
        "batch_size": int(params.get("batch_size", cfg["train"]["batch_size"])),
        "epochs": int(cfg["train"]["epochs"]),
    }
    validate_config(cfg)
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    base = load_config(ROOT / args.config)
    space_cfg = read_yaml(ROOT / args.space)
    space = space_cfg["space"]
    target = int(args.target or space_cfg["n_trials"])
    seed = int(space_cfg["fixed"]["seed"])

    dirty = git_dirty()
    if dirty:
        raise SystemExit("Refusing to start the search: uncommitted changes.\n" + dirty)
    commit = git_commit()

    split = load_split(verify=True)
    arrays = get_arrays(split)

    storage = f"sqlite:///{(ROOT / 'optuna.db').as_posix()}"
    study = optuna.create_study(
        study_name=space_cfg["study"],
        storage=storage,
        load_if_exists=True,
        direction=space_cfg.get("direction", "maximize"),
        sampler=optuna.samplers.TPESampler(seed=int(space_cfg["sampler"]["seed"])),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=int(space_cfg["pruner"]["n_startup_trials"]),
            n_warmup_steps=int(space_cfg["pruner"]["n_warmup_steps"]),
        ),
    )
    done = len(study.trials)
    to_run = max(0, target - done)
    print(f"study {study.study_name}: {done} trials already, running {to_run} more (target {target})")

    mlflow = tracking.init("lr0")
    rd = RunDir(ROOT / args.run_root, make_run_id("search", seed))
    rd.start(
        experiment="lr0",
        series="search",
        segment=f"trials {done + 1}-{target}",
        study=study.study_name,
        target_trials=target,
        commit=commit,
        versions=versions(),
        data={"split_json": {"path": "data/split.json", "sha256": sha256_file(ROOT / "data" / "split.json")}},
        search_space=space,
        sampler=space_cfg["sampler"],
        pruner=space_cfg["pruner"],
        fixed=space_cfg["fixed"],
        started_at=utc_now(),
    )
    write_yaml(rd.file("config.yaml"), {"study": space_cfg, "base_config": base})

    results_path = rd.file("results.jsonl")
    space_flat = space
    epoch_budget = int(space_cfg["fixed"]["epochs"])
    t_search0 = time.perf_counter()

    def objective(trial):
        params = suggest(trial, space_flat)
        cfg = trial_config(base, params)
        t0 = time.perf_counter()
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.set_tags(
                {"work": "lr0", "series": "search", "trial": str(trial.number), "commit": commit}
            )
            tracking.log_config(mlflow, cfg)
            mlflow.log_params({f"trial.{k}": v for k, v in params.items()})
            trainer = Trainer(cfg, arrays, seed=seed)
            last = {"val_acc": float("nan"), "epoch": 0}
            state = "COMPLETE"
            try:
                for record in trainer.history():
                    tracking.log_epoch(mlflow, record)
                    trial.report(record["val_acc"], step=record["epoch"])
                    last = record
                    if trial.should_prune():
                        state = "PRUNED"
                        raise optuna.TrialPruned()
            except optuna.TrialPruned:
                mlflow.set_tag("state", "PRUNED")
                record_trial(trial, params, state, last, time.perf_counter() - t0, cfg)
                raise
            if math.isnan(float(last["val_acc"])):
                state = "FAIL"
            mlflow.set_tag("state", state)
            tracking.log_metrics(
                mlflow,
                {
                    "val_acc_final": float(last["val_acc"]),
                    "epochs_run": int(last["epoch"]),
                    "trial_time_s": round(time.perf_counter() - t0, 3),
                },
            )
            record_trial(trial, params, state, last, time.perf_counter() - t0, cfg)
            return float(last["val_acc"])

    def record_trial(trial, params, state, last, duration, cfg):
        entry = {
            "trial": int(trial.number),
            "state": state,
            "params": params,
            "config": {"model": cfg["model"], "train": cfg["train"]},
            "val_acc": None if math.isnan(float(last["val_acc"])) else float(last["val_acc"]),
            "epochs_run": int(last["epoch"]),
            "duration_s": round(float(duration), 3),
            "recorded_at": utc_now(),
        }
        with open(results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(
            f"trial {entry['trial']:02d} {state:8s} val_acc={entry['val_acc']} "
            f"epochs={entry['epochs_run']} {entry['duration_s']:.1f}s",
            flush=True,
        )

    with mlflow.start_run(run_name=f"lr0_search_seg{done + 1}-{target}", tags={"work": "lr0", "series": "search"}):
        tracking.log_config(mlflow, base)
        mlflow.log_params({f"space.{k}": json.dumps(v) for k, v in space.items()})
        if to_run:
            study.optimize(objective, n_trials=to_run)

    # ---- summary, recomputed from the study and from results.jsonl ------- #
    trials = study.trials
    counts = {"COMPLETE": 0, "PRUNED": 0, "FAIL": 0, "RUNNING": 0, "WAITING": 0}
    for t in trials:
        counts[t.state.name] = counts.get(t.state.name, 0) + 1

    def epochs_of(trial) -> int:
        reported = getattr(trial, "intermediate_values", None)
        if reported:
            return len(reported)
        return epoch_budget if trial.state.name == "COMPLETE" else 0

    epochs_run = sum(epochs_of(t) for t in trials)
    search_time = time.perf_counter() - t_search0
    stats = {
        "study": study.study_name,
        "n_trials": len(trials),
        "states": counts,
        "epochs_run": int(epochs_run),
        "epochs_planned": len(trials) * epoch_budget,
        "epochs_saved": int(len(trials) * epoch_budget - epochs_run),
        "epochs_saved_pct": round(100.0 * (len(trials) * epoch_budget - epochs_run) / (len(trials) * epoch_budget), 2),
        "best_trial": int(study.best_trial.number) if len(trials) else None,
        "best_value": round(float(study.best_value), 6) if counts.get("COMPLETE") else None,
        "best_params": study.best_params if counts.get("COMPLETE") else None,
        "segment_time_s": round(search_time, 2),
        "target": target,
    }
    write_json(rd.file("metrics.json"), stats)

    df = study.trials_dataframe()
    df.to_csv(rd.file("trials.csv"), index=False)
    try:
        importance = optuna.importance.get_param_importances(study)
    except Exception as exc:  # noqa: BLE001
        importance = {}
        print("importance unavailable:", exc)
    write_json(rd.file("importance.json"), dict(importance))

    rd.complete(metrics=stats)
    tracking.log_metrics(mlflow, {k: v for k, v in stats.items() if isinstance(v, (int, float))})
    tracking.log_run_dir(mlflow, rd.path)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("run_id", rd.path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
