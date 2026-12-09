#!/usr/bin/env python
"""Train and evaluate one configuration. One run = one command.

    python train.py --config configs/base.yaml [--seed N] [--eval-test]
                    [--series NAME] [--run-root runs] [--allow-dirty]

Everything about the run is written to runs/<run_id>/ and to MLflow.
"""
from __future__ import annotations

import argparse
import csv
import sys
import traceback
from pathlib import Path

import numpy as np

from src import tracking
from src.common import (
    ROOT,
    RunDir,
    git_commit,
    git_dirty,
    load_config,
    make_run_id,
    sha256_file,
    utc_now,
    versions,
    write_json,
    write_yaml,
)
from src.data import dataset_fingerprint, get_arrays, load_split
from src.trainer import Trainer


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LR0: one training run from one config")
    p.add_argument("--config", required=True, help="path to a YAML config")
    p.add_argument("--seed", type=int, default=None, help="overrides seed from the config")
    p.add_argument("--eval-test", action="store_true", help="also evaluate on the holdout test split")
    p.add_argument("--series", default=None, help="series name recorded in metadata")
    p.add_argument("--run-root", default="runs", help="where run directories are created")
    p.add_argument("--allow-dirty", action="store_true", help="skip the clean-tree check (debug only)")
    p.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow (debug only)")
    return p.parse_args(argv)


def check_clean_tree(allow_dirty: bool) -> tuple[str, str]:
    commit = git_commit()
    dirty = git_dirty()
    if dirty and not allow_dirty:
        raise SystemExit(
            "Refusing to start a run: the working tree has uncommitted changes.\n" + dirty
        )
    return commit, dirty


def write_predictions(path: Path, blocks: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "index", "y_true", "y_pred"])
        for block in blocks:
            for idx, yt, yp in zip(block["index"], block["y_true"], block["y_pred"]):
                w.writerow([block["split"], int(idx), int(yt), int(yp)])


def read_predictions(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def accuracy_from_rows(rows, split: str) -> tuple[int, float]:
    sel = [r for r in rows if r["split"] == split]
    if not sel:
        return 0, float("nan")
    hits = sum(int(r["y_true"]) == int(r["y_pred"]) for r in sel)
    return len(sel), hits / len(sel)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = load_config(cfg_path, {"seed": args.seed})
    if args.series:
        cfg["series"] = args.series

    commit, dirty = check_clean_tree(args.allow_dirty)
    split_path = ROOT / "data" / "split.json"
    split_sha = sha256_file(split_path)
    split = load_split(verify=True)
    arrays = get_arrays(split)

    run_root = Path(args.run_root)
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_id = make_run_id(cfg_path.stem, int(cfg["seed"]))
    try:
        config_rel = str(cfg_path.relative_to(ROOT))
    except ValueError:
        config_rel = str(cfg_path)
    rd = RunDir(run_root, run_id)
    rd.start(
        experiment=cfg["experiment"],
        series=cfg["series"],
        config_path=config_rel,
        seed=int(cfg["seed"]),
        split_seed=int(cfg["split_seed"]),
        commit=commit,
        dirty_tree=bool(dirty),
        eval_test=bool(args.eval_test),
        versions=versions(),
        device=cfg["runtime"].get("device", "cpu"),
        num_threads=int(cfg["runtime"].get("num_threads", 1)),
        data={
            "split_json": {"path": "data/split.json", "sha256": split_sha},
            "digits_fingerprint": dataset_fingerprint(),
            "sizes": split["sizes"],
        },
        command=" ".join([Path(sys.executable).name, "train.py", *sys.argv[1:]]),
    )
    write_yaml(rd.file("config.yaml"), cfg)

    mlflow = None
    mlflow_run = None
    if not args.no_mlflow:
        mlflow = tracking.init("lr0")
        mlflow_run = mlflow.start_run(run_name=run_id)
        tracking.log_config(mlflow, cfg)
        mlflow.set_tags(
            {
                "work": cfg["experiment"],
                "series": cfg["series"],
                "commit": commit,
                "seed": str(cfg["seed"]),
                "run_dir": run_id,
            }
        )

    history_path = rd.file("history.csv")
    pred_path = rd.file("predictions.csv")
    try:
        trainer = Trainer(cfg, arrays, seed=int(cfg["seed"]), num_threads=int(cfg["runtime"].get("num_threads", 1)))
        with open(history_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh, fieldnames=["epoch", "train_loss", "val_loss", "val_acc", "epoch_time_s"]
            )
            w.writeheader()
            fh.flush()
            for record in trainer.history():
                w.writerow(record)
                fh.flush()
                if mlflow:
                    tracking.log_epoch(mlflow, record)

        blocks = [trainer.predictions("val")]
        if args.eval_test:
            blocks.append(trainer.predictions("test"))
        write_predictions(pred_path, blocks)

        # ---- every reported number is recomputed from files on disk ------- #
        rows = read_predictions(pred_path)
        n_val, val_acc = accuracy_from_rows(rows, "val")
        n_test, test_acc = accuracy_from_rows(rows, "test")
        with open(history_path, newline="", encoding="utf-8") as fh:
            hist = list(csv.DictReader(fh))
        metrics = {
            "val_acc": round(val_acc, 6),
            "val_loss": round(float(hist[-1]["val_loss"]), 6),
            "val_n": n_val,
            "epochs": len(hist),
            "train_time_s": round(sum(float(h["epoch_time_s"]) for h in hist), 4),
        }
        if args.eval_test:
            metrics.update({"test_acc": round(test_acc, 6), "test_n": n_test})
        write_json(rd.file("metrics.json"), metrics)

        rd.complete(metrics=metrics)
        if mlflow:
            tracking.log_metrics(mlflow, metrics)
            mlflow.set_tag("status", "completed")
            tracking.log_run_dir(mlflow, rd.path)
    except BaseException as exc:  # noqa: BLE001 - the run must record its failure
        rd.fail(exc, traceback.format_exc())
        if mlflow:
            mlflow.set_tag("status", "failed")
            mlflow.set_tag("error", f"{type(exc).__name__}: {exc}")
            tracking.log_run_dir(mlflow, rd.path)
        raise
    finally:
        if mlflow_run is not None:
            mlflow.end_run()

    print(f"run_id  {run_id}")
    for key, value in metrics.items():
        print(f"{key:14s} {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
