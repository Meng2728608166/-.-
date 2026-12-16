#!/usr/bin/env python
"""Write configs/best.yaml from the best COMPLETE trial of optuna.db.

    python scripts/export_best.py [--space configs/search_space.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna

from src.common import ROOT, read_yaml, write_yaml


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--space", default="configs/search_space.yaml")
    p.add_argument("--base", default="configs/base.yaml")
    p.add_argument("--out", default="configs/best.yaml")
    args = p.parse_args(argv)

    space_cfg = read_yaml(ROOT / args.space)
    storage = f"sqlite:///{(ROOT / 'optuna.db').as_posix()}"
    study = optuna.load_study(study_name=space_cfg["study"], storage=storage)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise SystemExit("no COMPLETE trials in the study")
    best = max(complete, key=lambda t: t.value)
    params = best.params

    cfg = read_yaml(ROOT / args.base)
    cfg["series"] = "best"
    cfg["seed"] = int(space_cfg["fixed"]["seed"])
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
    cfg["source"] = {
        "study": space_cfg["study"],
        "trial": int(best.number),
        "value_val_acc": float(best.value),
    }
    write_yaml(ROOT / args.out, cfg)
    print(f"best trial {best.number}: val_acc={best.value:.6f}")
    for k, v in cfg["model"].items():
        print(f"  model.{k} = {v}")
    for k, v in cfg["train"].items():
        print(f"  train.{k} = {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
