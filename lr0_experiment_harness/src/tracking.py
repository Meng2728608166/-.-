"""MLflow logging for a run and for Optuna trials."""
from __future__ import annotations

import math
from pathlib import Path

from .common import ROOT, flatten


def tracking_uri() -> str:
    db = (ROOT / "mlflow.db").as_posix()
    return f"sqlite:///{db}"


def init(experiment: str = "lr0"):
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment)
    return mlflow


def parent_run(mlflow, name: str, tags: dict):
    return mlflow.start_run(run_name=name, tags=tags)


def log_config(mlflow, cfg: dict) -> None:
    params = {}
    for key, value in flatten(cfg).items():
        if isinstance(value, bool):
            value = str(value)
        if isinstance(value, (int, float, str)):
            params[key] = value
        else:
            params[key] = str(value)
    mlflow.log_params(params)


def log_epoch(mlflow, record: dict) -> None:
    step = int(record["epoch"])
    for key in ("train_loss", "val_loss", "val_acc", "epoch_time_s"):
        mlflow.log_metric(key, float(record[key]), step=step)


def log_metrics(mlflow, metrics: dict) -> None:
    clean = {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))
    }
    if clean:
        mlflow.log_metrics(clean)


def log_run_dir(mlflow, run_dir: Path) -> None:
    if run_dir.exists():
        mlflow.log_artifacts(str(run_dir))
