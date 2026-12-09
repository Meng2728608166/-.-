"""MLflow helpers for the LR1 runs."""
from __future__ import annotations

from .common import ROOT


def tracking_uri() -> str:
    return f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def init(experiment: str = "lr1"):
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment)
    return mlflow


def log_params(mlflow, params: dict) -> None:
    clean = {}
    for k, v in params.items():
        if isinstance(v, bool):
            clean[k] = str(v)
        elif isinstance(v, (int, float, str)):
            clean[k] = v
        else:
            clean[k] = str(v)
    mlflow.log_params(clean)


def log_metrics(mlflow, metrics: dict) -> None:
    clean = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
            clean[k] = float(v)
    if clean:
        mlflow.log_metrics(clean)

