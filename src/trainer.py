"""Model definition and the deterministic training loop.

The loop is written as a generator that yields one record per epoch, so that
both `train.py` and the Optuna objective drive exactly the same code and the
Optuna pruner can interrupt a trial between epochs.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int, num_threads: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(num_threads))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MLP(nn.Module):
    def __init__(self, n_layers: int, hidden: int, dropout: float, n_in: int = 64, n_out: int = 10):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for _ in range(int(n_layers)):
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            width = hidden
        layers.append(nn.Linear(width, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # pragma: no cover - trivial
        return self.net(x)


@dataclass
class Trainer:
    cfg: dict
    arrays: dict
    seed: int
    num_threads: int = 1
    model: nn.Module = field(init=False)
    optim: torch.optim.Optimizer = field(init=False)
    _gen: torch.Generator = field(init=False)
    epochs_done: int = 0
    train_time_s: float = 0.0

    def __post_init__(self):
        seed_everything(self.seed, self.num_threads)
        self.X = {k: torch.from_numpy(v[0]) for k, v in self.arrays.items()}
        self.y = {k: torch.from_numpy(v[1]) for k, v in self.arrays.items()}
        m = self.cfg["model"]
        self.model = MLP(
            n_layers=int(m["n_layers"]),
            hidden=int(m["hidden"]),
            dropout=float(m.get("dropout", 0.0)),
        )
        tr = self.cfg["train"]
        self.optim = torch.optim.Adam(
            self.model.parameters(),
            lr=float(tr["lr"]),
            weight_decay=float(tr["weight_decay"]),
        )
        self.loss_fn = nn.CrossEntropyLoss()
        self._gen = torch.Generator()
        self.batch_size = int(tr["batch_size"])
        self.epochs = int(tr["epochs"])

    # ------------------------------------------------------------------ #
    def _shuffle(self, n: int, epoch: int) -> torch.Tensor:
        # A fresh generator per epoch: the order depends only on (seed, epoch),
        # so a repeated run with the same seed reproduces every batch.
        self._gen.manual_seed(self.seed * 100_000 + epoch)
        return torch.randperm(n, generator=self._gen)

    def _run_epoch(self, epoch: int) -> float:
        self.model.train()
        perm = self._shuffle(len(self.X["train"]), epoch)
        total, seen = 0.0, 0
        for start in range(0, len(perm), self.batch_size):
            idx = perm[start : start + self.batch_size]
            xb, yb = self.X["train"][idx], self.y["train"][idx]
            self.optim.zero_grad()
            loss = self.loss_fn(self.model(xb), yb)
            loss.backward()
            self.optim.step()
            total += float(loss.item()) * len(idx)
            seen += len(idx)
        return total / seen

    @torch.no_grad()
    def evaluate(self, split: str) -> tuple[float, np.ndarray]:
        self.model.eval()
        logits = self.model(self.X[split])
        loss = float(self.loss_fn(logits, self.y[split]).item())
        pred = logits.argmax(dim=1).numpy().astype(np.int64)
        return loss, pred

    def history(self):
        """Yield one dict per epoch and keep the running time."""
        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            train_loss = self._run_epoch(epoch)
            val_loss, pred = self.evaluate("val")
            dt = time.perf_counter() - t0
            self.epochs_done = epoch
            self.train_time_s += dt
            yield {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(float((pred == self.y["val"].numpy()).mean()), 6),
                "epoch_time_s": round(dt, 4),
            }

    def predictions(self, split: str) -> dict:
        _, pred = self.evaluate(split)
        return {
            "split": split,
            "index": self.arrays[split][2].tolist(),
            "y_true": self.y[split].numpy().astype(int).tolist(),
            "y_pred": pred.astype(int).tolist(),
        }
