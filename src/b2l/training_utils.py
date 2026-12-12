"""Torch-free training helpers: learning-rate schedule, metric direction, early stopping."""
from __future__ import annotations

import math

# metric names containing one of these are "lower is better"
_LOWER_BETTER = ("loss", "mse", "contrastive", "rank")


def metric_mode(name: str, mode: str = "auto") -> str:
    """'max' or 'min' for a monitored metric. `mode` overrides the name-based guess."""
    if mode in ("max", "min"):
        return mode
    if mode != "auto":
        raise ValueError(f"select_mode must be auto|max|min, got {mode}")
    return "min" if any(t in name for t in _LOWER_BETTER) else "max"


def lr_factor(step: int, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0,
              schedule: str = "cosine") -> float:
    """Multiplier on the base learning rate at optimizer step `step` (0-based).

    Linear warm-up over `warmup_steps`, then either constant or cosine decay to `min_ratio` at `total_steps`.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "constant":
        return 1.0
    if schedule == "cosine":
        span = max(1, total_steps - warmup_steps)
        p = min(1.0, max(0.0, (step - warmup_steps) / span))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
    raise ValueError(f"Unknown lr_schedule: {schedule}")


class EarlyStopper:
    """Track the best value of a monitored metric and decide when to stop.

    update(epoch, value) -> (improved, should_stop)
    Stops when the metric has not improved by more than `min_delta` for `patience` consecutive epochs,
    but never before `min_epochs`. patience <= 0 disables stopping (best tracking still works).
    """

    def __init__(self, mode: str, patience: int = 0, min_epochs: int = 0, min_delta: float = 0.0):
        if mode not in ("max", "min"):
            raise ValueError(mode)
        self.mode, self.patience, self.min_epochs, self.min_delta = mode, int(patience), int(min_epochs), float(min_delta)
        self._best: float | None = None      # sign-normalised: larger is better
        self.best_epoch = -1
        self.bad_epochs = 0

    @property
    def best_value(self) -> float | None:
        if self._best is None:
            return None
        return self._best if self.mode == "max" else -self._best

    def update(self, epoch: int, value: float) -> tuple[bool, bool]:
        v = float(value) if self.mode == "max" else -float(value)
        if math.isnan(v):
            improved = self.best_epoch < 0          # keep at least one checkpoint, but never call NaN "best"
            if improved:
                self.best_epoch = epoch
            else:
                self.bad_epochs += 1
        else:
            improved = self._best is None or v > self._best + self.min_delta
            if improved:
                self._best, self.best_epoch, self.bad_epochs = v, epoch, 0
            else:
                self.bad_epochs += 1
        stop = self.patience > 0 and epoch >= self.min_epochs and self.bad_epochs >= self.patience
        return improved, stop
