"""Learning-rate schedules indexed by successful optimizer updates."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, OneCycleLR

from ..config import TrainingConfig


class LinearWarmupCosineLR(LRScheduler):
    """Linearly warm up, then cosine-decay once to a fixed LR floor.

    Step zero is the LR used for the first update. After ``warmup_steps``
    updates the LR reaches each group's original peak; after ``total_steps``
    updates it reaches ``min_lr`` and stays there. Positive warm-up fractions
    round up to whole steps, leaving at least one cosine step. A single-update
    run has no warm-up. State is fully serializable for checkpoint restoration.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        total_steps: int,
        warmup_ratio: float,
        initial_lr: float,
        min_lr: float,
    ) -> None:
        if (
            not isinstance(total_steps, int)
            or isinstance(total_steps, bool)
            or total_steps < 1
        ):
            raise ValueError("total_steps must be a positive integer")
        if not 0 <= warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")
        for value in (initial_lr, min_lr):
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "initial_lr and min_lr must be finite and non-negative"
                )
        for group in optimizer.param_groups:
            peak = group["lr"]
            if not math.isfinite(peak) or peak <= 0 or max(initial_lr, min_lr) > peak:
                raise ValueError(
                    "peak LR must be positive and at least initial_lr and min_lr"
                )
        self.total_steps = total_steps
        self.warmup_steps = min(math.ceil(total_steps * warmup_ratio), total_steps - 1)
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        step = max(0, min(self.last_epoch, self.total_steps))
        if step < self.warmup_steps:
            fraction = step / self.warmup_steps
            return [
                self.initial_lr + (peak - self.initial_lr) * fraction
                for peak in self.base_lrs
            ]
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.min_lr + (peak - self.min_lr) * factor for peak in self.base_lrs]


def build_scheduler(
    optimizer: Optimizer, config: TrainingConfig, *, steps_per_epoch: int
) -> LRScheduler:
    """Build the selected schedule; callers step only after a parameter update."""
    config.validate()
    if config.scheduler == "onecycle":
        return OneCycleLR(
            optimizer,
            max_lr=config.max_learning_rate,
            epochs=config.max_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=config.onecycle_pct_start,
            div_factor=config.onecycle_div_factor,
            final_div_factor=config.onecycle_final_div_factor,
        )
    return LinearWarmupCosineLR(
        optimizer,
        total_steps=config.max_epochs * steps_per_epoch,
        warmup_ratio=config.warmup_ratio,
        initial_lr=config.initial_learning_rate,
        min_lr=config.min_learning_rate,
    )
