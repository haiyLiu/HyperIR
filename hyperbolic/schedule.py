"""
LR schedule helper for the "解耦方向与累积" trainer.

The new design has a single training phase (no multi-stage curriculum), so
this module reduces to just `lr_lambda_factory`: linear warmup over the first
`warmup_frac` of total steps, then cosine decay to `min_lr_frac` of the base
LR.
"""
from __future__ import annotations

import math


def lr_lambda_factory(
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.01,
):
    """Return a callable for `torch.optim.lr_scheduler.LambdaLR`."""
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_lr_frac + (1.0 - min_lr_frac) * cos

    return lr_lambda
