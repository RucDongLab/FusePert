"""Optimizer policy for the released FusePert training protocol."""

from __future__ import annotations

from torch import nn
from torch.optim import AdamW


def build_optimizer(
    model: nn.Module, *, learning_rate: float, weight_decay: float
) -> AdamW:
    """Apply weight decay to learned matrices, not biases/norms/NB calibration vectors."""
    decay, no_decay = [], []
    for _, parameter in model.named_parameters():
        # Matrix weights receive decay. Vectors include biases, normalization
        # scales, and per-gene NB calibration values and are intentionally exempt.
        if not parameter.requires_grad:
            continue
        excluded = parameter.ndim < 2
        (no_decay if excluded else decay).append(parameter)
    if not decay:
        raise ValueError("optimizer has no decayed matrix parameters")
    return AdamW(
        (
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ),
        lr=learning_rate,
        betas=(0.9, 0.999),
    )


def optimizer_audit(model: nn.Module, optimizer: AdamW) -> dict:
    """Record and validate the exact parameter membership of each AdamW group."""
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    assigned = []
    for group in optimizer.param_groups:
        local_names = [names[id(parameter)] for parameter in group["params"]]
        assigned.extend(local_names)
        groups.append(
            {
                "weight_decay": float(group["weight_decay"]),
                "tensor_count": len(local_names),
                "parameter_count": int(
                    sum(parameter.numel() for parameter in group["params"])
                ),
                "parameter_names": local_names,
            }
        )
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(trainable):
        raise RuntimeError(
            "optimizer groups do not cover trainable parameters exactly once"
        )
    return {
        "rule": "decay learned matrices; exclude biases, normalization and NB calibration vectors",
        "groups": groups,
    }
