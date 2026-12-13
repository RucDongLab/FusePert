"""Reconstruction and perturbation-response losses for FusePert."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..config import LossConfig


def _broadcast(reference: Tensor, mask: Tensor) -> Tensor:
    """Move, cast, and broadcast a mask to the reference [batch, readout] shape."""
    try:
        return torch.broadcast_to(
            mask.to(device=reference.device, dtype=reference.dtype), reference.shape
        )
    except RuntimeError as error:
        raise ValueError("mask is not broadcastable to [B, G]") from error


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean over selected elements, returning zero safely for an empty mask."""
    weights = _broadcast(values, mask)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def negative_binomial_nll(
    counts: Tensor, mean: Tensor, dispersion: Tensor, eps: float
) -> Tensor:
    """Element-wise NB2 negative log likelihood with gene-wise dispersion."""
    if counts.shape != mean.shape:
        raise ValueError("counts and mean must have identical shapes")
    y = counts.to(device=mean.device, dtype=mean.dtype)
    theta = torch.broadcast_to(
        dispersion.to(device=mean.device, dtype=mean.dtype), mean.shape
    ).clamp_min(eps)
    mu = mean.clamp_min(eps)
    log_probability = (
        torch.lgamma(y + theta)
        - torch.lgamma(theta)
        - torch.lgamma(y + 1)
        + theta * (torch.log(theta) - torch.log(theta + mu))
        + y * (torch.log(mu) - torch.log(theta + mu))
    )
    return -log_probability


def centered_cosine_loss(
    prediction: Tensor, target: Tensor, mask: Tensor, eps: float
) -> Tensor:
    """Compare response direction after centering over the selected genes."""
    weights = _broadcast(prediction, mask)
    count = weights.sum(1, keepdim=True).clamp_min(1.0)
    pred = (prediction - (prediction * weights).sum(1, keepdim=True) / count) * weights
    true = (target - (target * weights).sum(1, keepdim=True) / count) * weights
    pred_sq, true_sq = pred.square().sum(1), true.square().sum(1)
    valid = (weights.sum(1) > 1) & (pred_sq > eps * eps) & (true_sq > eps * eps)
    if not torch.any(valid):
        return prediction.new_zeros(())
    cosine = (pred * true).sum(1) / (
        pred_sq.clamp_min(eps * eps).sqrt() * true_sq.clamp_min(eps * eps).sqrt()
    )
    return (1 - cosine[valid]).mean()


class FusePertLoss(nn.Module):
    """Combine NB or log-expression MSE with DE, target and delta-direction terms."""

    def __init__(self, config: LossConfig | None = None) -> None:
        super().__init__()
        self.config = config or LossConfig()
        self.config.validate()

    def forward(
        self,
        *,
        observed_counts: Tensor,
        nb_mean: Tensor,
        nb_dispersion: Tensor,
        predicted_expression: Tensor,
        observed_expression: Tensor,
        predicted_delta: Tensor,
        target_delta: Tensor,
        perturbation_readout_index: Tensor,
        perturbation_mask: Tensor,
        de_mask: Tensor,
        de_predicted_delta: Tensor | None = None,
        de_target_delta: Tensor | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        perturbed = perturbation_mask.to(
            predicted_expression.device, predicted_expression.dtype
        )
        # Both modes supervise every cell across the full training-output gene axis.
        if cfg.reconstruction == "nb":
            reconstruction = negative_binomial_nll(
                observed_counts, nb_mean, nb_dispersion, cfg.eps
            ).mean()
        else:
            if predicted_expression.shape != observed_expression.shape:
                raise ValueError(
                    "predicted and observed expression must have identical shapes"
                )
            reconstruction = F.mse_loss(predicted_expression, observed_expression)
        if (de_predicted_delta is None) != (de_target_delta is None):
            raise ValueError(
                "de_predicted_delta and de_target_delta must be provided together"
            )
        if de_predicted_delta is None:
            de_prediction = predicted_expression
            de_target = observed_expression
        else:
            de_prediction = de_predicted_delta
            de_target = de_target_delta
        if de_prediction.shape != de_target.shape:
            raise ValueError("DE prediction and target must have identical shapes")
        huber = F.smooth_l1_loss(
            de_prediction, de_target, reduction="none", beta=cfg.huber_delta
        )
        de = _masked_mean(huber, _broadcast(huber, de_mask) * perturbed[:, None])
        target = self._target_loss(
            predicted_expression,
            observed_expression,
            perturbation_readout_index,
            perturbed,
        )
        cosine = centered_cosine_loss(
            predicted_delta, target_delta, perturbed[:, None], cfg.eps
        )
        total = (
            cfg.nb_weight * reconstruction
            + cfg.de_weight * de
            + cfg.target_weight * target
            + cfg.delta_cosine_weight * cosine
        )
        return {
            "total": total,
            cfg.reconstruction_metric: reconstruction,
            "de": de,
            "target": target,
            "delta_cosine": cosine,
        }

    def _target_loss(
        self,
        predicted_expression,
        observed_expression,
        perturbation_readout_index,
        perturbed,
    ):
        cfg = self.config
        indices = perturbation_readout_index.to(
            predicted_expression.device, torch.long
        )[:, None]
        valid_target = (indices >= 0) & (perturbed[:, None] > 0)
        safe_indices = indices.clamp_min(0)
        # Measured non-HVG perturbations have a valid output-local index in the
        # extended workflow. Only targets outside O use -1 and skip this term.
        return _masked_mean(
            F.smooth_l1_loss(
                predicted_expression.gather(1, safe_indices),
                observed_expression.gather(1, safe_indices),
                reduction="none",
                beta=cfg.huber_delta,
            ),
            valid_target,
        )
