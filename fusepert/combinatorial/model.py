"""Order-invariant source aggregation, with one direct effect per target."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..config import ModelConfig as _SingleModelConfig
from ..model.graph import PreparedMultiGraph
from ..model.losses import (
    FusePertLoss as _SingleFusePertLoss,
)
from ..model.losses import (
    _masked_mean,
)
from ..model.model import FusePert as _SingleFusePert
from ._contract import ARCHITECTURE_IDS, COMBINATION_IDS
from .config import ModelConfig


class FusePert(_SingleFusePert):
    """Single- and dual-target model with order-invariant source aggregation."""

    def __init__(self, config: _SingleModelConfig) -> None:
        config = ModelConfig.from_dict(config.to_dict())
        super().__init__(config)

    @property
    def architecture_id(self) -> str:
        return ARCHITECTURE_IDS[self.config.combination_mode]

    @property
    def combination_id(self) -> str:
        return COMBINATION_IDS[self.config.combination_mode]

    def forward(
        self,
        control_expression: Tensor,
        perturbation_index: Tensor,
        perturbation_mask: Tensor,
        library_size: Tensor,
        output_positions: Tensor,
        perturbation_output_index: Tensor,
        *,
        cell_input_indices: Tensor | None = None,
        gene_features: Tensor | None = None,
        prepared_graph: PreparedMultiGraph | None = None,
        gene_encodings: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Predict controls, single targets or two distinct targets.

        ``control_expression`` and the returned expression use the expanded
        training-output order. ``cell_input_indices`` selects the primary HVGs
        for the basal encoder and is required whenever the training-output
        space is larger than the readout space. ``perturbation_output_index``
        has shape [B, 2], local to expanded output space; -1 denotes a
        missing output or padding. Graph indices also use -1 padding.
        """
        if gene_encodings is None:
            if gene_features is None or prepared_graph is None:
                raise ValueError(
                    "provide gene_encodings or gene_features plus prepared_graph"
                )
            gene_encodings = self.encode_genes(gene_features, prepared_graph)
        batch_size, num_outputs = control_expression.shape
        if num_outputs != self.config.effective_num_output_genes:
            raise ValueError(
                "control_expression has the wrong training-output dimension"
            )
        target = perturbation_index.to(
            device=control_expression.device, dtype=torch.long
        )
        if target.shape != (batch_size, 2):
            raise ValueError("perturbation_index must have shape [B, 2]")
        if torch.any(target < -1) or torch.any(target >= len(gene_encodings["source"])):
            raise ValueError("perturbation_index contains an invalid graph index")
        mask = perturbation_mask.to(
            device=control_expression.device, dtype=control_expression.dtype
        )
        if mask.shape != (batch_size,) or torch.any((mask != 0) & (mask != 1)):
            raise ValueError("perturbation_mask must be binary with shape [B]")
        valid = target >= 0
        if torch.any(valid.any(1) != mask.bool()):
            raise ValueError("target indices and perturbation_mask disagree")
        if torch.any(valid.all(1) & (target[:, 0] == target[:, 1])):
            raise ValueError("duplicate targets must be collapsed to a singleton")
        # Sum valid source embeddings before the shared intervention MLP.
        individual_sources = gene_encodings["source"][target.clamp_min(0)]
        individual_sources = individual_sources * valid[..., None].to(
            individual_sources.dtype
        )
        source = individual_sources.sum(dim=1)
        if cell_input_indices is None:
            if self.config.effective_num_output_genes != self.config.num_readout_genes:
                raise ValueError(
                    "cell_input_indices is required when the training-output "
                    "space differs from the readout space"
                )
            cell_input_indices = torch.arange(
                self.config.num_readout_genes,
                device=control_expression.device,
                dtype=torch.long,
            )
        else:
            cell_input_indices = cell_input_indices.to(
                device=control_expression.device, dtype=torch.long
            )
        if cell_input_indices.shape != (self.config.num_readout_genes,):
            raise ValueError("cell_input_indices must select num_readout_genes columns")
        if (
            torch.any(cell_input_indices < 0)
            or torch.any(cell_input_indices >= num_outputs)
            or torch.unique(cell_input_indices).numel() != len(cell_input_indices)
        ):
            raise ValueError(
                "cell_input_indices contains invalid or duplicate output indices"
            )
        basal = self.basal_encoder(control_expression[:, cell_input_indices])
        perturbed, beta = self.intervention(basal, source, mask)
        raw_direct_effect = self.direct_effect_head(
            torch.cat(
                (basal[:, None, :].expand_as(individual_sources), individual_sources),
                dim=-1,
            )
        ).squeeze(-1)
        if self.config.direct_effect_direction == "knockdown":
            direct_effect = -F.softplus(raw_direct_effect)
        elif self.config.direct_effect_direction == "activation":
            direct_effect = F.softplus(raw_direct_effect)
        else:
            direct_effect = raw_direct_effect
        direct_effect = direct_effect * valid.to(direct_effect.dtype)
        output_positions = output_positions.to(device=basal.device, dtype=torch.long)
        if output_positions.shape != (num_outputs,):
            raise ValueError("output_positions must have shape [num_output_genes]")
        destination = gene_encodings["destination"][output_positions]
        target_output = perturbation_output_index.to(
            device=basal.device, dtype=torch.long
        )
        if target_output.shape != target.shape:
            raise ValueError("perturbation_output_index must have shape [B, 2]")
        if torch.any(target_output < -1) or torch.any(target_output >= num_outputs):
            raise ValueError(
                "perturbation_output_index contains an invalid output column"
            )
        direct_delta = torch.zeros(
            batch_size, num_outputs, device=basal.device, dtype=basal.dtype
        )
        if torch.any((~valid) & (target_output >= 0)):
            raise ValueError("padded targets must have output index -1")
        has_target_output = (target_output >= 0) & valid
        if torch.any(has_target_output):
            rows, slots = torch.nonzero(has_target_output, as_tuple=True)
            if torch.any(
                output_positions[target_output[rows, slots]] != target[rows, slots]
            ):
                raise ValueError("target graph indices and output indices disagree")
            direct_delta[rows, target_output[rows, slots]] = direct_effect[
                rows, slots
            ].to(direct_delta.dtype)
        decoded = self.readout(perturbed, destination, library_size, direct_delta)
        prediction = decoded["predicted_expression"]
        return {
            **decoded,
            "delta_z": prediction - control_expression,
            "basal_state": basal,
            "perturbed_state": perturbed,
            "latent_shift": perturbed - basal,
            "beta": beta,
            "source_embedding": source,
            "individual_source_embeddings": individual_sources,
            "target_mask": valid,
            "direct_effect": direct_effect,
        }


class FusePertLoss(_SingleFusePertLoss):
    """Response losses with equal per-cell weighting of target terms."""

    def _target_loss(
        self,
        predicted_expression,
        observed_expression,
        perturbation_readout_index,
        perturbed,
    ):
        cfg = self.config
        indices = perturbation_readout_index.to(predicted_expression.device, torch.long)
        if indices.shape != (len(predicted_expression), 2):
            raise ValueError("target loss requires indices with shape [B, 2]")
        if torch.any(indices < -1) or torch.any(
            indices >= predicted_expression.shape[1]
        ):
            raise ValueError("invalid target loss output index")
        valid_target = (indices >= 0) & (perturbed[:, None] > 0)
        safe_indices = indices.clamp_min(0)
        # Measured non-HVG perturbations have a valid output-local index in the
        # extended workflow. Only targets outside O use -1 and skip this term.
        target_errors = F.smooth_l1_loss(
            predicted_expression.gather(1, safe_indices),
            observed_expression.gather(1, safe_indices),
            reduction="none",
            beta=cfg.huber_delta,
        )
        # Average targets within each cell first: pairs do not get twice the weight.
        target_per_cell = (target_errors * valid_target).sum(1) / valid_target.sum(
            1
        ).clamp_min(1)
        return _masked_mean(target_per_cell, valid_target.any(1))
