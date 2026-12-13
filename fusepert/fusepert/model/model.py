"""Additive perturbation-response model with a multi-prior graph encoder."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import ModelConfig
from .graph import (
    EXPHORMER_MG_ID,
    AttentionDiagnostics,
    ExphormerMGEncoder,
    PreparedMultiGraph,
)

ARCHITECTURE_ID = "fusepert_exphormer_mg_additive_extended_readout_v1"


class RoleProjection(nn.Module):
    """Map shared graph states into one semantic role without an extra MLP residual."""

    def __init__(self, input_dim: int, output_dim: int, *, use_layernorm: bool) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim) if use_layernorm else nn.Identity()
        if input_dim == output_dim:
            nn.init.eye_(self.linear.weight)
        else:
            nn.init.orthogonal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, values: Tensor) -> Tensor:
        return self.norm(self.linear(values))


class BasalStateEncoder(nn.Module):
    """Encode the same-batch control mean from readout space into cell latent space.

    The input contains exactly ``num_readout_genes`` columns (5000 in the
    release protocol), rather than every node in the graph vocabulary.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_norm = (
            nn.LayerNorm(config.num_readout_genes)
            if config.use_cell_input_layernorm
            else nn.Identity()
        )
        layers: list[nn.Module] = []
        input_dim = config.num_readout_genes
        for _ in range(config.cell_mlp_layers):
            layers.extend(
                (
                    nn.Linear(input_dim, config.cell_hidden_dim),
                    nn.LayerNorm(config.cell_hidden_dim),
                    nn.LeakyReLU(negative_slope=0.01),
                    nn.Dropout(config.cell_dropout),
                )
            )
            input_dim = config.cell_hidden_dim
        self.hidden = nn.Sequential(*layers)
        self.latent = nn.Linear(config.cell_hidden_dim, config.latent_dim)
        self.latent_norm = (
            nn.LayerNorm(config.latent_dim)
            if config.use_cell_latent_layernorm
            else nn.Identity()
        )

    def forward(self, control_expression: Tensor) -> Tensor:
        return self.latent_norm(
            self.latent(self.hidden(self.input_norm(control_expression)))
        )


class AdditiveIntervention(nn.Module):
    """Apply a source-conditioned additive shift with a zero-initialized output."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = config.intervention_hidden_multiplier * config.latent_dim
        layers: list[nn.Module] = []
        input_dim = config.latent_dim
        for _ in range(config.intervention_mlp_layers):
            layers.extend(
                (
                    nn.Linear(input_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                )
            )
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, config.latent_dim))
        self.network = nn.Sequential(*layers)
        final = self.network[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(
        self,
        basal: Tensor,
        source: Tensor,
        perturbation_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        beta = self.network(source)
        mask = perturbation_mask.to(device=basal.device, dtype=basal.dtype)[:, None]
        return basal + mask * beta, beta


class NegativeBinomialReadout(nn.Module):
    """Decode latent cells against all training-output gene destinations.

    ``rate`` is a per-library-count rate. Multiplication by the observed full
    primary-HVG library size produces the NB mean used against raw integer
    counts in the expanded output space;
    ``log1p(target_sum * rate)`` is the corresponding normalized expression.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        inverse_softplus_one = math.log(math.expm1(1.0))
        num_outputs = config.effective_num_output_genes
        self.raw_gene_scale = nn.Parameter(
            torch.full((num_outputs,), inverse_softplus_one)
        )
        self.gene_bias = nn.Parameter(torch.zeros(num_outputs))
        self.raw_dispersion = nn.Parameter(torch.zeros(num_outputs))
        self.target_sum = config.normalization_target_sum
        self.dispersion_floor = config.nb_dispersion_floor

    def forward(
        self,
        cell_state: Tensor,
        destination: Tensor,
        library_size: Tensor,
        direct_delta: Tensor,
    ) -> dict[str, Tensor]:
        # This is the decoder's dominant dense GEMM.  Let an enclosing autocast
        # region run it on Tensor Cores, then immediately enter the FP32 island
        # used for probabilistic calibration and count-scale arithmetic.
        logits = torch.einsum("bd,gd->bg", cell_state, destination) / math.sqrt(
            cell_state.shape[-1]
        )
        # NB exposure can exceed float16's finite range even for ordinary UMI
        # libraries. Keep calibration, exp/log1p, dispersion, and the NB mean
        # in FP32 regardless of the surrounding AMP policy.
        with torch.autocast(device_type=cell_state.device.type, enabled=False):
            logits = logits.float()
            direct_delta = direct_delta.float()
            logits = (
                logits * F.softplus(self.raw_gene_scale)[None]
                + self.gene_bias[None]
                + direct_delta
            )
            rate = torch.exp(logits.clamp(-15.0, 5.0))
            exposure = (
                library_size.to(device=logits.device, dtype=torch.float32)
                .reshape(-1, 1)
                .clamp_min(1.0)
            )
            nb_mean = exposure * rate
            nb_dispersion = F.softplus(self.raw_dispersion) + self.dispersion_floor
            predicted_expression = torch.log1p(self.target_sum * rate)
        return {
            "decoder_logits": logits,
            "nb_rate": rate,
            "nb_mean": nb_mean,
            "nb_dispersion": nb_dispersion,
            "predicted_expression": predicted_expression,
        }


class FusePert(nn.Module):
    """FusePert with graph, cell-input, training-output, and evaluation spaces.

    Exphormer-MG embeds ``HVGs union perturbation targets``. Perturbations are
    looked up in source-role space. The basal encoder still reads the primary
    5000 HVGs, while the decoder reconstructs those HVGs plus measured non-HVG
    perturbation targets.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.exphormer_mg = ExphormerMGEncoder(
            config.gene_feature_dim,
            config.graph_hidden_dim,
            config.num_graph_views,
            config.exphormer_layers,
            config.exphormer_heads,
            config.graph_dropout,
            num_nodes=config.num_graph_genes,
            use_missing_gene_embedding=config.use_missing_gene_embedding,
            ffn_multiplier=config.exphormer_ffn_multiplier,
            use_input_layernorm=config.use_feature_input_layernorm,
        )
        self.source_role = RoleProjection(
            config.graph_hidden_dim,
            config.latent_dim,
            use_layernorm=config.use_role_projection_layernorm,
        )
        self.destination_role = RoleProjection(
            config.graph_hidden_dim,
            config.latent_dim,
            use_layernorm=config.use_role_projection_layernorm,
        )
        self.basal_encoder = BasalStateEncoder(config)
        self.intervention = AdditiveIntervention(config)
        self.direct_effect_head = nn.Sequential(
            nn.Linear(2 * config.latent_dim, config.latent_dim),
            nn.GELU(),
            nn.Linear(config.latent_dim, 1),
        )
        self.readout = NegativeBinomialReadout(config)

    @property
    def architecture_id(self) -> str:
        return ARCHITECTURE_ID

    @property
    def graph_encoder_id(self) -> str:
        return EXPHORMER_MG_ID

    def prepare_graph(
        self, graph_views: Sequence[Tensor], source_names: Sequence[str]
    ) -> PreparedMultiGraph:
        return self.exphormer_mg.prepare_graph(graph_views, source_names)

    def encode_genes(
        self, gene_features: Tensor, graph: PreparedMultiGraph
    ) -> dict[str, Tensor]:
        """Run Exphormer-MG once and derive source/destination role embeddings."""
        shared = self.exphormer_mg(gene_features, graph)
        return {
            "shared": shared,
            "source": self.source_role(shared),
            "destination": self.destination_role(shared),
        }

    @torch.inference_mode()
    def trace_graph_attention(
        self, gene_features: Tensor, graph: PreparedMultiGraph
    ) -> tuple[Tensor, tuple[AttentionDiagnostics, ...]]:
        return self.exphormer_mg(gene_features, graph, return_diagnostics=True)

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
        """Predict one control or single-gene perturbation batch.

        ``control_expression`` and the returned expression use the expanded
        training-output order. ``cell_input_indices`` selects the primary HVGs
        for the basal encoder and is required whenever the training-output
        space is larger than the readout space. ``perturbation_output_index``
        is local to the expanded output space and is -1 only for an unmeasured
        target.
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
        if target.shape != (batch_size,):
            raise ValueError("perturbation_index must have shape [B]")
        mask = perturbation_mask.to(
            device=control_expression.device, dtype=control_expression.dtype
        )
        # Every target exists in graph space, including targets outside the HVGs.
        source = gene_encodings["source"][target]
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
            torch.cat((basal, source), dim=-1)
        ).squeeze(-1)
        if self.config.direct_effect_direction == "knockdown":
            direct_effect = -F.softplus(raw_direct_effect)
        elif self.config.direct_effect_direction == "activation":
            direct_effect = F.softplus(raw_direct_effect)
        else:
            direct_effect = raw_direct_effect
        direct_effect = direct_effect * mask
        output_positions = output_positions.to(device=basal.device, dtype=torch.long)
        if output_positions.shape != (num_outputs,):
            raise ValueError("output_positions must have shape [num_output_genes]")
        destination = gene_encodings["destination"][output_positions]
        target_output = perturbation_output_index.to(
            device=basal.device, dtype=torch.long
        )
        if target_output.shape != (batch_size,):
            raise ValueError("perturbation_output_index must have shape [B]")
        if torch.any(target_output < -1) or torch.any(target_output >= num_outputs):
            raise ValueError(
                "perturbation_output_index contains an invalid output column"
            )
        direct_delta = torch.zeros(
            batch_size, num_outputs, device=basal.device, dtype=basal.dtype
        )
        has_target_output = (target_output >= 0) & (mask > 0)
        if torch.any(has_target_output):
            rows = torch.nonzero(has_target_output, as_tuple=True)[0]
            direct_delta[rows, target_output[rows]] = direct_effect[rows].to(
                direct_delta.dtype
            )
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
            "direct_effect": direct_effect,
        }
