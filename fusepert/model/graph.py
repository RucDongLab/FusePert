"""Exphormer-MG: sparse multi-graph attention with exact source attribution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
from torch import Tensor, nn


EXPHORMER_MG_ID = "exphormer_mg_exact_source_scn_v1"


def edge_index_to_adjacency(
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    *,
    add_self_loops: bool = False,
    make_undirected: bool = True,
    binary: bool = True,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build a validated sparse adjacency tensor from a PyG-style edge list."""
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    edge_index = edge_index.long()
    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= num_nodes):
        raise ValueError("edge_index contains an invalid node")
    values = torch.ones(edge_index.shape[1], device=edge_index.device, dtype=dtype)
    if edge_weight is not None:
        values = edge_weight.to(device=edge_index.device, dtype=dtype)
        if values.shape != (edge_index.shape[1],):
            raise ValueError("edge_weight must have shape [E]")
        if not torch.isfinite(values).all() or torch.any(values < 0):
            raise ValueError("edge weights must be finite and non-negative")
    keep = values > 0
    edge_index, values = edge_index[:, keep], values[keep]
    if make_undirected:
        edge_index = torch.cat((edge_index, edge_index.flip(0)), dim=1)
        values = torch.cat((values, values))
    if add_self_loops:
        nodes = torch.arange(num_nodes, device=edge_index.device)
        edge_index = torch.cat((edge_index, torch.stack((nodes, nodes))), dim=1)
        values = torch.cat(
            (values, torch.ones(num_nodes, device=values.device, dtype=dtype))
        )
    adjacency = torch.sparse_coo_tensor(
        edge_index,
        values,
        (num_nodes, num_nodes),
        device=edge_index.device,
        dtype=dtype,
        check_invariants=False,
    ).coalesce()
    if binary:
        adjacency = torch.sparse_coo_tensor(
            adjacency.indices(),
            torch.ones_like(adjacency.values()),
            adjacency.shape,
            device=adjacency.device,
            dtype=dtype,
            check_invariants=False,
        ).coalesce()
    return adjacency


def _canonical_pairs(graph_views: Sequence[Tensor]) -> Tensor:
    """Return the sorted undirected union of all non-self edges."""
    num_nodes = graph_views[0].shape[0]
    indices = torch.cat(
        [view.to_sparse_coo().coalesce().indices() for view in graph_views], dim=1
    )
    low, high = (
        torch.minimum(indices[0], indices[1]),
        torch.maximum(indices[0], indices[1]),
    )
    keep = low != high
    pair_id = torch.unique(low[keep] * num_nodes + high[keep], sorted=True)
    return torch.stack(
        (pair_id.div(num_nodes, rounding_mode="floor"), pair_id.remainder(num_nodes))
    )


def _support(view: Tensor, pairs: Tensor) -> Tensor:
    """Return a binary indicator showing which canonical pairs occur in a view."""
    view = view.to_sparse_coo().coalesce()
    num_nodes = view.shape[0]
    keys = view.indices()[0] * num_nodes + view.indices()[1]
    query = pairs[0] * num_nodes + pairs[1]
    if not keys.numel():
        return torch.zeros_like(query, dtype=torch.float32)
    keys = torch.sort(keys).values
    positions = torch.searchsorted(keys, query)
    safe = positions.clamp_max(keys.numel() - 1)
    return ((positions < keys.numel()) & (keys[safe] == query)).float()


def _binary_support_view(view: Tensor) -> Tensor:
    """Discard edge magnitudes and retain only finite positive support."""
    coalesced = view.to_sparse_coo().coalesce()
    values = coalesced.values()
    if not torch.isfinite(values).all() or torch.any(values < 0):
        raise ValueError("graph views must contain finite non-negative values")
    keep = values > 0
    return torch.sparse_coo_tensor(
        coalesced.indices()[:, keep],
        torch.ones(
            int(keep.sum().item()), device=coalesced.device, dtype=torch.float32
        ),
        coalesced.shape,
        device=coalesced.device,
        dtype=torch.float32,
        check_invariants=False,
    ).coalesce()


@dataclass(frozen=True)
class PreparedMultiGraph:
    """Directed union graph plus the raw multi-hot source vector for each edge."""

    edge_index: Tensor
    raw_provenance: Tensor
    source_names: tuple[str, ...]

    @property
    def provenance_names(self) -> tuple[str, ...]:
        return (*self.source_names, "self_loop")

    def to(self, device: torch.device | str) -> "PreparedMultiGraph":
        return PreparedMultiGraph(
            self.edge_index.to(device),
            self.raw_provenance.to(device),
            self.source_names,
        )


def prepare_multigraph(
    graph_views: Sequence[Tensor], source_names: Sequence[str]
) -> PreparedMultiGraph:
    """Fuse binary graph supports without destroying their source identities.

    Any input edge magnitudes are deliberately discarded. A positive entry
    means that the corresponding source graph contains the edge; zero means
    absence. This keeps every graph view binary before source fusion.
    """
    if not graph_views or len(graph_views) != len(source_names):
        raise ValueError("graph views and source names must be non-empty and aligned")
    if len(set(source_names)) != len(source_names):
        raise ValueError("graph source names must be unique")
    shape, device = graph_views[0].shape, graph_views[0].device
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("graph views must be square")
    if any(view.shape != shape or view.device != device for view in graph_views):
        raise ValueError("all graph views must share shape and device")
    graph_views = tuple(_binary_support_view(view) for view in graph_views)
    # First build one undirected union; provenance retains every active view.
    pairs = _canonical_pairs(graph_views)
    support = torch.stack([_support(view, pairs) for view in graph_views], dim=1)
    # Attention expects both directions. Self-loops receive their own exclusive
    # provenance dimension so they remain distinguishable from biological edges.
    directed = torch.cat((pairs, pairs.flip(0)), dim=1)
    directed_support = torch.cat((support, support), dim=0)
    nodes = torch.arange(shape[0], device=device)
    loops = torch.stack((nodes, nodes))
    raw = torch.cat(
        (
            torch.cat(
                (directed_support, torch.zeros(directed.shape[1], 1, device=device)),
                dim=1,
            ),
            torch.cat(
                (
                    torch.zeros(shape[0], len(graph_views), device=device),
                    torch.ones(shape[0], 1, device=device),
                ),
                dim=1,
            ),
        )
    )
    return PreparedMultiGraph(
        torch.cat((directed, loops), dim=1), raw, tuple(source_names)
    )


def normalize_provenance(raw_provenance: Tensor) -> Tensor:
    """Apply Exphormer-MG's fixed 1/sqrt(active source count) normalization."""
    count = raw_provenance.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return raw_provenance / count.sqrt()


def segment_softmax(scores: Tensor, source: Tensor, num_nodes: int) -> Tensor:
    """Softmax over outgoing/receiving-neighborhood edges for each source node.

    In this module ``source`` is the query/aggregation node and ``target`` is
    the neighbor supplying K and V, matching the message update in ``forward``.
    """
    maximum = scores.new_full((num_nodes, scores.shape[1]), -torch.inf)
    maximum.scatter_reduce_(
        0, source[:, None].expand_as(scores), scores, reduce="amax", include_self=True
    )
    weights = torch.exp(scores - maximum[source])
    denominator = scores.new_zeros((num_nodes, scores.shape[1]))
    denominator.index_add_(0, source, weights)
    return weights / denominator[source].clamp_min(1e-12)


@dataclass(frozen=True)
class AttentionDiagnostics:
    logits: Tensor
    baseline_logits: Tensor
    source_logits: Tensor
    attention: Tensor
    reconstruction_error: Tensor


class ExphormerMGAttention(nn.Module):
    """Head-wise elementwise Q*K*E attention with linear source provenance.

    Because edge projection and edge bias are linear in normalized provenance,
    each pre-softmax logit is exactly ``baseline + sum(source components)``.
    """

    def __init__(
        self, dim: int, heads: int, provenance_dim: int, dropout: float
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.head_dim = heads, dim // heads
        self.provenance_dim = provenance_dim
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.edge_projection = nn.Linear(provenance_dim, dim, bias=True)
        self.edge_bias = nn.Linear(provenance_dim, heads, bias=True)
        self.out_projection = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)

    def project_qk(self, nodes: Tensor) -> tuple[Tensor, Tensor]:
        shape = (nodes.shape[0], self.heads, self.head_dim)
        return self.q(nodes).view(shape), self.k(nodes).view(shape)

    def components_from_qk(
        self,
        q: Tensor,
        k: Tensor,
        edge_index: Tensor,
        raw_provenance: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return ``[baseline, per-source terms]`` and directly evaluated logits."""
        source, target = edge_index
        normalized = normalize_provenance(raw_provenance)
        qk = q[source] * k[target]
        scale = self.head_dim**-0.5
        weights = self.edge_projection.weight.view(
            self.heads, self.head_dim, self.provenance_dim
        )
        # Each coefficient is the exact marginal logit term for one structural
        # source before multiplication by that edge's normalized multi-hot value.
        coefficients = torch.einsum("ehd,hdp->ehp", qk, weights) * scale
        coefficients = coefficients + self.edge_bias.weight[None]
        source_terms = normalized[:, None, :] * coefficients
        baseline_edge = self.edge_projection.bias.view(self.heads, self.head_dim)
        baseline = (qk * baseline_edge[None]).sum(-1) * scale + self.edge_bias.bias[
            None
        ]
        # Evaluate the ordinary forward formula independently. Export/tests
        # compare this value with the component sum to guard exactness.
        direct_edge = self.edge_projection(normalized).view(
            -1, self.heads, self.head_dim
        )
        direct = (qk * direct_edge).sum(-1) * scale + self.edge_bias(normalized)
        return torch.cat((baseline[..., None], source_terms), dim=-1), direct

    def forward(
        self,
        nodes: Tensor,
        graph: PreparedMultiGraph,
        *,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, AttentionDiagnostics]:
        source, target = graph.edge_index
        q, k = self.project_qk(nodes)
        if return_diagnostics:
            components, logits = self.components_from_qk(
                q, k, graph.edge_index, graph.raw_provenance
            )
        else:
            normalized = normalize_provenance(graph.raw_provenance)
            qk = q[source] * k[target]
            edge = self.edge_projection(normalized).view(-1, self.heads, self.head_dim)
            logits = (qk * edge).sum(-1) * self.head_dim**-0.5 + self.edge_bias(
                normalized
            )
        values = self.v(nodes).view(nodes.shape[0], self.heads, self.head_dim)
        # Max/exp/sum reductions are more sensitive than the surrounding
        # Tensor Core projections.  Keep the neighborhood softmax in FP32,
        # then cast its coefficients back to the value dtype for message
        # multiplication and aggregation.
        attention = segment_softmax(logits.float(), source, nodes.shape[0])
        message_attention = self.attention_dropout(attention).to(values.dtype)
        messages = message_attention[..., None] * values[target]
        # Autocast may keep the residual node stream in FP32 while producing
        # BF16/FP16 projected values.  Accumulate in the message dtype so
        # index_add receives matching tensors and retains the bandwidth benefit.
        aggregated = messages.new_zeros(nodes.shape[0], self.heads, self.head_dim)
        aggregated.index_add_(0, source, messages)
        output = self.out_projection(aggregated.reshape(nodes.shape[0], -1))
        if not return_diagnostics:
            return output
        reconstructed = components.sum(-1)
        return output, AttentionDiagnostics(
            logits=logits,
            baseline_logits=components[..., 0],
            source_logits=components[..., 1:],
            attention=attention,
            reconstruction_error=(logits - reconstructed).abs().amax(),
        )


class ExphormerMGBlock(nn.Module):
    """Pre-norm attention residual followed by a pre-norm GELU FFN residual."""

    def __init__(
        self,
        dim: int,
        heads: int,
        provenance_dim: int,
        dropout: float,
        ffn_multiplier: int,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = ExphormerMGAttention(dim, heads, provenance_dim, dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        hidden = dim * ffn_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        nodes: Tensor,
        graph: PreparedMultiGraph,
        *,
        return_diagnostics: bool = False,
    ):
        result = self.attention(
            self.attention_norm(nodes), graph, return_diagnostics=return_diagnostics
        )
        if return_diagnostics:
            attention_output, diagnostics = result
        else:
            attention_output, diagnostics = result, None
        nodes = nodes + self.residual_dropout(attention_output)
        nodes = nodes + self.ffn(self.ffn_norm(nodes))
        return (nodes, diagnostics) if return_diagnostics else nodes


@dataclass(frozen=True)
class LayerAttributionState:
    layer: int
    block: ExphormerMGBlock
    normalized_nodes: Tensor
    q: Tensor
    k: Tensor


class ExphormerMGEncoder(nn.Module):
    """Stack Exphormer-MG blocks over a fixed prepared multi-graph."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        num_views: int,
        layers: int,
        heads: int,
        dropout: float,
        *,
        num_nodes: int = 0,
        use_missing_gene_embedding: bool = False,
        ffn_multiplier: int = 4,
        use_input_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.input_norm = (
            nn.LayerNorm(feature_dim) if use_input_layernorm else nn.Identity()
        )
        self.input_projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.GELU()
        )
        self.input_dropout = nn.Dropout(dropout)
        self.missing_gene_embedding = (
            nn.Embedding(num_nodes, hidden_dim) if use_missing_gene_embedding else None
        )
        if self.missing_gene_embedding is not None:
            nn.init.zeros_(self.missing_gene_embedding.weight)
        self.blocks = nn.ModuleList(
            [
                ExphormerMGBlock(
                    hidden_dim, heads, num_views + 1, dropout, ffn_multiplier
                )
                for _ in range(layers)
            ]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def prepare_graph(
        self, graph_views: Sequence[Tensor], source_names: Sequence[str]
    ) -> PreparedMultiGraph:
        if len(graph_views) != self.num_views:
            raise ValueError("unexpected number of graph views")
        return prepare_multigraph(graph_views, source_names)

    def initial_nodes(self, features: Tensor) -> Tensor:
        """Choose projected features or missing-gene IDs, then apply common dropout.

        Missing feature rows are the exact all-zero fallbacks produced by preprocessing.
        When enabled, their trainable hidden-dimensional embedding replaces the output
        of the shared feature MLP. Both branches then follow the same dropout and
        Transformer path.
        """
        nodes = self.input_projection(self.input_norm(features))
        if self.missing_gene_embedding is not None:
            if len(features) != self.missing_gene_embedding.num_embeddings:
                raise ValueError(
                    "gene feature rows do not match configured num_graph_genes"
                )
            missing = features.eq(0).all(dim=1)
            nodes = torch.where(
                missing[:, None], self.missing_gene_embedding.weight, nodes
            )
        return self.input_dropout(nodes)

    def attribution_states(
        self, features: Tensor, graph: PreparedMultiGraph
    ) -> Iterator[LayerAttributionState]:
        """Yield each layer's exact Q/K state, then advance the real model path."""
        nodes = self.initial_nodes(features)
        for index, block in enumerate(self.blocks, start=1):
            normalized = block.attention_norm(nodes)
            q, k = block.attention.project_qk(normalized)
            yield LayerAttributionState(index, block, normalized, q, k)
            nodes = block(nodes, graph)

    def forward(
        self,
        features: Tensor,
        graph: PreparedMultiGraph,
        *,
        return_diagnostics: bool = False,
    ):
        nodes = self.initial_nodes(features)
        diagnostics: list[AttentionDiagnostics] = []
        for block in self.blocks:
            result = block(nodes, graph, return_diagnostics=return_diagnostics)
            if return_diagnostics:
                nodes, layer_diagnostics = result
                diagnostics.append(layer_diagnostics)
            else:
                nodes = result
        nodes = self.output_norm(nodes)
        return (nodes, tuple(diagnostics)) if return_diagnostics else nodes
