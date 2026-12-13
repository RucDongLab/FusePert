"""Post-training export of FusePert attention and source-decomposable NRAM.

This module is deliberately downstream of the trained model.  It consumes the
diagnostics already exposed by ``trace_graph_attention`` and never changes the
forward path, checkpoint schema, parameters, or predictions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anndata as ad
import numpy as np
import pandas as pd

from . import pp

if TYPE_CHECKING:
    from .tl import ModelBundle


EXPORT_SCHEMA_VERSION = "fusepert-source-network-v1"


@dataclass(frozen=True)
class NetworkExportConfig:
    """Control the size and detail of a post-training network export."""

    include_layer_head: bool = True

    def validate(self) -> None:
        if not isinstance(self.include_layer_head, bool):
            raise ValueError("include_layer_head must be boolean")


@dataclass(frozen=True)
class _PairIndex:
    inverse: np.ndarray
    counts: np.ndarray
    source_index: np.ndarray
    target_index: np.ndarray
    structural: np.ndarray
    nram_valid: np.ndarray

    @property
    def num_pairs(self) -> int:
        return len(self.source_index)


def _graph_symbols(adata: ad.AnnData) -> np.ndarray:
    pp.validate_anndata(adata)
    symbols = np.asarray(
        adata.uns[pp.UNS_KEY]["gene_space"]["graph_gene_symbols"], dtype=str
    )
    if symbols.shape != (adata.n_vars,) or len(np.unique(symbols)) != len(symbols):
        raise ValueError("graph gene symbols must align one-to-one with adata.var")
    return symbols


def _pair_index(
    edge_index: np.ndarray,
    structural_directed: np.ndarray,
    num_genes: int,
) -> _PairIndex:
    receiver, neighbor = edge_index
    low, high = np.minimum(receiver, neighbor), np.maximum(receiver, neighbor)
    pair_key = low.astype(np.int64) * np.int64(num_genes) + high
    _, first, inverse, counts = np.unique(
        pair_key, return_index=True, return_inverse=True, return_counts=True
    )
    structural = np.zeros((len(first), structural_directed.shape[1]), dtype=np.uint8)
    for column in range(structural.shape[1]):
        np.maximum.at(structural[:, column], inverse, structural_directed[:, column])
    degree = np.bincount(receiver, minlength=num_genes)
    directed_valid = degree[receiver] > 1
    valid_count = np.bincount(
        inverse, weights=directed_valid.astype(np.int8), minlength=len(first)
    )
    return _PairIndex(
        inverse=inverse.astype(np.int64, copy=False),
        counts=counts.astype(np.float32, copy=False),
        source_index=low[first].astype(np.int64, copy=False),
        target_index=high[first].astype(np.int64, copy=False),
        structural=structural,
        nram_valid=valid_count == counts,
    )


def _symmetrize(values: np.ndarray, pairs: _PairIndex) -> np.ndarray:
    source = np.asarray(values, dtype=np.float32)
    if source.ndim == 1:
        source = source[:, None]
    result = np.zeros((pairs.num_pairs, source.shape[1]), dtype=np.float32)
    np.add.at(result, pairs.inverse, source)
    result /= pairs.counts[:, None]
    return result


def _nram_components(
    components: np.ndarray,
    receiver: np.ndarray,
    num_genes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return directed NRAM and a validity mask.

    ``components`` has shape ``[directed edges, heads, baseline + sources]``.
    Every source is centered over the same union-graph neighborhood.  Missing
    source support is represented by an exact zero contribution.
    """
    degree = np.bincount(receiver, minlength=num_genes)
    group_sum = np.zeros(
        (num_genes, components.shape[1], components.shape[2]), dtype=np.float32
    )
    np.add.at(group_sum, receiver, components)
    competitors = degree[receiver] - 1
    valid = competitors > 0
    denominator = np.maximum(competitors, 1).astype(np.float32)[:, None, None]
    competitor_mean = (group_sum[receiver] - components) / denominator
    nram = components - competitor_mean
    nram[~valid] = 0.0
    return nram, valid


def _base_edges(
    pairs: _PairIndex,
    provenance_keys: tuple[str, ...],
) -> pd.DataFrame:
    frame: dict[str, Any] = {
        "edge_id": np.arange(pairs.num_pairs, dtype=np.int64),
        "source_index": pairs.source_index,
        "target_index": pairs.target_index,
        "is_self_loop": pairs.source_index == pairs.target_index,
        "nram_valid": pairs.nram_valid,
    }
    for column, name in enumerate(provenance_keys):
        frame[f"structural__{name}"] = pairs.structural[:, column].astype(bool)
    return pd.DataFrame(frame)


def _score_frame(
    edge_ids: np.ndarray,
    attention: np.ndarray,
    logits: np.ndarray,
    nram: np.ndarray,
    component_names: tuple[str, ...],
) -> pd.DataFrame:
    frame: dict[str, Any] = {
        "edge_id": edge_ids,
        "attention": attention[:, 0].astype(np.float32),
        "logit_total": logits.sum(axis=1, dtype=np.float32),
        "nram_total": nram.sum(axis=1, dtype=np.float32),
    }
    for column, name in enumerate(component_names):
        frame[f"logit__{name}"] = logits[:, column].astype(np.float32)
        frame[f"nram__{name}"] = nram[:, column].astype(np.float32)
    return pd.DataFrame(frame)


def _node_frame(
    adata: ad.AnnData,
    symbols: np.ndarray,
    edges: pd.DataFrame,
) -> pd.DataFrame:
    nonloop = edges.loc[~edges["is_self_loop"]]
    source = nonloop["source_index"].to_numpy(np.int64)
    target = nonloop["target_index"].to_numpy(np.int64)
    degree = np.bincount(np.concatenate((source, target)), minlength=len(symbols))
    weighted_degree = np.zeros(len(symbols), dtype=np.float64)
    weight = np.abs(nonloop["nram_total"].to_numpy(np.float64))
    np.add.at(weighted_degree, source, weight)
    np.add.at(weighted_degree, target, weight)

    def flag(column: str) -> np.ndarray:
        if column not in adata.var:
            return np.zeros(len(symbols), dtype=bool)
        return adata.var[column].fillna(False).to_numpy(bool)

    return pd.DataFrame(
        {
            "gene_index": np.arange(len(symbols), dtype=np.int64),
            "gene_symbol": symbols,
            "degree": degree.astype(np.int64),
            "weighted_degree": weighted_degree.astype(np.float32),
            "is_expression_readout": flag("fusepert_expression_readout"),
            "is_perturbation_target": flag("fusepert_perturbation_gene"),
            "is_training_output": flag("fusepert_training_output"),
        }
    )


def export_network(
    adata: ad.AnnData,
    bundle: "ModelBundle",
    output_dir: str | Path,
    *,
    checkpoint_label: str = "model",
    checkpoint_epoch: int | None = None,
    config: NetworkExportConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export post-softmax attention and exact source-decomposable NRAM.

    The exported consensus averages the two directions and then all layers and
    heads.  Layer/head tables use the same undirected pair representation.  The
    total attention is the model's real pre-dropout softmax coefficient; source
    decomposition is intentionally provided only for logits and NRAM.
    """
    selected = config or NetworkExportConfig()
    selected.validate()
    symbols = _graph_symbols(adata)
    if bundle.gene_features.shape[0] != len(symbols):
        raise ValueError("ModelBundle and AnnData graph vocabularies do not align")
    provenance_keys = (*tuple(bundle.graph_keys), "self_loop")
    if len(provenance_keys) != bundle.graph.raw_provenance.shape[1]:
        raise ValueError("graph keys do not align with provenance columns")
    if len(set(provenance_keys)) != len(provenance_keys):
        raise ValueError("provenance keys must be unique")
    state = adata.uns[pp.UNS_KEY]["graphs"]
    display_names = [str(state[key]["source_name"]) for key in bundle.graph_keys]
    display_names.append("self-loop")

    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise FileExistsError(f"network export already exists: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    detail_dir = destination / "layer_head"
    if selected.include_layer_head:
        detail_dir.mkdir(parents=True, exist_ok=True)

    bundle.model.eval()
    _, diagnostics = bundle.model.trace_graph_attention(
        bundle.gene_features, bundle.graph
    )
    if not diagnostics:
        raise ValueError("the model has no graph-attention layers")
    edge_index = bundle.graph.edge_index.detach().cpu().numpy().astype(np.int64)
    receiver = edge_index[0]
    structural_directed = (
        bundle.graph.raw_provenance.detach().cpu().numpy() > 0
    ).astype(np.uint8)
    pairs = _pair_index(edge_index, structural_directed, len(symbols))
    base_edges = _base_edges(pairs, provenance_keys)
    edge_ids = base_edges["edge_id"].to_numpy(np.int64)
    component_names = ("baseline", *provenance_keys)
    consensus_attention = np.zeros((len(receiver), 1), dtype=np.float64)
    consensus_logits = np.zeros((len(receiver), len(component_names)), dtype=np.float64)
    consensus_nram = np.zeros_like(consensus_logits)
    layer_head_files: list[dict[str, Any]] = []
    maximum_nram_error = 0.0
    maximum_logit_error = 0.0

    for layer_index, diagnostic in enumerate(diagnostics, start=1):
        attention = diagnostic.attention.detach().float().cpu().numpy()
        baseline = diagnostic.baseline_logits.detach().float().cpu().numpy()
        sources = diagnostic.source_logits.detach().float().cpu().numpy()
        logits = diagnostic.logits.detach().float().cpu().numpy()
        components = np.concatenate((baseline[..., None], sources), axis=2)
        reconstructed = components.sum(axis=2)
        maximum_logit_error = max(
            maximum_logit_error, float(np.max(np.abs(logits - reconstructed)))
        )
        nram, directed_valid = _nram_components(components, receiver, len(symbols))
        total_nram_direct = _nram_components(logits[..., None], receiver, len(symbols))[
            0
        ][..., 0]
        maximum_nram_error = max(
            maximum_nram_error,
            float(np.max(np.abs(nram.sum(axis=2) - total_nram_direct))),
        )
        if not np.array_equal(
            directed_valid, np.bincount(receiver, minlength=len(symbols))[receiver] > 1
        ):
            raise RuntimeError("NRAM validity calculation is inconsistent")
        consensus_attention += attention.mean(axis=1, keepdims=True)
        consensus_logits += components.mean(axis=1)
        consensus_nram += nram.mean(axis=1)
        if selected.include_layer_head:
            for head_index in range(attention.shape[1]):
                detail = _score_frame(
                    edge_ids,
                    _symmetrize(attention[:, head_index], pairs),
                    _symmetrize(components[:, head_index], pairs),
                    _symmetrize(nram[:, head_index], pairs),
                    component_names,
                )
                filename = f"layer_{layer_index:02d}_head_{head_index + 1:02d}.parquet"
                detail.to_parquet(detail_dir / filename, index=False)
                layer_head_files.append(
                    {
                        "layer": layer_index,
                        "head": head_index + 1,
                        "file": f"layer_head/{filename}",
                    }
                )

    divisor = float(len(diagnostics))
    consensus = _score_frame(
        edge_ids,
        _symmetrize((consensus_attention / divisor).astype(np.float32), pairs),
        _symmetrize((consensus_logits / divisor).astype(np.float32), pairs),
        _symmetrize((consensus_nram / divisor).astype(np.float32), pairs),
        component_names,
    )
    edges = base_edges.merge(consensus, on="edge_id", validate="one_to_one")
    edges["abs_nram_total"] = edges["nram_total"].abs()
    edges.to_parquet(destination / "edges.parquet", index=False)
    nodes = _node_frame(adata, symbols, edges)
    nodes.to_parquet(destination / "nodes.parquet", index=False)

    logit_columns = [f"logit__{name}" for name in component_names]
    nram_columns = [f"nram__{name}" for name in component_names]
    consensus_logit_error = (
        float(
            np.max(
                np.abs(
                    edges["logit_total"].to_numpy(np.float64)
                    - edges[logit_columns].sum(axis=1).to_numpy(np.float64)
                )
            )
        )
        if len(edges)
        else 0.0
    )
    consensus_nram_error = (
        float(
            np.max(
                np.abs(
                    edges["nram_total"].to_numpy(np.float64)
                    - edges[nram_columns].sum(axis=1).to_numpy(np.float64)
                )
            )
        )
        if len(edges)
        else 0.0
    )
    metadata = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "checkpoint": {"label": str(checkpoint_label), "epoch": checkpoint_epoch},
        "architecture_id": bundle.model.architecture_id,
        "graph_encoder_id": bundle.model.graph_encoder_id,
        "feature_key": bundle.feature_key,
        "graph_keys": list(bundle.graph_keys),
        "provenance_keys": list(provenance_keys),
        "provenance_display_names": dict(zip(provenance_keys, display_names)),
        "component_names": list(component_names),
        "num_genes": int(len(symbols)),
        "num_directed_edges": int(len(receiver)),
        "num_exported_pairs": int(len(edges)),
        "num_layers": int(len(diagnostics)),
        "num_heads": int(diagnostics[0].attention.shape[1]),
        "direction_policy": "average the two message-passing directions; retain self-loop once",
        "consensus_policy": "direction mean followed by arithmetic mean over layers and heads",
        "attention_definition": "pre-dropout post-softmax message coefficient",
        "logit_definition": "pre-softmax QKE attention logit",
        "nram_definition": (
            "directed component logit minus the arithmetic mean of the same component "
            "over all other union-neighborhood edges"
        ),
        "source_attribution_scope": (
            "exact additive decomposition of normalized-provenance logits and NRAM; "
            "post-softmax attention is not decomposed by source"
        ),
        "export_config": asdict(selected),
        "layer_head_files": layer_head_files,
        "numerical_checks": {
            "maximum_layer_logit_reconstruction_error": maximum_logit_error,
            "maximum_layer_nram_reconstruction_error": maximum_nram_error,
            "maximum_consensus_logit_reconstruction_error": consensus_logit_error,
            "maximum_consensus_nram_reconstruction_error": consensus_nram_error,
        },
    }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


__all__ = ["EXPORT_SCHEMA_VERSION", "NetworkExportConfig", "export_network"]
