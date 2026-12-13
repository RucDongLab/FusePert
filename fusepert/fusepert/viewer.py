"""Interactive inspection of FusePert prior and learned candidate networks.

The data-preparation functions in this module do not require Dash.  The
optional ``viewer`` dependencies are imported only by :func:`make_app`, so a
normal FusePert installation remains lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from . import pp
from .network_export import NetworkExportConfig

if TYPE_CHECKING:
    from .tl import ModelBundle


SOURCE_COLORS = {
    "string": "#7B2CBF",
    "go": "#2774C8",
    "depmap": "#F28E2B",
    "jump-crispr": "#2CA25F",
    "jump_crispr": "#2CA25F",
    "self_loop": "#9CA3AF",
    "multiple": "#334155",
}


def _source_color(name: str) -> str:
    normalized = name.strip().lower().replace(" ", "_")
    if "string" in normalized:
        return SOURCE_COLORS["string"]
    if normalized == "go" or normalized.startswith("go_"):
        return SOURCE_COLORS["go"]
    if "depmap" in normalized:
        return SOURCE_COLORS["depmap"]
    if "jump" in normalized:
        return SOURCE_COLORS["jump_crispr"]
    if "self" in normalized:
        return SOURCE_COLORS["self_loop"]
    return SOURCE_COLORS["multiple"]


def _graph_symbols(adata: ad.AnnData) -> np.ndarray:
    pp.validate_anndata(adata)
    symbols = np.asarray(
        adata.uns[pp.UNS_KEY]["gene_space"]["graph_gene_symbols"], dtype=str
    )
    if symbols.shape != (adata.n_vars,) or len(np.unique(symbols)) != len(symbols):
        raise ValueError(
            "FusePert graph gene symbols must align one-to-one with adata.var"
        )
    return symbols


def _focus_indices(
    symbols: np.ndarray, genes: Sequence[str] | str | None
) -> np.ndarray:
    if genes is None:
        return np.empty(0, dtype=np.int64)
    requested = [genes] if isinstance(genes, str) else list(genes)
    requested = [str(gene).strip() for gene in requested if str(gene).strip()]
    lookup = {symbol.upper(): index for index, symbol in enumerate(symbols)}
    missing = [gene for gene in requested if gene.upper() not in lookup]
    if missing:
        raise KeyError(f"genes are absent from the FusePert graph space: {missing}")
    return np.asarray([lookup[gene.upper()] for gene in requested], dtype=np.int64)


def _node_table(
    adata: ad.AnnData, symbols: np.ndarray, positions: np.ndarray
) -> pd.DataFrame:
    positions = np.unique(np.asarray(positions, dtype=np.int64))
    var = adata.var.iloc[positions]

    def flag(name: str) -> np.ndarray:
        if name not in var:
            return np.zeros(len(var), dtype=bool)
        return var[name].fillna(False).to_numpy(bool)

    nodes = pd.DataFrame(
        {
            "id": symbols[positions],
            "label": symbols[positions],
            "position": positions,
            "is_hvg": flag("fusepert_highly_variable"),
            "is_perturbation_target": flag("fusepert_perturbation_gene"),
            "is_training_output": flag("fusepert_training_output"),
        }
    )
    nodes["node_class"] = np.select(
        [
            nodes["is_hvg"] & nodes["is_perturbation_target"],
            nodes["is_perturbation_target"],
        ],
        ["hvg target", "target"],
        default="gene",
    )
    nodes.loc[nodes["is_hvg"] & ~nodes["is_perturbation_target"], "node_class"] = "hvg"
    return nodes


@dataclass(frozen=True)
class NetworkView:
    """A small network table ready for plotting or export."""

    nodes: pd.DataFrame
    edges: pd.DataFrame
    metadata: dict[str, Any]

    def cytoscape_elements(self) -> list[dict[str, Any]]:
        """Convert the tables into Dash Cytoscape elements."""
        elements: list[dict[str, Any]] = []
        for row in self.nodes.to_dict("records"):
            data = {key: _json_scalar(value) for key, value in row.items()}
            elements.append({"data": data, "classes": str(row.get("node_class", ""))})
        edge_class = "directed" if self.metadata.get("directed") else "prior"
        for row in self.edges.to_dict("records"):
            data = {key: _json_scalar(value) for key, value in row.items()}
            elements.append({"data": data, "classes": edge_class})
        return elements

    def write(self, directory: str | Path, *, prefix: str = "fusepert_network") -> Path:
        """Write node, edge, and metadata tables for reproducible inspection."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        self.nodes.to_csv(destination / f"{prefix}_nodes.csv", index=False)
        self.edges.to_csv(destination / f"{prefix}_edges.csv", index=False)
        (destination / f"{prefix}_metadata.json").write_text(
            json.dumps(self.metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return destination


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def prior_network(
    adata: ad.AnnData,
    *,
    graph_keys: Sequence[str] | None = None,
    focus_genes: Sequence[str] | str | None = None,
    max_edges: int = 500,
) -> NetworkView:
    """Build a provenance-preserving view of registered biological priors.

    With ``focus_genes``, the result contains incident one-hop edges. Without
    focus genes, high-degree and multi-source edges are preferred. The graph is
    undirected; each biological pair appears once.
    """
    if max_edges <= 0:
        raise ValueError("max_edges must be positive")
    symbols = _graph_symbols(adata)
    keys = tuple(graph_keys or pp.graph_keys(adata))
    if not keys:
        raise ValueError("no graph sources were selected")
    state = adata.uns[pp.UNS_KEY]["graphs"]
    unknown = [key for key in keys if key not in state]
    if unknown:
        raise KeyError(f"graphs are not registered: {unknown}")
    source_names = tuple(str(state[key]["source_name"]) for key in keys)
    matrices = [pp.get_graph(adata, key).tocsr() for key in keys]
    union = matrices[0].copy()
    for matrix in matrices[1:]:
        union = union.maximum(matrix)
    union.eliminate_zeros()
    upper = sparse.triu(union, k=1).tocoo()
    left, right = upper.row.astype(np.int64), upper.col.astype(np.int64)
    support = (
        np.column_stack(
            [np.asarray(matrix[left, right]).reshape(-1) > 0 for matrix in matrices]
        )
        if len(left)
        else np.zeros((0, len(keys)), dtype=bool)
    )
    source_count = support.sum(1)
    degree = np.asarray((union > 0).getnnz(axis=1)).reshape(-1)
    focus = _focus_indices(symbols, focus_genes)
    keep = np.ones(len(left), dtype=bool)
    if len(focus):
        keep = np.isin(left, focus) | np.isin(right, focus)
    candidates = np.flatnonzero(keep)
    if len(candidates) > max_edges:
        rank_score = (
            source_count[candidates].astype(np.float64) * (adata.n_vars + 1)
            + degree[left[candidates]]
            + degree[right[candidates]]
        )
        order = np.argsort(-rank_score, kind="stable")[:max_edges]
        candidates = candidates[order]
    left, right, support = left[candidates], right[candidates], support[candidates]
    records = []
    for edge_id, (i, j, active) in enumerate(zip(left, right, support)):
        active_names = [name for name, present in zip(source_names, active) if present]
        dominant = active_names[0] if len(active_names) == 1 else "multiple"
        record: dict[str, Any] = {
            "id": f"prior:{i}:{j}",
            "source": symbols[i],
            "target": symbols[j],
            "score": int(active.sum()),
            "visual_score": float(active.sum() / len(source_names)),
            "num_sources": int(active.sum()),
            "supported_sources": " | ".join(active_names),
            "dominant_source": dominant,
            "color": _source_color(dominant),
        }
        for name, present in zip(source_names, active):
            record[f"present::{name}"] = bool(present)
        records.append(record)
    edges = pd.DataFrame.from_records(records)
    positions = np.unique(np.concatenate((left, right, focus)))
    return NetworkView(
        nodes=_node_table(adata, symbols, positions),
        edges=edges,
        metadata={
            "kind": "biological_prior_union",
            "directed": False,
            "graph_keys": list(keys),
            "source_names": list(source_names),
            "focus_genes": symbols[focus].tolist(),
            "displayed_nodes": int(len(positions)),
            "displayed_edges": int(len(edges)),
            "maximum_edges": int(max_edges),
        },
    )


def attention_network(
    adata: ad.AnnData,
    bundle: "ModelBundle",
    *,
    layer: int = -1,
    focus_genes: Sequence[str] | str | None = None,
    max_edges: int = 500,
    min_attention: float = 0.0,
    include_self_loops: bool = False,
) -> NetworkView:
    """Summarize learned graph attention as a source-traceable candidate network.

    Attention and pre-softmax logit components are averaged across heads. An
    arrow points from the neighbor supplying K/V to the query node receiving
    the message. This is an attention-derived association network, not causal
    evidence or a learned replacement for the biological prior support.
    """
    if max_edges <= 0:
        raise ValueError("max_edges must be positive")
    if not np.isfinite(min_attention) or min_attention < 0:
        raise ValueError("min_attention must be finite and non-negative")
    symbols = _graph_symbols(adata)
    if bundle.gene_features.shape[0] != len(symbols):
        raise ValueError("ModelBundle and AnnData graph vocabularies do not align")
    if bundle.graph.edge_index.shape[1] != bundle.graph.raw_provenance.shape[0]:
        raise ValueError("ModelBundle edge indices and provenance rows do not align")
    bundle.model.eval()
    _, diagnostics = bundle.model.trace_graph_attention(
        bundle.gene_features, bundle.graph
    )
    if not diagnostics:
        raise ValueError("the model has no graph-attention layers")
    selected = layer if layer >= 0 else len(diagnostics) + layer
    if selected < 0 or selected >= len(diagnostics):
        raise IndexError(f"layer must select one of {len(diagnostics)} layers")
    diagnostic = diagnostics[selected]
    edge_index = bundle.graph.edge_index.detach().cpu().numpy()
    receiver, neighbor = edge_index[0], edge_index[1]
    provenance = bundle.graph.raw_provenance.detach().cpu().numpy() > 0
    attention = diagnostic.attention.detach().float().mean(1).cpu().numpy()
    baseline = diagnostic.baseline_logits.detach().float().mean(1).cpu().numpy()
    contributions = diagnostic.source_logits.detach().float().mean(1).cpu().numpy()
    provenance_names = tuple(bundle.graph.provenance_names)
    keep = attention >= float(min_attention)
    if not include_self_loops:
        keep &= receiver != neighbor
    focus = _focus_indices(symbols, focus_genes)
    if len(focus):
        keep &= np.isin(receiver, focus) | np.isin(neighbor, focus)
    candidates = np.flatnonzero(keep)
    if len(candidates) > max_edges:
        candidates = candidates[
            np.argsort(-attention[candidates], kind="stable")[:max_edges]
        ]
    records = []
    for edge_id in candidates:
        active = provenance[edge_id]
        active_names = [
            name for name, present in zip(provenance_names, active) if present
        ]
        eligible = np.where(active, np.abs(contributions[edge_id]), -np.inf)
        dominant_index = int(np.argmax(eligible))
        dominant = provenance_names[dominant_index]
        record: dict[str, Any] = {
            "id": f"attention:L{selected + 1}:{edge_id}",
            # Message flow is neighbor -> receiver. In graph.py the receiver is
            # named `source` because it owns the query and softmax segment.
            "source": symbols[neighbor[edge_id]],
            "target": symbols[receiver[edge_id]],
            "receiver_gene": symbols[receiver[edge_id]],
            "neighbor_gene": symbols[neighbor[edge_id]],
            "score": float(attention[edge_id]),
            "visual_score": float(attention[edge_id]),
            "attention": float(attention[edge_id]),
            "baseline_logit": float(baseline[edge_id]),
            "supported_sources": " | ".join(active_names),
            "dominant_source": dominant,
            "dominant_source_contribution": float(
                contributions[edge_id, dominant_index]
            ),
            "color": _source_color(dominant),
        }
        for name, present, value in zip(
            provenance_names, active, contributions[edge_id]
        ):
            record[f"present::{name}"] = bool(present)
            record[f"logit_contribution::{name}"] = float(value)
        records.append(record)
    edges = pd.DataFrame.from_records(records)
    positions = np.unique(
        np.concatenate((receiver[candidates], neighbor[candidates], focus))
    )
    return NetworkView(
        nodes=_node_table(adata, symbols, positions),
        edges=edges,
        metadata={
            "kind": "attention_derived_candidate_network",
            "directed": True,
            "causal_interpretation": False,
            "direction": "neighbor supplying K/V -> query node receiving the message",
            "layer": int(selected + 1),
            "head_aggregation": "mean",
            "source_attribution": "exact decomposition of the pre-softmax logit",
            "source_names": list(provenance_names),
            "focus_genes": symbols[focus].tolist(),
            "displayed_nodes": int(len(positions)),
            "displayed_edges": int(len(edges)),
            "minimum_attention": float(min_attention),
            "maximum_edges": int(max_edges),
            "maximum_logit_reconstruction_error": float(
                diagnostic.reconstruction_error.detach().float().cpu()
            ),
        },
    )


def make_live_app(
    adata: ad.AnnData,
    bundle: "ModelBundle | None" = None,
    *,
    graph_keys: Sequence[str] | None = None,
    title: str = "FusePert network viewer",
    initial_genes: Sequence[str] | str | None = None,
    max_edges: int = 300,
):
    """Create the lightweight live viewer without starting a web server."""
    try:
        from dash import Dash, Input, Output, dcc, html
        import dash_cytoscape as cyto
    except ImportError as error:
        raise ImportError(
            "The interactive viewer requires `python -m pip install -e '.[viewer]'`."
        ) from error

    if max_edges <= 0:
        raise ValueError("max_edges must be positive")
    default_genes = (
        initial_genes
        if isinstance(initial_genes, str)
        else ", ".join(initial_genes or [])
    )
    mode_options = [{"label": "Biological prior union", "value": "priors"}]
    if bundle is not None:
        mode_options.append(
            {"label": "Learned attention network", "value": "attention"}
        )
    layers = int(bundle.model.config.exphormer_layers) if bundle is not None else 1
    app = Dash(__name__)
    app.title = title
    app.layout = html.Div(
        [
            html.H2(title, style={"marginBottom": "4px"}),
            html.P(
                "Inspect edge provenance and attention-derived candidate associations. "
                "Learned arrows are not causal claims.",
                style={"color": "#475569", "marginTop": "0"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Network"),
                            dcc.Dropdown(
                                id="fusepert-mode",
                                options=mode_options,
                                value=mode_options[-1]["value"],
                                clearable=False,
                            ),
                        ],
                        style={"minWidth": "250px", "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.Label("Transformer layer"),
                            dcc.Dropdown(
                                id="fusepert-layer",
                                options=[
                                    {"label": f"Layer {i}", "value": i - 1}
                                    for i in range(1, layers + 1)
                                ],
                                value=layers - 1,
                                clearable=False,
                                disabled=bundle is None,
                            ),
                        ],
                        style={"minWidth": "180px", "flex": "1"},
                    ),
                    html.Div(
                        [
                            html.Label("Focus genes (comma-separated)"),
                            dcc.Input(
                                id="fusepert-genes",
                                value=default_genes,
                                type="text",
                                debounce=True,
                                style={"width": "100%"},
                            ),
                        ],
                        style={"minWidth": "300px", "flex": "2"},
                    ),
                    html.Div(
                        [
                            html.Label("Maximum edges"),
                            dcc.Input(
                                id="fusepert-max-edges",
                                value=max_edges,
                                type="number",
                                min=1,
                                step=1,
                                debounce=True,
                                style={"width": "100%"},
                            ),
                        ],
                        style={"minWidth": "150px", "flex": "1"},
                    ),
                ],
                style={"display": "flex", "gap": "12px", "flexWrap": "wrap"},
            ),
            html.Div(
                id="fusepert-summary",
                style={"margin": "10px 0", "fontFamily": "monospace"},
            ),
            cyto.Cytoscape(
                id="fusepert-network",
                layout={"name": "cose", "animate": False, "randomize": True},
                style={
                    "width": "100%",
                    "height": "72vh",
                    "border": "1px solid #CBD5E1",
                },
                stylesheet=[
                    {
                        "selector": "node",
                        "style": {
                            "label": "data(label)",
                            "font-size": 10,
                            "background-color": "#94A3B8",
                            "width": 18,
                            "height": 18,
                        },
                    },
                    {
                        "selector": "node.target",
                        "style": {
                            "background-color": "#D95F5F",
                            "width": 23,
                            "height": 23,
                        },
                    },
                    {
                        "selector": "node.hvg",
                        "style": {"border-width": 1, "border-color": "#334155"},
                    },
                    {
                        "selector": "edge",
                        "style": {
                            "line-color": "data(color)",
                            "opacity": 0.72,
                            "width": "mapData(visual_score, 0, 1, 1, 6)",
                            "curve-style": "bezier",
                        },
                    },
                    {
                        "selector": "edge.directed",
                        "style": {
                            "target-arrow-shape": "triangle",
                            "target-arrow-color": "data(color)",
                            "arrow-scale": 0.7,
                        },
                    },
                    {
                        "selector": ":selected",
                        "style": {
                            "overlay-color": "#111827",
                            "overlay-opacity": 0.12,
                            "overlay-padding": 6,
                        },
                    },
                ],
            ),
            html.H4("Selected item"),
            html.Pre(
                id="fusepert-selected",
                style={"whiteSpace": "pre-wrap", "fontSize": "12px"},
            ),
        ],
        style={
            "fontFamily": "Arial, sans-serif",
            "padding": "16px",
            "maxWidth": "1600px",
            "margin": "auto",
        },
    )

    @app.callback(
        Output("fusepert-network", "elements"),
        Output("fusepert-summary", "children"),
        Input("fusepert-mode", "value"),
        Input("fusepert-layer", "value"),
        Input("fusepert-genes", "value"),
        Input("fusepert-max-edges", "value"),
    )
    def update_network(mode, layer_value, gene_text, edge_limit):
        genes = [
            value.strip() for value in (gene_text or "").split(",") if value.strip()
        ]
        limit = max(1, int(edge_limit or max_edges))
        try:
            if mode == "attention":
                if bundle is None:
                    raise ValueError("load a trained ModelBundle to inspect attention")
                view = attention_network(
                    adata,
                    bundle,
                    layer=int(layer_value),
                    focus_genes=genes or None,
                    max_edges=limit,
                )
            else:
                view = prior_network(
                    adata,
                    graph_keys=graph_keys,
                    focus_genes=genes or None,
                    max_edges=limit,
                )
        except (
            Exception
        ) as error:  # Dash should show input errors instead of terminating.
            return [], f"{type(error).__name__}: {error}"
        summary = f"{view.metadata['kind']} | nodes={len(view.nodes)} | edges={len(view.edges)}"
        return view.cytoscape_elements(), summary

    @app.callback(
        Output("fusepert-selected", "children"),
        Input("fusepert-network", "tapNodeData"),
        Input("fusepert-network", "tapEdgeData"),
    )
    def show_selected(node, edge):
        value = edge if edge is not None else node
        return (
            "Click a node or edge to inspect it."
            if value is None
            else json.dumps(value, indent=2, sort_keys=True)
        )

    return app


class NetworkData:
    """Read one completed FusePert network export and filter it server-side."""

    def __init__(self, export_dir: str | Path) -> None:
        self.export_dir = Path(export_dir).resolve()
        metadata_path = self.export_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if self.metadata.get("schema_version") != "fusepert-source-network-v1":
            raise ValueError("unsupported FusePert network export schema")
        self.nodes = pd.read_parquet(self.export_dir / "nodes.parquet")
        self.edges = pd.read_parquet(self.export_dir / "edges.parquet")
        self.nodes_by_index = self.nodes.set_index("gene_index", drop=False)
        self.symbol_to_index = {
            str(symbol).upper(): int(index)
            for index, symbol in zip(
                self.nodes["gene_index"], self.nodes["gene_symbol"]
            )
        }
        self.provenance_keys = tuple(self.metadata["provenance_keys"])
        self.display_names = dict(self.metadata["provenance_display_names"])
        self.component_names = tuple(self.metadata["component_names"])
        self.layer_head_paths = {
            (int(row["layer"]), int(row["head"])): self.export_dir / row["file"]
            for row in self.metadata.get("layer_head_files", [])
        }

    @lru_cache(maxsize=8)
    def edge_table(self, layer: int | None, head: int | None) -> pd.DataFrame:
        if layer is None:
            return self.edges
        if head is None:
            raise ValueError("head is required when a layer is selected")
        try:
            detail_path = self.layer_head_paths[(int(layer), int(head))]
        except KeyError as error:
            raise ValueError(
                f"layer/head export is unavailable: {layer}/{head}"
            ) from error
        detail = pd.read_parquet(detail_path)
        score_columns = [
            column
            for column in self.edges
            if column == "attention" or column.startswith(("logit", "nram", "abs_"))
        ]
        base = self.edges.drop(columns=score_columns, errors="ignore")
        table = base.merge(detail, on="edge_id", validate="one_to_one")
        table["abs_nram_total"] = table["nram_total"].abs()
        return table

    def _ego_indices(self, table: pd.DataFrame, focus: int, hops: int) -> set[int]:
        discovered, frontier = {int(focus)}, {int(focus)}
        source = table["source_index"].to_numpy(np.int64)
        target = table["target_index"].to_numpy(np.int64)
        for _ in range(max(0, int(hops))):
            if not frontier:
                break
            frontier_array = np.fromiter(frontier, dtype=np.int64)
            touches = np.isin(source, frontier_array) | np.isin(target, frontier_array)
            neighbors = set(source[touches].tolist()) | set(target[touches].tolist())
            frontier = neighbors - discovered
            discovered.update(neighbors)
        return discovered

    def _score_column(self, metric: str, source_name: str) -> str:
        if metric == "attention":
            if source_name != "total":
                raise ValueError(
                    "post-softmax attention has no additive source decomposition"
                )
            return "attention"
        if metric not in {"nram", "logit"}:
            raise ValueError(f"unknown score metric {metric!r}")
        return (
            f"{metric}_total" if source_name == "total" else f"{metric}__{source_name}"
        )

    def filter_edges(
        self,
        *,
        layer: int | None,
        head: int | None,
        metric: str,
        score_source: str,
        structural_sources: Sequence[str],
        structural_mode: str,
        sign: str,
        min_abs_score: float,
        top_k: int,
        focus_gene: int | None,
        hops: int,
        include_self_loops: bool,
    ) -> pd.DataFrame:
        table = self.edge_table(layer, head)
        mask = np.ones(len(table), dtype=bool)
        if metric == "nram":
            mask &= table["nram_valid"].to_numpy(bool)
        if not include_self_loops:
            mask &= ~table["is_self_loop"].to_numpy(bool)
        selected = [name for name in structural_sources if name in self.provenance_keys]
        if selected:
            support = table[[f"structural__{name}" for name in selected]].to_numpy(bool)
            mask &= (
                support.all(axis=1) if structural_mode == "all" else support.any(axis=1)
            )
        table = table.loc[mask]
        if focus_gene is not None:
            genes = self._ego_indices(table, int(focus_gene), hops)
            table = table.loc[
                table["source_index"].isin(genes) & table["target_index"].isin(genes)
            ]
        score_column = self._score_column(metric, score_source)
        if score_column not in table:
            raise KeyError(f"network export does not contain {score_column!r}")
        score = table[score_column].to_numpy(np.float64)
        keep = np.isfinite(score) & (np.abs(score) >= max(0.0, float(min_abs_score)))
        if sign == "positive":
            keep &= score > 0
        elif sign == "negative":
            keep &= score < 0
        table = table.loc[keep].copy()
        table["display_score"] = table[score_column].astype(np.float32)
        table["display_abs_score"] = table["display_score"].abs()
        return table.nlargest(max(1, int(top_k)), "display_abs_score")

    def elements(
        self, table: pd.DataFrame, focus_gene: int | None
    ) -> list[dict[str, Any]]:
        node_indices = set(table["source_index"].astype(int)) | set(
            table["target_index"].astype(int)
        )
        if focus_gene is not None:
            node_indices.add(int(focus_gene))
        if not node_indices:
            return []
        node_rows = self.nodes_by_index.loc[sorted(node_indices)]
        maximum_degree = max(1.0, float(node_rows["degree"].max()))
        elements: list[dict[str, Any]] = []
        for row in node_rows.itertuples(index=False):
            classes = []
            if int(row.gene_index) == focus_gene:
                classes.append("focus")
            if bool(row.is_perturbation_target):
                classes.append("target")
            elements.append(
                {
                    "data": {
                        "id": str(int(row.gene_index)),
                        "label": str(row.gene_symbol),
                        "gene_index": int(row.gene_index),
                        "degree": int(row.degree),
                        "weighted_degree": float(row.weighted_degree),
                        "is_readout": bool(row.is_expression_readout),
                        "is_target": bool(row.is_perturbation_target),
                        "node_size": 18.0
                        + 24.0 * np.sqrt(float(row.degree) / maximum_degree),
                    },
                    "classes": " ".join(classes),
                }
            )
        score_max = (
            max(float(table["display_abs_score"].max()), 1e-12) if len(table) else 1.0
        )
        for row in table.to_dict("records"):
            structural = [
                name
                for name in self.provenance_keys
                if bool(row[f"structural__{name}"])
            ]
            source_index = int(row["source_index"])
            target_index = int(row["target_index"])
            source_label = str(self.nodes_by_index.loc[source_index, "gene_symbol"])
            target_label = str(self.nodes_by_index.loc[target_index, "gene_symbol"])
            scores = {
                "attention": float(row["attention"]),
                "logit_total": float(row["logit_total"]),
                "nram_total": float(row["nram_total"]),
            }
            for name in self.component_names:
                scores[f"logit::{name}"] = float(row[f"logit__{name}"])
                scores[f"nram::{name}"] = float(row[f"nram__{name}"])
            display_score = float(row["display_score"])
            elements.append(
                {
                    "data": {
                        "id": f"e{int(row['edge_id'])}",
                        "edge_id": int(row["edge_id"]),
                        "source": str(source_index),
                        "target": str(target_index),
                        "source_label": source_label,
                        "target_label": target_label,
                        "display_score": display_score,
                        "edge_width": 1.0 + 8.0 * abs(display_score) / score_max,
                        "structural_sources": structural,
                        "scores": scores,
                        "nram_valid": bool(row["nram_valid"]),
                    },
                    "classes": "positive" if display_score >= 0 else "negative",
                }
            )
        return elements

    def human_table(self, table: pd.DataFrame) -> pd.DataFrame:
        result = table.copy()
        symbols = self.nodes_by_index["gene_symbol"]
        result.insert(2, "source_gene", result["source_index"].map(symbols))
        result.insert(4, "target_gene", result["target_index"].map(symbols))
        return result


def export_network(*args, **kwargs):
    """Lazily call :func:`fusepert.network_export.export_network`."""
    from .network_export import export_network as implementation

    return implementation(*args, **kwargs)


def make_export_app(
    export_dir: str | Path,
    *,
    title: str = "FusePert source-traceable network explorer",
):
    """Create the full NRAM/provenance Dash viewer from an exported network."""
    try:
        from dash import Dash, Input, Output, State, ctx, dcc, html
        import dash_cytoscape as cyto
    except ImportError as error:
        raise ImportError(
            "The interactive viewer requires `python -m pip install -e '.[viewer]'`."
        ) from error

    data = NetworkData(export_dir)
    display = data.display_names
    source_options = [
        {"label": "Total", "value": "total"},
        {"label": "Baseline", "value": "baseline"},
        *[
            {"label": display.get(name, name), "value": name}
            for name in data.provenance_keys
        ],
    ]
    structural_options = [
        {"label": display.get(name, name), "value": name}
        for name in data.provenance_keys
    ]
    gene_options = [
        {"label": str(row.gene_symbol), "value": int(row.gene_index)}
        for row in data.nodes.sort_values("gene_symbol").itertuples(index=False)
    ]
    detail_available = bool(data.layer_head_paths)
    app = Dash(__name__)
    app.title = title

    def control(label, child):
        return html.Div(
            [html.Label(label, style={"fontWeight": 600, "fontSize": "12px"}), child],
            style={"marginBottom": "12px"},
        )

    app.layout = html.Div(
        [
            html.Div(
                [
                    html.H2(title, style={"margin": "0 0 4px"}),
                    html.P(
                        "Post-softmax attention is shown as a total only. Source columns exactly "
                        "decompose normalized-provenance logits and NRAM, not attention.",
                        style={"margin": 0, "color": "#475569"},
                    ),
                ],
                style={"padding": "16px 20px", "borderBottom": "1px solid #CBD5E1"},
            ),
            html.Div(
                [
                    html.Aside(
                        [
                            control(
                                "Aggregation",
                                dcc.Dropdown(
                                    id="fusepert-export-layer",
                                    clearable=False,
                                    value="consensus",
                                    options=[
                                        {
                                            "label": "Consensus (all layers/heads)",
                                            "value": "consensus",
                                        }
                                    ]
                                    + (
                                        [
                                            {
                                                "label": f"Layer {layer}",
                                                "value": str(layer),
                                            }
                                            for layer in range(
                                                1, int(data.metadata["num_layers"]) + 1
                                            )
                                        ]
                                        if detail_available
                                        else []
                                    ),
                                ),
                            ),
                            control(
                                "Head",
                                dcc.Dropdown(
                                    id="fusepert-export-head",
                                    clearable=False,
                                    value=1,
                                    disabled=True,
                                    options=[
                                        {"label": f"Head {head}", "value": head}
                                        for head in range(
                                            1, int(data.metadata["num_heads"]) + 1
                                        )
                                    ],
                                ),
                            ),
                            control(
                                "Displayed metric",
                                dcc.Dropdown(
                                    id="fusepert-export-metric",
                                    clearable=False,
                                    value="nram",
                                    options=[
                                        {
                                            "label": "NRAM (source-decomposable)",
                                            "value": "nram",
                                        },
                                        {
                                            "label": "Attention (post-softmax total)",
                                            "value": "attention",
                                        },
                                        {
                                            "label": "Logit (pre-softmax)",
                                            "value": "logit",
                                        },
                                    ],
                                ),
                            ),
                            control(
                                "Displayed score source",
                                dcc.Dropdown(
                                    id="fusepert-export-score-source",
                                    clearable=False,
                                    value="total",
                                    options=source_options,
                                ),
                            ),
                            control(
                                "Structural source",
                                dcc.Dropdown(
                                    id="fusepert-export-structural",
                                    multi=True,
                                    value=[
                                        name
                                        for name in data.provenance_keys
                                        if name != "self_loop"
                                    ],
                                    options=structural_options,
                                ),
                            ),
                            control(
                                "Structural matching",
                                dcc.RadioItems(
                                    id="fusepert-export-structural-mode",
                                    value="any",
                                    inline=True,
                                    options=[
                                        {"label": "Any", "value": "any"},
                                        {"label": "All", "value": "all"},
                                    ],
                                ),
                            ),
                            control(
                                "Sign",
                                dcc.RadioItems(
                                    id="fusepert-export-sign",
                                    value="both",
                                    inline=True,
                                    options=[
                                        {"label": "Both", "value": "both"},
                                        {"label": "+", "value": "positive"},
                                        {"label": "-", "value": "negative"},
                                    ],
                                ),
                            ),
                            control(
                                "Minimum |score|",
                                dcc.Input(
                                    id="fusepert-export-min-score",
                                    type="number",
                                    min=0,
                                    value=0,
                                    debounce=True,
                                    style={"width": "100%"},
                                ),
                            ),
                            control(
                                "Top-K edges",
                                dcc.Input(
                                    id="fusepert-export-top-k",
                                    type="number",
                                    min=1,
                                    max=5000,
                                    step=50,
                                    value=300,
                                    debounce=True,
                                    style={"width": "100%"},
                                ),
                            ),
                            control(
                                "Focus gene",
                                dcc.Dropdown(
                                    id="fusepert-export-focus",
                                    options=gene_options,
                                    placeholder="Search a gene...",
                                ),
                            ),
                            control(
                                "Ego-network hops",
                                dcc.RadioItems(
                                    id="fusepert-export-hops",
                                    value=1,
                                    inline=True,
                                    options=[
                                        {"label": str(value), "value": value}
                                        for value in (1, 2, 3)
                                    ],
                                ),
                            ),
                            control(
                                "Layout",
                                dcc.Dropdown(
                                    id="fusepert-export-layout",
                                    clearable=False,
                                    value="cose",
                                    options=[
                                        {"label": "Force-directed", "value": "cose"},
                                        {"label": "Concentric", "value": "concentric"},
                                        {"label": "Circle", "value": "circle"},
                                        {"label": "Grid", "value": "grid"},
                                    ],
                                ),
                            ),
                            dcc.Checklist(
                                id="fusepert-export-self",
                                value=[],
                                options=[
                                    {"label": " Include self-loops", "value": "yes"}
                                ],
                            ),
                            html.Button(
                                "Download filtered CSV",
                                id="fusepert-export-download-button",
                                style={"width": "100%", "marginTop": "12px"},
                            ),
                            dcc.Download(id="fusepert-export-download"),
                        ],
                        style={
                            "width": "280px",
                            "padding": "16px",
                            "borderRight": "1px solid #CBD5E1",
                            "overflowY": "auto",
                            "height": "calc(100vh - 94px)",
                            "boxSizing": "border-box",
                        },
                    ),
                    html.Main(
                        [
                            html.Div(
                                id="fusepert-export-summary",
                                style={
                                    "padding": "10px 14px",
                                    "fontFamily": "monospace",
                                },
                            ),
                            cyto.Cytoscape(
                                id="fusepert-export-network",
                                responsive=True,
                                elements=[],
                                layout={"name": "cose"},
                                style={"width": "100%", "height": "68vh"},
                                stylesheet=[
                                    {
                                        "selector": "node",
                                        "style": {
                                            "label": "data(label)",
                                            "width": "data(node_size)",
                                            "height": "data(node_size)",
                                            "background-color": "#17324D",
                                            "font-size": "9px",
                                            "text-valign": "bottom",
                                            "text-margin-y": "5px",
                                        },
                                    },
                                    {
                                        "selector": "node.target",
                                        "style": {
                                            "background-color": "#D95F5F",
                                            "border-width": 2,
                                            "border-color": "#7F1D1D",
                                        },
                                    },
                                    {
                                        "selector": "node.focus",
                                        "style": {
                                            "background-color": "#FFB703",
                                            "border-width": 3,
                                            "border-color": "#8A4F00",
                                        },
                                    },
                                    {
                                        "selector": "edge",
                                        "style": {
                                            "width": "data(edge_width)",
                                            "curve-style": "bezier",
                                            "opacity": 0.72,
                                        },
                                    },
                                    {
                                        "selector": "edge.positive",
                                        "style": {"line-color": "#167D9A"},
                                    },
                                    {
                                        "selector": "edge.negative",
                                        "style": {
                                            "line-color": "#D1495B",
                                            "line-style": "dashed",
                                        },
                                    },
                                    {
                                        "selector": ":selected",
                                        "style": {
                                            "border-width": 4,
                                            "border-color": "#FFB703",
                                            "opacity": 1,
                                        },
                                    },
                                ],
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span(
                                                "Positive ", style={"color": "#167D9A"}
                                            ),
                                            html.Span(
                                                "Negative", style={"color": "#D1495B"}
                                            ),
                                        ]
                                    ),
                                    html.Div(
                                        id="fusepert-export-selection",
                                        style={"marginTop": "8px"},
                                    ),
                                ],
                                style={"padding": "10px 16px"},
                            ),
                        ],
                        style={"flex": 1, "minWidth": 0},
                    ),
                ],
                style={"display": "flex"},
            ),
        ],
        style={"fontFamily": "Arial, sans-serif", "color": "#14202B"},
    )

    @app.callback(
        Output("fusepert-export-head", "disabled"),
        Input("fusepert-export-layer", "value"),
    )
    def toggle_head(layer_value):
        return layer_value == "consensus"

    @app.callback(
        Output("fusepert-export-score-source", "disabled"),
        Output("fusepert-export-score-source", "value"),
        Input("fusepert-export-metric", "value"),
        State("fusepert-export-score-source", "value"),
    )
    def toggle_source(metric, current):
        return (True, "total") if metric == "attention" else (False, current or "total")

    filter_inputs = (
        Input("fusepert-export-layer", "value"),
        Input("fusepert-export-head", "value"),
        Input("fusepert-export-metric", "value"),
        Input("fusepert-export-score-source", "value"),
        Input("fusepert-export-structural", "value"),
        Input("fusepert-export-structural-mode", "value"),
        Input("fusepert-export-sign", "value"),
        Input("fusepert-export-min-score", "value"),
        Input("fusepert-export-top-k", "value"),
        Input("fusepert-export-focus", "value"),
        Input("fusepert-export-hops", "value"),
        Input("fusepert-export-self", "value"),
    )

    def filtered(values):
        layer_value, head, metric, score_source, structural, mode = values[:6]
        sign, minimum, top_k, focus, hops, include_self = values[6:]
        layer = None if layer_value == "consensus" else int(layer_value)
        return data.filter_edges(
            layer=layer,
            head=None if layer is None else int(head),
            metric=metric,
            score_source=score_source,
            structural_sources=structural or [],
            structural_mode=mode,
            sign=sign,
            min_abs_score=float(minimum or 0),
            top_k=int(top_k or 300),
            focus_gene=None if focus is None else int(focus),
            hops=int(hops),
            include_self_loops="yes" in (include_self or []),
        )

    @app.callback(
        Output("fusepert-export-network", "elements"),
        Output("fusepert-export-network", "layout"),
        Output("fusepert-export-summary", "children"),
        *filter_inputs,
        Input("fusepert-export-layout", "value"),
    )
    def update_network(*values):
        layout_name = values[-1]
        filter_values = values[:-1]
        try:
            table = filtered(filter_values)
        except Exception as error:
            return [], {"name": layout_name}, f"{type(error).__name__}: {error}"
        focus = filter_values[9]
        elements = data.elements(table, None if focus is None else int(focus))
        shown_nodes = set(table["source_index"].astype(int)) | set(
            table["target_index"].astype(int)
        )
        if focus is not None:
            shown_nodes.add(int(focus))
        metric, score_source = filter_values[2], filter_values[3]
        summary = (
            f"metric={metric} source={score_source} | "
            f"edges={len(table):,} genes={len(shown_nodes):,} | "
            f"exported pairs={data.metadata['num_exported_pairs']:,}"
        )
        layout = {"name": layout_name, "animate": False, "fit": True, "padding": 24}
        if layout_name == "cose":
            layout.update({"idealEdgeLength": 80, "nodeRepulsion": 500_000})
        return elements, layout, summary

    @app.callback(
        Output("fusepert-export-selection", "children"),
        Input("fusepert-export-network", "tapNodeData"),
        Input("fusepert-export-network", "tapEdgeData"),
    )
    def show_detail(node, edge):
        triggered = ctx.triggered[0]["prop_id"].split(".")[-1] if ctx.triggered else ""
        if edge and triggered == "tapEdgeData":
            rows = [
                html.Tr([html.Td(name), html.Td(f"{value:+.6f}")])
                for name, value in edge["scores"].items()
            ]
            structural = ", ".join(
                display.get(name, name) for name in edge["structural_sources"]
            )
            return html.Div(
                [
                    html.H4(f"{edge['source_label']} - {edge['target_label']}"),
                    html.P("Structural provenance: " + structural),
                    html.P(f"Displayed score: {edge['display_score']:+.6f}"),
                    html.Table(html.Tbody(rows), style={"fontFamily": "monospace"}),
                ]
            )
        if node:
            return html.Div(
                [
                    html.H4(node["label"]),
                    html.P(
                        f"Gene index: {node['gene_index']} | degree: {node['degree']} | "
                        f"weighted degree: {node['weighted_degree']:.5f}"
                    ),
                ]
            )
        return html.P("Click a gene or edge to inspect its provenance and scores.")

    @app.callback(
        Output("fusepert-export-download", "data"),
        Input("fusepert-export-download-button", "n_clicks"),
        *[State(item.component_id, item.component_property) for item in filter_inputs],
        prevent_initial_call=True,
    )
    def download_table(_clicks, *values):
        table = data.human_table(filtered(values))
        return dcc.send_data_frame(
            table.to_csv, "fusepert_filtered_network.csv", index=False
        )

    return app


def make_app(
    source: ad.AnnData | str | Path,
    bundle: "ModelBundle | None" = None,
    **kwargs,
):
    """Create either the rich exported viewer or the lightweight live viewer."""
    if isinstance(source, (str, Path)):
        if bundle is not None:
            raise ValueError("bundle is not used when opening an exported network")
        allowed = {"title"}
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise TypeError(
                f"unsupported exported-viewer options: {sorted(unexpected)}"
            )
        return make_export_app(source, **kwargs)
    if isinstance(source, ad.AnnData):
        return make_live_app(source, bundle, **kwargs)
    raise TypeError("source must be an AnnData object or network-export directory")


def launch(
    source: ad.AnnData | str | Path,
    bundle: "ModelBundle | None" = None,
    *,
    graph_keys: Sequence[str] | None = None,
    title: str = "FusePert network viewer",
    initial_genes: Sequence[str] | str | None = None,
    max_edges: int = 300,
    host: str = "127.0.0.1",
    port: int = 8050,
    debug: bool = False,
):
    """Run the rich exported viewer or the lightweight live viewer."""
    viewer_options: dict[str, Any] = {"title": title}
    if isinstance(source, ad.AnnData):
        viewer_options.update(
            {
                "graph_keys": graph_keys,
                "initial_genes": initial_genes,
                "max_edges": max_edges,
            }
        )
    app = make_app(
        source,
        bundle,
        **viewer_options,
    )
    app.run(host=host, port=port, debug=debug, use_reloader=False)
    return app


__all__ = [
    "NetworkView",
    "NetworkData",
    "NetworkExportConfig",
    "SOURCE_COLORS",
    "attention_network",
    "export_network",
    "launch",
    "make_app",
    "make_export_app",
    "make_live_app",
    "prior_network",
]
