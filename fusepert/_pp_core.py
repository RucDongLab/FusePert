"""Scanpy-style, AnnData-native preprocessing for FusePert.

``adata.var`` stores the complete model graph space: expression HVGs plus
non-overlapping perturbation genes and, optionally, the bundled GEARS gene
vocabulary. Boolean ``adata.var`` annotations distinguish graph-only nodes
from expression readouts, perturbation targets, and training outputs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ._resources import get_gears_gene_set
from .preprocessing.common import (
    align_embeddings,
    canonical_edges,
    clean_gene_symbol,
    cosine_knn_edges,
    dense_float32,
    go_jaccard_edges,
    topk_union,
)

UNS_KEY = "fusepert"
SCHEMA_VERSION = "fusepert-anndata-extended-readout-v1"
OBS_PREFIX = "fusepert_"


def _parse_condition(value: Any, control_labels: Sequence[str]) -> str | None:
    if pd.isna(value):
        return None
    controls = {clean_gene_symbol(label) for label in control_labels}
    parts = [clean_gene_symbol(part) for part in str(value).split("+")]
    targets = [part for part in parts if part and part not in controls]
    if not targets:
        return None
    if len(targets) != 1:
        raise ValueError(f"condition is not a single-gene perturbation: {value!r}")
    return targets[0]


def _target(adata: ad.AnnData, copy: bool) -> ad.AnnData:
    return adata.copy() if copy else adata


def _finish(adata: ad.AnnData, copy: bool) -> ad.AnnData | None:
    return adata if copy else None


def _state(adata: ad.AnnData, *, require_setup: bool = True) -> dict[str, Any]:
    if UNS_KEY not in adata.uns:
        if require_setup:
            raise ValueError("run fusepert.pp.setup_anndata first")
        adata.uns[UNS_KEY] = {"schema_version": SCHEMA_VERSION}
    state = adata.uns[UNS_KEY]
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported adata.uns['fusepert'] schema")
    return state


def _matrix(adata: ad.AnnData, layer: str | None):
    if layer is None:
        return adata.X
    if layer not in adata.layers:
        raise KeyError(f"AnnData layer {layer!r} does not exist")
    return adata.layers[layer]


def _graph_symbols(adata: ad.AnnData) -> np.ndarray:
    return np.asarray(_state(adata)["gene_space"]["graph_gene_symbols"], dtype=str)


def _readout_positions(adata: ad.AnnData) -> np.ndarray:
    return np.asarray(_state(adata)["gene_space"]["readout_positions"], dtype=np.int64)


def _training_output_positions(adata: ad.AnnData) -> np.ndarray:
    gene_space = _state(adata)["gene_space"]
    return np.asarray(
        gene_space.get("training_output_positions", gene_space["readout_positions"]),
        dtype=np.int64,
    )


def _identifier_index(
    values: Sequence, *, split_pipe: bool = False
) -> dict[str, list[int]]:
    """Build a collision-preserving identifier-to-var-position index."""
    result: dict[str, list[int]] = {}
    for position, value in enumerate(values):
        if value is None or pd.isna(value):
            continue
        raw_values = str(value).split("|") if split_pipe else [value]
        for raw in raw_values:
            key = clean_gene_symbol(raw)
            if key:
                result.setdefault(key, []).append(position)
    return {key: sorted(set(positions)) for key, positions in result.items()}


def match_gene_identifiers(
    adata: ad.AnnData,
    values: Sequence,
    *,
    resource_name: str,
    identifier_type: str = "symbol",
    symbol_match_mode: str = "current",
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Map external identifiers to immutable ``adata.var`` rows.

    Symbol matching defaults to exact ``adata.var_names`` followed only by the
    stored current HGNC symbol. ``symbol_match_mode='historical'`` additionally
    enables previous, alias, and preserved-candidate lookup for explicit legacy
    data migrations; it should not be used for modern graph resources.
    """
    if not resource_name:
        raise ValueError("resource_name must be non-empty")
    if identifier_type not in {"symbol", "hgnc_id", "ensembl_gene_id"}:
        raise ValueError("identifier_type must be symbol, hgnc_id, or ensembl_gene_id")
    if symbol_match_mode not in {"current", "historical"}:
        raise ValueError("symbol_match_mode must be current or historical")
    annotations = {
        "hgnc_symbol": f"{OBS_PREFIX}hgnc_symbol",
        "hgnc_id": f"{OBS_PREFIX}hgnc_id",
        "previous": f"{OBS_PREFIX}hgnc_previous_symbols",
        "alias": f"{OBS_PREFIX}hgnc_alias_symbols",
        "ensembl": f"{OBS_PREFIX}ensembl_gene_id",
        "candidate_hgnc_symbol": f"{OBS_PREFIX}hgnc_candidate_symbols",
        "candidate_hgnc_id": f"{OBS_PREFIX}hgnc_candidate_ids",
        "candidate_previous": f"{OBS_PREFIX}hgnc_candidate_previous_symbols",
        "candidate_alias": f"{OBS_PREFIX}hgnc_candidate_alias_symbols",
    }
    exact_index = _identifier_index(adata.var_names.astype(str))
    indexes: dict[str, dict[str, list[int]]] = {}
    for name, column in annotations.items():
        indexes[name] = (
            _identifier_index(
                adata.var[column].astype("string"),
                split_pipe=name
                in {
                    "previous",
                    "alias",
                    "ensembl",
                    "candidate_hgnc_symbol",
                    "candidate_hgnc_id",
                    "candidate_previous",
                    "candidate_alias",
                },
            )
            if column in adata.var
            else {}
        )
    var_names = adata.var_names.astype(str).to_numpy()
    hgnc_symbols = (
        adata.var[annotations["hgnc_symbol"]].fillna("").astype(str).to_numpy()
        if annotations["hgnc_symbol"] in adata.var
        else np.full(adata.n_vars, "", dtype=str)
    )
    hgnc_ids = (
        adata.var[annotations["hgnc_id"]].fillna("").astype(str).to_numpy()
        if annotations["hgnc_id"] in adata.var
        else np.full(adata.n_vars, "", dtype=str)
    )
    records: list[dict[str, Any]] = []
    for row, value in enumerate(values):
        input_value = "" if value is None or pd.isna(value) else str(value)
        query = clean_gene_symbol(input_value)
        method = ""
        candidates: set[int] = set()
        if identifier_type == "symbol":
            exact = exact_index.get(query, [])
            if len(exact) == 1:
                candidates, method = set(exact), "exact_var_name"
            elif len(exact) > 1:
                candidates, method = set(exact), "ambiguous_exact_var_name"
            elif symbol_match_mode == "current":
                candidates = set(indexes["hgnc_symbol"].get(query, []))
                method = (
                    "hgnc_symbol"
                    if len(candidates) == 1
                    else ("ambiguous_hgnc_symbol" if len(candidates) > 1 else "")
                )
            else:
                primary_by_method = {
                    "hgnc_symbol": indexes["hgnc_symbol"].get(query, []),
                    "previous_symbol": indexes["previous"].get(query, []),
                    "alias_symbol": indexes["alias"].get(query, []),
                }
                candidates = set().union(*map(set, primary_by_method.values()))
                by_method = primary_by_method
                # Candidate fields are used only when ordinary current/previous/
                # alias annotations cannot resolve the resource symbol.
                if not candidates:
                    by_method = {
                        "candidate_hgnc_symbol": indexes["candidate_hgnc_symbol"].get(
                            query, []
                        ),
                        "candidate_previous_symbol": indexes["candidate_previous"].get(
                            query, []
                        ),
                        "candidate_alias_symbol": indexes["candidate_alias"].get(
                            query, []
                        ),
                    }
                    candidates = set().union(*map(set, by_method.values()))
                if len(candidates) == 1:
                    method = next(
                        name for name, positions in by_method.items() if positions
                    )
                elif len(candidates) > 1:
                    method = "ambiguous_" + "+".join(
                        name for name, positions in by_method.items() if positions
                    )
        else:
            index_name = "hgnc_id" if identifier_type == "hgnc_id" else "ensembl"
            candidates = set(indexes[index_name].get(query, []))
            method_name = identifier_type
            if identifier_type == "hgnc_id" and not candidates:
                candidates = set(indexes["candidate_hgnc_id"].get(query, []))
                method_name = "candidate_hgnc_id"
            method = (
                method_name
                if len(candidates) == 1
                else (f"ambiguous_{method_name}" if len(candidates) > 1 else "")
            )
        if len(candidates) == 1:
            position, status = next(iter(candidates)), "matched"
        elif len(candidates) > 1:
            position, status = -1, "ambiguous"
        else:
            position, status, method = -1, "unmatched", "unmatched"
        candidate_text = "|".join(
            f"{var_names[pos]}[{hgnc_symbols[pos] or '-'};{hgnc_ids[pos] or '-'};var={pos}]"
            for pos in sorted(candidates)
        )
        records.append(
            {
                "resource": str(resource_name),
                "source_row": int(row),
                "input_identifier": input_value,
                "normalized_identifier": query,
                "status": status,
                "match_method": method,
                "adata_var_position": int(position),
                "adata_var_name": var_names[position] if position >= 0 else "",
                "hgnc_symbol": hgnc_symbols[position] if position >= 0 else "",
                "hgnc_id": hgnc_ids[position] if position >= 0 else "",
                "candidates": candidate_text,
            }
        )
    audit_columns = [
        "resource",
        "source_row",
        "input_identifier",
        "normalized_identifier",
        "status",
        "match_method",
        "adata_var_position",
        "adata_var_name",
        "hgnc_symbol",
        "hgnc_id",
        "candidates",
    ]
    audit = pd.DataFrame.from_records(records, columns=audit_columns)
    counts = (
        audit.groupby(["status", "match_method"], dropna=False)
        .size()
        .rename("identifiers")
    )
    output_files: dict[str, str] = {}
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(resource_name)).strip("_")
        tables = {
            "all": audit,
            "non_exact": audit.loc[
                audit["status"].eq("matched")
                & audit["match_method"].ne("exact_var_name")
            ],
            "unresolved": audit.loc[audit["status"].ne("matched")],
        }
        for suffix, table in tables.items():
            path = destination / f"{safe_name}_gene_mapping_{suffix}.tsv"
            table.to_csv(path, sep="\t", index=False)
            output_files[suffix] = str(path)
    if (
        UNS_KEY in adata.uns
        and adata.uns[UNS_KEY].get("schema_version") == SCHEMA_VERSION
    ):
        state = _state(adata)
        state.setdefault("identifier_mappings", {})[str(resource_name)] = {
            "identifier_type": str(identifier_type),
            "symbol_match_mode": str(symbol_match_mode),
            "num_identifiers": int(len(audit)),
            "num_matched": int(audit["status"].eq("matched").sum()),
            "num_ambiguous": int(audit["status"].eq("ambiguous").sum()),
            "num_unmatched": int(audit["status"].eq("unmatched").sum()),
            "output_files": output_files,
        }
    if verbose:
        print(f"FusePert identifier matching: {resource_name}")
        print(counts.reset_index().to_string(index=False))
        matched = audit.loc[audit["status"].eq("matched")]
        for match_method, table in matched.groupby("match_method", sort=False):
            print(f"\nMatched by {match_method}: {len(table)}")
            if match_method == "exact_var_name":
                continue
            print(
                table[["input_identifier", "adata_var_name", "hgnc_symbol", "hgnc_id"]]
                .head(30)
                .to_string(index=False)
            )
            if len(table) > 30:
                print(f"... {len(table) - 30} additional rows are in the mapping TSV")
        unresolved = audit.loc[audit["status"].ne("matched")]
        if len(unresolved):
            print("\nUnresolved examples")
            print(unresolved.head(20).to_string(index=False))
        if output_files:
            print("\nMapping files")
            print(pd.Series(output_files, name="path").to_string())
    return audit


def _print_setup_summary(
    adata: ad.AnnData,
    *,
    readout_mask: np.ndarray,
    perturbation_gene: np.ndarray,
) -> None:
    """Print compact AnnData setup tables without requiring a display dependency."""
    perturbed = adata.obs[f"{OBS_PREFIX}is_perturbed"].to_numpy(bool)
    overview = pd.DataFrame(
        {
            "item": [
                "cells",
                "control cells",
                "perturbed cells",
                "graph genes",
                "expression readouts",
                "perturbation targets",
                "targets in readouts",
                "targets outside readouts",
                "batches",
            ],
            "count": [
                adata.n_obs,
                int((~perturbed).sum()),
                int(perturbed.sum()),
                adata.n_vars,
                int(readout_mask.sum()),
                int(perturbation_gene.sum()),
                int((perturbation_gene & readout_mask).sum()),
                int((perturbation_gene & ~readout_mask).sum()),
                int(adata.obs[f"{OBS_PREFIX}batch"].nunique()),
            ],
        }
    )

    def grouped_table(column: str, label: str) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                label: adata.obs[column].astype(str).to_numpy(),
                "is_perturbed": perturbed,
                "perturbation": adata.obs[f"{OBS_PREFIX}perturbation"].to_numpy(str),
            }
        )
        grouped = frame.groupby(label, sort=True, observed=True)
        table = grouped.agg(
            cells=("is_perturbed", "size"),
            perturbed_cells=("is_perturbed", "sum"),
            perturbations=(
                "perturbation",
                lambda values: values[values != ""].nunique(),
            ),
        )
        table.insert(1, "control_cells", table["cells"] - table["perturbed_cells"])
        return table.reset_index()

    print("FusePert AnnData setup summary")
    print(overview.to_string(index=False))
    print("\nCells by batch")
    print(grouped_table(f"{OBS_PREFIX}batch", "batch").to_string(index=False))
    split_column = f"{OBS_PREFIX}split"
    if split_column in adata.obs:
        print("\nCells by split")
        print(grouped_table(split_column, "split").to_string(index=False))


def _zero_matrix_like(matrix, shape: tuple[int, ...]):
    dtype = getattr(matrix, "dtype", np.float32)
    if sparse.issparse(matrix):
        return sparse.csr_matrix(shape, dtype=dtype)
    return np.zeros(shape, dtype=dtype)


def _zero_gene_extension(
    reference: ad.AnnData, gene_symbols: Sequence[str]
) -> ad.AnnData:
    """Create zero-valued graph-only columns compatible with an AnnData object."""
    num_genes = len(gene_symbols)
    var = pd.DataFrame(index=pd.Index(gene_symbols, name=reference.var_names.name))
    layers = {
        key: _zero_matrix_like(value, (reference.n_obs, num_genes))
        for key, value in reference.layers.items()
        # Newer AnnData exposes X as layers[None]. Supply it only via X below:
        # two independently allocated zero matrices do not share object identity.
        if key is not None
    }
    varm = {
        key: _zero_matrix_like(value, (num_genes, *value.shape[1:]))
        for key, value in reference.varm.items()
    }
    varp = {
        key: _zero_matrix_like(value, (num_genes, num_genes))
        for key, value in reference.varp.items()
    }
    return ad.AnnData(
        X=_zero_matrix_like(reference.X, (reference.n_obs, num_genes)),
        obs=reference.obs.copy(),
        var=var,
        uns=deepcopy(reference.uns),
        obsm={key: value.copy() for key, value in reference.obsm.items()},
        varm=varm,
        layers=layers,
        obsp={key: value.copy() for key, value in reference.obsp.items()},
        varp=varp,
    )


def select_gene_space(
    adata: ad.AnnData,
    *,
    perturbation_key: str,
    hvg_key: str = "highly_variable",
    control_labels: Sequence[str] = (
        "CTRL",
        "CONTROL",
        "NON-TARGETING",
        "NON_TARGETING",
        "NTC",
    ),
    gene_symbol_key: str | None = None,
    include_gears_gene_set: bool = False,
) -> ad.AnnData:
    """Select the graph gene space and attach immutable role annotations.

    Run Scanpy HVG selection first. The returned object retains every selected
    HVG and every measured single-gene perturbation target. When
    ``include_gears_gene_set=True``, the bundled 9,853-gene GEARS vocabulary is
    appended in its fixed order. GEARS genes absent from the source matrix are
    represented by zero columns and marked as unmeasured. GEARS-only genes are
    graph nodes, never expression readouts or training outputs merely because
    they belong to the bundled vocabulary.
    """
    if perturbation_key not in adata.obs:
        raise KeyError(f"adata.obs[{perturbation_key!r}] does not exist")
    if hvg_key not in adata.var:
        raise KeyError(
            f"adata.var[{hvg_key!r}] does not exist; run HVG selection first"
        )
    raw_symbols = (
        adata.var_names if gene_symbol_key is None else adata.var[gene_symbol_key]
    )
    symbols = np.asarray([clean_gene_symbol(value) for value in raw_symbols], dtype=str)
    if np.any(symbols == ""):
        raise ValueError("gene symbols must be non-empty after cleaning")
    unique, counts = np.unique(symbols, return_counts=True)
    duplicates = unique[counts > 1]
    if len(duplicates):
        raise ValueError(f"duplicate cleaned gene symbols: {duplicates[:20].tolist()}")
    labels = tuple(map(str, control_labels))
    parsed = adata.obs[perturbation_key].map(
        lambda value: _parse_condition(value, labels)
    )
    targets = {str(value) for value in parsed.dropna()}
    measured = set(symbols)
    missing = sorted(targets - measured)
    if missing:
        raise ValueError(
            f"perturbation genes are absent from adata.var: {missing[:20]}"
        )
    hvg = adata.var[hvg_key].to_numpy(bool)
    perturbation_gene = np.asarray(
        [symbol in targets for symbol in symbols], dtype=bool
    )
    selected = hvg | perturbation_gene
    if not include_gears_gene_set:
        result = adata[:, selected].copy()
        result_symbols = symbols[selected]
        result.var[f"{OBS_PREFIX}gene_symbol"] = result_symbols
        result.var[f"{OBS_PREFIX}highly_variable"] = hvg[selected]
        result.var[f"{OBS_PREFIX}perturbation_gene"] = perturbation_gene[selected]
        result.var[f"{OBS_PREFIX}expression_readout"] = hvg[selected]
        result.var[f"{OBS_PREFIX}measured"] = True
        return result

    gears_symbols = get_gears_gene_set()
    source_index = {symbol: index for index, symbol in enumerate(symbols)}
    primary_positions = np.flatnonzero(selected).astype(np.int64)
    primary_symbols = set(symbols[primary_positions])
    additional_existing = [
        source_index[gene]
        for gene in gears_symbols
        if gene in source_index and gene not in primary_symbols
    ]
    existing_positions = np.concatenate(
        (
            primary_positions,
            np.asarray(additional_existing, dtype=np.int64),
        )
    )
    existing_symbols = set(symbols[existing_positions])
    missing_gears = [gene for gene in gears_symbols if gene not in existing_symbols]

    result = adata[:, existing_positions].copy()
    if missing_gears:
        extension = _zero_gene_extension(result, missing_gears)
        raw = result.raw.to_adata() if result.raw is not None else None
        result.raw = None
        result = ad.concat(
            (result, extension),
            axis=1,
            join="outer",
            merge="first",
            uns_merge="first",
            pairwise=True,
        )
        if raw is not None:
            result.raw = raw

    current_symbols = np.concatenate((symbols[existing_positions], missing_gears))
    desired_symbols = np.concatenate(
        (
            symbols[primary_positions],
            [gene for gene in gears_symbols if gene not in primary_symbols],
        )
    )
    current_index = {symbol: index for index, symbol in enumerate(current_symbols)}
    order = np.asarray(
        [current_index[symbol] for symbol in desired_symbols], dtype=np.int64
    )
    result = result[:, order].copy()
    result_symbols = current_symbols[order]
    existing_readout = np.concatenate(
        (
            hvg[existing_positions],
            np.zeros(len(missing_gears), bool),
        )
    )
    readout = existing_readout[order]
    perturbed = np.asarray([symbol in targets for symbol in result_symbols], dtype=bool)
    existing_measured = np.concatenate(
        (
            np.ones(len(existing_positions), dtype=bool),
            np.zeros(len(missing_gears), dtype=bool),
        )
    )
    measured = existing_measured[order]
    gears = np.asarray(
        [symbol in set(gears_symbols) for symbol in result_symbols], dtype=bool
    )
    result.var[f"{OBS_PREFIX}gene_symbol"] = result_symbols
    result.var[f"{OBS_PREFIX}highly_variable"] = readout
    result.var[f"{OBS_PREFIX}perturbation_gene"] = perturbed
    result.var[f"{OBS_PREFIX}expression_readout"] = readout
    result.var[f"{OBS_PREFIX}gears_gene_set"] = gears
    result.var[f"{OBS_PREFIX}measured"] = measured
    result.uns[f"{UNS_KEY}_gene_space_selection"] = {
        "include_gears_gene_set": True,
        "num_gears_genes": len(gears_symbols),
        "num_graph_genes": int(result.n_vars),
        "num_measured_graph_genes": int(measured.sum()),
        "num_unmeasured_graph_genes": int((~measured).sum()),
        "num_readouts": int(readout.sum()),
        "num_perturbation_genes": int(perturbed.sum()),
    }
    return result


def setup_anndata(
    adata: ad.AnnData,
    *,
    perturbation_key: str,
    batch_key: str | Sequence[str],
    control_labels: Sequence[str] = (
        "CTRL",
        "CONTROL",
        "NON-TARGETING",
        "NON_TARGETING",
        "NTC",
    ),
    gene_symbol_key: str | None = None,
    hvg_key: str = f"{OBS_PREFIX}highly_variable",
    split_key: str | None = None,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Register expression/readout and graph vocabularies in an AnnData object.

    ``adata.var`` must already contain ``HVGs union perturbation genes``. Use
    :func:`select_gene_space` after Scanpy HVG selection to construct it.
    Set ``verbose=False`` to suppress the setup summary tables.
    """
    result = _target(adata, copy)
    if perturbation_key not in result.obs:
        raise KeyError(f"adata.obs[{perturbation_key!r}] does not exist")
    batch_keys = (batch_key,) if isinstance(batch_key, str) else tuple(batch_key)
    if not batch_keys or any(key not in result.obs for key in batch_keys):
        missing = [key for key in batch_keys if key not in result.obs]
        raise KeyError(f"batch columns are missing from adata.obs: {missing}")
    raw_symbols = (
        result.var_names if gene_symbol_key is None else result.var[gene_symbol_key]
    )
    graph_symbols = np.asarray(
        [clean_gene_symbol(value) for value in raw_symbols], dtype=str
    )
    if np.any(graph_symbols == ""):
        raise ValueError("model gene symbols must be non-empty after cleaning")
    unique, counts = np.unique(graph_symbols, return_counts=True)
    duplicates = unique[counts > 1]
    if len(duplicates):
        raise ValueError(
            f"duplicate cleaned expression gene symbols: {duplicates[:20].tolist()}"
        )

    labels = tuple(map(str, control_labels))
    parsed = result.obs[perturbation_key].map(
        lambda value: _parse_condition(value, labels)
    )
    # Mapping a categorical Series converts a returned ``None`` (the control
    # marker) to a categorical missing value, usually ``np.nan``.  Treat every
    # pandas missing scalar as control instead of turning it into the literal
    # perturbation target "nan".
    perturbations = np.asarray(
        ["" if pd.isna(value) else str(value) for value in parsed], dtype=str
    )
    is_perturbed = perturbations != ""
    targets = sorted(set(perturbations[is_perturbed]))
    if hvg_key not in result.var:
        raise KeyError(f"adata.var[{hvg_key!r}] does not exist")
    readout_mask = result.var[hvg_key].to_numpy(bool)
    if not readout_mask.any():
        raise ValueError("at least one expression readout/HVG is required")
    readout_positions = np.flatnonzero(readout_mask).astype(np.int64)
    readout_symbols = graph_symbols[readout_positions]
    graph_index = {symbol: index for index, symbol in enumerate(graph_symbols)}
    readout_index = {symbol: index for index, symbol in enumerate(readout_symbols)}
    missing_targets = sorted(set(targets) - set(graph_symbols))
    if missing_targets:
        raise ValueError(
            f"perturbation genes are absent from adata.var: {missing_targets[:20]}"
        )
    perturbation_gene = np.asarray(
        [symbol in set(targets) for symbol in graph_symbols], bool
    )

    batch_frame = result.obs.loc[:, list(batch_keys)].astype(str)
    batch_labels = batch_frame.agg("||".join, axis=1).to_numpy(dtype=str)
    batch_codes, batch_levels = pd.factorize(batch_labels, sort=True)
    result.var[f"{OBS_PREFIX}gene_symbol"] = graph_symbols
    result.var[f"{OBS_PREFIX}highly_variable"] = readout_mask
    result.var[f"{OBS_PREFIX}perturbation_gene"] = perturbation_gene
    result.var[f"{OBS_PREFIX}expression_readout"] = readout_mask
    result.var[f"{OBS_PREFIX}training_output"] = readout_mask
    result.obs[f"{OBS_PREFIX}perturbation"] = perturbations
    result.obs[f"{OBS_PREFIX}is_perturbed"] = is_perturbed
    result.obs[f"{OBS_PREFIX}perturbation_index"] = np.asarray(
        [graph_index[value] if value else 0 for value in perturbations], dtype=np.int64
    )
    result.obs[f"{OBS_PREFIX}perturbation_readout_index"] = np.asarray(
        [readout_index.get(value, -1) if value else -1 for value in perturbations],
        dtype=np.int64,
    )
    result.obs[f"{OBS_PREFIX}perturbation_output_index"] = result.obs[
        f"{OBS_PREFIX}perturbation_readout_index"
    ].to_numpy(np.int64)
    result.obs[f"{OBS_PREFIX}batch"] = batch_labels
    result.obs[f"{OBS_PREFIX}batch_index"] = batch_codes.astype(np.int64)
    if split_key is not None:
        if split_key not in result.obs:
            raise KeyError(f"adata.obs[{split_key!r}] does not exist")
        split = result.obs[split_key].astype(str)
        result.obs[f"{OBS_PREFIX}split"] = split.to_numpy(dtype=str)

    result.uns[UNS_KEY] = {
        "schema_version": SCHEMA_VERSION,
        "gene_space": {
            "readout_gene_symbols": readout_symbols,
            "graph_gene_symbols": graph_symbols,
            "readout_positions": readout_positions,
            "num_readouts": int(readout_mask.sum()),
            "training_output_gene_symbols": readout_symbols,
            "training_output_positions": readout_positions,
            "evaluation_output_indices": np.arange(
                len(readout_positions), dtype=np.int64
            ),
            "num_training_outputs": int(readout_mask.sum()),
            "num_graph_genes": int(len(graph_symbols)),
        },
        "setup": {
            "perturbation_key": str(perturbation_key),
            "batch_keys": np.asarray(batch_keys, dtype=str),
            "batch_levels": np.asarray(batch_levels, dtype=str),
            "control_labels": np.asarray(labels, dtype=str),
            "split_key": "" if split_key is None else str(split_key),
        },
        "features": {},
        "graphs": {},
        "training_output": {
            "mode": "primary_readouts_only",
            "include_measured_nonreadout_targets": False,
            "measured_key": "",
        },
    }
    if verbose:
        _print_setup_summary(
            result,
            readout_mask=readout_mask,
            perturbation_gene=perturbation_gene,
        )
    return _finish(result, copy)


def configure_training_outputs(
    adata: ad.AnnData,
    *,
    measured_key: str = f"{OBS_PREFIX}measured",
    include_measured_nonreadout_targets: bool = True,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Expand decoder targets while keeping HVG cell inputs and evaluation fixed.

    Primary readouts remain the basal-cell input and benchmark space. When
    enabled, every measured non-HVG perturbation target is appended to the NB
    and delta training-output space. Existing controls and aggregates are
    invalidated because their column contract changes.
    """
    result = _target(adata, copy)
    state = _state(result)
    readout = result.var[f"{OBS_PREFIX}expression_readout"].to_numpy(bool)
    target = result.var[f"{OBS_PREFIX}perturbation_gene"].to_numpy(bool)
    if measured_key not in result.var:
        raise KeyError(f"adata.var[{measured_key!r}] does not exist")
    measured = result.var[measured_key].to_numpy(bool)
    output = readout.copy()
    if include_measured_nonreadout_targets:
        output |= target & measured

    output_positions = np.flatnonzero(output).astype(np.int64)
    readout_positions = _readout_positions(result)
    output_local_index = {
        int(graph_position): local_index
        for local_index, graph_position in enumerate(output_positions)
    }
    evaluation_output_indices = np.asarray(
        [output_local_index[int(position)] for position in readout_positions],
        dtype=np.int64,
    )
    graph_symbols = _graph_symbols(result)
    output_symbols = graph_symbols[output_positions]
    symbol_to_output = {symbol: index for index, symbol in enumerate(output_symbols)}
    perturbation = result.obs[f"{OBS_PREFIX}perturbation"].astype(str).to_numpy()
    is_perturbed = result.obs[f"{OBS_PREFIX}is_perturbed"].to_numpy(bool)
    perturbation_output_index = np.full(result.n_obs, -1, dtype=np.int64)
    perturbation_output_index[is_perturbed] = np.asarray(
        [symbol_to_output.get(symbol, -1) for symbol in perturbation[is_perturbed]],
        dtype=np.int64,
    )

    result.var[f"{OBS_PREFIX}training_output"] = output
    result.obs[f"{OBS_PREFIX}perturbation_output_index"] = perturbation_output_index
    state["gene_space"].update(
        {
            "training_output_gene_symbols": output_symbols,
            "training_output_positions": output_positions,
            "evaluation_output_indices": evaluation_output_indices,
            "num_training_outputs": int(len(output_positions)),
        }
    )
    state["training_output"] = {
        "mode": (
            "primary_readouts_plus_measured_nonreadout_targets"
            if include_measured_nonreadout_targets
            else "primary_readouts_only"
        ),
        "include_measured_nonreadout_targets": bool(
            include_measured_nonreadout_targets
        ),
        "measured_key": str(measured_key),
    }
    state.pop("controls", None)
    state.pop("aggregates", None)
    result.obsm.pop(f"{UNS_KEY}_control_expression", None)

    if verbose:
        nonreadout = output & ~readout
        overview = pd.DataFrame(
            {
                "item": [
                    "primary HVG inputs/evaluation genes",
                    "training output genes",
                    "additional measured non-HVG targets",
                    "perturbation targets reconstructed",
                    "perturbation targets outside training output",
                ],
                "genes": [
                    int(readout.sum()),
                    int(output.sum()),
                    int(nonreadout.sum()),
                    int((target & output).sum()),
                    int((target & ~output).sum()),
                ],
            }
        )
        print("FusePert extended training-output configuration")
        print(overview.to_string(index=False))
        missing_targets = graph_symbols[target & ~output].tolist()
        if missing_targets:
            print(
                "Unmeasured targets excluded from reconstruction:", missing_targets[:50]
            )
    return _finish(result, copy)


def set_gene_features(
    adata: ad.AnnData,
    values: pd.DataFrame | np.ndarray,
    *,
    key_added: str,
    gene_names: Sequence[str] | None = None,
    feature_columns: Sequence[str] | None = None,
    output_dim: int | None = None,
    seed: int = 2026,
    standardize: bool = False,
    imputation_graph: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Align gene features and optionally impute missing rows from one graph.

    Imputation is a one-hop weighted mean over neighbors with original
    embeddings. It never propagates values through another imputed row. Pass
    ``imputation_graph=None`` to retain all missing rows as exact zeros.
    """
    result = _target(adata, copy)
    state = _state(result)
    vocab = _graph_symbols(result)
    if isinstance(values, pd.DataFrame):
        if output_dim is None:
            numeric = values.select_dtypes(include=[np.number])
            output_dim = (
                len(feature_columns)
                if feature_columns is not None
                else numeric.shape[1]
            )
        if not output_dim:
            raise ValueError(
                "output_dim is required when feature dimensionality cannot be inferred"
            )
        matrix, original_present, alignment = align_embeddings(
            values, vocab, int(output_dim), seed, feature_columns
        )
    else:
        raw = np.asarray(values, dtype=np.float32)
        if raw.ndim != 2:
            raise ValueError("gene feature matrix must be two-dimensional")
        names = vocab if gene_names is None and len(raw) == len(vocab) else gene_names
        if names is None or len(names) != len(raw):
            raise ValueError("gene_names must align with feature-matrix rows")
        table = pd.DataFrame(raw)
        table.insert(0, "gene_symbol", list(names))
        dimension = raw.shape[1] if output_dim is None else int(output_dim)
        matrix, original_present, alignment = align_embeddings(
            table, vocab, dimension, seed
        )
    if standardize and np.any(original_present):
        selected = matrix[original_present]
        matrix[original_present] = (
            selected - selected.mean(0, keepdims=True)
        ) / np.maximum(selected.std(0, keepdims=True), 1e-6)

    imputed = np.zeros(len(vocab), dtype=bool)
    neighbor_count = np.zeros(len(vocab), dtype=np.int64)
    if imputation_graph is not None and np.any(~original_present):
        if imputation_graph not in state["graphs"]:
            raise KeyError(
                f"imputation graph {imputation_graph!r} is not registered; "
                "build it first or pass imputation_graph=None"
            )
        graph = get_graph(result, imputation_graph)
        missing = np.flatnonzero(~original_present)
        observed = np.flatnonzero(original_present)
        neighborhood = graph[missing][:, observed].tocsr()
        neighbor_count[missing] = np.diff(neighborhood.indptr)
        weight_sum = np.asarray(neighborhood.sum(axis=1)).reshape(-1)
        usable = weight_sum > 0
        if np.any(usable):
            rows = missing[usable]
            matrix[rows] = (
                np.asarray(neighborhood[usable] @ matrix[observed], dtype=np.float32)
                / weight_sum[usable, None]
            )
            imputed[rows] = True
    present = original_present | imputed
    varm_key = f"{UNS_KEY}_{key_added}"
    present_key = f"{varm_key}_present"
    original_present_key = f"{varm_key}_original_present"
    imputed_key = f"{varm_key}_imputed"
    neighbor_count_key = f"{varm_key}_imputation_neighbor_count"
    result.varm[varm_key] = matrix.astype(np.float32)
    result.var[present_key] = present.astype(bool)
    result.var[original_present_key] = original_present.astype(bool)
    result.var[imputed_key] = imputed
    result.var[neighbor_count_key] = neighbor_count
    state["features"][key_added] = {
        "varm_key": varm_key,
        "present_key": present_key,
        "original_present_key": original_present_key,
        "imputed_key": imputed_key,
        "imputation_neighbor_count_key": neighbor_count_key,
        "metadata": {
            **alignment,
            **dict(metadata or {}),
            "standardized": bool(standardize),
            "imputation_graph": ""
            if imputation_graph is None
            else str(imputation_graph),
            "imputation_method": "none"
            if imputation_graph is None
            else "one_hop_weighted_mean",
        },
    }
    if verbose:
        summary = pd.DataFrame(
            {
                "item": [
                    "feature key",
                    "genes",
                    "dimensions",
                    "original embeddings",
                    "graph-imputed embeddings",
                    "usable embeddings",
                    "zero fallback rows",
                    "imputation graph",
                    "standardized",
                ],
                "value": [
                    key_added,
                    len(vocab),
                    matrix.shape[1],
                    int(original_present.sum()),
                    int(imputed.sum()),
                    int(present.sum()),
                    int((~present).sum()),
                    "None" if imputation_graph is None else imputation_graph,
                    bool(standardize),
                ],
            }
        )
        print("FusePert gene-feature registration")
        print(summary.to_string(index=False))
    return _finish(result, copy)


def get_gene_features(adata: ad.AnnData, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a full graph-vocabulary feature matrix and its coverage mask."""
    try:
        payload = _state(adata)["features"][key]
    except KeyError as error:
        raise KeyError(f"FusePert gene features {key!r} are not registered") from error
    # Support objects produced during development of the v1 schema while making
    # ``varm`` the authoritative, Scanpy-style location going forward.
    if "matrix" in payload:
        return np.asarray(payload["matrix"], np.float32), np.asarray(
            payload["present"], bool
        )
    return (
        np.asarray(adata.varm[payload["varm_key"]], np.float32),
        adata.var[payload["present_key"]].to_numpy(bool),
    )


def _edge_indices(values: pd.Series, index: Mapping[str, int], name: str) -> np.ndarray:
    if pd.api.types.is_integer_dtype(values):
        result = values.to_numpy(np.int64)
        if len(result) and (result.min() < 0 or result.max() >= len(index)):
            raise ValueError(f"{name} contains an out-of-range graph index")
        return result
    cleaned = values.map(clean_gene_symbol)
    mapped = cleaned.map(index)
    if mapped.isna().any():
        missing = sorted(set(cleaned[mapped.isna()]))[:20]
        raise ValueError(
            f"{name} contains genes outside the graph vocabulary: {missing}"
        )
    return mapped.to_numpy(np.int64)


def add_graph(
    adata: ad.AnnData,
    edges: pd.DataFrame | None = None,
    *,
    adjacency: sparse.spmatrix | np.ndarray | None = None,
    key_added: str,
    source_name: str | None = None,
    source_key: str = "source",
    target_key: str = "target",
    weight_key: str = "weight",
    binary: bool = True,
    metadata: Mapping[str, Any] | None = None,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Store one full graph in ``varp`` and its metadata in ``uns``."""
    result = _target(adata, copy)
    state = _state(result)
    symbols = _graph_symbols(result)
    num_nodes = len(symbols)
    if (edges is None) == (adjacency is None):
        raise ValueError("provide exactly one of edges or adjacency")
    if edges is not None:
        required = {source_key, target_key}
        if not required.issubset(edges):
            raise KeyError(f"edge table requires columns {sorted(required)}")
        gene_to_index = {symbol: index for index, symbol in enumerate(symbols)}
        source = _edge_indices(edges[source_key], gene_to_index, source_key)
        target = _edge_indices(edges[target_key], gene_to_index, target_key)
        weight = (
            pd.to_numeric(edges[weight_key], errors="raise").to_numpy(np.float32)
            if weight_key in edges
            else np.ones(len(edges), np.float32)
        )
        canonical = canonical_edges(source, target, weight)
        source = canonical.source.to_numpy(np.int64)
        target = canonical.target.to_numpy(np.int64)
        weight = canonical.weight.to_numpy(np.float32)
        rows = np.concatenate((source, target))
        columns = np.concatenate((target, source))
        values = np.concatenate((weight, weight))
        matrix = sparse.coo_matrix(
            (values, (rows, columns)), shape=(num_nodes, num_nodes)
        ).tocsr()
    else:
        matrix = sparse.csr_matrix(adjacency, dtype=np.float32)
        if matrix.shape != (num_nodes, num_nodes):
            raise ValueError(f"adjacency must have shape {(num_nodes, num_nodes)}")
        matrix = matrix.maximum(matrix.T)
        matrix.setdiag(0)
        matrix.eliminate_zeros()
        upper = sparse.triu(matrix, k=1).tocoo()
        source, target, weight = upper.row, upper.col, upper.data.astype(np.float32)
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("graph weights must be finite and non-negative")
    if binary:
        matrix.data[:] = 1.0
        weight = np.ones_like(weight, dtype=np.float32)
    varp_key = f"{UNS_KEY}_{key_added}"
    payload = {
        "varp_key": varp_key,
        "source_name": str(source_name or key_added),
        "num_edges": int(len(source)),
        "binary": bool(binary),
        "metadata": dict(metadata or {}),
    }
    state["graphs"][key_added] = payload
    result.varp[varp_key] = matrix.astype(np.float32)
    if verbose:
        degree = np.asarray(matrix.getnnz(axis=1)).reshape(-1)
        summary = pd.DataFrame(
            {
                "item": [
                    "graph key",
                    "source",
                    "nodes",
                    "undirected edges",
                    "connected nodes",
                    "isolated nodes",
                    "mean degree",
                    "binary",
                ],
                "value": [
                    key_added,
                    payload["source_name"],
                    num_nodes,
                    len(source),
                    int((degree > 0).sum()),
                    int((degree == 0).sum()),
                    float(degree.mean()) if len(degree) else 0.0,
                    bool(binary),
                ],
            }
        )
        print(f"FusePert graph registration: {key_added}")
        print(summary.to_string(index=False))
    return _finish(result, copy)


def get_graph(adata: ad.AnnData, key: str) -> sparse.csr_matrix:
    """Return one full graph in the registered graph-vocabulary order."""
    try:
        payload = _state(adata)["graphs"][key]
    except KeyError as error:
        raise KeyError(f"FusePert graph {key!r} is not registered") from error
    graph = payload.get("connectivities")
    if graph is None:
        graph = adata.varp[payload["varp_key"]]
    return sparse.csr_matrix(graph, dtype=np.float32)


def graph_keys(adata: ad.AnnData) -> list[str]:
    """List registered full-graph keys in insertion order."""
    return list(_state(adata)["graphs"])


def graph_summary(
    adata: ad.AnnData,
    keys: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize registered graphs without assuming a dataset or resource set."""
    selected = graph_keys(adata) if keys is None else list(keys)
    records: list[dict[str, Any]] = []
    state = _state(adata)
    for key in selected:
        graph = get_graph(adata, key)
        degree = np.asarray(graph.getnnz(axis=1)).reshape(-1)
        metadata = state["graphs"][key]
        records.append(
            {
                "key": str(key),
                "source": str(metadata["source_name"]),
                "nodes": int(graph.shape[0]),
                "undirected_edges": int(sparse.triu(graph, k=1).nnz),
                "connected_nodes": int((degree > 0).sum()),
                "isolated_nodes": int((degree == 0).sum()),
                "mean_degree": float(degree.mean()) if len(degree) else 0.0,
                "binary": bool(metadata["binary"]),
            }
        )
    return pd.DataFrame.from_records(records)


def assert_binary_graphs(
    adata: ad.AnnData,
    keys: Sequence[str] | None = None,
) -> None:
    """Raise when any selected registered graph contains a non-binary edge."""
    selected = graph_keys(adata) if keys is None else list(keys)
    for key in selected:
        values = get_graph(adata, key).data
        if not np.all(values == 1):
            raise ValueError(f"registered graph {key!r} is not binary")


def neighbors_graph(
    adata: ad.AnnData,
    *,
    feature_key: str,
    key_added: str,
    n_neighbors: int = 20,
    threshold: float = 0.0,
    mutual: bool = True,
    binary: bool = True,
    source_name: str | None = None,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Build a cosine kNN graph from registered full-vocabulary features."""
    result = _target(adata, copy)
    features, present = get_gene_features(result, feature_key)
    edges = cosine_knn_edges(
        features, present, n_neighbors, threshold=threshold, mutual=mutual
    )
    add_graph(
        result,
        edges,
        key_added=key_added,
        source_name=source_name or feature_key,
        binary=binary,
        metadata={
            "method": "cosine_knn",
            "feature_key": feature_key,
            "n_neighbors": int(n_neighbors),
            "threshold": float(threshold),
            "mutual": bool(mutual),
            "binary": bool(binary),
        },
        verbose=verbose,
    )
    return _finish(result, copy)


def depmap_graph(
    adata: ad.AnnData,
    gene_effect: pd.DataFrame,
    *,
    model_key: str | None = None,
    key_added: str = "depmap",
    feature_key: str = "depmap_dependency_profile",
    topk: int = 20,
    threshold: float = 0.0,
    mutual: bool = False,
    min_model_coverage: float = 0.80,
    min_profile_std: float = 1e-6,
    binary: bool = False,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Build a DepMap graph from user-loaded model-by-gene Chronos effects.

    Gene columns such as ``TP53 (7157)`` are mapped to symbols. Low-coverage
    profiles are removed, remaining NaNs are filled by the within-gene median,
    and every gene is standardized across models. Cosine similarity therefore
    equals Pearson correlation across cell-line dependency profiles.
    """
    if not isinstance(gene_effect, pd.DataFrame) or gene_effect.empty:
        raise ValueError("gene_effect must be a non-empty pandas DataFrame")
    if int(topk) != topk or topk <= 0:
        raise ValueError("topk must be a positive integer")
    if not np.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("threshold must be finite and between 0 and 1")
    if not 0.0 <= min_model_coverage <= 1.0:
        raise ValueError("min_model_coverage must be between 0 and 1")
    if not np.isfinite(min_profile_std) or min_profile_std < 0:
        raise ValueError("min_profile_std must be finite and non-negative")

    result = _target(adata, copy)
    vocab = _graph_symbols(result)
    if model_key is None:
        model_key = next(
            (column for column in ("ModelID", "Unnamed: 0") if column in gene_effect),
            None,
        )
    if model_key is not None and model_key not in gene_effect:
        raise KeyError(f"model_key {model_key!r} does not exist in gene_effect")
    raw_gene_columns = [column for column in gene_effect.columns if column != model_key]
    first_column: dict[str, Any] = {}
    duplicate_count: dict[str, int] = {}
    for column in raw_gene_columns:
        symbol = clean_gene_symbol(column)
        if not symbol:
            continue
        duplicate_count[symbol] = duplicate_count.get(symbol, 0) + 1
        first_column.setdefault(symbol, column)
    matched_symbols = [symbol for symbol in vocab if symbol in first_column]
    if len(matched_symbols) <= int(topk):
        raise ValueError(
            "not enough DepMap genes in the graph vocabulary for requested topk"
        )

    raw = (
        gene_effect[[first_column[symbol] for symbol in matched_symbols]]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(dtype=np.float32, copy=True)
        .T
    )
    coverage = np.mean(np.isfinite(raw), axis=1)
    raw_std = np.nanstd(raw, axis=1)
    retained = (
        (coverage >= float(min_model_coverage))
        & np.isfinite(raw_std)
        & (raw_std >= float(min_profile_std))
    )
    if int(retained.sum()) <= int(topk):
        raise ValueError(
            "not enough DepMap profiles remain after coverage/variance filtering"
        )
    retained_symbols = np.asarray(matched_symbols, dtype=str)[retained]
    profiles = raw[retained].copy()
    medians = np.nanmedian(profiles, axis=1)
    missing_row, missing_column = np.where(~np.isfinite(profiles))
    profiles[missing_row, missing_column] = medians[missing_row]
    profiles -= profiles.mean(axis=1, keepdims=True)
    profiles /= np.maximum(profiles.std(axis=1, keepdims=True), 1e-6)
    if not np.isfinite(profiles).all():
        raise ValueError("DepMap preprocessing produced non-finite profiles")

    set_gene_features(
        result,
        profiles,
        gene_names=retained_symbols,
        key_added=feature_key,
        output_dim=profiles.shape[1],
        standardize=False,
        imputation_graph=None,
        metadata={
            "feature_type": "depmap_chronos_dependency_profile",
            "num_models": int(profiles.shape[1]),
            "min_model_coverage": float(min_model_coverage),
            "missing_policy": "filter_low_coverage_then_within_gene_median",
            "profile_scaling": "row_center_and_standardize_across_models",
            "external_perturbation_prior": True,
        },
        verbose=False,
    )
    aligned, present = get_gene_features(result, feature_key)
    edges = cosine_knn_edges(
        aligned, present, int(topk), threshold=float(threshold), mutual=mutual
    )
    add_graph(
        result,
        edges,
        key_added=key_added,
        source_name="depmap_chronos",
        binary=binary,
        metadata={
            "method": "depmap_chronos_correlation_knn",
            "feature_key": feature_key,
            "metric": "Pearson-equivalent cosine after row standardization",
            "num_models": int(profiles.shape[1]),
            "topk": int(topk),
            "threshold": float(threshold),
            "mutual": bool(mutual),
            "min_model_coverage": float(min_model_coverage),
            "min_profile_std": float(min_profile_std),
            "external_perturbation_prior": True,
        },
        verbose=verbose,
    )
    if verbose:
        summary = pd.DataFrame(
            {
                "item": [
                    "models",
                    "raw gene columns",
                    "cleaned duplicate symbols",
                    "genes matched to adata.var",
                    "profiles passing QC",
                    "profiles removed by QC",
                    "minimum model coverage",
                    "profile scaling",
                ],
                "value": [
                    gene_effect.shape[0],
                    len(raw_gene_columns),
                    sum(count > 1 for count in duplicate_count.values()),
                    len(matched_symbols),
                    int(retained.sum()),
                    int((~retained).sum()),
                    float(min_model_coverage),
                    "center + z-score across models",
                ],
            }
        )
        print("\nDepMap graph construction")
        print(summary.to_string(index=False))
    return _finish(result, copy)


def go_graph(
    adata: ad.AnnData,
    gene2go: Mapping[str, Sequence[str]],
    *,
    key_added: str = "go",
    topk: int = 30,
    threshold: float = 0.0,
    min_term_size: int = 2,
    max_term_size: int = 500,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Build and register a positive GO-term Jaccard top-k-union graph."""
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("GO Jaccard threshold must be finite and between 0 and 1")
    result = _target(adata, copy)
    normalized = {clean_gene_symbol(key): value for key, value in gene2go.items()}
    edges = go_jaccard_edges(
        normalized,
        _graph_symbols(result),
        min_term_size=min_term_size,
        max_term_size=max_term_size,
        topk=topk,
        threshold=float(threshold),
    )
    add_graph(
        result,
        edges,
        key_added=key_added,
        source_name="go",
        binary=True,
        metadata={
            "method": "go_term_jaccard",
            "topk": int(topk),
            "minimum_jaccard_exclusive": float(threshold),
            "threshold_operator": ">",
            "min_term_size": int(min_term_size),
            "max_term_size": int(max_term_size),
        },
        verbose=verbose,
    )
    return _finish(result, copy)


def string_graph(
    adata: ad.AnnData,
    links: pd.DataFrame,
    *,
    source_key: str,
    target_key: str,
    score_key: str,
    key_added: str = "string",
    minimum_score: float = 700.0,
    score_scale: float = 1000.0,
    topk: int = 30,
    verbose: bool = True,
    copy: bool = False,
) -> ad.AnnData | None:
    """Build STRING-like graph from a user-loaded, gene-symbol edge table."""
    result = _target(adata, copy)
    symbols = _graph_symbols(result)
    index = {symbol: position for position, symbol in enumerate(symbols)}
    left_symbol = links[source_key].map(clean_gene_symbol)
    right_symbol = links[target_key].map(clean_gene_symbol)
    left, right = left_symbol.map(index), right_symbol.map(index)
    scores = pd.to_numeric(links[score_key], errors="raise")
    valid = left.notna() & right.notna() & (scores >= minimum_score)
    if not valid.any():
        raise ValueError("no STRING edges remain after vocabulary and score filtering")
    edges = canonical_edges(
        left[valid].to_numpy(np.int64),
        right[valid].to_numpy(np.int64),
        scores[valid].to_numpy(np.float32) / float(score_scale),
    )
    edges = topk_union(
        edges,
        topk,
        threshold=float(minimum_score) / float(score_scale) - 1e-7,
        mutual=False,
    )
    add_graph(
        result,
        edges,
        key_added=key_added,
        source_name="string",
        binary=True,
        metadata={
            "method": "string_score_topk_union",
            "minimum_score": float(minimum_score),
            "score_scale": float(score_scale),
            "topk": int(topk),
        },
        verbose=verbose,
    )
    return _finish(result, copy)


def compute_control_profiles(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    broadcast: bool = False,
    copy: bool = False,
) -> ad.AnnData | None:
    """Compute same-batch controls over the unified training-output space."""
    result = _target(adata, copy)
    state = _state(result)
    batch = result.obs[f"{OBS_PREFIX}batch_index"].to_numpy(np.int64)
    perturbed = result.obs[f"{OBS_PREFIX}is_perturbed"].to_numpy(bool)
    positions = _training_output_positions(result)
    expression = _matrix(result, layer)[:, positions]
    levels = np.asarray(state["setup"]["batch_levels"], dtype=str)
    means = np.zeros((len(levels), len(positions)), dtype=np.float32)
    counts = np.zeros(len(levels), dtype=np.int64)
    for code in range(len(levels)):
        rows = (batch == code) & ~perturbed
        counts[code] = int(rows.sum())
        if counts[code]:
            means[code] = dense_float32(expression[rows]).mean(0)
    used = np.unique(batch[perturbed])
    if len(used) and np.any(counts[used] == 0):
        missing = levels[used[counts[used] == 0]].tolist()
        raise ValueError(f"perturbed batches without control cells: {missing}")
    state["controls"] = {
        "batch_levels": levels,
        "mean_expression": means,
        "num_control_cells": counts,
        "layer": "X" if layer is None else str(layer),
        "positions": positions,
        "space": "training_output",
    }
    if broadcast:
        result.obsm[f"{UNS_KEY}_control_expression"] = means[batch]
    return _finish(result, copy)


def compute_library_size(
    adata: ad.AnnData,
    *,
    counts_layer: str | None = None,
    key_added: str = f"{OBS_PREFIX}library_size",
    copy: bool = False,
) -> ad.AnnData | None:
    """Store per-cell count exposure before subsetting to the model gene space.

    Call this on the original count matrix before :func:`select_gene_space` when
    the NB exposure should use every measured input gene.
    """
    result = _target(adata, copy)
    counts = _matrix(result, counts_layer)
    total = np.asarray(counts.sum(axis=1)).reshape(-1).astype(np.float32)
    if not np.isfinite(total).all() or np.any(total <= 0):
        raise ValueError("library sizes must be finite and positive")
    result.obs[key_added] = total
    return _finish(result, copy)


def normalize_expression(
    adata: ad.AnnData,
    *,
    counts_layer: str = "counts",
    library_size_key: str = f"{OBS_PREFIX}library_size",
    target_sum: float = 4000.0,
    layer_added: str | None = None,
    copy: bool = False,
) -> ad.AnnData | None:
    """Normalize/log1p counts using a previously stored full-library exposure."""
    result = _target(adata, copy)
    if counts_layer not in result.layers:
        raise KeyError(f"adata.layers[{counts_layer!r}] does not exist")
    if library_size_key not in result.obs:
        raise KeyError(f"adata.obs[{library_size_key!r}] does not exist")
    if target_sum <= 0:
        raise ValueError("target_sum must be positive")
    library = result.obs[library_size_key].to_numpy(np.float32)
    scale = target_sum / np.maximum(library, 1.0)
    counts = result.layers[counts_layer]
    if sparse.issparse(counts):
        normalized = (
            sparse.csr_matrix(counts, dtype=np.float32).multiply(scale[:, None]).tocsr()
        )
        normalized.data = np.log1p(normalized.data).astype(np.float32)
    else:
        normalized = np.log1p(np.asarray(counts, np.float32) * scale[:, None]).astype(
            np.float32
        )
    if layer_added is None:
        result.X = normalized
    else:
        result.layers[layer_added] = normalized
    result.uns.setdefault(UNS_KEY, {"schema_version": SCHEMA_VERSION})[
        "normalization"
    ] = {
        "counts_layer": str(counts_layer),
        "library_size_key": str(library_size_key),
        "target_sum": float(target_sum),
        "log1p": True,
        "destination": "X" if layer_added is None else str(layer_added),
    }
    return _finish(result, copy)


def aggregate_perturbations(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    context_key: str | None = None,
    split_scope: str = "gene",
    copy: bool = False,
) -> ad.AnnData | None:
    """Aggregate batch-matched responses, optionally separately by gene and context.

    split_scope="gene" requires one split per target across contexts.
    split_scope="context" permits different splits for a gene in different contexts,
    while requiring exactly one split per gene/context pair. Each
    registered control-matching batch must belong to one context. Model target indices
    continue to refer to genes; only supervision/evaluation sample indices are expanded.
    """
    if split_scope not in {"gene", "context"}:
        raise ValueError("split_scope must be gene or context")
    if split_scope == "context" and context_key is None:
        raise ValueError("context split_scope requires context_key")
    result = _target(adata, copy)
    state = _state(result)
    if "controls" not in state:
        raise ValueError("run fusepert.pp.compute_control_profiles first")
    positions = _training_output_positions(result)
    expression = _matrix(result, layer)[:, positions]
    perturbation = result.obs[f"{OBS_PREFIX}perturbation"].astype(str).to_numpy()
    perturbed = result.obs[f"{OBS_PREFIX}is_perturbed"].to_numpy(bool)
    batch = result.obs[f"{OBS_PREFIX}batch_index"].to_numpy(np.int64)
    control_mean = np.asarray(state["controls"]["mean_expression"], dtype=np.float32)
    contexts = np.full(result.n_obs, "", dtype=object)
    if context_key is not None:
        if context_key not in result.obs or result.obs[context_key].isna().any():
            raise ValueError("context_key must identify a non-null observation column")
        contexts = result.obs[context_key].to_numpy(str)
        if np.any(contexts == "") or any("@@" in x for x in contexts):
            raise ValueError("contexts must be non-empty and may not contain '@@'")
        if any("@@" in x for x in perturbation[perturbed]):
            raise ValueError("perturbation names may not contain '@@'")
        for code in np.unique(batch):
            if len(np.unique(contexts[batch == code])) != 1:
                raise ValueError(
                    "control-matching batches must include context in setup_anndata(batch_key=...)"
                )
        split_column = f"{OBS_PREFIX}split"
        if split_scope == "gene" and split_column in result.obs:
            split_counts = (
                result.obs.loc[perturbed]
                .groupby(f"{OBS_PREFIX}perturbation", observed=True)[split_column]
                .nunique()
            )
            if (split_counts > 1).any():
                raise ValueError(
                    "a target gene must use the same split across all contexts"
                )
    groups = sorted(set(zip(perturbation[perturbed], contexts[perturbed])))
    targets = [target for target, _ in groups]
    sample_index = np.full(result.n_obs, -1, dtype=np.int64)
    target_expression = np.zeros((len(targets), len(positions)), dtype=np.float32)
    target_control = np.zeros_like(target_expression)
    cell_count = np.zeros(len(targets), dtype=np.int64)
    split_values: list[str] = []
    split_column = f"{OBS_PREFIX}split"
    for index, (target, context) in enumerate(groups):
        rows = perturbed & (perturbation == target) & (contexts == context)
        sample_index[rows] = index
        cell_count[index] = int(rows.sum())
        target_expression[index] = dense_float32(expression[rows]).mean(0)
        target_control[index] = control_mean[batch[rows]].mean(0)
        if split_column in result.obs:
            local_splits = np.unique(result.obs.loc[rows, split_column].astype(str))
            if len(local_splits) != 1:
                raise ValueError(f"perturbation {target!r} occurs in multiple splits")
            split_values.append(str(local_splits[0]))
    result.obs[f"{OBS_PREFIX}sample_index"] = sample_index
    graph_symbols = _graph_symbols(result)
    graph_index = {symbol: index for index, symbol in enumerate(graph_symbols)}
    readout_symbols = np.asarray(state["gene_space"]["readout_gene_symbols"], dtype=str)
    readout_index = {symbol: index for index, symbol in enumerate(readout_symbols)}
    output_symbols = np.asarray(
        state["gene_space"]["training_output_gene_symbols"], dtype=str
    )
    output_index = {symbol: index for index, symbol in enumerate(output_symbols)}
    state["aggregates"] = {
        "perturbations": np.asarray(targets, dtype=str),
        "perturbation_expression": target_expression,
        "control_expression": target_control,
        "observed_delta": target_expression - target_control,
        "num_cells": cell_count,
        "perturbation_index": np.asarray(
            [graph_index[target] for target in targets], np.int64
        ),
        "perturbation_readout_index": np.asarray(
            [readout_index.get(target, -1) for target in targets], np.int64
        ),
        "perturbation_output_index": np.asarray(
            [output_index.get(target, -1) for target in targets], np.int64
        ),
        "training_output_positions": positions,
        "evaluation_output_indices": np.asarray(
            state["gene_space"]["evaluation_output_indices"], dtype=np.int64
        ),
        "split": np.asarray(split_values, dtype=str)
        if split_values
        else np.asarray([], dtype=str),
        "layer": "X" if layer is None else str(layer),
    }
    if context_key is not None:
        sample_ids = np.asarray(
            [f"{target}@@{context}" for target, context in groups], dtype=str
        )
        state["aggregates"].update(
            {
                "context_key": context_key,
                "contexts": np.asarray([context for _, context in groups], dtype=str),
                "sample_ids": sample_ids,
            }
        )
        result.obs[f"{OBS_PREFIX}context"] = contexts
        result.obs[f"{OBS_PREFIX}sample_id"] = np.where(
            perturbed,
            np.asarray(
                [
                    f"{target}@@{context}"
                    for target, context in zip(perturbation, contexts)
                ]
            ),
            "",
        )
    return _finish(result, copy)


def validate_anndata(adata: ad.AnnData) -> dict[str, int]:
    """Validate the FusePert AnnData contract and return a compact summary."""
    state = _state(adata)
    symbols = _graph_symbols(adata)
    positions = _readout_positions(adata)
    if len(symbols) != adata.n_vars:
        raise ValueError("graph vocabulary must align one-to-one with adata.var")
    expected = np.flatnonzero(
        adata.var[f"{OBS_PREFIX}expression_readout"].to_numpy(bool)
    )
    if not np.array_equal(positions, expected):
        raise ValueError("readout positions do not match adata.var annotations")
    output_positions = _training_output_positions(adata)
    expected_output = np.flatnonzero(
        adata.var[f"{OBS_PREFIX}training_output"].to_numpy(bool)
    )
    if not np.array_equal(output_positions, expected_output):
        raise ValueError("training-output positions do not match adata.var annotations")
    evaluation_output_indices = np.asarray(
        state["gene_space"]["evaluation_output_indices"], dtype=np.int64
    )
    if evaluation_output_indices.shape != (len(positions),) or not np.array_equal(
        output_positions[evaluation_output_indices], positions
    ):
        raise ValueError(
            "evaluation-output indices do not recover the primary readouts"
        )
    if "controls" in state:
        controls = np.asarray(state["controls"]["mean_expression"])
        if controls.shape[1:] != (len(output_positions),):
            raise ValueError("control profiles do not use the training-output space")
    if "aggregates" in state:
        aggregates = state["aggregates"]
        for key in ("perturbation_expression", "control_expression", "observed_delta"):
            if np.asarray(aggregates[key]).shape[1:] != (len(output_positions),):
                raise ValueError(
                    f"aggregate {key!r} does not use the training-output space"
                )
    for key in state["features"]:
        matrix, present = get_gene_features(adata, key)
        if matrix.shape[0] != len(symbols) or present.shape != (len(symbols),):
            raise ValueError(
                f"feature matrix {key!r} is not aligned to the graph vocabulary"
            )
    for key in state["graphs"]:
        if get_graph(adata, key).shape != (len(symbols), len(symbols)):
            raise ValueError(f"graph {key!r} is not aligned to the graph vocabulary")
    return {
        "num_cells": int(adata.n_obs),
        "num_readouts": int(len(positions)),
        "num_training_outputs": int(len(output_positions)),
        "num_auxiliary_outputs": int(len(output_positions) - len(positions)),
        "num_graph_genes": int(len(symbols)),
        "num_features": int(len(state["features"])),
        "num_graphs": int(len(state["graphs"])),
    }


__all__ = [
    "UNS_KEY",
    "SCHEMA_VERSION",
    "add_graph",
    "aggregate_perturbations",
    "compute_control_profiles",
    "compute_library_size",
    "configure_training_outputs",
    "depmap_graph",
    "get_gene_features",
    "get_graph",
    "go_graph",
    "graph_summary",
    "graph_keys",
    "assert_binary_graphs",
    "match_gene_identifiers",
    "neighbors_graph",
    "normalize_expression",
    "select_gene_space",
    "set_gene_features",
    "setup_anndata",
    "string_graph",
    "validate_anndata",
]
