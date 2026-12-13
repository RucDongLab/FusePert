"""AnnData preprocessing for controls, single targets and unordered gene pairs.

Target indices live in obsm as [N, 2] arrays padded with -1. The
single-target observation-index columns are not created.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .. import pp as _single
from .._pp_core import (
    OBS_PREFIX,
    SCHEMA_VERSION,
    UNS_KEY,
    _finish,
    _graph_symbols,
    _matrix,
    _print_setup_summary,
    _readout_positions,
    _target,
    _training_output_positions,
    _zero_gene_extension,
)
from .._pp_core import (
    _state as _base_state,
)
from ..pp import (
    add_graph,
    assert_binary_graphs,
    compute_control_profiles,
    compute_library_size,
    depmap_graph,
    get_gears_gene_set,
    get_gene_features,
    get_graph,
    go_graph,
    graph_keys,
    graph_summary,
    match_gene_identifiers,
    neighbors_graph,
    normalize_expression,
    set_gene_features,
    string_graph,
)
from ..preprocessing.common import clean_gene_symbol, dense_float32
from ._contract import COMBINATION_ID, MAX_TARGETS

__all__ = [
    "OBS_PREFIX",
    "SCHEMA_VERSION",
    "UNS_KEY",
    "add_graph",
    "aggregate_perturbations",
    "assert_binary_graphs",
    "canonical_condition",
    "compute_control_profiles",
    "compute_library_size",
    "configure_training_outputs",
    "depmap_graph",
    "get_gears_gene_set",
    "get_gene_features",
    "get_graph",
    "go_graph",
    "graph_keys",
    "graph_summary",
    "match_gene_identifiers",
    "neighbors_graph",
    "normalize_expression",
    "select_gene_space",
    "set_gene_features",
    "setup_anndata",
    "string_graph",
    "validate_anndata",
]


def canonical_condition(
    value: Any,
    control_labels: Sequence[str] = (
        "CTRL",
        "CONTROL",
        "NON-TARGETING",
        "NON_TARGETING",
        "NTC",
    ),
) -> str:
    """Canonicalize '+' separated targets; controls -> '', A+A -> A, B+A -> A+B.

    Missing/empty labels are errors, not implicitly controls. Add dataset-specific
    negative-control labels explicitly. Hyphens in gene symbols are preserved.
    """
    if pd.isna(value) or not str(value).strip():
        raise ValueError("missing perturbation label; supply an explicit control label")
    controls = {clean_gene_symbol(label) for label in control_labels}
    parts = [clean_gene_symbol(part) for part in str(value).split("+")]
    if any(not part for part in parts):
        raise ValueError(f"empty target in condition: {value!r}")
    targets = sorted(set(parts) - controls)
    if len(targets) > MAX_TARGETS:
        raise ValueError(f"at most two distinct targets are supported: {value!r}")
    return "+".join(targets)


def _parse_condition(value, control_labels):
    return canonical_condition(value, control_labels) or None


def _indices(conditions, index):
    # Parse each unique condition once, even for datasets with millions of cells.
    codes, unique = pd.factorize(np.asarray(conditions, dtype=str), sort=False)
    result = np.full((len(unique), MAX_TARGETS), -1, dtype=np.int64)
    for row, condition in enumerate(unique):
        genes = str(condition).split("+") if condition else []
        if len(genes) > MAX_TARGETS:
            raise ValueError("at most two target slots are supported")
        for slot, gene in enumerate(genes):
            result[row, slot] = index.get(gene, -1)
    return result[codes]


def _state(adata):
    state = _base_state(adata)
    if state.get("combinatorial", {}).get("combination_id") != COMBINATION_ID:
        raise ValueError("run fusepert.combinatorial.pp.setup_anndata first")
    if state["combinatorial"].get("max_targets") != MAX_TARGETS:
        raise ValueError("unsupported combinatorial target count")
    return state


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
    HVG and every measured target in single-gene or dual-gene conditions. When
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
    targets = {gene for value in parsed.dropna() for gene in str(value).split("+")}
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
    targets = sorted(
        {gene for value in perturbations[is_perturbed] for gene in value.split("+")}
    )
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
    for suffix, index in (
        ("index", graph_index),
        ("readout_index", readout_index),
        ("output_index", readout_index),
    ):
        key = f"{OBS_PREFIX}perturbation_{suffix}"
        result.obs.drop(columns=[key], errors="ignore", inplace=True)
        result.obsm[key] = _indices(perturbations, index)
    result.obs[f"{OBS_PREFIX}batch"] = batch_labels
    result.obs[f"{OBS_PREFIX}batch_index"] = batch_codes.astype(np.int64)
    if split_key is not None:
        if split_key not in result.obs:
            raise KeyError(f"adata.obs[{split_key!r}] does not exist")
        split = result.obs[split_key].astype(str)
        result.obs[f"{OBS_PREFIX}split"] = split.to_numpy(dtype=str)

    result.uns[UNS_KEY] = {
        "schema_version": SCHEMA_VERSION,
        "combinatorial": {"combination_id": COMBINATION_ID, "max_targets": MAX_TARGETS},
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
            "num_graph_genes": len(graph_symbols),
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
    validate_anndata(result)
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
    result.var[f"{OBS_PREFIX}training_output"] = output
    result.obsm[f"{OBS_PREFIX}perturbation_output_index"] = _indices(
        perturbation, symbol_to_output
    )
    state["gene_space"].update(
        {
            "training_output_gene_symbols": output_symbols,
            "training_output_positions": output_positions,
            "evaluation_output_indices": evaluation_output_indices,
            "num_training_outputs": len(output_positions),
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


def aggregate_perturbations(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    context_key: str | None = None,
    copy: bool = False,
) -> ad.AnnData | None:
    """Aggregate batch-matched responses, optionally separately by condition and context.

    With contexts, the same target must have one split across all contexts, and each
    registered control-matching batch must belong to one context. Model target indices
    continue to refer to genes; only supervision/evaluation sample indices are expanded.
    """
    result = _target(adata, copy)
    validate_anndata(result)
    state = _state(result)
    if "controls" not in state:
        raise ValueError("run fusepert.combinatorial.pp.compute_control_profiles first")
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
        if split_column in result.obs:
            split_counts = (
                result.obs.loc[perturbed]
                .groupby(f"{OBS_PREFIX}perturbation", observed=True)[split_column]
                .nunique()
            )
            if (split_counts > 1).any():
                raise ValueError(
                    "a perturbation condition must use the same split across all contexts"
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
        "perturbation_index": _indices(targets, graph_index),
        "perturbation_readout_index": _indices(targets, readout_index),
        "perturbation_output_index": _indices(targets, output_index),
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
    """Validate the separate target contract and prevent condition-level split leakage."""
    state = _state(adata)
    summary = _single.validate_anndata(adata)
    conditions = adata.obs[f"{OBS_PREFIX}perturbation"].to_numpy(str)
    # Stored controls are empty strings, unlike user-supplied input labels.
    unique_conditions = pd.unique(conditions)
    if any(
        value and canonical_condition(value, control_labels=()) != value
        for value in unique_conditions
    ):
        raise ValueError("stored perturbation conditions are not canonical")
    if not np.array_equal(
        conditions != "", adata.obs[f"{OBS_PREFIX}is_perturbed"].to_numpy(bool)
    ):
        raise ValueError("perturbation labels and mask disagree")
    spaces = {
        "index": "graph_gene_symbols",
        "readout_index": "readout_gene_symbols",
        "output_index": "training_output_gene_symbols",
    }
    for suffix, space in spaces.items():
        index = {str(gene): i for i, gene in enumerate(state["gene_space"][space])}
        key = f"{OBS_PREFIX}perturbation_{suffix}"
        expected = _indices(conditions, index)
        if key not in adata.obsm or not np.array_equal(adata.obsm[key], expected):
            raise ValueError(f"invalid combinatorial target indices: {key}")
        if suffix == "index" and any(
            gene not in index
            for value in unique_conditions
            if value
            for gene in value.split("+")
        ):
            raise ValueError("perturbation target is absent from graph vocabulary")
        if "aggregates" in state:
            aggregate = state["aggregates"]
            expected_agg = _indices(aggregate["perturbations"], index)
            if not np.array_equal(aggregate[f"perturbation_{suffix}"], expected_agg):
                raise ValueError("aggregate target indices disagree with gene space")
    split_key = f"{OBS_PREFIX}split"
    if split_key in adata.obs:
        perturbed = adata.obs.loc[conditions != ""]
        splits = perturbed[split_key]
        if splits.isna().any() or splits.astype(str).isin(["", "nan", "None"]).any():
            raise ValueError("every perturbation cell requires a non-empty split")
        counts = perturbed.groupby(f"{OBS_PREFIX}perturbation", observed=True)[
            split_key
        ].nunique()
        if (counts > 1).any():
            raise ValueError(
                "a canonical perturbation condition occurs in multiple splits"
            )
    return summary
