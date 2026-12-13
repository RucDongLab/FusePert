"""Dataset adapters for scPerturb count matrices and perturbation metadata.

Input files are local, count-valued h5ad files. No downloading or implicit replacement
of data versions is performed. Biological context is kept separate from technical batch.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import re
from typing import Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split

from . import pp

FRANGIEH_STATES = {"Control": "Control", "Co-culture": "CoCulture", "IFNγ": "IFNg"}
ADAMSON_CONTROLS = ("62(mod)_pBA581", "63(mod)_pBA580", "Gal4-4(mod)_pBA582")


def add_frangieh_batch_metadata(
    adata: ad.AnnData, mapping_path: str | Path
) -> pd.DataFrame:
    """Attach verified 10x channel labels by exact CELL_n ID, without changing counts.

    The mapping's full barcode is CHANNEL.SEQUENCE. The original RNA metadata
    establishes suffix 1=Control, 2=IFNγ, 3=Co-culture (the import README reverses 2/3).
    Extra mapping rows are allowed for a subset AnnData; missing cells never are.
    """
    path = Path(mapping_path)
    mapping = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["Cell Name", "Cell Barcode"]
    if not set(required).issubset(mapping.columns):
        raise ValueError(f"batch mapping requires columns {required}")
    if not adata.obs_names.is_unique or mapping[required].eq("").any().any():
        raise ValueError("cell IDs must be unique and mapping values must not be empty")
    if any(mapping[key].duplicated().any() for key in required):
        raise ValueError("duplicate cell names or full barcodes in batch mapping")
    if not mapping["Cell Barcode"].str.fullmatch(r"[A-H][1-3]\.[ACGT]{16}").all():
        raise ValueError(
            "invalid Frangieh barcode; expected A1-H3 followed by . and 16 DNA bases"
        )
    missing = adata.obs_names.difference(mapping["Cell Name"])
    if len(missing):
        raise ValueError(
            f"batch mapping missing {len(missing)} cells: {missing[:10].tolist()}"
        )
    aligned = mapping.set_index("Cell Name").loc[adata.obs_names]
    barcodes = aligned["Cell Barcode"].to_numpy(str)
    batches = (
        aligned["Cell Barcode"].str.split(".", n=1, regex=False).str[0].to_numpy(str)
    )
    if "perturbation_2" not in adata.obs:
        raise ValueError("Frangieh batch verification requires obs['perturbation_2']")
    expected = (
        pd.Series(batches)
        .str[-1]
        .map({"1": "Control", "2": "IFNγ", "3": "Co-culture"})
        .to_numpy(str)
    )
    if not np.array_equal(expected, adata.obs["perturbation_2"].to_numpy(str)):
        raise ValueError(
            "batch mapping disagrees with Frangieh state: 1=Control, 2=IFNγ, 3=Co-culture"
        )
    for key, values in (("gem_well", batches), ("original_cell_barcode", barcodes)):
        if key in adata.obs and not np.array_equal(
            adata.obs[key].to_numpy(str), values
        ):
            raise ValueError(f"existing obs[{key!r}] disagrees with batch mapping")
    adata.obs["gem_well"] = batches
    adata.obs["original_cell_barcode"] = barcodes
    adata.uns["frangieh_batch_mapping"] = {
        "source_file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_mapping_cells": len(mapping),
        "n_matched_cells": adata.n_obs,
        "n_unused_mapping_cells": len(mapping) - adata.n_obs,
        "batch_policy": "original_barcode_prefix_10x_channel",
    }
    audit = pd.DataFrame(
        {
            "cell_id": adata.obs_names,
            "original_cell_barcode": barcodes,
            "gem_well": batches,
            "source_context": expected,
        }
    )
    return audit


def _clean(value) -> str:
    return str(value).strip().upper()


def read_scperturb_counts(
    path: str | Path, *, counts_layer: str | None = None
) -> ad.AnnData:
    """Read local raw counts, discard unused embeddings, and convert CSC to row-efficient CSR."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    source = ad.read_h5ad(path)
    if counts_layer is not None and counts_layer not in source.layers:
        raise KeyError(f"counts layer {counts_layer!r} does not exist")
    matrix = source.X if counts_layer is None else source.layers[counts_layer]
    counts = sparse.csr_matrix(matrix, dtype=np.float32)
    counts.eliminate_zeros()
    for start in range(0, len(counts.data), 1_000_000):
        values = counts.data[start : start + 1_000_000]
        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(np.abs(values - np.rint(values)) > 1e-5)
        ):
            raise ValueError(
                "selected expression matrix is not finite nonnegative integer counts; do not renormalize log data"
            )
    result = ad.AnnData(X=counts, obs=source.obs.copy(), var=source.var.copy())
    result.uns["source_file"] = str(path)
    result.uns["counts_source"] = (
        "X" if counts_layer is None else f"layers/{counts_layer}"
    )
    if not result.obs_names.is_unique:
        raise ValueError(
            "source cell IDs must be unique; resolve provenance before preparing data"
        )
    return result


def annotate_scperturb(
    adata: ad.AnnData,
    *,
    family: str,
    adamson_controls: Sequence[str] = ADAMSON_CONTROLS,
    technical_batch_key: str | None = None,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Interpret documented labels and return retained cells plus a full label audit.

    Adamson's guide suffixes are collapsed to their target gene. Its scPerturb nperts
    annotation is not used as a single-gene filter: guide labels contain underscores.
    Frangieh's perturbation='control' is a genetic control, whereas perturbation_2=
    'Control' is an environmental state and contains both perturbed and control cells.
    """
    if family not in {"adamson", "tian", "frangieh"}:
        raise ValueError("family must be adamson, tian or frangieh")
    if "perturbation" not in adata.obs:
        raise KeyError("expected scPerturb obs['perturbation']")
    labels = adata.obs["perturbation"].astype(str)
    controls = {"CONTROL", "CTRL", "NON-TARGETING", "NON_TARGETING", "NTC"}
    if family == "adamson":
        controls |= {_clean(x) for x in adamson_controls}
    parsed, reasons = [], []
    for value in labels:
        label = _clean(value)
        if label in controls:
            target, reason = "CTRL", "control"
        elif label in {
            "",
            "*",
            "NAN",
            "NONE",
            "NA",
            "UNASSIGNED",
            "MULTIPLE",
            "MULTIPLET",
            "MULTIPLETS",
        }:
            target, reason = "", "unassigned_or_multiplet"
        elif any(separator in label for separator in ("+", ";", ",", "|")):
            target, reason = "", "multiple_targets"
        else:
            target = (
                re.sub(r"_P(?:DS|BA)\d+$", "", label) if family == "adamson" else label
            )
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", target):
                raise ValueError(
                    f"unrecognized perturbation label {value!r}; supply an explicit mapping"
                )
            reason = "single_target"
        parsed.append(target)
        reasons.append(reason)
    obs = adata.obs.copy()
    obs["source_perturbation"] = labels.to_numpy(str)
    obs["fusepert_condition"] = parsed
    if family == "frangieh":
        if "perturbation_2" not in obs:
            raise KeyError("Frangieh scPerturb RNA requires obs['perturbation_2']")
        states = obs["perturbation_2"].astype(str)
        if set(states) != set(FRANGIEH_STATES):
            raise ValueError(
                f"expected the three Frangieh states {list(FRANGIEH_STATES)}, found {sorted(set(states))}"
            )
        obs["context"] = states.map(FRANGIEH_STATES).to_numpy(str)
    else:
        obs["context"] = "single_context"
    if family == "tian" and technical_batch_key is None:
        technical_batch_key = "batch"
    if technical_batch_key is not None:
        if technical_batch_key not in obs or obs[technical_batch_key].isna().any():
            raise ValueError(
                "specified technical batch column is missing or contains nulls"
            )
        obs["source_batch"] = obs[technical_batch_key].to_numpy(str)
        batch_basis = f"observed:{technical_batch_key}"
    else:
        obs["source_batch"] = "single_source"
        batch_basis = "technical_batch_unavailable_single_source"
    # State is always part of the matching key, including random-control sampling.
    obs["control_matching_batch"] = (
        obs["context"].astype(str) + "||" + obs["source_batch"].astype(str)
    )
    audit = pd.DataFrame(
        {
            "source_perturbation": labels.to_numpy(str),
            "target": parsed,
            "context": obs.context.to_numpy(str),
            "reason": reasons,
        }
    )
    audit = (
        audit.groupby(list(audit.columns), dropna=False, observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    keep = np.asarray(parsed) != ""
    result = ad.AnnData(
        X=adata.X[np.flatnonzero(keep)].copy(),
        obs=obs.loc[keep].copy(),
        var=adata.var.copy(),
    )
    result.uns.update(adata.uns)
    result.uns["batch_basis"] = batch_basis
    result.uns["dataset_family"] = family
    return result, audit


def _hgnc_table(path: str | Path):
    table = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    if not {"symbol", "hgnc_id"}.issubset(table.columns):
        raise ValueError("HGNC table requires symbol and hgnc_id")
    table["symbol"] = table.symbol.map(_clean)
    approved = table.set_index("symbol")
    aliases = {}
    for column in ("prev_symbol", "alias_symbol"):
        if column in table:
            for symbol, values in zip(table.symbol, table[column]):
                for value in values.split("|"):
                    if value:
                        aliases.setdefault(_clean(value), set()).add(symbol)

    def resolve(value):
        query = _clean(value)
        if query in approved.index:
            return query
        matches = aliases.get(query, set())
        return next(iter(matches)) if len(matches) == 1 else query

    return approved, resolve


def prepare_scperturb_gene_space(
    adata: ad.AnnData,
    *,
    hgnc_path: str | Path,
    num_readouts: int = 5000,
    readout_genes: Sequence[str] | None = None,
    context: str | None = None,
    split_seed: int = 42,
    fixed_split_file: str | Path | None = None,
    min_counts: int = 1,
    min_genes: int = 0,
    min_gene_cells: int = 3,
    min_gene_mean: float | None = None,
) -> tuple[ad.AnnData, dict[str, pd.DataFrame]]:
    """Build count/HVG/target axes and gene-held-out splits before normalization.

    A supplied fixed_split_file is used verbatim after canonical label/coverage
    checks; no random splitting runs in that branch. Without it, split_seed
    retains the generated gene-held-out split behavior.

    Frangieh HVGs and split assignments are applied to all three states BEFORE
    selecting an independent state, so all four workflows share readout genes and
    gene-level split assignments. Gene aliases mapping to one HGNC symbol are summed.
    When enabled, the mean-UMI filter is strict (mean > threshold) and limits HVG
    candidates. Perturbation targets retain their measured counts and output policy.
    """
    if num_readouts < 1 or min_counts < 0 or min_genes < 0 or min_gene_cells < 1:
        raise ValueError("invalid gene-space/QC settings")
    if min_gene_mean is not None and (
        not np.isfinite(min_gene_mean) or min_gene_mean < 0
    ):
        raise ValueError("min_gene_mean must be finite and nonnegative, or None")
    approved, resolve = _hgnc_table(hgnc_path)
    source_symbols = adata.var_names.to_numpy(str)
    canonical = np.asarray([resolve(gene) for gene in source_symbols], dtype=str)
    genes = pd.Index(sorted(set(canonical)))
    mapping = sparse.csr_matrix(
        (
            np.ones(len(canonical), dtype=np.float32),
            (np.arange(len(canonical)), genes.get_indexer(canonical)),
        ),
        shape=(len(canonical), len(genes)),
    )
    counts = sparse.csr_matrix(adata.X @ mapping, dtype=np.float32)
    counts.eliminate_zeros()
    obs = adata.obs.copy()
    obs["fusepert_condition"] = [
        "CTRL" if x == "CTRL" else resolve(x) for x in obs.fusepert_condition
    ]
    count_totals = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.diff(counts.indptr)
    keep = (count_totals >= min_counts) & (count_totals > 0) & (detected >= min_genes)
    qc_records = [{"reason": "count_or_gene_threshold", "n_cells": int((~keep).sum())}]
    counts, obs = counts[keep], obs.loc[keep].copy()
    if not len(obs):
        raise ValueError("no cells remain after QC")
    if context is not None and context not in set(obs.context):
        raise ValueError(f"unknown context {context!r}")
    detected_cells = np.asarray((counts > 0).sum(axis=0)).ravel()
    gene_means = (
        np.asarray(counts.sum(axis=0, dtype=np.float64)).ravel() / counts.shape[0]
    )
    passes_mean = (
        np.ones(len(genes), bool)
        if min_gene_mean is None
        else gene_means > min_gene_mean
    )
    eligible = (detected_cells >= min_gene_cells) & passes_mean
    if readout_genes is None:
        if eligible.sum() < num_readouts:
            raise ValueError(
                f"only {eligible.sum()} genes pass min_gene_cells={min_gene_cells} and "
                f"min_gene_mean={min_gene_mean}; need {num_readouts} readouts"
            )
        import scanpy as sc

        hvg_data = ad.AnnData(
            X=counts[:, eligible], var=pd.DataFrame(index=genes[eligible])
        )
        sc.pp.highly_variable_genes(
            hvg_data, flavor="seurat_v3", n_top_genes=num_readouts
        )
        readouts = hvg_data.var_names[hvg_data.var.highly_variable].to_numpy(str)
    else:
        readouts = np.asarray(list(map(resolve, readout_genes)), dtype=str)
    if len(readouts) != num_readouts or len(np.unique(readouts)) != num_readouts:
        raise ValueError("readout genes must be unique and match num_readouts")
    readout_positions = genes.get_indexer(readouts)
    if (readout_positions < 0).any():
        raise ValueError("a readout gene is not present in source counts")
    if min_gene_mean is not None and not eligible[readout_positions].all():
        raise ValueError(
            "provided readout genes do not pass the configured gene filters"
        )
    library = np.asarray(counts[:, readout_positions].sum(axis=1)).ravel()
    nonzero = library > 0
    qc_records.append(
        {"reason": "zero_readout_library", "n_cells": int((~nonzero).sum())}
    )
    counts, obs, library = counts[nonzero], obs.loc[nonzero].copy(), library[nonzero]
    obs["fusepert_library_size"] = library.astype(np.float32)
    targets = np.asarray(sorted(set(obs.fusepert_condition) - {"CTRL"}), dtype=str)
    if fixed_split_file is not None:
        from .splits import read_split, condition_mapping
        from .io import file_hash

        split_map = condition_mapping(read_split(fixed_split_file), targets)
        split_metadata = {
            "split_file_sha256": file_hash(fixed_split_file),
            "split_policy": "published_fixed_assignment",
        }
    else:
        if len(targets) < 6:
            raise ValueError(
                "at least six target genes are needed for train/val/test splitting"
            )
        train_val, test = train_test_split(
            targets, test_size=0.25, random_state=split_seed
        )
        # Validation is 10% of the remaining 75%: 67.5/7.5/25 overall.
        train, val = train_test_split(
            train_val, test_size=0.10, random_state=split_seed
        )
        split_map = {
            str(gene): split
            for split, values in (("train", train), ("val", val), ("test", test))
            for gene in values
        }
        split_metadata = {
            "split_seed": int(split_seed),
            "split_policy": "target_gene_67.5_train_7.5_val_25_test",
        }
    obs["split"] = [
        "train" if gene == "CTRL" else split_map[gene]
        for gene in obs.fusepert_condition
    ]
    split_table = pd.DataFrame(
        sorted(split_map.items()), columns=["perturbation", "split"]
    )
    # Build identical graph gene vocabularies for all Frangieh state workflows.
    readout_set = set(readouts)
    graph_genes = pd.Index(
        [*readouts, *[gene for gene in targets if gene not in readout_set]]
    )
    source_positions = genes.get_indexer(graph_genes)
    measured = source_positions >= 0
    measured_map = sparse.csr_matrix(
        (
            np.ones(measured.sum(), dtype=np.float32),
            (source_positions[measured], np.flatnonzero(measured)),
        ),
        shape=(len(genes), len(graph_genes)),
    )
    selected = (
        np.ones(len(obs), dtype=bool)
        if context is None
        else obs.context.eq(context).to_numpy()
    )
    expression = sparse.csr_matrix(counts[selected] @ measured_map, dtype=np.float32)
    selected_obs = obs.loc[selected].copy()
    selected_splits = set(
        selected_obs.loc[selected_obs.fusepert_condition != "CTRL", "split"]
    )
    if selected_splits != {"train", "val", "test"}:
        raise ValueError(
            "selected context does not contain every split; do not silently reassign held-out genes"
        )
    var = pd.DataFrame(index=graph_genes)
    var["fusepert_highly_variable"] = np.arange(len(var)) < num_readouts
    var["fusepert_measured"] = measured
    for source, destination in {
        "hgnc_id": "fusepert_hgnc_id",
        "prev_symbol": "fusepert_hgnc_previous_symbols",
        "alias_symbol": "fusepert_hgnc_alias_symbols",
        "ensembl_gene_id": "fusepert_ensembl_gene_id",
    }.items():
        var[destination] = (
            approved[source].reindex(graph_genes).fillna("").to_numpy(str)
            if source in approved
            else ""
        )
    var["fusepert_hgnc_symbol"] = [
        gene if gene in approved.index else "" for gene in graph_genes
    ]
    result = ad.AnnData(X=expression, obs=selected_obs, var=var)
    result.layers["counts"] = expression.copy()
    pp.setup_anndata(
        result,
        perturbation_key="fusepert_condition",
        batch_key="control_matching_batch",
        hvg_key="fusepert_highly_variable",
        split_key="split",
    )
    pp.configure_training_outputs(
        result,
        measured_key="fusepert_measured",
        include_measured_nonreadout_targets=True,
    )
    result.uns[pp.UNS_KEY]["dataset_adapter"] = {
        "family": adata.uns["dataset_family"],
        "source_file": adata.uns.get("source_file", ""),
        "batch_basis": adata.uns["batch_basis"],
        "context": "combined" if context is None else context,
        "counts_source": adata.uns.get("counts_source", "X"),
        **split_metadata,
        "hvg_scope": "all_source_contexts",
        "hvg_flavor": "seurat_v3" if readout_genes is None else "provided",
        "min_counts": int(min_counts),
        "min_genes": int(min_genes),
        "min_gene_cells": int(min_gene_cells),
        "gene_alias_policy": "unique_HGNC_aliases_collapse_counts_by_sum",
        "gene_mean_filter_enabled": min_gene_mean is not None,
        "min_gene_mean": float(min_gene_mean) if min_gene_mean is not None else -1.0,
        "gene_mean_filter_scope": "all_source_contexts_after_label_and_cell_qc",
        "gene_mean_filter_rule": "mean_raw_umi_strictly_greater_than_threshold",
        "gene_filter_target_policy": "retain_measured_targets_outside_hvg_candidates",
        "num_hvg_candidate_genes": int(eligible.sum()),
    }
    if "frangieh_batch_mapping" in adata.uns:
        result.uns[pp.UNS_KEY]["dataset_adapter"]["frangieh_batch_mapping"] = dict(
            adata.uns["frangieh_batch_mapping"]
        )
    audits = {
        "gene_mapping": pd.DataFrame(
            {"source_gene": source_symbols, "canonical_gene": canonical}
        ),
        "gene_filter_audit": pd.DataFrame(
            {
                "gene": genes,
                "mean_counts": gene_means,
                "n_detected_cells": detected_cells,
                "passes_mean": passes_mean,
                "passes_min_cells": detected_cells >= min_gene_cells,
                "hvg_eligible": eligible,
                "selected_hvg": genes.isin(readouts),
                "perturbation_target": genes.isin(targets),
            }
        ),
        "gene_filter_summary": pd.DataFrame(
            [
                {
                    "n_cells_for_gene_filter": int(keep.sum()),
                    "n_genes_before_filter": len(genes),
                    "n_genes_after_mean_filter": int(passes_mean.sum()),
                    "n_hvg_candidates": int(eligible.sum()),
                    "n_hvg_selected": len(readouts),
                    "n_targets_outside_hvg_candidates": int(
                        np.sum(genes.isin(targets) & ~eligible)
                    ),
                }
            ]
        ),
        "perturbation_split": split_table,
        "readout_genes": pd.DataFrame({"gene": readouts}),
        "qc_summary": pd.DataFrame(qc_records),
        "cells_by_context_split": selected_obs.groupby(
            ["context", "split"], observed=True
        )
        .size()
        .rename("n_cells")
        .reset_index(),
    }
    return result, audits


__all__ = [
    "ADAMSON_CONTROLS",
    "FRANGIEH_STATES",
    "read_scperturb_counts",
    "add_frangieh_batch_metadata",
    "annotate_scperturb",
    "prepare_scperturb_gene_space",
]


# AIVC2025 file adapters.
from .preprocessing.aivc import hgnc_symbols, inspect_aivc_sources, prepare_aivc

__all__ += ["hgnc_symbols", "inspect_aivc_sources", "prepare_aivc"]


from .preprocessing.cross_context import (
    prepare_cross_context,
    recover_cell_line_counts,
    recover_frangieh_counts,
)

__all__ += [
    "prepare_cross_context",
    "recover_cell_line_counts",
    "recover_frangieh_counts",
]
