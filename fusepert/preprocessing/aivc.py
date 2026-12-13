"""Official AIVC2025 count loading, shared-control deduplication, and train-only HVGs."""

from pathlib import Path
import hashlib
import re
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from .. import pp


def hgnc_symbols(path):
    table = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    if not {"symbol", "hgnc_id"}.issubset(table):
        raise ValueError("HGNC table requires symbol and hgnc_id")
    table["symbol"] = table.symbol.str.strip().str.upper()
    approved = table.set_index("symbol")
    aliases = {}
    for column in ("prev_symbol", "alias_symbol"):
        if column in table:
            for symbol, values in zip(table.symbol, table[column]):
                for value in values.split("|"):
                    if value:
                        aliases.setdefault(value.strip().upper(), set()).add(symbol)

    def resolve(value):
        symbol = str(value).strip().upper()
        matches = aliases.get(symbol, set())
        return (
            symbol
            if symbol in approved.index or len(matches) != 1
            else next(iter(matches))
        )

    return approved, resolve


def checked_counts(matrix):
    counts = sparse.csr_matrix(matrix, dtype=np.float32)
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    values = counts.data
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(np.abs(values - np.rint(values)) > 1e-5)
    ):
        raise ValueError(
            "X must contain finite nonnegative integer counts; normalized/log data are not accepted"
        )
    return counts


def inspect_aivc_sources(
    input_files,
    count_files,
    gene_file,
    resolve,
    *,
    target_key,
    batch_key,
    control_label,
    expected_targets,
):
    official_genes = (
        pd.read_csv(gene_file, header=None, dtype=str).iloc[:, 0].to_numpy(str)
    )
    if len(set(official_genes)) != len(official_genes):
        raise ValueError("gene_names.csv contains duplicate symbols")
    records, split_rows, count_audits = {}, [], []
    for split, path in input_files.items():
        obj = ad.read_h5ad(path, backed="r")
        try:
            if not obj.obs_names.is_unique:
                raise ValueError(f"{split}: source cell IDs are not unique")
            if not np.array_equal(obj.var_names.to_numpy(str), official_genes):
                raise ValueError(
                    f"{split}: var_names/order do not match official gene_names.csv"
                )
            obs = obj.obs.copy()
            for key in (target_key, batch_key):
                if (
                    key not in obs
                    or obs[key].isna().any()
                    or obs[key].astype(str).str.strip().eq("").any()
                ):
                    raise ValueError(f"{split}: missing/empty metadata column {key!r}")
            obs["source_cell_id"] = obj.obs_names.to_numpy(str)
            obs["source_split"] = split
            obs["source_target"] = obs[target_key].astype(str)
            obs["source_batch"] = obs[batch_key].astype(str)
            is_control = obs.source_target.eq(control_label)
            obs["condition"] = [
                "CTRL" if ctrl else resolve(value)
                for value, ctrl in zip(obs.source_target, is_control)
            ]
            for value in obs.loc[~is_control, "condition"].unique():
                if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*", value) or value == "CTRL":
                    raise ValueError(f"{split}: unknown target label {value!r}")
            # Preserve official source membership through preprocessing and training.
            obs["split"] = split
            manifest = pd.read_csv(count_files[split])
            if not {"target_gene", "n_cells"}.issubset(manifest):
                raise ValueError(f"{split}: unexpected pert_counts.csv schema")
            if (
                manifest.target_gene.isna().any()
                or manifest.target_gene.duplicated().any()
            ):
                raise ValueError(f"{split}: duplicate/missing manifest targets")
            expected = pd.to_numeric(
                manifest.set_index("target_gene").n_cells, errors="raise"
            )
            if (
                not np.isfinite(expected).all()
                or (expected <= 0).any()
                or (expected != np.rint(expected)).any()
            ):
                raise ValueError(f"{split}: invalid manifest cell counts")
            actual = obs.loc[~is_control, "source_target"].value_counts()
            if set(actual.index) != set(expected.index) or not np.array_equal(
                actual.reindex(expected.index).values, expected.values
            ):
                raise ValueError(
                    f"{split}: perturbation cells disagree with pert_counts.csv"
                )
            if (
                expected_targets is not None
                and len(expected) != expected_targets[split]
            ):
                raise ValueError(
                    f"{split}: unexpected number of official targets: {len(expected)}"
                )
            targets = sorted(set(obs.loc[~is_control, "condition"]))
            split_rows.extend(
                {"perturbation": target, "split": split} for target in targets
            )
            count_audits.append(
                pd.DataFrame(
                    {
                        "split": split,
                        "source_target": expected.index,
                        "manifest_cells": expected.values.astype(int),
                        "observed_cells": actual.reindex(expected.index).values,
                    }
                )
            )
            records[split] = {
                "path": Path(path),
                "obs": obs,
                "genes": official_genes.copy(),
            }
        finally:
            obj.file.close()
    split_table = pd.DataFrame(split_rows)
    if split_table.perturbation.duplicated().any():
        raise ValueError(
            "target gene overlaps official splits after HGNC mapping; do not silently reassign genes"
        )
    train_controls = records["train"]["obs"].query("condition == 'CTRL'")
    if train_controls.empty:
        raise ValueError("training file contains no non-targeting controls")
    duplicates = []
    for split, record in records.items():
        obs = record["obs"]
        controls = obs.loc[obs.condition.eq("CTRL")]
        if set(controls.index) != set(train_controls.index):
            raise ValueError(
                f"{split}: control IDs differ from the shared training controls"
            )
        if not np.array_equal(
            controls.source_batch.to_numpy(str),
            train_controls.loc[controls.index, "source_batch"].to_numpy(str),
        ):
            raise ValueError(f"{split}: shared control batch metadata disagree")
        record["retain"] = (
            np.ones(len(obs), bool)
            if split == "train"
            else obs.condition.ne("CTRL").to_numpy()
        )
        if split != "train":
            duplicates.append(
                pd.DataFrame(
                    {
                        "source_cell_id": controls.index,
                        "source_split": split,
                        "retained_source_split": "train",
                        "reason": "shared_control_copy",
                    }
                )
            )
    all_obs = pd.concat(
        [record["obs"].loc[record["retain"]] for record in records.values()]
    )
    if not all_obs.index.is_unique:
        raise ValueError("non-control cell IDs overlap between official files")
    controls_per_batch = (
        all_obs.loc[all_obs.condition.eq("CTRL")]
        .groupby("source_batch", observed=True)
        .size()
    )
    missing = set(all_obs.source_batch) - set(controls_per_batch.index)
    if missing:
        raise ValueError(f"batches have no control cells: {sorted(missing)}")
    return (
        records,
        split_table,
        pd.concat(count_audits, ignore_index=True),
        pd.concat(duplicates, ignore_index=True),
    )


def mapped_count_chunks(record, column_map, *, chunk_rows, control_hashes=None):
    obj = ad.read_h5ad(record["path"], backed="r")
    try:
        for start in range(0, obj.n_obs, chunk_rows):
            stop = min(start + chunk_rows, obj.n_obs)
            # Check every original value before subsetting, and never load embeddings/layers.
            counts = checked_counts(obj.X[start:stop])
            if control_hashes is not None:
                obs = record["obs"].iloc[start:stop]
                for row in np.flatnonzero(obs.condition.eq("CTRL").to_numpy()):
                    left, right = counts.indptr[row : row + 2]
                    digest = hashlib.sha256(
                        counts.indices[left:right].astype("<i8").tobytes()
                    )
                    digest.update(counts.data[left:right].astype("<f4").tobytes())
                    cell_id = str(obs.index[row])
                    value = digest.hexdigest()
                    if record["obs"]["source_split"].iloc[0] == "train":
                        control_hashes[cell_id] = value
                    elif control_hashes.get(cell_id) != value:
                        raise ValueError(f"shared control counts disagree: {cell_id}")
            yield start, stop, sparse.csr_matrix(counts @ column_map, dtype=np.float32)
    finally:
        obj.file.close()


def preserve_official_aivc_split(records, split_table):
    """Keep source-file perturbation membership; retain shared controls only in train."""
    if set(records) != {"train", "val", "test"}:
        raise ValueError("Expected official train/val/test source records")
    table = split_table.copy()
    if table.perturbation.duplicated().any() or not table["split"].isin(records).all():
        raise ValueError("Official perturbation membership must be unique and valid")
    if "source_split" in table and not table.source_split.astype(str).equals(
        table["split"].astype(str)
    ):
        raise ValueError(
            "Custom AIVC split table supplied; inspect the official files again"
        )
    table["source_split"] = table["split"].astype(str)
    mapping = table.set_index("perturbation")["split"]
    for split, record in records.items():
        obs = record["obs"]
        if not obs.source_split.astype(str).eq(split).all():
            raise ValueError("Source provenance differs from the official file")
        control = obs.condition.eq("CTRL")
        assigned = obs.condition.map(mapping)
        if (
            assigned.loc[~control].isna().any()
            or not assigned.loc[~control].eq(split).all()
        ):
            raise ValueError(
                "Perturbation membership differs from its official source file"
            )
        # Validation/test control copies are removed via record['retain'].
        obs["split"] = np.where(control, "train", assigned).astype(str)
    return table


def prepare_aivc(
    records,
    split_table,
    hgnc_path,
    *,
    num_readouts=5000,
    readout_genes=None,
    min_gene_cells=3,
    chunk_rows=2048,
    min_gene_mean=None,
):
    if num_readouts < 1 or min_gene_cells < 1 or chunk_rows < 1:
        raise ValueError("invalid preprocessing settings")
    if min_gene_mean is not None and (
        not np.isfinite(min_gene_mean) or min_gene_mean < 0
    ):
        raise ValueError("min_gene_mean must be finite and nonnegative, or None")
    split_table = preserve_official_aivc_split(records, split_table)
    approved, resolve = hgnc_symbols(hgnc_path)
    source_genes = records["train"]["genes"]
    canonical = np.asarray([resolve(gene) for gene in source_genes], dtype=str)
    genes = pd.Index(sorted(set(canonical)))
    column_map = sparse.csr_matrix(
        (
            np.ones(len(canonical), np.float32),
            (np.arange(len(canonical)), genes.get_indexer(canonical)),
        ),
        shape=(len(canonical), len(genes)),
    )
    gene_filter_audit = pd.DataFrame()
    gene_filter_summary = pd.DataFrame()
    if readout_genes is None or min_gene_mean is not None:
        # Only the training split is used to select HVGs. Validation/test counts are not used.
        chunks = []
        for record in records.values():
            for start, stop, counts in mapped_count_chunks(
                record, column_map, chunk_rows=chunk_rows
            ):
                training_rows = (
                    record["obs"].iloc[start:stop]["split"].eq("train").to_numpy()
                    & record["retain"][start:stop]
                )
                if training_rows.any():
                    chunks.append(counts[training_rows])
        training_counts = sparse.vstack(chunks, format="csr")
        del chunks
        nonempty = np.asarray(training_counts.sum(axis=1)).ravel() > 0
        training_counts = training_counts[nonempty]
        if not training_counts.shape[0]:
            raise ValueError("No nonempty training cells for gene filtering")
        detected_cells = np.asarray((training_counts > 0).sum(axis=0)).ravel()
        means = (
            np.asarray(training_counts.sum(axis=0, dtype=np.float64)).ravel()
            / training_counts.shape[0]
        )
        passes_mean = (
            np.ones(len(genes), bool)
            if min_gene_mean is None
            else means > min_gene_mean
        )
        eligible = (detected_cells >= min_gene_cells) & passes_mean
        gene_filter_audit = pd.DataFrame(
            {
                "gene": genes,
                "mean_counts": means,
                "n_detected_cells": detected_cells,
                "passes_mean": passes_mean,
                "passes_min_cells": detected_cells >= min_gene_cells,
                "hvg_eligible": eligible,
            }
        )
        gene_filter_summary = pd.DataFrame(
            [
                {
                    "n_cells_for_gene_filter": training_counts.shape[0],
                    "n_genes_before_filter": len(genes),
                    "n_genes_after_mean_filter": int(passes_mean.sum()),
                    "n_hvg_candidates": int(eligible.sum()),
                }
            ]
        )
        if eligible.sum() < num_readouts:
            raise ValueError(
                f"only {eligible.sum()} training genes pass min_gene_cells={min_gene_cells} "
                f"and min_gene_mean={min_gene_mean}; need {num_readouts}"
            )
        if readout_genes is None:
            import scanpy as sc

            hvg = ad.AnnData(
                X=training_counts[:, eligible], var=pd.DataFrame(index=genes[eligible])
            )
            sc.pp.highly_variable_genes(
                hvg, flavor="seurat_v3", n_top_genes=num_readouts
            )
            readouts = hvg.var_names[hvg.var.highly_variable].to_numpy(str)
            del hvg
        del training_counts
    if readout_genes is not None:
        readouts = np.asarray([resolve(gene) for gene in readout_genes], dtype=str)
    if (
        len(readouts) != num_readouts
        or len(set(readouts)) != num_readouts
        or not set(readouts).issubset(genes)
    ):
        raise ValueError(
            "readouts must be unique measured genes and match num_readouts"
        )
    if min_gene_mean is not None and not eligible[genes.get_indexer(readouts)].all():
        raise ValueError(
            "provided readout genes do not pass the configured training gene filters"
        )
    if not gene_filter_audit.empty:
        gene_filter_audit["selected_hvg"] = genes.isin(readouts)
        gene_filter_audit["perturbation_target"] = genes.isin(split_table.perturbation)
        gene_filter_summary["n_hvg_selected"] = len(readouts)
        gene_filter_summary["n_targets_outside_hvg_candidates"] = int(
            (gene_filter_audit.perturbation_target & ~eligible).sum()
        )
    targets = sorted(set(split_table.perturbation))
    readout_set = set(readouts)
    graph_genes = pd.Index(
        [*readouts, *[gene for gene in targets if gene not in readout_set]]
    )
    positions = genes.get_indexer(graph_genes)
    measured = positions >= 0
    graph_map = sparse.csr_matrix(
        (
            np.ones(measured.sum(), np.float32),
            (positions[measured], np.flatnonzero(measured)),
        ),
        shape=(len(genes), len(graph_genes)),
    )
    selected_map = column_map @ graph_map
    pieces, qc, excluded = [], [], []
    control_hashes = {}
    for split in ("train", "val", "test"):
        record = records[split]
        print(f"Preparing {split}: {len(record['obs']):,} source cells", flush=True)
        blocks, row_positions, libraries = [], [], []
        for start, stop, counts in mapped_count_chunks(
            record, selected_map, chunk_rows=chunk_rows, control_hashes=control_hashes
        ):
            library = np.asarray(counts[:, :num_readouts].sum(axis=1)).ravel()
            retained = record["retain"][start:stop]
            keep = (library > 0) & retained
            empty = (library <= 0) & retained
            if empty.any():
                rejected = (
                    record["obs"]
                    .iloc[np.arange(start, stop)[empty]][
                        [
                            "source_cell_id",
                            "source_target",
                            "source_batch",
                            "source_split",
                            "split",
                        ]
                    ]
                    .copy()
                )
                rejected["reason"] = "zero_readout_library"
                excluded.append(rejected)
            blocks.append(counts[keep])
            row_positions.append(np.arange(start, stop)[keep])
            libraries.append(library[keep])
        obs = record["obs"].iloc[np.concatenate(row_positions)].copy()
        obs["fusepert_library_size"] = np.concatenate(libraries).astype(np.float32)
        obj = ad.AnnData(
            X=sparse.vstack(blocks, format="csr"),
            obs=obs,
            var=pd.DataFrame(index=graph_genes),
        )
        del blocks
        pieces.append(obj)
        qc.append(
            {
                "source_split": split,
                "source_cells": len(record["obs"]),
                "retained_cells": len(obs),
                "removed_shared_control_copies": int((~record["retain"]).sum()),
                "removed_zero_readout_library": int(record["retain"].sum()) - len(obs),
            }
        )
    result = ad.concat(pieces, join="inner", merge="same")
    del pieces
    if not result.obs_names.is_unique:
        raise ValueError("combined cell IDs must be unique")
    retained_targets = set(result.obs.loc[result.obs.condition.ne("CTRL"), "condition"])
    if retained_targets != set(targets):
        raise ValueError(
            f"QC removed entire perturbations: {sorted(set(targets) - retained_targets)}"
        )
    result.var["fusepert_highly_variable"] = np.arange(len(graph_genes)) < num_readouts
    result.var["fusepert_measured"] = measured
    for src, dest in {
        "hgnc_id": "fusepert_hgnc_id",
        "prev_symbol": "fusepert_hgnc_previous_symbols",
        "alias_symbol": "fusepert_hgnc_alias_symbols",
        "ensembl_gene_id": "fusepert_ensembl_gene_id",
    }.items():
        result.var[dest] = (
            approved[src].reindex(graph_genes).fillna("").to_numpy(str)
            if src in approved
            else ""
        )
    result.var["fusepert_hgnc_symbol"] = [
        gene if gene in approved.index else "" for gene in graph_genes
    ]
    result.layers["counts"] = result.X.copy()
    pp.setup_anndata(
        result,
        perturbation_key="condition",
        batch_key="source_batch",
        hvg_key="fusepert_highly_variable",
        split_key="split",
    )
    pp.configure_training_outputs(
        result,
        measured_key="fusepert_measured",
        include_measured_nonreadout_targets=True,
    )
    result.uns["fusepert"]["dataset_adapter"] = {
        "family": "AIVC2025",
        "split_policy": "official_source_files",
        "official_perturbation_counts": {
            k: int(v) for k, v in split_table.groupby("split").size().items()
        },
        "hvg_scope": "official_train_only",
        "hvg_flavor": "seurat_v3" if readout_genes is None else "provided",
        "num_readouts": int(num_readouts),
        "min_gene_cells": int(min_gene_cells),
        "gene_mean_filter_enabled": min_gene_mean is not None,
        "min_gene_mean": float(min_gene_mean) if min_gene_mean is not None else -1.0,
        "gene_mean_filter_scope": "assigned_train_only_shared_controls_once",
        "gene_mean_filter_rule": "mean_raw_umi_strictly_greater_than_threshold",
        "gene_filter_target_policy": "retain_measured_targets_outside_hvg_candidates",
        "counts_source": "X",
        "gene_alias_policy": "unique_HGNC_aliases_collapse_counts_by_sum",
        "source_files": {
            split: str(record["path"]) for split, record in records.items()
        },
        "control_policy": "shared_controls_verified_deduplicated_keep_training_copy_same_observed_batch",
    }
    audits = {
        "gene_filter_audit": gene_filter_audit,
        "gene_filter_summary": gene_filter_summary,
        "gene_mapping": pd.DataFrame(
            {"source_gene": source_genes, "canonical_gene": canonical}
        ),
        "perturbation_split": split_table.copy(),
        "readout_genes": pd.DataFrame({"gene": readouts}),
        "qc_summary": pd.DataFrame(qc),
        "excluded_cells": pd.concat(excluded, ignore_index=True)
        if excluded
        else pd.DataFrame(
            columns=[
                "source_cell_id",
                "source_target",
                "source_batch",
                "source_split",
                "split",
                "reason",
            ]
        ),
        "cells_by_batch_split": result.obs.groupby(
            ["source_batch", "split", "condition"], observed=True
        )
        .size()
        .rename("n_cells")
        .reset_index(),
    }
    return result, audits
