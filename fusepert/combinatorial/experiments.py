"""Reproducible, isolated Norman/Wessels combinatorial experiment preparation."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..datasets import _clean, _hgnc_table
from ..priors import PriorBuilder as _PriorBuilder
from . import evaluation, pp


def genes(condition):
    return tuple(str(condition).split("+")) if condition else ()


def native_condition(condition):
    """GEARS/scLAMBDA/Scouter/TxPert two-slot input convention."""
    return (
        "ctrl"
        if not condition
        else (condition if "+" in condition else condition + "+ctrl")
    )


SPLIT_SCHEMES = {
    "all_train": "discovery_all_train_v1",
    "pair_validation": "discovery_pair_validation_v1",
    "combination_holdout": "combination_holdout_v1",
    "combo_seen2": "combination_holdout_v1",  # Backward-compatible name and split membership.
    "gene_holdout": "gears_simulation_v1",
}


def _gears_stage(conditions, gene_fraction, pair_fraction, seed):
    """GEARS simulation stage, using local RNGs with upstream RandomState semantics.

    Upstream reseeds before both gene and combination selection. Sorting pair pools
    matches np.setdiff1d in GEARS. Input conditions use canonical, unordered symbols.
    https://github.com/snap-stanford/GEARS/blob/master/gears/data_utils.py
    """
    universe = np.unique([g for c in conditions for g in genes(c)])
    candidates = set(
        np.random.RandomState(seed).choice(
            universe,
            int(len(universe) * gene_fraction),
            replace=False,
        )
    )
    singles = [c for c in conditions if len(genes(c)) == 1]
    pairs = [c for c in conditions if len(genes(c)) == 2]
    eligible = np.asarray(
        sorted(c for c in pairs if set(genes(c)) <= candidates), dtype=str
    )
    selected = set(
        np.random.RandomState(seed).choice(
            eligible,
            int(len(eligible) * pair_fraction),
            replace=False,
        )
    )
    train = [c for c in singles if c in candidates] + sorted(selected)
    train_set = set(train)
    held = [c for c in conditions if c not in train_set]
    subgroup = {
        c: "unseen_single"
        if len(genes(c)) == 1
        else f"combo_seen{sum(g in candidates for g in genes(c))}"
        for c in held
    }
    return train, held, subgroup, candidates


def split_conditions(
    conditions,
    *,
    seed=42,
    protocol="combination_holdout",
    test_fraction=0.25,
    val_fraction=0.075,
    train_gene_fraction=0.75,
    combo_seen2_train_fraction=0.75,
    validation_gene_fraction=0.9,
    validation_combo_train_fraction=0.9,
):
    """Split whole canonical conditions with independent combination/gene holdouts.

    combination_holdout (legacy alias combo_seen2) preserves all available singles
    and the original pair split, including rounding and RNG. test_fraction and
    val_fraction apply only to this protocol. gene_holdout follows GEARS simulation:
    75% genes / 75% eligible pairs, then a 90% / 90% validation stage. All singles
    are retained. `subgroup` preserves GEARS stage-specific labels; `seen` and
    `training_subgroup` report actual FINAL training-single exposure.
    """
    if protocol in {"all_train", "pair_validation"}:
        from .discovery import split_conditions as discovery_split

        return discovery_split(conditions, protocol=protocol, seed=seed, val_fraction=val_fraction)
    if protocol not in SPLIT_SCHEMES:
        raise ValueError("unknown split protocol")
    if not (
        0 < test_fraction < 1
        and 0 < val_fraction < 1
        and test_fraction + val_fraction < 1
    ):
        raise ValueError("invalid split fractions")
    for value in (
        train_gene_fraction,
        combo_seen2_train_fraction,
        validation_gene_fraction,
        validation_combo_train_fraction,
    ):
        if not 0 < value < 1:
            raise ValueError(
                "gene and combination fractions must be between zero and one"
            )
    unique = sorted(set(conditions) - {""})
    if any(len(genes(c)) not in (1, 2) for c in unique):
        raise ValueError("expected canonical single-gene or two-gene conditions")
    singles = {c for c in unique if len(genes(c)) == 1}
    pairs = np.asarray([c for c in unique if len(genes(c)) == 2])
    if len(pairs) < 3 or not singles:
        raise ValueError("need at least three pairs and single-gene conditions")
    mapping = {c: "train" for c in singles}
    subgroup = {}
    if protocol in {"combination_holdout", "combo_seen2"}:
        rng = np.random.default_rng(seed)
        unsupported = [c for c in pairs if not set(genes(c)) <= singles]
        mapping.update({c: "exclude_missing_single" for c in unsupported})
        pool = np.asarray([c for c in pairs if c not in unsupported])
        if len(pool) < 3:
            raise ValueError("fewer than three pairs have both single-gene controls")
        pool = rng.permutation(pool)
        ntest = max(1, int(np.ceil(test_fraction * len(pool))))
        nval = max(1, int(np.ceil(val_fraction * len(pool))))
        if ntest + nval >= len(pool):
            ntest, nval = 1, 1
        mapping.update({c: "test" for c in pool[:ntest]})
        mapping.update({c: "val" for c in pool[ntest : ntest + nval]})
        mapping.update({c: "train" for c in pool[ntest + nval :]})
    else:
        candidate, test, test_groups, _ = _gears_stage(
            unique,
            train_gene_fraction,
            combo_seen2_train_fraction,
            seed,
        )
        train, val, val_groups, _ = _gears_stage(
            candidate,
            validation_gene_fraction,
            validation_combo_train_fraction,
            seed,
        )
        if not train or not val or not test:
            raise ValueError(
                "GEARS simulation produced an empty split; inspect condition coverage"
            )
        mapping = {
            c: split
            for split, pool in (("train", train), ("val", val), ("test", test))
            for c in pool
        }
        subgroup.update(test_groups)
        subgroup.update(val_groups)
    train_singles = {c for c in singles if mapping[c] == "train"}
    records = []
    for c in unique:
        n_targets = len(genes(c))
        seen = sum(g in train_singles for g in genes(c))
        actual = (
            ("seen_single" if seen else "unseen_single")
            if n_targets == 1
            else f"combo_seen{seen}"
        )
        records.append(
            {
                "condition": c,
                "native_condition": native_condition(c),
                "split": mapping[c],
                "n_targets": n_targets,
                "seen": seen,
                "subgroup": subgroup.get(c, actual),
                "training_subgroup": actual,
            }
        )
    return mapping, pd.DataFrame(records)


def validate_prepared(path, *, protocol, seed=None, fixed_split_file=None):
    """Check a protocol against its fixed-split checksum or generated-split seed."""
    obj = ad.read_h5ad(path, backed="r")
    try:
        meta = obj.uns.get("fusepert", {}).get("experiment", {})
        actual = meta.get("protocol")
        compatible = actual == protocol or {actual, protocol} <= {
            "combo_seen2",
            "combination_holdout",
        }
        if fixed_split_file is not None:
            from ..io import file_hash

            if (
                not compatible
                or meta.get("split_scheme") != "published_fixed_assignment"
                or meta.get("split_file_sha256") != file_hash(fixed_split_file)
            ):
                raise ValueError(
                    "prepared data protocol/fixed split differs from requested inputs"
                )
            return
        if seed is None:
            raise ValueError(
                "provide seed for generated splits or fixed_split_file for fixed assignments"
            )
        if not compatible or meta.get("split_seed") != seed:
            raise ValueError(
                "prepared data protocol/seed differs from notebook settings"
            )
        if (
            protocol == "gene_holdout"
            and meta.get("split_scheme") != SPLIT_SCHEMES[protocol]
        ):
            raise ValueError(
                "legacy custom gene_holdout is not GEARS simulation; prepare a fresh experiment"
            )
    finally:
        obj.file.close()


def prepare_data(
    raw,
    *,
    hgnc_path,
    condition_key="perturbation",
    batch_keys=("batch",),
    gene_symbol_key=None,
    label_separator="+",
    control_labels=("control", "ctrl", "NTC", "non-targeting", "non_targeting"),
    label_map=None,
    num_readouts=5000,
    seed=42,
    fixed_split_file=None,
    protocol="combination_holdout",
    test_fraction=0.25,
    val_fraction=0.075,
    train_gene_fraction=0.75,
    combo_seen2_train_fraction=0.75,
    validation_gene_fraction=0.9,
    validation_combo_train_fraction=0.9,
    min_gene_cells=3,
    min_gene_mean=0.1,
    readout_genes=None,
):
    """Read-count AnnData -> canonical pairs, training-only HVGs, controls and aggregates.

    fixed_split_file selects an existing assignment and bypasses split generation.
    Otherwise the existing seed/protocol parameters generate the assignment.

    Source must contain raw counts in X (use read_scperturb_counts first). Target
    symbols use the same HGNC resolver as single-gene preprocessing, individually;
    duplicate gene columns are summed. Ambiguous or unknown expression and target
    symbols retain their original names with an audit. Invalid labels fail
    explicitly; dataset-specific guide mappings belong in label_map. Unmeasured
    targets remain graph nodes with zero placeholder columns, excluded from
    expression reconstruction and primary readouts as in single-gene preparation.
    """
    if condition_key not in raw.obs:
        raise KeyError(
            f"missing condition column {condition_key!r}; inspect raw.obs first"
        )
    if not raw.obs_names.is_unique:
        raise ValueError("cell IDs must be unique")
    if isinstance(batch_keys, str):
        batch_keys = (batch_keys,)
    if any(key not in raw.obs or raw.obs[key].isna().any() for key in batch_keys):
        raise ValueError("batch_keys must identify non-null source metadata")
    approved, single_gene_resolve = _hgnc_table(hgnc_path)
    # Candidate sets are only for auditing; canonical names come from the
    # existing single-gene resolver, including combined previous/alias ambiguity.
    aliases = {}
    for column in ("prev_symbol", "alias_symbol"):
        if column in approved:
            for symbol, values in approved[column].items():
                for value in values.split("|"):
                    if value:
                        aliases.setdefault(_clean(value), set()).add(symbol)
    resolutions = {}

    def resolution(name):
        name = _clean(name)
        if name in resolutions:
            return resolutions[name]
        canonical = single_gene_resolve(name)
        candidates = {name} if name in approved.index else aliases.get(name, set())
        matched = canonical in approved.index
        symbol = canonical if matched else ""
        status = (
            "approved"
            if name in approved.index
            else "previous_or_alias"
            if matched
            else "ambiguous_hgnc_identity"
            if candidates
            else "unknown_hgnc_identity"
        )
        record = {
            "query_gene": name,
            "canonical_gene": canonical,
            "hgnc_id": approved.loc[symbol, "hgnc_id"] if matched else "",
            "hgnc_symbol": symbol,
            "mapping_status": status,
            "mapping_action": ("renamed" if symbol != name else "kept_approved")
            if matched
            else ("retained_ambiguous" if candidates else "retained_unmatched"),
            "candidate_hgnc_ids": "|".join(
                sorted({approved.loc[c, "hgnc_id"] for c in candidates})
            ),
            "candidate_symbols": "|".join(sorted(candidates)),
        }
        resolutions[name] = record
        return record

    def resolve(name):
        return resolution(name)["canonical_gene"]

    source_genes = (
        raw.var_names if gene_symbol_key is None else raw.var[gene_symbol_key]
    )
    if pd.isna(source_genes).any():
        raise ValueError("missing expression gene symbols")
    canonical_genes = np.asarray([resolve(g) for g in source_genes])
    gene_mapping = pd.DataFrame(
        [{"source_gene": str(g), **resolution(g)} for g in source_genes]
    )
    if any(not g or "+" in g for g in canonical_genes):
        raise ValueError("invalid expression gene symbols")
    gene_index = pd.Index(sorted(set(canonical_genes)))
    projection = sparse.csr_matrix(
        (
            np.ones(len(canonical_genes)),
            (np.arange(len(canonical_genes)), gene_index.get_indexer(canonical_genes)),
        ),
        shape=(len(canonical_genes), len(gene_index)),
    )
    counts = sparse.csr_matrix(raw.X, dtype=np.float32)
    if (
        not np.isfinite(counts.data).all()
        or np.any(counts.data < 0)
        or not np.allclose(counts.data, np.rint(counts.data))
    ):
        raise ValueError("raw.X must contain nonnegative integer counts")
    counts = sparse.csr_matrix(counts @ projection, dtype=np.float32)
    counts.eliminate_zeros()
    labels = {}
    records = []
    target_queries = set()
    for label, n in raw.obs[condition_key].value_counts(dropna=False).items():
        if n == 0:  # Ignore unused categorical labels, which have no cells.
            continue
        if pd.isna(label):
            raise ValueError("missing perturbation label; provide an explicit mapping")
        value = (label_map or {}).get(str(label), str(label))
        # Control names are recognized before replacing a dataset-specific separator.
        if str(value).strip().upper() not in {str(c).upper() for c in control_labels}:
            value = str(value).replace(label_separator, "+")
        clean = pp.canonical_condition(value, control_labels)
        target_queries.update(genes(clean))
        canonical = "+".join(sorted({resolve(g) for g in genes(clean)}))
        labels[str(label)] = canonical
        records.append(
            {"source_label": str(label), "condition": canonical, "n_cells": int(n)}
        )
    obs = raw.obs.copy()
    obs["combo_condition"] = obs[condition_key].astype(str).map(labels).to_numpy(str)
    obs["combo_batch"] = (
        obs[list(batch_keys)].astype(str).agg("||".join, axis=1)
        if batch_keys
        else "all"
    )
    keep = np.asarray(counts.sum(1)).ravel() > 0
    counts, obs = counts[keep], obs.loc[keep].copy()
    if fixed_split_file is not None:
        from ..splits import combination_assignments
        from ..io import file_hash

        if protocol in {"all_train", "pair_validation"}:
            from .discovery import read_assignments

            mapping, split_table = read_assignments(fixed_split_file, obs.combo_condition, protocol)
        else:
            mapping, split_table = combination_assignments(
                fixed_split_file, obs.combo_condition, protocol
            )
    else:
        mapping, split_table = split_conditions(
            obs.combo_condition,
            seed=seed,
            protocol=protocol,
            test_fraction=test_fraction,
            val_fraction=val_fraction,
            train_gene_fraction=train_gene_fraction,
            combo_seen2_train_fraction=combo_seen2_train_fraction,
            validation_gene_fraction=validation_gene_fraction,
            validation_combo_train_fraction=validation_combo_train_fraction,
        )
    obs["split"] = [mapping.get(c, "train") for c in obs.combo_condition]
    excluded = obs.loc[~obs.split.isin(["train", "val", "test"])].copy()
    kept = obs.split.isin(["train", "val", "test"]).to_numpy()
    counts, obs = counts[kept], obs.loc[kept].copy()
    required_splits = ({"train"} if protocol == "all_train" else
                       {"train", "val"} if protocol == "pair_validation" else
                       {"train", "val", "test"})
    if set(obs.loc[obs.combo_condition != "", "split"]) != required_splits:
        if protocol not in {"all_train", "pair_validation"}:
            raise ValueError("all three perturbation splits must be nonempty")
        raise ValueError(f"required perturbation splits must be nonempty: {sorted(required_splits)}")
    train = obs.split.eq("train").to_numpy()
    training_counts = counts[train]
    means = np.asarray(training_counts.mean(0)).ravel()
    detected = np.asarray((training_counts > 0).sum(0)).ravel()
    eligible = detected >= min_gene_cells
    if min_gene_mean is not None:
        eligible &= means > min_gene_mean
    if readout_genes is None:
        if eligible.sum() < num_readouts:
            raise ValueError(
                f"only {eligible.sum()} training genes pass filters; need {num_readouts}"
            )
        import scanpy as sc

        hvg = ad.AnnData(
            training_counts[:, eligible], var=pd.DataFrame(index=gene_index[eligible])
        )
        sc.pp.highly_variable_genes(hvg, flavor="seurat_v3", n_top_genes=num_readouts)
        readouts = list(hvg.var_names[hvg.var.highly_variable])
    else:
        readouts = list(map(resolve, readout_genes))
    if len(set(readouts)) != num_readouts or len(readouts) != num_readouts:
        raise ValueError("readout list must have exactly num_readouts distinct genes")
    positions = gene_index.get_indexer(readouts)
    if (positions < 0).any():
        raise ValueError("readout genes are absent from counts")
    targets = sorted({g for c in obs.combo_condition for g in genes(c)})
    graph_genes = pd.Index(readouts + sorted(set(targets) - set(readouts)))
    source_positions = gene_index.get_indexer(graph_genes)
    measured = source_positions >= 0
    # Match single-gene preparation: missing target columns are placeholders,
    # not observed zero expression. The measured mask excludes them from loss.
    measured_map = sparse.csr_matrix(
        (
            np.ones(measured.sum(), dtype=np.float32),
            (source_positions[measured], np.flatnonzero(measured)),
        ),
        shape=(len(gene_index), len(graph_genes)),
    )
    library = np.asarray(counts[:, positions].sum(1)).ravel()
    positive = library > 0
    obs = obs.loc[positive].copy()
    obs["fusepert_library_size"] = library[positive].astype(np.float32)
    obs["combo_condition_input"] = obs.combo_condition.replace("", "CTRL")
    result = ad.AnnData(
        sparse.csr_matrix(counts[positive] @ measured_map, dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(
            {
                "fusepert_highly_variable": np.arange(len(graph_genes)) < num_readouts,
                "fusepert_measured": measured,
            },
            index=graph_genes,
        ),
    )
    result.layers["counts"] = result.X.copy()
    pp.setup_anndata(
        result,
        perturbation_key="combo_condition_input",
        batch_key="combo_batch",
        split_key="split",
        verbose=False,
    )
    pp.configure_training_outputs(result, verbose=False)
    # Preserve unresolved identities as unresolved; do not apply a second,
    # more permissive alias or make-unique-suffix heuristic during annotation.
    mapped = [resolution(g) for g in graph_genes]
    for source, destination in {
        "hgnc_symbol": "fusepert_hgnc_symbol",
        "hgnc_id": "fusepert_hgnc_id",
        "mapping_status": "fusepert_hgnc_match_type",
    }.items():
        result.var[destination] = [record[source] for record in mapped]
    for source, destination in {
        "prev_symbol": "fusepert_hgnc_previous_symbols",
        "alias_symbol": "fusepert_hgnc_alias_symbols",
        "ensembl_gene_id": "fusepert_ensembl_gene_id",
    }.items():
        lookup = approved[source].to_dict() if source in approved else {}
        result.var[destination] = [
            lookup.get(record["hgnc_symbol"], "") for record in mapped
        ]
    result.uns["fusepert"]["experiment"] = {
        "protocol": protocol,
        **(
            {
                "split_file_sha256": file_hash(fixed_split_file),
                "split_scheme": "published_fixed_assignment",
            }
            if fixed_split_file is not None
            else {
                "split_seed": int(seed),
                "split_scheme": SPLIT_SCHEMES[protocol],
                "split_parameters": (
                    {"val_fraction": val_fraction if protocol == "pair_validation" else 0.0,
                     "test_fraction": 0.0}
                    if protocol in {"all_train", "pair_validation"}
                    else {
                        "train_gene_fraction": train_gene_fraction,
                        "combo_seen2_train_fraction": combo_seen2_train_fraction,
                        "validation_gene_fraction": validation_gene_fraction,
                        "validation_combo_train_fraction": validation_combo_train_fraction,
                    }
                    if protocol == "gene_holdout"
                    else {
                        "test_fraction": test_fraction,
                        "val_fraction": val_fraction,
                    }
                ),
            }
        ),
        "subgroup_definition": "GEARS stage candidates"
        if protocol == "gene_holdout"
        else "training singles",
        "seen_definition": "final training singles",
        "hvg_scope": "training_cells_only",
        "exposure": "primary_readout_count_sum",
        "source_file": raw.uns.get("source_file", ""),
        "condition_key": condition_key,
        "label_separator": label_separator,
        "hgnc_expression_policy": "single_gene_approved_unique_alias_or_preserve_v1",
        "hgnc_target_policy": "single_gene_approved_unique_alias_or_preserve_v1",
        "unmeasured_target_policy": "graph_node_only_excluded_from_reconstruction",
    }
    pp.normalize_expression(result)
    pp.compute_control_profiles(result)
    pp.aggregate_perturbations(result)
    retained = set(result.obs.fusepert_perturbation) - {""}
    if retained != set(
        split_table.loc[split_table.split.isin(["train", "val", "test"]), "condition"]
    ):
        raise ValueError("readout QC removed an entire condition; adjust QC explicitly")
    target_mapping = pd.DataFrame(
        [{"source_gene": g, **resolution(g)} for g in sorted(target_queries)]
    )
    mapping_summary = pd.concat(
        [
            table.groupby(["mapping_status", "mapping_action"])
            .size()
            .rename("n_entries")
            .reset_index()
            .assign(scope=scope)
            for scope, table in (
                ("expression_columns", gene_mapping),
                ("perturbation_genes", target_mapping),
            )
        ],
        ignore_index=True,
    )
    return result, {
        "label_audit": pd.DataFrame(records),
        "condition_split": split_table,
        "excluded_cells": excluded,
        "gene_mapping": gene_mapping,
        "perturbation_gene_mapping": target_mapping,
        "hgnc_mapping_summary": mapping_summary,
        "target_gene_coverage": pd.DataFrame(
            {
                "gene": targets,
                "measured": result.var.loc[targets, "fusepert_measured"].to_numpy(bool),
                "readout": result.var.loc[
                    targets, "fusepert_expression_readout"
                ].to_numpy(bool),
                "training_output": result.var.loc[
                    targets, "fusepert_training_output"
                ].to_numpy(bool),
            }
        ),
        "gene_filter_audit": pd.DataFrame(
            {
                "gene": gene_index,
                "training_mean": means,
                "training_detected_cells": detected,
                "eligible": eligible,
                "readout": gene_index.isin(readouts),
            }
        ),
    }


class PriorBuilder(_PriorBuilder):
    """Reuse resource construction while auditing/rescuing each constituent gene."""

    def __init__(self, adata, hgnc_file, output_dir, **kwargs):
        pp.validate_anndata(adata)
        super().__init__(adata, hgnc_file, output_dir, **kwargs)
        by_gene = {}
        for row in (
            adata.obs[["fusepert_perturbation", "fusepert_split"]]
            .drop_duplicates()
            .itertuples(index=False)
        ):
            for gene in genes(row[0]):
                by_gene.setdefault(gene, set()).add(str(row[1]))
        self.mapper.splits = {g: "|".join(sorted(v)) for g, v in by_gene.items()}
        self.mapper.targets = sorted(by_gene)


def save_prepared(adata, audits, output_path, reference_path, *, dataset):
    """Write fresh, isolated artifacts; never overwrite a prior experiment."""
    output_path, reference_path = Path(output_path), Path(reference_path)
    if output_path.exists() or reference_path.exists():
        raise FileExistsError(
            "prepared experiment exists; reuse it or choose a new split directory"
        )
    ref = evaluation.create_reference(adata, dataset=dataset)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    for name, table in audits.items():
        table.to_csv(output_path.parent / f"{name}.csv", index=name == "excluded_cells")
    with ad.settings.override(allow_write_nullable_strings=True):
        adata.write_h5ad(output_path, compression="gzip")
    evaluation.save_reference(ref, reference_path)
    (output_path.parent / "experiment.json").write_text(
        json.dumps(dict(adata.uns["fusepert"]["experiment"]), indent=2) + "\n"
    )
    return ref
