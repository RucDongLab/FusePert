"""Counts recovery, all-context feature selection, and target-control training."""

from pathlib import Path
from ..io import file_hash
import re
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

CONTROL_TOKENS = {
    "CTRL",
    "CONTROL",
    "NON-TARGETING",
    "NON_TARGETING",
    "NONTARGETING",
    "NTC",
}

# Historical target name in the source perturbation datasets. HGNC explicitly
# documents C18orf21 -> RMP24 (HGNC:28802); a newer pseudogene record also lists
# C18orf21, making an unrestricted previous-symbol lookup ambiguous.
# https://blog.genenames.org/hgnc/2025/05/22/Spring_Newsletter_2025
LEGACY_TARGET_IDENTITIES = {"C18ORF21": "HGNC:28802"}


class Symbols:
    def __init__(self, hgnc_file):
        from fusepert.identifiers import HGNCResolver

        table = pd.read_csv(hgnc_file, sep="\t", dtype=str).fillna("")
        self.resolver = HGNCResolver(table)
        if "status" in table:
            table = table.loc[table.status.eq("Approved")]
        self.ensembl = {}
        for row in table.to_dict("records"):
            if row.get("ensembl_gene_id"):
                self.ensembl.setdefault(row["ensembl_gene_id"], set()).add(
                    row["symbol"].upper()
                )

    def resolve(self, value, *, target=False, stable_id=None):
        token = re.sub(r"\s+\(\d+\)$", "", str(value).strip().upper())
        if re.fullmatch(r"ENSG\d+\.\d+", token):
            token = token.rsplit(".", 1)[0]
        ens = self.ensembl.get(token, set())
        if ens:
            symbol, status = (
                (next(iter(ens)), "ensembl") if len(ens) == 1 else ("", "ambiguous")
            )
        else:
            identity, status = self.resolver.identity(token)
            symbol = self.resolver.records.get(identity, {}).get("symbol", token)
            if status == "ambiguous_hgnc_identity":
                symbol = ""
                # An expression column's stable ID outranks the historical label.
                # In particular ENSG00000251647 must remain the pseudogene even
                # if an old expression annotation calls it C18orf21.
                if stable_id is not None:
                    stable_symbol, stable_status = self.resolve(stable_id)
                    if stable_status == "ensembl":
                        return stable_symbol, "ensembl_disambiguated"
                curated_id = LEGACY_TARGET_IDENTITIES.get(token)
                if curated_id:
                    record = self.resolver.records.get(curated_id)
                    if record is None or record["symbol"] not in {"C18ORF21", "RMP24"}:
                        raise ValueError(
                            f"HGNC resource lacks the verified C18orf21 identity {curated_id}"
                        )
                    symbol, status = record["symbol"], f"curated_legacy_{curated_id}"
        if not token or token in {"NAN", "NONE"}:
            symbol, status = "", "empty"
        if target and not symbol:
            details = ""
            if status == "ambiguous_hgnc_identity":
                for index in self.resolver.indexes:
                    owners = index.get(token, set())
                    if owners:
                        candidates = {
                            identity: self.resolver.records[identity]["symbol"]
                            for identity in sorted(owners)
                        }
                        details = f"; HGNC candidates: {candidates}"
                        break
            raise ValueError(
                f"Cannot uniquely resolve perturbation target {value!r}: {status}{details}"
            )
        return symbol, status

    def condition(self, value):
        parts = [p.strip().upper() for p in str(value).split("+")]
        targets = [p for p in parts if p and p not in CONTROL_TOKENS]
        if not targets:
            return "CTRL"
        if len(targets) != 1:
            raise ValueError(f"Expected a single perturbation: {value!r}")
        return self.resolve(targets[0], target=True)[0]

    def conditions(self, values):
        """Resolve observed labels once each, ignoring unused categorical levels."""
        # Filtering a categorical Series retains categories for excluded cells.
        # Series.map(callable) would also resolve those unobserved categories.
        observed = values.astype(object)
        mapping = {value: self.condition(value) for value in pd.unique(observed)}
        return observed.map(mapping)


def gene_mapping(var, symbols):
    raw_names = var["gene_name"] if "gene_name" in var else var.index
    # var_names commonly contain the original Ensembl gene IDs. Some inputs
    # instead retain them in an explicit annotation column.
    stable_ids = var["ensembl_gene_id"] if "ensembl_gene_id" in var else var.index
    rows = [
        (str(raw), str(stable), *symbols.resolve(raw, stable_id=stable))
        for raw, stable in zip(raw_names, stable_ids)
    ]
    return pd.DataFrame(
        rows, columns=["source_gene", "source_gene_id", "symbol", "mapping_status"]
    )


def check_counts(matrix):
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    for start in range(0, len(values), 1_000_000):
        block = values[start : start + 1_000_000]
        if (
            not np.isfinite(block).all()
            or (block < 0).any()
            or (np.abs(block - np.rint(block)) > 1e-5).any()
        ):
            raise ValueError(
                "Selected matrix is not finite nonnegative integer counts. Set counts_layer explicitly; normalized X is not counts."
            )


def align_rows(cohort, raw, specification, symbols):
    """Exact cell IDs first, or verified integer positions used by the cross cache."""
    names = pd.Index(cohort.index.astype(str))
    mode = specification.get("row_mapping", "auto")
    if mode not in {"auto", "obs_names", "positions"}:
        raise ValueError("row_mapping must be auto, obs_names, or positions")
    exact = raw.obs_names.is_unique and names.isin(raw.obs_names).all()
    if mode == "obs_names" or (mode == "auto" and exact):
        positions = raw.obs_names.get_indexer(names)
        if (positions < 0).any():
            raise ValueError("Cohort cell IDs are missing in the counts file")
        mapping = "obs_names"
    else:
        if not names.str.fullmatch(r"\d+").all():
            raise ValueError(
                "Cohort IDs are neither exact raw IDs nor integer positions; provide a verified mapping"
            )
        positions = names.to_numpy(np.int64)
        if (positions < 0).any() or (positions >= raw.n_obs).any():
            raise IndexError("Cross-cache positions are outside the counts file")
        mapping = "positions"
    if len(set(positions)) != len(positions):
        raise ValueError("Duplicate recovered cells within one context")
    target_key, batch_key = specification["target_key"], specification["batch_key"]
    # Position mapping without independent label/batch verification is unsafe.
    for key in (target_key, batch_key):
        if key not in raw.obs:
            raise KeyError(
                f"Counts obs[{key!r}] is missing; set target_key/batch_key in the counts_files configuration. Available columns: {raw.obs.columns.tolist()}"
            )
    raw_obs = raw.obs.iloc[positions]
    expected = symbols.conditions(cohort.condition).to_numpy(str)
    actual = symbols.conditions(raw_obs[target_key]).to_numpy(str)
    expected_batch = (
        cohort.batch.astype(str).str.replace(r"\.0$", "", regex=True).to_numpy()
    )
    actual_batch = (
        raw_obs[batch_key].astype(str).str.replace(r"\.0$", "", regex=True).to_numpy()
    )
    if not np.array_equal(expected, actual) or not np.array_equal(
        expected_batch, actual_batch
    ):
        bad = np.flatnonzero((expected != actual) | (expected_batch != actual_batch))
        raise ValueError(
            f"Counts/cohort gene or batch labels disagree for {len(bad)} cells; first cohort IDs: {names[bad[:10]].tolist()}"
        )
    return positions, mapping


def recover_matrix(raw, positions, mapping, genes, counts_layer="X", chunk_rows=2048):
    """Read only selected rows/columns; sum duplicate symbols in counts space."""
    columns = np.flatnonzero(mapping.symbol.isin(genes).to_numpy())
    destinations = pd.Index(genes).get_indexer(mapping.symbol.iloc[columns])
    merge = sparse.csr_matrix(
        (np.ones(len(columns), np.float32), (np.arange(len(columns)), destinations)),
        shape=(len(columns), len(genes)),
    )
    matrix = raw.X if counts_layer == "X" else raw.layers[counts_layer]
    blocks = []
    for start in range(0, len(positions), chunk_rows):
        rows = np.asarray(positions[start : start + chunk_rows])
        order = np.argsort(rows)
        # HDF5 requires increasing fancy indices. CSR slicing restores cohort order.
        block = sparse.csr_matrix(matrix[rows[order], :], dtype=np.float32)[:, columns]
        block = block[np.argsort(order)]
        check_counts(block)
        blocks.append(block @ merge)
    return sparse.vstack(blocks, format="csr")


def recover_cell_line_counts(config, output_dir):
    """Ignore the cross cache's X, var, and official splits completely."""
    project, out = Path(config["source_project_root"]), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    symbols = Symbols(project / config["hgnc_file"])
    cache = ad.read_h5ad(project / config["cross_cohort_file"], backed="r")
    cohort = cache.obs.copy()
    cache.file.close()
    specs = config["counts_files"]
    cohort = cohort.loc[cohort.cell_line.astype(str).isin(specs)].copy()
    mappings, available = {}, []
    for context, spec in specs.items():
        raw = ad.read_h5ad(project / spec["path"], backed="r")
        try:
            mappings[context] = gene_mapping(raw.var, symbols)
            mappings[context].to_csv(out / f"{context}_gene_mapping.csv", index=False)
            available.append(set(mappings[context].symbol) - {""})
        finally:
            raw.file.close()
    genes = sorted(set.intersection(*available))
    if not genes:
        raise ValueError("Counts matrices have no unambiguous common measured genes")
    matrices, observations, audits = [], [], []
    for context, spec in specs.items():
        local = cohort.loc[cohort.cell_line.astype(str).eq(context)].copy()
        if local.empty:
            raise ValueError(f"Cross cohort is missing {context}")
        raw = ad.read_h5ad(project / spec["path"], backed="r")
        try:
            positions, policy = align_rows(local, raw, spec, symbols)
            matrix = recover_matrix(
                raw, positions, mappings[context], genes, spec["counts_layer"]
            )
            local["cohort_cell_id"] = local.index.astype(str)
            local["raw_cell_id"] = raw.obs_names[positions].to_numpy(str)
            local["raw_row"] = positions
            local["row_mapping"] = policy
        finally:
            raw.file.close()
        local["context"] = context
        local["source_batch"] = local.batch.astype(str)
        local["fusepert_condition"] = symbols.conditions(local.condition).to_numpy(str)
        if not np.array_equal(
            local.control.astype(int).eq(1).to_numpy(),
            local.fusepert_condition.eq("CTRL").to_numpy(),
        ):
            raise ValueError(f"Inconsistent control flags in {context}")
        local.index = pd.Index(
            context + "::" + local.cohort_cell_id.astype(str), name="cell_id"
        )
        local = local[
            [
                "context",
                "source_batch",
                "fusepert_condition",
                "cohort_cell_id",
                "raw_cell_id",
                "raw_row",
                "row_mapping",
            ]
        ]
        matrices.append(matrix)
        observations.append(local)
        audits.append(
            dict(
                context=context,
                cells=len(local),
                controls=int(local.fusepert_condition.eq("CTRL").sum()),
                perturbations=local.loc[
                    local.fusepert_condition.ne("CTRL"), "fusepert_condition"
                ].nunique(),
                source_unique_genes=len(set(mappings[context].symbol) - {""}),
                common_measured_genes=len(genes),
            )
        )
    obs = pd.concat(observations)
    obs.to_csv(out / "cell_mapping.csv")
    pd.DataFrame(audits).to_csv(out / "cohort_summary.csv", index=False)
    return ad.AnnData(
        X=sparse.vstack(matrices, format="csr"), obs=obs, var=pd.DataFrame(index=genes)
    )


def recover_frangieh_counts(config, output_dir):
    import fusepert as fp

    project, out = Path(config["source_project_root"]), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    layer = config["frangieh_counts_layer"]
    raw = fp.datasets.read_scperturb_counts(
        project / config["frangieh_counts_file"],
        counts_layer=None if layer == "X" else layer,
    )
    fp.datasets.add_frangieh_batch_metadata(
        raw, project / config["frangieh_batch_mapping"]
    ).to_csv(out / "barcode_mapping.csv", index=False)
    raw, audit = fp.datasets.annotate_scperturb(
        raw, family="frangieh", technical_batch_key="gem_well"
    )
    audit.to_csv(out / "cell_label_audit.csv", index=False)
    symbols = Symbols(project / config["hgnc_file"])
    mapping = gene_mapping(raw.var, symbols)
    mapping.to_csv(out / "gene_mapping.csv", index=False)
    genes = sorted(set(mapping.symbol) - {""})
    matrix = recover_matrix(raw, np.arange(raw.n_obs), mapping, genes)
    obs = raw.obs[["context", "source_batch", "fusepert_condition"]].copy()
    obs["raw_cell_id"] = raw.obs_names.astype(str)
    obs["fusepert_condition"] = symbols.conditions(obs.fusepert_condition)
    obs.index = pd.Index(
        obs.context.astype(str) + "::" + obs.raw_cell_id.astype(str), name="cell_id"
    )
    obs.to_csv(out / "cell_mapping.csv")
    return ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=genes))


def assign_split(obs, spec, *, fixed_split_file):
    from ..splits import cross_assignments

    return cross_assignments(obs, spec, fixed_split_file)


def prepare_cross_context(
    counts, config, spec, *, output_dir, hvg_scope="all_contexts"
):
    """Prepare a held-out context using a fixed split and all-context HVGs.

    hvg_scope is explicit because all_contexts includes held-out responses in
    feature selection. Response training still uses source perturbations and
    controls only. Other feature-selection protocols are not implemented here.
    """
    if hvg_scope != "all_contexts":
        raise ValueError("This protocol requires hvg_scope=all_contexts")
    import scanpy as sc
    import fusepert as fp
    from ..pp import aggregate_perturbations

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    obs, partition = assign_split(
        counts.obs, spec, fixed_split_file=config["fixed_split_file"]
    )
    # Feature selection deliberately precedes use of the response split: every
    # context contributes controls AND perturbations under the same rule.
    hvg_counts = sparse.csr_matrix(counts.X)
    expressed = np.asarray((hvg_counts > 0).sum(0)).ravel()
    means = np.asarray(hvg_counts.mean(0)).ravel()
    eligible = (expressed >= config["min_gene_cells"]) & (
        means >= config["min_gene_mean"]
    )
    if not eligible.any():
        raise ValueError("No eligible readout genes in the all-context cohort")
    hvg = ad.AnnData(
        X=hvg_counts[:, eligible],
        obs=obs[["context"]].copy(),
        var=pd.DataFrame(index=counts.var_names[eligible]),
    )
    n_top = min(config["num_readouts"], hvg.n_vars)
    if n_top == hvg.n_vars:
        hvg.var["highly_variable"] = True
    else:
        sc.pp.highly_variable_genes(
            hvg,
            flavor="seurat_v3",
            n_top_genes=n_top,
            batch_key="context",
            subset=False,
        )
    readouts = hvg.var_names[hvg.var.highly_variable].tolist()
    stats = pd.DataFrame(
        {
            "gene": counts.var_names,
            "hvg_ncells": expressed,
            "hvg_mean": means,
            "eligible": eligible,
            "readout": counts.var_names.isin(readouts),
        }
    )
    stats.to_csv(out / "gene_selection.csv", index=False)
    obs[["context", "split", "fusepert_condition"]].to_csv(out / "hvg_cells.csv")
    targets = sorted(set(obs.fusepert_condition) - {"CTRL"})
    genes = [*readouts, *sorted(set(targets) - set(readouts))]
    measured = pd.Index(genes).isin(counts.var_names)
    columns = counts.var_names.get_indexer(np.asarray(genes)[measured])
    original = sparse.csr_matrix(counts.X[:, columns]).tocoo()
    matrix = sparse.csr_matrix(
        (original.data, (original.row, np.flatnonzero(measured)[original.col])),
        shape=(counts.n_obs, len(genes)),
    )
    var = pd.DataFrame(index=genes)
    var["fusepert_highly_variable"] = var.index.isin(readouts)
    var["fusepert_measured"] = measured
    result = ad.AnnData(X=matrix.copy(), obs=obs, var=var)
    result.layers["counts"] = matrix
    library = np.asarray(matrix[:, : len(readouts)].sum(1)).ravel()
    if (library <= 0).any():
        raise ValueError(
            "Some cohort cells have zero counts across all-context readouts; no cells were silently removed"
        )
    result.obs["fusepert_library_size"] = library.astype(np.float32)
    fp.pp.setup_anndata(
        result,
        perturbation_key="fusepert_condition",
        batch_key=["context", "source_batch"],
        split_key="split",
    )
    fp.pp.configure_training_outputs(result, include_measured_nonreadout_targets=True)
    fp.pp.normalize_expression(result, target_sum=config["normalization_target_sum"])
    fp.pp.compute_control_profiles(result)
    aggregate_perturbations(result, context_key="context", split_scope="context")
    result.uns["cross_context"] = {
        "target": spec["target"],
        "sources": np.asarray(spec["sources"], str),
        "split_file_sha256": file_hash(config["fixed_split_file"]),
        "readout_policy": "common_measured_all_context_all_cells_hvg",
        "target_controls": "training_inference_and_reference",
        "protocol_id": config["protocol"]["id"],
        "feature_selection_setting": "transductive",
    }
    fp.pp.validate_anndata(result)
    return result, partition


__all__ = [
    "recover_cell_line_counts",
    "recover_frangieh_counts",
    "prepare_cross_context",
]
