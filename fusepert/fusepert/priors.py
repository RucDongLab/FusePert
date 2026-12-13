"""Adapters for gene features and biological graph resources.

Resource identifiers are aligned to the registered gene space. Builders apply
resource-specific feature processing and graph thresholds; callers supply paths.
Coverage reports are optional.
"""

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from . import pp
from .identifiers import PerturbationResourceMatcher, QARS_HGNC_ID


def clean_symbol(value):
    return str(value).strip().upper()


def annotate_qars_identity(adata, hgnc_file, output_dir):
    """Resolve the explicit QARS/QARS1 identity without changing any model axis."""
    nodes = [gene for gene in ("QARS", "QARS1") if gene in adata.var_names]
    columns = [
        "graph_gene",
        "previous_hgnc_symbol",
        "previous_hgnc_id",
        "hgnc_symbol",
        "hgnc_id",
        "mapping_policy",
    ]
    records = []
    if nodes:
        hgnc = pd.read_csv(hgnc_file, sep="\t", dtype=str).fillna("")
        if not {"symbol", "hgnc_id"}.issubset(hgnc):
            raise ValueError("QARS correction requires HGNC symbol and hgnc_id")
        selected = hgnc.loc[hgnc.symbol.map(clean_symbol).eq("QARS1")]
        if "status" in selected:
            selected = selected.loc[selected.status.eq("Approved")]
        if len(selected) != 1 or not str(selected.iloc[0].hgnc_id).strip():
            raise ValueError(
                "Expected one approved QARS1 HGNC identity; check HGNC_FILE"
            )
        record = selected.iloc[0]
        if str(record.hgnc_id) != QARS_HGNC_ID:
            raise ValueError("QARS1 must resolve to HGNC:9751")
        fields = {
            "fusepert_hgnc_symbol": "QARS1",
            "fusepert_hgnc_id": str(record.hgnc_id),
            "fusepert_hgnc_previous_symbols": str(record.get("prev_symbol", "")),
            "fusepert_hgnc_alias_symbols": str(record.get("alias_symbol", "")),
            "fusepert_ensembl_gene_id": str(record.get("ensembl_gene_id", "")),
            "fusepert_hgnc_match_type": "explicit_QARS_QARS1_identity",
        }
        for gene in nodes:
            old_symbol = (
                adata.var.loc[gene, "fusepert_hgnc_symbol"]
                if "fusepert_hgnc_symbol" in adata.var
                else ""
            )
            old_id = (
                adata.var.loc[gene, "fusepert_hgnc_id"]
                if "fusepert_hgnc_id" in adata.var
                else ""
            )
            records.append(
                {
                    "graph_gene": gene,
                    "previous_hgnc_symbol": ""
                    if pd.isna(old_symbol)
                    else str(old_symbol),
                    "previous_hgnc_id": "" if pd.isna(old_id) else str(old_id),
                    "hgnc_symbol": "QARS1",
                    "hgnc_id": str(record.hgnc_id),
                    "mapping_policy": "explicit_QARS_QARS1_identity_keep_graph_names",
                }
            )
        for column, value in fields.items():
            if column not in adata.var:
                adata.var[column] = ""
            adata.var[column] = adata.var[column].astype(object)
            adata.var.loc[nodes, column] = value
    audit = pd.DataFrame(records, columns=columns)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_dir / "qars_hgnc_identity.csv", index=False)
    return audit


def restore_qars_text_embedding_rows(
    raw, mapped, gene_column, identity_audit, mapping_audit, output_dir
):
    """Use an existing vector of the confirmed same gene; never synthesize a vector.

    Exact/current matches already loaded remain untouched, including invalid rows.
    A missing node can use raw QARS1 (preferred) or QARS, after HGNC confirmation.
    This also handles both names being present as distinct GEARS graph nodes.
    """
    result = mapped.copy()
    records = []
    for gene in identity_audit.graph_gene:
        selected = result[gene_column].astype(str).eq(gene)
        if selected.any():
            matches = mapping_audit.loc[
                mapping_audit.status.eq("matched")
                & mapping_audit.adata_var_name.eq(gene)
            ]
            source = str(matches.iloc[0].input_identifier) if len(matches) else gene
            status = "existing_exact_or_current_match"
        else:
            (source, status) = ("", "no_QARS_or_QARS1_source_vector")
            for name in ("QARS1", "QARS"):
                rows = raw.loc[raw[gene_column].map(clean_symbol).eq(name)]
                if len(rows):
                    copied = rows.iloc[:1].copy()
                    copied[gene_column] = gene
                    result = pd.concat([result, copied], ignore_index=True)
                    (source, status) = (name, "explicit_same_HGNC_source_vector")
                    break
        records.append(
            {
                "graph_gene": gene,
                "source_text_embedding_symbol": source,
                "hgnc_symbol": "QARS1",
                "mapping_status": status,
            }
        )
    audit = pd.DataFrame(
        records,
        columns=[
            "graph_gene",
            "source_text_embedding_symbol",
            "hgnc_symbol",
            "mapping_status",
        ],
    )
    audit.to_csv(Path(output_dir) / "qars_text_embedding_mapping.csv", index=False)
    return (result, audit)


def audit_text_embedding_perturbation_coverage(
    adata, text_embedding, gene_column, output_dir, *, require_test_coverage=False
):
    """Audit mapped source vectors before PCA, NaN replacement, or zero filling."""
    import warnings

    numeric_columns = [
        c
        for c in text_embedding.select_dtypes(include=[np.number]).columns
        if c != gene_column
    ]
    quality_rows = []
    if len(text_embedding):
        if numeric_columns:
            vectors = text_embedding[numeric_columns].to_numpy(dtype=np.float32)
        else:
            array_column = next(
                (
                    c
                    for c in text_embedding.columns
                    if c != gene_column
                    and len(text_embedding[c].dropna())
                    and isinstance(
                        text_embedding[c].dropna().iloc[0], (list, tuple, np.ndarray)
                    )
                ),
                None,
            )
            if array_column is None:
                raise ValueError(
                    "Text embedding table has no numeric or array-valued embedding columns"
                )
            vectors = text_embedding[array_column].tolist()
        for gene, vector in zip(text_embedding[gene_column].astype(str), vectors):
            try:
                values = np.asarray(vector, dtype=np.float32)
                if values.ndim != 1 or not values.size:
                    status = "invalid_shape"
                elif not np.isfinite(values).all():
                    status = "nonfinite_embedding"
                elif not np.any(values != 0):
                    status = "zero_embedding"
                else:
                    status = "available"
                dimension = values.size if values.ndim == 1 else 0
            except (TypeError, ValueError):
                (status, dimension) = ("invalid_embedding", 0)
            quality_rows.append(
                {
                    "perturbation": gene,
                    "text_embedding_status": status,
                    "text_embedding_source_dimension": dimension,
                }
            )
        del vectors
    quality = pd.DataFrame(
        quality_rows,
        columns=[
            "perturbation",
            "text_embedding_status",
            "text_embedding_source_dimension",
        ],
    )
    if quality.perturbation.duplicated().any():
        raise ValueError(
            "Audit requires the same deduplicated Text embedding table used for feature registration"
        )
    obs = adata.obs.loc[adata.obs["fusepert_is_perturbed"].to_numpy(bool)]
    cells = pd.DataFrame(
        {
            "split": obs["fusepert_split"].to_numpy(str),
            "perturbation": obs["fusepert_perturbation"].to_numpy(str),
            "batch": obs["fusepert_batch"].to_numpy(str),
            "context": obs["context"].to_numpy(str)
            if "context" in obs
            else "single_context",
        }
    )
    coverage = (
        cells.groupby(["split", "perturbation"], observed=True)
        .agg(
            n_cells=("perturbation", "size"),
            n_batches=("batch", "nunique"),
            n_contexts=("context", "nunique"),
            contexts=("context", lambda x: "|".join(sorted(set(x)))),
        )
        .reset_index()
        .merge(quality, on="perturbation", how="left", validate="many_to_one")
    )
    coverage["text_embedding_status"] = coverage.text_embedding_status.fillna(
        "missing_embedding"
    )
    coverage["text_embedding_source_dimension"] = (
        coverage.text_embedding_source_dimension.fillna(0).astype(int)
    )
    coverage["has_text_embedding_row"] = coverage.text_embedding_status.ne(
        "missing_embedding"
    )
    coverage["has_valid_text_embedding"] = coverage.text_embedding_status.eq(
        "available"
    )
    coverage["is_hvg"] = coverage.perturbation.isin(
        adata.var.loc[
            adata.var["fusepert_expression_readout"].to_numpy(bool),
            "fusepert_gene_symbol",
        ].astype(str)
    )
    summary_rows = []
    for split in ["train", "val", "test"]:
        part = coverage.loc[coverage.split.eq(split)]
        ok = part.has_valid_text_embedding
        summary_rows.append(
            {
                "split": split,
                "n_perturbation_genes": len(part),
                "n_with_valid_text_embedding": int(ok.sum()),
                "n_missing_text_embedding": int((~part.has_text_embedding_row).sum()),
                "n_invalid_text_embedding": int(
                    (part.has_text_embedding_row & ~ok).sum()
                ),
                "coverage_percent": 100.0 * float(ok.mean()) if len(part) else np.nan,
                "n_cells": int(part.n_cells.sum()),
                "n_affected_cells": int(part.loc[~ok, "n_cells"].sum()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    test = coverage.loc[coverage.split.eq("test")].reset_index(drop=True)
    missing = test.loc[~test.has_valid_text_embedding].reset_index(drop=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "text_embedding_coverage_summary": summary,
        "text_embedding_perturbation_coverage": coverage,
        "text_embedding_test_perturbation_coverage": test,
        "text_embedding_test_missing_genes": missing,
    }.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    adata.uns["text_embedding_coverage"] = {
        "definition": "mapped_source_embedding_before_PCA_finite_nonzero_no_imputation",
        "require_test_coverage": bool(require_test_coverage),
        "summary": summary.copy(),
        "test_perturbations": test.copy(),
    }
    print(
        "Text embedding coverage of perturbation targets (controls excluded; genes counted once per split):"
    )
    print(summary.to_string(index=False))
    if len(missing):
        message = f"TEST Text embedding coverage incomplete: {len(missing)}/{len(test)} perturbation genes, {int(missing.n_cells.sum())} affected test cells. See {output_dir / 'text_embedding_test_missing_genes.csv'}"
        print("\n" + message)
        print(missing.to_string(index=False))
        if require_test_coverage:
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=2)
    elif len(test):
        print(
            f"TEST Text embedding coverage: {len(test)}/{len(test)} genes (100%); all source vectors finite and nonzero."
        )
    else:
        print("No test perturbation cells found; test coverage is not defined.")
    return (summary, coverage)


def read_gct_13(path):
    with Path(path).open("r") as handle:
        if handle.readline().strip() != "#1.3":
            raise ValueError(f"not a GCT 1.3 file: {path}")
        (n_rows, n_samples, n_row_metadata, n_column_metadata) = map(
            int, handle.readline().strip().split("\t")
        )
        header = handle.readline().rstrip("\r\n").split("\t")
        row_fields = 1 + n_row_metadata
        sample_ids = header[row_fields:]
        column_metadata = {}
        for _ in range(n_column_metadata):
            fields = handle.readline().rstrip("\r\n").split("\t")
            fields += [""] * max(0, row_fields + n_samples - len(fields))
            column_metadata[fields[0]] = fields[row_fields : row_fields + n_samples]
    table = pd.read_csv(
        path, sep="\t", header=None, skiprows=3 + n_column_metadata, low_memory=False
    )
    if table.shape != (n_rows, row_fields + n_samples):
        raise ValueError("GCT dimensions disagree with its header")
    profiles = table.iloc[:, row_fields:].to_numpy(dtype=np.float32).T
    return (pd.DataFrame(column_metadata, index=sample_ids), profiles)


class PriorBuilder:
    """Build individual priors for a registered AnnData without changing its axes.

    Parameters
    ----------
    adata : anndata.AnnData
        Expression data from preprocessing, registered with
        :func:`fusepert.pp.setup_anndata` and annotated with HGNC identifiers.
    hgnc_file : path-like
        Local HGNC complete-set TSV.
    output_dir : path-like
        Directory for mapping reports and optional coverage tables.
    verbose : bool
        Print per-resource mapping summaries. Defaults to False.
    """

    def __init__(self, adata, hgnc_file, output_dir, *, verbose=False):
        self.adata = adata
        self.hgnc_file = Path(hgnc_file)
        self.output_dir = Path(output_dir)
        self.mapping_dir = self.output_dir / "identifier_mappings"
        self.mapping_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.identity_audit = annotate_qars_identity(
            adata, self.hgnc_file, self.mapping_dir
        )
        self.mapper = PerturbationResourceMatcher(
            adata, self.hgnc_file, self.output_dir, verbose=verbose
        )

    def _mapped_table(self, table, gene_column, resource_name, *, deduplicate):
        source = table.reset_index(drop=True).copy()
        audit = pp.match_gene_identifiers(
            self.adata,
            source[gene_column],
            resource_name=resource_name,
            symbol_match_mode="current",
            output_dir=self.mapping_dir,
            verbose=False,
        )
        mapped = self.mapper.map_table(
            source, gene_column, audit, resource_name, deduplicate=deduplicate
        )
        return (mapped, audit)

    def _finish(self):
        path = self.output_dir / "perturbation_identifier_remapping.csv"
        if path.exists():
            self.adata.uns["perturbation_identifier_remapping"] = pd.read_csv(
                path, keep_default_na=False
            )

    def text_embedding(
        self,
        path,
        *,
        provider_model=None,
        audit_coverage=False,
        require_test_coverage=False,
    ):
        """Register LLM-derived text features and return the mapped source table.

        The provider is descriptive metadata (for example, ``provider_model="Qwen"``).
        All providers use the existing ``llm_text_embedding`` storage key and the
        same 512-dimensional model input, alignment, and missing-feature policy.
        Coverage reports are opt-in and use provider-independent names.
        """
        raw = pd.read_feather(path)
        gene_candidates = [
            "gene_symbol",
            "symbol",
            "gene",
            "Gene",
            "genes",
            "preferred_name",
        ]
        gene_column = next((column for column in gene_candidates if column in raw))
        (embeddings, mapping_audit) = self._mapped_table(
            raw, gene_column, "llm_text_embedding", deduplicate=True
        )
        for destination, source in {"TBCE-1": "TBCE", "HSPA14-1": "HSPA14"}.items():
            if (
                destination not in self.adata.var_names
                or source not in self.adata.var_names
            ):
                continue
            source_rows = embeddings.loc[embeddings[gene_column].astype(str).eq(source)]
            if len(source_rows) == 1 and (
                not embeddings[gene_column].astype(str).eq(destination).any()
            ):
                copied = source_rows.copy()
                copied[gene_column] = destination
                embeddings = pd.concat([embeddings, copied], ignore_index=True)
        (embeddings, qars_mapping) = restore_qars_text_embedding_rows(
            raw,
            embeddings,
            gene_column,
            self.identity_audit,
            mapping_audit,
            self.mapping_dir,
        )
        self.adata.uns["qars_identifier_mapping"] = {
            "hgnc_identity": self.identity_audit.copy(),
            "text_embedding_source_mapping": qars_mapping.copy(),
            "hgnc_file": str(self.hgnc_file),
        }
        if audit_coverage or require_test_coverage:
            audit_text_embedding_perturbation_coverage(
                self.adata,
                embeddings,
                gene_column,
                self.output_dir,
                require_test_coverage=require_test_coverage,
            )
            self.adata.uns["text_embedding_coverage"]["source_file"] = str(path)
        pp.set_gene_features(
            self.adata,
            embeddings,
            key_added="llm_text_embedding",
            output_dim=512,
            standardize=False,
            imputation_graph=None,
            metadata={
                "source_file": str(path),
                **({"provider_model": provider_model} if provider_model else {}),
            },
            verbose=False,
        )
        self._finish()
        return embeddings

    def string(self, links_file, info_file, *, topk=20, minimum_score=0.0):
        """Build STRING support from protein links and protein metadata."""
        string_info = pd.read_csv(info_file, sep="\t", compression="gzip")
        string_info.columns = [str(column).lstrip("#") for column in string_info]
        (mapped_info, string_info_audit) = self._mapped_table(
            string_info, "preferred_name", "string_preferred_name", deduplicate=False
        )
        protein_to_gene = (
            mapped_info.groupby("string_protein_id")["preferred_name"]
            .agg(lambda x: list(dict.fromkeys(x.astype(str))))
            .to_dict()
        )
        raw_links = pd.read_csv(
            links_file,
            sep="\\s+",
            compression="gzip",
            usecols=["protein1", "protein2", "combined_score"],
        )
        string_edges = (
            pd.DataFrame(
                {
                    "gene_a": raw_links["protein1"].map(protein_to_gene),
                    "gene_b": raw_links["protein2"].map(protein_to_gene),
                    "combined_score": pd.to_numeric(
                        raw_links["combined_score"], errors="raise"
                    ),
                }
            )
            .dropna()
            .explode("gene_a")
            .explode("gene_b")
        )
        pp.string_graph(
            self.adata,
            string_edges,
            source_key="gene_a",
            target_key="gene_b",
            score_key="combined_score",
            key_added="string",
            minimum_score=minimum_score,
            score_scale=1000.0,
            topk=topk,
            verbose=False,
        )
        self._finish()

    def go(self, path, *, topk=20, threshold=0.1):
        """Build a GO Jaccard graph from a gene-to-terms pickle."""
        with Path(path).open("rb") as handle:
            raw_gene2go = pickle.load(handle)
        go_symbols = list(raw_gene2go)
        go_table = pd.DataFrame(
            {"gene_symbol": go_symbols, "terms": [raw_gene2go[g] for g in go_symbols]}
        )
        (matched_go, go_audit) = self._mapped_table(
            go_table, "gene_symbol", "gene2go", deduplicate=False
        )
        gene2go = {}
        for node, terms in matched_go[["gene_symbol", "terms"]].itertuples(index=False):
            gene2go.setdefault(node, set()).update(terms)
        pp.go_graph(
            self.adata,
            gene2go,
            key_added="go",
            topk=topk,
            threshold=threshold,
            min_term_size=2,
            max_term_size=500,
            verbose=False,
        )
        self._finish()

    def depmap(self, path, *, topk=20, threshold=0.1):
        """Build a dependency-correlation graph from Chronos gene effects."""
        depmap_columns = pd.read_csv(path, nrows=0).columns.tolist()
        (model_column, raw_gene_columns) = (depmap_columns[0], depmap_columns[1:])
        depmap_header = pd.DataFrame(
            {
                "source_column": raw_gene_columns,
                "source_gene": [
                    clean_symbol(column.split(" (")[0]) for column in raw_gene_columns
                ],
            }
        )
        (depmap_choices, depmap_audit) = self._mapped_table(
            depmap_header, "source_gene", "depmap_gene_columns", deduplicate=True
        )
        usecols = [
            model_column,
            *dict.fromkeys(depmap_choices["source_column"].tolist()),
        ]
        depmap = pd.read_csv(path, usecols=usecols, low_memory=False)
        depmap_values = depmap.loc[:, depmap_choices["source_column"].tolist()].copy()
        depmap_values.columns = depmap_choices["source_gene"].tolist()
        depmap = pd.concat([depmap[[model_column]], depmap_values], axis=1)
        pp.depmap_graph(
            self.adata,
            depmap,
            model_key=model_column,
            key_added="depmap",
            feature_key="depmap_dependency_profile",
            topk=topk,
            threshold=threshold,
            mutual=False,
            min_model_coverage=0.8,
            binary=True,
            verbose=False,
        )
        self._finish()

    def jump(self, path, *, key="jump_crispr", n_neighbors=20, threshold=0.1):
        """Build a JUMP CRISPR or ORF cosine graph from median GCT profiles."""
        if key not in {"jump_crispr", "jump_orf"}:
            raise ValueError("key must be jump_crispr or jump_orf")
        (jump_metadata, jump_profiles) = read_gct_13(path)
        symbol_column = next(
            (
                column
                for column in (
                    "Approved_Symbol",
                    "Metadata_Approved_Symbol",
                    "approved_symbol",
                )
                if column in jump_metadata
            )
        )
        jump_symbols = jump_metadata[symbol_column].map(clean_symbol).to_numpy(str)
        rows_by_symbol = {}
        for row, symbol in enumerate(jump_symbols):
            if symbol:
                rows_by_symbol.setdefault(symbol, []).append(row)
        (valid_symbols, valid_profiles) = ([], [])
        for symbol, rows in rows_by_symbol.items():
            profile = np.nanmedian(jump_profiles[rows], axis=0).astype(np.float32)
            if not np.isfinite(profile).all() or np.linalg.norm(profile) <= 1e-08:
                continue
            valid_symbols.append(symbol)
            valid_profiles.append(profile)
        (aligned_profiles, aligned_nodes) = self.mapper.profile_pairs(
            valid_symbols, valid_profiles, key
        )
        pp.set_gene_features(
            self.adata,
            np.stack(aligned_profiles),
            gene_names=aligned_nodes,
            key_added=f"{key}_morphology_profile",
            standardize=False,
            imputation_graph=None,
            metadata={
                "source_file": str(path),
                "modality": "CRISPR morphology"
                if key == "jump_crispr"
                else "ORF morphology",
            },
            verbose=False,
        )
        pp.neighbors_graph(
            self.adata,
            feature_key=f"{key}_morphology_profile",
            key_added=key,
            n_neighbors=n_neighbors,
            threshold=threshold,
            mutual=False,
            binary=True,
            source_name="Nature Methods JUMP CRISPR"
            if key == "jump_crispr"
            else "Nature Methods JUMP ORF",
            verbose=False,
        )
        self._finish()

    def esm2(self, path, *, n_neighbors=20, threshold=0.8):
        """Build an ESM2 graph from raw sequence embeddings (union kNN)."""
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        esm2_raw = pd.read_feather(path)
        esm2_gene_column = next(
            (
                column
                for column in (
                    "gene_symbol",
                    "symbol",
                    "gene",
                    "Gene",
                    "genes",
                    "preferred_name",
                )
                if column in esm2_raw
            )
        )
        (esm2, esm2_audit) = self._mapped_table(
            esm2_raw, esm2_gene_column, "esm2_embedding", deduplicate=True
        )
        pp.set_gene_features(
            self.adata,
            esm2,
            key_added="esm2_embedding",
            output_dim=None,
            standardize=False,
            imputation_graph=None,
            metadata={
                "provider_model": "ESM2",
                "source_file": str(path),
                "dimensionality_reduction": "none",
            },
            verbose=False,
        )
        (esm2_features, esm2_present) = pp.get_gene_features(
            self.adata, "esm2_embedding"
        )
        esm2_metadata = self.adata.uns["fusepert"]["features"]["esm2_embedding"][
            "metadata"
        ]
        if esm2_metadata["input_dimension"] != esm2_features.shape[1]:
            raise RuntimeError(
                "ESM2 dimensions changed; expected raw features without PCA"
            )
        pp.neighbors_graph(
            self.adata,
            feature_key="esm2_embedding",
            key_added="esm2",
            n_neighbors=n_neighbors,
            threshold=threshold,
            mutual=False,
            binary=True,
            source_name="ESM2 protein-sequence cosine similarity",
            verbose=False,
        )
        self._finish()


__all__ = ["PriorBuilder", "audit_text_embedding_perturbation_coverage", "read_gct_13"]
