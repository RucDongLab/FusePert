"""GEO count-recovery primitives for the Adamson pilot and UPR experiments."""

from pathlib import Path
import gzip
import re
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


def locate_geo_files(experiments, experiment_dirs):
    (files, missing) = ({}, [])
    for experiment, prefix in experiments.items():
        folder = experiment_dirs[experiment]
        for suffix in (
            "matrix.mtx.txt.gz",
            "genes.tsv.gz",
            "barcodes.tsv.gz",
            "cell_identities.csv.gz",
        ):
            name = f"{prefix}_{suffix}"
            options = (folder / name, folder / name.removesuffix(".gz"))
            existing = next((path for path in options if path.is_file()), None)
            if existing is None:
                missing.append(str(options[0]))
            else:
                files[name] = existing
    if missing:
        raise FileNotFoundError("Missing original GEO inputs:\n" + "\n".join(missing))
    return files


def gem_group_from_source_barcode(barcode):
    match = re.fullmatch("[ACGTN]+-([1-9][0-9]*)", str(barcode))
    if match is None:
        raise ValueError(
            f"Unexpected original barcode format; cannot infer GEM group: {barcode!r}"
        )
    return match.group(1)


def read_source_metadata(prefix, files):
    genes = pd.read_csv(
        files[f"{prefix}_genes.tsv.gz"],
        sep="\t",
        header=None,
        dtype=str,
        names=["ensembl_id", "gene_symbol"],
        keep_default_na=False,
    )
    barcodes = pd.read_csv(
        files[f"{prefix}_barcodes.tsv.gz"], sep="\t", header=None, dtype=str
    )[0]
    if genes.ensembl_id.duplicated().any() or barcodes.duplicated().any():
        raise ValueError(
            f"{prefix}: original Ensembl IDs and full barcodes must be unique"
        )
    metadata = pd.read_csv(
        files[f"{prefix}_cell_identities.csv.gz"],
        index_col=0,
        dtype=str,
        keep_default_na=False,
    )
    metadata.columns = metadata.columns.str.strip().str.replace(" ", "_")
    metadata = (
        metadata.reset_index()
        .drop_duplicates()
        .set_index(metadata.index.name or "index")
    )
    if not metadata.index.is_unique:
        raise ValueError(f"{prefix}: conflicting source metadata for the same barcode")
    if "guide_identity" not in metadata:
        raise ValueError(f"{prefix}: missing guide_identity")
    return {
        "genes": genes,
        "barcodes": pd.Index(barcodes),
        "metadata": metadata,
        "matrix_path": files[f"{prefix}_matrix.mtx.txt.gz"],
    }


def read_source_counts(source):
    path = source["matrix_path"]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        matrix = sparse.csr_matrix(mmread(handle).T)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.shape != (len(source["barcodes"]), len(source["genes"])):
        raise ValueError("Raw matrix, genes, and barcodes have inconsistent dimensions")
    data = matrix.data
    if (
        not np.isfinite(data).all()
        or (data < 0).any()
        or (not np.equal(data, np.floor(data)).all())
    ):
        raise ValueError("Raw counts must be nonnegative integers")
    if len(data) and data.max() > np.iinfo(np.int32).max:
        raise ValueError("Counts exceed int32; check the source matrix")
    return matrix.astype(np.int32)


def align_genes(gears_var, source_genes):
    raw_ids = dict(zip(source_genes.ensembl_id, source_genes.index))
    symbols = (
        gears_var["gene_name"].astype(str)
        if "gene_name" in gears_var
        else pd.Series(gears_var.index, index=gears_var.index)
    )
    raw_unique = source_genes.loc[~source_genes.gene_symbol.duplicated(keep=False)]
    raw_symbols = dict(zip(raw_unique.gene_symbol, raw_unique.index))
    unique_symbols = ~symbols.duplicated(keep=False)
    (positions, reasons) = ([], [])
    for i, (var_name, symbol) in enumerate(zip(gears_var.index.astype(str), symbols)):
        explicit_ids = [
            str(gears_var.iloc[i][col])
            for col in ("ensembl_id", "ensembl_gene_id")
            if col in gears_var
        ]
        ids = {raw_ids[x] for x in [var_name, *explicit_ids] if x in raw_ids}
        if len(ids) == 1:
            positions.append(next(iter(ids)))
            reasons.append("exact_ensembl")
        elif not ids and unique_symbols.iloc[i] and (symbol in raw_symbols):
            positions.append(raw_symbols[symbol])
            reasons.append("unique_exact_symbol")
        else:
            positions.append(-1)
            reasons.append("unresolved_gene_identifier")
    positions = np.asarray(positions, dtype=int)
    duplicates = pd.Series(positions).duplicated(keep=False).to_numpy() & (
        positions >= 0
    )
    positions[duplicates] = -1
    for i in np.flatnonzero(duplicates):
        reasons[i] = "multiple_GEARS_columns_for_same_raw_gene"
    return (positions, reasons)


def barcode_candidates(cell_name, sources):
    aliases = {str(cell_name)}
    match = re.fullmatch("([ACGTN]+-\\d+)(?:-\\d+)+", str(cell_name))
    if match:
        aliases.add(match.group(1))
    return [
        (experiment, source["barcode_index"][barcode], barcode)
        for (experiment, source) in sources.items()
        for barcode in sorted(aliases)
        if barcode in source["barcode_index"]
    ]


def compare_profile(
    log_expression,
    raw_counts,
    *,
    min_positive_genes=20,
    log_atol=0.0001,
    log_rtol=0.0001,
):
    y = np.asarray(log_expression, dtype=np.float64)
    x = np.asarray(raw_counts, dtype=np.float64)
    result = {
        "profile_pass": False,
        "fit_scale": np.nan,
        "max_log_error": np.nan,
        "n_positive_genes": 0,
        "profile_reason": "invalid_expression",
    }
    if not np.isfinite(y).all() or (y < 0).any() or y.max(initial=0) > 50:
        return result
    positive = (x > 0) & (y > 0)
    result["n_positive_genes"] = int(positive.sum())
    if positive.sum() < min_positive_genes:
        result["profile_reason"] = "insufficient_positive_genes"
        return result
    scale = float(np.median(np.expm1(y[positive]) / x[positive]))
    expected = np.log1p(scale * x)
    error = np.abs(y - expected)
    passed = scale > 0 and np.all(error <= log_atol + log_rtol * np.abs(y))
    result.update(
        profile_pass=bool(passed),
        fit_scale=scale,
        max_log_error=float(error.max()),
        profile_reason="consistent_with_scaled_log1p_counts"
        if passed
        else "expression_mismatch",
    )
    return result


def choose_cells(cell_names, candidates):
    rows = []
    groups = {
        int(i): group for (i, group) in candidates.groupby("gears_row", sort=False)
    }
    empty = candidates.iloc[:0]
    for i, cell in enumerate(cell_names):
        group = groups.get(i, empty)
        passed = group.loc[group.profile_pass.eq(True)]
        row = {
            "gears_row": i,
            "gears_cell": str(cell),
            "n_candidates": len(group),
            "n_profile_matches": len(passed),
            "status": "barcode_not_found",
            "source_experiment": "",
            "source_row": -1,
            "source_barcode": "",
        }
        if len(passed) == 1:
            p = passed.iloc[0]
            row.update(
                status="matched",
                source_experiment=p.source_experiment,
                source_row=int(p.source_row),
                source_barcode=p.source_barcode,
            )
        elif len(passed) > 1:
            row["status"] = "ambiguous_multiple_expression_matches"
        elif len(group):
            row["status"] = "no_verified_expression_match"
        rows.append(row)
    audit = pd.DataFrame(rows)
    matched = audit.status.eq("matched")
    conflicts = audit.loc[matched].duplicated(
        ["source_experiment", "source_row"], keep=False
    )
    audit.loc[audit.loc[matched].index[conflicts], "status"] = (
        "conflict_raw_cell_reused"
    )
    return audit


def correct_adamson_labels(obs, report_dir=None):
    """Correct guide labels and exclude epistasis/unresolved sources.

    Diagnostic CSVs are written only when ``report_dir`` is explicitly supplied.
    Cell selection and corrected metadata are identical in either mode.
    """
    required = [
        "condition",
        "source_experiment",
        "source_guide_identity",
        "recovery_status",
        "gem_well",
    ]
    missing = [key for key in required if key not in obs]
    if missing or not obs.index.is_unique:
        raise ValueError(
            f"Expected unique recovered cells and metadata; missing: {missing}"
        )
    result = obs.copy()
    if report_dir is not None:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        counts = result["condition"].value_counts()
        counts[counts.eq(0)].rename_axis("condition").rename("n_cells").to_csv(
            report_dir / "unused_condition_categories.csv"
        )
    already_corrected = (
        "label_policy" in result
        and result["label_policy"].eq("geo_guide_pilot_upr").all()
    )
    for key in ["condition", "perturbation_gene", "is_control", "control"]:
        if (
            not already_corrected
            and key in result
            and (f"gears_original_{key}" not in result)
        ):
            result[f"gears_original_{key}"] = result[key].copy()
    if "gears_original_condition" not in result:
        raise ValueError(
            "Corrected input is missing its original GEARS condition backup"
        )
    guide = result["source_guide_identity"].astype("string").fillna("").str.strip()
    gene = guide.str.split("_").str[0]
    experiment = result["source_experiment"].astype("string").fillna("")
    valid_source = experiment.isin(["10X001", "10X010"])
    is_control = gene.isin(["62(mod)", "63(mod)"])
    valid_gene = gene.str.fullmatch("[A-Za-z0-9][A-Za-z0-9.-]*", na=False)
    unavailable = guide.str.lower().isin(["", "*", "nan", "none", "na", "<na>"])
    verified = result["recovery_status"].eq("matched")
    keep = valid_source & verified & ~unavailable & (is_control | valid_gene)
    genes = gene.str.upper().where(~is_control, "CTRL")
    corrected = (genes + "+ctrl").where(~is_control, "ctrl").where(keep, "unresolved")
    if report_dir is not None:
        reason = pd.Series("kept", index=result.index)
        reason.loc[~(is_control | valid_gene) | unavailable] = (
            "missing_or_unparseable_guide"
        )
        reason.loc[~verified] = "unverified_source"
        reason.loc[~valid_source] = "unexpected_source_experiment"
        reason.loc[experiment.eq("10X005")] = "excluded_10X005"
        before = (
            result["gears_original_condition"].astype("string").fillna("unresolved")
        )
        audit = pd.DataFrame(
            {
                "source_experiment": experiment,
                "gem_well": result["gem_well"].astype(str),
                "source_guide_identity": guide,
                "condition_before": before,
                "condition_after": corrected,
                "reason": reason,
                "n_controls_before": before.eq("ctrl"),
                "n_controls_after": keep & is_control,
                "n_perturbed_after": keep & ~is_control,
                "n_changed": keep & before.ne(corrected),
                "n_kept": keep,
            },
            index=result.index,
        )
        audit.to_csv(report_dir / "label_correction_cells.csv", index_label="cell_id")
        audit.loc[~keep].to_csv(
            report_dir / "excluded_cells.csv", index_label="cell_id"
        )
        for keys, name in [
            (["source_experiment"], "experiment_label_summary"),
            (["source_experiment", "gem_well"], "gem_well_label_summary"),
        ]:
            summary = audit.groupby(keys, observed=True).agg(
                n_cells_before=("reason", "size"),
                n_cells_after=("n_kept", "sum"),
                n_controls_before=("n_controls_before", "sum"),
                n_controls_after=("n_controls_after", "sum"),
                n_perturbed_after=("n_perturbed_after", "sum"),
                n_changed=("n_changed", "sum"),
            )
            summary["n_removed"] = summary["n_cells_before"] - summary["n_cells_after"]
            summary.to_csv(report_dir / f"{name}.csv")
        transitions = (
            audit.groupby(
                ["source_experiment", "condition_before", "condition_after", "reason"],
                observed=True,
            )
            .size()
            .rename("n_cells")
            .reset_index()
        )
        transitions.to_csv(report_dir / "label_transitions.csv", index=False)
    if not keep.any():
        raise ValueError("No cells with usable pilot/UPR guide labels")
    result = result.loc[keep].copy()
    result["condition"] = pd.Categorical(corrected.loc[keep].astype(str))
    result["perturbation_gene"] = genes.loc[keep].astype(str)
    result["is_control"] = is_control.loc[keep].to_numpy(bool)
    if "control" in result:
        result["control"] = result["is_control"].astype(int)
    result["label_policy"] = "geo_guide_pilot_upr"
    for key in result:
        if isinstance(result[key].dtype, pd.CategoricalDtype):
            result[key] = result[key].cat.remove_unused_categories()
    if report_dir is not None:
        result.groupby(
            ["condition", "perturbation_gene", "is_control"], observed=True
        ).size().rename("n_cells").reset_index().to_csv(
            report_dir / "perturbation_label_audit.csv", index=False
        )
    return result


PERTURBATION_ANNOTATION = {
    "schema_version": 2,
    "label_policy": "geo_guide_pilot_upr",
    "source_key": "source_guide_identity",
    "gene_key": "perturbation_gene",
    "control_key": "is_control",
    "control_label": "CTRL",
    "included_experiments": ["10X001", "10X010"],
    "excluded_experiments": ["10X005"],
    "guide_controls": ["62(mod)", "63(mod)"],
    "unresolved_guides": "excluded",
    "gene_symbols": "GEO guide prefix before underscore, uppercased; HGNC alignment in 01",
    "unused_categories": "removed_after_cell_selection",
}
