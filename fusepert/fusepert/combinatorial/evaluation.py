"""Shared artifact/coverage protocol with target errors averaged over both genes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from ..evaluation import (
    METRIC_NAMES,
    ComparisonResult,
    _mean,
    _metadata,
    _open,
    _pearson,
    _rows,
    _validate_prediction,
    make_prediction,
    save_prediction,
    save_reference,
)
from ..evaluation import (
    create_reference as _create_reference,
)
from ..evaluation import (
    validate_reference as _validate_reference,
)

__all__ = [
    "METRIC_NAMES",
    "ComparisonResult",
    "compare_predictions",
    "evaluate_model",
    "create_reference",
    "make_prediction",
    "save_prediction",
    "save_reference",
    "summarize_subgroups",
    "validate_reference",
]


def summarize_subgroups(result, condition_table, output_dir):
    """Report GEARS labels and final training exposure without mixing singles/pairs.

    Metrics are condition means on the comparison's common cell cohort. Centroid
    scores retain the original reference candidate set. Empty groups are listed
    with zero counts in subgroup_coverage.csv, never filled with artificial scores.
    Older combo_seen2 split tables are accepted for existing completed experiments.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    conditions = condition_table.copy()
    if "n_targets" not in conditions:
        conditions["n_targets"] = conditions.condition.str.count(r"\+") + 1
    actual = [
        ("seen_single" if seen else "unseen_single") if n == 1 else f"combo_seen{seen}"
        for n, seen in zip(conditions.n_targets, conditions.seen)
    ]
    if "subgroup" not in conditions:
        conditions["subgroup"] = actual
    if "training_subgroup" not in conditions:
        conditions["training_subgroup"] = actual
    fields = ["condition", "n_targets", "seen", "subgroup", "training_subgroup"]
    table = result.per_perturbation.merge(
        conditions[fields],
        left_on="perturbation",
        right_on="condition",
        how="left",
        validate="many_to_one",
    )
    if table["condition"].isna().any():
        raise ValueError("prediction conditions are missing from the split audit")
    metrics = [c for c in METRIC_NAMES if c in table and c != "pearson_delta_pooled"]

    def summarize(keys):
        grouped = table.groupby(["method", *keys], observed=True)
        values = grouped[metrics].mean().reset_index()
        counts = grouped.agg(
            n_conditions=("condition", "nunique"), n_cells=("n_cells", "sum")
        ).reset_index()
        return values.merge(counts, on=["method", *keys])

    strata = summarize(["n_targets", "seen"])
    strata.to_csv(output_dir / "metrics_by_seen.csv", index=False)
    summarize(["subgroup"]).to_csv(output_dir / "metrics_by_subgroup.csv", index=False)
    table.to_csv(output_dir / "per_condition_with_seen.csv", index=False)
    expected = conditions.loc[conditions.split.eq("test")]
    coverage = []
    for method in result.metrics.method:
        for group in ("unseen_single", "combo_seen0", "combo_seen1", "combo_seen2"):
            rows = table.loc[table.method.eq(method) & table.subgroup.eq(group)]
            coverage.append(
                {
                    "method": method,
                    "subgroup": group,
                    "expected_conditions": int(expected.subgroup.eq(group).sum()),
                    "evaluated_conditions": int(rows.condition.nunique()),
                    "evaluated_cells": int(rows.n_cells.sum()),
                }
            )
    pd.DataFrame(coverage).to_csv(output_dir / "subgroup_coverage.csv", index=False)
    return strata


def create_reference(adata, *, dataset, split="test", train_split="train"):
    """Build a shared evaluation artifact after checking combinatorial targets."""
    from . import pp

    pp.validate_anndata(adata)
    return _create_reference(
        adata, dataset=dataset, split=split, train_split=train_split
    )


def validate_reference(adata, reference):
    """Check both the combinatorial target contract and canonical reference data."""
    from . import pp

    pp.validate_anndata(adata)
    return _validate_reference(adata, reference)


def _score(predicted, truth, control, names, counts, ref):
    delta, observed = predicted - control, truth - control
    systema = np.asarray(ref.uns["systema_reference"], dtype=np.float32)
    candidates = np.asarray(ref.uns["centroid_expression"], dtype=np.float32)
    candidate_names = pd.Index(np.asarray(ref.uns["centroid_perturbations"], dtype=str))
    candidate_rows = candidate_names.get_indexer(names)
    if (candidate_rows < 0).any():
        raise ValueError(
            "scored perturbation is absent from the canonical centroid candidates"
        )
    has_context = "centroid_contexts" in ref.uns
    gene_names = np.asarray(ref.uns.get("centroid_genes", candidate_names), dtype=str)[
        candidate_rows
    ]
    contexts = np.asarray(
        ref.uns.get("centroid_contexts", [""] * len(candidates)), dtype=str
    )
    row_contexts = contexts[candidate_rows]
    if has_context:
        systema = systema[
            pd.Index(ref.uns["systema_contexts"]).get_indexer(row_contexts)
        ]
    else:
        systema = np.broadcast_to(systema, predicted.shape)
    centroid_scores = np.full(len(names), np.nan)
    candidate_counts = np.zeros(len(names), dtype=int)
    for context in np.unique(row_contexts):
        rows = np.flatnonzero(row_contexts == context)
        columns = np.flatnonzero(contexts == context)
        distances = cdist(predicted[rows], candidates[columns], metric="euclidean")
        own = pd.Index(columns).get_indexer(candidate_rows[rows])
        candidate_counts[rows] = len(columns)
        if len(columns) > 1:
            own_distances = distances[np.arange(len(rows)), own]
            centroid_scores[rows] = (distances > own_distances[:, None]).sum(axis=1) / (
                len(columns) - 1
            )
    records = []
    for row, name in enumerate(names):
        a, b = delta[row], observed[row]
        gene = gene_names[row]
        targets = [
            ref.var_names.get_loc(target)
            for target in gene.split("+")
            if target in ref.var_names
        ]
        record = {
            "perturbation": gene,
            "n_cells": int(counts[row]),
            "pearson_delta": _pearson(a, b),
            "pearson_expression": _pearson(predicted[row], truth[row]),
            "pearson_delta_systema": _pearson(
                predicted[row] - systema[row], truth[row] - systema[row]
            ),
            "mse_delta": float(np.square(a - b).mean()),
            "mae_delta": float(np.abs(a - b).mean()),
            "target_mae": float(np.abs(a[targets] - b[targets]).mean())
            if targets
            else float("nan"),
            "centroid_accuracy": float(centroid_scores[row]),
        }
        if has_context:
            record.update(
                sample_id=name,
                context=row_contexts[row],
                num_centroid_candidates=int(candidate_counts[row]),
            )
        # A stable shared ranking guarantees Top20 is a subset of Top50, including ties.
        ranking = np.argsort(-np.abs(b), kind="stable")
        for k in (50, 20):
            top = ranking[: min(k, len(ranking))]
            x, y = a[top], b[top]
            record[f"pearson_top{k}"] = _pearson(x, y)
            record[f"spearman_top{k}"] = _pearson(rankdata(x), rankdata(y))
            record[f"mse_top{k}"] = float(np.square(x - y).mean())
            record[f"direction_accuracy_top{k}"] = float(
                (np.sign(x) == np.sign(y)).mean()
            )
        records.append(record)
    table = pd.DataFrame(records)
    metrics = {
        name: _mean(table[name])
        for name in METRIC_NAMES
        if name != "pearson_delta_pooled"
    }
    metrics["pearson_delta_pooled"] = _pearson(delta, observed)
    for name in METRIC_NAMES:
        if name != "pearson_delta_pooled":
            metrics[f"num_valid_{name}"] = int(np.isfinite(table[name]).sum())
    metrics.update(
        num_cells=int(counts.sum()),
        num_perturbations=len(np.unique(gene_names)),
        num_genes=ref.n_vars,
        num_centroid_candidates=len(candidates),
        effective_top20=min(20, ref.n_vars),
        effective_top50=min(50, ref.n_vars),
    )
    if has_context:
        metrics.update(
            num_evaluation_groups=len(names),
            num_contexts=len(np.unique(row_contexts)),
            num_total_reference_centroids=len(candidates),
            num_centroid_candidates=int(candidate_counts.max()),
            num_centroid_candidates_min=int(candidate_counts.min()),
            num_centroid_candidates_max=int(candidate_counts.max()),
        )
    return metrics, table


def compare_predictions(
    reference: ad.AnnData | str | Path,
    predictions: Mapping[str, ad.AnnData | str | Path],
    *,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> ComparisonResult:
    """Report coverage first, then score all methods on the SAME intersection of cells.

    Missing or non-finite rows are excluded for every method. Missing genes, duplicate
    IDs, unknown IDs, different normalization/reference versions are errors. Single-
    method evaluation uses its available cells. File inputs are opened backed and
    aggregated in bounded chunks, so baseline comparison does not load every matrix.
    Condition-mean artifacts are scored as fixed predictions for their declared
    reference groups. Their coverage counts supported real reference cells, not
    generated cells; truth/control are recomputed on the common cohort, while the
    saved condition prediction remains fixed.
    """
    if not predictions:
        raise ValueError("at least one prediction is required")
    with _open(reference) as ref:
        meta = _metadata(ref, "reference")
        group_column = "sample_id" if "context" in ref.obs else "perturbation"
        report_columns = ["perturbation", "batch"]
        if "context" in ref.obs:
            report_columns.insert(1, "context")
        masks, cover, missing = {}, [], []
        for method, value in predictions.items():
            with _open(value) as pred:
                valid, present = _validate_prediction(ref, pred)
                output_type = pred.uns["evaluation"]["output_type"]
            masks[method] = valid
            cover.append(
                {
                    "method": method,
                    "expected_cells": ref.n_obs,
                    "output_type": output_type,
                    "available_cells": int(valid.sum()),
                    "missing_cells": int((~valid).sum()),
                    "absent_cells": int((~present).sum()),
                    "nonfinite_cells": int((present & ~valid).sum()),
                    "available_perturbations": ref.obs.loc[
                        valid, "perturbation"
                    ].nunique(),
                    "expected_perturbations": ref.obs["perturbation"].nunique(),
                }
            )
            for reason, mask in (("absent", ~present), ("nonfinite", present & ~valid)):
                grouped = (
                    ref.obs.loc[mask].groupby(report_columns, observed=True).size()
                )
                for keys, count in grouped.items():
                    missing.append(
                        dict(
                            method=method,
                            **dict(zip(report_columns, keys)),
                            reason=reason,
                            missing_cells=int(count),
                        )
                    )
        common = np.logical_and.reduce(list(masks.values()))
        coverage = pd.DataFrame(cover)
        coverage["common_cells"] = int(common.sum())
        coverage["excluded_available_cells"] = coverage["available_cells"] - int(
            common.sum()
        )
        coverage["common_perturbations"] = ref.obs.loc[common, "perturbation"].nunique()
        missing_table = pd.DataFrame(
            missing, columns=["method", *report_columns, "reason", "missing_cells"]
        )
        pairwise = []
        methods = list(predictions)
        for i, left in enumerate(methods):
            for right in methods[i + 1 :]:
                a, b = masks[left], masks[right]
                pairwise.append(
                    {
                        "method_a": left,
                        "method_b": right,
                        "common_cells": int((a & b).sum()),
                        "a_only_cells": int((a & ~b).sum()),
                        "b_only_cells": int((b & ~a).sum()),
                        "missing_from_both": int((~a & ~b).sum()),
                    }
                )
        pairwise_table = pd.DataFrame(
            pairwise,
            columns=[
                "method_a",
                "method_b",
                "common_cells",
                "a_only_cells",
                "b_only_cells",
                "missing_from_both",
            ],
        )
        common_cells = ref.obs.loc[common].copy()
        common_cells.index.name = "cell_id"
        excluded = (
            ref.obs.loc[~common]
            .groupby(report_columns, observed=True)
            .size()
            .rename("excluded_cells")
            .reset_index()
        )
        config = {
            **dict(meta),
            "methods": methods,
            "cohort_policy": "intersection_of_valid_target_cells",
            "prediction_output_types": dict(zip(coverage.method, coverage.output_type)),
            "condition_mean_policy": "fixed means; coverage denotes supported reference cells, not generated cells",
            "common_cells_sha256": hashlib.sha256(
                json.dumps(common_cells.index.tolist()).encode()
            ).hexdigest(),
            "metrics": list(METRIC_NAMES),
            "status": "coverage_only",
            "target_metric_policy": "mean_over_available_targets_then_conditions",
        }
        out = Path(output_dir) if output_dir is not None else None
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            # A rerun with no intersection or a scoring failure must not leave old
            # scores next to new coverage reports as if they described the same run.
            for filename in (
                "metrics.csv",
                "per_perturbation.csv",
                "per_context_metrics.csv",
            ):
                (out / filename).unlink(missing_ok=True)
            (out / "comparison_config.json").write_text(
                json.dumps(config, indent=2) + "\n"
            )
            coverage.to_csv(out / "coverage.csv", index=False)
            missing_table.to_csv(out / "missing_by_perturbation.csv", index=False)
            pairwise_table.to_csv(out / "pairwise_coverage.csv", index=False)
            common_cells.to_csv(out / "common_cells.csv")
            excluded.to_csv(out / "excluded_by_perturbation.csv", index=False)
        if verbose:
            print("Coverage before metric calculation:")
            print(coverage.to_string(index=False))
            if not missing_table.empty:
                print("Missing predictions by perturbation and batch:")
                print(missing_table.to_string(index=False))
            if not pairwise_table.empty:
                print(pairwise_table.to_string(index=False))
            if not excluded.empty:
                print("Excluded from the shared comparison cohort:")
                print(excluded.to_string(index=False))
        if not common.any():
            raise ValueError(
                "no common valid test cells; coverage reports were generated before scoring"
            )

        indices = np.flatnonzero(common)
        labels = ref.obs.iloc[indices][group_column].to_numpy(str)
        names = np.unique(labels)
        codes = pd.Index(names).get_indexer(labels)
        counts = np.bincount(codes, minlength=len(names))
        truth_sum = np.zeros((len(names), ref.n_vars), dtype=np.float64)
        control_sum = np.zeros_like(truth_sum)
        batch_names = pd.Index(np.asarray(ref.uns["batch_names"], dtype=str))
        batches = batch_names.get_indexer(ref.obs.iloc[indices]["batch"].to_numpy(str))
        if (batches < 0).any():
            raise ValueError("reference is missing batch control profiles")
        batch_means = np.asarray(ref.uns["batch_control_mean"], dtype=np.float32)
        for start in range(0, len(indices), 1024):
            sl = slice(start, start + 1024)
            np.add.at(truth_sum, codes[sl], _rows(ref.X, indices[sl]))
            np.add.at(control_sum, codes[sl], batch_means[batches[sl]])
        truth = (truth_sum / counts[:, None]).astype(np.float32)
        control = (control_sum / counts[:, None]).astype(np.float32)
        scores, tables, context_scores = [], [], []
        for method, value in predictions.items():
            prediction_sum = np.zeros_like(truth_sum)
            with _open(value) as pred:
                columns = pred.var_names.get_indexer(ref.var_names)
                if pred.uns["evaluation"]["output_type"] == "perturbation_mean":
                    rows = pred.obs_names.get_indexer(names)
                    predicted = _rows(pred.X, rows, columns)
                else:
                    rows = pred.obs_names.get_indexer(ref.obs_names[indices])
                    for start in range(0, len(indices), 1024):
                        sl = slice(start, start + 1024)
                        np.add.at(
                            prediction_sum, codes[sl], _rows(pred.X, rows[sl], columns)
                        )
                    predicted = (prediction_sum / counts[:, None]).astype(np.float32)
            metrics, table = _score(predicted, truth, control, names, counts, ref)
            scores.append({"method": method, **metrics})
            table.insert(0, "method", method)
            tables.append(table)
            if "context" in table:
                for context in sorted(table.context.unique()):
                    mask = table.context.to_numpy(str) == context
                    local_metrics, _ = _score(
                        predicted[mask],
                        truth[mask],
                        control[mask],
                        names[mask],
                        counts[mask],
                        ref,
                    )
                    context_scores.append(
                        {"method": method, "context": context, **local_metrics}
                    )
        metrics_table, per_perturbation = (
            pd.DataFrame(scores),
            pd.concat(tables, ignore_index=True),
        )
        per_context = pd.DataFrame(context_scores)
        if out is not None:
            metrics_table.to_csv(out / "metrics.csv", index=False)
            per_perturbation.to_csv(out / "per_perturbation.csv", index=False)
            if not per_context.empty:
                per_context.to_csv(out / "per_context_metrics.csv", index=False)
            config["status"] = "complete"
            (out / "comparison_config.json").write_text(
                json.dumps(config, indent=2) + "\n"
            )
        if verbose:
            print(metrics_table[["method", *METRIC_NAMES]].to_string(index=False))
        return ComparisonResult(
            metrics_table,
            per_perturbation,
            coverage,
            missing_table,
            pairwise_table,
            common_cells,
            excluded,
            per_context,
        )


def evaluate_model(
    adata, bundle, loader, reference, output_dir=None, *, method="FusePert"
):
    """Return (metrics, per_perturbation) from complete reference-matched model outputs.

    Inference is aggregated by perturbation (and context when present), without
    retaining or saving a cell prediction matrix. An optional output_dir receives
    metric tables, coverage and evaluation provenance. Use export_predictions
    separately when cell-level matrices are required.
    """
    import sys
    from fusepert._evaluation_stream import _evaluate_model

    return _evaluate_model(
        adata,
        bundle,
        loader,
        reference,
        output_dir,
        method=method,
        evaluation=sys.modules[__name__],
    )
