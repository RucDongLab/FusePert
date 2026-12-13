"""Portable perturbation prediction artifacts and a shared evaluation protocol.

All expression is log1p-normalized expression in the fixed primary readout space.
Reference X contains target-cell truth; prediction X contains target-cell predictions.
Systema reference: equal-weight average of TRAIN perturbation centroids under
the standard protocol; undefined under the held-out-context protocol.
Centroid accuracy: strict Euclidean rank against ALL canonical perturbation centroids,
including its own centroid; ties receive no credit, denominator is candidates - 1.
These canonical candidates remain fixed even when a method misses test cells.

Sources:
https://github.com/mlbio-epfl/systema/blob/main/evaluation/centroid_accuracy.py
https://github.com/mlbio-epfl/systema/blob/main/evaluation/eval_utils.py
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

SCHEMA_VERSION = "fusepert-evaluation-v1"
METRIC_NAMES = (
    "pearson_delta",
    "pearson_delta_systema",
    "centroid_accuracy",
    "pearson_top50",
    "pearson_top20",
    "spearman_top50",
    "spearman_top20",
    "mse_delta",
    "mse_top50",
    "mse_top20",
    "direction_accuracy_top50",
    "direction_accuracy_top20",
    "mae_delta",
    "target_mae",
    "pearson_expression",
    "pearson_delta_pooled",
)


def _json_default(value):
    # AnnData/HDF5 restores scalar metadata as NumPy scalars.
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _dense(matrix) -> np.ndarray:
    return np.asarray(
        matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=np.float32
    )


def _rows(matrix, rows, columns=None) -> np.ndarray:
    # h5py backed dense arrays require monotonically increasing row indices.
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows)
    block = _dense(matrix[rows[order]])[np.argsort(order)]
    return block if columns is None else block[:, columns]


@contextmanager
def _open(value):
    owned = not isinstance(value, ad.AnnData)
    obj = ad.read_h5ad(value, backed="r") if owned else value
    try:
        yield obj
    finally:
        if owned:
            obj.file.close()


def _metadata(obj, kind: str) -> dict:
    meta = obj.uns.get("evaluation", {})
    if meta.get("schema_version") != SCHEMA_VERSION or meta.get("kind") != kind:
        raise ValueError(f"expected a {SCHEMA_VERSION} {kind} artifact")
    if not obj.obs_names.is_unique or not obj.var_names.is_unique:
        raise ValueError("cell IDs and gene names must be unique")
    for column in ("perturbation", "batch", "split"):
        if column not in obj.obs or obj.obs[column].isna().any():
            raise ValueError(f"missing or null obs column: {column}")
    return meta


def _reference_id(reference: ad.AnnData) -> str:
    """Content digest, including truth, scale, labels and fixed evaluation references."""
    digest = hashlib.sha256()
    meta = dict(reference.uns["evaluation"])
    meta.pop("reference_id", None)
    digest.update(json.dumps(meta, sort_keys=True, ensure_ascii=False).encode())
    columns = ["perturbation", "batch", "split"]
    if "context" in reference.obs:
        columns += ["context", "sample_id"]
    digest.update(reference.obs[columns].astype(str).to_json().encode())
    digest.update(json.dumps(reference.var_names.tolist()).encode())
    for key in ("batch_names", "centroid_perturbations", "train_perturbations"):
        digest.update(json.dumps(list(map(str, reference.uns[key]))).encode())
    for key in ("centroid_genes", "centroid_contexts", "systema_contexts"):
        if key in reference.uns:
            digest.update(json.dumps(list(map(str, reference.uns[key]))).encode())
    for key in ("batch_control_mean", "centroid_expression", "systema_reference"):
        digest.update(np.asarray(reference.uns[key], dtype="<f4").tobytes())
    for start in range(0, reference.n_obs, 1024):
        block = _dense(reference.X[start : start + 1024])
        if not np.isfinite(block).all():
            raise ValueError("reference expression contains non-finite values")
        digest.update(np.asarray(block, dtype="<f4").tobytes())
    return digest.hexdigest()


def create_reference(
    adata: ad.AnnData,
    *,
    dataset: str,
    split: str = "test",
    train_split: str = "train",
    protocol: str = "standard",
) -> ad.AnnData:
    """Build a canonical reference with explicit standard or held-out-context policy.

    standard uses training perturbation centroids for the Systema baseline.
    held_out_context requires test-only perturbation responses in the evaluated
    contexts, restricts centroid candidates to those contexts and reports Systema
    as undefined. Both policies use the same remaining metric formulas.
    """
    if protocol not in {"standard", "held_out_context"}:
        raise ValueError("protocol must be standard or held_out_context")
    held_out = protocol == "held_out_context"
    from . import pp

    pp.validate_anndata(adata)
    if not adata.obs_names.is_unique:
        raise ValueError("canonical cell IDs must be unique")
    state = adata.uns[pp.UNS_KEY]
    normalization = state.get("normalization", {})
    if not normalization.get("log1p") or normalization.get("destination") != "X":
        raise ValueError(
            "canonical X must contain the registered log1p-normalized expression"
        )
    if state["controls"].get("layer") != "X":
        raise ValueError("control profiles must be computed from canonical X")
    selected = (
        adata.obs["fusepert_is_perturbed"].to_numpy(bool)
        & adata.obs["fusepert_split"].astype(str).eq(split).to_numpy()
    )
    if not selected.any():
        raise ValueError(f"no perturbed cells in split {split!r}")
    positions = np.asarray(state["gene_space"]["readout_positions"], dtype=np.int64)
    output_indices = np.asarray(
        state["gene_space"]["evaluation_output_indices"], dtype=np.int64
    )
    obs = (
        adata.obs.loc[
            selected,
            [
                "fusepert_perturbation",
                "fusepert_batch",
                "fusepert_split",
            ],
        ]
        .rename(
            columns={
                "fusepert_perturbation": "perturbation",
                "fusepert_batch": "batch",
                "fusepert_split": "split",
            }
        )
        .astype(str)
    )
    reference = ad.AnnData(
        X=adata.X[np.flatnonzero(selected)][:, positions].copy(),
        obs=obs,
        var=pd.DataFrame(index=adata.var_names[positions].copy()),
    )
    aggregates = state["aggregates"]
    names = np.asarray(aggregates["perturbations"], dtype=str)
    has_context = "contexts" in aggregates
    if held_out:
        if not has_context:
            raise ValueError("held_out_context requires context-aware aggregates")
        evaluated_contexts = set(
            adata.obs.loc[selected, "fusepert_context"].astype(str)
        )
        evaluated_responses = (
            adata.obs["fusepert_context"].astype(str).isin(evaluated_contexts)
            & adata.obs["fusepert_is_perturbed"]
        )
        if (
            not adata.obs.loc[evaluated_responses, "fusepert_split"]
            .astype(str)
            .eq(split)
            .all()
        ):
            raise ValueError(
                "held-out contexts contain perturbation responses outside the evaluation split"
            )
    if has_context:
        reference.obs["context"] = adata.obs.loc[selected, "fusepert_context"].to_numpy(
            str
        )
        reference.obs["sample_id"] = adata.obs.loc[
            selected, "fusepert_sample_id"
        ].to_numpy(str)
    centroids = np.asarray(aggregates["perturbation_expression"], dtype=np.float32)[
        :, output_indices
    ]
    train = np.asarray(aggregates["split"], dtype=str) == train_split
    if not train.any():
        raise ValueError("Systema reference requires training perturbations")
    reference.uns["batch_names"] = np.asarray(
        state["controls"]["batch_levels"], dtype=str
    )
    reference.uns["batch_control_mean"] = np.asarray(
        state["controls"]["mean_expression"], dtype=np.float32
    )[:, output_indices]
    reference.uns["centroid_perturbations"] = names
    reference.uns["centroid_expression"] = centroids
    reference.uns["train_perturbations"] = names[train]
    reference.uns["systema_reference"] = (
        np.full(centroids.shape[1], np.nan, dtype=np.float32)
        if held_out
        else centroids[train].mean(axis=0)
    )
    reference.uns["evaluation"] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "reference",
        "dataset": str(dataset),
        "split": split,
        "train_split": train_split,
        "expression_scale": "log1p_library_normalized",
        "normalization_json": json.dumps(
            normalization, sort_keys=True, default=_json_default
        ),
        "gene_space": "primary_readouts",
        "systema_reference_policy": (
            "not_applicable_held_out_context"
            if held_out
            else "equal_weight_train_perturbation_centroids"
        ),
        "centroid_candidate_policy": "fixed_all_canonical_perturbations",
        "top_gene_policy": "absolute_observed_batch_control_delta_stable_gene_order",
    }
    if has_context:
        contexts = np.asarray(aggregates["contexts"], dtype=str)
        context_levels = np.unique(contexts)
        centers = []
        for context in context_levels:
            mask = train & (contexts == context)
            if held_out:
                centers.append(np.full(centroids.shape[1], np.nan, dtype=np.float32))
                continue
            if not mask.any():
                raise ValueError(
                    f"context {context!r} has no training perturbations for Systema"
                )
            centers.append(centroids[mask].mean(axis=0))
        reference.uns["centroid_genes"] = names
        reference.uns["centroid_contexts"] = contexts
        reference.uns["centroid_perturbations"] = np.asarray(
            aggregates["sample_ids"], dtype=str
        )
        reference.uns["train_perturbations"] = reference.uns["centroid_perturbations"][
            train
        ]
        reference.uns["systema_contexts"] = context_levels
        reference.uns["systema_reference"] = np.asarray(centers, dtype=np.float32)
        reference.uns["evaluation"].update(
            {
                "aggregation": "target_gene_by_context",
                "systema_reference_policy": (
                    "not_applicable_held_out_context"
                    if held_out
                    else "equal_weight_train_perturbation_centroids_within_context"
                ),
                "centroid_candidate_policy": "fixed_all_canonical_perturbations_within_context",
            }
        )
    if held_out:
        keep = np.isin(reference.uns["centroid_contexts"], list(evaluated_contexts))
        for key in (
            "centroid_perturbations",
            "centroid_expression",
            "centroid_genes",
            "centroid_contexts",
        ):
            reference.uns[key] = reference.uns[key][keep]
    reference.uns["evaluation"]["reference_id"] = _reference_id(reference)
    return reference


def save_reference(
    reference: ad.AnnData,
    path: str | Path,
    *,
    backup_existing: bool = False,
) -> Path:
    """Save a reference, optionally backing up a different existing version.

    Identical references are reused. By default, a different reference is an
    error. ``backup_existing=True`` retains the old file beside the new one.
    """
    meta = _metadata(reference, "reference")
    if meta["reference_id"] != _reference_id(reference):
        raise ValueError("reference changed after creation")
    path = Path(path)
    if path.exists():
        with _open(path) as existing:
            changed = (
                _metadata(existing, "reference")["reference_id"] != meta["reference_id"]
            )
        if not changed:
            return path
        if not backup_existing:
            raise ValueError(
                f"different reference already exists at {path}; use a new version directory"
            )
        from datetime import datetime

        staged = path.with_name(f"{path.stem}.pending{path.suffix}")
        if staged.exists():
            raise FileExistsError(f"unfinished reference output exists: {staged}")
        save_reference(reference, staged)
        backup = path.with_name(
            f"{path.stem}.previous_{datetime.now():%Y%m%d_%H%M%S_%f}{path.suffix}"
        )
        path.rename(backup)
        try:
            staged.replace(path)
        except OSError:
            backup.replace(path)
            raise
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with ad.settings.override(allow_write_nullable_strings=True):
        reference.write_h5ad(path, compression="gzip")
    return path


def validate_reference(adata: ad.AnnData, reference: ad.AnnData | str | Path) -> str:
    """Fail before training if canonical source data differs from the selected reference."""
    with _open(reference) as ref:
        meta = _metadata(ref, "reference")
        fresh = create_reference(
            adata,
            dataset=meta["dataset"],
            split=meta["split"],
            train_split=meta["train_split"],
            protocol=(
                "held_out_context"
                if meta.get("systema_reference_policy")
                == "not_applicable_held_out_context"
                else "standard"
            ),
        )
        if fresh.uns["evaluation"]["reference_id"] != meta["reference_id"]:
            raise ValueError(
                "source AnnData differs from the canonical evaluation reference"
            )
        return str(meta["reference_id"])


def make_prediction(
    expression,
    reference: ad.AnnData | str | Path,
    *,
    cell_ids: Sequence[str],
    gene_names: Sequence[str],
    method: str,
    metadata: Mapping[str, Any] | None = None,
    control_cell_ids: Sequence[str] | None = None,
) -> ad.AnnData:
    """Wrap any method's target-cell-aligned predictions; genes must already be in reference scale.

    Supply actual column names (never assume matching order). Missing rows are allowed;
    missing genes are not. For condition means, including means of unpaired
    synthetic cells, use make_perturbation_prediction instead. Do not assign
    fictitious target-cell identities to those outputs.
    """
    with _open(reference) as ref:
        meta = _metadata(ref, "reference")
        ids, genes = pd.Index(cell_ids, dtype=str), pd.Index(gene_names, dtype=str)
        if not ids.is_unique or not genes.is_unique:
            raise ValueError("prediction cell IDs and genes must be unique")
        rows = ref.obs_names.get_indexer(ids)
        if (rows < 0).any():
            raise ValueError("prediction contains cells outside the reference test set")
        if set(genes) != set(ref.var_names):
            raise ValueError(
                "prediction must contain exactly the reference evaluation genes"
            )
        if expression.shape != (len(ids), len(genes)):
            raise ValueError(
                "prediction matrix shape does not match cell IDs and genes"
            )
        result = ad.AnnData(
            X=expression.astype(np.float32, copy=False),
            obs=ref.obs.iloc[rows].copy(),
            var=pd.DataFrame(index=genes),
        )
        if control_cell_ids is not None:
            if len(control_cell_ids) != len(ids):
                raise ValueError("control cell IDs do not match prediction rows")
            result.obs["control_cell_id"] = np.asarray(control_cell_ids, dtype=str)
        result.uns["evaluation"] = {
            "schema_version": SCHEMA_VERSION,
            "kind": "prediction",
            "reference_id": meta["reference_id"],
            "dataset": meta["dataset"],
            "split": meta["split"],
            "expression_scale": meta["expression_scale"],
            "normalization_json": meta["normalization_json"],
            "method": str(method),
            "output_type": "target_cell_aligned",
            "run_metadata_json": json.dumps(
                dict(metadata or {}), sort_keys=True, default=_json_default
            ),
        }
    return result


def save_prediction(
    prediction: ad.AnnData, path: str | Path, *, overwrite: bool = False
) -> Path:
    _metadata(prediction, "prediction")
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"prediction already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ad.settings.override(allow_write_nullable_strings=True):
        prediction.write_h5ad(path, compression="gzip")
    return path


def make_perturbation_prediction(
    expression,
    reference: ad.AnnData | str | Path,
    *,
    perturbations: Sequence[str],
    gene_names: Sequence[str],
    method: str,
    metadata: Mapping[str, Any] | None = None,
) -> ad.AnnData:
    """Save fixed condition means without inventing target-cell identities.

    For context datasets, ``perturbations`` contains reference sample_id values.
    Means describe the whole reference condition and remain fixed when another
    method covers only part of that condition. Coverage counts refer to supported
    real reference cells, never to the number of generated cells.
    """
    with _open(reference) as ref:
        meta = _metadata(ref, "reference")
        key = "sample_id" if "context" in ref.obs else "perturbation"
        ids, genes = pd.Index(perturbations, dtype=str), pd.Index(gene_names, dtype=str)
        if not ids.is_unique or not genes.is_unique:
            raise ValueError("prediction group IDs and gene names must be unique")
        if set(genes) != set(ref.var_names):
            raise ValueError(
                "prediction must contain exactly the reference evaluation genes"
            )
        groups = ref.obs.drop_duplicates(key).set_index(key, drop=False)
        if not ids.isin(groups.index).all():
            raise ValueError("prediction contains unknown test perturbations")
        if expression.shape != (len(ids), len(genes)):
            raise ValueError("prediction matrix shape does not match groups and genes")
        columns = ["perturbation", "split"]
        if key == "sample_id":
            columns += ["context", "sample_id"]
        obs = groups.loc[ids, columns].copy()
        obs.index = ids
        obs.index.name = "prediction_group"
        obs["batch"] = "__all_reference_batches__"
        obs["n_reference_cells"] = (
            ref.obs[key].value_counts().reindex(ids).to_numpy(int)
        )
        obj = ad.AnnData(
            X=expression.astype(np.float32, copy=False),
            obs=obs,
            var=pd.DataFrame(index=genes),
        )
        obj.uns["evaluation"] = {
            **{
                k: meta[k]
                for k in (
                    "schema_version",
                    "reference_id",
                    "dataset",
                    "split",
                    "expression_scale",
                    "normalization_json",
                )
            },
            "kind": "prediction",
            "method": str(method),
            "output_type": "perturbation_mean",
            "aggregation_policy": "fixed_condition_mean_on_common_reference_cells",
            "run_metadata_json": json.dumps(
                dict(metadata or {}), sort_keys=True, default=_json_default
            ),
        }
        return obj


def _pearson(left, right) -> float:
    a, b = (
        np.asarray(left, dtype=np.float64).ravel(),
        np.asarray(right, dtype=np.float64).ravel(),
    )
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _mean(values) -> float:
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else float("nan")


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
            "target_mae": float(
                abs(a[ref.var_names.get_loc(gene)] - b[ref.var_names.get_loc(gene)])
            )
            if gene in ref.var_names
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


@dataclass
class ComparisonResult:
    metrics: pd.DataFrame
    per_perturbation: pd.DataFrame
    coverage: pd.DataFrame
    missing_by_perturbation: pd.DataFrame
    pairwise_coverage: pd.DataFrame
    common_cells: pd.DataFrame
    excluded_by_perturbation: pd.DataFrame
    per_context: pd.DataFrame


def _validate_prediction(ref, pred) -> tuple[np.ndarray, np.ndarray]:
    reference_meta = _metadata(ref, "reference")
    meta = _metadata(pred, "prediction")
    for key in (
        "reference_id",
        "dataset",
        "split",
        "expression_scale",
        "normalization_json",
    ):
        if meta.get(key) != reference_meta[key]:
            raise ValueError(f"prediction/reference mismatch: {key}")
    if set(pred.var_names) != set(ref.var_names):
        raise ValueError(
            "prediction must contain exactly the reference evaluation genes"
        )
    if meta.get("output_type") == "perturbation_mean":
        key = "sample_id" if "context" in ref.obs else "perturbation"
        groups = ref.obs.drop_duplicates(key).set_index(key, drop=False)
        if not pred.obs_names.isin(groups.index).all():
            raise ValueError("prediction contains unknown test perturbations")
        columns = ["perturbation", "split"] + (
            ["context", "sample_id"] if key == "sample_id" else []
        )
        for column in columns:
            if column not in pred.obs or not np.array_equal(
                pred.obs[column].to_numpy(str),
                groups.loc[pred.obs_names, column].to_numpy(str),
            ):
                raise ValueError(f"prediction group metadata mismatch: {column}")
        if not pred.obs["batch"].eq("__all_reference_batches__").all():
            raise ValueError("condition means must declare all-reference-batches scope")
        group_rows = pred.obs_names.get_indexer(ref.obs[key].astype(str))
        present = group_rows >= 0
        finite = np.isfinite(_dense(pred.X)).all(axis=1)
        valid = present.copy()
        valid[present] = finite[group_rows[present]]
        return valid, present
    if meta.get("output_type") != "target_cell_aligned":
        raise ValueError("unsupported prediction output_type")
    rows = ref.obs_names.get_indexer(pred.obs_names)
    if (rows < 0).any():
        raise ValueError("prediction contains unknown test cell IDs")
    columns = ["perturbation", "batch", "split"]
    if "context" in ref.obs:
        columns += ["context", "sample_id"]
    for column in columns:
        if column not in pred.obs:
            raise ValueError(f"prediction is missing context metadata: {column}")
        if not np.array_equal(
            pred.obs[column].to_numpy(str), ref.obs.iloc[rows][column].to_numpy(str)
        ):
            raise ValueError(f"prediction cell metadata mismatch: {column}")
    valid = np.zeros(ref.n_obs, dtype=bool)
    for start in range(0, pred.n_obs, 1024):
        valid[rows[start : start + 1024]] = np.isfinite(
            _dense(pred.X[start : start + 1024])
        ).all(axis=1)
    present = np.zeros(ref.n_obs, dtype=bool)
    present[rows] = True
    return valid, present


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
                    dict(
                        method_a=left,
                        method_b=right,
                        common_cells=int((a & b).sum()),
                        a_only_cells=int((a & ~b).sum()),
                        b_only_cells=int((b & ~a).sum()),
                        missing_from_both=int((~a & ~b).sum()),
                    )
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
