"""Expression-space additive controls for a fixed combinatorial experiment."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from . import evaluation, pp


@torch.inference_mode()
def predicted_additive_expression(bundle, batch, encodings):
    """Predict each constituent with the SAME control, then sum expression deltas.

    This uses the existing pair-trained checkpoint. The reference is the input
    control expression, not the model's reconstructed control. A single target
    returns its ordinary prediction; an empty intervention returns the input.
    """
    control = batch["control_expression"]
    indices = batch["perturbation_index"]
    outputs = batch["perturbation_output_index"]
    if indices.ndim != 2 or indices.shape[1] != 2 or outputs.shape != indices.shape:
        raise ValueError("Expected two padded target slots")
    if bundle.model.training:
        raise ValueError("Predicted additive requires model.eval()")
    result = torch.zeros_like(control)
    count = torch.zeros(len(control), device=control.device, dtype=torch.long)
    for slot in range(2):
        valid = (indices[:, slot] >= 0) & (batch["perturbation_mask"] > 0)
        if not valid.any():
            continue
        target = torch.full_like(indices, -1)
        output_target = torch.full_like(outputs, -1)
        target[:, 0] = indices[:, slot]
        output_target[:, 0] = outputs[:, slot]
        prediction = bundle.model(
            control,
            target,
            valid.to(control.dtype),
            batch["library_size"],
            bundle.output_positions,
            output_target,
            cell_input_indices=bundle.evaluation_output_indices,
            gene_encodings=encodings,
        )["predicted_expression"]
        result += torch.where(valid[:, None], prediction, 0)
        count += valid.long()
    return result - (count[:, None] - 1).to(control.dtype) * control


def _mean_rows(matrix, rows):
    total = np.zeros(matrix.shape[1], dtype=np.float64)
    for start in range(0, len(rows), 1024):
        total += np.asarray(matrix[rows[start : start + 1024]].sum(axis=0)).ravel()
    value = total / len(rows)
    if not np.isfinite(value).all():
        raise ValueError("Non-finite training expression")
    return value


def observed_additive(adata, reference):
    """Training-single effects only; return coverage for every reference condition."""
    pp.validate_anndata(adata)
    with evaluation._open(reference) as ref:
        columns = adata.var_names.get_indexer(ref.var_names)
        rows = adata.obs_names.get_indexer(ref.obs_names)
        if (columns < 0).any() or (rows < 0).any():
            raise ValueError("Reference genes/cells are absent from prepared data")
        obs = adata.obs
        labels = obs.fusepert_perturbation.astype(str).to_numpy()
        batches = obs.fusepert_batch.astype(str).to_numpy()
        train = obs.fusepert_split.astype(str).eq("train").to_numpy()
        perturbed = obs.fusepert_is_perturbed.to_numpy(bool)
        for name, values in [("perturbation", labels[rows]), ("batch", batches[rows])]:
            if not np.array_equal(ref.obs[name].to_numpy(str), values):
                raise ValueError(f"Reference {name} labels differ")
        controls = {}
        for batch in np.unique(batches):
            positions = np.flatnonzero(train & ~perturbed & (batches == batch))
            if not len(positions):
                raise ValueError(f"No training controls for batch {batch}")
            controls[batch] = _mean_rows(adata.X, positions)[columns]
        singles = sorted(
            set(labels[train & perturbed]) - {x for x in labels if "+" in x}
        )
        effects, provenance = {}, []
        for gene in singles:
            selected = np.flatnonzero(train & perturbed & (labels == gene))
            total = np.zeros(len(columns), dtype=np.float64)
            for batch in np.unique(batches[selected]):
                local = selected[batches[selected] == batch]
                total += len(local) * (
                    _mean_rows(adata.X, local)[columns] - controls[batch]
                )
            effects[gene] = total / len(selected)
            provenance.append(
                dict(
                    gene=gene,
                    training_cells=len(selected),
                    batches="|".join(sorted(set(batches[selected]))),
                )
            )
        records = []
        for condition in sorted(set(labels[rows])):
            genes = condition.split("+")
            missing = [gene for gene in genes if gene not in effects]
            records.append(
                dict(
                    condition=condition,
                    n_targets=len(genes),
                    seen=len(genes) - len(missing),
                    supported=not missing,
                    missing_training_single="|".join(missing),
                    expected_cells=int((labels[rows] == condition).sum()),
                )
            )
        coverage = pd.DataFrame(records)
        selected = np.array(
            [all(g in effects for g in labels[row].split("+")) for row in rows]
        )
        values = np.empty((int(selected.sum()), len(columns)), dtype=np.float32)
        for i, row in enumerate(rows[selected]):
            values[i] = controls[batches[row]] + sum(
                effects[g] for g in labels[row].split("+")
            )
        return (
            values,
            ref.obs_names[selected].copy(),
            coverage,
            pd.DataFrame(provenance),
        )


def export_observed_additive(adata, reference, output_dir, *, condition_table):
    """Export a deterministic baseline and explicitly retain unsupported conditions."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output tag: {output_dir}")
    evaluation.validate_reference(adata, reference)
    values, ids, coverage, provenance = observed_additive(adata, reference)
    extra = [
        column
        for column in ("subgroup", "training_subgroup", "split")
        if column in condition_table
    ]
    coverage = coverage.merge(
        condition_table[["condition", *extra]],
        on="condition",
        how="left",
        validate="one_to_one",
    )
    output_dir.mkdir(parents=True)
    provenance.to_csv(output_dir / "training_single_provenance.csv", index=False)
    coverage.to_csv(output_dir / "coverage.csv", index=False)
    metadata = dict(
        method="Observed_additive",
        training_only=True,
        deterministic=True,
        formula="control_batch_mean + observed_train_delta_A + observed_train_delta_B",
        expression_scale="canonical log1p",
        negative_predictions_clipped=False,
    )
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if not len(ids):
        (output_dir / "unavailable.json").write_text(
            json.dumps({"reason": "No test condition has all training singles"}) + "\n"
        )
        scores = coverage.copy()
        for metric in evaluation.METRIC_NAMES:
            scores[metric] = np.nan
        scores.to_csv(output_dir / "all_conditions_with_metrics.csv", index=False)
        return None
    with evaluation._open(reference) as ref:
        artifact = evaluation.make_prediction(
            values,
            ref,
            cell_ids=ids,
            gene_names=ref.var_names,
            method="Observed_additive",
            metadata=metadata,
        )
    evaluation.save_prediction(
        artifact, output_dir / "predictions/test_predictions.h5ad"
    )
    result = evaluation.compare_predictions(
        reference, {"Observed_additive": artifact}, output_dir=output_dir / "metrics"
    )
    evaluation.summarize_subgroups(result, condition_table, output_dir / "metrics")
    scores = result.per_perturbation.rename(columns={"perturbation": "condition"})
    coverage.merge(scores, on="condition", how="left", validate="one_to_one").to_csv(
        output_dir / "all_conditions_with_metrics.csv", index=False
    )
    return result
