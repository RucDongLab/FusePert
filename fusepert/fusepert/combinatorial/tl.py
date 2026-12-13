"""Opt-in combinatorial training, validation and checkpoint entry points."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd
import anndata as ad
import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import tl as _single
from ..config import LossConfig, save_json
from ..config import ModelConfig as _SingleModelConfig
from ..tl import (
    DataLoaders,
    ModelBundle,
    TrainingResult,
    TrainingState,
    _dense_rows,
    _mean_rowwise_pearson,
    _pearson,
    _torch_adjacency,
)
from . import pp
from ._contract import (
    ARCHITECTURE_IDS,
    CHECKPOINT_SCHEMA,
    COMBINATION_IDS,
    PROTOCOL_IDS,
)
from .config import ModelConfig, TrainingConfig
from .model import FusePert, FusePertLoss


def _check_bundle(bundle):
    if not isinstance(bundle.model, FusePert):
        raise TypeError(
            "use fusepert.combinatorial.tl.setup_model for combinatorial experiments"
        )


def setup_training(bundle, train_loader, *, training_config, loss_config=None):
    """Use the existing optimizer/scheduler with the dual-target loss."""
    _check_bundle(bundle)
    if not isinstance(train_loader.collate_fn, _AnnDataCollator):
        raise TypeError("use combinatorial data loaders")
    state = _single.setup_training(
        bundle, train_loader, training_config=training_config, loss_config=loss_config
    )
    state.criterion = FusePertLoss(state.loss_config)
    return state


def train_epoch(adata, state, loader):
    _check_bundle(state.bundle)
    if not isinstance(state.criterion, FusePertLoss):
        raise TypeError("use combinatorial setup_training")
    return _single.train_epoch(adata, state, loader)


def setup_model(
    adata: ad.AnnData,
    *,
    graph_keys: Sequence[str],
    feature_key: str = "llm_text_embedding",
    config: _SingleModelConfig | None = None,
    device: str | torch.device = "cpu",
    **model_options: Any,
) -> ModelBundle:
    """Construct FusePert using binary support from graphs stored in AnnData.

    Stored edge scores are available for graph construction and auditing, but
    are never passed to the model; all selected nonzero edges enter as one.
    The only supported composition is ``combination_mode="sum_before_mlp"``:
    f(e_A + e_B). Explicit configs use combinatorial.ModelConfig.
    """
    summary = pp.validate_anndata(adata)
    keys = tuple(graph_keys)
    if not keys:
        raise ValueError("graph_keys must contain at least one registered graph")
    target_device = torch.device(device)
    features, _ = pp.get_gene_features(adata, feature_key)
    state = adata.uns[pp.UNS_KEY]
    sources = [str(state["graphs"][key]["source_name"]) for key in keys]
    if len(set(sources)) != len(sources):
        raise ValueError("selected graph source names must be unique")
    if config is None:
        config = ModelConfig(
            num_readout_genes=summary["num_readouts"],
            num_output_genes=summary["num_training_outputs"],
            gene_feature_dim=features.shape[1],
            num_graph_views=len(keys),
            num_graph_genes=summary["num_graph_genes"],
            **model_options,
        )
    elif model_options:
        raise ValueError("model_options cannot be supplied together with config")
    config.validate()
    if config.num_readout_genes != summary["num_readouts"]:
        raise ValueError("ModelConfig num_readout_genes does not match AnnData")
    if config.effective_num_output_genes != summary["num_training_outputs"]:
        raise ValueError(
            "ModelConfig num_output_genes does not match AnnData training outputs"
        )
    if config.gene_feature_dim != features.shape[1]:
        raise ValueError(
            "ModelConfig gene_feature_dim does not match registered features"
        )
    if config.num_graph_views != len(keys):
        raise ValueError("ModelConfig num_graph_views does not match graph_keys")
    if config.use_missing_gene_embedding and config.num_graph_genes != adata.n_vars:
        raise ValueError(
            "ModelConfig num_graph_genes must match AnnData when use_missing_gene_embedding=True"
        )
    model = FusePert(config).to(target_device)
    views = [
        _torch_adjacency(pp.get_graph(adata, key).copy(), target_device) for key in keys
    ]
    graph = model.prepare_graph(views, sources)
    readout_positions = torch.as_tensor(
        state["gene_space"]["readout_positions"], dtype=torch.long, device=target_device
    )
    output_positions = torch.as_tensor(
        state["gene_space"]["training_output_positions"],
        dtype=torch.long,
        device=target_device,
    )
    evaluation_output_indices = torch.as_tensor(
        state["gene_space"]["evaluation_output_indices"],
        dtype=torch.long,
        device=target_device,
    )
    return ModelBundle(
        model=model,
        graph=graph,
        gene_features=torch.as_tensor(
            features, dtype=torch.float32, device=target_device
        ),
        readout_positions=readout_positions,
        output_positions=output_positions,
        evaluation_output_indices=evaluation_output_indices,
        graph_keys=keys,
        feature_key=feature_key,
        device=target_device,
    )


class _AnnDataCollator(_single._AnnDataCollator):
    """Reuse control pairing, but return two target slots per cell."""

    def __call__(self, examples: Sequence[int]) -> dict[str, torch.Tensor]:
        rows = np.asarray(examples, dtype=np.int64)
        obs = self.adata.obs.iloc[rows]
        target = _dense_rows(self.expression, rows, self.positions)
        counts = _dense_rows(self.counts, rows, self.positions)
        perturbed = obs["fusepert_is_perturbed"].to_numpy(bool)
        batch = obs["fusepert_batch_index"].to_numpy(np.int64)
        control = target.copy()
        if perturbed.any():
            control[perturbed] = self.control_mean[batch[perturbed]]
        reference = control.copy()
        selected_controls = self.control_rows[rows]
        if self.control_input_mode == "random_control" and perturbed.any():
            control[perturbed] = _dense_rows(
                self.expression, selected_controls[perturbed], self.positions
            )
        return {
            "obs_index": torch.from_numpy(rows),
            "control_expression": torch.from_numpy(control),
            "control_reference_expression": torch.from_numpy(reference),
            "control_obs_index": torch.from_numpy(selected_controls.copy()),
            "target_expression": torch.from_numpy(target),
            "target_counts": torch.from_numpy(counts),
            "library_size": torch.from_numpy(
                obs[self.library_size_key].to_numpy(np.float32)
            ),
            "target_sample_index": torch.from_numpy(
                obs["fusepert_sample_index"].to_numpy(np.int64)
            ),
            "perturbation_index": torch.from_numpy(
                np.asarray(
                    self.adata.obsm["fusepert_perturbation_index"][rows], dtype=np.int64
                )
            ),
            "perturbation_readout_index": torch.from_numpy(
                np.asarray(
                    self.adata.obsm["fusepert_perturbation_readout_index"][rows],
                    dtype=np.int64,
                )
            ),
            "perturbation_output_index": torch.from_numpy(
                np.asarray(
                    self.adata.obsm["fusepert_perturbation_output_index"][rows],
                    dtype=np.int64,
                )
            ),
            "perturbation_mask": torch.from_numpy(perturbed.astype(np.float32)),
        }


def make_dataloader(
    adata: ad.AnnData,
    *,
    split: str = "train",
    expression_layer: str | None = None,
    counts_layer: str = "counts",
    library_size_key: str = "fusepert_library_size",
    batch_size: int = 128,
    shuffle: bool | None = None,
    include_controls: bool | None = None,
    drop_last: bool | None = None,
    seed: int = 2026,
    control_input_mode: str = "batch_mean",
) -> DataLoader:
    """Create an inspectable DataLoader directly from a prepared AnnData."""
    return _single._make_dataloader(
        adata,
        validate=pp.validate_anndata,
        collator_type=_AnnDataCollator,
        split=split,
        expression_layer=expression_layer,
        counts_layer=counts_layer,
        library_size_key=library_size_key,
        batch_size=batch_size,
        shuffle=shuffle,
        include_controls=include_controls,
        drop_last=drop_last,
        seed=seed,
        control_input_mode=control_input_mode,
    )


def make_dataloaders(
    adata: ad.AnnData,
    training_config: TrainingConfig,
    *,
    control_input_mode: str = "batch_mean",
    train_split: str = "train",
    val_split: str = "val",
    test_split: str = "test",
    drop_last: bool = False,
    train_loader_factory: Callable[..., DataLoader] | None = None,
) -> DataLoaders:
    """Create all three loaders using one batch-size, seed and control policy.

    Training shuffles and includes controls; validation/test use perturbations
    only, without shuffling or dropping cells. A custom training factory may
    enforce an experiment's source-context selection without changing either
    evaluation loader. The factory has the same interface as make_dataloader.
    """
    training_config.validate()
    common = {
        "counts_layer": "counts",
        "seed": training_config.seed,
        "control_input_mode": control_input_mode,
    }
    factory = make_dataloader if train_loader_factory is None else train_loader_factory
    return DataLoaders(
        train=factory(
            adata,
            split=train_split,
            batch_size=training_config.train_batch_size,
            shuffle=True,
            include_controls=True,
            drop_last=drop_last,
            **common,
        ),
        val=make_dataloader(
            adata,
            split=val_split,
            batch_size=training_config.eval_batch_size,
            shuffle=False,
            include_controls=False,
            drop_last=False,
            **common,
        ),
        test=make_dataloader(
            adata,
            split=test_split,
            batch_size=training_config.eval_batch_size,
            shuffle=False,
            include_controls=False,
            drop_last=False,
            **common,
        ),
    )


@torch.inference_mode()
def evaluate(
    adata: ad.AnnData,
    bundle: ModelBundle,
    loader: DataLoader,
    *,
    top_genes: int = 50,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Evaluate a perturbation-only loader with bounded host memory.

    Predictions are averaged by perturbation. Both predicted and observed
    deltas use the same mean of the corresponding batch-specific control
    profiles stored by :func:`fusepert.pp.aggregate_perturbations`. The reported
    delta Pearson is the mean of per-perturbation Pearson correlations, not a
    single correlation after flattening all perturbations.
    """
    _check_bundle(bundle)
    pp.validate_anndata(adata)
    import pandas as pd

    if top_genes <= 0:
        raise ValueError("top_genes must be positive")
    aggregate = adata.uns[pp.UNS_KEY]["aggregates"]
    observed_expression_all = np.asarray(
        aggregate["perturbation_expression"], dtype=np.float32
    )
    control_expression_all = np.asarray(
        aggregate["control_expression"], dtype=np.float32
    )
    observed_delta_all = np.asarray(aggregate["observed_delta"], dtype=np.float32)
    target_readout_all = np.asarray(
        aggregate["perturbation_readout_index"], dtype=np.int64
    )
    num_samples, num_outputs = observed_delta_all.shape
    if num_outputs != len(bundle.output_positions):
        raise ValueError("aggregate and model training-output dimensions do not match")
    evaluation_output_indices = bundle.evaluation_output_indices.detach().cpu().numpy()
    if len(evaluation_output_indices) != len(bundle.readout_positions):
        raise ValueError(
            "evaluation mapping and primary readout dimensions do not match"
        )

    bundle.model.eval()
    encodings = bundle.encode_genes()
    prediction_sum = torch.zeros((num_samples, num_outputs), dtype=torch.float32)
    cell_count = torch.zeros(num_samples, dtype=torch.float32)
    for batch in loader:
        sample = batch["target_sample_index"].long()
        if torch.any(sample < 0) or torch.any(sample >= num_samples):
            raise ValueError("evaluation loader must contain perturbation cells only")
        local = {key: value.to(bundle.device) for key, value in batch.items()}
        output = bundle.model(
            local["control_expression"],
            local["perturbation_index"],
            local["perturbation_mask"],
            local["library_size"],
            bundle.output_positions,
            local["perturbation_output_index"],
            cell_input_indices=bundle.evaluation_output_indices,
            gene_encodings=encodings,
        )
        prediction_sum.index_add_(
            0, sample, output["predicted_expression"].float().cpu()
        )
        cell_count.index_add_(0, sample, torch.ones(len(sample), dtype=torch.float32))

    sample_values = np.flatnonzero(cell_count.numpy() > 0)
    if not len(sample_values):
        raise ValueError("evaluation loader contains no perturbation cells")
    counts = cell_count[sample_values].numpy()
    predicted_expression_all = (
        prediction_sum[sample_values] / cell_count[sample_values].unsqueeze(1)
    ).numpy()
    # Metrics use the configured primary readout space.
    predicted_expression = predicted_expression_all[:, evaluation_output_indices]
    observed_expression = observed_expression_all[sample_values][
        :, evaluation_output_indices
    ]
    control_expression = control_expression_all[sample_values][
        :, evaluation_output_indices
    ]
    predicted_delta = predicted_expression - control_expression
    observed_delta = observed_delta_all[sample_values][:, evaluation_output_indices]
    target_readout = target_readout_all[sample_values]

    difference = predicted_delta - observed_delta
    delta_r, valid_delta_r = _mean_rowwise_pearson(predicted_delta, observed_delta)
    expression_r, valid_expression_r = _mean_rowwise_pearson(
        predicted_expression, observed_expression
    )
    num_readouts = len(bundle.readout_positions)
    k = min(int(top_genes), num_readouts)
    top = np.argpartition(-np.abs(observed_delta), kth=k - 1, axis=1)[:, :k]
    predicted_top = np.take_along_axis(predicted_delta, top, axis=1)
    observed_top = np.take_along_axis(observed_delta, top, axis=1)
    top_r, valid_top_r = _mean_rowwise_pearson(predicted_top, observed_top)
    valid_target = target_readout >= 0
    target_errors = np.abs(
        np.take_along_axis(difference, target_readout.clip(min=0), axis=1)
    )
    target_per_condition = (target_errors * valid_target).sum(1) / valid_target.sum(
        1
    ).clip(min=1)
    has_target = valid_target.any(1)
    target_mae = (
        float(target_per_condition[has_target].mean())
        if has_target.any()
        else float("nan")
    )

    metrics: dict[str, float | int] = {
        "pearson_delta": delta_r,
        "pearson_delta_pooled": _pearson(predicted_delta, observed_delta),
        "mse_delta": float(np.square(difference).mean()),
        "mae_delta": float(np.abs(difference).mean()),
        f"pearson_top{k}": top_r,
        f"mse_top{k}": float(np.square(predicted_top - observed_top).mean()),
        f"direction_accuracy_top{k}": float(
            (np.sign(predicted_top) == np.sign(observed_top)).mean()
        ),
        "target_mae": target_mae,
        "pearson_expression": expression_r,
        "num_valid_pearson": valid_delta_r,
        f"num_valid_pearson_top{k}": valid_top_r,
        "num_valid_expression_pearson": valid_expression_r,
        "num_cells": int(counts.sum()),
        "num_perturbations": len(sample_values),
    }

    perturbations = np.asarray(aggregate["perturbations"], dtype=str)
    splits = np.asarray(aggregate.get("split", []), dtype=str)
    records = []
    for row, sample in enumerate(sample_values):
        local_top = top[row]
        records.append(
            {
                "sample_index": int(sample),
                "perturbation": str(perturbations[sample]),
                "split": str(splits[sample]) if len(splits) == num_samples else "",
                "n_cells": int(counts[row]),
                "expression_r": _pearson(
                    predicted_expression[row], observed_expression[row]
                ),
                "delta_r": _pearson(predicted_delta[row], observed_delta[row]),
                "delta_mse": float(np.square(difference[row]).mean()),
                "delta_mae": float(np.abs(difference[row]).mean()),
                f"delta_r_top{k}": _pearson(predicted_top[row], observed_top[row]),
                f"delta_mse_top{k}": float(
                    np.square(
                        predicted_delta[row, local_top] - observed_delta[row, local_top]
                    ).mean()
                ),
                f"direction_accuracy_top{k}": float(
                    (
                        np.sign(predicted_delta[row, local_top])
                        == np.sign(observed_delta[row, local_top])
                    ).mean()
                ),
                "target_abs_error": (
                    float(target_per_condition[row])
                    if has_target[row]
                    else float("nan")
                ),
            }
        )
    table = pd.DataFrame(records)
    if "contexts" in aggregate:
        table["context"] = np.asarray(aggregate["contexts"], dtype=str)[sample_values]
        table["sample_id"] = np.asarray(aggregate["sample_ids"], dtype=str)[
            sample_values
        ]
        metrics["num_evaluation_groups"] = len(sample_values)
        metrics["num_perturbations"] = table["perturbation"].nunique()
    return metrics, table


@torch.inference_mode()
def predict(
    adata: ad.AnnData,
    bundle: ModelBundle,
    loader: DataLoader,
    *,
    layer_added: str | None = "fusepert_prediction",
) -> np.ndarray:
    """Predict expanded training outputs and optionally write a full-G layer."""
    _check_bundle(bundle)
    pp.validate_anndata(adata)
    bundle.model.eval()
    encodings = bundle.encode_genes()
    prediction = np.full(
        (adata.n_obs, len(bundle.output_positions)), np.nan, np.float32
    )
    for batch in loader:
        local = {key: value.to(bundle.device) for key, value in batch.items()}
        output = bundle.model(
            local["control_expression"],
            local["perturbation_index"],
            local["perturbation_mask"],
            local["library_size"],
            bundle.output_positions,
            local["perturbation_output_index"],
            cell_input_indices=bundle.evaluation_output_indices,
            gene_encodings=encodings,
        )
        rows = batch["obs_index"].numpy()
        prediction[rows] = output["predicted_expression"].float().cpu().numpy()
    if layer_added is not None:
        full = np.full(adata.shape, np.nan, np.float32)
        full[:, bundle.output_positions.cpu().numpy()] = prediction
        adata.layers[layer_added] = full
    return prediction


@torch.inference_mode()
def export_predictions(
    adata: ad.AnnData,
    bundle: ModelBundle,
    loader: DataLoader,
    reference: ad.AnnData | str | Path,
    path: str | Path,
    *,
    method: str = "FusePert",
    metadata: dict[str, Any] | None = None,
    overwrite: bool = False,
    prediction_mode: str = "joint",
) -> ad.AnnData:
    """Export only complete test/readout predictions, with reproducible control pairings.

    The reference is checked against current source expression, controls, splits and
    centroids. Unlike ``predict``, no all-observation or all-graph-gene layer is allocated.
    ``prediction_mode="predicted_additive"`` evaluates each target separately
    with the same control and checkpoint, then sums expression-space deltas.
    """
    _check_bundle(bundle)
    if prediction_mode not in {"joint", "predicted_additive"}:
        raise ValueError("prediction_mode must be joint or predicted_additive")
    if prediction_mode == "predicted_additive" and method == "FusePert":
        method = "FusePert_predicted_additive"
    pp.validate_anndata(adata)
    from . import evaluation

    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"prediction already exists: {destination}")
    if loader.drop_last:
        raise ValueError("prediction export requires drop_last=False")
    if (
        not isinstance(loader.collate_fn, _AnnDataCollator)
        or loader.collate_fn.adata is not adata
    ):
        raise ValueError("export requires a FusePert loader built from this AnnData")
    collator = loader.collate_fn
    if collator.expression is not adata.X:
        raise ValueError("export loader must use canonical normalized X")
    collator.set_epoch(0)  # identical deterministic pairing to validation/test loaders
    rows = np.asarray(loader.dataset.indices, dtype=np.int64)
    if len(np.unique(rows)) != len(rows):
        raise ValueError("duplicate target rows in export loader")
    with evaluation._open(reference) as ref:
        evaluation._metadata(ref, "reference")
        if set(adata.obs_names[rows]) != set(ref.obs_names):
            raise ValueError(
                "FusePert export loader must cover exactly the reference target cells"
            )
        evaluation.validate_reference(adata, ref)
        readout_genes = adata.var_names[bundle.readout_positions.detach().cpu().numpy()]
        if not readout_genes.equals(ref.var_names):
            raise ValueError(
                "model readout genes do not match the evaluation reference"
            )
        prediction = np.empty((len(rows), len(readout_genes)), dtype=np.float32)
        output_rows = np.full(adata.n_obs, -1, dtype=np.int64)
        output_rows[rows] = np.arange(len(rows))
        seen = np.zeros(len(rows), dtype=bool)
        control_ids = np.full(len(rows), "", dtype=object)
        bundle.model.eval()
        encodings = bundle.encode_genes()
        for batch in loader:
            indices = batch["obs_index"].numpy()
            positions = output_rows[indices]
            if (positions < 0).any() or seen[positions].any():
                raise ValueError(
                    "export loader emitted unknown or repeated target cells"
                )
            local = {key: value.to(bundle.device) for key, value in batch.items()}
            if prediction_mode == "predicted_additive":
                from .additive import predicted_additive_expression

                output = {
                    "predicted_expression": predicted_additive_expression(
                        bundle, local, encodings
                    )
                }
            else:
                output = bundle.model(
                    local["control_expression"],
                    local["perturbation_index"],
                    local["perturbation_mask"],
                    local["library_size"],
                    bundle.output_positions,
                    local["perturbation_output_index"],
                    cell_input_indices=bundle.evaluation_output_indices,
                    gene_encodings=encodings,
                )
            prediction[positions] = (
                output["predicted_expression"]
                .index_select(1, bundle.evaluation_output_indices)
                .float()
                .cpu()
                .numpy()
            )
            selected = batch["control_obs_index"].numpy()
            has_control = selected >= 0
            control_ids[positions[has_control]] = adata.obs_names[
                selected[has_control]
            ].to_numpy(str)
            seen[positions] = True
        if not seen.all():
            raise ValueError("export loader omitted target cells")
        if not np.isfinite(prediction).all():
            raise FloatingPointError("FusePert generated non-finite test predictions")
        artifact = evaluation.make_prediction(
            prediction,
            ref,
            cell_ids=adata.obs_names[rows],
            gene_names=readout_genes,
            method=method,
            control_cell_ids=control_ids,
            metadata={
                **(metadata or {}),
                "control_input_mode": collator.control_input_mode,
                "control_input_seed": collator.seed,
                "control_pairing_epoch": 0,
                "control_pairing_policy": "blake2b_seed_epoch_target_id_sorted_batch_controls_v1",
                "loss_control_reference": "batch_mean",
                "combination_id": bundle.model.combination_id,
                "combination_mode": bundle.model.config.combination_mode,
                "graph_keys": list(bundle.graph_keys),
                "prediction_mode": prediction_mode,
                "additive_reference": "input_control_expression"
                if prediction_mode == "predicted_additive"
                else "not_applicable",
            },
        )
    evaluation.save_prediction(artifact, destination, overwrite=overwrite)
    return artifact


def save_checkpoint(
    adata: ad.AnnData,
    bundle: ModelBundle,
    path: str | Path,
    *,
    training_state: TrainingState | None = None,
    overwrite: bool = False,
) -> Path:
    """Save a model checkpoint with its gene-space and training contracts."""
    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"checkpoint already exists: {destination}")
    _check_bundle(bundle)
    pp.validate_anndata(adata)
    gene_space = adata.uns[pp.UNS_KEY]["gene_space"]
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA,
        "combination_id": bundle.model.combination_id,
        "architecture_id": bundle.model.architecture_id,
        "model_state_dict": bundle.model.state_dict(),
        "model_config": bundle.model.config.to_dict(),
        "graph_keys": list(bundle.graph_keys),
        "feature_key": bundle.feature_key,
        "graph_gene_symbols": list(map(str, gene_space["graph_gene_symbols"])),
        "readout_positions": list(map(int, gene_space["readout_positions"])),
        "training_output_positions": list(
            map(int, gene_space["training_output_positions"])
        ),
        "evaluation_output_indices": list(
            map(int, gene_space["evaluation_output_indices"])
        ),
    }
    if training_state is not None:
        if training_state.bundle is not bundle:
            raise ValueError("training_state belongs to a different ModelBundle")
        payload["training"] = {
            "epoch": int(training_state.epoch),
            "control_input_mode": training_state.control_input_mode,
            "control_input_seed": training_state.control_input_seed,
            "training_config": asdict(training_state.config),
            "loss_config": asdict(training_state.loss_config),
            "early_stopping_state": {
                "best_val_score": training_state.best_val_score,
                "best_epoch": training_state.best_epoch,
                "bad_epochs": training_state.early_stopping_bad_epochs,
                "stopped_early": training_state.stopped_early,
                "last_validation_epoch": training_state.last_validation_epoch,
            },
            "optimizer_state_dict": training_state.optimizer.state_dict(),
            "scheduler_state_dict": training_state.scheduler.state_dict(),
            "scaler_state_dict": (
                None
                if training_state.scaler is None
                else training_state.scaler.state_dict()
            ),
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination


def load_model(
    adata: ad.AnnData,
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[ModelBundle, dict[str, Any]]:
    """Restore model weights after checking the AnnData gene-space contract."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported FusePert AnnData checkpoint schema")
    model_config = ModelConfig.from_dict(payload["model_config"])
    mode = model_config.combination_mode
    if payload.get("combination_id") != COMBINATION_IDS[mode]:
        raise ValueError(
            "checkpoint combination_id does not match its combination_mode"
        )
    if payload.get("architecture_id") != ARCHITECTURE_IDS[mode]:
        raise ValueError(
            "checkpoint architecture_id does not match its combination_mode"
        )
    pp.validate_anndata(adata)
    state = adata.uns[pp.UNS_KEY]["gene_space"]
    current_symbols = list(map(str, state["graph_gene_symbols"]))
    current_positions = list(map(int, state["readout_positions"]))
    current_outputs = list(map(int, state["training_output_positions"]))
    current_evaluation = list(map(int, state["evaluation_output_indices"]))
    if current_symbols != list(payload["graph_gene_symbols"]):
        raise ValueError("checkpoint and AnnData use different graph genes or ordering")
    if current_positions != list(payload["readout_positions"]):
        raise ValueError("checkpoint and AnnData use different readout positions")
    if current_outputs != list(payload["training_output_positions"]):
        raise ValueError("checkpoint and AnnData use different training outputs")
    if current_evaluation != list(payload["evaluation_output_indices"]):
        raise ValueError(
            "checkpoint and AnnData use different evaluation-output mapping"
        )
    bundle = setup_model(
        adata,
        graph_keys=payload["graph_keys"],
        feature_key=payload["feature_key"],
        config=model_config,
        device=device,
    )
    bundle.model.load_state_dict(payload["model_state_dict"], strict=True)
    return bundle, payload


def _train_loop(
    adata,
    state,
    train_loader,
    val_loader,
    *,
    run_dir,
    notebook_layout,
    verbose,
):
    """Use the shared training loop with combination-specific evaluation and checkpoints."""
    return _single._train_loop(
        adata,
        state,
        train_loader,
        val_loader,
        run_dir=run_dir,
        notebook_layout=notebook_layout,
        verbose=verbose,
        train_epoch_fn=train_epoch,
        evaluate_fn=evaluate,
        save_checkpoint_fn=save_checkpoint,
        protocol_id=PROTOCOL_IDS[state.bundle.model.config.combination_mode],
    )


def train(
    adata: ad.AnnData,
    bundle: ModelBundle,
    loaders: DataLoaders,
    *,
    training_config: TrainingConfig,
    run_dir: str | Path,
    loss_config: LossConfig | None = None,
    verbose: bool = True,
) -> TrainingResult:
    """Train once using prepared model/loaders and the structured output layout.

    Creates optimizer/scheduler state, validates each epoch, applies early
    stopping, and saves checkpoints/{best,last}.pt, logs/history.csv,
    metrics/best_val_per_perturbation.csv and training_summary.json. Only the
    validation loader selects checkpoints; this function never iterates the test loader.

    Existing training outputs are rejected; use a separate directory for each
    combinatorial run. Existing run configuration is preserved and checked.
    """
    from ..config import _check_saved_run_config

    _check_bundle(bundle)
    pp.validate_anndata(adata)
    training_config.validate()
    selected_loss = loss_config or LossConfig()
    selected_loss.validate()
    for loader in (loaders.train, loaders.val):
        if (
            not isinstance(loader.collate_fn, _AnnDataCollator)
            or loader.collate_fn.adata is not adata
        ):
            raise ValueError(
                "train requires FusePert loaders built from the supplied AnnData"
            )
        if not len(loader):
            raise ValueError(
                "training and validation loaders must contain at least one batch"
            )
    if loaders.val.drop_last:
        raise ValueError("validation requires drop_last=False")
    run_dir = Path(run_dir)
    config_path = run_dir / "run_config.json"
    config = {
        "training_protocol": PROTOCOL_IDS[bundle.model.config.combination_mode],
        "model": bundle.model.config.to_dict(),
        "training": asdict(training_config),
        "loss": asdict(selected_loss),
        "graphs": list(bundle.graph_keys),
        "combination_id": bundle.model.combination_id,
    }
    if config_path.exists():
        _check_saved_run_config(config_path, config)
    state = setup_training(
        bundle,
        loaders.train,
        training_config=training_config,
        loss_config=selected_loss,
    )
    if not config_path.exists():
        config["data"] = {
            "control_input_mode": state.control_input_mode,
            "control_input_seed": state.control_input_seed,
        }
        save_json(config, config_path)
    return _train_loop(
        adata,
        state,
        loaders.train,
        loaders.val,
        run_dir=run_dir,
        notebook_layout=True,
        verbose=verbose,
    )
