"""AnnData-native model preparation and notebook-scale training steps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    import pandas as pd

import anndata as ad
import numpy as np
from scipy import sparse
import torch
from torch.utils.data import DataLoader, Dataset

from . import pp
from .config import LossConfig, ModelConfig, TrainingConfig, save_json
from .model import FusePert, FusePertLoss
from .model.graph import PreparedMultiGraph
from .training.optimizer import build_optimizer
from .training.scheduler import build_scheduler


def _dense_rows(matrix, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    block = matrix[rows][:, columns]
    return np.asarray(
        block.toarray() if sparse.issparse(block) else block, dtype=np.float32
    )


def _torch_adjacency(matrix: sparse.spmatrix, device: torch.device) -> torch.Tensor:
    """Convert a stored graph to binary support for model message passing.

    Graph builders may retain scores in ``adata.varp`` for auditing and
    threshold selection.  The model deliberately receives only whether an
    edge is present, so every nonzero stored value becomes exactly one here.
    """
    binary = sparse.csr_matrix(matrix, dtype=np.float32)
    binary.eliminate_zeros()
    if not np.isfinite(binary.data).all() or np.any(binary.data < 0):
        raise ValueError("model graphs must contain finite non-negative values")
    binary.data[:] = 1.0
    coo = binary.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64)).to(
        device
    )
    values = torch.ones(coo.nnz, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, coo.shape, device=device).coalesce()


@dataclass
class ModelBundle:
    """Model plus the static AnnData-derived graph inputs used in notebooks."""

    model: FusePert
    graph: PreparedMultiGraph
    gene_features: torch.Tensor
    # Primary HVG graph positions used by the basal encoder and benchmark.
    readout_positions: torch.Tensor
    # Expanded decoder/training-output graph positions.
    output_positions: torch.Tensor
    # Local output columns that recover the primary HVG evaluation space.
    evaluation_output_indices: torch.Tensor
    graph_keys: tuple[str, ...]
    feature_key: str
    device: torch.device

    def encode_genes(self) -> dict[str, torch.Tensor]:
        return self.model.encode_genes(self.gene_features, self.graph)


def setup_model(
    adata: ad.AnnData,
    *,
    graph_keys: Sequence[str],
    feature_key: str = "llm_text_embedding",
    config: ModelConfig | None = None,
    device: str | torch.device = "cpu",
    **model_options: Any,
) -> ModelBundle:
    """Construct FusePert using binary support from graphs stored in AnnData.

    Stored edge scores are available for graph construction and auditing, but
    are never passed to the model; all selected nonzero edges enter as one.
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
            "ModelConfig num_graph_genes must match AnnData when "
            "use_missing_gene_embedding=True"
        )
    model = FusePert(config).to(target_device)
    views = [_torch_adjacency(pp.get_graph(adata, key), target_device) for key in keys]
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


class _IndexDataset(Dataset):
    def __init__(self, indices: np.ndarray) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> int:
        return int(self.indices[index])


class _AnnDataCollator:
    def __init__(
        self,
        adata: ad.AnnData,
        *,
        expression_layer: str | None,
        counts_layer: str,
        library_size_key: str,
        control_input_mode: str = "batch_mean",
        seed: int = 2026,
    ) -> None:
        if counts_layer not in adata.layers:
            raise KeyError(f"adata.layers[{counts_layer!r}] does not exist")
        if library_size_key not in adata.obs:
            raise KeyError(f"adata.obs[{library_size_key!r}] does not exist")
        state = adata.uns[pp.UNS_KEY]
        if "controls" not in state or "aggregates" not in state:
            raise ValueError(
                "compute control profiles and perturbation aggregates first"
            )
        self.adata = adata
        self.expression = (
            adata.X if expression_layer is None else adata.layers[expression_layer]
        )
        self.counts = adata.layers[counts_layer]
        self.library_size_key = library_size_key
        self.positions = np.asarray(
            state["gene_space"]["training_output_positions"], np.int64
        )
        self.control_mean = np.asarray(state["controls"]["mean_expression"], np.float32)
        if control_input_mode not in {"batch_mean", "random_control"}:
            raise ValueError(
                "control_input_mode must be 'batch_mean' or 'random_control'"
            )
        self.control_input_mode = control_input_mode
        self.seed = int(seed)
        self.epoch = 0
        self.control_rows = np.full(adata.n_obs, -1, dtype=np.int64)
        if control_input_mode == "random_control":
            if not adata.obs_names.is_unique:
                raise ValueError(
                    "random control pairing requires unique observation names"
                )
            batches = adata.obs["fusepert_batch_index"].to_numpy(np.int64)
            perturbed = adata.obs["fusepert_is_perturbed"].to_numpy(bool)
            self.perturbed_rows = np.flatnonzero(perturbed)
            self.batch_indices = batches
            self.cell_ids = adata.obs_names.to_numpy(str)
            self.control_pools = {}
            for batch in np.unique(batches[perturbed]):
                pool = np.flatnonzero((batches == batch) & ~perturbed)
                if not len(pool):
                    raise ValueError(f"batch {batch} has no control cells")
                # Sorting IDs makes pairing independent of AnnData row order.
                self.control_pools[int(batch)] = pool[
                    np.argsort(adata.obs_names[pool].to_numpy(str))
                ]
            self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Pair by seed, epoch and target ID; independent of loader iteration order."""
        self.epoch = int(epoch)
        if self.control_input_mode != "random_control":
            return
        for row in self.perturbed_rows:
            batch = int(self.batch_indices[row])
            key = f"{self.seed}\0{self.epoch}\0{self.cell_ids[row]}".encode()
            value = int.from_bytes(
                hashlib.blake2b(key, digest_size=8).digest(), "little"
            )
            pool = self.control_pools[batch]
            self.control_rows[row] = pool[value % len(pool)]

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
                obs["fusepert_perturbation_index"].to_numpy(np.int64)
            ),
            "perturbation_readout_index": torch.from_numpy(
                obs["fusepert_perturbation_readout_index"].to_numpy(np.int64)
            ),
            "perturbation_output_index": torch.from_numpy(
                obs["fusepert_perturbation_output_index"].to_numpy(np.int64)
            ),
            "perturbation_mask": torch.from_numpy(perturbed.astype(np.float32)),
        }


def _make_dataloader(
    adata: ad.AnnData,
    *,
    validate,
    collator_type,
    split: str = "train",
    expression_layer: str | None = None,
    counts_layer: str = "counts",
    library_size_key: str = "fusepert_library_size",
    batch_size: int = 512,
    shuffle: bool | None = None,
    include_controls: bool | None = None,
    drop_last: bool | None = None,
    seed: int = 2026,
    control_input_mode: str = "batch_mean",
) -> DataLoader:
    """Create an inspectable DataLoader directly from a prepared AnnData."""
    validate(adata)
    perturbed = adata.obs["fusepert_is_perturbed"].to_numpy(bool)
    if "fusepert_split" not in adata.obs:
        if split != "train":
            raise ValueError("adata.obs['fusepert_split'] is required for val/test")
        selected_perturbations = perturbed
    else:
        selected_perturbations = perturbed & (
            adata.obs["fusepert_split"].astype(str).to_numpy() == split
        )
    if include_controls is None:
        include_controls = split == "train"
    indices = np.flatnonzero(selected_perturbations)
    if include_controls:
        indices = np.concatenate((indices, np.flatnonzero(~perturbed)))
    if not len(indices):
        raise ValueError(f"no cells selected for split {split!r}")
    if shuffle is None:
        shuffle = split == "train"
    if drop_last is None:
        drop_last = split == "train"
    collator = collator_type(
        adata,
        expression_layer=expression_layer,
        counts_layer=counts_layer,
        library_size_key=library_size_key,
        control_input_mode=control_input_mode,
        seed=seed,
    )
    return DataLoader(
        _IndexDataset(indices),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=0,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(seed),
    )


def make_dataloader(
    adata: ad.AnnData,
    *,
    split: str = "train",
    expression_layer: str | None = None,
    counts_layer: str = "counts",
    library_size_key: str = "fusepert_library_size",
    batch_size: int = 512,
    shuffle: bool | None = None,
    include_controls: bool | None = None,
    drop_last: bool | None = None,
    seed: int = 2026,
    control_input_mode: str = "batch_mean",
) -> DataLoader:
    """Create an inspectable DataLoader directly from a prepared AnnData."""
    return _make_dataloader(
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


@dataclass
class DataLoaders:
    """Aligned train/validation/test loaders returned by :func:`make_dataloaders`."""

    train: DataLoader
    val: DataLoader
    test: DataLoader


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
    common = dict(
        counts_layer="counts",
        seed=training_config.seed,
        control_input_mode=control_input_mode,
    )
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


@dataclass
class TrainingState:
    """Mutable optimizer state exposed for one-epoch-at-a-time notebooks."""

    bundle: ModelBundle
    criterion: FusePertLoss
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    config: TrainingConfig
    loss_config: LossConfig
    amp_dtype: torch.dtype | None = None
    scaler: Any = None
    epoch: int = 0
    control_input_mode: str = "batch_mean"
    control_input_seed: int = 2026
    best_val_score: float = -float("inf")
    best_epoch: int = 0
    early_stopping_bad_epochs: int = 0
    stopped_early: bool = False
    last_validation_epoch: int = 0

    def update_early_stopping(self, val_score: float) -> bool:
        """Record validation Pearson-delta once per epoch; return whether to stop.

        A strict improvement over the global best resets patience. The first
        ``early_stopping_start_epoch`` epochs update the best score without
        consuming patience. With defaults, a flat curve stops at epoch 60.
        Manual epoch loops must call this after validation and break on True.
        """
        if self.epoch != self.last_validation_epoch + 1:
            raise ValueError("record validation exactly once after each training epoch")
        if self.stopped_early:
            raise RuntimeError("early stopping already triggered")
        score = float(val_score)
        if not np.isfinite(score):
            raise FloatingPointError(f"non-finite val score at epoch {self.epoch}")
        self.last_validation_epoch = self.epoch
        if score > self.best_val_score:
            self.best_val_score, self.best_epoch = score, self.epoch
            self.early_stopping_bad_epochs = 0
        elif (
            self.config.early_stopping
            and self.epoch > self.config.early_stopping_start_epoch
        ):
            self.early_stopping_bad_epochs += 1
            self.stopped_early = (
                self.early_stopping_bad_epochs >= self.config.early_stopping_patience
            )
        return self.stopped_early


def _training_amp_dtype(
    device: torch.device,
    *,
    enabled: bool,
) -> torch.dtype | None:
    """Choose one AMP dtype for the actual training device.

    ``torch.cuda.is_bf16_supported`` queries the current CUDA device.  Entering
    the bundle's device context keeps dtype selection correct when the model is
    placed on a non-default GPU and ensures setup and epoch execution share one
    immutable policy.
    """
    if not enabled or device.type != "cuda":
        return None
    with torch.cuda.device(device):
        supports_bf16 = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if supports_bf16 else torch.float16


def setup_training(
    bundle: ModelBundle,
    train_loader: DataLoader,
    *,
    training_config: TrainingConfig,
    loss_config: LossConfig | None = None,
) -> TrainingState:
    """Create optimizer/scheduler state without starting the training loop."""
    training_config.validate()
    if len(train_loader) == 0:
        raise ValueError(
            "training loader has zero batches; reduce batch_size or set drop_last=False"
        )
    selected_loss = loss_config or LossConfig()
    selected_loss.validate()
    optimizer = build_optimizer(
        bundle.model,
        learning_rate=training_config.max_learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer, training_config, steps_per_epoch=len(train_loader)
    )
    amp_dtype = _training_amp_dtype(
        bundle.device,
        enabled=training_config.use_amp,
    )
    if amp_dtype == torch.float16:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None
    return TrainingState(
        bundle=bundle,
        control_input_mode=getattr(
            train_loader.collate_fn, "control_input_mode", "batch_mean"
        ),
        control_input_seed=getattr(
            train_loader.collate_fn, "seed", training_config.seed
        ),
        criterion=FusePertLoss(selected_loss),
        optimizer=optimizer,
        scheduler=scheduler,
        config=training_config,
        loss_config=selected_loss,
        amp_dtype=amp_dtype,
        scaler=scaler,
    )


def _delta_targets(
    aggregate_delta: torch.Tensor,
    sample_index: torch.Tensor,
    perturbation_mask: torch.Tensor,
) -> torch.Tensor:
    perturbed = perturbation_mask.bool()
    result = aggregate_delta.new_zeros((len(sample_index), aggregate_delta.shape[1]))
    selected = sample_index[perturbed]
    if selected.numel() and (
        torch.any(selected < 0) or torch.any(selected >= len(aggregate_delta))
    ):
        raise ValueError("a perturbed cell has an invalid sample index")
    if selected.numel():
        result[perturbed] = aggregate_delta[selected]
    return result


def train_epoch(
    adata: ad.AnnData,
    state: TrainingState,
    train_loader: DataLoader,
) -> dict[str, float]:
    """Train exactly one epoch and return its loss components."""
    if state.epoch >= state.config.max_epochs:
        raise RuntimeError("training already reached max_epochs")
    if state.stopped_early:
        raise RuntimeError("early stopping already triggered")
    model = state.bundle.model
    device = state.bundle.device
    aggregate = torch.as_tensor(
        adata.uns[pp.UNS_KEY]["aggregates"]["observed_delta"],
        dtype=torch.float32,
        device=device,
    )
    # Top-DE supervision stays in the primary HVG benchmark space R. Targets
    # are perturbation-level aggregate deltas, while predictions remain
    # per-cell deltas: a deliberately simple semi-pseudobulk objective.
    aggregate_readout = aggregate.index_select(
        1, state.bundle.evaluation_output_indices
    )
    k = min(state.loss_config.de_top_genes, aggregate_readout.shape[1])
    de_by_sample = torch.zeros_like(aggregate_readout, dtype=torch.bool)
    de_by_sample.scatter_(1, aggregate_readout.abs().topk(k, dim=1).indices, True)
    model.train()
    if isinstance(train_loader.collate_fn, _AnnDataCollator):
        train_loader.collate_fn.set_epoch(state.epoch)
    reconstruction_metric = state.loss_config.reconstruction_metric
    totals = dict.fromkeys(("total", reconstruction_metric, "de", "target", "delta_cosine"), 0.0)
    seen = 0
    optimizer_steps = 0
    skipped_optimizer_steps = 0
    for batch in train_loader:
        local = {
            key: value.to(device, non_blocking=True) for key, value in batch.items()
        }
        sample = local["target_sample_index"].clamp_min(0)
        de_mask = de_by_sample[sample] & local["perturbation_mask"][:, None].bool()
        de_target_delta = _delta_targets(
            aggregate_readout,
            local["target_sample_index"],
            local["perturbation_mask"],
        )
        state.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=state.amp_dtype or torch.float32,
            enabled=state.amp_dtype is not None,
        ):
            # Gene encoding is parameter-dependent and is recomputed for every
            # batch.  Including it in autocast enables Tensor Core execution for
            # graph projections and FFNs; numerically sensitive graph softmax
            # reductions remain explicitly FP32 inside the attention module.
            encodings = model.encode_genes(
                state.bundle.gene_features,
                state.bundle.graph,
            )
            output = model(
                local["control_expression"],
                local["perturbation_index"],
                local["perturbation_mask"],
                local["library_size"],
                state.bundle.output_positions,
                local["perturbation_output_index"],
                cell_input_indices=state.bundle.evaluation_output_indices,
                gene_encodings=encodings,
            )
        predicted_delta = (
            output["predicted_expression"].float()
            - local["control_reference_expression"].float()
        )
        predicted_delta_readout = predicted_delta.index_select(
            1, state.bundle.evaluation_output_indices
        )
        losses = state.criterion(
            observed_counts=local["target_counts"].float(),
            nb_mean=output["nb_mean"].float(),
            nb_dispersion=output["nb_dispersion"].float(),
            predicted_expression=output["predicted_expression"].float(),
            observed_expression=local["target_expression"].float(),
            # Centered cosine is deliberately limited to the primary HVG
            # benchmark space R rather than the expanded output space O.
            predicted_delta=predicted_delta_readout,
            target_delta=de_target_delta,
            perturbation_readout_index=local["perturbation_output_index"],
            perturbation_mask=local["perturbation_mask"],
            de_mask=de_mask,
            de_predicted_delta=predicted_delta_readout,
            de_target_delta=de_target_delta,
        )
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError("non-finite training loss")
        if state.scaler is None:
            losses["total"].backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), state.config.gradient_clip_norm
            )
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient")
            state.optimizer.step()
            state.scheduler.step()
            optimizer_steps += 1
        else:
            state.scaler.scale(losses["total"]).backward()
            state.scaler.unscale_(state.optimizer)
            # Let GradScaler handle ordinary FP16 overflow by skipping the
            # optimizer update and reducing its scale. Advancing the LR schedule on
            # a skipped update would desynchronize the schedule from weights.
            previous_scale = float(state.scaler.get_scale())
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), state.config.gradient_clip_norm
            )
            state.scaler.step(state.optimizer)
            state.scaler.update()
            optimizer_updated = float(state.scaler.get_scale()) >= previous_scale
            if optimizer_updated:
                state.scheduler.step()
                optimizer_steps += 1
            else:
                skipped_optimizer_steps += 1
        size = len(local["library_size"])
        seen += size
        for name in totals:
            totals[name] += float(losses[name].detach()) * size
    state.epoch += 1
    return {
        "epoch": float(state.epoch),
        **{name: value / seen for name, value in totals.items()},
        "learning_rate": float(state.scheduler.get_last_lr()[0]),
        "optimizer_steps": float(optimizer_steps),
        "skipped_optimizer_steps": float(skipped_optimizer_steps),
    }


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float).reshape(-1)
    right = np.asarray(right, dtype=float).reshape(-1)
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 2 or left[valid].std() == 0 or right[valid].std() == 0:
        return float("nan")
    return float(np.corrcoef(left[valid], right[valid])[0, 1])


def _mean_rowwise_pearson(left: np.ndarray, right: np.ndarray) -> tuple[float, int]:
    values = np.asarray([_pearson(x, y) for x, y in zip(left, right)], dtype=float)
    valid = np.isfinite(values)
    return (
        float(values[valid].mean()) if valid.any() else float("nan"),
        int(valid.sum()),
    )


@torch.inference_mode()
def evaluate(
    adata: ad.AnnData,
    bundle: ModelBundle,
    loader: DataLoader,
    *,
    top_genes: int = 50,
) -> tuple[dict[str, float | int], "pd.DataFrame"]:
    """Evaluate a perturbation-only loader with bounded host memory.

    Predictions are averaged by perturbation. Both predicted and observed
    deltas use the same mean of the corresponding batch-specific control
    profiles stored by :func:`fusepert.pp.aggregate_perturbations`. The reported
    delta Pearson is the mean of per-perturbation Pearson correlations, not a
    single correlation after flattening all perturbations.
    """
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
    if valid_target.any():
        rows = np.flatnonzero(valid_target)
        target_mae = float(
            np.abs(
                predicted_delta[rows, target_readout[rows]]
                - observed_delta[rows, target_readout[rows]]
            ).mean()
        )
    else:
        target_mae = float("nan")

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
        "num_perturbations": int(len(sample_values)),
    }

    perturbations = np.asarray(aggregate["perturbations"], dtype=str)
    splits = np.asarray(aggregate.get("split", []), dtype=str)
    records = []
    for row, sample in enumerate(sample_values):
        local_top = top[row]
        target = target_readout[row]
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
                    float(
                        abs(predicted_delta[row, target] - observed_delta[row, target])
                    )
                    if target >= 0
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
) -> ad.AnnData:
    """Export only complete test/readout predictions, with reproducible control pairings.

    The reference is checked against current source expression, controls, splits and
    centroids. Unlike ``predict``, no all-observation or all-graph-gene layer is allocated.
    """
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
                "graph_keys": list(bundle.graph_keys),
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
    pp.validate_anndata(adata)
    gene_space = adata.uns[pp.UNS_KEY]["gene_space"]
    payload: dict[str, Any] = {
        "schema_version": "fusepert-anndata-extended-checkpoint-v1",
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
    if payload.get("schema_version") != "fusepert-anndata-extended-checkpoint-v1":
        raise ValueError("unsupported FusePert AnnData checkpoint schema")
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
    model_values = dict(payload["model_config"])
    bundle = setup_model(
        adata,
        graph_keys=payload["graph_keys"],
        feature_key=payload["feature_key"],
        config=ModelConfig.from_dict(model_values),
        device=device,
    )
    bundle.model.load_state_dict(payload["model_state_dict"], strict=True)
    return bundle, payload


@dataclass
class TrainingResult:
    """Training history, final optimizer state, and selected checkpoint paths.

    The state retains the final epoch's weights. Load best_checkpoint for
    predictions; last_checkpoint is saved before any best-model restoration.
    """

    state: TrainingState
    history: Any
    summary: dict[str, Any]
    run_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path


def _train_loop(
    adata: ad.AnnData,
    state: TrainingState,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    run_dir: Path,
    notebook_layout: bool,
    verbose: bool,
    train_epoch_fn=None,
    evaluate_fn=None,
    save_checkpoint_fn=None,
    protocol_id=None,
) -> TrainingResult:
    """Shared epoch/validation/checkpoint implementation for train and fit."""
    import time
    import pandas as pd
    from .training.runs import save_training_summary, training_summary

    train_epoch_fn = train_epoch if train_epoch_fn is None else train_epoch_fn
    evaluate_fn = evaluate if evaluate_fn is None else evaluate_fn
    save_checkpoint_fn = (
        save_checkpoint if save_checkpoint_fn is None else save_checkpoint_fn
    )

    if state.epoch != 0 or state.last_validation_epoch != 0 or state.stopped_early:
        raise ValueError("train requires a fresh training state")
    bundle, training_config, selected_loss = (
        state.bundle,
        state.config,
        state.loss_config,
    )
    reconstruction_metric = selected_loss.reconstruction_metric
    checkpoint_dir = run_dir / "checkpoints" if notebook_layout else run_dir
    log_dir = run_dir / "logs" if notebook_layout else run_dir
    metric_dir = run_dir / "metrics" if notebook_layout else run_dir
    best_checkpoint, last_checkpoint = (
        checkpoint_dir / "best.pt",
        checkpoint_dir / "last.pt",
    )
    history_path = log_dir / "history.csv"
    best_val_path = metric_dir / "best_val_per_perturbation.csv"
    for path in (
        best_checkpoint,
        last_checkpoint,
        history_path,
        best_val_path,
        run_dir / "training_summary.json",
    ):
        if path.exists():
            raise FileExistsError(
                f"Training output already exists; use a fresh run directory: {path}"
            )
    for path in (checkpoint_dir, log_dir, metric_dir):
        path.mkdir(parents=True, exist_ok=True)

    rows = []
    while state.epoch < training_config.max_epochs:
        started = time.time()
        train_metrics = train_epoch_fn(adata, state, train_loader)
        val_metrics, val_table = evaluate_fn(
            adata,
            bundle,
            val_loader,
            top_genes=training_config.evaluation_top_genes,
        )
        loss_terms = {
            reconstruction_metric: (
                selected_loss.nb_weight * train_metrics[reconstruction_metric]
            ),
            "de": selected_loss.de_weight * train_metrics["de"],
            "target": selected_loss.target_weight * train_metrics["target"],
            "delta_cosine": (
                selected_loss.delta_cosine_weight * train_metrics["delta_cosine"]
            ),
        }
        row = {
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"train_weighted_{key}": value for key, value in loss_terms.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "seconds": time.time() - started,
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(history_path, index=False)
        score = float(val_metrics["pearson_delta"])
        should_stop = state.update_early_stopping(score)
        if verbose:
            print(
                f"epoch={state.epoch:03d}/{training_config.max_epochs} "
                f"total={train_metrics['total']:.5f} "
                f"{reconstruction_metric}_term={loss_terms[reconstruction_metric]:.5f} "
                f"de_top{selected_loss.de_top_genes}_term={loss_terms['de']:.5f} "
                f"target_term={loss_terms['target']:.5f} "
                f"delta_cosine_term={loss_terms['delta_cosine']:.5f} "
                f"val_pearson_delta={score:.5f} "
                f"lr={train_metrics['learning_rate']:.3e} "
                f"seconds={row['seconds']:.1f}",
                flush=True,
            )
        if state.best_epoch == state.epoch:
            save_checkpoint_fn(
                adata,
                bundle,
                best_checkpoint,
                training_state=state,
                overwrite=best_checkpoint.exists(),
            )
            val_table.to_csv(best_val_path, index=False)
        if should_stop:
            if verbose:
                print(
                    f"early stopping at epoch {state.epoch}: "
                    f"{state.early_stopping_bad_epochs} epochs without validation improvement",
                    flush=True,
                )
            break

    save_checkpoint_fn(adata, bundle, last_checkpoint, training_state=state)
    if notebook_layout:
        summary = save_training_summary(state, run_dir, protocol_id=protocol_id)
    else:
        summary = training_summary(state)
        save_json(summary, run_dir / "training_summary.json")
    if verbose:
        print(
            f"best_epoch={state.best_epoch} best_val_pearson_delta={state.best_val_score:.5f} "
            f"epochs_completed={state.epoch} stop_reason={summary['stop_reason']}",
            flush=True,
        )
    return TrainingResult(
        state, pd.DataFrame(rows), summary, run_dir, best_checkpoint, last_checkpoint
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

    Existing training outputs are rejected. Notebook callers archive a previous
    run with prepare_run_directory before calling this function. Configuration
    metadata already saved by the notebook is preserved and checked.
    """
    from .config import _check_saved_run_config
    from .training.runs import PROTOCOL_ID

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
        "training_protocol": PROTOCOL_ID,
        "model": bundle.model.config.to_dict(),
        "training": asdict(training_config),
        "loss": asdict(selected_loss),
        "graphs": list(bundle.graph_keys),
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


@dataclass
class FitResult:
    """Compact result returned by :func:`fit`."""

    bundle: ModelBundle
    history: Any
    metrics: Any
    per_perturbation: dict[str, Any]
    run_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path
    best_epoch: int
    stopped_early: bool = False
    epochs_completed: int = 0


def fit(
    adata: ad.AnnData,
    result_dir: str | Path,
    *,
    training_config: TrainingConfig,
    graph_keys: Sequence[str],
    loss_config: LossConfig | None = None,
    model_config: ModelConfig | None = None,
    feature_key: str = "llm_text_embedding",
    train_split: str = "train",
    val_split: str = "val",
    test_split: str = "test",
    use_missing_gene_embedding: bool = True,
    drop_last: bool = False,
    control_input_mode: str = "batch_mean",
    verbose: bool = True,
) -> FitResult:
    """Train with optional early stopping on validation Pearson-delta.

    Defaults protect the first 60 epochs, then stop after 20 consecutive
    epochs without a strict improvement over the global best. Test evaluation
    uses the best validation checkpoint, including checkpoints from epochs 1-60.
    """
    import random
    import pandas as pd

    training_config.validate()
    selected_loss = loss_config or LossConfig()
    selected_loss.validate()
    if isinstance(graph_keys, str):
        raise ValueError("graph_keys must be a sequence of graph names")
    selected_graphs = tuple(graph_keys)
    if not selected_graphs:
        raise ValueError("graph_keys cannot be empty")
    from .training.runs import graph_run_name

    training_config = replace(
        training_config,
        run_name=graph_run_name(training_config.run_name, selected_graphs),
    )
    training_config.validate()
    run_dir = Path(result_dir) / training_config.run_name
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")

    random.seed(training_config.seed)
    np.random.seed(training_config.seed)
    torch.manual_seed(training_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if model_config is None:
        bundle = setup_model(
            adata,
            graph_keys=selected_graphs,
            feature_key=feature_key,
            device=training_config.device,
            use_missing_gene_embedding=use_missing_gene_embedding,
        )
    else:
        bundle = setup_model(
            adata,
            graph_keys=selected_graphs,
            feature_key=feature_key,
            config=model_config,
            device=training_config.device,
        )
    loaders = make_dataloaders(
        adata,
        training_config,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        drop_last=drop_last,
        control_input_mode=control_input_mode,
    )
    state = setup_training(
        bundle,
        loaders.train,
        training_config=training_config,
        loss_config=selected_loss,
    )

    run_dir.mkdir(parents=True, exist_ok=False)
    best_checkpoint = run_dir / "best.pt"
    last_checkpoint = run_dir / "last.pt"
    save_json(
        {
            "data": {
                "feature_key": feature_key,
                "graph_keys": list(selected_graphs),
                "train_split": train_split,
                "val_split": val_split,
                "test_split": test_split,
                "drop_last": bool(drop_last),
                "control_input_mode": control_input_mode,
            },
            "model": bundle.model.config.to_dict(),
            "training": asdict(training_config),
            "loss": asdict(selected_loss),
            "scheduler": training_config.scheduler,
        },
        run_dir / "run_config.json",
    )

    trained = _train_loop(
        adata,
        state,
        loaders.train,
        loaders.val,
        run_dir=run_dir,
        notebook_layout=False,
        verbose=verbose,
    )
    best_bundle, _ = load_model(adata, best_checkpoint, device=training_config.device)
    val_metrics, val_table = evaluate(
        adata,
        best_bundle,
        loaders.val,
        top_genes=training_config.evaluation_top_genes,
    )
    test_metrics, test_table = evaluate(
        adata,
        best_bundle,
        loaders.test,
        top_genes=training_config.evaluation_top_genes,
    )
    metrics = pd.DataFrame(
        [
            {"split": val_split, **val_metrics},
            {"split": test_split, **test_metrics},
        ]
    )
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    val_table.to_csv(run_dir / "best_val_per_perturbation.csv", index=False)
    test_table.to_csv(run_dir / "best_test_per_perturbation.csv", index=False)
    history = trained.history
    if verbose:
        k = min(training_config.evaluation_top_genes, len(bundle.readout_positions))
        columns = [
            "split",
            "pearson_delta",
            "pearson_delta_pooled",
            f"pearson_top{k}",
            "mse_delta",
            f"direction_accuracy_top{k}",
            "num_perturbations",
            "num_cells",
        ]
        print(metrics[columns].to_string(index=False))
    return FitResult(
        bundle=best_bundle,
        history=history,
        metrics=metrics,
        per_perturbation={val_split: val_table, test_split: test_table},
        run_dir=run_dir,
        best_checkpoint=best_checkpoint,
        last_checkpoint=last_checkpoint,
        best_epoch=state.best_epoch,
        stopped_early=state.stopped_early,
        epochs_completed=state.epoch,
    )


__all__ = [
    "DataLoaders",
    "TrainingResult",
    "FitResult",
    "ModelBundle",
    "TrainingState",
    "evaluate",
    "export_predictions",
    "fit",
    "make_dataloader",
    "make_dataloaders",
    "load_model",
    "predict",
    "save_checkpoint",
    "setup_model",
    "setup_training",
    "train",
    "train_epoch",
]
