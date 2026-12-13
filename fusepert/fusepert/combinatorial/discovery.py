"""Opt-in phenotype discovery; benchmark training and reference exports are unchanged.

Discovery has no test split. Train on all conditions, or hold out whole pair
conditions for validation. Predictions are normalized-log condition means under
one shared mixture of batch control means, never fabricated target cells.
"""
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from ..config import save_json
from ..io import file_hash
from . import pp, tl
from .config import TrainingConfig

PROTOCOL_ID = "fusepert_combinatorial_discovery_v1"


def _table(mapping):
    singles = {c for c, split in mapping.items() if "+" not in c and split == "train"}
    table = pd.DataFrame(sorted(mapping.items()), columns=["condition", "split"])
    table["n_targets"] = table.condition.str.count(r"\+") + 1
    table["seen"] = [sum(g in singles for g in c.split("+")) for c in table.condition]
    table["subgroup"] = ["seen_single" if n == 1 else f"combo_seen{s}"
                         for n, s in zip(table.n_targets, table.seen)]
    table["training_subgroup"] = table.subgroup
    return mapping, table


def split_conditions(conditions, *, protocol="all_train", seed=42, val_fraction=0.1):
    """Retain every condition; validation fraction is over pairs, rounded up."""
    if protocol not in {"all_train", "pair_validation"}:
        raise ValueError("discovery protocol must be all_train or pair_validation")
    unique = sorted(set(conditions) - {""})
    if not unique or any(pp.canonical_condition(c, ()) != c for c in unique):
        raise ValueError("expected nonempty canonical single/pair conditions")
    mapping = dict.fromkeys(unique, "train")
    if protocol == "pair_validation":
        if not 0 < val_fraction < 1:
            raise ValueError("val_fraction must lie strictly between zero and one")
        pairs = [c for c in unique if "+" in c]
        nval = int(np.ceil(len(pairs) * val_fraction))
        if nval == 0 or nval >= len(pairs):
            raise ValueError("need nonempty training and validation pair sets")
        held = np.random.default_rng(seed).permutation(pairs)[:nval]
        mapping.update(dict.fromkeys(held, "val"))
    return _table(mapping)


def read_assignments(path, conditions, protocol):
    """Reload an audited discovery assignment without regenerating membership."""
    from ..splits import read_split
    table = read_split(path)
    if protocol not in {"all_train", "pair_validation"}:
        raise ValueError("unknown discovery protocol")
    if "context" in table or set(table.condition) != set(conditions) - {""}:
        raise ValueError("discovery assignments must exactly cover observed conditions")
    if any(pp.canonical_condition(c, ()) != c for c in table.condition):
        raise ValueError("discovery conditions must be canonical")
    required = {"train"} if protocol == "all_train" else {"train", "val"}
    if set(table.split) != required:
        raise ValueError(f"discovery requires splits {sorted(required)}")
    if not table.loc[~table.condition.str.contains('+', regex=False), 'split'].eq('train').all():
        raise ValueError("all singles must be training conditions")
    if protocol == "pair_validation" and not table.loc[table.condition.str.contains('+', regex=False), 'split'].eq('train').any():
        raise ValueError("at least one pair must remain in training")
    return _table(dict(zip(table.condition, table.split)))


def prepare_data(raw, *, protocol="all_train", val_fraction=0.1, **kwargs):
    """Use standard count/HGNC/HVG preparation with discovery-only membership.

    Training-only HVGs remain the default. Pass readout_genes to hold the gene
    space fixed across discovery runs. Existing benchmark protocols are rejected.
    """
    from .experiments import prepare_data as prepare
    if protocol not in {"all_train", "pair_validation"}:
        raise ValueError("expected a discovery protocol")
    return prepare(raw, protocol=protocol, val_fraction=val_fraction, **kwargs)


@dataclass
class DiscoveryResult:
    history: pd.DataFrame
    last_checkpoint: Path
    best_checkpoint: Path | None
    selected_checkpoint: Path


def train(adata, bundle, *, training_config: TrainingConfig, run_dir,
          loss_config=None, selection="last", verbose=True):
    """Train without test data; validation is inferred from prepared membership.

    Fixed epoch count: early_stopping must be False. Best selection requires a
    validation set. Both best (when available) and last weights are preserved.
    """
    tl._check_bundle(bundle)
    pp.validate_anndata(adata)
    training_config.validate()
    if training_config.early_stopping:
        raise ValueError("discovery training requires early_stopping=False")
    if selection not in {"last", "best"}:
        raise ValueError("selection must be last or best")
    obs = adata.obs
    splits = set(obs.loc[obs.fusepert_is_perturbed, "fusepert_split"].astype(str))
    if splits not in ({"train"}, {"train", "val"}):
        raise ValueError("discovery accepts train or train+val, without test/excluded cells")
    if not obs.loc[~obs.fusepert_is_perturbed, "fusepert_split"].eq("train").all():
        raise ValueError("all discovery controls must be in train")
    has_val = "val" in splits
    if selection == "best" and not has_val:
        raise ValueError("best checkpoint selection requires validation")
    path = Path(run_dir)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose a new empty discovery result directory: {path}")
    common = dict(seed=training_config.seed, control_input_mode="batch_mean", drop_last=False)
    loader = tl.make_dataloader(adata, split="train", batch_size=training_config.train_batch_size,
                                include_controls=True, shuffle=True, **common)
    val = (tl.make_dataloader(adata, split="val", batch_size=training_config.eval_batch_size,
                              include_controls=False, shuffle=False, **common) if has_val else None)
    state = tl.setup_training(bundle, loader, training_config=training_config, loss_config=loss_config)
    for name in ("checkpoints", "logs", "metrics"):
        (path / name).mkdir(parents=True, exist_ok=True)
    save_json(dict(training_protocol=PROTOCOL_ID, model=bundle.model.config.to_dict(),
                   training=asdict(training_config), loss=asdict(state.loss_config),
                   graphs=list(bundle.graph_keys), selection=selection,
                   validation=has_val, control_input_mode="batch_mean"), path / "run_config.json")
    rows, best_score, best_epoch = [], -np.inf, None
    best_path = path / "checkpoints/best.pt" if has_val else None
    last_path = path / "checkpoints/last.pt"
    while state.epoch < training_config.max_epochs:
        metrics = tl.train_epoch(adata, state, loader)
        row = {f"train_{k}": v for k, v in metrics.items()}
        row["epoch"] = state.epoch
        if val is not None:
            score, per_condition = tl.evaluate(adata, bundle, val, top_genes=training_config.evaluation_top_genes)
            row.update({f"val_{k}": v for k, v in score.items()})
            current = float(score["pearson_delta"])
            # Keep checkpoint state meaningful even if a validation score is undefined.
            state.last_validation_epoch = state.epoch
            if np.isfinite(current) and current > state.best_val_score:
                state.best_val_score, state.best_epoch = current, state.epoch
            if np.isfinite(current) and current > best_score:
                best_score, best_epoch = current, state.epoch
                tl.save_checkpoint(adata, bundle, best_path, training_state=state, overwrite=best_path.exists())
                per_condition.to_csv(path / "metrics/best_val_per_perturbation.csv", index=False)
        rows.append(row)
        pd.DataFrame(rows).to_csv(path / "logs/history.csv", index=False)
        if verbose:
            print(f"epoch={state.epoch}/{training_config.max_epochs} loss={metrics['total']:.5f}"
                  + (f" val_pearson_delta={current:.5f}" if has_val else ""), flush=True)
    tl.save_checkpoint(adata, bundle, last_path, training_state=state)
    if best_epoch is None:
        best_path = None
    selected = last_path if selection == "last" else best_path
    summary = dict(training_protocol=PROTOCOL_ID, epochs_completed=state.epoch,
                   validation=has_val, best_epoch=best_epoch,
                   best_val_score=float(best_score) if best_epoch is not None else None,
                   selection=selection, selected_checkpoint=str(selected) if selected else None,
                   checkpoint_sha256=file_hash(selected) if selected else None,
                   last_checkpoint_sha256=file_hash(last_path), stop_reason="max_epochs")
    save_json(summary, path / "training_summary.json")
    if selected is None:
        raise ValueError("No finite validation Pearson score; last.pt saved, best selection unavailable")
    return DiscoveryResult(pd.DataFrame(rows), last_path, best_path, selected)


def enumerate_conditions(genes):
    """Unique singles followed by all distinct unordered pairs (no self-pairs)."""
    genes = sorted(set(map(str, genes)))
    if not genes or any(pp.canonical_condition(g, ()) != g or "+" in g for g in genes):
        raise ValueError("genes must contain canonical single gene symbols")
    return genes + [f"{a}+{b}" for a, b in combinations(genes, 2)]


@torch.inference_mode()
def predict_conditions(adata, bundle, *, conditions=None, genes=None, batch_size=128,
                       batch_weighting="control_cells", metadata=None):
    """Return condition x primary-HVG normalized-log predictions.

    Defaults to all combinations of observed single targets. All conditions use
    the same batch-control mixture (control-cell counts, or equal batch weights).
    No condition-specific observed expression, cell count or library is required.
    The decoder's normalized expression is independent of NB library exposure.
    """
    tl._check_bundle(bundle)
    pp.validate_anndata(adata)
    if batch_size < 1 or batch_weighting not in {"control_cells", "equal"}:
        raise ValueError("invalid batch_size or batch_weighting")
    if conditions is not None and genes is not None:
        raise ValueError("provide conditions or genes, not both")
    observed = adata.obs.loc[adata.obs.fusepert_is_perturbed]
    membership = observed.groupby("fusepert_perturbation", observed=True).fusepert_split.first().astype(str).to_dict()
    if conditions is None:
        genes = genes if genes is not None else [c for c in membership if "+" not in c]
        conditions = enumerate_conditions(genes)
    conditions = list(conditions)
    canonical = [pp.canonical_condition(c, ()) for c in conditions]
    if not conditions or canonical != conditions or len(set(conditions)) != len(conditions):
        raise ValueError("conditions must be unique canonical singles/pairs")
    symbols = adata.var_names
    graph_indices = np.full((len(conditions), 2), -1, dtype=np.int64)
    outputs = np.full_like(graph_indices, -1)
    output_positions = bundle.output_positions.cpu().numpy()
    output_index = {int(p): i for i, p in enumerate(output_positions)}
    for i, c in enumerate(conditions):
        pos = symbols.get_indexer(c.split("+"))
        if (pos < 0).any():
            raise ValueError(f"target absent from trained graph: {c}")
        graph_indices[i, :len(pos)] = pos
        outputs[i, :len(pos)] = [output_index.get(int(p), -1) for p in pos]
    controls = adata.uns[pp.UNS_KEY]["controls"]
    counts = np.asarray(controls["num_control_cells"])
    active = np.flatnonzero(counts > 0)
    if not len(active):
        raise ValueError("no control profiles")
    means = np.asarray(controls["mean_expression"], dtype=np.float32)
    if not np.array_equal(controls["positions"], output_positions) or not np.isfinite(means).all():
        raise ValueError("control output space differs from model, or nonfinite controls")
    weights = counts[active].astype(float) if batch_weighting == "control_cells" else np.ones(len(active))
    weights /= weights.sum()
    device = bundle.device
    bundle.model.eval()
    encodings = bundle.encode_genes()
    prediction = np.zeros((len(conditions), len(bundle.readout_positions)), dtype=np.float32)
    for start in range(0, len(conditions), batch_size):
        end = min(start + batch_size, len(conditions))
        targets = torch.as_tensor(graph_indices[start:end], device=device)
        target_outputs = torch.as_tensor(outputs[start:end], device=device)
        for b, weight in zip(active, weights):
            control = torch.as_tensor(means[b], device=device).expand(end-start, -1)
            result = bundle.model(control, targets, torch.ones(end-start, device=device),
                                  torch.ones(end-start, device=device), bundle.output_positions,
                                  target_outputs, cell_input_indices=bundle.evaluation_output_indices,
                                  gene_encodings=encodings)["predicted_expression"]
            prediction[start:end] += weight * result.index_select(1, bundle.evaluation_output_indices).float().cpu().numpy()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("nonfinite discovery predictions")
    obs = pd.DataFrame(index=pd.Index(conditions, name="condition"))
    obs["n_targets"] = [len(c.split("+")) for c in conditions]
    obs["observed_split"] = [membership.get(c, "unmeasured") for c in conditions]
    obs["is_train"] = obs.observed_split.eq("train")
    obs["is_observed"] = obs.observed_split.ne("unmeasured")
    positions = bundle.readout_positions.cpu().numpy()
    result = ad.AnnData(prediction, obs=obs, var=pd.DataFrame(index=symbols[positions].copy()))
    result.uns["discovery"] = dict(protocol=PROTOCOL_ID, expression_scale="normalized_log1p",
                                  normalization_target_sum=bundle.model.config.normalization_target_sum,
                                  batch_weighting=batch_weighting,
                                  batch_names=np.asarray(controls["batch_levels"])[active],
                                  batch_weights=weights, graph_keys=list(bundle.graph_keys),
                                  metadata_json=__import__('json').dumps(metadata or {}, sort_keys=True))
    return result
