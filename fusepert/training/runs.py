"""Run lifecycle and checkpoint-linked prediction provenance."""

from datetime import datetime, timezone
from hashlib import sha256
import ast
import json
from pathlib import Path
import re
from uuid import uuid4

from ..config import save_json

PROTOCOL_ID = "fusepert_additive_training_v1"
DEFAULT_GRAPH_KEYS = ("string", "go", "depmap", "jump_crispr")


def graph_run_name(base_name, graph_keys):
    """Keep the default four-view name; label other ordered graph settings.

    Order is significant because graph views occupy distinct model channels.
    Ordinary keys produce readable names such as ``run__graphs-string-go``.
    Unusual or long keys also carry a digest to prevent filename collisions.
    """
    if isinstance(graph_keys, str):
        raise ValueError("graph_keys must be a sequence of graph names")
    keys = tuple(graph_keys)
    if not keys or any(not isinstance(key, str) or not key for key in keys):
        raise ValueError("graph_keys must contain nonempty graph names")
    if len(set(keys)) != len(keys):
        raise ValueError("graph_keys must be unique")
    if keys == DEFAULT_GRAPH_KEYS:
        return base_name
    label = "-".join(re.sub(r"[^A-Za-z0-9_]", "_", key) for key in keys)
    if len(label) > 100 or any(not re.fullmatch(r"[A-Za-z0-9_]+", key) for key in keys):
        digest = sha256(json.dumps(keys).encode()).hexdigest()[:12]
        label = label[:100] + "-" + digest
    suffix = "__graphs-" + label
    return base_name if base_name.endswith(suffix) else base_name + suffix


def notebook_graph_keys(path):
    """Read literal graph selectors without executing a notebook for runner skipping."""
    selectors = {}
    notebook = json.loads(Path(path).read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        source = source if isinstance(source, str) else "".join(source)
        for node in ast.parse(source).body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {
                    "CORE_GRAPH_KEYS",
                    "OPTIONAL_GRAPH_KEYS",
                }:
                    try:
                        value = ast.literal_eval(node.value)
                        if not isinstance(value, (tuple, list)):
                            raise ValueError("graph selectors must be tuples or lists")
                        selectors[target.id] = tuple(value)
                    except (ValueError, TypeError) as error:
                        raise ValueError(
                            "Use literal graph selectors or pass --graphs explicitly"
                        ) from error
    if "CORE_GRAPH_KEYS" not in selectors:
        raise ValueError(f"Notebook has no CORE_GRAPH_KEYS selector: {path}")
    keys = selectors["CORE_GRAPH_KEYS"] + selectors.get("OPTIONAL_GRAPH_KEYS", ())
    graph_run_name("validate", keys)
    return keys


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_run_directory(path):
    """Start a fresh run, preserving an existing run in a sibling archive.

    Call only when explicitly starting training. Prediction and comparison
    never move files. Prepared data and other method directories are untouched.
    """
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"Run directory must not be a symlink: {path}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"Run path is not a directory: {path}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archive = (
            path.parent / "archived_runs" / f"{path.name}_{stamp}_{uuid4().hex[:8]}"
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        path.rename(archive)
        print(f"Previous run preserved at: {archive}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def training_summary(state):
    """Describe a completed loop after validation of its final epoch."""
    if state.epoch < 1 or state.last_validation_epoch != state.epoch:
        raise ValueError("Validate every completed epoch before finalizing the run")
    if not state.stopped_early and state.epoch != state.config.max_epochs:
        raise ValueError("Training has not reached early stopping or max_epochs")
    return {
        "epochs_completed": state.epoch,
        "max_epochs": state.config.max_epochs,
        "early_stopping": state.config.early_stopping,
        "early_stopping_start_epoch": state.config.early_stopping_start_epoch,
        "early_stopping_patience": state.config.early_stopping_patience,
        "monitor": "val_pearson_delta",
        "mode": "max",
        "best_epoch": state.best_epoch,
        "best_val_score": state.best_val_score,
        "bad_epochs": state.early_stopping_bad_epochs,
        "stopped_early": state.stopped_early,
        "stop_reason": "early_stopping" if state.stopped_early else "max_epochs",
    }


def save_training_summary(state, run_dir, *, protocol_id=None):
    """Record training completion and bind it to the selected checkpoint."""
    run_dir = Path(run_dir)
    summary = training_summary(state)
    summary.update(
        training_protocol=PROTOCOL_ID if protocol_id is None else protocol_id,
        checkpoint_sha256=file_hash(run_dir / "checkpoints/best.pt"),
    )
    save_json(summary, run_dir / "training_summary.json")
    return summary


def prediction_metadata(run_dir, *, graph_keys=None):
    """Require a completed current-protocol run and identify its best checkpoint."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    summary = json.loads((run_dir / "training_summary.json").read_text())
    if graph_keys is not None and tuple(config.get("graphs", ())) != tuple(graph_keys):
        raise ValueError("Saved FusePert run does not match the selected graph setting")
    if (
        config.get("training_protocol") != PROTOCOL_ID
        or summary.get("training_protocol") != PROTOCOL_ID
    ):
        raise ValueError(
            "A completed FusePert run is required before exporting or comparing results"
        )
    for key in (
        "max_epochs",
        "early_stopping",
        "early_stopping_start_epoch",
        "early_stopping_patience",
    ):
        if key not in config["training"] or summary.get(key) != config["training"][key]:
            raise ValueError(f"Training summary and configuration disagree: {key}")
    checkpoint_hash = file_hash(run_dir / "checkpoints/best.pt")
    if summary.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Best checkpoint differs from the completed training run")
    return {
        "training_protocol": PROTOCOL_ID,
        "intervention_mode": "additive",
        "checkpoint_sha256": checkpoint_hash,
        "run_name": run_dir.name,
    }


def validate_prediction(run_dir, path=None, *, graph_keys=None):
    """Reject stale model predictions before reuse, scoring or runner skipping."""
    import anndata as ad

    run_dir = Path(run_dir)
    expected = prediction_metadata(run_dir, graph_keys=graph_keys)
    path = run_dir / "predictions/test_predictions.h5ad" if path is None else Path(path)
    prediction = ad.read_h5ad(path, backed="r")
    try:
        evaluation = prediction.uns["evaluation"]
        metadata = json.loads(evaluation.get("run_metadata_json", "{}"))
        if evaluation.get("method") != "FusePert" or any(
            metadata.get(k) != v for k, v in expected.items()
        ):
            raise ValueError(
                "Saved FusePert predictions do not match the current training run"
            )
    finally:
        prediction.file.close()


def run_is_complete(run_dir, *, graph_keys=None):
    """A historical prediction or executed notebook alone is not completion."""
    run_dir = Path(run_dir)
    if not (run_dir / "metrics/test/metrics.csv").is_file():
        return False
    try:
        validate_prediction(run_dir, graph_keys=graph_keys)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True
