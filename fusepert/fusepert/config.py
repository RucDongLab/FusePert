"""Typed configuration and JSON helpers for the public FusePert package."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, TypeVar


T = TypeVar("T")


def _strict_dataclass(cls: type[T], values: Mapping[str, Any]) -> T:
    """Construct a dataclass while rejecting misspelled or obsolete fields."""
    allowed = {field.name for field in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**dict(values))


def load_json(path: str | Path) -> dict[str, Any]:
    """Read one UTF-8 JSON object."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_saved_run_config(path: Path, expected: Mapping[str, Any]) -> None:
    saved = load_json(path)
    if isinstance(saved.get("loss"), dict):
        # Earlier training runs always used NB and did not record a mode.
        saved["loss"].setdefault("reconstruction", "nb")
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"Run configuration does not match training inputs: {key}")


def save_json(value: Mapping[str, Any], path: str | Path) -> None:
    """Atomically write deterministic, human-readable JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)


@dataclass(frozen=True)
class ModelConfig:
    """FusePert with separate cell-input and training-output gene spaces.

    ``num_readout_genes`` is the primary HVG space used by the basal encoder
    and benchmark evaluation. ``num_output_genes`` may additionally include
    measured non-HVG perturbation targets reconstructed during training.
    ``None`` restricts outputs to the primary readout genes.
    """

    num_readout_genes: int
    gene_feature_dim: int
    num_graph_views: int
    num_output_genes: int | None = None
    num_graph_genes: int = 0
    use_missing_gene_embedding: bool = False
    graph_hidden_dim: int = 128
    latent_dim: int = 128
    exphormer_layers: int = 4
    exphormer_heads: int = 4
    exphormer_ffn_multiplier: int = 4
    graph_dropout: float = 0.1
    cell_hidden_dim: int = 512
    cell_mlp_layers: int = 1
    cell_dropout: float = 0.2
    intervention_hidden_multiplier: int = 4
    intervention_mlp_layers: int = 1
    dropout: float = 0.1
    normalization_target_sum: float = 4000.0
    nb_dispersion_floor: float = 1e-4
    direct_effect_direction: str = "knockdown"
    use_feature_input_layernorm: bool = False
    use_cell_input_layernorm: bool = False
    use_cell_latent_layernorm: bool = True
    use_role_projection_layernorm: bool = True

    @property
    def effective_num_output_genes(self) -> int:
        return (
            self.num_readout_genes
            if self.num_output_genes is None
            else self.num_output_genes
        )

    def validate(self) -> None:
        positive = (
            "num_readout_genes",
            "gene_feature_dim",
            "num_graph_views",
            "graph_hidden_dim",
            "latent_dim",
            "exphormer_layers",
            "exphormer_heads",
            "cell_hidden_dim",
            "cell_mlp_layers",
            "intervention_hidden_multiplier",
            "intervention_mlp_layers",
            "exphormer_ffn_multiplier",
        )
        for name in positive:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.num_graph_genes, int) or isinstance(
            self.num_graph_genes, bool
        ):
            raise ValueError("num_graph_genes must be an integer")
        if self.num_graph_genes < 0:
            raise ValueError("num_graph_genes must be non-negative")
        if self.use_missing_gene_embedding and self.num_graph_genes <= 0:
            raise ValueError(
                "num_graph_genes must be positive when use_missing_gene_embedding=True"
            )
        if self.num_output_genes is not None and (
            not isinstance(self.num_output_genes, int)
            or isinstance(self.num_output_genes, bool)
            or self.num_output_genes < self.num_readout_genes
        ):
            raise ValueError(
                "num_output_genes must be None or an integer >= num_readout_genes"
            )
        if self.graph_hidden_dim % self.exphormer_heads:
            raise ValueError("graph_hidden_dim must be divisible by exphormer_heads")
        for name in ("graph_dropout", "cell_dropout", "dropout"):
            value = getattr(self, name)
            if not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.normalization_target_sum <= 0 or self.nb_dispersion_floor <= 0:
            raise ValueError("NB constants must be positive")
        if self.direct_effect_direction not in {"knockdown", "activation", "learned"}:
            raise ValueError(
                "direct_effect_direction must be 'knockdown', 'activation', or 'learned'"
            )
        for name in (
            "use_missing_gene_embedding",
            "use_feature_input_layernorm",
            "use_cell_input_layernorm",
            "use_cell_latent_layernorm",
            "use_role_projection_layernorm",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ModelConfig":
        config = _strict_dataclass(cls, values)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LossConfig:
    """Training objective. nb_weight scales the selected reconstruction term."""

    nb_weight: float = 1.0
    de_weight: float = 1.0
    de_top_genes: int = 50
    target_weight: float = 0.25
    delta_cosine_weight: float = 0.1
    huber_delta: float = 1.0
    eps: float = 1e-8
    reconstruction: str = "nb"

    @property
    def reconstruction_metric(self) -> str:
        """Name of the reconstruction term in loss dictionaries and training logs."""
        return "mse" if self.reconstruction == "mse_lognorm" else "nb"

    def validate(self) -> None:
        if self.reconstruction not in ("nb", "mse_lognorm"):
            raise ValueError("reconstruction must be 'nb' or 'mse_lognorm'")
        if (
            min(
                self.nb_weight,
                self.de_weight,
                self.target_weight,
                self.delta_cosine_weight,
            )
            < 0
        ):
            raise ValueError("loss weights must be non-negative")
        if (
            not isinstance(self.de_top_genes, int)
            or isinstance(self.de_top_genes, bool)
            or self.de_top_genes <= 0
        ):
            raise ValueError("de_top_genes must be a positive integer")
        if self.huber_delta <= 0 or self.eps <= 0:
            raise ValueError("loss numerical constants must be positive")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "LossConfig":
        config = _strict_dataclass(cls, values)
        config.validate()
        return config


@dataclass(frozen=True)
class TrainingConfig:
    """Optimizer, scheduler, evaluation, reproducibility, and device settings."""

    run_name: str
    seed: int = 2026
    max_epochs: int = 100
    train_batch_size: int = 512
    eval_batch_size: int = 512
    evaluation_top_genes: int = 50
    max_learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    scheduler: str = "linear_warmup_cosine"
    warmup_ratio: float = 0.1
    initial_learning_rate: float = 1e-5
    min_learning_rate: float = 1e-5
    # Parameters used when scheduler="onecycle".
    onecycle_pct_start: float = 0.2
    onecycle_div_factor: float = 25.0
    onecycle_final_div_factor: float = 1000.0
    gradient_clip_norm: float = 1.0
    use_amp: bool = True
    device: str = "cuda:0"
    early_stopping: bool = True
    early_stopping_start_epoch: int = 60
    early_stopping_patience: int = 20

    def validate(self) -> None:
        if not self.run_name.strip():
            raise ValueError("run_name must be non-empty")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.run_name):
            raise ValueError(
                "run_name may contain only letters, numbers, '.', '_' and '-'"
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        for name in (
            "max_epochs",
            "train_batch_size",
            "eval_batch_size",
            "evaluation_top_genes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if any(
            not math.isfinite(value) or value <= 0
            for value in (
                self.max_learning_rate,
                self.weight_decay,
                self.gradient_clip_norm,
            )
        ):
            raise ValueError("optimizer constants must be positive")
        if self.scheduler not in {"linear_warmup_cosine", "onecycle"}:
            raise ValueError("scheduler must be 'linear_warmup_cosine' or 'onecycle'")
        if self.scheduler == "linear_warmup_cosine":
            if not 0 <= self.warmup_ratio < 1:
                raise ValueError("warmup_ratio must be in [0, 1)")
            for name in ("initial_learning_rate", "min_learning_rate"):
                value = getattr(self, name)
                if not math.isfinite(value) or not 0 <= value <= self.max_learning_rate:
                    raise ValueError(
                        f"{name} must be finite and between zero and max_learning_rate"
                    )
        else:
            if not 0 < self.onecycle_pct_start < 1:
                raise ValueError("onecycle_pct_start must be in (0, 1)")
            if any(
                not math.isfinite(value) or value <= 0
                for value in (
                    self.onecycle_div_factor,
                    self.onecycle_final_div_factor,
                )
            ):
                raise ValueError("OneCycleLR division factors must be positive")
        if not isinstance(self.use_amp, bool):
            raise ValueError("use_amp must be boolean")
        if not isinstance(self.early_stopping, bool):
            raise ValueError("early_stopping must be boolean")
        for name, minimum in (
            ("early_stopping_start_epoch", 0),
            ("early_stopping_patience", 1),
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "TrainingConfig":
        # Old serialized configs explicitly contain the OneCycle parameters.
        # Preserve their schedule instead of silently treating them as new runs.
        if "scheduler" not in values and any(
            key.startswith("onecycle_") for key in values
        ):
            values = {**values, "scheduler": "onecycle"}
        config = _strict_dataclass(cls, values)
        config.validate()
        return config


def load_release_config(
    path: str | Path,
) -> tuple[ModelConfig, TrainingConfig, LossConfig, dict[str, Any]]:
    payload = load_json(path)
    expected = {"model", "training", "loss", "graphs"}
    missing = expected - set(payload)
    unknown = set(payload) - expected
    if missing:
        raise ValueError(f"release config is missing sections: {sorted(missing)}")
    if unknown:
        raise ValueError(f"release config has unknown sections: {sorted(unknown)}")
    return (
        ModelConfig.from_dict(payload["model"]),
        TrainingConfig.from_dict(payload["training"]),
        LossConfig.from_dict(payload["loss"]),
        dict(payload["graphs"]),
    )
