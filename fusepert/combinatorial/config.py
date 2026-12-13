"""Configuration for single- and dual-target combination experiments."""

from dataclasses import dataclass

from ..config import ModelConfig as _SingleModelConfig
from ..config import TrainingConfig as _SingleTrainingConfig
from ._contract import COMBINATION_IDS


@dataclass(frozen=True)
class ModelConfig(_SingleModelConfig):
    """Sum target source embeddings before the shared intervention MLP."""

    combination_mode: str = "sum_before_mlp"

    def validate(self) -> None:
        super().validate()
        if self.combination_mode not in COMBINATION_IDS:
            raise ValueError(
                f"combination_mode must be one of {tuple(COMBINATION_IDS)}"
            )


@dataclass(frozen=True)
class TrainingConfig(_SingleTrainingConfig):
    """Combination training defaults; explicit arguments override these values."""

    train_batch_size: int = 128
    max_epochs: int = 200
    early_stopping: bool = False
