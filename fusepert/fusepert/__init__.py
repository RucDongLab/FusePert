"""FusePert: interpretable perturbation response prediction with Exphormer-MG."""

from __future__ import annotations

import importlib

from .config import LossConfig, ModelConfig, TrainingConfig


def __getattr__(name: str):
    """Load the Scanpy-style namespaces only when they are first accessed."""
    if name in {
        "networks",
        "transfer",
        "pp",
        "tl",
        "viewer",
        "evaluation",
        "datasets",
        "priors",
        "identifiers",
        "splits",
        "io",
        "utils",
    }:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name == "FusePert":
        model = importlib.import_module(".model", __name__).FusePert
        globals()[name] = model
        return model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "1.2.0"
__all__ = [
    "FusePert",
    "LossConfig",
    "ModelConfig",
    "TrainingConfig",
    "networks",
    "transfer",
    "pp",
    "tl",
    "viewer",
    "evaluation",
    "datasets",
    "priors",
    "identifiers",
    "splits",
    "io",
    "utils",
    "__version__",
]
