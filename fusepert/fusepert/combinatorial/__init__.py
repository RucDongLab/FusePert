"""Single- and dual-target perturbation models and training APIs.

Use ``from fusepert import combinatorial as gc``. Target source-role embeddings
are summed before the additive intervention MLP: ``f(e_A + e_B)``.
The only supported combination_mode is ``sum_before_mlp``.
"""

from importlib import import_module

__all__ = [
    "FusePert",
    "FusePertLoss",
    "ModelConfig",
    "TrainingConfig",
    "LossConfig",
    "evaluation",
    "datasets",
    "discovery",
    "pp",
    "tl",
]


def __getattr__(name):
    if name in {"pp", "tl", "evaluation", "datasets", "discovery"}:
        value = import_module(f"{__name__}.{name}")
    elif name in {"FusePert", "FusePertLoss"}:
        value = getattr(import_module(f"{__name__}.model"), name)
    elif name in {"ModelConfig", "TrainingConfig"}:
        value = getattr(import_module(f"{__name__}.config"), name)
    elif name == "LossConfig":
        value = getattr(import_module("fusepert.config"), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
