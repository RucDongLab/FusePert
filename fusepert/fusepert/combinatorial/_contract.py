"""Versioned contracts exclusively for combinatorial experiments."""

COMBINATION_ID = "sum_source_before_additive_mlp_v1"
ARCHITECTURE_ID = "fusepert_combinatorial_sum_source_additive_v1"
CHECKPOINT_SCHEMA = "fusepert-combinatorial-checkpoint-v1"
PROTOCOL_ID = "fusepert_combinatorial_sum_source_training_v1"
MAX_TARGETS = 2

# Identifiers for the supported source composition.
COMBINATION_IDS = {"sum_before_mlp": COMBINATION_ID}
ARCHITECTURE_IDS = {"sum_before_mlp": ARCHITECTURE_ID}
PROTOCOL_IDS = {"sum_before_mlp": PROTOCOL_ID}
