"""Read and validate fixed perturbation assignments without generating new splits."""

from pathlib import Path
import numpy as np
import pandas as pd

CONTROL_LABELS = {
    "",
    "CTRL",
    "CONTROL",
    "NON-TARGETING",
    "NON_TARGETING",
    "NONTARGETING",
    "NTC",
}


def canonical_single(value):
    parts = [p.strip().upper() for p in str(value).split("+")]
    targets = [p for p in parts if p not in CONTROL_LABELS]
    if not targets:
        return "CTRL"
    if len(set(targets)) != 1:
        raise ValueError(f"Expected one perturbation target: {value!r}")
    return targets[0]


def read_split(path: str | Path) -> pd.DataFrame:
    """Read a nonempty CSV with condition/split and optional context/subgroup fields."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Fixed split file not found: {path}. No split is generated."
        )
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if table.empty or not {"condition", "split"}.issubset(table):
        raise ValueError(
            "Fixed split must contain nonempty condition,split columns; template headers are not assignments."
        )
    if table[["condition", "split"]].apply(lambda x: x.str.strip().eq("").any()).any():
        raise ValueError("Fixed split contains empty condition or split labels")
    if not table.split.isin(["train", "val", "test", "exclude"]).all():
        raise ValueError("Allowed assignments: train, val, test, exclude")
    keys = ["context", "condition"] if "context" in table else ["condition"]
    if "context" in table and table.context.str.strip().eq("").any():
        raise ValueError("Context names must be nonempty")
    if table.duplicated(keys).any():
        raise ValueError(f"Duplicate or conflicting fixed assignments: {keys}")
    return table


def condition_mapping(table, observed, *, allow_exclude=False, allow_absent=False):
    """Validate single-target coverage and return canonical target-to-split labels."""
    if "context" in table:
        raise ValueError(
            "A single-context split must not contain context-specific assignments"
        )
    table = table.copy()
    table["condition"] = table.condition.map(canonical_single)
    if table.condition.duplicated().any():
        raise ValueError("Formatting aliases collide in the fixed split")
    controls = table.condition.eq("CTRL")
    if not table.loc[controls, "split"].eq("train").all():
        raise ValueError("Control cells must be assigned to train")
    table = table.loc[~controls]
    observed = {canonical_single(x) for x in observed} - {"CTRL"}
    expected = set(table.condition)
    if observed - expected:
        raise ValueError(
            f"Missing fixed target assignments: {sorted(observed - expected)[:20]}"
        )
    if not allow_absent and expected - observed:
        raise ValueError(
            f"Fixed targets absent from data: {sorted(expected - observed)[:20]}"
        )
    if not allow_exclude and table.split.eq("exclude").any():
        raise ValueError(
            "Excluded conditions are not supported by this preprocessing path"
        )
    return dict(zip(table.condition, table.split))


def combination_assignments(path, observed, protocol):
    """Validate fixed single/pair conditions and preserve stage-specific subgroup labels."""
    from fusepert.combinatorial.pp import canonical_condition

    if protocol not in {"combination_holdout", "gene_holdout"}:
        raise ValueError("Unknown combination protocol")
    table = read_split(path)
    if "context" in table:
        raise ValueError("Combination split must be condition-level")
    canonical = table.condition.map(
        lambda c: canonical_condition(c, tuple(CONTROL_LABELS))
    )
    if canonical.duplicated().any() or not canonical.equals(table.condition):
        raise ValueError(
            "Use unique, canonical sorted A+B labels; omit control rows from combination splits"
        )
    universe = set(observed) - {""}
    if set(table.condition) != universe:
        raise ValueError(
            "Fixed combination assignments must cover exactly the observed canonical conditions, including exclusions"
        )
    train_singles = {
        c for c in table.loc[table.split.eq("train"), "condition"] if "+" not in c
    }
    table["n_targets"] = table.condition.str.count(r"\+") + 1
    seen = table.condition.map(lambda c: sum(g in train_singles for g in c.split("+")))
    if "seen" in table and not np.array_equal(
        pd.to_numeric(table.seen).to_numpy(), seen.to_numpy()
    ):
        raise ValueError("Published seen counts disagree with final training singles")
    table["seen"] = seen
    table["training_subgroup"] = [
        ("seen_single" if s else "unseen_single") if n == 1 else f"combo_seen{s}"
        for n, s in zip(table.n_targets, table.seen)
    ]
    if protocol == "gene_holdout" and (
        "subgroup" not in table or table.subgroup.eq("").any()
    ):
        raise ValueError(
            "gene_holdout requires the published stage-specific subgroup column"
        )
    if "subgroup" not in table:
        table["subgroup"] = table.training_subgroup
    if protocol == "combination_holdout":
        active = table.loc[table.split.ne("exclude")]
        if not active.loc[active.n_targets.eq(1), "split"].eq("train").all():
            raise ValueError(
                "Combination holdout requires all retained singles in training"
            )
        if not active.loc[active.n_targets.eq(2), "seen"].eq(2).all():
            raise ValueError(
                "Retained pairs require both corresponding training singles"
            )
    return dict(zip(table.condition, table.split)), table


def cross_assignments(obs, spec, path):
    """Apply source train/val and target test assignments, with controls in train."""
    table = read_split(path)
    if "context" not in table:
        raise ValueError("Cross-context splits require context,condition,split")
    table["condition"] = table.condition.map(canonical_single)
    if table.duplicated(["context", "condition"]).any():
        raise ValueError("Canonical cross-context assignments collide")
    if table.split.eq("exclude").any():
        raise ValueError("This cross-context cohort uses all retained perturbations")
    obs = obs.copy()
    contexts = set(spec["sources"]) | {spec["target"]}
    if set(obs.context.astype(str)) != contexts or set(table.context) - contexts:
        raise ValueError("Context names do not match this fold")
    controls = table.condition.eq("CTRL")
    if not table.loc[controls, "split"].eq("train").all():
        raise ValueError("All contexts controls are training controls")
    target = table.context.eq(spec["target"]) & ~controls
    source = table.context.isin(spec["sources"]) & ~controls
    if (
        not table.loc[target, "split"].eq("test").all()
        or not table.loc[source, "split"].isin(["train", "val"]).all()
    ):
        raise ValueError(
            "Target perturbations must be test; source perturbations must be train/val"
        )
    if table.loc[source].groupby("condition").split.nunique().gt(1).any():
        raise ValueError("A source target has different splits across contexts")
    mapping = table.set_index(["context", "condition"]).split
    perturbed = obs.fusepert_condition.ne("CTRL")
    pairs = pd.MultiIndex.from_frame(
        obs.loc[perturbed, ["context", "fusepert_condition"]]
    )
    assigned = mapping.reindex(pairs)
    if assigned.isna().any():
        raise ValueError("Missing fixed context/target assignments")
    observed_pairs = set(pairs.tolist())
    expected_pairs = set(
        mapping.loc[mapping.index.get_level_values(1) != "CTRL"].index.tolist()
    )
    if observed_pairs != expected_pairs:
        raise ValueError(
            "Fixed cross-context assignment universe differs from the counts cohort"
        )
    obs["split"] = "train"
    obs.loc[perturbed, "split"] = assigned.to_numpy()
    partition = {
        split: sorted(table.loc[source & table.split.eq(split), "condition"].unique())
        for split in ["train", "val"]
    }
    if not all(partition.values()):
        raise ValueError("Source train and val assignments must both be nonempty")
    return obs, partition


__all__ = [
    "read_split",
    "canonical_single",
    "condition_mapping",
    "combination_assignments",
    "cross_assignments",
]
