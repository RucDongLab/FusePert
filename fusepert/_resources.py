"""Load small, versioned biological resources bundled with FusePert."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np
import pandas as pd

from .preprocessing.common import clean_gene_symbol


@lru_cache(maxsize=1)
def _gears_gene_set() -> tuple[str, ...]:
    resource = resources.files("fusepert.resources").joinpath("gears_gene_set.csv")
    with resources.as_file(resource) as path:
        table = pd.read_csv(path, dtype="string")
    columns = [
        column
        for column in table.columns
        if not str(column).lower().startswith("unnamed")
    ]
    if len(columns) != 1:
        raise ValueError(
            "bundled GEARS gene set must contain exactly one non-index column"
        )
    genes = tuple(clean_gene_symbol(value) for value in table[columns[0]])
    if len(genes) != 9853:
        raise ValueError("bundled GEARS gene set must contain exactly 9853 genes")
    if any(not gene for gene in genes):
        raise ValueError("bundled GEARS gene set contains an empty gene symbol")
    if len(set(genes)) != len(genes):
        raise ValueError("bundled GEARS gene set contains duplicate gene symbols")
    return genes


def get_gears_gene_set() -> np.ndarray:
    """Return a copy of the bundled 9,853-gene GEARS vocabulary."""
    return np.asarray(_gears_gene_set(), dtype=str).copy()


__all__ = ["get_gears_gene_set"]
