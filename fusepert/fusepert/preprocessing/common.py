"""Dataset-agnostic deterministic preprocessing utilities."""

from __future__ import annotations

from itertools import combinations
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


GENE_COLUMNS = (
    "gene_symbol",
    "symbol",
    "gene",
    "Gene",
    "genes",
    "preferred_name",
    "target_gene",
)


def clean_gene_symbol(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+\(\d+\)$", "", text)
    if re.fullmatch(r"ENS[A-Z]*G\d+\.\d+", text, flags=re.IGNORECASE):
        text = text.rsplit(".", 1)[0]
    return text.upper()


def guess_column(columns: Iterable[str], candidates: Sequence[str]) -> str:
    original = list(map(str, columns))
    lower = {column.lower(): column for column in original}
    for candidate in candidates:
        if candidate in original:
            return candidate
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    raise KeyError(f"none of {list(candidates)} found in {original}")


def dense_float32(matrix) -> np.ndarray:
    return np.asarray(
        matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=np.float32
    )


def canonical_edges(source, target, weight) -> pd.DataFrame:
    source, target = np.asarray(source, np.int64), np.asarray(target, np.int64)
    low, high = np.minimum(source, target), np.maximum(source, target)
    frame = pd.DataFrame(
        {"source": low, "target": high, "weight": np.asarray(weight, np.float32)}
    )
    frame = frame.loc[frame.source != frame.target]
    return frame.groupby(["source", "target"], as_index=False, sort=True).weight.max()


def topk_union(
    edges: pd.DataFrame, k: int, threshold: float = -np.inf, mutual: bool = False
) -> pd.DataFrame:
    frame = edges.loc[np.isfinite(edges.weight) & (edges.weight > threshold)].copy()
    directed = pd.concat(
        (
            frame.rename(columns={"source": "node", "target": "neighbor"}),
            frame.rename(columns={"target": "node", "source": "neighbor"}),
        ),
        ignore_index=True,
    )
    directed = directed.sort_values(
        ["node", "weight", "neighbor"], ascending=[True, False, True]
    )
    directed = directed.groupby("node", sort=False).head(k)
    chosen = set(zip(directed.node.astype(int), directed.neighbor.astype(int)))
    keep = []
    for row in frame.itertuples(index=False):
        left, right = (
            (int(row.source), int(row.target)) in chosen,
            (int(row.target), int(row.source)) in chosen,
        )
        keep.append(left and right if mutual else left or right)
    return frame.loc[keep].reset_index(drop=True)


def align_embeddings(
    table: pd.DataFrame,
    vocab: Sequence[str],
    output_dim: int,
    seed: int,
    feature_columns: Sequence[str] | None = None,
):
    gene_column = guess_column(table.columns, GENE_COLUMNS)
    if feature_columns is not None:
        missing = set(feature_columns) - set(table.columns)
        if missing:
            raise ValueError(
                f"embedding feature columns are missing: {sorted(missing)}"
            )
        numeric = list(feature_columns)
    else:
        numeric = [
            column
            for column in table.select_dtypes(include=[np.number]).columns
            if column != gene_column
        ]
    if not numeric:
        candidates = [column for column in table.columns if column != gene_column]
        array_column = next(
            (
                column
                for column in candidates
                if len(table[column].dropna())
                and isinstance(
                    table[column].dropna().iloc[0], (list, tuple, np.ndarray)
                )
            ),
            None,
        )
        if array_column is None:
            raise ValueError(
                "embedding table has no numeric or array-valued feature columns"
            )
        matrix = np.stack(table[array_column].map(np.asarray)).astype(np.float32)
        source = {
            "mode": "array_column",
            "column": str(array_column),
            "input_dimension": matrix.shape[1],
        }
    else:
        matrix = (
            table[numeric]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(np.float32, copy=True)
        )
        source = {
            "mode": "explicit_numeric_columns"
            if feature_columns is not None
            else "all_numeric_columns",
            "column_count": len(numeric),
            "first_columns": list(map(str, numeric[:10])),
            "last_columns": list(map(str, numeric[-10:])),
            "input_dimension": matrix.shape[1],
        }
    keys = table[gene_column].map(clean_gene_symbol).to_numpy()
    buckets: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        if key:
            buckets.setdefault(key, []).append(index)
    aligned = np.zeros((len(vocab), matrix.shape[1]), np.float32)
    present = np.zeros(len(vocab), bool)
    for index, symbol in enumerate(map(clean_gene_symbol, vocab)):
        rows = buckets.get(symbol, [])
        if rows:
            aligned[index] = np.nanmean(matrix[rows], axis=0)
            present[index] = True
    aligned = np.nan_to_num(aligned, nan=0.0, posinf=0.0, neginf=0.0)
    if aligned.shape[1] > output_dim and present.sum() > 1:
        components = min(output_dim, int(present.sum()) - 1, aligned.shape[1])
        pca = PCA(n_components=components, svd_solver="randomized", random_state=seed)
        reduced = np.zeros((len(vocab), output_dim), np.float32)
        reduced[present, :components] = pca.fit_transform(aligned[present]).astype(
            np.float32
        )
        aligned = reduced
    elif aligned.shape[1] < output_dim:
        aligned = np.pad(aligned, ((0, 0), (0, output_dim - aligned.shape[1])))
    source["gene_column"] = str(gene_column)
    source["output_dimension"] = int(output_dim)
    return aligned.astype(np.float32), present, source


def cosine_knn_edges(
    features: np.ndarray,
    present: np.ndarray,
    k: int,
    *,
    threshold: float = -np.inf,
    mutual: bool = False,
) -> pd.DataFrame:
    indices = np.flatnonzero(present)
    if len(indices) <= k:
        raise ValueError("not enough present genes for requested k")
    matrix = np.asarray(features[indices], np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    neighbors = NearestNeighbors(
        n_neighbors=k + 1, metric="cosine", algorithm="brute"
    ).fit(matrix)
    distance, local = neighbors.kneighbors(matrix)
    rows = []
    for source_local in range(len(indices)):
        for target_local, dist in zip(
            local[source_local, 1:], distance[source_local, 1:]
        ):
            score = 1.0 - float(dist)
            if score > threshold:
                rows.append(
                    (int(indices[source_local]), int(indices[target_local]), score)
                )
    if rows:
        frame = canonical_edges(*zip(*rows))
    else:
        frame = pd.DataFrame(
            {
                "source": pd.Series(dtype=np.int64),
                "target": pd.Series(dtype=np.int64),
                "weight": pd.Series(dtype=np.float32),
            }
        )
    return topk_union(frame, k, threshold=threshold, mutual=mutual)


def go_jaccard_edges(
    gene2go: dict,
    vocab: Sequence[str],
    *,
    min_term_size: int,
    max_term_size: int,
    topk: int,
    threshold: float = 0.0,
) -> pd.DataFrame:
    terms_by_gene = {
        index: set(
            map(str, gene2go.get(symbol, gene2go.get(clean_gene_symbol(symbol), [])))
        )
        for index, symbol in enumerate(vocab)
    }
    members: dict[str, list[int]] = {}
    for gene, terms in terms_by_gene.items():
        for term in terms:
            members.setdefault(term, []).append(gene)
    shared: dict[tuple[int, int], int] = {}
    retained_term_count = np.zeros(len(vocab), np.int64)
    for genes in members.values():
        if min_term_size <= len(genes) <= max_term_size:
            retained = sorted(set(genes))
            retained_term_count[retained] += 1
            for pair in combinations(retained, 2):
                shared[pair] = shared.get(pair, 0) + 1
    rows = []
    for (left, right), intersection in shared.items():
        # Numerator and denominator use the same filtered GO universe.
        union = retained_term_count[left] + retained_term_count[right] - intersection
        if union:
            rows.append((left, right, intersection / union))
    frame = pd.DataFrame(rows, columns=["source", "target", "weight"])
    return topk_union(frame, topk, threshold=threshold, mutual=False)
