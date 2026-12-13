"""Post-training representations and graph construction for single-gene FusePert models."""

from __future__ import annotations

from contextlib import ExitStack
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from scipy import sparse


def _gene_names(values):
    names = np.asarray(values)
    if (
        names.ndim != 1
        or not len(names)
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise ValueError("Expected a nonempty sequence of graph gene symbols")
    names = names.astype(str)
    if len(np.unique(names)) != len(names):
        raise ValueError("Graph gene symbols must be unique")
    return names


def _unit(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError(
            "Cannot normalize an empty, nonfinite or zero-length embedding"
        )
    return matrix / norms


class NetworkReadouts(NamedTuple):
    """Unit vectors in graph-gene order. The signed response is perturbation @ readout.T."""

    genes: np.ndarray
    functional: np.ndarray
    perturbation: np.ndarray
    readout: np.ndarray

    @classmethod
    def from_embeddings(cls, genes, shared, beta, destination):
        """Center shared vectors across all source genes before row normalization."""
        genes = _gene_names(genes)
        shared, beta, destination = (
            np.asarray(x, dtype=np.float32) for x in (shared, beta, destination)
        )
        for matrix in (shared, beta, destination):
            if matrix.ndim != 2 or matrix.shape[0] != len(genes) or not matrix.shape[1]:
                raise ValueError("Embedding rows must match the graph gene order")
        if beta.shape != destination.shape:
            raise ValueError("Perturbation and destination dimensions differ")
        centered = shared - shared.mean(axis=0, dtype=np.float64).astype(np.float32)
        return cls(genes, _unit(centered), _unit(beta), _unit(destination))

    def export_func_resp(self, path, *, overwrite=False, checkpoint_sha256=None):
        """Write both full score matrices and their shared gene axis to one HDF5 file."""
        import h5py
        from filelock import FileLock

        genes = _gene_names(self.genes)
        n = len(genes)
        for matrix in (self.functional, self.perturbation, self.readout):
            if (
                matrix.ndim != 2
                or matrix.shape[0] != n
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
            ):
                raise ValueError("Expected one unit vector per graph gene")
        if self.perturbation.shape != self.readout.shape:
            raise ValueError(
                "Perturbation and readout vectors must have equal dimensions"
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        block = min(n, 256)
        with FileLock(str(path) + ".lock"):
            if path.exists() and not overwrite:
                raise FileExistsError(path)
            with TemporaryDirectory(dir=path.parent) as stage:
                tmp = Path(stage) / "scores.h5"
                with h5py.File(tmp, "w") as f:
                    f.create_dataset(
                        "genes",
                        data=genes.astype(object),
                        dtype=h5py.string_dtype("utf-8"),
                    )
                    f.attrs["orientation"] = "row_source_column_target"
                    f.attrs["self_edges"] = "excluded (NaN diagonal)"
                    if checkpoint_sha256 is not None:
                        f.attrs["checkpoint_sha256"] = checkpoint_sha256
                    func = f.create_dataset(
                        "func", shape=(n, n), dtype="f4", chunks=(block, block)
                    )
                    resp = f.create_dataset(
                        "resp", shape=(n, n), dtype="f4", chunks=(block, block)
                    )
                    func.attrs["definition"] = (
                        "cosine(centered_shared_i, centered_shared_j)"
                    )
                    resp.attrs["definition"] = (
                        "abs(cosine(intervention_i, destination_j))"
                    )
                    func.attrs["directed"], resp.attrs["directed"] = False, True

                    for start in range(0, n, block):
                        stop = min(start + block, n)
                        rows = slice(start, stop)
                        # Mirror the functional scores so both orders use the exact same weight.
                        values = self.functional[rows] @ self.functional[start:].T
                        width = stop - start
                        upper = np.triu_indices(width, 1)
                        square = values[:, :width]
                        square[upper[1], upper[0]] = square[upper]
                        np.fill_diagonal(square, np.nan)
                        func[rows, start:] = values
                        if stop < n:
                            func[stop:, rows] = values[:, width:].T

                        values = self.perturbation[rows] @ self.readout.T
                        np.abs(values, out=values)
                        values[np.arange(width), np.arange(start, stop)] = np.nan
                        resp[rows, :] = values
                tmp.replace(path)
        return path


def extract_readouts(adata, bundle):
    """Extract functional and intervention-to-readout vectors from a loaded model."""
    import torch

    from .pp import UNS_KEY

    genes = adata.uns[UNS_KEY]["gene_space"]["graph_gene_symbols"]
    if len(genes) != adata.n_vars or len(genes) != bundle.gene_features.shape[0]:
        raise ValueError("Prepared data and model have different graph sizes")
    was_training = bundle.model.training
    bundle.model.eval()
    try:
        with torch.inference_mode():
            encoded = bundle.encode_genes()
            beta = bundle.model.intervention.network(encoded["source"])
            matrices = [
                matrix.float().cpu().numpy()
                for matrix in (encoded["shared"], beta, encoded["destination"])
            ]
        return NetworkReadouts.from_embeddings(genes, *matrices)
    finally:
        bundle.model.train(was_training)


def export_func_resp(adata, checkpoint, path, *, device="cpu", overwrite=False):
    """Export the full weighted networks from a single-gene run and return the output path.

    Supply the stage-02 priors AnnData or its H5AD path, and the matching stage-03
    checkpoint path or a bundle loaded with that AnnData. The HDF5 dataset
    `genes` gives both axes in graph-gene order. `func` is symmetric signed
    cosine and `resp[i, j]` is absolute cosine from intervention i to target j.
    Self-pairs are NaN. Existing files require overwrite=True.
    """
    import anndata as ad

    from .io import file_hash
    from .tl import load_model

    destination = Path(path).resolve()
    for source in (adata, getattr(adata, "filename", None), checkpoint):
        if (
            isinstance(source, (str, PathLike))
            and Path(source).resolve() == destination
        ):
            raise ValueError(
                "The network output must be separate from the model inputs"
            )
    with ExitStack() as stack:
        if isinstance(adata, (str, PathLike)):
            adata = ad.read_h5ad(adata, backed="r")
            stack.callback(adata.file.close)
        checkpoint_sha256 = None
        if isinstance(checkpoint, (str, PathLike)):
            checkpoint_sha256 = file_hash(checkpoint)
            bundle, _ = load_model(adata, checkpoint, device=device)
        else:
            bundle = checkpoint
        vectors = extract_readouts(adata, bundle)
    return vectors.export_func_resp(
        path, overwrite=overwrite, checkpoint_sha256=checkpoint_sha256
    )


def _neighbor_graph(left, right, k, *, absolute=False):
    """Positive, symmetric weighted union; input rows are already unit vectors."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    n = len(left)
    if n < 2 or left.shape != right.shape or left.ndim != 2:
        raise ValueError("Expected two aligned matrices with at least two gene rows")
    k = min(k, n - 1)
    rows, cols, weights = [], [], []
    for start in range(0, n, 256):
        scores = left[start : start + 256] @ right.T
        if absolute:
            np.abs(scores, out=scores)
        local = np.arange(len(scores))
        scores[local, start + local] = -np.inf
        neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        values = scores[local[:, None], neighbors]
        row, slot = np.nonzero(values > 0)
        rows.append(row + start)
        cols.append(neighbors[row, slot])
        weights.append(values[row, slot])
    graph = sparse.csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return graph.maximum(graph.T).tocsr()


def positive_knn_graph(unit_vectors, k):
    """Return the weighted positive-cosine kNN union used for Leiden clustering."""
    vectors = np.asarray(unit_vectors, dtype=np.float32)
    return _neighbor_graph(vectors, vectors, k)


def build_transfer_graphs(vectors, target_genes, topk=20):
    """Build binary func/resp CSR priors in target order and return the overlap size.

    Select neighbors among shared genes, exclude self and rank ties by symbol.
    Functional scores use signed cosine; response neighbors use its magnitude.
    """
    source, functional, perturbation, readout = vectors
    source = _gene_names(source)
    target = _gene_names(target_genes)
    common, si, ti = np.intersect1d(
        source, target, assume_unique=True, return_indices=True
    )
    if len(common) < 2:
        raise ValueError("Insufficient source–target gene overlap")
    graphs = {}
    for name, left, right in (
        ("func", functional, functional),
        ("resp", perturbation, readout),
    ):
        graph = _neighbor_graph(
            left[si], right[si], topk, absolute=name == "resp"
        ).tocoo()
        if not graph.nnz:
            raise ValueError(f"No positive {name} edges")
        graphs[name] = sparse.csr_matrix(
            (np.ones(graph.nnz, dtype=np.float32), (ti[graph.row], ti[graph.col])),
            shape=(len(target), len(target)),
        )
    return graphs, len(common)
