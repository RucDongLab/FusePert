"""Portable learned priors and target-model runs for the single-perturbation workflow."""

import io
import json
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy import sparse

from .networks import _gene_names
from .training.runs import DEFAULT_GRAPH_KEYS

BASE = DEFAULT_GRAPH_KEYS
SETTINGS = {"resp": ("resp",), "func": ("func",), "func_resp": ("func", "resp")}
_FILES = ("genes.txt", "manifest.json", "func.npz", "resp.npz")


def _check_matrix(value, n, name):
    graph = sparse.csr_matrix(value, copy=True)
    graph.sum_duplicates()
    graph.eliminate_zeros()
    if (
        graph.shape != (n, n)
        or not graph.nnz
        or not np.all(graph.data == 1)
        or graph.diagonal().any()
        or (graph != graph.T).nnz
    ):
        raise ValueError(
            f"{name}: expected a nonempty symmetric binary graph without self loops"
        )
    return graph.astype(np.float32)


def save_priors(
    path,
    graphs,
    target_genes,
    *,
    source,
    target,
    topk,
    shared_genes,
    source_checkpoint_sha256,
    target_split_sha256=None,
):
    """Write a portable ZIP in the format used by the six-direction transfer experiments."""
    path = Path(path)
    genes = _gene_names(target_genes)
    if type(topk) is not int or topk < 1 or not 2 <= shared_genes <= len(genes):
        raise ValueError("Expected positive topk and a valid shared-gene count")
    validated = {k: _check_matrix(graphs[k], len(genes), k) for k in ("func", "resp")}
    manifest = {
        "inputs": {
            "source": source,
            "target": target,
            "topk": int(topk),
            "source_checkpoint_sha256": source_checkpoint_sha256,
        },
        "target_genes": len(genes),
        "shared_genes": int(shared_genes),
        "edges": {key: graph.nnz // 2 for key, graph in validated.items()},
    }
    if target_split_sha256 is not None:
        manifest["inputs"]["target_split_sha256"] = target_split_sha256
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            z.writestr("genes.txt", "\n".join(genes) + "\n")
            z.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
            for key, graph in validated.items():
                buf = io.BytesIO()
                sparse.save_npz(buf, graph)
                z.writestr(f"{key}.npz", buf.getvalue())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_priors(path, target_genes, *, source, target, topk=20):
    """Read a downloaded ZIP or original run directory without the source workspace.

    Graphs must use the exact target gene order, direction of transfer and k.
    The launch-host absolute paths recorded by the original runner are informational.
    """
    path = Path(path)
    expected = _gene_names(target_genes)
    with ExitStack() as stack:
        if path.is_dir():

            def read(name):
                return (path / name).read_bytes()
        else:
            z = stack.enter_context(ZipFile(path))
            files = [
                n for n in z.namelist() if "__MACOSX" not in PurePosixPath(n).parts
            ]
            parents = [
                PurePosixPath(n).parent
                for n in files
                if PurePosixPath(n).name == "genes.txt"
            ]
            roots = [
                p for p in parents if all(files.count(str(p / f)) == 1 for f in _FILES)
            ]
            if len(roots) != 1:
                raise ValueError(
                    "Expected one folder with genes.txt, manifest.json, func.npz and resp.npz"
                )

            def read(name):
                return z.read(str(roots[0] / name))

        names = read("genes.txt").decode("utf-8").splitlines()
        if names != expected.tolist():
            raise ValueError("Saved transfer graph gene order differs from target")
        manifest = json.loads(read("manifest.json"))
        inputs = manifest["inputs"]
        if (inputs["source"], inputs["target"], inputs["topk"]) != (
            source,
            target,
            topk,
        ):
            raise ValueError(
                "Saved transfer source, target or topk differs from the requested configuration"
            )
        if manifest["target_genes"] != len(names):
            raise ValueError("Transfer manifest has the wrong target gene count")
        graphs = {}
        for key in ("func", "resp"):
            graph = _check_matrix(
                sparse.load_npz(io.BytesIO(read(f"{key}.npz"))), len(names), key
            )
            if graph.nnz // 2 != manifest["edges"][key]:
                raise ValueError(f"{key}: transfer manifest has the wrong edge count")
            graphs[key] = graph
    return graphs, manifest


def _record(path, data):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def train_setting(
    adata,
    baseline_files,
    folder,
    setting,
    device,
    baseline_config,
    feature_key,
    *,
    seed=None,
):
    """Fit or resume a target setting and return the evaluated attempt directory.

    Supply the target reference, metrics and per-perturbation file paths under
    the keys reference, metrics and per. Each input bundle, seed and setting
    should have its own folder. Existing attempts use the original runner layout.
    """
    from filelock import FileLock

    if setting not in SETTINGS:
        raise ValueError(f"Unknown transfer setting: {setting!r}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".setting.lock")):
        return _train_or_evaluate(
            adata,
            baseline_files,
            folder,
            setting,
            device,
            baseline_config,
            feature_key,
            seed,
        )


def _train_or_evaluate(
    adata, baseline_files, folder, setting, device, baseline_config, feature_key, seed
):
    import fusepert as fp
    from fusepert.utils import seed_all

    done = folder / "done.json"
    if seed is None:
        seed = baseline_config["training"]["seed"]
    keys = (*BASE, *("transfer_" + name for name in SETTINGS[setting]))
    if done.exists():
        marker = json.loads(done.read_text())
        if marker["seed"] != seed or tuple(marker["graph_keys"]) != keys:
            raise ValueError(
                f"Completed run in {folder} uses a different seed or graph setting"
            )
        completed = folder / marker["attempt"]
        if all(
            (completed / name).is_file()
            for name in (
                "checkpoints/best.pt",
                "metrics/test/metrics.csv",
                "metrics/test/per_perturbation.csv",
            )
        ):
            return completed
    training = fp.TrainingConfig.from_dict(
        dict(
            baseline_config["training"],
            seed=seed,
            device=device,
            use_amp=bool(
                baseline_config["training"]["use_amp"] and device.startswith("cuda")
            ),
        )
    )
    loss = fp.LossConfig.from_dict(baseline_config["loss"])
    model = fp.ModelConfig.from_dict(
        dict(baseline_config["model"], num_graph_views=len(keys))
    )
    seed_all(training.seed)
    loaders = fp.tl.make_dataloaders(
        adata,
        training,
        control_input_mode=baseline_config["data"]["control_input_mode"],
    )
    attempts = sorted(
        (p for p in folder.glob("attempt-*") if p.name[8:].isdigit()),
        key=lambda p: int(p.name[8:]),
    )
    ready = [
        p
        for p in attempts
        if (p / "training_summary.json").is_file()
        and (p / "checkpoints/best.pt").is_file()
    ]
    if ready:
        run = ready[-1]
    else:
        number = int(attempts[-1].name[8:]) + 1 if attempts else 1
        run = folder / f"attempt-{number:03d}"
        bundle = fp.tl.setup_model(
            adata, graph_keys=keys, config=model, device=device, feature_key=feature_key
        )
        fp.tl.train(
            adata,
            bundle,
            loaders,
            training_config=training,
            loss_config=loss,
            run_dir=run,
        )
        del bundle
    best, _ = fp.tl.load_model(adata, run / "checkpoints/best.pt", device=device)
    fp.evaluation.evaluate_model(
        adata, best, loaders.test, baseline_files["reference"], run / "metrics/test"
    )
    # Compare like-for-like perturbation cohorts before marking the run completed.
    import pandas as pd

    def counts(path):
        table = pd.read_csv(path).set_index("perturbation", verify_integrity=True)
        return table["n_cells"].sort_index()

    pd.testing.assert_series_equal(
        counts(baseline_files["per"]), counts(run / "metrics/test/per_perturbation.csv")
    )
    baseline_eval = baseline_files["metrics"].with_name("evaluation_config.json")
    if baseline_eval.is_file():
        old = json.loads(baseline_eval.read_text())
        current = json.loads((run / "metrics/test/evaluation_config.json").read_text())
        for key in ("reference_id", "cell_ids_sha256"):
            if key in old and old[key] != current[key]:
                raise ValueError(f"Baseline evaluation differs for {key}")
    _record(done, {"attempt": run.name, "graph_keys": keys, "seed": training.seed})
    return run
