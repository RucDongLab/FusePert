"""Batch-wise model evaluation shared by single and combinatorial APIs."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from .config import save_json


@torch.inference_mode()
def _evaluate_model(
    adata, bundle, loader, reference, output_dir=None, *, method="FusePert", evaluation
):
    """Shared complete-cohort inference and scoring without a cell prediction artifact."""
    ev = evaluation
    out = Path(output_dir) if output_dir is not None else None
    if loader.drop_last or getattr(loader.collate_fn, "adata", None) is not adata:
        raise ValueError(
            "evaluation requires a complete FusePert loader for this AnnData"
        )
    if loader.collate_fn.expression is not adata.X:
        raise ValueError("evaluation loader must use canonical normalized X")
    loader.collate_fn.set_epoch(0)
    with ev._open(reference) as ref:
        ev.validate_reference(adata, ref)
        positions = bundle.readout_positions.cpu().numpy()
        if not adata.var_names[positions].equals(ref.var_names):
            raise ValueError("readout order differs from reference")
        source_rows = np.asarray(loader.dataset.indices)
        if len(np.unique(source_rows)) != len(source_rows) or set(
            adata.obs_names[source_rows]
        ) != set(ref.obs_names):
            raise ValueError("test cohort must exactly match reference cells")
        group_key = "sample_id" if "context" in ref.obs else "perturbation"
        labels = ref.obs[group_key].to_numpy(str)
        names = np.unique(labels)
        codes = pd.Index(names).get_indexer(labels)
        counts = np.bincount(codes, minlength=len(names))
        sums = np.zeros((len(names), ref.n_vars), np.float64)
        truth_sum, control_sum = np.zeros_like(sums), np.zeros_like(sums)
        seen = np.zeros(ref.n_obs, bool)
        source_to_ref = ref.obs_names.get_indexer(adata.obs_names)
        batch_codes = pd.Index(np.asarray(ref.uns["batch_names"], str)).get_indexer(
            ref.obs["batch"].astype(str)
        )
        if (batch_codes < 0).any():
            raise ValueError("unknown batch in reference")
        means = np.asarray(ref.uns["batch_control_mean"], np.float32)
        bundle.model.eval()
        encodings = bundle.encode_genes()
        for batch in loader:
            rows = source_to_ref[batch["obs_index"].numpy()]
            if (
                (rows < 0).any()
                or len(np.unique(rows)) != len(rows)
                or seen[rows].any()
            ):
                raise ValueError("unknown or repeated test cells")
            local = {k: v.to(bundle.device) for k, v in batch.items()}
            prediction = bundle.model(
                local["control_expression"],
                local["perturbation_index"],
                local["perturbation_mask"],
                local["library_size"],
                bundle.output_positions,
                local["perturbation_output_index"],
                cell_input_indices=bundle.evaluation_output_indices,
                gene_encodings=encodings,
            )["predicted_expression"]
            values = (
                prediction.index_select(1, bundle.evaluation_output_indices)
                .float()
                .cpu()
                .numpy()
            )
            if not np.isfinite(values).all():
                raise FloatingPointError("nonfinite test prediction")
            np.add.at(sums, codes[rows], values)
            np.add.at(truth_sum, codes[rows], ev._rows(ref.X, rows))
            np.add.at(control_sum, codes[rows], means[batch_codes[rows]])
            seen[rows] = True
        if not seen.all():
            raise ValueError("missing test cells")
        matrices = [
            (x / counts[:, None]).astype(np.float32)
            for x in (sums, truth_sum, control_sum)
        ]
        metrics, per = ev._score(*matrices, names, counts, ref)
        table = pd.DataFrame([{"method": method, **metrics}])
        per.insert(0, "method", method)
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            table.to_csv(out / "metrics.csv", index=False)
            per.to_csv(out / "per_perturbation.csv", index=False)
            if "context" in per:
                context_records = []
                for context in sorted(per.context.unique()):
                    mask = per.context.to_numpy(str) == context
                    local_metrics, _ = ev._score(
                        *(x[mask] for x in matrices), names[mask], counts[mask], ref
                    )
                    context_records.append(
                        {"method": method, "context": context, **local_metrics}
                    )
                pd.DataFrame(context_records).to_csv(
                    out / "per_context_metrics.csv", index=False
                )
            pd.DataFrame(
                [
                    dict(
                        method=method,
                        expected_cells=ref.n_obs,
                        available_cells=int(seen.sum()),
                        missing_cells=0,
                        common_cells=int(seen.sum()),
                        expected_perturbations=ref.obs.perturbation.nunique(),
                    )
                ]
            ).to_csv(out / "coverage.csv", index=False)
            save_json(
                {
                    "reference_id": ref.uns["evaluation"]["reference_id"],
                    "scorer": ev.__name__ + "._score",
                    "cohort": "all canonical test cells; fail on missing/nonfinite predictions",
                    "cell_ids_sha256": hashlib.sha256(
                        json.dumps(ref.obs_names.tolist()).encode()
                    ).hexdigest(),
                    "control_pairing_epoch": 0,
                    "prediction_matrices_saved": False,
                },
                out / "evaluation_config.json",
            )
    return table, per
