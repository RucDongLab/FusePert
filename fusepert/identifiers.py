"""HGNC gene identity matching for feature and graph resources."""

from pathlib import Path

import numpy as np
import pandas as pd


QARS_HGNC_ID = "HGNC:9751"


def clean_symbol(value):
    return "" if pd.isna(value) else str(value).strip().upper()


class HGNCResolver:
    """Approved > previous > alias identity; ambiguous identities never guessed."""

    def __init__(self, table):
        table = table.fillna("").copy()
        if not {"symbol", "hgnc_id"}.issubset(table):
            raise ValueError("HGNC requires symbol and hgnc_id")
        if "status" in table:
            table = table.loc[table.status.eq("Approved")]
        self.records, self.indexes = {}, [{}, {}, {}]
        for record in table.to_dict("records"):
            identity = str(record["hgnc_id"])
            if not identity:
                continue
            if identity in self.records:
                raise ValueError(f"Duplicate approved HGNC identity: {identity}")
            tokens = []
            for field in ("symbol", "prev_symbol", "alias_symbol"):
                tokens.append(
                    {clean_symbol(x) for x in str(record.get(field, "")).split("|")}
                    - {""}
                )
            self.records[identity] = dict(
                symbol=clean_symbol(record["symbol"]), tiers=tokens
            )
            for index, values in zip(self.indexes, tokens):
                for token in values:
                    index.setdefault(token, set()).add(identity)
        qars = self.indexes[0].get("QARS1", set())
        if qars and qars != {QARS_HGNC_ID}:
            raise ValueError("QARS1 must have HGNC:9751; check the HGNC resource")

    def identity(self, name):
        name = clean_symbol(name)
        if name in {"QARS", "QARS1"}:
            return QARS_HGNC_ID, "fixed_QARS1_HGNC_ID"
        # Explicit identity retained from the previously audited baseline adapter.
        if name == "AC118549.1":
            name = "ZZZ3"
        for index, method in zip(self.indexes, ("approved", "previous", "alias")):
            owners = index.get(name, set())
            if owners:
                return (
                    (next(iter(owners)), method)
                    if len(owners) == 1
                    else ("", "ambiguous_hgnc_identity")
                )
        return "", "unknown_hgnc_identity"

    def lookup(self, name, vocabulary):
        """Return one resource name of this identity, with exact names preferred."""
        vocabulary = set(vocabulary)
        query = clean_symbol(name)
        identity, identity_method = self.identity(query)
        if query in vocabulary:
            return query, "exact", identity
        if not identity:
            return "", identity_method, ""
        record = self.records.get(identity)
        if record is None:
            return "", "identity_absent_from_hgnc", identity
        for tier, method in zip(
            record["tiers"], ("approved_symbol", "previous_symbol", "alias_symbol")
        ):
            candidates = sorted(
                token
                for token in tier & vocabulary
                if self.identity(token)[0] == identity
            )
            if candidates:
                if len(candidates) > 1:
                    return "", "ambiguous_resource_names", identity
                return (
                    candidates[0],
                    ("fixed_QARS1_HGNC_ID" if query in {"QARS", "QARS1"} else method),
                    identity,
                )
        return "", "no_resource_entry", identity


class PerturbationResourceMatcher:
    """Supplement only actual perturbation nodes; preserve the canonical gene axis."""

    def __init__(self, adata, hgnc_file, output_dir, *, verbose=True):
        self.adata = adata
        self.verbose = verbose
        self.resolver = HGNCResolver(pd.read_csv(hgnc_file, sep="\t", dtype=str))
        obs = adata.obs.loc[adata.obs.fusepert_is_perturbed.to_numpy(bool)]
        self.splits = {
            str(g): "|".join(sorted(set(part.fusepert_split.astype(str))))
            for g, part in obs.groupby("fusepert_perturbation", observed=True)
        }
        self.targets = sorted(self.splits)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports = {}

    def supplement(self, symbols, initial_pairs, resource):
        """Pairs are (source row, canonical node, method); source rows may repeat.

        Repeated rows intentionally support existing QARS/QARS1 graph nodes.
        A new alias cannot steal a source assigned to a different HGNC identity.
        """
        names = [clean_symbol(x) for x in symbols]
        rows_by_name = {}
        for i, name in enumerate(names):
            rows_by_name.setdefault(name, []).append(i)
        pairs = list(initial_pairs)
        nodes = set(self.adata.var_names.astype(str))
        covered = {node for _, node, _ in pairs}
        failures = {}
        for target in self.targets:
            if target in covered or target not in nodes:
                continue
            source, method, identity = self.resolver.lookup(target, rows_by_name)
            if not source:
                failures[target] = method
                continue
            selected = rows_by_name[source]
            conflicts = {
                node
                for i, node, _ in pairs
                if i in selected
                and node != target
                and (not identity or self.resolver.identity(node)[0] != identity)
            }
            if conflicts:
                failures[target] = "source_assigned_to_other_gene"
                continue
            pairs.extend((i, target, method) for i in selected)
            covered.add(target)
        return pairs, failures

    def record(self, symbols, pairs, failures, resource):
        records = []
        for target in self.targets:
            chosen = [(i, method) for i, node, method in pairs if node == target]
            identity, _ = self.resolver.identity(target)
            if chosen:
                for i, method in chosen:
                    records.append(
                        dict(
                            gene_name=target,
                            split=self.splits[target],
                            resource=resource,
                            source_identifier=str(symbols[i]),
                            identifier_type="gene_symbol",
                            hgnc_id=identity,
                            match_method=method,
                            status="matched",
                        )
                    )
            else:
                records.append(
                    dict(
                        gene_name=target,
                        split=self.splits[target],
                        resource=resource,
                        source_identifier="",
                        identifier_type="gene_symbol",
                        hgnc_id=identity,
                        match_method=failures.get(target, "no_resource_entry"),
                        status="unmatched",
                    )
                )
        columns = [
            "gene_name",
            "split",
            "resource",
            "source_identifier",
            "identifier_type",
            "hgnc_id",
            "match_method",
            "status",
        ]
        self.reports[resource] = pd.DataFrame(
            records, columns=columns
        ).drop_duplicates()
        all_rows = pd.concat(list(self.reports.values()), ignore_index=True)
        changed = all_rows.loc[
            all_rows.status.eq("matched")
            & all_rows.gene_name.ne(all_rows.source_identifier)
        ].copy()
        changed.to_csv(
            self.output_dir / "perturbation_identifier_remapping.csv", index=False
        )
        all_rows.to_csv(
            self.output_dir / "perturbation_resource_coverage.csv", index=False
        )
        if self.verbose:
            print(
                f"{resource}: perturbation names changed={changed.resource.eq(resource).sum()}, "
                f"unmatched={(self.reports[resource].status == 'unmatched').sum()}"
            )
        return changed

    def map_table(self, table, gene_column, audit, resource, *, deduplicate):
        source = table.reset_index(drop=True)
        pairs = [
            (i, str(row.adata_var_name), str(row.match_method))
            for i, row in enumerate(audit.itertuples(index=False))
            if row.status == "matched"
        ]
        pairs, failures = self.supplement(source[gene_column].tolist(), pairs, resource)
        if deduplicate:
            seen = set()
            pairs = [p for p in pairs if not (p[1] in seen or seen.add(p[1]))]
        self.record(source[gene_column].tolist(), pairs, failures, resource)
        result = source.iloc[[i for i, _, _ in pairs]].copy()
        result[gene_column] = [node for _, node, _ in pairs]
        return result.reset_index(drop=True)

    def profile_pairs(self, symbols, profiles, resource):
        """Preserve the JUMP approved-symbol matching, then rescue target aliases."""
        names = [clean_symbol(x) for x in symbols]
        metadata = self.adata.var.fusepert_hgnc_symbol.fillna("").map(clean_symbol)
        pairs = [
            (i, str(node), "hgnc_symbol")
            for i, name in enumerate(names)
            for node in metadata.index[metadata.eq(name)]
            if name
        ]
        pairs, failures = self.supplement(names, pairs, resource)
        self.record(names, pairs, failures, resource)
        return ([profiles[i] for i, _, _ in pairs], [node for _, node, _ in pairs])


def filter_baseline_embedding_targets(
    common, split_payload, frame, hgnc, output_dir, *, method
):
    """Filter a method copy, keeping shared common data and reference untouched."""
    resolver = HGNCResolver(hgnc)
    values = frame.to_numpy(dtype=np.float32)
    valid = np.isfinite(values).all(axis=1) & np.any(values != 0, axis=1)
    vocabulary = set(frame.index[valid])
    targets = sorted(
        set(common.obs.loc[~common.obs.control.astype(bool), "target"].astype(str))
    )
    mapping, records = {}, []
    for target in targets:
        source, status, identity = resolver.lookup(target, vocabulary)
        if not source:
            raw_source, _, _ = resolver.lookup(target, set(frame.index))
            if raw_source:
                status = "invalid_embedding"
        else:
            mapping[target] = source
        records.append(
            dict(
                experimental_target=target,
                embedding_symbol=source,
                mapping_method=status,
                hgnc_id=identity,
                retained=bool(source),
            )
        )
    audit = pd.DataFrame(
        records,
        columns=[
            "experimental_target",
            "embedding_symbol",
            "mapping_method",
            "hgnc_id",
            "retained",
        ],
    )
    keep = common.obs.control.astype(bool) | common.obs.target.astype(str).isin(mapping)
    dropped = common.obs.loc[~keep].copy()
    dropped["reason"] = dropped.target.astype(str).map(
        audit.set_index("experimental_target").mapping_method
    )
    columns = ["split", "target", "batch"]
    if "fusepert_context" in dropped:
        columns.append("fusepert_context")
    missing = (
        dropped.groupby(columns + ["reason"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    filtered_split = {
        split: [
            c for c in conditions if c == "ctrl" or c.removesuffix("+ctrl") in mapping
        ]
        for split, conditions in split_payload.items()
    }
    summary = pd.DataFrame(
        [
            dict(
                split=s,
                input_targets=len(set(split_payload[s]) - {"ctrl"}),
                retained_targets=len(set(filtered_split[s]) - {"ctrl"}),
                removed_cells=int(dropped.split.astype(str).eq(s).sum()),
            )
            for s in ("train", "val", "test")
        ]
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out / "embedding_symbol_mapping.csv", index=False)
    audit.loc[~audit.retained].to_csv(
        out / "embedding_missing_targets.csv", index=False
    )
    missing.to_csv(out / "embedding_filtered_cells.csv", index=False)
    summary.to_csv(out / "embedding_split_coverage.csv", index=False)
    audit.loc[
        audit.retained & audit.experimental_target.ne(audit.embedding_symbol)
    ].to_csv(out / "perturbation_identifier_remapping.csv", index=False)
    print(
        f"{method}: retained {len(mapping)}/{len(targets)} targets; removed {len(dropped)} cells"
    )
    print(summary.to_string(index=False))
    if len(missing):
        print(missing.to_string(index=False))
    # An empty training or validation cohort cannot produce a trained checkpoint.
    empty = summary.loc[summary.retained_targets.eq(0), "split"].tolist()
    if empty:
        raise ValueError(
            f"{method}: no supported targets in {empty}; coverage reports saved; cannot run this experiment"
        )
    result = common[keep.to_numpy()].copy()
    for column in result.obs:
        if isinstance(result.obs[column].dtype, pd.CategoricalDtype):
            result.obs[column] = result.obs[column].cat.remove_unused_categories()
    # This is a method input, not the immutable common dataset.
    contract = result.uns.pop("baseline_contract", {})
    result.uns["embedding_filter"] = dict(
        method=method, source_common_id=str(contract.get("common_id", ""))
    )
    return result, filtered_split, mapping, audit


def annotate_hgnc(adata, hgnc_file):
    """Annotate HGNC identities while retaining the existing gene axis.

    This is the published TxPert-data annotation policy, including unique
    historical names, QARS/QARS1, and AnnData make-unique suffixes.
    """
    import re
    from .preprocessing.common import clean_gene_symbol as clean_symbol

    hgnc = pd.read_csv(hgnc_file, sep="\t", dtype="string", low_memory=False)
    hgnc["symbol"] = hgnc["symbol"].map(clean_symbol)
    hgnc["hgnc_id"] = hgnc["hgnc_id"].fillna("").astype(str)

    approved = {
        symbol: (symbol, hgnc_id)
        for symbol, hgnc_id in zip(hgnc["symbol"], hgnc["hgnc_id"])
    }

    def candidate_index(column):
        index = {}
        if column not in hgnc:
            return index
        for symbol, hgnc_id, values in hgnc[["symbol", "hgnc_id", column]].itertuples(
            index=False
        ):
            if pd.isna(values):
                continue
            for value in str(values).split("|"):
                key = clean_symbol(value)
                if key:
                    index.setdefault(key, set()).add((symbol, hgnc_id))
        return index

    previous = candidate_index("prev_symbol")
    aliases = candidate_index("alias_symbol")
    manual = {"QARS": approved["QARS1"]} if "QARS1" in approved else {}

    def resolve_hgnc(symbol):
        query = clean_symbol(symbol)
        if query in manual:
            resolved = manual[query]
            method = "manual_override"
        elif query in approved:
            resolved = approved[query]
            method = "approved"
        else:
            candidates = previous.get(query, set()) or aliases.get(query, set())
            if len(candidates) == 1:
                resolved = next(iter(candidates))
                method = "previous_or_alias"
            else:
                base = re.sub(r"-\d+$", "", query)
                resolved = approved.get(base, ("", ""))
                method = "make_unique_suffix" if resolved[0] else "unresolved"
        return (*resolved, method)

    resolved = pd.DataFrame(
        [resolve_hgnc(symbol) for symbol in adata.var_names],
        index=adata.var_names,
        columns=[
            "fusepert_hgnc_symbol",
            "fusepert_hgnc_id",
            "fusepert_hgnc_match_type",
        ],
    )
    for column in resolved:
        adata.var[column] = resolved[column].to_numpy()

    record_by_id = hgnc.set_index("hgnc_id")
    for source, destination in {
        "prev_symbol": "fusepert_hgnc_previous_symbols",
        "alias_symbol": "fusepert_hgnc_alias_symbols",
        "ensembl_gene_id": "fusepert_ensembl_gene_id",
    }.items():
        lookup = (
            record_by_id[source]
            if source in record_by_id
            else pd.Series(dtype="string")
        )
        adata.var[destination] = (
            adata.var["fusepert_hgnc_id"].map(lookup).fillna("").astype(str)
        )
