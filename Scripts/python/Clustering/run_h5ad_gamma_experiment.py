"""Run gamma-connectivity experiments on sparse or dense count H5AD inputs.

The script reproduces the exploratory preprocessing from the counts layer:
total-count normalization to 10,000, log1p, and 50-component PCA. It then
writes exact-within-pool edge events, graph summaries, Leiden scores,
population edge flows, conductance, and a sampled candidate-pool validation.
"""

import argparse
import gc
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "schubness_numba"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "schubness_mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "schubness_cache"))

import anndata
import igraph
import leidenalg
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.metrics import pairwise_distances

from gamma_connectivity import (
    build_candidate_pool,
    enumerate_graph_events,
    annotate_graph_events,
    graph_summary,
    neighbors_at_gamma,
    population_conductance_table,
    population_edge_table,
)
from gamma_metadata import (
    load_analysis_group, load_pca_cache, preprocessing_signature, save_metadata,
    read_cell_metadata, select_cells,
)


DEFAULT_GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def dataset_name(path):
    name = Path(path).name
    prefix = "sce_filteredHVG10_"
    suffix = "_gpu.h5ad"
    if name.startswith(prefix) and name.endswith(suffix):
        return name[len(prefix):-len(suffix)]
    return Path(path).stem


def prepare_pca(path, n_comps=50, seed=0, label_key="phenoid",
                counts_layer="counts", filters=(), drop_unlabeled=False,
                max_cells=None, return_metadata=False, exclude_labels=()):
    if n_comps < 1:
        raise ValueError("n_comps must be positive")
    counts, metadata, labels = load_analysis_group(
        path, label_key, counts_layer, filters, drop_unlabeled, max_cells, seed,
        exclude_labels,
    )
    obs_names = metadata.obs_names.to_numpy(dtype=str)
    adata = anndata.AnnData(X=counts, obs=metadata.obs.copy())
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    components = min(int(n_comps), adata.n_obs - 1, adata.n_vars - 1)
    sc.pp.pca(
        adata,
        n_comps=components,
        random_state=seed,
        svd_solver="arpack",
    )
    X_pca = np.asarray(adata.obsm["X_pca"], dtype=np.float32)
    if not np.all(np.isfinite(X_pca)):
        raise ValueError("PCA produced non-finite coordinates")
    result = (X_pca, labels, obs_names)
    return result + (metadata,) if return_metadata else result


def undirected_edges(neighbours):
    edges = set()
    for source, targets in enumerate(neighbours):
        for target in targets:
            target = int(target)
            edges.add((min(source, target), max(source, target)))
    return sorted(edges)


def leiden_scores(neighbours, labels, gamma, seeds, resolution=1.0):
    graph = igraph.Graph(
        n=neighbours.shape[0], edges=undirected_edges(neighbours), directed=False
    )
    rows = []
    for seed in seeds:
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=resolution,
            seed=int(seed),
        )
        membership = np.asarray(partition.membership)
        rows.append(
            {
                "gamma": float(gamma),
                "seed": int(seed),
                "ari": adjusted_rand_score(labels, membership),
                "ami": adjusted_mutual_info_score(
                    labels, membership, average_method="arithmetic"
                ),
                "n_clusters": len(np.unique(membership)),
            }
        )
    return rows


def validate_candidate_pool(
    X,
    candidate_indices,
    candidate_distances,
    local_scales,
    k,
    gammas,
    sample_size=200,
    exhaustive_threshold=600,
    seed=0,
    labels=None,
):
    rng = np.random.RandomState(seed)
    if labels is not None:
        labels = np.asarray(labels, dtype=str)
        if labels.shape != (len(X),):
            raise ValueError("Require one population label per PCA row")
    if X.shape[0] <= exhaustive_threshold:
        sample = np.arange(X.shape[0])
        query_scope = "all"
    else:
        sample = np.sort(
            rng.choice(X.shape[0], size=min(sample_size, X.shape[0]), replace=False)
        )
        query_scope = "sample"
        uniform_sample = sample.copy()
        if labels is not None:
            missing = set(np.unique(labels)) - set(labels[sample])
            sample = np.sort(np.concatenate([sample, np.array([
                rng.choice(np.flatnonzero(labels == label)) for label in sorted(missing)
            ], dtype=int)]))
    full_distances = pairwise_distances(X[sample], X, metric="euclidean")
    overall_mask = np.ones(len(sample), dtype=bool) if query_scope == "all" else np.isin(sample, uniform_sample)
    rows = []
    population_rows = []
    safe_scales = np.maximum(local_scales, 1e-12)
    for gamma in gammas:
        pooled = neighbors_at_gamma(
            candidate_indices,
            candidate_distances,
            local_scales,
            k=k,
            gamma=gamma,
        )
        recalls = []
        exact = []
        for row, query in enumerate(sample):
            scores = np.square(full_distances[row]) / np.power(
                safe_scales[query] * safe_scales, gamma
            )
            scores[query] = np.inf
            # Stable full sort makes ties deterministic by cell index.
            exact_neighbours = np.argsort(scores, kind="mergesort")[:k]
            overlap = len(set(pooled[query]).intersection(exact_neighbours))
            recalls.append(overlap / k)
            exact.append(overlap == k)
        rows.append(
            {
                "gamma": float(gamma),
                "query_scope": query_scope,
                "sampled_queries": int(overall_mask.sum()),
                "mean_neighbor_recall": float(np.mean(np.asarray(recalls)[overall_mask])),
                "exact_set_fraction": float(np.mean(np.asarray(exact)[overall_mask])),
                "minimum_neighbor_recall": float(np.min(np.asarray(recalls)[overall_mask])),
            }
        )
        if labels is not None:
            for label in np.unique(labels):
                mask = labels[sample] == label
                population_rows.append(dict(
                    gamma=float(gamma), label=label, query_scope=query_scope,
                    population_size=int(np.sum(labels == label)),
                    sampled_queries=int(mask.sum()),
                    mean_neighbor_recall=float(np.mean(np.asarray(recalls)[mask])),
                    exact_set_fraction=float(np.mean(np.asarray(exact)[mask])),
                    minimum_neighbor_recall=float(np.min(np.asarray(recalls)[mask])),
                ))
    result = pd.DataFrame(rows)
    return result if labels is None else (result, pd.DataFrame(population_rows))


def _event_summary_row(table):
    if len(table) == 0:
        return {
            "event_batches": 0,
            "swap_count": 0,
            "delta_same_label": 0,
            "improving_event_fraction": float("nan"),
            "worsening_event_fraction": float("nan"),
            "neutral_event_fraction": float("nan"),
            "removed_hub_event_fraction": float("nan"),
            "added_hub_event_fraction": float("nan"),
            "effective_undirected_removed": 0,
            "effective_undirected_added": 0,
            "median_gamma": float("nan"),
        }
    delta = table["delta_same_label"]
    return {
        "event_batches": len(table),
        "swap_count": int(table["n_swaps"].sum()),
        "delta_same_label": int(delta.sum()),
        "improving_event_fraction": float(np.mean(delta > 0)),
        "worsening_event_fraction": float(np.mean(delta < 0)),
        "neutral_event_fraction": float(np.mean(delta == 0)),
        "removed_hub_event_fraction": float(table["removed_hub_before"].mean()),
        "added_hub_event_fraction": float(table["added_hub_before"].mean()),
        "effective_undirected_removed": int(
            table["removed_effective_undirected"].sum()
        ),
        "effective_undirected_added": int(
            table["added_effective_undirected"].sum()
        ),
        "median_gamma": float(table["gamma"].median()),
    }


def write_event_summaries(event_table, output):
    dataset = (
        str(event_table["dataset"].iloc[0]) if len(event_table) else output.name
    )
    overall = _event_summary_row(event_table)
    overall["dataset"] = dataset
    pd.DataFrame([overall]).to_csv(output / "event_summary.csv", index=False)
    rows = []
    for label, group in event_table.groupby("source_label", dropna=False):
        row = _event_summary_row(group)
        row.update({"dataset": dataset, "source_label": label})
        rows.append(row)
    pd.DataFrame(rows, columns=list(overall) + ["source_label"]).to_csv(
        output / "event_summary_by_population.csv", index=False
    )


def run_dataset(
    path,
    out_root,
    gammas=DEFAULT_GAMMAS,
    n_comps=50,
    k=15,
    scale_rank=10,
    pool_size=100,
    seeds=(0, 1, 2, 3, 4),
    overwrite=False,
    label_key="phenoid",
    counts_layer="counts",
    filters=(),
    drop_unlabeled=False,
    max_cells=None,
    seed=0,
    analysis_group_name=None,
    exclude_labels=(),
):
    name = analysis_group_name or dataset_name(path)
    if name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("Analysis group name must be a filename-safe name")
    if k < 1 or scale_rank < 1 or pool_size < k:
        raise ValueError("Require k >= 1, scale_rank >= 1, and pool_size >= k")
    if not seeds or not gammas or not np.isfinite(gammas).all() or any(g < 0 or g > 1 for g in gammas):
        raise ValueError("Supply seeds and gamma checkpoints in [0, 1]")
    selection = {"exclude_labels": list(exclude_labels)} if exclude_labels else {}
    signature, preprocessing = preprocessing_signature(
        path, n_comps=n_comps, seed=seed, label_key=label_key,
        counts_layer=counts_layer, filters=list(filters),
        drop_unlabeled=drop_unlabeled, max_cells=max_cells,
        **selection,
    )
    configuration = dict(schema_version=1, preprocessing_signature=signature,
                         k=int(k), local_scale_rank=int(scale_rank),
                         pool_size=int(pool_size), gammas=list(map(float, gammas)),
                         seeds=list(map(int, seeds)))
    output = Path(out_root) / name
    output.mkdir(parents=True, exist_ok=True)
    completion = output / "complete.json"
    if completion.exists() and not overwrite:
        if json.loads(completion.read_text()).get("configuration") != configuration:
            raise ValueError("Run configuration changed; use --overwrite or a new output directory")
        load_pca_cache(output, signature=signature)
        print("skip {}: complete".format(name), flush=True)
        return
    if completion.exists():
        completion.unlink()

    pca_path = output / "pca_input.npz"
    if pca_path.exists() and not overwrite:
        X_pca, labels, obs_names, _ = load_pca_cache(output, signature=signature)
    else:
        print("{}: preprocessing".format(name), flush=True)
        X_pca, labels, obs_names, cell_metadata = prepare_pca(
            path, n_comps=n_comps, seed=seed, label_key=label_key,
            counts_layer=counts_layer, filters=filters,
            drop_unlabeled=drop_unlabeled, max_cells=max_cells, return_metadata=True,
            exclude_labels=exclude_labels,
        )
        save_metadata(cell_metadata, output / "cell_metadata.h5ad", path, preprocessing)
        temporary = pca_path.with_suffix(".writing.npz")
        np.savez_compressed(temporary, X_pca=X_pca, labels=labels, obs_names=obs_names)
        temporary.replace(pca_path)
        (output / "preprocessing.json").write_text(json.dumps(
            {"signature": signature, "configuration": preprocessing}, indent=2
        ) + "\n")
        del cell_metadata
    if max(k, scale_rank) >= len(X_pca):
        raise ValueError("Selected analysis group must contain more cells than k and scale_rank")
    print("{}: {} cells, {} PCs".format(name, *X_pca.shape), flush=True)

    candidates, distances, scales = build_candidate_pool(
        X_pca,
        candidate_pool_size=min(pool_size, X_pca.shape[0] - 1),
        local_scale_rank=scale_rank,
    )
    np.savez_compressed(
        output / "candidate_pool.npz",
        candidate_indices=candidates,
        candidate_distances=distances,
        local_scales=scales,
    )
    initial = neighbors_at_gamma(candidates, distances, scales, k=k, gamma=0.0)
    print("{}: enumerating graph events".format(name), flush=True)
    events = enumerate_graph_events(candidates, distances, scales, k=k)
    event_table = annotate_graph_events(
        events, initial, labels=labels, local_scales=scales, k=k
    )
    event_table.insert(0, "dataset", name)
    event_table.to_csv(output / "edge_events.csv", index=False)
    write_event_summaries(event_table, output)

    summaries = []
    scores = []
    flows = []
    conductance = []
    for gamma in gammas:
        print("{}: gamma={:.2f}".format(name, gamma), flush=True)
        neighbours = neighbors_at_gamma(
            candidates, distances, scales, k=k, gamma=gamma
        )
        summary = graph_summary(neighbours, labels=labels)
        summary.update({"dataset": name, "gamma": float(gamma)})
        summaries.append(summary)
        scores.extend(leiden_scores(neighbours, labels, gamma, seeds))
        flow = population_edge_table(neighbours, labels, gamma=gamma)
        flow.insert(0, "dataset", name)
        flows.append(flow)
        population = population_conductance_table(neighbours, labels, gamma=gamma)
        population.insert(0, "dataset", name)
        conductance.append(population)

    score_table = pd.DataFrame(scores)
    score_table.insert(0, "dataset", name)
    summary_table = pd.DataFrame(summaries)
    means = score_table.groupby("gamma").agg(
        ari_mean=("ari", "mean"),
        ari_sd=("ari", "std"),
        ami_mean=("ami", "mean"),
        ami_sd=("ami", "std"),
        clusters_mean=("n_clusters", "mean"),
    ).reset_index()
    summary_table = summary_table.merge(means, on="gamma", how="left")
    summary_table.to_csv(output / "gamma_summary.csv", index=False)
    score_table.to_csv(output / "leiden_scores.csv", index=False)
    pd.concat(flows, ignore_index=True).to_csv(
        output / "population_edges.csv", index=False
    )
    pd.concat(conductance, ignore_index=True).to_csv(
        output / "population_conductance.csv", index=False
    )
    validation, population_validation = validate_candidate_pool(
        X_pca,
        candidates,
        distances,
        scales,
        k=k,
        gammas=gammas,
        labels=labels,
    )
    validation.insert(0, "dataset", name)
    validation.to_csv(output / "candidate_pool_validation.csv", index=False)
    population_validation.insert(0, "dataset", name)
    population_validation.to_csv(output / "candidate_pool_validation_by_population.csv", index=False)

    metadata = {
        "dataset": name,
        "cells": int(X_pca.shape[0]),
        "pca_components": int(X_pca.shape[1]),
        "k": int(k),
        "local_scale_rank": int(scale_rank),
        "candidate_pool_size": int(candidates.shape[1]),
        "event_batches": len(events),
        "gammas": list(map(float, gammas)),
        "leiden_seeds": list(map(int, seeds)),
        "configuration": configuration,
        "label_key": label_key,
        "source_path": str(Path(path).resolve()),
        "metadata_path": "cell_metadata.h5ad",
    }
    with completion.open("w") as stream:
        json.dump(metadata, stream, indent=2)
    print("{}: complete ({} events)".format(name, len(events)), flush=True)
    del X_pca, labels, obs_names, candidates, distances, scales
    gc.collect()


def aggregate_results(out_root):
    out_root = Path(out_root)
    # Backfill summaries for completed datasets created by earlier versions of
    # this runner without repeating PCA or event enumeration.
    for event_path in sorted(out_root.glob("*/edge_events.csv")):
        output = event_path.parent
        if not (output / "event_summary.csv").exists():
            write_event_summaries(pd.read_csv(event_path), output)
    mappings = {
        "all_candidate_pool_validations_by_population.csv": "candidate_pool_validation_by_population.csv",
        "all_gamma_summaries.csv": "gamma_summary.csv",
        "all_leiden_scores.csv": "leiden_scores.csv",
        "all_candidate_pool_validations.csv": "candidate_pool_validation.csv",
        "all_population_edges.csv": "population_edges.csv",
        "all_population_conductance.csv": "population_conductance.csv",
        "all_event_summaries.csv": "event_summary.csv",
        "all_event_summaries_by_population.csv": "event_summary_by_population.csv",
    }
    for destination, source in mappings.items():
        tables = [pd.read_csv(path) for path in sorted(out_root.glob("*/" + source))]
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(
                out_root / destination, index=False
            )


RUN_DEFAULTS = dict(gammas=DEFAULT_GAMMAS, n_comps=50, k=15, scale_rank=10,
                    pool_size=100, seeds=[0, 1, 2, 3, 4], label_key="phenoid",
                    counts_layer="counts", drop_unlabeled=False, max_cells=None, seed=0)


def configured_runs(config_path, datasets=None, overrides=None, obs_filters=()):
    """Expand manifest datasets into fixed, independently preprocessed groups.

    Input paths are repository-relative, as in config/biological_gamma.json.
    Read only obs while planning; expression data are read once per run.
    """
    config = json.loads(Path(config_path).read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Expected biological gamma config schema_version 1")
    entries = config["datasets"]
    requested = list(entries) if datasets is None else datasets
    unknown = set(requested) - set(entries)
    if unknown:
        raise ValueError("Unknown configured datasets: {}".format(sorted(unknown)))
    if not requested:
        raise ValueError("Select at least one configured dataset")
    root = Path(__file__).resolve().parents[3]
    runs = []
    for name in requested:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
            raise ValueError("Configured dataset names must be filename-safe")
        settings = dict(config.get("defaults", {}), **entries[name])
        if "label" in settings:
            settings["label_key"] = settings["label"]
        options = dict(RUN_DEFAULTS)
        options.update({key: settings[key] for key in options if key in settings})
        options.update(overrides or {})
        filters = ["{}={}".format(key, value)
                   for key, values in settings.get("filters", {}).items()
                   for value in values]
        filters.extend(obs_filters)
        options.update(filters=tuple(filters),
                       exclude_labels=tuple(settings.get("exclude_labels", [])))
        path = root / settings["input"]
        columns = settings.get("analyze_separately_by", [])
        if not columns:
            runs.append((path, dict(options, analysis_group_name=name)))
            continue
        obs = read_cell_metadata(path)
        rows = select_cells(obs, options["label_key"], filters,
                            options["drop_unlabeled"], exclude_labels=options["exclude_labels"])
        selected = obs.iloc[rows]
        for column in columns:
            if column not in selected:
                raise ValueError("Unknown grouping column {!r} in {}".format(column, name))
            if selected[column].isna().any():
                raise ValueError("Missing grouping values for {!r} in {}".format(column, name))
        groups = selected[columns].astype(str).drop_duplicates()
        groups = groups.sort_values(columns)
        for values in groups.itertuples(index=False, name=None):
            identity = json.dumps(list(zip(columns, values)), ensure_ascii=True)
            digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(values))[:80]
            group_filters = [item for item in filters if item.split("=", 1)[0] not in columns]
            group_filters.extend("{}={}".format(key, value) for key, value in zip(columns, values))
            runs.append((path, dict(options, filters=tuple(group_filters),
                                   analysis_group_name="{}__{}_{}".format(name, slug, digest))))
    names = [options["analysis_group_name"] for _, options in runs]
    if len(names) != len(set(names)):
        raise ValueError("Configured analysis group names must be unique")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--input", type=Path, nargs="+", help="Explicit H5AD file(s)")
    parser.add_argument("--config", type=Path, help="Biological gamma JSON; --datasets selects config keys")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/gamma_connectivity")
    )
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--gammas", type=float, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--n-comps", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--k", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--scale-rank", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--pool-size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--seeds", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--label-key", default=argparse.SUPPRESS)
    parser.add_argument("--counts-layer", default=argparse.SUPPRESS, help="Layer name, or X")
    parser.add_argument("--obs-filter", action="append", default=[], metavar="COLUMN=VALUE",
                        help="Repeat values of one column for OR; different columns use AND")
    parser.add_argument("--drop-unlabeled", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--max-cells", type=int, default=argparse.SUPPRESS, help="Optional reproducible subsample (e.g. smoke tests)")
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS, help="PCA and subsampling seed")
    parser.add_argument("--analysis-group-name", help="Output folder name; requires one input file")
    args = parser.parse_args()
    overrides = {key: getattr(args, key) for key in RUN_DEFAULTS if hasattr(args, key)}
    if args.config:
        if args.input or args.analysis_group_name:
            parser.error("--config cannot be combined with --input or --analysis-group-name")
        runs = configured_runs(args.config, args.datasets, overrides, args.obs_filter)
        for path, options in runs:
            run_dataset(path, args.out_dir, overwrite=args.overwrite, **options)
        aggregate_results(args.out_dir)
        return
    for key, value in dict(RUN_DEFAULTS, **overrides).items():
        setattr(args, key, value)

    files = sorted(args.input or args.data_dir.glob("*.h5ad"))
    files = [path for path in files if ".writing." not in path.name]
    if args.datasets:
        requested = set(args.datasets)
        files = [path for path in files if dataset_name(path) in requested]
    if not files:
        raise FileNotFoundError("no matching H5AD datasets found")
    if args.analysis_group_name and len(files) != 1:
        parser.error("--analysis-group-name requires exactly one selected input")
    if len({dataset_name(path) for path in files}) != len(files):
        parser.error("Input dataset names must be unique")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        run_dataset(
            path,
            args.out_dir,
            gammas=tuple(args.gammas),
            n_comps=args.n_comps,
            k=args.k,
            scale_rank=args.scale_rank,
            pool_size=args.pool_size,
            seeds=tuple(args.seeds),
            overwrite=args.overwrite,
            label_key=args.label_key, counts_layer=args.counts_layer,
            filters=tuple(args.obs_filter), drop_unlabeled=args.drop_unlabeled,
            max_cells=args.max_cells, seed=args.seed, analysis_group_name=args.analysis_group_name,
        )
    aggregate_results(args.out_dir)


if __name__ == "__main__":
    main()
