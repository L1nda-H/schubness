"""Roadmap next-steps analysis on top of run_h5ad_gamma_experiment.py output.

For every dataset directory produced by run_h5ad_gamma_experiment.py
(``pca_input.npz``, ``candidate_pool.npz``, ``edge_events.csv``) this writes:

swaps.csv.gz              one annotated row per swap i: j -> l at gamma*
fragility.csv             swap composition by gamma* bin
purity_trajectory.csv     exact per-population same-label change vs gamma
population_profile.csv    size / density / distinctiveness / purity change
population_baseline.csv   pre-correction abundance and geometric distinctiveness
edge_flow.csv             where label-changing swaps re-route edges
fixed_k_scores.csv        Leiden ARI with resolution tuned to the true K
population_recovery.csv   best-match F1 of each population in those partitions
population_split.csv      which reference populations Leiden splits, and
                          whether the split follows local scale sigma
pool_sensitivity.csv      (n <= --exhaustive-max) all-cell vs supplied candidate pool

and dataset-level aggregates ``all_*.csv`` plus ``dataset_summary.csv`` in
the output root.

Usage:
python run_gamma_next_steps.py <experiment_root> <out_root> [--jobs 6]
"""

import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gamma_connectivity import (  # noqa: E402
    build_candidate_pool,
    graph_summary,
    neighbors_at_gamma,
)
from gamma_swaps import (  # noqa: E402
    edge_flow_table,
    fragility_table,
    population_profile,
    purity_trajectory,
    swap_table,
)
from gamma_metadata import (  # noqa: E402
    annotate_swap_metadata, dataset_settings, load_pca_cache, population_baseline,
    biological_compatibility_summary,
)

K = 15
GRID = tuple(np.round(np.linspace(0, 1, 11), 2))
FINE_GRID = np.round(np.linspace(0, 1, 101), 2)
SEEDS = (0, 1, 2, 3, 4)


def balanced_purity(neighbours, labels):
    """Mean over populations of the within-population kNN purity."""
    values = [
        np.mean(labels[neighbours[labels == lab]] == lab) for lab in np.unique(labels)
    ]
    return float(np.mean(values)), float(np.min(values))


def population_split(neighbours, labels, scales, gamma, seeds=SEEDS, min_share=0.1):
    """For each population: is it split across Leiden clusters (resolution 1)?

    A population counts as split when at least two clusters each hold
    >= ``min_share`` of it. For split populations, compares the local-scale
    percentile of the two largest parts (Mann-Whitney U).
    """
    from gamma_leiden import _partition, union_graph
    graph = union_graph(neighbours)
    pct = (pd.Series(scales).rank().to_numpy() - 0.5) / len(scales)
    rows = []
    for seed in seeds:
        membership = _partition(graph, 1.0, seed)
        for lab in np.unique(labels):
            members = np.flatnonzero(labels == lab)
            counts = pd.Series(membership[members]).value_counts()
            parts = counts[counts >= min_share * len(members)]
            row = {
                "gamma": gamma,
                "seed": seed,
                "label": lab,
                "population_size": len(members),
                "n_parts": int(len(parts)),
                "split": bool(len(parts) >= 2),
                "largest_part_share": float(counts.iloc[0] / len(members)),
            }
            if len(parts) >= 2:
                a = members[membership[members] == parts.index[0]]
                b = members[membership[members] == parts.index[1]]
                row.update(
                    sigma_pct_part1=float(np.median(pct[a])),
                    sigma_pct_part2=float(np.median(pct[b])),
                    sigma_split_p=float(mannwhitneyu(pct[a], pct[b]).pvalue),
                )
            rows.append(row)
    return rows


def pool_sensitivity(X, labels, pool_cands, pool_dists, pool_scales,
                     k=K, scale_rank=10, seeds=SEEDS, grid=GRID):
    from gamma_leiden import leiden_fixed_k
    from run_h5ad_gamma_experiment import leiden_scores
    full = build_candidate_pool(X, candidate_pool_size=None, local_scale_rank=scale_rank)
    rows = []
    for gamma in grid:
        for name, (c, d, s) in (
            ("pool{}".format(pool_cands.shape[1]), (pool_cands, pool_dists, pool_scales)),
            ("all_cells", full),
        ):
            nbrs = neighbors_at_gamma(c, d, s, k, gamma)
            res1 = pd.DataFrame(leiden_scores(nbrs, labels, gamma, seeds))
            fk = pd.DataFrame(leiden_fixed_k(nbrs, labels, seeds))
            summary = graph_summary(nbrs, labels=labels)
            rows.append(
                {
                    "gamma": gamma,
                    "pool": name,
                    "ari_res1": res1["ari"].mean(),
                    "ari_fixed_k": fk["ari"].mean(),
                    "same_label_fraction": summary["directed_same_label_fraction"],
                    "in_degree_skewness": summary["in_degree_skewness"],
                }
            )
        a = neighbors_at_gamma(pool_cands, pool_dists, pool_scales, k, gamma)
        b = neighbors_at_gamma(*full, k, gamma)
        recall = np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)])
        rows[-1]["neighbour_recall_vs_pool"] = recall
        rows[-2]["neighbour_recall_vs_pool"] = recall
    return rows


def write_population_baseline(directory, out, X, labels, cell_ids, obs, k, options):
    """Compute baseline evidence once, before reading or interpreting gamma events."""
    configuration = options.get("population_config", {})
    settings = dataset_settings(configuration, directory.name, obs)
    baseline = population_baseline(
        X, labels, k, repeats=options.get("baseline_repeats", 100),
        sample_size=options.get("baseline_sample_size", 100), seed=options.get("seed", 0),
    )
    output = baseline.copy()
    output.insert(0, "dataset", directory.name)
    output.to_csv(out / "population_baseline.csv", index=False)
    configuration_text = json.dumps(configuration, sort_keys=True)
    report = dict(
        schema_version=1, settings=settings,
        population_config_sha256=hashlib.sha256(configuration_text.encode()).hexdigest(),
        cell_ids_sha256=hashlib.sha256(json.dumps(list(map(str, cell_ids))).encode()).hexdigest(),
        seed=options.get("seed", 0), repeats=options.get("baseline_repeats", 100),
        sample_size=options.get("baseline_sample_size", 100), k=k,
        interval="2.5–97.5 percentiles of balanced subsamples; not a confidence interval",
    )
    preprocessing = directory / "preprocessing.json"
    if preprocessing.exists():
        report["preprocessing"] = json.loads(preprocessing.read_text())
    (out / "baseline_configuration.json").write_text(json.dumps(report, indent=2) + "\n")
    return baseline, obs


def analyse(args):
    directory, out_root, exhaustive_max = args[:3]
    options = args[3] if len(args) > 3 else {}
    name = directory.name
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    completion = directory / "complete.json"
    config = json.loads(completion.read_text()) if completion.exists() else {}
    k = int(config.get("k", K))
    scale_rank = int(config.get("local_scale_rank", 10))
    seeds = tuple(config.get("leiden_seeds", SEEDS))
    X, labels, cell_ids, obs = load_pca_cache(directory)
    baseline, obs = write_population_baseline(directory, out, X, labels, cell_ids, obs, k, options)
    if options.get("baseline_only"):
        print(name, "baseline done", flush=True)
        return name
    from gamma_leiden import leiden_fixed_k
    pool = np.load(directory / "candidate_pool.npz")
    cands, dists, scales = (
        pool["candidate_indices"],
        pool["candidate_distances"],
        pool["local_scales"],
    )
    events = pd.read_csv(directory / "edge_events.csv")
    nbrs0 = neighbors_at_gamma(cands, dists, scales, k, 0.0)

    swaps = swap_table(events, cands, dists, scales, nbrs0, labels, k)
    settings = dataset_settings(options.get("population_config", {}), name, obs)
    swaps = annotate_swap_metadata(swaps, obs, cell_ids, baseline=baseline, settings=settings)
    swaps.insert(0, "dataset", name)
    swaps.to_csv(out / "swaps.csv.gz", index=False)

    tables = {
        "biological_compatibility": biological_compatibility_summary(swaps),
        "fragility": fragility_table(swaps),
        "purity_trajectory": purity_trajectory(swaps, labels, gamma_grid=FINE_GRID),
        "population_profile": population_profile(swaps, labels, scales, nbrs0),
        "edge_flow": edge_flow_table(swaps),
        "population_baseline": baseline,
    }
    tables["population_profile"] = tables["population_profile"].merge(
        baseline.drop(columns=["population_size", "population_fraction"]),
        on="label", validate="one_to_one",
    )

    fixed, splits, grid_rows = [], [], []
    for gamma in GRID:
        nbrs = neighbors_at_gamma(cands, dists, scales, k, gamma)
        for row in leiden_fixed_k(nbrs, labels, seeds, per_population=True):
            row["gamma"] = gamma
            fixed.append(row)
        splits.extend(population_split(nbrs, labels, scales, gamma, seeds=seeds))
        bal, worst = balanced_purity(nbrs, labels)
        grid_rows.append(
            {"gamma": gamma, "balanced_purity": bal, "worst_population_purity": worst}
        )
    fixed = pd.DataFrame(fixed)
    f1_cols = [c for c in fixed.columns if c.startswith("f1_")]
    recovery = fixed.melt(
        id_vars=["gamma", "seed"], value_vars=f1_cols, var_name="label", value_name="f1"
    )
    recovery["label"] = recovery["label"].str[3:]
    sizes = pd.Series(labels).value_counts()
    recovery["population_size"] = recovery["label"].map(sizes)
    tables["population_recovery"] = recovery
    tables["fixed_k_scores"] = fixed.drop(columns=f1_cols)
    tables["population_split"] = pd.DataFrame(splits)
    tables["balanced_purity"] = pd.DataFrame(grid_rows)

    if X.shape[0] <= exhaustive_max:
        tables["pool_sensitivity"] = pd.DataFrame(
            pool_sensitivity(X, labels, cands, dists, scales, k=k,
                             scale_rank=scale_rank, seeds=seeds)
        )

    rho_d = spearmanr(swaps["gamma_star"], swaps["log_distance_ratio"]).correlation
    rho_s = spearmanr(swaps["gamma_star"], swaps["log_sigma_ratio"]).correlation
    tables["swap_correlations"] = pd.DataFrame(
        [
            {
                "spearman_gamma_vs_log_distance_ratio": rho_d,
                "spearman_gamma_vs_log_sigma_ratio": rho_s,
                "max_abs_formula_error": float(
                    np.nanmax(np.abs(swaps["gamma_star"] - swaps["gamma_star_formula"]))
                    if len(swaps) else np.nan
                ),
                "multi_swap_rows": int(swaps["multi_swap"].sum()),
            }
        ]
    )
    for key, table in tables.items():
        table.insert(0, "dataset", name)
        table.to_csv(out / (key + ".csv"), index=False)
    print(name, "done", flush=True)
    return name


def dataset_summary(exp_root, out_root):
    rows = []
    for d in sorted(Path(out_root).glob("*/fixed_k_scores.csv")):
        name = d.parent.name
        g = pd.read_csv(Path(exp_root) / name / "gamma_summary.csv").set_index("gamma")
        g = g.reindex(sorted(set(g.index) | {0.0, 1.0}))
        fk = pd.read_csv(d).groupby("gamma")["ari"].mean()
        bal = pd.read_csv(d.parent / "balanced_purity.csv").set_index("gamma")
        prof = pd.read_csv(d.parent / "population_profile.csv")
        worst = prof.loc[prof["delta_same_per_cell"].idxmin()]
        rows.append(
            {
                "dataset": name,
                "cells": int(g["n_cells"].iloc[0]),
                "populations": len(prof),
                "ari_res1_g0": g.loc[0.0, "ari_mean"],
                "ari_res1_g1": g.loc[1.0, "ari_mean"],
                "best_gamma_res1": float(g["ari_mean"].idxmax()),
                "ari_fixed_k_g0": fk.loc[0.0],
                "ari_fixed_k_g1": fk.loc[1.0],
                "best_gamma_fixed_k": float(fk.idxmax()),
                "clusters_res1_g0": g.loc[0.0, "clusters_mean"],
                "clusters_res1_g1": g.loc[1.0, "clusters_mean"],
                "skewness_g0": g.loc[0.0, "in_degree_skewness"],
                "skewness_g1": g.loc[1.0, "in_degree_skewness"],
                "global_purity_g0": g.loc[0.0, "directed_same_label_fraction"],
                "global_purity_g1": g.loc[1.0, "directed_same_label_fraction"],
                "balanced_purity_g0": bal.loc[0.0, "balanced_purity"],
                "balanced_purity_g1": bal.loc[1.0, "balanced_purity"],
                "worst_population_purity_g0": bal.loc[0.0, "worst_population_purity"],
                "worst_population_purity_g1": bal.loc[1.0, "worst_population_purity"],
                "most_hurt_population": worst["label"],
                "most_hurt_delta_same_per_cell": worst["delta_same_per_cell"],
                "most_hurt_population_fraction": worst["population_fraction"],
                "most_hurt_neighbour_sigma_ratio": worst["neighbour_sigma_ratio"],
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_root", type=Path)
    parser.add_argument("out_root", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--exhaustive-max", type=int, default=600)
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--population-config", "--config", type=Path,
                        help="Dataset selections and shared analysis configuration")
    parser.add_argument("--baseline-repeats", type=int, default=100)
    parser.add_argument("--baseline-sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline-only", action="store_true",
                        help="Write baseline scores without reading graphs or running Leiden")
    args = parser.parse_args()
    if args.baseline_repeats < 0 or args.baseline_sample_size < 2 or args.jobs < 1:
        parser.error("Require repeats >= 0, sample size >= 2, and jobs >= 1")
    configuration = (json.loads(args.population_config.read_text())
                     if args.population_config is not None else {})
    if args.population_config is not None and (configuration.get("schema_version") != 1
                                               or not isinstance(configuration.get("datasets"), dict)):
        parser.error("Configuration requires schema_version=1 and a datasets mapping")
    options = dict(population_config=configuration, baseline_repeats=args.baseline_repeats,
                   baseline_sample_size=args.baseline_sample_size, seed=args.seed,
                   baseline_only=args.baseline_only)
    dirs = sorted(
        p.parent for p in args.experiment_root.glob(
            "*/pca_input.npz" if args.baseline_only else "*/complete.json")
    )
    if args.datasets:
        dirs = [d for d in dirs if d.name in args.datasets]
    # Largest first so the long jobs start early.
    filename = "pca_input.npz" if args.baseline_only else "edge_events.csv"
    dirs.sort(key=lambda d: -(d / filename).stat().st_size)
    with Pool(args.jobs) as pool:
        pool.map(
            analyse,
            [(d, args.out_root, args.exhaustive_max, options) for d in dirs],
            chunksize=1,
        )
    names = ("population_baseline",) if args.baseline_only else (
        "biological_compatibility",
        "fragility",
        "purity_trajectory",
        "population_profile",
        "population_baseline",
        "edge_flow",
        "fixed_k_scores",
        "population_recovery",
        "population_split",
        "balanced_purity",
        "pool_sensitivity",
        "swap_correlations",
    )
    for name in names:
        tables = [pd.read_csv(args.out_root / d.name / (name + ".csv"))
                  for d in dirs if (args.out_root / d.name / (name + ".csv")).exists()]
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(
                args.out_root / ("all_" + name + ".csv"), index=False
            )
    if not args.baseline_only:
        dataset_summary(args.experiment_root, args.out_root).to_csv(
            args.out_root / "dataset_summary.csv", index=False
        )


if __name__ == "__main__":
    main()
