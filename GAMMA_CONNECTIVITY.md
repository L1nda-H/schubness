# Gamma connectivity analysis

`Scripts/python/Clustering/gamma_connectivity.py` implements the final-project
analysis of adjustable local scaling. It separates three objects that should
not be conflated:

1. pairwise candidate-score crossovers;
2. crossovers that change a directed top-k neighbour set; and
3. directed changes that add or remove an edge in the undirected graph used
   for clustering.

The event sequence is exact within the supplied Euclidean candidate pool.
Use `candidate_pool_size=None` for all-cell reranking on datasets where that is
computationally feasible. On larger datasets, compare pool sizes and measure
agreement with all-cell reranking on a representative subset of query cells.

## Notebook usage

```python
from gamma_connectivity import run_event_analysis, summarize_gammas

result = run_event_analysis(
    X_pca,
    reference_labels,
    k=15,
    candidate_pool_size=100,
    local_scale_rank=10,
)

event_table = result["event_table"]
summary = summarize_gammas(
    result["candidate_indices"],
    result["candidate_distances"],
    result["local_scales"],
    k=15,
    gammas=[0, 0.25, 0.5, 0.75, 1],
    labels=reference_labels,
)
```

Each event-table row reports the correction strength, source cell, removed and
added targets, change in same-label edges, endpoint scales and pre-event
in-degrees, pre-event hub involvement, and the number of changes that actually
alter the undirected graph.

## Command line

Run biological H5AD datasets using the shared configuration:

```bash
python Scripts/python/Clustering/run_h5ad_gamma_experiment.py \
  --config config/biological_gamma.json --datasets hao_pbmc_3p \
  --out-dir results/biological_gamma
```

Omit `--datasets` to run all configured datasets. Input paths in the JSON are
relative to the repository root. Explicit CLI settings override config settings.
Configured filters and label exclusions apply before splitting observed
`analyze_separately_by` combinations into separate output folders. Each group
gets its own PCA and graph; all input metadata remain in its metadata sidecar.

Save the fixed PCA representation and labels:

```python
np.savez("dataset_pca.npz", X=X_pca, labels=reference_labels)
```

Then run:

```bash
python Scripts/python/Clustering/run_gamma_connectivity.py \
  dataset_pca.npz results/dataset_name
```

This writes edge events, graph summaries, and population-to-population edge
counts as CSV files.

## Tests

From the repository root, with the `schubness-cs6850` environment active:

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

## Next steps: per-swap analysis, simulations and figures

These scripts build on the files `run_h5ad_gamma_experiment.py` writes for
each dataset (`pca_input.npz`, `candidate_pool.npz`, `edge_events.csv`).

| Script | Purpose |
|---|---|
| `Scripts/R/export_duo_hvg10.R` | Exports the ExperimentHub HVG10 RDS files (EH1502-EH1546) to MatrixMarket using base R and `Matrix` only, without SingleCellExperiment |
| `Scripts/python/Clustering/mtx_to_h5ad.py` | Converts that export into `data/sce_filteredHVG10_<name>_gpu.h5ad` |
| `Scripts/python/Clustering/gamma_swaps.py` | One annotated row per swap `i: j -> l`, plus fragility, purity-trajectory, edge-flow and population-profile tables |
| `Scripts/python/Clustering/gamma_leiden.py` | Fixed-K Leiden (resolution bisected to the true K) and per-population F1 |
| `Scripts/python/Clustering/run_gamma_next_steps.py` | Runs all of the above on every dataset |
| `Scripts/python/Clustering/gamma_simulations.py` | Controlled 50-D Gaussian simulations (size x density factorial; density-gradient population) |
| `Scripts/python/Clustering/gamma_umap_cpu.py` | CPU UMAP of each D_gamma kNN graph (replaces the CUDA-only module) |
| `Scripts/python/Clustering/make_gamma_figures.py` | All figures in `results/gamma_next_steps/figures` |

Full reproduction, from the repository root:

```bash
for id in 1502 1506 1510 1514 1518 1522 1526 1530 1534 1538 1542 1546; do
  curl -L -o rds/EH$id.rds https://experimenthub.bioconductor.org/fetch/$id
done
Rscript Scripts/R/export_duo_hvg10.R rds export
python Scripts/python/Clustering/mtx_to_h5ad.py export data
python Scripts/python/Clustering/run_h5ad_gamma_experiment.py \
  --data-dir data --out-dir results/gamma_next_steps/experiment
python Scripts/python/Clustering/run_gamma_next_steps.py \
  results/gamma_next_steps/experiment results/gamma_next_steps/real
python Scripts/python/Clustering/gamma_simulations.py results/gamma_next_steps/simulations
python Scripts/python/Clustering/gamma_simulations.py results/gamma_next_steps/simulations_imbalance \
  --scenarios imbalance --replicates 20 --jobs 7
python Scripts/python/Clustering/gamma_umap_cpu.py results/gamma_next_steps/experiment \
  results/gamma_next_steps/umap --datasets Kumar Zhengmix4eq Zhengmix4uneq
python Scripts/python/Clustering/make_gamma_figures.py results/gamma_next_steps
```

These were run with Python 3.12 (numpy 2, scanpy 1.12, leidenalg, umap-learn)
rather than the 3.7 conda environment; the gamma-connectivity numbers match
the original run to about three decimals.

## Standardized biological datasets

The sparse H5AD/metadata workflow uses the existing `schubness-cs6850`
environment. Its reader handles both
legacy and newer H5AD annotation encodings; no additional dependency set is
required.

The runner accepts explicit H5AD paths or `--data-dir data/processed`. Counts
stay sparse; unrelated normalized/imputed RNA layers are not loaded. Choose
the label and analysis group explicitly, for example:

```bash
python Scripts/python/Clustering/run_h5ad_gamma_experiment.py \
  --input data/processed/hao_pbmc_3p.h5ad \
  --label-key subtype --obs-filter donor=P1 --analysis-group-name hao_p1 \
  --out-dir results/biological_gamma/experiment
python Scripts/python/Clustering/run_gamma_next_steps.py \
  results/biological_gamma/experiment results/biological_gamma/analysis --jobs 1
```

Repeat `--obs-filter COLUMN=VALUE` to select samples, donors, conditions, or
cell types. Values within a column use OR; different columns use AND.
`--counts-layer X` reads counts from X instead of a named layer. Missing labels
raise an error unless `--drop-unlabeled` is explicitly supplied. `--max-cells`
and `--seed` allow reproducible small smoke runs; subsampling changes abundance.
Use `cell_state` for human pancreatic differentiation stages; its `cell_type`
annotation only covers part of the study.

Each experiment saves `cell_metadata.h5ad`: all selected obs columns, aligned
protein/lineage/embedding arrays in obsm, gene annotations in uns['rna_var'],
and original uns under uns['source_uns']. This sidecar has zero RNA columns;
the source H5AD retains the expression matrices. PCA cell IDs are checked
against metadata on reload. Input size/mtime and preprocessing/run options
guard caches; changed settings require `--overwrite` or a new output folder.

Next-step outputs include `population_baseline.csv`, with population count,
fraction, nearest competing centroid, and geometric distinctiveness: centroid
distance divided by equally pooled within-population RMS spread in fixed PCA
space. Singleton/zero-spread comparisons are undefined (NaN). These scores are
computed before correction and do not constitute independent biological truth.

`swaps.csv.gz` contains source/removed/added cell IDs, `*_meta_*` columns for
original annotations, and `*_baseline_*` population scores. Available scalar
type/subtype/lineage agreement and pseudotime gaps are also reported; unknown
annotations remain missing. Protein measurements and full lineage probability
matrices stay in the sidecar rather than being repeated on every swap row.
The saved k, scale rank, and Leiden seeds are used by the next-step analysis.
Agreement columns describe annotations; a cross-label developmental edge is
not automatically a biological error.

Candidate validation also writes `candidate_pool_validation_by_population.csv`,
including query counts and recall for each label. Populations missed by the
uniform sample receive one additional query; overall recall still uses only
the uniform sample. Use `--overwrite` to regenerate completed experiments.

Optional per-dataset config settings enable ordered stage comparisons and
biological rules in `run_gamma_next_steps.py --config ...`. For example, with
illustrative annotation names:

```json
"stage_order": ["early", "middle", "late"],
"stage_column": "timepoint",
"biological_compatibility": {
  "column": "lineage",
  "compatible_pairs": [["A", "A"]],
  "incompatible_pairs": [["A", "B"]],
  "max_stage_gap": 1
}
```

Stage deltas/gaps count ordered steps, not elapsed time. Pairs are symmetric;
unlisted pairs and missing annotations remain unknown. All configured criteria
must pass for compatibility; any failed criterion means incompatibility.
`biological_compatibility.csv` counts removed/added directed edges by exact
gamma, source population, cross-label status, and compatibility. These are
descriptive edge counts, not independent biological replicates. No biological
rules or stage orders are assumed when none are configured.

**Note on SimKumar:** the earlier `results/gamma_connectivity` tables report
ARI near 0 for the three SimKumar datasets. With labels exported directly
from the RDS files, all three give ARI 1.0 and kNN purity at or above 0.995,
so the earlier H5AD conversion scrambled their labels.

**Imbalance simulation (20 replicates):** with population A slightly denser
than B and overlapping it, correction helps at 550:550 (fixed-K ARI
0.72 -> 0.84, better in 20/20 replicates) and hurts at 100:1000 (0.63 -> 0.52,
worse in 18/20, Wilcoxon p < 0.001; F1 of A 0.73 -> 0.65). This reproduces
the Zhengmix4eq vs Zhengmix4uneq contrast. Figure 7b reads this run from
`results/gamma_next_steps/simulations_imbalance`.

**Note on Zhengmix8eq:** its resolution-1 ARI gain (0.507 -> 0.567) comes
from the cluster count moving from 6 toward the true 8 (6.0 -> 6.6). With the
resolution tuned to K = 8 the ARI is flat (0.580 -> 0.573), and its hardest
population (CD4 helper T, F1 0.25) does not improve. Correction did not
meaningfully help Zhengmix8eq.
