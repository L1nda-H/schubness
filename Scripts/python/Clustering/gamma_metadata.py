"""Sparse H5AD input, cell metadata alignment, and pre-correction baselines."""

import hashlib
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import cdist


def read_h5_element(node):
    """Read current and legacy H5AD annotations with the installed AnnData.

    AnnData 0.7 cannot decode newer categorical/dataframe groups itself.
    h5py and pandas already provide the necessary representations.
    """
    if hasattr(ad, "io"):
        return ad.io.read_elem(node)
    if node.attrs.get("encoding-type") == "null":
        return None
    if isinstance(node, h5py.Dataset):
        if "categories" in node.attrs:
            ref = node.attrs["categories"]
            categories = node.file[ref] if isinstance(ref, h5py.Reference) else None
            return pd.Categorical.from_codes(
                node[()], read_h5_element(categories) if categories is not None else ref,
                ordered=bool(categories.attrs.get("ordered", False)) if categories is not None else False,
            )
        if h5py.check_string_dtype(node.dtype) is not None:
            return node.asstr()[()]
        return node[()]
    encoding = node.attrs.get("encoding-type")
    if encoding == "categorical":
        return pd.Categorical.from_codes(
            node["codes"][()], read_h5_element(node["categories"]),
            ordered=bool(node.attrs.get("ordered", False)),
        )
    if encoding == "dataframe":
        index_key = node.attrs["_index"]
        columns = list(node.attrs["column-order"])
        index = pd.Index(read_h5_element(node[index_key]),
                         name=None if index_key == "_index" else index_key)
        return pd.DataFrame({key: read_h5_element(node[key]) for key in columns},
                            index=index, columns=columns)
    if encoding in ("nullable-integer", "nullable-boolean", "nullable-string-array"):
        dtype = {"nullable-integer": "Int64", "nullable-boolean": "boolean",
                 "nullable-string-array": "string"}[encoding]
        values = pd.array(read_h5_element(node["values"]), dtype=dtype)
        values[node["mask"][()]] = pd.NA
        return values
    if encoding in ("csr_matrix", "csc_matrix") or "h5sparse_format" in node.attrs:
        return _sparse_dataset(node).to_memory()
    return {key: read_h5_element(value) for key, value in node.items()}


def _sparse_dataset(node):
    if hasattr(ad, "io"):
        return ad.io.sparse_dataset(node)
    # The legacy backend reads the same CSR/CSC arrays without loading all rows.
    from anndata._core.sparse_dataset import SparseDataset
    return SparseDataset(node)


def read_cell_metadata(path):
    """Read obs alone; backed read_h5ad also materializes unrelated layers."""
    with h5py.File(path, "r") as handle:
        obs = read_h5_element(handle["obs"])
    if not isinstance(obs, pd.DataFrame):
        raise ValueError("Input must have an AnnData-encoded obs dataframe")
    if not obs.index.is_unique:
        raise ValueError("Cell IDs must be unique")
    return obs


def preprocessing_signature(path, **options):
    path = Path(path).resolve()
    stat = path.stat()
    config = dict(schema_version=1, path=str(path), bytes=stat.st_size,
                  mtime_ns=stat.st_mtime_ns, options=options)
    # Normalize tuples/paths to the same representation used in JSON caches.
    config = json.loads(json.dumps(config, sort_keys=True, default=str))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return digest, config


def align_metadata(obs, cell_ids):
    """Align by ID, never by incidental dataframe row order."""
    ids = pd.Index(np.asarray(cell_ids, dtype=str), name=obs.index.name)
    obs = obs.copy()
    obs.index = obs.index.astype(str)
    if not ids.is_unique or not obs.index.is_unique:
        raise ValueError("Cell IDs must be unique in both PCA and metadata")
    if len(obs) != len(ids) or set(obs.index) != set(ids):
        raise ValueError("Metadata cell IDs do not match the PCA cell IDs")
    return obs.loc[ids]


def select_cells(obs, label_key, filters=(), drop_unlabeled=False,
                 max_cells=None, seed=0, exclude_labels=()):
    if label_key not in obs:
        raise ValueError("Unknown label column {!r}".format(label_key))
    mask = np.ones(len(obs), dtype=bool)
    grouped = {}
    for item in filters:
        if "=" not in item:
            raise ValueError("Filters must be COLUMN=VALUE: {!r}".format(item))
        key, value = item.split("=", 1)
        if key not in obs:
            raise ValueError("Unknown filter column {!r}".format(key))
        grouped.setdefault(key, []).append(value)
    for key, values in grouped.items():
        mask &= obs[key].notna().to_numpy() & obs[key].astype(str).isin(values).to_numpy()
    mask &= ~obs[label_key].astype(str).isin(list(map(str, exclude_labels))).to_numpy()
    missing = obs[label_key].isna() | obs[label_key].astype(str).str.strip().eq("")
    if np.any(mask & missing.to_numpy()) and not drop_unlabeled:
        raise ValueError("Selected cells have missing labels; choose another --label-key "
                         "or explicitly use --drop-unlabeled")
    mask &= ~missing.to_numpy()
    rows = np.flatnonzero(mask)
    if max_cells is not None:
        if max_cells < 3:
            raise ValueError("--max-cells must be at least 3")
        if len(rows) > max_cells:
            rows = np.sort(np.random.RandomState(seed).choice(rows, max_cells, replace=False))
    if len(rows) < 3:
        raise ValueError("At least three labeled cells must remain after selection")
    return rows


def _read_rows(node, rows):
    if isinstance(node, h5py.Dataset):
        return node[rows]
    if node.attrs.get("encoding-type") in ("csr_matrix", "csc_matrix"):
        return _sparse_dataset(node)[rows]
    obj = read_h5_element(node)
    return obj.iloc[rows].copy() if isinstance(obj, pd.DataFrame) else obj[rows]


def load_analysis_group(path, label_key="phenoid", counts_layer="counts", filters=(),
                drop_unlabeled=False, max_cells=None, seed=0, exclude_labels=()):
    """Read selected RNA rows and annotations, without loading imputed layers."""
    obs = read_cell_metadata(path)
    rows = select_cells(obs, label_key, filters, drop_unlabeled, max_cells, seed,
                        exclude_labels)
    with h5py.File(path, "r") as handle:
        key = "X" if counts_layer == "X" else "layers/" + counts_layer
        if key not in handle:
            raise ValueError("Count source {!r} is absent from {}".format(key, path))
        counts = sp.csr_matrix(_read_rows(handle[key], rows))
        for start in range(0, counts.nnz, 5_000_000):
            values = counts.data[start:start + 5_000_000]
            if not (np.isfinite(values).all() and (values >= 0).all()
                    and np.equal(values, np.floor(values)).all()):
                raise ValueError("Count source must contain finite, nonnegative integer counts")
        counts.data = counts.data.astype(np.float32)
        if counts.shape[1] < 2 or np.any(np.asarray(counts.sum(axis=1)).ravel() == 0):
            raise ValueError("Counts need at least two genes and nonzero totals for selected cells")
        metadata = ad.AnnData(X=sp.csr_matrix((len(rows), 0)), obs=obs.iloc[rows].copy())
        metadata.uns["rna_var"] = read_h5_element(handle["var"])
        for key in handle.get("obsm", {}):
            metadata.obsm[key] = _read_rows(handle["obsm"][key], rows)
    labels = metadata.obs[label_key].astype(str).to_numpy(dtype=str)
    return counts, metadata, labels


def save_metadata(metadata, path, source_path, config):
    """Keep cell annotations/proteins and copy source uns without decoding it."""
    path = Path(path)
    temp = path.with_name(path.stem + ".writing.h5ad")
    # JSON retains explicit null options even in AnnData 0.7, whose writer
    # otherwise silently omits dictionary entries with None values.
    metadata.uns["gamma_input_json"] = json.dumps(config, sort_keys=True)
    if not hasattr(ad, "io"):
        with h5py.File(source_path, "r") as source:
            if "uns" in source:
                metadata.uns["source_uns"] = read_h5_element(source["uns"])
    metadata.write_h5ad(temp, compression="gzip")
    if hasattr(ad, "io"):
        with h5py.File(source_path, "r") as source, h5py.File(temp, "r+") as target:
            if "uns" in source:
                source.copy("uns", target["uns"], name="source_uns")
    temp.replace(path)


def load_pca_cache(directory, signature=None):
    directory = Path(directory)
    if signature is not None:
        config_path = directory / "preprocessing.json"
        if (not config_path.exists()
                or json.loads(config_path.read_text()).get("signature") != signature):
            raise ValueError("Stale preprocessing cache; use --overwrite or a new output directory")
    with np.load(directory / "pca_input.npz", allow_pickle=True) as saved:
        X, labels = saved["X_pca"], saved["labels"].astype(str)
        ids = saved["obs_names"].astype(str)
    if len(X) != len(labels) or len(X) != len(ids):
        raise ValueError("PCA, labels, and cell IDs have different lengths")
    metadata_path = directory / "cell_metadata.h5ad"
    if metadata_path.exists():
        obs = align_metadata(read_cell_metadata(metadata_path), ids)
        config_path = directory / "preprocessing.json"
        if config_path.exists():
            key = json.loads(config_path.read_text())["configuration"]["options"]["label_key"]
            if key not in obs or not np.array_equal(obs[key].astype(str).to_numpy(), labels):
                raise ValueError("Cached labels do not match the saved cell metadata")
    elif signature is None:
        # Existing Duo result folders predate metadata sidecars.
        obs = pd.DataFrame(index=pd.Index(ids, name="cell_id"))
    else:
        raise ValueError("Missing metadata cache; use --overwrite")
    return X, labels, ids, obs


def population_baseline(X, labels, k, repeats=0, sample_size=100, seed=0):
    """Centroid separation / equally pooled RMS spread, before correction.

    The competitor is the nearest other centroid in fixed PCA space.
    Singleton or zero-spread comparisons have undefined distinctiveness.
    This is geometric distinctiveness, not an independent biological label.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=str)
    if (X.ndim != 2 or not len(X) or len(X) != len(labels)
            or not np.isfinite(X).all()):
        raise ValueError("Require finite PCA rows with one label per cell")
    if repeats < 0 or sample_size < 2 or k < 1:
        raise ValueError("Require repeats >= 0, sample_size >= 2, k >= 1")
    populations = np.unique(labels)
    members = [X[labels == label] for label in populations]
    centroids = np.array([group.mean(axis=0) for group in members])
    spreads = np.array([np.sqrt(np.mean(np.sum((group - center) ** 2, axis=1)))
                        if len(group) > 1 else np.nan
                        for group, center in zip(members, centroids)])
    distances = cdist(centroids, centroids)
    np.fill_diagonal(distances, np.inf)
    rows = []
    for i, label in enumerate(populations):
        competitor = int(np.argmin(distances[i])) if len(populations) > 1 else None
        pooled = (np.sqrt((spreads[i] ** 2 + spreads[competitor] ** 2) / 2)
                  if competitor is not None else np.nan)
        rows.append(dict(
            label=label, population_size=len(members[i]),
            population_fraction=len(members[i]) / len(labels),
            within_population_rms_spread=spreads[i],
            nearest_competing_population=(populations[competitor] if competitor is not None else None),
            centroid_separation=(distances[i, competitor] if competitor is not None else np.nan),
            distinctiveness=(distances[i, competitor] / pooled if pooled > 0 else np.nan),
            insufficient_same_population_neighbors=len(members[i]) <= k,
        ))
    result = pd.DataFrame(rows)
    result["distinctiveness_resample_median"] = np.nan
    result["distinctiveness_resample_low"] = np.nan
    result["distinctiveness_resample_high"] = np.nan
    result["distinctiveness_valid_repeats"] = 0
    result["competitor_consistency"] = np.nan
    result["distinctiveness_resample_size"] = 0
    result["distinctiveness_requested_repeats"] = repeats
    if repeats:
        # Balance populations with estimable spread; singletons remain undefined.
        sizes = [len(group) for group in members if len(group) >= 2]
        size = min([sample_size] + sizes) if sizes else 0
        draws, competitors = [], []
        rng = np.random.RandomState(seed)
        for _ in range(repeats):
            sampled = [group[rng.choice(len(group), min(size, len(group)), replace=False)]
                       if size else group for group in members]
            draw = population_baseline(
                np.concatenate(sampled),
                np.concatenate([np.repeat(label, len(group))
                                for label, group in zip(populations, sampled)]), k,
            )
            draws.append(draw["distinctiveness"].to_numpy())
            competitors.append(draw["nearest_competing_population"].to_numpy())
        draws, competitors = np.asarray(draws), np.asarray(competitors)
        for i in range(len(result)):
            valid = np.isfinite(draws[:, i])
            result.loc[i, "distinctiveness_valid_repeats"] = int(valid.sum())
            result.loc[i, "distinctiveness_resample_size"] = min(size, len(members[i]))
            if valid.any():
                low, median, high = np.percentile(draws[valid, i], [2.5, 50, 97.5])
                result.loc[i, ["distinctiveness_resample_low", "distinctiveness_resample_median",
                               "distinctiveness_resample_high"]] = [low, median, high]
                result.loc[i, "competitor_consistency"] = np.mean(
                    competitors[valid, i] == result.loc[i, "nearest_competing_population"])
    return result


def dataset_settings(configuration, analysis_group, obs):
    """Resolve analysis settings by output name or original dataset annotation."""
    entries = configuration.get("datasets", {})
    if analysis_group in entries:
        return entries[analysis_group]
    if "dataset" in obs:
        names = obs["dataset"].dropna().astype(str).unique()
        if len(names) == 1:
            return entries.get(names[0], {})
    return {}


def annotate_swap_metadata(swaps, obs, cell_ids, baseline=None, settings=None):
    """Endpoint metadata use *_meta_*; population scores use *_baseline_*."""
    obs = align_metadata(obs, cell_ids)
    settings = settings or {}
    stage_order = settings.get("stage_order", [])
    if len(stage_order) != len(set(stage_order)):
        raise ValueError("stage_order must contain unique stage labels")
    stage_rank = {str(stage): i for i, stage in enumerate(stage_order)}
    stage_column = settings.get("stage_column", "timepoint")
    rules = settings.get("biological_compatibility", {})
    compatibility_column = rules.get("column", "lineage")
    compatible = {tuple(sorted(map(str, pair))) for pair in rules.get("compatible_pairs", [])}
    incompatible = {tuple(sorted(map(str, pair))) for pair in rules.get("incompatible_pairs", [])}
    if any(len(pair) != 2 for pair in compatible | incompatible) or compatible & incompatible:
        raise ValueError("Compatibility pairs must have two labels and cannot conflict")
    max_gap = rules.get("max_stage_gap")
    if max_gap is not None and (not stage_order or max_gap < 0):
        raise ValueError("max_stage_gap requires stage_order and a nonnegative limit")
    blocks = [swaps.reset_index(drop=True)]
    endpoints = {}
    for role, column in [("source", "query"), ("removed", "removed"), ("added", "added")]:
        indices = swaps[column].to_numpy(dtype=int)
        if np.any(indices < 0) or np.any(indices >= len(obs)):
            raise ValueError("Swap endpoint is outside the cached analysis group")
        selected = obs.iloc[indices].reset_index(drop=True)
        endpoints[role] = selected
        blocks.append(pd.DataFrame({role + "_cell_id": obs.index.to_numpy()[indices]}))
        blocks.append(selected.add_prefix(role + "_meta_"))
        if baseline is not None:
            scores = baseline.set_index("label").reindex(swaps[role + "_label"].to_numpy())
            blocks.append(scores.reset_index(drop=True).add_prefix(role + "_baseline_"))
    result = pd.concat(blocks, axis=1).copy()
    if not result.columns.is_unique:
        raise ValueError("Metadata annotation would overwrite existing swap columns")
    for role in ["removed", "added"]:
        criteria = []
        for key in ["cell_type", "subtype", "lineage"]:
            if key in obs:
                left, right = endpoints["source"][key], endpoints[role][key]
                result[role + "_same_" + key] = (left.astype(object) == right.astype(object)).astype("boolean").where(left.notna() & right.notna())
        if "pseudotime" in obs:
            left = pd.to_numeric(endpoints["source"]["pseudotime"], errors="coerce")
            right = pd.to_numeric(endpoints[role]["pseudotime"], errors="coerce")
            result[role + "_pseudotime_gap"] = (left - right).abs()
        if stage_order:
            if stage_column not in obs:
                raise ValueError("Unknown stage column {!r}".format(stage_column))
            left = endpoints["source"][stage_column].map(stage_rank).astype(float)
            right = endpoints[role][stage_column].map(stage_rank).astype(float)
            # Rank steps express order, not elapsed developmental time.
            result[role + "_stage_delta"] = right - left
            result[role + "_stage_gap"] = (right - left).abs()
            if max_gap is not None:
                gap = result[role + "_stage_gap"]
                criteria.append((gap <= max_gap).astype("boolean").where(gap.notna()))
        if compatible or incompatible:
            if compatibility_column not in obs:
                raise ValueError("Unknown compatibility column {!r}".format(compatibility_column))
            values = []
            for left, right in zip(endpoints["source"][compatibility_column], endpoints[role][compatibility_column]):
                pair = tuple(sorted((str(left), str(right))))
                values.append(True if pd.notna(left) and pd.notna(right) and pair in compatible
                              else False if pd.notna(left) and pd.notna(right) and pair in incompatible
                              else pd.NA)
            criteria.append(pd.Series(values, dtype="boolean"))
        status = pd.Series("unknown", index=result.index)
        if criteria:
            checks = pd.DataFrame({i: value for i, value in enumerate(criteria)})
            status.loc[checks.fillna(True).all(axis=1) & checks.notna().all(axis=1)] = "compatible"
            status.loc[(checks == False).fillna(False).any(axis=1)] = "incompatible"
        result[role + "_biological_compatibility"] = status
    return result


def biological_compatibility_summary(swaps):
    """Count directed changed edges, keeping cross-label status independent."""
    tables = []
    for role in ("removed", "added"):
        table = swaps[["gamma_star", "source_label"]].copy()
        table["role"] = role
        table["cross_label"] = swaps["source_label"] != swaps[role + "_label"]
        table["compatibility"] = swaps[role + "_biological_compatibility"]
        tables.append(table)
    keys = ["gamma_star", "source_label", "role", "cross_label", "compatibility"]
    return pd.concat(tables, ignore_index=True).groupby(keys).size().reset_index(name="n_edges")
