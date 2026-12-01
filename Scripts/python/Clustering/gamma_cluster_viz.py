"""2D views of the fixed-K Leiden clusters found on each D_gamma graph.

fig9 colours each gamma's UMAP by the reference labels only, and every gamma
gets its own UMAP fit, so cells cannot be followed across panels. This
script adds the clusters themselves:

fig10_clusters_<name>.png
    One row per gamma, on that gamma's own UMAP:
    reference labels | fixed-K Leiden clusters | misassigned cells.
    Clusters are matched one-to-one to populations (Hungarian on the
    contingency table) and drawn in the matched population's colour, so a
    cell whose two colours disagree is misassigned.

fig11_cluster_changes_<name>.png, fig11_cluster_changes_fixed_layout.png
    Every gamma drawn on the gamma=0 layout. Colour is the cluster at that
    gamma; cells whose matched population differs from gamma=0 are enlarged
    and outlined, so the panels show exactly which cells correction moves.
    The second file stacks the --combined datasets (default: the three
    focus datasets of fig9).

Clusters use fixed-K Leiden (resolution bisected to the true K, seed 0) as
in gamma_leiden.py, so changes come from the graph, not from the cluster
count. Per-cell assignments go to <out>/clusters/<name>_gamma<g>.npz and a
summary to <out>/clusters/cluster_summary.csv.

python gamma_cluster_viz.py results/gamma_next_steps                  # every dataset
python gamma_cluster_viz.py results/gamma_next_steps --datasets Kumar  # a subset

Reads <root>/experiment/<name>/{pca_input,candidate_pool}.npz and
<root>/umap/<name>_gamma<g>.npz (missing embeddings are computed and saved
with gamma_umap_cpu settings).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gamma_connectivity import neighbors_at_gamma  # noqa: E402
from gamma_leiden import fixed_k_membership, union_graph  # noqa: E402
from make_gamma_figures import (  # noqa: E402  (also applies the shared style)
    INK, INK2, MUTED, NEUTRAL, POP_COLOR, POP_NAMES, SERIES, SURFACE, _save, plt,
)

K = 15
SEED = 0
GAMMAS = (0.0, 0.5, 1.0)
FOCUS = ("Zhengmix4eq", "Zhengmix4uneq", "Kumar")
UNMATCHED = "unmatched"


# ---------------------------------------------------------------- compute


def match_clusters(labels, membership):
    """Map each cluster id to the population it best represents.

    One-to-one Hungarian matching on the label x cluster contingency table.
    Clusters left over (only when Leiden missed the target K) map to
    UNMATCHED. Returns the per-cell matched label.
    """
    pops, lab_idx = np.unique(labels, return_inverse=True)
    clusters, cl_idx = np.unique(membership, return_inverse=True)
    table = np.zeros((len(pops), len(clusters)), dtype=np.int64)
    np.add.at(table, (lab_idx, cl_idx), 1)
    rows, cols = linear_sum_assignment(-table)
    names = np.full(len(clusters), UNMATCHED, dtype=object)
    names[cols] = pops[rows]
    return names[cl_idx].astype(str)


def cluster_dataset(exp_dir, name, gammas):
    data = np.load(exp_dir / name / "pca_input.npz", allow_pickle=True)
    pool = np.load(exp_dir / name / "candidate_pool.npz")
    labels = data["labels"].astype(str)
    target = len(np.unique(labels))
    out = {}
    for gamma in gammas:
        nbrs = neighbors_at_gamma(
            pool["candidate_indices"], pool["candidate_distances"],
            pool["local_scales"], K, gamma,
        )
        membership, resolution, hit = fixed_k_membership(
            union_graph(nbrs), target, SEED)
        out[gamma] = dict(
            membership=membership,
            matched=match_clusters(labels, membership),
            resolution=resolution,
            hit_target=hit,
            ari=adjusted_rand_score(labels, membership),
        )
    return labels, out


def load_embedding(root, name, gamma):
    path = root / "umap" / "{}_gamma{:.2f}.npz".format(name, gamma)
    if not path.exists():
        import umap
        from gamma_umap_cpu import gamma_knn

        exp = root / "experiment" / name
        data = np.load(exp / "pca_input.npz", allow_pickle=True)
        pool = np.load(exp / "candidate_pool.npz")
        idx, dst = gamma_knn(pool["candidate_indices"], pool["candidate_distances"],
                             pool["local_scales"], gamma)
        emb = umap.UMAP(n_neighbors=K + 1, precomputed_knn=(idx, dst, None),
                        random_state=0, init="spectral").fit_transform(data["X_pca"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embedding=emb, labels=data["labels"],
                            local_scales=pool["local_scales"])
        print("embedded", name, gamma, flush=True)
    return np.load(path, allow_pickle=True)["embedding"]


# ---------------------------------------------------------------- drawing


def label_colors(labels):
    """Known populations keep their fig1-9 colour; others take free slots."""
    pops = sorted(set(labels), key=lambda p: (p not in POP_COLOR, p))
    colors = {p: POP_COLOR[p] for p in pops if p in POP_COLOR}
    free = [c for c in SERIES if c not in colors.values()]
    if len(pops) > len(colors) + len(free):
        cmap = plt.get_cmap("tab20")
        free += [matplotlib_hex(cmap(i % 20)) for i in range(len(pops))]
    for p in pops:
        if p not in colors:
            colors[p] = free.pop(0)
    colors[UNMATCHED] = INK2
    return colors


def matplotlib_hex(rgba):
    return "#{:02x}{:02x}{:02x}".format(*(int(255 * c) for c in rgba[:3]))


def _point_size(n):
    return 2 if n > 1000 else 7


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_aspect("equal", adjustable="datalim")
    for s in ax.spines.values():
        s.set_visible(False)


def _scatter_by(ax, emb, values, colors, size, order=None):
    for pop in order or colors:
        m = values == pop
        if m.any():
            ax.scatter(emb[m, 0], emb[m, 1], s=size, color=colors[pop], lw=0,
                       rasterized=True)


def _legend(fig, ax, colors, present):
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=6, color=colors[p],
                   label=POP_NAMES.get(p, p) if p != UNMATCHED else "unmatched cluster")
        for p in colors if p in present
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5))


def fig_clusters(root, name, labels, clusters, out):
    gammas = sorted(clusters)
    colors = label_colors(labels)
    size = _point_size(len(labels))
    fig, axes = plt.subplots(len(gammas), 3, figsize=(11.5, 3.4 * len(gammas)))
    axes = np.atleast_2d(axes)
    for i, g in enumerate(gammas):
        emb = load_embedding(root, name, g)
        c = clusters[g]
        wrong = c["matched"] != labels
        ax0, ax1, ax2 = axes[i]
        _scatter_by(ax0, emb, labels, colors, size)
        ax0.set_title("γ = {:g} · reference labels".format(g), fontsize=9)
        _scatter_by(ax1, emb, c["matched"], colors, size)
        k_note = "" if c["hit_target"] else " (K missed)"
        ax1.set_title("fixed-K Leiden clusters · ARI {:.3f}{}".format(c["ari"], k_note), fontsize=9)
        ax2.scatter(emb[~wrong, 0], emb[~wrong, 1], s=size, color=NEUTRAL, alpha=0.5,
                    lw=0, rasterized=True)
        for pop in colors:
            m = wrong & (labels == pop)
            if m.any():
                ax2.scatter(emb[m, 0], emb[m, 1], s=size * 4, color=colors[pop],
                            edgecolor=INK, lw=0.4, zorder=3, rasterized=True)
        ax2.set_title("misassigned · {} of {} ({:.1%})".format(
            int(wrong.sum()), len(labels), wrong.mean()), fontsize=9)
        for ax in (ax0, ax1, ax2):
            _clean(ax)
        present = set(labels) | set(c["matched"])
        _legend(fig, ax2, colors, present)
    fig.suptitle(
        "{}: clusters found on each D_γ graph (own UMAP per γ; misassigned cells "
        "coloured by true population)".format(name),
        x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK,
    )
    fig.tight_layout()
    _save(fig, out / "fig10_clusters_{}.png".format(name))


def fig_fixed_layout(root, results, path):
    names = list(results)
    gammas = sorted(next(iter(results.values()))[1])
    fig, axes = plt.subplots(len(names), len(gammas),
                             figsize=(3.4 * len(gammas) + 1.6, 3.4 * len(names)))
    axes = np.atleast_2d(axes)
    for i, name in enumerate(names):
        labels, clusters = results[name]
        colors = label_colors(labels)
        size = _point_size(len(labels))
        base_emb = load_embedding(root, name, gammas[0])
        base = clusters[gammas[0]]["matched"]
        for j, g in enumerate(gammas):
            ax = axes[i, j]
            c = clusters[g]
            changed = c["matched"] != base
            stay = ~changed
            for pop in colors:
                m = stay & (c["matched"] == pop)
                if m.any():
                    ax.scatter(base_emb[m, 0], base_emb[m, 1], s=size, color=colors[pop],
                               alpha=0.35 if changed.any() and j else 1.0, lw=0,
                               rasterized=True)
            for pop in colors:
                m = changed & (c["matched"] == pop)
                if m.any():
                    ax.scatter(base_emb[m, 0], base_emb[m, 1], s=size * 5, color=colors[pop],
                               edgecolor=INK, lw=0.5, zorder=3, rasterized=True)
            if j == 0:
                title = "{} · γ = 0 · ARI {:.3f}".format(name, c["ari"])
            else:
                n = int(changed.sum())
                title = "γ = {:g} · ARI {:.3f} · {} cell{} changed".format(
                    g, c["ari"], n, "" if n == 1 else "s")
            ax.set_title(title, fontsize=9)
            _clean(ax)
        present = set().union(*(set(clusters[g]["matched"]) for g in gammas))
        _legend(fig, axes[i, -1], colors, present)
    fig.suptitle(
        "Fixed-K Leiden clusters at each γ, all drawn on the γ = 0 UMAP "
        "(outlined: cluster differs from γ = 0)",
        x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK,
    )
    fig.text(0.01, -0.01, "Colour = population the cell's cluster is matched to. "
             "Leiden seed {}, k = {}.".format(SEED, K), color=MUTED, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------- main


def save_clusters(results, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (labels, clusters) in results.items():
        base = clusters[min(clusters)]["matched"]
        for g, c in sorted(clusters.items()):
            np.savez_compressed(
                out_dir / "{}_gamma{:.2f}.npz".format(name, g),
                membership=c["membership"], matched_label=c["matched"], labels=labels,
            )
            rows.append(dict(
                dataset=name, gamma=g, seed=SEED, resolution=c["resolution"],
                hit_target=c["hit_target"], ari=c["ari"],
                misassigned=int((c["matched"] != labels).sum()),
                changed_vs_gamma0=int((c["matched"] != base).sum()),
                cells=len(labels),
            ))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "cluster_summary.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/gamma_next_steps"))
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Default: every dataset under <root>/experiment.")
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    parser.add_argument("--combined", nargs="+", default=list(FOCUS),
                        help="Datasets stacked in the combined fig11 (those run only).")
    args = parser.parse_args()
    if 0.0 not in args.gammas:
        parser.error("--gammas must include 0 (the reference layout)")
    if args.datasets is None:
        args.datasets = sorted(
            d.name for d in (args.root / "experiment").iterdir()
            if (d / "candidate_pool.npz").exists())
    out = args.root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.datasets:
        results[name] = cluster_dataset(args.root / "experiment", name, sorted(args.gammas))
        print("clustered", name, flush=True)
    summary = save_clusters(results, args.root / "clusters")
    print(summary.to_string(index=False))
    for name, (labels, clusters) in results.items():
        fig_clusters(args.root, name, labels, clusters, out)
        fig_fixed_layout(args.root, {name: (labels, clusters)},
                         out / "fig11_cluster_changes_{}.png".format(name))
    combined = {n: results[n] for n in args.combined if n in results}
    if len(combined) > 1:
        fig_fixed_layout(args.root, combined, out / "fig11_cluster_changes_fixed_layout.png")


if __name__ == "__main__":
    main()
