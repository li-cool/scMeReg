"""Evaluate clustering concordance (ARI, NMI, AMI, FMI, ACC) and optional scIB metrics from a joint embedding."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)

SEEDS = (0, 1, 2, 3, 4)


def clustering_scores(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    _, y = np.unique(truth, return_inverse=True)
    _, p = np.unique(prediction, return_inverse=True)
    counts = np.zeros((y.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(counts, (y, p), 1)
    rows, cols = linear_sum_assignment(-counts)
    return {
        "ARI": float(adjusted_rand_score(y, p)),
        "NMI": float(normalized_mutual_info_score(y, p, average_method="arithmetic")),
        "AMI": float(adjusted_mutual_info_score(y, p)),
        "FMI": float(fowlkes_mallows_score(y, p)),
        "ACC": float(counts[rows, cols].sum() / len(y)),
    }


def scib_scores(latent: np.ndarray, meta: pd.DataFrame, label_key: str, batch_key: str) -> dict[str, float]:
    import anndata as ad
    import scanpy as sc
    import scib
    from scipy import sparse

    obs = meta[[label_key, batch_key]].astype("category").copy()
    adata = ad.AnnData(sparse.csr_matrix((len(obs), 1)), obs=obs)
    adata.obsm["X_emb"] = latent
    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_emb", metric="euclidean", random_state=0)
    lisi = dict(type_="knn", k0=90, scale=True, subsample=None, n_cores=1, verbose=False)
    return {
        "label_asw": float(scib.me.silhouette(adata, label_key=label_key, embed="X_emb", scale=True)),
        "clisi": float(scib.me.clisi_graph(adata, label_key=label_key, **lisi)),
        "batch_asw": float(
            scib.me.silhouette_batch(adata, batch_key=batch_key, label_key=label_key, embed="X_emb", scale=True, verbose=False)
        ),
        "ilisi": float(scib.me.ilisi_graph(adata, batch_key=batch_key, **lisi)),
        "graph_connectivity": float(scib.me.graph_connectivity(adata, label_key=label_key)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding", required=True, type=Path, help="Latent embedding `.npy` file (n_cells x latent_dim).")
    parser.add_argument("--metadata", required=True, type=Path, help="Cell metadata TSV/CSV aligned to embedding row order.")
    parser.add_argument("--label-key", required=True, help="Column name of ground-truth cell labels.")
    parser.add_argument("--batch-key", default="plate_pair", help="Batch column name for optional scIB batch metrics.")
    parser.add_argument("--with-scib", action="store_true", help="Compute scIB biological conservation and batch mixing metrics.")
    parser.add_argument("--output-csv", type=Path, help="Optional CSV path to save summary metrics.")
    args = parser.parse_args()

    latent = np.load(args.embedding, allow_pickle=False).astype(np.float64)
    sep = "\t" if args.metadata.name.endswith((".tsv", ".tsv.gz")) else ","
    meta = pd.read_csv(args.metadata, sep=sep)
    if len(meta) != len(latent):
        raise ValueError(f"Row count mismatch: embedding={len(latent)} vs metadata={len(meta)}")

    truth = meta[args.label_key].astype(str).to_numpy()
    n_clusters = len(np.unique(truth))
    repeats = []
    for seed in SEEDS:
        pred = KMeans(n_clusters=n_clusters, n_init=50, algorithm="lloyd", random_state=seed).fit_predict(latent)
        repeats.append(clustering_scores(truth, pred))
    rep_df = pd.DataFrame(repeats)
    summary = rep_df.mean().to_dict()

    if args.with_scib:
        scib_vals = scib_scores(latent, meta, args.label_key, args.batch_key)
        summary.update(scib_vals)
        bio = float(np.mean([scib_vals["label_asw"], scib_vals["clisi"], summary["NMI"]]))
        batch = float(np.mean([scib_vals["batch_asw"], scib_vals["ilisi"], scib_vals["graph_connectivity"]]))
        summary["bio_conservation"] = bio
        summary["batch_correction"] = batch
        summary["scib_total"] = 0.5 * (bio + batch)

    out_df = pd.DataFrame([summary])
    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.output_csv, index=False)
    print(out_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
