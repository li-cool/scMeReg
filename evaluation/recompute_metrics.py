"""Recompute manuscript integration metrics from the original latent coordinates."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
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
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "evaluation/integration/tables"
INDEX = ROOT / "data/benchmark"
CLUSTER = ["ARI", "NMI", "AMI", "FMI", "ACC"]
BIO = ["label_asw", "clisi", "kmeans_nmi"]
BATCH = ["batch_asw", "ilisi", "graph_connectivity"]
SEEDS = (0, 1, 2, 3, 4)


def checked_array(path, sha256):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Input hash mismatch: {path}")
    return np.load(path, allow_pickle=False)


def clustering_scores(truth, prediction):
    _, y = np.unique(truth, return_inverse=True)
    _, p = np.unique(prediction, return_inverse=True)
    counts = np.zeros((y.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(counts, (y, p), 1)
    rows, cols = linear_sum_assignment(-counts)
    return {
        "ARI": adjusted_rand_score(y, p),
        "NMI": normalized_mutual_info_score(y, p, average_method="arithmetic"),
        "AMI": adjusted_mutual_info_score(y, p),
        "FMI": fowlkes_mallows_score(y, p),
        "ACC": counts[rows, cols].sum() / len(y),
    }


def scib_scores(latent, meta, label):
    import anndata as ad
    import scanpy as sc
    import scib
    from scipy import sparse

    if scib.__version__ != "1.1.5":
        raise ValueError("Use scIB 1.1.5 for the published graph metrics.")
    obs = meta.set_index("cell_id").astype("category")
    adata = ad.AnnData(sparse.csr_matrix((len(obs), 1)), obs=obs)
    adata.obsm["X_emb"] = latent
    sc.pp.neighbors(adata, n_neighbors=15, use_rep="X_emb", metric="euclidean", random_state=0)
    lisi = dict(type_="knn", k0=90, scale=True, subsample=None, n_cores=1, verbose=False)
    values = {
        "label_asw": scib.me.silhouette(adata, label_key=label, embed="X_emb", scale=True),
        "clisi": scib.me.clisi_graph(adata, label_key=label, **lisi),
        "batch_asw": scib.me.silhouette_batch(
            adata, batch_key="plate_pair", label_key=label, embed="X_emb", scale=True, verbose=False
        ),
        "ilisi": scib.me.ilisi_graph(adata, batch_key="plate_pair", **lisi),
        "graph_connectivity": scib.me.graph_connectivity(adata, label_key=label),
    }
    if not all(np.isfinite(value) and 0 <= value <= 1 for value in values.values()):
        raise ValueError("Invalid scIB scores.")
    return values


def load_inputs(dataset, level):
    if dataset == "PBMC":
        index = pd.read_csv(INDEX / "PBMC_INPUT_EMBEDDINGS.csv")
        row = index.iloc[0]
        ids = checked_array(ROOT / row.cell_ids_path, row.cell_ids_sha256).astype(str)
        meta = pd.read_csv(ROOT / "local_assets/pbmc/umap.csv.gz", dtype={"cell_id": str})
        meta = meta.set_index("cell_id").loc[ids].reset_index()
        return index, meta, ids, "seekgene_rna_cluster", "PBMC_RNA11_clustering_repeats.csv"

    index = pd.read_csv(INDEX / "GSE_INPUT_EMBEDDINGS.csv")
    meta = pd.read_csv(TABLES / "GSE_cell_metadata.tsv.gz", sep="\t")
    ids = np.load(INDEX / "GSE_embedding_cell_ids.npy", allow_pickle=False).astype(str)
    return index, meta, ids, f"{level}_label", f"GSE_{level}_clustering_all_repeats.csv"


def check_rows(calculated, expected, keys, columns, tolerance):
    joined = calculated.merge(expected, on=keys, suffixes=("", "_reference"), validate="one_to_one")
    if len(joined) != len(calculated):
        raise ValueError(f"Missing matching reference rows for {keys}.")
    np.testing.assert_allclose(
        joined[columns].to_numpy(), joined[[f"{c}_reference" for c in columns]].to_numpy(),
        atol=tolerance, rtol=0,
    )


def decimal_mean(values):
    numbers = [Decimal(str(value)) for value in values]
    return float((sum(numbers) / len(numbers)).quantize(Decimal("0.00"), rounding=ROUND_HALF_UP))


def summarize(cluster, graph, with_scib):
    means = cluster.groupby(["method", "model_seed", "embedding_sha256"], as_index=False)[CLUSTER].mean()
    distinct = means.drop_duplicates(["method", "embedding_sha256"])
    summary = distinct.groupby("method", sort=False)[CLUSTER].mean().add_suffix("_mean")
    summary["n_distinct_embeddings"] = distinct.groupby("method").size()
    if with_scib:
        values = pd.DataFrame(graph).drop_duplicates(["method", "embedding_sha256"])
        for method, group in values.groupby("method", sort=False):
            raw = group[BIO + BATCH].mean()
            rounded = raw.apply(lambda value: decimal_mean([value]))
            for name, value in rounded.items():
                summary.loc[method, f"{name}_mean"] = value
            bio = decimal_mean(rounded[BIO])
            batch = decimal_mean(rounded[BATCH])
            summary.loc[method, ["bio_conservation_mean", "batch_correction_mean", "total_mean"]] = [
                bio, batch, decimal_mean([bio, batch])
            ]
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["GSE140493", "PBMC"], default="GSE140493")
    parser.add_argument("--level", choices=["major", "subtype", "rna_cluster11"])
    parser.add_argument("--method")
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--cluster-seed", type=int, choices=SEEDS)
    parser.add_argument("--with-scib", action="store_true", help="Also recompute Fig. 2c from the GSE latent coordinates.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/metrics")
    args = parser.parse_args()
    is_pbmc = args.dataset == "PBMC"
    level = args.level or ("rna_cluster11" if is_pbmc else "major")
    if is_pbmc != (level == "rna_cluster11"):
        parser.error("GSE supports major/subtype; PBMC supports rna_cluster11.")
    if args.with_scib and (is_pbmc or args.cluster_seed is not None):
        parser.error("--with-scib needs GSE and all five k-means seeds.")

    index, meta, ids, label, reference = load_inputs(args.dataset, level)
    if not np.array_equal(meta.cell_id.to_numpy(dtype=str), ids) or len(set(ids)) != len(ids):
        raise ValueError("Reference cell IDs and latent row order do not match.")
    if args.method is not None:
        index = index[index.method.eq(args.method)]
    if args.model_seed is not None:
        index = index[index.model_seed.eq(args.model_seed)]
    if index.empty:
        parser.error("No published embedding matches this selection.")
    truth = meta[label].to_numpy()
    seeds = SEEDS if args.cluster_seed is None else (args.cluster_seed,)
    cluster_rows, graph_rows, cache = [], [], {}
    with threadpool_limits(limits=2):
        for record in index.itertuples(index=False):
            path = ROOT / record.embedding_path
            latent = checked_array(path, record.embedding_sha256).astype(np.float64)
            if latent.ndim != 2 or len(latent) != len(ids) or not np.isfinite(latent).all():
                raise ValueError(f"Invalid latent matrix: {path}")
            key = (record.method, record.embedding_sha256)
            if key not in cache:
                scores = {}
                for seed in seeds:
                    prediction = KMeans(n_clusters=len(np.unique(truth)), n_init=50, algorithm="lloyd",
                                        random_state=seed).fit_predict(latent)
                    scores[seed] = clustering_scores(truth, prediction)
                graph = scib_scores(latent, meta, label) if args.with_scib else None
                cache[key] = scores, graph
            scores, graph = cache[key]
            identity = dict(method=record.method, model_seed=record.model_seed,
                            embedding_sha256=record.embedding_sha256, label_level=level)
            for seed, values in scores.items():
                cluster_rows.append(dict(identity, cluster_seed=seed, **values))
            if graph is not None:
                graph_rows.append(dict(identity, kmeans_nmi=np.mean([v["NMI"] for v in scores.values()]), **graph))

    cluster = pd.DataFrame(cluster_rows)
    keys = ["method", "model_seed", "label_level"]
    check_rows(cluster, pd.read_csv(TABLES / reference), keys + ["cluster_seed"], CLUSTER, 1e-10)
    summary = summarize(cluster, graph_rows, args.with_scib)
    if args.with_scib:
        graph = pd.DataFrame(graph_rows)
        bio = pd.read_csv(TABLES / "GSE_biological_per_model_seed.csv")
        batch = pd.read_csv(TABLES / "GSE_batch_per_model_seed.csv").query("batch_key == 'plate_pair'")
        check_rows(graph, bio, keys, BIO, 1e-6)
        check_rows(graph, batch, keys, BATCH, 1e-6)
        if args.model_seed is None:
            published = pd.read_csv(TABLES / "GSE_aggregate_scores.csv")
            published = published.loc[published.label_level.eq(level) & published.batch_key.eq("plate_pair")]
            check_rows(summary, published, ["method"],
                       [f"{k}_mean" for k in BIO + BATCH] +
                       ["bio_conservation_mean", "batch_correction_mean", "total_mean"], 1e-10)

    args.output.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.dataset}_{level}"
    cluster.to_csv(args.output / f"{prefix}_clustering_repeats.csv", index=False)
    summary.to_csv(args.output / f"{prefix}_summary.csv", index=False)
    if args.with_scib:
        graph.to_csv(args.output / f"{prefix}_scib_per_model_seed.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Verified {len(cluster)} clustering rows against the published source tables.")


if __name__ == "__main__":
    main()
