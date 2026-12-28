#!/usr/bin/env python3
"""Downstream developmental stage trajectory and pathway enrichment analysis for postnatal PFC decoding:
1. Five-stage developmental kinetics (Neonatal -> Infancy -> Childhood -> Adolescence -> Adult)
   across cortical lineages.
2. GENCODE v28lift37 protein-coding gene-body trajectories across excitatory, oligodendrocyte, and interneuron lineages.
3. Pathway enrichment against the exact evaluable panel background.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path(os.environ.get("SCMEREG_ROOT", Path(__file__).resolve().parents[2]))
BIO = ROOT / "biology_herring/results"
OUT = BIO / "deep_biology"

STAGES = ["Neonatal", "Infancy", "Childhood", "Adolescence", "Adult"]


def load_gencode_protein_coding() -> tuple[dict[str, str], dict[str, str]]:
    """Return (stable_ensg -> gene_type, stable_ensg -> gene_name) from GENCODE v28lift37."""
    gtf = ROOT / "data/gse140493/annotations/gencode.v28lift37.annotation.gtf.gz"
    gtype: dict[str, str] = {}
    gname: dict[str, str] = {}
    re_id = re.compile(r'gene_id "([^"]+)"')
    re_type = re.compile(r'gene_type "([^"]+)"')
    re_name = re.compile(r'gene_name "([^"]+)"')
    with gzip.open(gtf, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attr = parts[8]
            m_id = re_id.search(attr)
            if not m_id:
                continue
            st = m_id.group(1).split(".")[0]
            m_t = re_type.search(attr)
            m_n = re_name.search(attr)
            if m_t:
                gtype[st] = m_t.group(1)
            if m_n:
                gname[st] = m_n.group(1)
    return gtype, gname


def stable_ensg(fid: str) -> str:
    s = str(fid)
    if "::" in s:
        s = s.split("::", 1)[1]
    return s.split(".")[0]


def run_gprofiler(query_ensg: list[str], bg_ensg: list[str], label: str) -> pd.DataFrame:
    """Query official g:Profiler REST API with exact custom background and FDR <= 0.05."""
    payload = {
        "organism": "hsapiens",
        "query": sorted(set(query_ensg)),
        "background": sorted(set(bg_ensg)),
        "domain_scope": "custom",
        "sources": ["GO:BP", "GO:CC", "GO:MF", "KEGG", "REAC"],
        "significance_threshold_method": "fdr",
        "user_threshold": 0.05,
        "all_results": False,
        "ordered": False,
        "no_evidences": False,
    }
    req = urllib.request.Request(
        "https://biit.cs.ut.ee/gprofiler/api/gost/profile/",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "scMeReg-Analysis/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        rows = []
        for item in res.get("result", []):
            rows.append({
                "analysis": label,
                "source": item.get("source"),
                "native": item.get("native"),
                "name": item.get("name"),
                "p_value": item.get("p_value"),
                "term_size": item.get("term_size"),
                "query_size": item.get("query_size"),
                "intersection_size": item.get("intersection_size"),
                "effective_domain_size": item.get("effective_domain_size"),
                "precision": item.get("precision"),
                "recall": item.get("recall"),
            })
        df = pd.DataFrame(rows)
        if len(df):
            df = df.sort_values("p_value")
        return df
    except Exception as e:
        print(f"  [WARN] g:Profiler failed for {label}: {e}", flush=True)
        return pd.DataFrame()


def compute_trajectories(
    meta: pd.DataFrame,
    mat: np.ndarray,
    fids: np.ndarray,
    clust: str,
) -> pd.DataFrame:
    """Compute donor-level age Spearman rho, FDR, and stage means for one cell type."""
    idx = np.flatnonzero(meta["major_clust"].to_numpy() == clust)
    sub_m = meta.iloc[idx].reset_index(drop=True)
    ages = sub_m["numerical_age"].to_numpy(dtype=np.float64)
    stages = sub_m["stage_id"].to_numpy(dtype=str)
    X = mat[idx].astype(np.float64)

    inf_mask = np.isin(stages, ["Neonatal", "Infancy"])
    ad_mask = stages == "Adult"

    n_feat = X.shape[1]
    rhos = np.zeros(n_feat, dtype=np.float64)
    pvals = np.ones(n_feat, dtype=np.float64)
    for j in range(n_feat):
        col = X[:, j]
        if np.std(col) < 1e-10:
            continue
        r, p = spearmanr(ages, col)
        rhos[j] = r
        pvals[j] = p
    fdr = multipletests(pvals, method="fdr_bh")[1]

    df = pd.DataFrame({
        "feature_id": fids.astype(str),
        "spearman_rho": rhos,
        "pvalue": pvals,
        "fdr": fdr,
        "mean_infant": X[inf_mask].mean(axis=0),
        "mean_adult": X[ad_mask].mean(axis=0),
        "delta_adult_minus_infant": X[ad_mask].mean(axis=0) - X[inf_mask].mean(axis=0),
    })
    for st in STAGES:
        sm = stages == st
        if np.any(sm):
            df[f"mean_{st}"] = X[sm].mean(axis=0)
    return df


def main() -> None:
    global ROOT, BIO, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root containing data/ and biology_herring/.")
    parser.add_argument("--results-dir", type=Path, default=None, help="Directory holding herring_postnatal_donor_cluster_predictions.npz.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <results-dir>/deep_biology).")
    args = parser.parse_args()

    ROOT = args.root.resolve()
    BIO = args.results_dir.resolve() if args.results_dir else (ROOT / "biology_herring/results")
    OUT = args.output_dir.resolve() if args.output_dir else (BIO / "deep_biology")
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== Postnatal PFC Stage Trajectory and Pathway Enrichment Analysis ===", flush=True)
    meta = pd.read_csv(BIO / "herring_postnatal_donor_cluster_meta.csv")
    npz = np.load(BIO / "herring_postnatal_donor_cluster_predictions.npz", allow_pickle=True)
    gtype, gname = load_gencode_protein_coding()
    print(f"Loaded GENCODE v28lift37: {len(gtype)} genes ({sum(v == 'protein_coding' for v in gtype.values())} protein_coding)", flush=True)

    # 1. 5-Stage Developmental Timing Kinetics on enhancer_mCG
    enh_mat = npz["enhancer_mCG"]
    enh_ids = npz["enhancer_mCG_ids"]
    kinetics_rows = []

    target_clusters = ["Oligo", "L2-3_CUX2", "L5-6_THEMIS", "L4_RORB", "L5-6_TLE4", "PV", "VIP", "SST", "Astro"]
    for cl in target_clusters:
        tr = compute_trajectories(meta, enh_mat, enh_ids, cl)
        dem = tr[(tr["fdr"] < 0.05) & (tr["delta_adult_minus_infant"] < -0.02)]
        hyp = tr[(tr["fdr"] < 0.05) & (tr["delta_adult_minus_infant"] > 0.02)]

        # Track subsets: (a) all enhancers, (b) FDR<0.05 demethylating enhancers, (c) FDR<0.05 hypermethylating enhancers
        subsets = [
            ("all_enhancers", tr),
            ("demeth_fdr05_d02", dem),
            ("hyper_fdr05_d02", hyp),
        ]
        for sname, sub_df in subsets:
            if len(sub_df) < 20:
                continue
            vals = {st: float(sub_df[f"mean_{st}"].mean()) for st in STAGES if f"mean_{st}" in sub_df.columns}
            neo = vals.get("Neonatal", np.nan)
            adu = vals.get("Adult", np.nan)
            span = adu - neo
            row = {
                "major_clust": cl,
                "subset": sname,
                "n_regions": int(len(sub_df)),
                "span_adult_minus_neonatal": span,
            }
            for st in STAGES:
                v = vals.get(st, np.nan)
                row[f"mean_{st}"] = v
                row[f"pct_complete_{st}"] = (v - neo) / span * 100.0 if (np.isfinite(span) and abs(span) > 1e-4) else np.nan
            kinetics_rows.append(row)

    df_kin = pd.DataFrame(kinetics_rows)
    df_kin.to_csv(OUT / "POSTNATAL_5STAGE_ENHANCER_KINETICS.csv", index=False)

    print("\n=== 1. 5-STAGE ENHANCER DEMETHYLATION KINETICS (% of Neonatal->Adult Remodeling Completed) ===")
    dem_kin = df_kin[df_kin["subset"] == "demeth_fdr05_d02"][[
        "major_clust", "n_regions", "span_adult_minus_neonatal",
        "pct_complete_Infancy", "pct_complete_Childhood", "pct_complete_Adolescence",
        "mean_Neonatal", "mean_Infancy", "mean_Childhood", "mean_Adolescence", "mean_Adult",
    ]].sort_values("span_adult_minus_neonatal")
    print(dem_kin.round(3).to_string(index=False))

    print("\n=== PV BIDIRECTIONAL REMODELING KINETICS (Demeth vs Hyper) ===")
    print(df_kin[(df_kin["major_clust"] == "PV") & (df_kin["subset"] != "all_enhancers")][[
        "subset", "n_regions", "span_adult_minus_neonatal",
        "pct_complete_Infancy", "pct_complete_Childhood", "pct_complete_Adolescence",
    ]].round(3).to_string(index=False))

    # 2. Exact Protein-Coding Gene Body & Promoter Trajectories + g:Profiler Enrichment
    gb_mat = npz["gene_body_mCG"]
    gb_ids = npz["gene_body_mCG_ids"]
    pr_mat = npz["promoter_mCG"]
    pr_ids = npz["promoter_mCG_ids"]

    enrich_all = []
    for cl in ["L2-3_CUX2", "Oligo", "L4_RORB", "PV"]:
        tr_gb = compute_trajectories(meta, gb_mat, gb_ids, cl)
        tr_gb["ensg"] = [stable_ensg(x) for x in tr_gb["feature_id"]]
        tr_gb["gene_type"] = [gtype.get(e, "unknown") for e in tr_gb["ensg"]]
        tr_gb["gene_name"] = [gname.get(e, e) for e in tr_gb["ensg"]]

        pc_gb = tr_gb[tr_gb["gene_type"] == "protein_coding"].copy()
        pc_gb.to_csv(OUT / f"{cl}_protein_coding_gene_body_mCG.csv", index=False)

        bg_pc = pc_gb["ensg"].unique().tolist()
        dem_pc = pc_gb[(pc_gb["fdr"] < 0.05) & (pc_gb["delta_adult_minus_infant"] <= -0.05)].sort_values("delta_adult_minus_infant")
        hyp_pc = pc_gb[(pc_gb["fdr"] < 0.05) & (pc_gb["delta_adult_minus_infant"] >= 0.03)].sort_values("delta_adult_minus_infant", ascending=False)

        print(f"\n=== 2. {cl} PROTEIN-CODING GENE BODY mCG (total PC={len(bg_pc)}, demeth<=-0.05={len(dem_pc)}, hyper>=+0.03={len(hyp_pc)}) ===")
        print("  Top 15 Demethylating Protein-Coding Genes:")
        print(dem_pc.head(15)[["gene_name", "mean_infant", "mean_adult", "delta_adult_minus_infant", "spearman_rho", "fdr"]].round(4).to_string(index=False))
        if len(hyp_pc):
            print("  Top 10 Hypermethylating Protein-Coding Genes:")
            print(hyp_pc.head(10)[["gene_name", "mean_infant", "mean_adult", "delta_adult_minus_infant", "spearman_rho", "fdr"]].round(4).to_string(index=False))

        if len(dem_pc) >= 15:
            edf = run_gprofiler(dem_pc["ensg"].tolist(), bg_pc, f"{cl}_gene_body_demeth_pc")
            if len(edf):
                enrich_all.append(edf)
                print(f"  g:Profiler Top 8 Enriched Pathways ({cl} demeth PC, n={len(edf)} total FDR<=0.05):")
                print(edf.head(8)[["source", "name", "p_value", "intersection_size", "term_size"]].to_string(index=False))

        # Also check promoter_mCG protein-coding enrichment for L2-3_CUX2 & Oligo
        if cl in ("L2-3_CUX2", "Oligo"):
            tr_pr = compute_trajectories(meta, pr_mat, pr_ids, cl)
            tr_pr["ensg"] = [stable_ensg(x) for x in tr_pr["feature_id"]]
            tr_pr["gene_type"] = [gtype.get(e, "unknown") for e in tr_pr["ensg"]]
            tr_pr["gene_name"] = [gname.get(e, e) for e in tr_pr["ensg"]]
            pc_pr = tr_pr[tr_pr["gene_type"] == "protein_coding"].copy()
            pc_pr.to_csv(OUT / f"{cl}_protein_coding_promoter_mCG.csv", index=False)
            dem_pr = pc_pr[(pc_pr["fdr"] < 0.05) & (pc_pr["delta_adult_minus_infant"] <= -0.04)]
            if len(dem_pr) >= 15:
                edf_p = run_gprofiler(dem_pr["ensg"].tolist(), pc_pr["ensg"].unique().tolist(), f"{cl}_promoter_demeth_pc")
                if len(edf_p):
                    enrich_all.append(edf_p)
                    print(f"  g:Profiler Top 6 Promoter Demeth Pathways ({cl}, n={len(edf_p)}):")
                    print(edf_p.head(6)[["source", "name", "p_value", "intersection_size", "term_size"]].to_string(index=False))

    if enrich_all:
        df_e = pd.concat(enrich_all, ignore_index=True)
        df_e.to_csv(OUT / "HERRING_PROTEIN_CODING_GPROFILER_ENRICHMENT.csv", index=False)
        print(f"\nSaved {len(df_e)} significant g:Profiler pathways to {OUT / 'HERRING_PROTEIN_CODING_GPROFILER_ENRICHMENT.csv'}", flush=True)

    # 3. Check exact focal-gene-exclusion correlation for ALL key protein-coding candidates if present in focal_excl_f0
    if "gene_body_mCG_focal_excl_f0" in npz:
        print("\n=== 3. Checking saved focal-gene-exclusion predictions (fold 0) ===", flush=True)
        gb_f0_excl = npz["gene_body_mCG_focal_excl_f0"]
        idx_cux = np.flatnonzero(meta["major_clust"].to_numpy() == "L2-3_CUX2")
        for gsym in ["EGR1", "ARC", "CAMK2A", "MEF2C", "CUX2", "SLC6A1", "CBARP", "GRIN2A", "SHANK3", "SYN1", "BDNF", "DLG4"]:
            hits = [i for i, x in enumerate(gb_ids) if gname.get(stable_ensg(x)) == gsym]
            for h in hits:
                v_full = gb_mat[idx_cux, h]
                v_excl = gb_f0_excl[idx_cux, h]
                r_corr = float(np.corrcoef(v_full, v_excl)[0, 1]) if np.std(v_excl) > 1e-8 else np.nan
                print(f"  L2-3_CUX2 gene_body {gsym:8s} ({gb_ids[h]}): corr(full_ens, focal_excl_f0) = {r_corr:.4f}")


if __name__ == "__main__":
    main()
