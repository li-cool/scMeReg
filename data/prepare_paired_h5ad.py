#!/usr/bin/env python3
"""Build a unified scMeReg paired RNA + regional DNA methylation H5AD file.

Input layout
------------
- RNA count AnnData (`--rna-h5ad`): raw non-negative integer counts (cells x genes) in `.X`
  with unique `obs_names` (cell IDs) and unique `var_names` (gene IDs).
- Region annotation table (`--regions-tsv`): tab-separated file with required columns
  `block` (`promoter`, `gene_body`, `enhancer`), `region_id`, plus optional `gene_id`,
  `chrom`, `start`, `end`.
- Sparse regional methylation count blocks (`--methylation-dir`):
  - Paired CSR count matrices `<block>_<context>_mc.npz` and `<block>_<context>_cov.npz`
    satisfying exact shape `(n_cells, n_block_regions)`, finite non-negative integer counts,
    and `0 <= mC <= coverage` at every entry (preserving `C > 0, M = 0` separately from `C = 0`).
  - Cell ID alignment manifest: `<block>_<context>_cell_ids.{txt,npy}` or shared
    `cell_ids.{txt,npy}` inside `--methylation-dir`, matching `rna_adata.obs_names` in exact order.
  - Region ID alignment manifest: `<block>_<context>_region_ids.{txt,npy}` or
    `<block>_region_ids.{txt,npy}` inside `--methylation-dir`, matching the ordered `region_id`
    entries of `block` in `--regions-tsv`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

BLOCKS = ("gene_body", "promoter", "enhancer")
CONTEXTS = ("mCG", "mCH")


def _load_id_list(candidates: list[Path], kind: str) -> list[str]:
    """Load an ordered sequence of string IDs from the first existing `.npy` or `.txt`/`.tsv` file."""
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix == ".npy":
            values = [str(x) for x in np.load(path, allow_pickle=False).ravel().tolist()]
        else:
            values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not values:
            raise ValueError(f"Empty {kind} file: {path}")
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate entries detected in {kind} file: {path}")
        return values
    expected = ", ".join(p.name for p in candidates)
    raise FileNotFoundError(
        f"Missing required {kind} alignment file (searched: {expected}). "
        f"Provide explicit ID files to guarantee row/column pairing integrity."
    )


def _validate_integer_csr(matrix: sparse.spmatrix, name: str) -> sparse.csr_matrix:
    """Return a canonical CSR matrix after verifying finite non-negative integer counts."""
    mat = sparse.csr_matrix(matrix, copy=True)
    mat.sum_duplicates()
    mat.eliminate_zeros()
    mat.sort_indices()
    if mat.nnz:
        data = mat.data
        if not np.isfinite(data).all():
            raise ValueError(f"{name} contains non-finite values.")
        if float(data.min()) < 0.0:
            raise ValueError(f"{name} contains negative counts (min={float(data.min())}).")
        if np.issubdtype(data.dtype, np.floating) and not np.allclose(data, np.round(data), atol=0.0, rtol=0.0):
            raise ValueError(f"{name} must contain integer counts, found fractional values.")
        if float(data.max()) > np.iinfo(np.int32).max:
            raise ValueError(f"{name} exceeds int32 range.")
    return mat.astype(np.int32)


def validate_methylation_pair(
    mc: sparse.spmatrix,
    cov: sparse.spmatrix,
    *,
    expected_shape: tuple[int, int],
    layer_prefix: str,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Validate exact shape, non-negative integer counts, and 0 <= mC <= coverage."""
    mc_csr = _validate_integer_csr(mc, f"{layer_prefix}_mc")
    cov_csr = _validate_integer_csr(cov, f"{layer_prefix}_cov")
    if mc_csr.shape != expected_shape or cov_csr.shape != expected_shape:
        raise ValueError(
            f"Shape mismatch for {layer_prefix}: expected {expected_shape}, "
            f"got mc={mc_csr.shape}, cov={cov_csr.shape}."
        )
    diff = (cov_csr.astype(np.int64) - mc_csr.astype(np.int64)).tocsr()
    if diff.nnz and int(diff.data.min()) < 0:
        bad = int((diff.data < 0).sum())
        raise ValueError(
            f"Invalid methylation counts in {layer_prefix}: {bad} entries have mC > coverage "
            f"(minimum coverage - mC = {int(diff.data.min())})."
        )
    return mc_csr, cov_csr


def build_var_table(genes: list[str], regions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Assemble unified var metadata and slice offsets for RNA and regional blocks."""
    required_cols = {"block", "region_id"}
    missing_cols = required_cols.difference(regions.columns)
    if missing_cols:
        raise ValueError(f"regions TSV is missing required columns: {sorted(missing_cols)}")
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate RNA gene IDs detected in input AnnData.")
    unknown_blocks = set(regions["block"].astype(str).unique()).difference(BLOCKS)
    if unknown_blocks:
        raise ValueError(f"Unsupported region block(s) in regions TSV: {sorted(unknown_blocks)}")

    gene_body_rows = regions.loc[regions["block"] == "gene_body"]
    if "gene_id" in regions.columns and len(gene_body_rows):
        indexed = gene_body_rows.drop_duplicates("gene_id").set_index("gene_id")
        rna = indexed.reindex(genes).reset_index().fillna("")
        if "index" in rna.columns and "gene_id" not in rna.columns:
            rna = rna.rename(columns={"index": "gene_id"})
    else:
        rna = pd.DataFrame({"gene_id": genes})
    rna["block"] = "rna"
    rna["region_id"] = ""
    rna["feature_id"] = [f"rna::{g}" for g in genes]

    frames = [rna]
    offset = len(rna)
    slices: dict[str, dict[str, int]] = {"rna": {"start": 0, "end": offset}}
    for block in BLOCKS:
        sub = regions.loc[regions["block"] == block].copy()
        if len(sub) == 0:
            continue
        reg_ids = sub["region_id"].astype(str)
        if (reg_ids == "").any():
            raise ValueError(f"Empty region_id detected in block '{block}'.")
        if reg_ids.duplicated().any():
            raise ValueError(f"Duplicate region_id entries detected in block '{block}'.")
        sub["feature_id"] = block + "::" + reg_ids
        frames.append(sub)
        slices[block] = {"start": offset, "end": offset + len(sub)}
        offset += len(sub)

    var = pd.concat(frames, ignore_index=True)
    var["feature_type"] = np.where(var["block"] == "rna", "rna", "methylation")
    var["region_type"] = var["block"]
    for col in ("start", "end"):
        if col in var.columns:
            var[col] = pd.to_numeric(var[col], errors="coerce").fillna(-1).astype("int64")
    var = var.set_index("feature_id", drop=False)
    if not var.index.is_unique:
        raise ValueError("Duplicate feature_id entries detected while building H5AD.")
    return var, slices


def write_csr_layer(
    parent: h5py.Group,
    name: str,
    mat: sparse.csr_matrix,
    full_cols: int,
    col_offset: int,
    block_width: int,
) -> None:
    """Write a block-aligned CSR count matrix into an H5AD layers group."""
    if mat.shape[1] != block_width:
        raise ValueError(f"Layer {name} width {mat.shape[1]} != block width {block_width}.")
    if col_offset + block_width > full_cols:
        raise ValueError(f"Layer {name} exceeds unified feature dimension {full_cols}.")
    if mat.nnz and (int(mat.indices.min()) < 0 or int(mat.indices.max()) >= block_width):
        raise ValueError(f"Layer {name} column indices out of block bounds [0, {block_width}).")
    grp = parent.create_group(name)
    grp.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": (mat.shape[0], full_cols)})
    grp.create_dataset("data", data=mat.data, dtype="int32", compression="lzf")
    grp.create_dataset("indices", data=mat.indices.astype(np.int32) + np.int32(col_offset), dtype="int32", compression="lzf")
    grp.create_dataset("indptr", data=mat.indptr.astype(np.int64), dtype="int64")


def build_paired_h5ad(
    rna_h5ad: Path,
    regions_tsv: Path,
    methylation_dir: Path,
    output: Path,
    *,
    assembly: str = "GRCh38",
) -> dict[str, object]:
    """Validate all inputs and atomically write a paired scMeReg H5AD file."""
    rna_adata = ad.read_h5ad(rna_h5ad)
    rna_cell_ids = [str(x) for x in rna_adata.obs_names.tolist()]
    if len(set(rna_cell_ids)) != len(rna_cell_ids):
        raise ValueError("Duplicate cell IDs detected in RNA AnnData obs_names.")
    rna_counts = _validate_integer_csr(rna_adata.X, "RNA .X")

    regions = pd.read_csv(regions_tsv, sep="\t", keep_default_na=False)
    var, slices = build_var_table([str(x) for x in rna_adata.var_names.tolist()], regions)

    # Validate every methylation block BEFORE touching disk.
    validated_layers: list[tuple[str, sparse.csr_matrix, sparse.csr_matrix, int, int]] = []
    for block in BLOCKS:
        if block not in slices:
            for ctx in CONTEXTS:
                for suffix in ("mc", "cov"):
                    orphan = methylation_dir / f"{block}_{ctx}_{suffix}.npz"
                    if orphan.is_file():
                        raise ValueError(f"Found methylation matrix {orphan.name} for block '{block}' absent from regions TSV.")
            continue
        col_offset = int(slices[block]["start"])
        block_width = int(slices[block]["end"] - slices[block]["start"])
        expected_region_ids = regions.loc[regions["block"] == block, "region_id"].astype(str).tolist()
        for ctx in CONTEXTS:
            mc_path = methylation_dir / f"{block}_{ctx}_mc.npz"
            cov_path = methylation_dir / f"{block}_{ctx}_cov.npz"
            if mc_path.is_file() != cov_path.is_file():
                raise FileNotFoundError(
                    f"Incomplete methylation count pair for {block}_{ctx}: "
                    f"mc_exists={mc_path.is_file()}, cov_exists={cov_path.is_file()}."
                )
            if not mc_path.is_file():
                continue

            meth_cell_ids = _load_id_list(
                [
                    methylation_dir / f"{block}_{ctx}_cell_ids.npy",
                    methylation_dir / f"{block}_{ctx}_cell_ids.txt",
                    methylation_dir / "cell_ids.npy",
                    methylation_dir / "cell_ids.txt",
                ],
                f"{block}_{ctx} cell_ids",
            )
            if meth_cell_ids != rna_cell_ids:
                if set(meth_cell_ids) == set(rna_cell_ids):
                    raise ValueError(
                        f"Cell ID order mismatch for {block}_{ctx}: methylation rows do not match RNA obs_names order."
                    )
                raise ValueError(f"Cell ID set mismatch between RNA obs_names and {block}_{ctx} cell_ids.")

            meth_region_ids = _load_id_list(
                [
                    methylation_dir / f"{block}_{ctx}_region_ids.npy",
                    methylation_dir / f"{block}_{ctx}_region_ids.txt",
                    methylation_dir / f"{block}_region_ids.npy",
                    methylation_dir / f"{block}_region_ids.txt",
                ],
                f"{block}_{ctx} region_ids",
            )
            if meth_region_ids != expected_region_ids:
                if set(meth_region_ids) == set(expected_region_ids):
                    raise ValueError(
                        f"Region ID order mismatch for {block}_{ctx}: methylation columns do not match regions TSV order."
                    )
                raise ValueError(f"Region ID set mismatch between regions TSV and {block}_{ctx} region_ids.")

            mc_csr, cov_csr = validate_methylation_pair(
                sparse.load_npz(mc_path),
                sparse.load_npz(cov_path),
                expected_shape=(rna_adata.n_obs, block_width),
                layer_prefix=f"{block}_{ctx}",
            )
            validated_layers.append((f"{block}_{ctx}", mc_csr, cov_csr, col_offset, block_width))

    if not validated_layers:
        raise ValueError(f"No valid methylation count pairs found in {methylation_dir}.")

    pad = sparse.csr_matrix((rna_adata.n_obs, len(var) - rna_adata.n_vars), dtype=np.int32)
    full_x = sparse.hstack([rna_counts, pad], format="csr")
    adata = ad.AnnData(
        X=full_x,
        obs=rna_adata.obs.copy(),
        var=var,
        uns={"block_slices": slices, "assembly": assembly},
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    try:
        adata.write_h5ad(partial, compression="lzf")
        with h5py.File(partial, "r+") as handle:
            layers = handle.require_group("layers")
            for prefix, mc_csr, cov_csr, col_offset, block_width in validated_layers:
                write_csr_layer(layers, f"{prefix}_mc", mc_csr, len(var), col_offset, block_width)
                write_csr_layer(layers, f"{prefix}_cov", cov_csr, len(var), col_offset, block_width)
        partial.replace(output)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise

    return {
        "output": str(output),
        "n_cells": int(adata.n_obs),
        "n_total_features": int(len(var)),
        "views": [prefix for prefix, *_ in validated_layers],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rna-h5ad", required=True, type=Path, help="Input AnnData with raw integer RNA counts in .X.")
    parser.add_argument("--regions-tsv", required=True, type=Path, help="Region metadata TSV (block, region_id, gene_id, chrom, start, end).")
    parser.add_argument("--methylation-dir", required=True, type=Path, help="Directory with <block>_<context>_{mc,cov}.npz and ID alignment files.")
    parser.add_argument("--output", required=True, type=Path, help="Output paired H5AD file path.")
    parser.add_argument("--assembly", default="GRCh38", help="Genome assembly tag stored in .uns['assembly'].")
    args = parser.parse_args()

    summary = build_paired_h5ad(
        args.rna_h5ad,
        args.regions_tsv,
        args.methylation_dir,
        args.output,
        assembly=args.assembly,
    )
    print(
        f"Wrote paired scMeReg H5AD to {summary['output']} "
        f"(cells={summary['n_cells']}, total_features={summary['n_total_features']}, views={summary['views']})"
    )


if __name__ == "__main__":
    main()
