from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp


def _load_converter():
    script = Path(__file__).resolve().parents[1] / "data/prepare_paired_h5ad.py"
    spec = importlib.util.spec_from_file_location("prepare_paired_h5ad", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_valid_inputs(tmp_path: Path):
    rna = ad.AnnData(
        X=sp.csr_matrix(np.array([[2, 0], [1, 5]], dtype=np.int32)),
        obs=pd.DataFrame(index=["cell_1", "cell_2"]),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    rna_path = tmp_path / "rna.h5ad"
    rna.write_h5ad(rna_path)

    regions = pd.DataFrame(
        [
            {"block": "gene_body", "region_id": "gb_1", "gene_id": "G1", "chrom": "chr1", "start": 100, "end": 500},
            {"block": "promoter", "region_id": "pr_1", "gene_id": "G1", "chrom": "chr1", "start": 1, "end": 99},
            {"block": "promoter", "region_id": "pr_2", "gene_id": "G2", "chrom": "chr1", "start": 600, "end": 900},
        ]
    )
    regions_path = tmp_path / "regions.tsv"
    regions.to_csv(regions_path, sep="\t", index=False)

    mdir = tmp_path / "meth"
    mdir.mkdir()
    (mdir / "cell_ids.txt").write_text("cell_1\ncell_2\n", encoding="utf-8")
    (mdir / "gene_body_region_ids.txt").write_text("gb_1\n", encoding="utf-8")
    (mdir / "promoter_region_ids.txt").write_text("pr_1\npr_2\n", encoding="utf-8")

    # Include covered unmethylated zero (C=4, M=0) and uncovered missing entry (C=0, M=0)
    sp.save_npz(mdir / "gene_body_mCG_mc.npz", sp.csr_matrix(np.array([[0], [3]], dtype=np.int32)))
    sp.save_npz(mdir / "gene_body_mCG_cov.npz", sp.csr_matrix(np.array([[4], [5]], dtype=np.int32)))
    sp.save_npz(mdir / "promoter_mCG_mc.npz", sp.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.int32)))
    sp.save_npz(mdir / "promoter_mCG_cov.npz", sp.csr_matrix(np.array([[2, 0], [3, 2]], dtype=np.int32)))
    return rna_path, regions_path, mdir


def test_prepare_paired_h5ad_valid_round_trip(tmp_path: Path) -> None:
    mod = _load_converter()
    rna_path, regions_path, mdir = _write_valid_inputs(tmp_path)
    out = tmp_path / "paired.h5ad"
    summary = mod.build_paired_h5ad(rna_path, regions_path, mdir, out)
    assert summary["n_cells"] == 2
    assert summary["n_total_features"] == 5

    adata = ad.read_h5ad(out)
    assert list(adata.obs_names) == ["cell_1", "cell_2"]
    assert list(adata.var_names) == ["rna::G1", "rna::G2", "gene_body::gb_1", "promoter::pr_1", "promoter::pr_2"]
    gb_mc = adata.layers["gene_body_mCG_mc"].toarray()
    gb_cov = adata.layers["gene_body_mCG_cov"].toarray()
    # Strictly inside gene_body slice (col 2), zero everywhere else
    assert gb_mc[0, 2] == 0 and gb_cov[0, 2] == 4
    assert gb_mc[1, 2] == 3 and gb_cov[1, 2] == 5
    assert gb_cov[:, [0, 1, 3, 4]].sum() == 0


def test_prepare_paired_h5ad_rejects_block_column_overflow(tmp_path: Path) -> None:
    mod = _load_converter()
    rna_path, regions_path, mdir = _write_valid_inputs(tmp_path)
    # Counterexample: 1 gene_body region in TSV, but 2 columns passed in gene_body matrices
    sp.save_npz(mdir / "gene_body_mCG_mc.npz", sp.csr_matrix(np.array([[1, 1], [0, 0]], dtype=np.int32)))
    sp.save_npz(mdir / "gene_body_mCG_cov.npz", sp.csr_matrix(np.array([[1, 1], [0, 0]], dtype=np.int32)))
    out = tmp_path / "overflow.h5ad"
    with pytest.raises(ValueError, match="Shape mismatch"):
        mod.build_paired_h5ad(rna_path, regions_path, mdir, out)
    assert not out.exists()


def test_prepare_paired_h5ad_rejects_mc_exceeding_coverage(tmp_path: Path) -> None:
    mod = _load_converter()
    rna_path, regions_path, mdir = _write_valid_inputs(tmp_path)
    # Counterexample: mC = 3 > cov = 1
    sp.save_npz(mdir / "gene_body_mCG_mc.npz", sp.csr_matrix(np.array([[3], [0]], dtype=np.int32)))
    sp.save_npz(mdir / "gene_body_mCG_cov.npz", sp.csr_matrix(np.array([[1], [0]], dtype=np.int32)))
    out = tmp_path / "bad_counts.h5ad"
    with pytest.raises(ValueError, match="mC > coverage"):
        mod.build_paired_h5ad(rna_path, regions_path, mdir, out)
    assert not out.exists()


def test_prepare_paired_h5ad_rejects_reversed_cell_order(tmp_path: Path) -> None:
    mod = _load_converter()
    rna_path, regions_path, mdir = _write_valid_inputs(tmp_path)
    (mdir / "cell_ids.txt").write_text("cell_2\ncell_1\n", encoding="utf-8")
    out = tmp_path / "reversed_cells.h5ad"
    with pytest.raises(ValueError, match="Cell ID order mismatch"):
        mod.build_paired_h5ad(rna_path, regions_path, mdir, out)
    assert not out.exists()


def test_prepare_paired_h5ad_rejects_mismatched_region_order(tmp_path: Path) -> None:
    mod = _load_converter()
    rna_path, regions_path, mdir = _write_valid_inputs(tmp_path)
    (mdir / "promoter_region_ids.txt").write_text("pr_2\npr_1\n", encoding="utf-8")
    out = tmp_path / "reversed_regions.h5ad"
    with pytest.raises(ValueError, match="Region ID order mismatch"):
        mod.build_paired_h5ad(rna_path, regions_path, mdir, out)
    assert not out.exists()


def test_prepare_paired_h5ad_rejects_missing_id_manifest_and_fractional_counts(tmp_path: Path) -> None:
    mod = _load_converter()
    rna_path, regions_path, mdir = _write_valid_inputs(tmp_path)
    (mdir / "cell_ids.txt").unlink()
    with pytest.raises(FileNotFoundError, match="cell_ids"):
        mod.build_paired_h5ad(rna_path, regions_path, mdir, tmp_path / "no_ids.h5ad")

    (mdir / "cell_ids.txt").write_text("cell_1\ncell_2\n", encoding="utf-8")
    sp.save_npz(mdir / "gene_body_mCG_mc.npz", sp.csr_matrix(np.array([[0.5], [1.0]], dtype=np.float32)))
    with pytest.raises(ValueError, match="integer counts"):
        mod.build_paired_h5ad(rna_path, regions_path, mdir, tmp_path / "float_mc.h5ad")
