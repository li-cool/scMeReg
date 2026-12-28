from __future__ import annotations

import copy
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scmereg.config import load_config, validate_config
from scmereg.preprocessing import (
    adaptive_feature_count,
    minimum_required_cells,
    prepare_dataset,
    rank_methylation_features,
    select_rna_hvgs,
    svr_residual_scores,
)


def test_fractional_support_is_a_hard_floor() -> None:
    assert minimum_required_cells(4357, 20, 0.10) == 436
    assert minimum_required_cells(2196, 20, 0.10) == 220
    assert minimum_required_cells(100, 20, 0.01) == 20


def test_adaptive_feature_count_uses_fraction_with_bounds() -> None:
    assert adaptive_feature_count(58_906, 0.10, 4_000, 8_000) == 5_891
    assert adaptive_feature_count(20_000, 0.10, 4_000, 8_000) == 4_000
    assert adaptive_feature_count(120_000, 0.10, 4_000, 8_000) == 8_000


def test_methylation_regions_below_ten_percent_never_enter() -> None:
    # 10 cells x 4 regions; required support is ceil(10 * .30) = 3.
    cov = sp.csr_matrix(
        np.array(
            [
                [2, 2, 2, 0],
                [2, 2, 2, 0],
                [2, 2, 0, 1],
                [2, 0, 0, 1],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
    )
    mc = cov.copy()
    result = rank_methylation_features(
        mc,
        cov,
        minimum_observed_cells=1,
        minimum_observed_fraction=0.30,
        minimum_total_coverage=1,
        n_select=3,
    )
    assert set(result["selected_local"].tolist()) == {0, 1, 3}
    assert np.all(result["observed_cells"] >= 3)
    assert 2 not in result["selected_local"]


def test_methylation_rejects_mc_larger_than_coverage() -> None:
    cov = sp.csr_matrix([[1, 1], [1, 0]], dtype=np.float32)
    mc = sp.csr_matrix([[2, 0], [0, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="mC counts exceed coverage"):
        rank_methylation_features(
            mc,
            cov,
            minimum_observed_cells=1,
            minimum_observed_fraction=0,
            minimum_total_coverage=1,
            n_select=1,
        )


def test_svr_residual_removes_coverage_trend_and_is_deterministic() -> None:
    rng = np.random.default_rng(13)
    n = 500
    mean = rng.uniform(0.05, 0.95, n)
    mean_cov = np.exp(rng.uniform(np.log(1.0), np.log(30.0), n))
    observed_fraction = rng.uniform(0.1, 1.0, n)
    expected = (
        0.15
        + 0.8 * (mean - 0.5) ** 2
        + 0.25 / np.sqrt(mean_cov)
        + 0.1 * (1.0 - observed_fraction)
    )
    dispersion = expected + rng.normal(0, 0.01, n)
    special = np.array([17, 211, 403])
    dispersion[special] += 0.40

    first = svr_residual_scores(
        mean,
        mean_cov,
        observed_fraction,
        dispersion,
        maximum_training_features=300,
        seed=7,
    )
    second = svr_residual_scores(
        mean,
        mean_cov,
        observed_fraction,
        dispersion,
        maximum_training_features=300,
        seed=7,
    )
    top = np.argsort(first["residual_score"])[-10:]
    assert set(special).issubset(set(top))
    assert np.allclose(first["residual_score"], second["residual_score"])
    assert np.isfinite(first["predicted_dispersion"]).all()


def test_rna_hvg_selection_filters_before_ranking() -> None:
    x = sp.csr_matrix(
        [
            [10, 0, 1, 0],
            [10, 0, 0, 1],
            [10, 0, 1, 0],
            [10, 100, 0, 1],
        ],
        dtype=np.float32,
    )
    result = select_rna_hvgs(
        x,
        n_hvg=2,
        minimum_detected_cells=2,
        minimum_detected_fraction=0.5,
        minimum_total_counts=2,
        target_sum=1_000,
    )
    assert len(result["selected_local"]) == 2
    assert 1 not in result["selected_local"]
    assert np.all(result["detected_cells"] >= 2)


def test_gse_config_declares_all_six_views() -> None:
    cfg = load_config("data/configs/GSE140493/integration_full_seed42.json")
    validate_config(cfg)
    views = cfg["preprocessing"]["methylation"]["selected_features"]
    assert set(views) == {
        "promoter_mCG",
        "gene_body_mCG",
        "enhancer_mCG",
        "promoter_mCH",
        "gene_body_mCH",
        "enhancer_mCH",
    }
    assert cfg["preprocessing"]["methylation"]["minimum_observed_fraction"] == 0.10
    assert cfg["preprocessing"]["methylation"]["selection_method"] == "svr_residual"
    assert cfg["preprocessing"]["cell_graph"]["mutual"] is False
    assert cfg["preprocessing"]["cell_graph"]["metric"] == "cosine"


def test_pbmc_config_does_not_invent_mch() -> None:
    cfg = load_config("data/configs/PBMC/integration_common_seed42.json")
    validate_config(cfg)
    views = cfg["preprocessing"]["methylation"]["selected_features"]
    assert views
    assert all(view.endswith("_mCG") for view in views)


def test_rna_only_control_contract_excludes_all_methylation_paths() -> None:
    cfg = load_config("data/configs/GSE140493/integration_full_seed42.json")
    cfg = copy.deepcopy(cfg)
    views = list(cfg["preprocessing"]["methylation"]["selected_features"])
    cfg["model"]["rna_only_control"] = True
    cfg["model"]["disabled_methylation_views"] = views
    cfg["model"]["methylation_backbone_views"] = []
    cfg["model"]["cell_graph_directory"] = "/tmp/rna-only-graph"
    cfg["preprocessing"]["cell_graph"]["include_views"] = ["rna"]
    for name in (
        "methylation_reconstruction",
        "cca_anchor",
        "paired_contrastive",
        "feature_graph",
        "gate_entropy",
    ):
        cfg["training"]["loss_weights"][name] = 0.0
    validate_config(cfg)

    invalid = copy.deepcopy(cfg)
    invalid["model"]["disabled_methylation_views"].remove("promoter_mCG")
    with pytest.raises(ValueError, match="disable every methylation view"):
        validate_config(invalid)


def test_end_to_end_preprocessing_preserves_alignment_and_support(
    tmp_path: Path,
) -> None:
    n_cells = 12
    blocks = {
        "rna": (0, 6),
        "gene_body": (6, 11),
        "promoter": (11, 16),
        "enhancer": (16, 22),
    }
    n_features = 22
    rng = np.random.default_rng(7)
    x = np.zeros((n_cells, n_features), dtype=np.int32)
    x[:, :6] = rng.poisson(3, size=(n_cells, 6))
    x[:, 5] = 0
    x[:2, 5] = 30

    region_type = (
        ["rna"] * 6
        + ["gene_body"] * 5
        + ["promoter"] * 5
        + ["enhancer"] * 6
    )
    feature_type = [
        "rna_gene" if region == "rna" else region for region in region_type
    ]
    gene_ids = (
        [f"ENSG{i:011d}.1" for i in range(6)]
        + [f"ENSG{i:011d}.2" for i in range(5)]
        + [f"ENSG{i:011d}.3" for i in range(5)]
        + [""] * 6
    )
    var_names = [
        f"{region}::{index}" for index, region in enumerate(region_type)
    ]
    var = pd.DataFrame(
        {
            "feature_id": var_names,
            "region_id": var_names,
            "gene_id": gene_ids,
            "gene_name": gene_ids,
            "feature_type": feature_type,
            "region_type": region_type,
            "chrom": ["chr1"] * n_features,
            "start": np.arange(n_features) * 100,
            "end": np.arange(n_features) * 100 + 50,
            "strand": ["+"] * n_features,
            "enhancer_class": [""] * 16 + ["dELS"] * 6,
            "annotation_source": ["synthetic"] * n_features,
        },
        index=var_names,
    )
    a = ad.AnnData(
        X=sp.csr_matrix(x),
        obs=pd.DataFrame(index=[f"cell_{i:02d}" for i in range(n_cells)]),
        var=var,
    )
    a.uns["block_slices"] = {
        region: {"start": start, "end": end, "n": end - start}
        for region, (start, end) in blocks.items()
    }
    views = [
        "promoter_mCG",
        "gene_body_mCG",
        "enhancer_mCG",
        "promoter_mCH",
        "gene_body_mCH",
        "enhancer_mCH",
    ]
    for view in views:
        region, _, _ = view.rpartition("_")
        start, end = blocks[region]
        cov = np.zeros((n_cells, n_features), dtype=np.int16)
        # Local feature 0 is deliberately below the 25% (3-cell) threshold.
        cov[:2, start] = 3
        cov[:8, start + 1 : end] = rng.integers(
            1, 5, size=(8, end - start - 1)
        )
        mc = np.floor(cov * rng.uniform(0.1, 0.9, size=cov.shape)).astype(
            np.int16
        )
        a.layers[f"{view}_cov"] = sp.csr_matrix(cov)
        a.layers[f"{view}_mc"] = sp.csr_matrix(mc)
    source = tmp_path / "toy.h5ad"
    a.write_h5ad(source)

    output = tmp_path / "prepared"
    config = {
        "protocol_version": "test",
        "dataset": {
            "name": "toy",
            "input_h5ad": str(source),
            "prepared_directory": str(output),
        },
        "seed": 3,
        "preprocessing": {
            "rna": {
                "n_hvg": 4,
                "minimum_detected_cells": 2,
                "minimum_detected_fraction": 0.25,
                "minimum_total_counts": 2,
                "target_sum": 1000,
                "pca_components": 2,
            },
            "methylation": {
                "minimum_observed_cells": 1,
                "minimum_observed_fraction": 0.25,
                "minimum_total_coverage": 2,
                "beta_prior_strength": 3,
                "pca_components": 2,
                "selected_features": {view: 2 for view in views},
            },
            "cell_graph": {
                "neighbors": 3,
                "mutual": False,
                "construction": "symmetric_knn_union",
                "metric": "cosine",
                "maximum_degree_multiplier": 10,
                "include_views": ["rna", "promoter_mCG", "gene_body_mCG"],
            },
            "row_chunk_size": 4,
            "feature_chunk_size": 2,
        },
        "model": {
            "latent_dim": 2,
            "private_dim": 2,
            "hidden_dim": 8,
            "encoder_dropout": 0,
            "methylation_backbone_views": [
                "promoter_mCG",
                "gene_body_mCG",
            ],
            "auxiliary_view_weights": {},
        },
        "training": {
            "minimum_epochs": 2,
            "max_epochs": 5,
            "curriculum_reference_epochs": 4,
        },
    }
    report = prepare_dataset(config)

    assert report["status"] == "complete"
    assert np.load(output / "cell_ids.npy").tolist() == list(a.obs_names)
    assert (output / "PREPROCESSING_COMPLETE").is_file()
    assert report["cell_graph"]["isolated_after_rescue"] == 0
    assert report["cell_graph"]["minimum_degree"] >= 3
    assert report["cell_graph"]["connected_components"] == 1
    for view in views:
        stats = np.load(output / f"{view}_hvf_statistics.npz")
        assert stats["selected_local"].size == 2
        assert np.all(stats["observed_cells"] >= 3)
        assert 0 not in stats["selected_local"]
        mc = sp.load_npz(output / f"{view}_mc.npz")
        cov = sp.load_npz(output / f"{view}_cov.npz")
        assert mc.shape == cov.shape == (n_cells, 2)
        assert (mc > cov).nnz == 0

    subset_output = tmp_path / "prepared_subset"
    subset_rows = np.arange(8, dtype=np.int64)
    subset_report = prepare_dataset(
        config,
        output_directory=subset_output,
        cell_indices=subset_rows,
    )
    assert subset_report["status"] == "complete"
    assert subset_report["input_contract"]["source_n_cells"] == n_cells
    assert subset_report["input_contract"]["n_cells"] == subset_rows.size
    assert subset_report["input_contract"]["cell_subset_applied"] is True
    assert np.load(subset_output / "cell_ids.npy").tolist() == list(
        a.obs_names[subset_rows]
    )
    for view in views:
        assert sp.load_npz(subset_output / f"{view}_cov.npz").shape == (8, 2)


def test_all_locked_configs_and_cli_help_are_clean() -> None:
    import re
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    configs = sorted((repo_root / "data/configs").rglob("*.json"))
    assert len(configs) == 12
    for cfg_path in configs:
        raw_text = cfg_path.read_text(encoding="utf-8")
        assert not re.search(r"fig\d", raw_text, flags=re.IGNORECASE), f"Stale figure path in {cfg_path}"
        cfg = load_config(cfg_path)
        validate_config(cfg)

    cli_scripts = sorted(
        p
        for folder in ("data", "evaluation", "experiments")
        for p in (repo_root / folder).rglob("*.py")
        if p.name != "dmr_statistics.py"
    )
    before_entries = {p.name for p in repo_root.iterdir()}
    for script in cli_scripts:
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{script.relative_to(repo_root)} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower(), f"{script.relative_to(repo_root)} missing argparse usage output"
    after_entries = {p.name for p in repo_root.iterdir()}
    assert before_entries == after_entries, f"--help created stray top-level directories: {after_entries - before_entries}"
