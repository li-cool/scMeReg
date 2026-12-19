"""Self-contained CPU smoke test for scMeReg (forward pass, RNA-only inference, uncertainty, and source data audit)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scmereg_full.model import ScMeRegFull


def run_model_smoke() -> None:
    torch.manual_seed(42)
    n_cells, n_rna = 16, 64
    meth_views = {"promoter_mCG": 32, "gene_body_mCG": 32, "enhancer_mCG": 48}

    model = ScMeRegFull(
        rna_features=n_rna,
        methylation_features=meth_views,
        latent_dim=16,
        private_dim=8,
        hidden_dim=64,
        dropout=0.1,
        anchor_dim=16,
        backbone_views=("promoter_mCG", "gene_body_mCG"),
        auxiliary_view_weights={"enhancer_mCG": 0.5},
        contrastive_temperature=0.2,
        gate_prior_mix=0.25,
        gate_mode="learned_prior",
    )
    model.eval()

    # Construct synthetic paired batch with realistic C=0 missingness (~70% on enhancers)
    batch = {
        "rna_input": torch.randn(n_cells, n_rna),
        "rna_counts": torch.poisson(torch.full((n_cells, n_rna), 2.0)),
        "rna_library_size": torch.full((n_cells, 1), 1000.0),
        "joint_anchor": torch.randn(n_cells, 16),
        "methylation": {},
    }
    for vw, feat_dim in meth_views.items():
        cov = torch.randint(0, 12, (n_cells, feat_dim)).float()
        if vw == "enhancer_mCG":
            cov = cov * (torch.rand(n_cells, feat_dim) > 0.70).float()
        mc = torch.round(cov * torch.rand(n_cells, feat_dim))
        rate_in = (mc + 5.0) / (cov + 10.0)
        cov_in = torch.log1p(cov) / np.log1p(12.0)
        rel = (cov > 0).float().mean(dim=1, keepdim=True)
        batch["methylation"][vw] = {
            "mc": mc,
            "cov": cov,
            "rate_input": rate_in,
            "coverage_input": cov_in,
            "reliability": rel,
        }

    # 1. Paired multimodal forward pass (coverage-adaptive gating)
    with torch.no_grad():
        out_paired = model(batch, sample=False)
    gate_w = out_paired["gate_weights"]
    assert gate_w.shape == (n_cells, 1 + len(meth_views))
    assert torch.allclose(gate_w.sum(dim=1), torch.ones(n_cells), atol=1e-5)

    # 2. Zero-shot RNA-only inference (all methylation encoders masked, decoders active)
    rna_only_enc = {"rna": 1.0, "promoter_mCG": 0.0, "gene_body_mCG": 0.0, "enhancer_mCG": 0.0}
    all_dec = {"rna": 1.0, "promoter_mCG": 1.0, "gene_body_mCG": 1.0, "enhancer_mCG": 1.0}
    mc_probs = []
    with torch.no_grad():
        for _ in range(5):
            o = model(batch, sample=True, view_activation=rna_only_enc, decoder_view_activation=all_dec)
            mc_probs.append(o["methylation_probability"]["enhancer_mCG"].numpy())
    mc_probs = np.stack(mc_probs, axis=0)
    p_hat = mc_probs.mean(axis=0)
    var_mc = mc_probs.var(axis=0)
    kappa = torch.nn.functional.softplus(model.methylation_log_concentration["enhancer_mCG"]).detach().numpy()
    cov_obs = np.maximum(batch["methylation"]["enhancer_mCG"]["cov"].numpy(), 1.0)
    var_bb = (p_hat * (1.0 - p_hat) / cov_obs) * ((cov_obs + kappa[None, :]) / (1.0 + kappa[None, :]))
    sd_total = np.sqrt(var_bb + var_mc)
    assert np.isfinite(sd_total).all() and (sd_total > 0).all()
    print(f"[PASS] ScMeRegFull paired + RNA-only forward & Beta-Binomial uncertainty: shape={p_hat.shape}, mean_SD={sd_total.mean():.4f}")


def run_source_data_audit() -> None:
    ev = ROOT / "evaluation"
    ex = ROOT / "experiments"
    checks = [
        ("Integration GSE140493",      ev / "integration/tables/UNIFIED_INTEGRATION_GSE140493_11METHODS.csv"),
        ("Integration MouseEmbryo",    ev / "integration/tables/MOUSE_EMBRYO_11METHODS_STAGE_4METRICS.csv"),
        ("Unseen-cell GSE140493 DMRs", ev / "unseen_cell_prediction/tables/GSE140493_20type_DMR_baseline_comparison.csv"),
        ("Transfer OF1A zero-shot",    ev / "cross_platform_transfer/tables/OF1A_MATCHED_PANEL_ZEROSHOT_VS_INDOMAIN.csv"),
        ("Postnatal GSE213950 ROC",    ex / "postnatal_development/tables/Fig6c_GSE213950_ROC_summary.csv"),
        ("Audit Mouse gating",         ev / "ablation_and_uncertainty/tables/gating_mouse_embryo_seed42.csv"),
        ("Audit Mouse kappa_r",        ev / "ablation_and_uncertainty/tables/concentration_kappa_mouse_embryo.csv"),
        ("Runtime benchmark",          ev / "ablation_and_uncertainty/tables/RUNTIME_AND_MEMORY_BENCHMARK_FINAL.csv"),
    ]
    for label, path in checks:
        assert path.exists(), f"Missing benchmark table: {path}"
        df = pd.read_csv(path)
        assert len(df) > 0, f"Empty benchmark table: {path}"
    print(f"[PASS] Verified {len(checks)}/{len(checks)} key evaluation & experiment tables.")


if __name__ == "__main__":
    run_model_smoke()
    run_source_data_audit()
    print("ALL SMOKE CHECKS PASSED.")
