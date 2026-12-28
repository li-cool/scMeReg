"""Self-contained CPU smoke test for scMeReg (forward pass, RNA-only inference, error-risk scoring, and config validation)."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scmereg.config import load_config
from scmereg.model import ScMeReg


def run_model_smoke() -> None:
    torch.manual_seed(42)
    n_cells, n_rna = 16, 64
    meth_views = {"promoter_mCG": 32, "gene_body_mCG": 32, "enhancer_mCG": 48}

    model = ScMeReg(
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

    # 2. RNA-only inference and coverage-conditioned error-risk score
    mc_probs = []
    with torch.no_grad():
        for _ in range(5):
            o = model.rna_only_forward(batch, sample=True)
            mc_probs.append(o["methylation_probability"]["enhancer_mCG"].numpy())
    mc_probs = np.stack(mc_probs, axis=0)
    p_hat = mc_probs.mean(axis=0)
    var_mc = mc_probs.var(axis=0)
    kappa = torch.nn.functional.softplus(model.methylation_log_concentration["enhancer_mCG"]).detach().numpy()
    cov_obs = np.maximum(batch["methylation"]["enhancer_mCG"]["cov"].numpy(), 1.0)
    var_bb = (p_hat * (1.0 - p_hat) / cov_obs) * ((cov_obs + kappa[None, :]) / (1.0 + kappa[None, :]))
    sd_total = np.sqrt(var_bb + var_mc)
    assert np.isfinite(sd_total).all() and (sd_total > 0).all()
    print(f"[PASS] ScMeReg paired + RNA-only forward & Beta-Binomial error-risk score: shape={p_hat.shape}, mean_SD={sd_total.mean():.4f}")


def run_config_audit() -> None:
    cfg_paths = sorted((ROOT / "data/configs").rglob("*.json"))
    assert len(cfg_paths) == 12, f"Expected 12 locked JSON configs across 3 paired cohorts, found {len(cfg_paths)}"
    for p in cfg_paths:
        load_config(p)
    print(f"[PASS] Validated all {len(cfg_paths)}/12 locked JSON configurations.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run_model_smoke()
    run_config_audit()
    print("ALL SMOKE CHECKS PASSED.")


if __name__ == "__main__":
    main()
