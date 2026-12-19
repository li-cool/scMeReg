from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from scmereg_full.data import PreparedDataset, mojito_gcca_anchor
from scmereg_full.model import (
    ScMeRegFull,
    beta_binomial_nll,
    negative_binomial_nll,
)
from scmereg_full.training import Curriculum
from scmereg_full.training import Trainer


def _toy_batch() -> dict:
    torch.manual_seed(7)
    batch_size = 8
    methylation = {}
    for view, features in {"promoter_mCG": 5, "gene_body_mCG": 4}.items():
        cov = torch.randint(0, 5, (batch_size, features)).float()
        mc = torch.floor(cov * torch.rand_like(cov))
        rate = torch.where(cov > 0, (mc + 1.0) / (cov + 2.0), torch.full_like(cov, 0.5))
        methylation[view] = {
            "mc": mc,
            "cov": cov,
            "rate_input": rate,
            "coverage_input": torch.log1p(cov) / np.log(6.0),
            "reliability": (cov > 0).float().mean(dim=1, keepdim=True),
        }
    rna_counts = torch.poisson(torch.full((batch_size, 6), 2.0))
    return {
        "rna_input": torch.randn(batch_size, 6),
        "rna_counts": rna_counts,
        "rna_library": rna_counts.sum(dim=1, keepdim=True).clamp_min(1),
        "joint_anchor": torch.randn(batch_size, 3),
        "methylation": methylation,
    }


def test_inactive_dataset_view_materializes_only_zero_reliability() -> None:
    dataset = PreparedDataset.__new__(PreparedDataset)
    dataset.rna_input = np.zeros((3, 2), dtype=np.float32)
    dataset.rna_counts = sp.csr_matrix(np.ones((3, 2), dtype=np.float32))
    dataset.rna_library = np.full(3, 2.0, dtype=np.float32)
    dataset.anchor = np.zeros((3, 2), dtype=np.float32)
    dataset.methylation_views = ["promoter_mCG"]
    dataset.inactive_methylation_views = frozenset({"promoter_mCG"})
    dataset.mc = {
        "promoter_mCG": sp.csr_matrix(np.ones((3, 4), dtype=np.float32))
    }
    dataset.cov = {
        "promoter_mCG": sp.csr_matrix(np.ones((3, 4), dtype=np.float32))
    }
    dataset.feature_prior = {"promoter_mCG": np.full(4, 0.5, dtype=np.float32)}
    dataset.coverage_scale = {"promoter_mCG": 1.0}
    dataset.total_coverage_median = {"promoter_mCG": 4.0}
    dataset.beta_prior_strength = 10.0

    batch = dataset.get_batch(np.array([0, 2]), device="cpu")
    values = batch["methylation"]["promoter_mCG"]
    assert set(values) == {"reliability"}
    assert values["reliability"].shape == (2, 1)
    assert torch.count_nonzero(values["reliability"]).item() == 0


def test_count_likelihoods_are_finite_and_methylation_mask_is_respected() -> None:
    counts = torch.tensor([[0.0, 3.0], [2.0, 1.0]])
    mean = torch.tensor([[1.0, 2.5], [1.5, 1.2]])
    dispersion = torch.ones(2)
    assert torch.isfinite(negative_binomial_nll(counts, mean, dispersion))

    mc = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
    cov = torch.tensor([[0.0, 3.0], [2.0, 0.0]])
    probability = torch.full_like(mc, 0.5)
    concentration = torch.full((2,), 5.0)
    first = beta_binomial_nll(mc, cov, probability, concentration)
    changed_only_where_missing = mc.clone()
    changed_only_where_missing[0, 0] = 100.0
    changed_only_where_missing[1, 1] = 100.0
    second = beta_binomial_nll(
        changed_only_where_missing, cov, probability, concentration
    )
    assert torch.isfinite(first)
    assert torch.allclose(first, second)
    rounded_boundary = torch.tensor(
        [[1.0, 0.0]], dtype=torch.bfloat16
    )
    boundary_nll = beta_binomial_nll(
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[2.0, 1.0]]),
        rounded_boundary,
        torch.tensor([10.0, 10.0]),
    )
    assert torch.isfinite(boundary_nll)


def test_mojito_gcca_anchor_is_deterministic_and_noncollapsed() -> None:
    rng = np.random.default_rng(9)
    common = rng.normal(size=(40, 3))
    blocks = {
        "rna": common @ rng.normal(size=(3, 6)) + rng.normal(scale=0.1, size=(40, 6)),
        "promoter_mCG": common @ rng.normal(size=(3, 5))
        + rng.normal(scale=0.1, size=(40, 5)),
        "gene_body_mCG": common @ rng.normal(size=(3, 7))
        + rng.normal(scale=0.1, size=(40, 7)),
    }
    first = mojito_gcca_anchor(blocks, n_components=3, seed=11)
    second = mojito_gcca_anchor(blocks, n_components=3, seed=11)
    assert first.shape == (40, 3)
    assert np.allclose(first, second)
    assert np.isfinite(first).all()
    assert np.linalg.matrix_rank(first) == 3


def test_full_model_forward_backward_and_reliability_gates() -> None:
    batch = _toy_batch()
    model = ScMeRegFull(
        rna_features=6,
        methylation_features={"promoter_mCG": 5, "gene_body_mCG": 4},
        latent_dim=3,
        private_dim=2,
        hidden_dim=12,
        dropout=0.0,
        anchor_dim=3,
        backbone_views=["promoter_mCG", "gene_body_mCG"],
        auxiliary_view_weights={},
    )
    output = model(batch, sample=False)
    assert output["fused_z"].shape == (8, 3)
    assert output["rna_mean"].shape == (8, 6)
    assert output["methylation_probability"]["promoter_mCG"].shape == (8, 5)
    assert torch.allclose(output["gate_weights"].sum(dim=1), torch.ones(8))
    assert torch.allclose(
        output["learned_gate_weights"].sum(dim=1), torch.ones(8)
    )

    batch["methylation"]["promoter_mCG"]["reliability"][0] = 0
    masked = model(batch, sample=False)
    promoter_index = masked["view_names"].index("promoter_mCG")
    assert masked["gate_weights"][0, promoter_index].item() == 0.0

    losses = model.loss(batch, output)
    assert all(torch.isfinite(value) for value in losses.values())
    total = sum(losses.values())
    total.backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_feature_graph_loss_uses_signed_promoter_and_unsigned_gene_body_links() -> None:
    model = ScMeRegFull(
        rna_features=3,
        methylation_features={"promoter_mCG": 3, "gene_body_mCG": 3},
        latent_dim=2,
        private_dim=2,
        hidden_dim=8,
        dropout=0.0,
        anchor_dim=2,
        backbone_views=["promoter_mCG", "gene_body_mCG"],
        auxiliary_view_weights={},
    )
    links = {
        "promoter_mCG": torch.tensor([[0, 0], [1, 1]]),
        "gene_body_mCG": torch.tensor([[0, 0], [2, 2]]),
    }
    loss = model.feature_graph_loss(links)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_reliability_prior_shrinkage_prevents_an_available_view_monopoly() -> None:
    batch = _toy_batch()
    for values in batch["methylation"].values():
        values["reliability"].fill_(1.0)
    model = ScMeRegFull(
        rna_features=6,
        methylation_features={"promoter_mCG": 5, "gene_body_mCG": 4},
        latent_dim=3,
        private_dim=2,
        hidden_dim=12,
        dropout=0.0,
        anchor_dim=3,
        backbone_views=["promoter_mCG", "gene_body_mCG"],
        auxiliary_view_weights={},
        gate_prior_mix=0.25,
    )
    for gate in model.gate_networks.values():
        gate.weight.data.zero_()
        gate.bias.data.fill_(-100.0)
    model.gate_networks["rna"].bias.data.fill_(100.0)
    output = model(batch, sample=False)
    # All three views have equal reliability priors, so even an extreme learned
    # RNA softmax is shrunk to .75 * 1 + .25 * 1/3 = 5/6.
    assert output["learned_gate_weights"][:, 0].min() > 0.999
    assert output["gate_weights"][:, 0].max() <= (5.0 / 6.0 + 1e-6)


def test_explicit_gate_ablation_modes_have_distinct_expected_behavior() -> None:
    batch = _toy_batch()
    for values in batch["methylation"].values():
        values["reliability"].fill_(1.0)
    common = dict(
        rna_features=6,
        methylation_features={"promoter_mCG": 5, "gene_body_mCG": 4},
        latent_dim=3,
        private_dim=2,
        hidden_dim=12,
        dropout=0.0,
        anchor_dim=3,
        backbone_views=["promoter_mCG", "gene_body_mCG"],
        auxiliary_view_weights={},
    )
    outputs = {}
    for mode in ("learned_only", "prior_only", "uniform"):
        model = ScMeRegFull(**common, gate_mode=mode)
        for gate in model.gate_networks.values():
            gate.weight.data.zero_()
            gate.bias.data.fill_(-100.0)
        model.gate_networks["rna"].bias.data.fill_(100.0)
        outputs[mode] = model(batch, sample=False)["gate_weights"]

    assert outputs["learned_only"][:, 0].min() > 0.999
    expected = torch.full_like(outputs["uniform"], 1.0 / 3.0)
    assert torch.allclose(outputs["uniform"], expected)
    assert torch.allclose(outputs["prior_only"], expected)

    batch["methylation"]["promoter_mCG"]["reliability"][0] = 0.0
    prior_model = ScMeRegFull(**common, gate_mode="prior_only")
    prior = prior_model(batch, sample=False)["gate_weights"]
    promoter_index = prior_model.view_names.index("promoter_mCG")
    assert prior[0, promoter_index].item() == 0.0
    assert torch.allclose(prior.sum(dim=1), torch.ones(8))


def test_inactive_auxiliary_view_is_removed_from_fusion_and_kl() -> None:
    batch = _toy_batch()
    auxiliary_cov = torch.randint(1, 5, (8, 3)).float()
    batch["methylation"]["enhancer_mCG"] = {
        "mc": torch.floor(auxiliary_cov * torch.rand_like(auxiliary_cov)),
        "cov": auxiliary_cov,
        "rate_input": torch.rand(8, 3),
        "coverage_input": torch.log1p(auxiliary_cov) / np.log(6.0),
        "reliability": torch.ones(8, 1),
    }
    model = ScMeRegFull(
        rna_features=6,
        methylation_features={
            "promoter_mCG": 5,
            "gene_body_mCG": 4,
            "enhancer_mCG": 3,
        },
        latent_dim=3,
        private_dim=2,
        hidden_dim=12,
        dropout=0.0,
        anchor_dim=3,
        backbone_views=["promoter_mCG", "gene_body_mCG"],
        auxiliary_view_weights={"enhancer_mCG": 0.5},
    )
    output = model(
        batch,
        sample=False,
        view_activation={"enhancer_mCG": 0.0},
    )
    enhancer_index = output["view_names"].index("enhancer_mCG")
    assert torch.allclose(
        output["gate_weights"][:, enhancer_index], torch.zeros(8)
    )
    losses = model.loss(
        batch,
        output,
        methylation_view_multipliers={"enhancer_mCG": 0.0},
        active_views={"rna", "promoter_mCG", "gene_body_mCG"},
    )
    assert all(torch.isfinite(value) for value in losses.values())


def test_rna_only_control_has_unit_rna_gate_and_no_pairing_loss() -> None:
    batch = _toy_batch()
    model = ScMeRegFull(
        rna_features=6,
        methylation_features={"promoter_mCG": 5, "gene_body_mCG": 4},
        latent_dim=3,
        private_dim=2,
        hidden_dim=12,
        dropout=0.0,
        anchor_dim=3,
        backbone_views=[],
        auxiliary_view_weights={},
    )
    inactive = {view: 0.0 for view in model.methylation_views}
    output = model(batch, sample=False, view_activation=inactive)
    rna_index = output["view_names"].index("rna")
    assert torch.allclose(
        output["gate_weights"][:, rna_index], torch.ones(8)
    )
    for view in model.methylation_views:
        view_index = output["view_names"].index(view)
        assert torch.allclose(
            output["gate_weights"][:, view_index], torch.zeros(8)
        )
    losses = model.loss(
        batch,
        output,
        methylation_view_multipliers={view: 0.0 for view in inactive},
        active_views={"rna"},
    )
    assert losses["methylation_reconstruction"].item() == 0.0
    assert losses["paired_contrastive"].item() == 0.0
    assert all(torch.isfinite(value) for value in losses.values())


def test_disabled_views_produce_a_view_to_multiplier_mapping() -> None:
    trainer = object.__new__(Trainer)
    trainer.disabled_methylation_views = frozenset({"enhancer_mCG"})
    trainer.model = type(
        "Model",
        (),
        {
            "backbone_views": ("promoter_mCG", "gene_body_mCG"),
            "methylation_views": (
                "promoter_mCG",
                "gene_body_mCG",
                "enhancer_mCG",
            ),
        },
    )()
    multipliers = trainer._view_multipliers(Curriculum.at(100, 200))
    assert multipliers == {
        "promoter_mCG": 1.0,
        "gene_body_mCG": 1.0,
        "enhancer_mCG": 0.0,
    }


def test_curriculum_is_complete_before_adaptive_stopping_can_begin() -> None:
    early = Curriculum.at(epoch=20, reference_epochs=200)
    complete = Curriculum.at(epoch=150, reference_epochs=200)
    assert early.auxiliary == 0.0
    assert 0.0 < early.kl < 1.0
    assert complete.auxiliary == 1.0
    assert complete.graph == 1.0
    assert complete.feature_graph == 1.0
