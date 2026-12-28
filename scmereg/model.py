from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def negative_binomial_nll(
    counts: torch.Tensor,
    mean: torch.Tensor,
    dispersion: torch.Tensor,
) -> torch.Tensor:
    """Mean negative log likelihood under an NB2 parameterization."""

    # Likelihood special functions must remain float32 under mixed precision.
    # In bfloat16, probabilities close to one round exactly to one and can
    # otherwise create zero beta-shape parameters and NaNs in lgamma.
    counts = counts.float()
    mean = mean.float().clamp_min(1e-8)
    dispersion = dispersion.float().clamp_min(1e-4)
    log_probability = (
        torch.lgamma(counts + dispersion)
        - torch.lgamma(dispersion)
        - torch.lgamma(counts + 1.0)
        + dispersion
        * (torch.log(dispersion) - torch.log(dispersion + mean))
        + counts * (torch.log(mean) - torch.log(dispersion + mean))
    )
    return -log_probability.mean()


def beta_binomial_nll(
    mc: torch.Tensor,
    cov: torch.Tensor,
    probability: torch.Tensor,
    concentration: torch.Tensor,
) -> torch.Tensor:
    """Coverage-masked mean beta-binomial negative log likelihood."""

    mc = mc.float()
    cov = cov.float()
    probability = probability.float()
    concentration = concentration.float()
    mask = cov > 0
    if not torch.any(mask):
        return probability.sum() * 0.0
    probability = probability.clamp(1e-5, 1.0 - 1e-5)
    concentration = concentration.clamp_min(1e-3)
    alpha = probability * concentration
    beta = (1.0 - probability) * concentration
    log_probability = (
        torch.lgamma(cov + 1.0)
        - torch.lgamma(mc + 1.0)
        - torch.lgamma(cov - mc + 1.0)
        + torch.lgamma(mc + alpha)
        + torch.lgamma(cov - mc + beta)
        - torch.lgamma(cov + alpha + beta)
        - torch.lgamma(alpha)
        - torch.lgamma(beta)
        + torch.lgamma(alpha + beta)
    )
    return -log_probability[mask].mean()


def mse_rate_nll(
    mc: torch.Tensor,
    cov: torch.Tensor,
    probability: torch.Tensor,
) -> torch.Tensor:
    """Coverage-masked 10x-scaled continuous rate MSE for likelihood ablation."""

    mc = mc.float()
    cov = cov.float()
    probability = probability.float()
    mask = cov > 0
    if not torch.any(mask):
        return probability.sum() * 0.0
    rate = mc[mask] / cov[mask]
    return 10.0 * (probability[mask] - rate).square().mean()


def _kl_standard_normal(
    mean: torch.Tensor, log_variance: torch.Tensor
) -> torch.Tensor:
    return -0.5 * (
        1.0 + log_variance - mean.square() - log_variance.exp()
    ).sum(dim=1).mean()


class ViewEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        private_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.shared_mean = nn.Linear(hidden_dim, latent_dim)
        self.shared_log_variance = nn.Linear(hidden_dim, latent_dim)
        self.private_mean = nn.Linear(hidden_dim, private_dim)
        self.private_log_variance = nn.Linear(hidden_dim, private_dim)

    def forward(self, values: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.network(values)
        return {
            "shared_mean": self.shared_mean(hidden),
            "shared_log_variance": self.shared_log_variance(hidden).clamp(
                -8.0, 8.0
            ),
            "private_mean": self.private_mean(hidden),
            "private_log_variance": self.private_log_variance(hidden).clamp(
                -8.0, 8.0
            ),
        }


class InterpretableDecoder(nn.Module):
    """Additive shared effect plus a private/nuisance nonlinear effect."""

    def __init__(
        self,
        latent_dim: int,
        private_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.shared_effect = nn.Linear(latent_dim, output_dim, bias=False)
        self.private_effect = nn.Sequential(
            nn.Linear(latent_dim + private_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self, shared: torch.Tensor, private: torch.Tensor
    ) -> torch.Tensor:
        return self.shared_effect(shared) + self.private_effect(
            torch.cat([shared, private], dim=1)
        )


class ScMeReg(nn.Module):
    """Coverage-aware shared/private VAE for paired RNA and methylation."""

    def __init__(
        self,
        *,
        rna_features: int,
        methylation_features: dict[str, int],
        latent_dim: int,
        private_dim: int,
        hidden_dim: int,
        dropout: float,
        anchor_dim: int,
        backbone_views: Iterable[str],
        auxiliary_view_weights: dict[str, float],
        contrastive_temperature: float = 0.2,
        gate_prior_mix: float = 0.25,
        gate_mode: str = "learned_prior",
        rna_library_mode: str = "selected_genes",
        explicit_coverage_conditioning: bool = True,
        methylation_likelihood: str = "beta_binomial",
    ) -> None:
        super().__init__()
        if type(explicit_coverage_conditioning) is not bool:
            raise TypeError("explicit_coverage_conditioning must be a boolean")
        self.explicit_coverage_conditioning = explicit_coverage_conditioning
        self.methylation_likelihood = str(methylation_likelihood)
        if self.methylation_likelihood not in {"beta_binomial", "mse_rate_x10"}:
            raise ValueError(
                "methylation_likelihood must be beta_binomial or mse_rate_x10"
            )
        self.latent_dim = int(latent_dim)
        self.private_dim = int(private_dim)
        self.rna_library_mode = str(rna_library_mode)
        if self.rna_library_mode not in {"selected_genes", "legacy_full_library"}:
            raise ValueError("rna_library_mode must be selected_genes or legacy_full_library")
        self.methylation_features = dict(methylation_features)
        self.methylation_views = sorted(methylation_features)
        self.view_names = ["rna"] + self.methylation_views
        self.backbone_views = tuple(backbone_views)
        absent = set(self.backbone_views).difference(self.methylation_views)
        if absent:
            raise ValueError(f"Backbone views are absent: {sorted(absent)}")
        self.auxiliary_view_weights = dict(auxiliary_view_weights)
        self.contrastive_temperature = float(contrastive_temperature)
        if not math.isfinite(self.contrastive_temperature) or self.contrastive_temperature <= 0:
            raise ValueError("contrastive_temperature must be finite and positive")
        self.gate_prior_mix = float(gate_prior_mix)
        if not 0.0 <= self.gate_prior_mix <= 1.0:
            raise ValueError("gate_prior_mix must lie in [0, 1]")
        self.gate_mode = str(gate_mode)
        if self.gate_mode not in {
            "learned_prior", "learned_only", "prior_only", "uniform",
        }:
            raise ValueError(
                "gate_mode must be learned_prior, learned_only, prior_only, or uniform"
            )

        self.rna_encoder = ViewEncoder(
            rna_features,
            hidden_dim,
            latent_dim,
            private_dim,
            dropout,
        )
        self.methylation_encoders = nn.ModuleDict(
            {
                view: ViewEncoder(
                    2 * features,
                    hidden_dim,
                    latent_dim,
                    private_dim,
                    dropout,
                )
                for view, features in methylation_features.items()
            }
        )
        self.gate_networks = nn.ModuleDict(
            {
                view: nn.Linear(latent_dim + 1, 1)
                for view in self.view_names
            }
        )
        self.rna_decoder = InterpretableDecoder(
            latent_dim,
            private_dim,
            hidden_dim,
            rna_features,
        )
        self.rna_log_dispersion = nn.Parameter(torch.zeros(rna_features))
        self.methylation_decoders = nn.ModuleDict(
            {
                view: InterpretableDecoder(
                    latent_dim,
                    private_dim,
                    hidden_dim,
                    features,
                )
                for view, features in methylation_features.items()
            }
        )
        self.methylation_log_concentration = nn.ParameterDict(
            {
                view: nn.Parameter(
                    torch.full((features,), math.log(math.expm1(10.0)))
                )
                for view, features in methylation_features.items()
            }
        )
        if anchor_dim != latent_dim:
            self.anchor_projection = nn.Linear(
                anchor_dim, latent_dim, bias=False
            )
        else:
            self.anchor_projection = nn.Identity()

    @staticmethod
    def _sample(
        mean: torch.Tensor,
        log_variance: torch.Tensor,
        sample: bool,
    ) -> torch.Tensor:
        if not sample:
            return mean
        return mean + torch.randn_like(mean) * torch.exp(
            0.5 * log_variance
        )

    def _view_prior(self, view: str) -> float:
        if view == "rna" or view in self.backbone_views:
            return 1.0
        return max(float(self.auxiliary_view_weights.get(view, 0.5)), 1e-4)

    def forward(
        self,
        batch: dict[str, Any],
        *,
        sample: bool = True,
        view_activation: dict[str, float] | None = None,
        decoder_view_activation: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        view_activation = view_activation or {}
        # Encoder availability and decoder availability are normally identical.
        # They can be decoupled only for evaluation-time modality ablations:
        # e.g. RNA-only input still needs an active methylation decoder to
        # assess RNA -> methylation translation.  No parameters or training
        # objective change when this optional argument is supplied.
        decoder_view_activation = decoder_view_activation or view_activation
        posteriors: dict[str, dict[str, torch.Tensor]] = {}
        rna_activation = float(view_activation.get("rna", 1.0))
        if rna_activation <= 0.0:
            # Explicit modality ablation used by the cross-modal prediction
            # audit.  The decoder remains active, but RNA contributes neither
            # an encoder signal nor a gate weight.
            batch_size = batch["rna_input"].shape[0]
            posteriors["rna"] = {
                "shared_mean": batch["rna_input"].new_zeros(
                    (batch_size, self.latent_dim)
                ),
                "shared_log_variance": batch["rna_input"].new_zeros(
                    (batch_size, self.latent_dim)
                ),
                "private_mean": batch["rna_input"].new_zeros(
                    (batch_size, self.private_dim)
                ),
                "private_log_variance": batch["rna_input"].new_zeros(
                    (batch_size, self.private_dim)
                ),
            }
            reliability: dict[str, torch.Tensor] = {
                "rna": batch["rna_input"].new_zeros((batch_size, 1))
            }
        else:
            posteriors["rna"] = self.rna_encoder(batch["rna_input"])
            reliability = {
                "rna": torch.full(
                    (batch["rna_input"].shape[0], 1),
                    rna_activation,
                    dtype=batch["rna_input"].dtype,
                    device=batch["rna_input"].device,
                )
            }
        for view in self.methylation_views:
            values = batch["methylation"][view]
            activation = float(view_activation.get(view, 1.0))
            if activation <= 0.0:
                batch_size = batch["rna_input"].shape[0]
                posteriors[view] = {
                    "shared_mean": batch["rna_input"].new_zeros(
                        (batch_size, self.latent_dim)
                    ),
                    "shared_log_variance": batch["rna_input"].new_zeros(
                        (batch_size, self.latent_dim)
                    ),
                    "private_mean": batch["rna_input"].new_zeros(
                        (batch_size, self.private_dim)
                    ),
                    "private_log_variance": batch["rna_input"].new_zeros(
                        (batch_size, self.private_dim)
                    ),
                }
            else:
                coverage = values["coverage_input"]
                if not self.explicit_coverage_conditioning:
                    coverage = torch.zeros_like(coverage)
                encoder_input = torch.cat(
                    [values["rate_input"], coverage], dim=1
                )
                posteriors[view] = self.methylation_encoders[view](
                    encoder_input
                )
            reliability[view] = values["reliability"].clamp_min(0.0) * activation

        shared_samples = {}
        private_samples = {}
        gate_scores = []
        target_scores = []
        availability = []
        for view in self.view_names:
            posterior = posteriors[view]
            shared_samples[view] = self._sample(
                posterior["shared_mean"],
                posterior["shared_log_variance"],
                sample,
            )
            private_samples[view] = self._sample(
                posterior["private_mean"],
                posterior["private_log_variance"],
                sample,
            )
            available = reliability[view].squeeze(1) > 0
            prior = self._view_prior(view)
            gate_reliability = reliability[view]
            if not self.explicit_coverage_conditioning:
                gate_reliability = torch.ones_like(gate_reliability)
            score = self.gate_networks[view](
                torch.cat(
                    [posterior["shared_mean"], gate_reliability], dim=1
                )
            ).squeeze(1)
            score = score + math.log(prior)
            gate_scores.append(score)
            if self.explicit_coverage_conditioning:
                target_scores.append(reliability[view].squeeze(1) * prior)
            else:
                target_scores.append(available.to(dtype=score.dtype) * prior)
            availability.append(available)
        score_matrix = torch.stack(gate_scores, dim=1)
        availability_matrix = torch.stack(availability, dim=1)
        unavailable_rows = ~availability_matrix.any(dim=1)
        if torch.any(unavailable_rows):
            rows = torch.nonzero(unavailable_rows, as_tuple=False).flatten().detach().cpu().tolist()
            raise ValueError(f"No available input modality for batch rows {rows}; exclude or explicitly mark unavailable cells")
        score_matrix = score_matrix.masked_fill(
            ~availability_matrix, torch.finfo(score_matrix.dtype).min
        )
        learned_gate_weights = F.softmax(score_matrix, dim=1)
        target = torch.stack(target_scores, dim=1)
        target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)
        # Reliability-prior shrinkage prevents a flexible learned gate from
        # silently turning a multi-omic model into a single-modality model.
        # Explicit modes are used only for controlled module ablations.
        if self.gate_mode == "learned_prior":
            gate_weights = (
                (1.0 - self.gate_prior_mix) * learned_gate_weights
                + self.gate_prior_mix * target
            )
        elif self.gate_mode == "learned_only":
            gate_weights = learned_gate_weights
        elif self.gate_mode == "prior_only":
            gate_weights = target
        else:  # uniform over available views
            gate_weights = availability_matrix.to(dtype=target.dtype)
            gate_weights = gate_weights / gate_weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
        shared_stack = torch.stack(
            [shared_samples[view] for view in self.view_names], dim=1
        )
        fused = (gate_weights.unsqueeze(2) * shared_stack).sum(dim=1)

        rna_logits = self.rna_decoder(fused, private_samples["rna"])
        # The softmax only covers the selected RNA genes. Its exposure must
        # therefore count those same genes, not all genes in the source H5AD.
        # Keep the full library in the batch for input normalization and for
        # faithful inference/reproduction of explicitly marked old checkpoints.
        if self.rna_library_mode == "selected_genes":
            rna_proportions = F.softmax(rna_logits.float(), dim=1)
            rna_exposure = batch["rna_counts"].float().sum(dim=1, keepdim=True)
        else:
            rna_proportions = F.softmax(rna_logits, dim=1)
            rna_exposure = batch["rna_library"].float()
        rna_mean = rna_exposure.clamp_min(1.0) * rna_proportions
        methylation_probability = {}
        for view in self.methylation_views:
            if float(decoder_view_activation.get(view, 1.0)) <= 0.0:
                methylation_probability[view] = fused.new_zeros(
                    (fused.shape[0], self.methylation_features[view])
                )
            else:
                logits = self.methylation_decoders[view](
                    fused, private_samples[view]
                )
                methylation_probability[view] = torch.sigmoid(logits)

        return {
            "posteriors": posteriors,
            "shared_samples": shared_samples,
            "private_samples": private_samples,
            "fused_z": fused,
            "gate_weights": gate_weights,
            "learned_gate_weights": learned_gate_weights,
            "gate_target": target,
            "view_names": list(self.view_names),
            "rna_mean": rna_mean,
            "methylation_probability": methylation_probability,
            "anchor_z": self.anchor_projection(batch["joint_anchor"]),
        }

    def rna_only_forward(
        self,
        batch: Mapping[str, Any],
        *,
        sample: bool = False,
    ) -> dict[str, Any]:
        """Leak-free RNA-only inference zeroing and disabling every methylation view (mCG and mCH)."""
        masked_batch: dict[str, Any] = dict(batch)
        masked_meth: dict[str, dict[str, torch.Tensor]] = {}
        meth_in = batch.get("methylation", {})
        batch_size = int(batch["rna_input"].shape[0])
        device = batch["rna_input"].device
        dtype = batch["rna_input"].dtype
        for view in self.methylation_views:
            if view in meth_in:
                masked_meth[view] = {
                    key: torch.zeros_like(val) for key, val in meth_in[view].items()
                }
            else:
                n_feat = int(self.methylation_features[view])
                masked_meth[view] = {
                    "mc": torch.zeros((batch_size, n_feat), device=device, dtype=dtype),
                    "cov": torch.zeros((batch_size, n_feat), device=device, dtype=dtype),
                    "rate_input": torch.zeros((batch_size, n_feat), device=device, dtype=dtype),
                    "coverage_input": torch.zeros((batch_size, n_feat), device=device, dtype=dtype),
                    "reliability": torch.zeros((batch_size, 1), device=device, dtype=dtype),
                }
        masked_batch["methylation"] = masked_meth
        view_activation = {view: 0.0 for view in self.methylation_views}
        view_activation["rna"] = 1.0
        decoder_activation = {view: 1.0 for view in self.view_names}
        output = self.forward(
            masked_batch,
            sample=sample,
            view_activation=view_activation,
            decoder_view_activation=decoder_activation,
        )
        rna_index = self.view_names.index("rna")
        if not torch.allclose(
            output["gate_weights"][:, rna_index],
            torch.ones(batch_size, device=device, dtype=output["gate_weights"].dtype),
            atol=1e-6,
        ):
            raise AssertionError("RNA-only inference did not assign unit gate weight to RNA")
        if not sample:
            for view in self.methylation_views:
                if torch.count_nonzero(output["private_samples"][view]):
                    raise AssertionError(f"Hidden methylation private code is nonzero for {view}")
        return output

    def loss(
        self,
        batch: dict[str, Any],
        output: dict[str, Any],
        *,
        methylation_view_multipliers: dict[str, float] | None = None,
        active_views: Iterable[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        methylation_view_multipliers = (
            methylation_view_multipliers or {}
        )
        rna_dispersion = F.softplus(self.rna_log_dispersion) + 1e-4
        rna_reconstruction = negative_binomial_nll(
            batch["rna_counts"], output["rna_mean"], rna_dispersion
        )
        methylation_losses = []
        methylation_weights = []
        for view in self.methylation_views:
            weight = self._view_prior(view) * float(
                methylation_view_multipliers.get(view, 1.0)
            )
            if weight <= 0:
                continue
            concentration = (
                F.softplus(self.methylation_log_concentration[view]) + 1e-3
            )
            if self.methylation_likelihood == "mse_rate_x10":
                value = mse_rate_nll(
                    batch["methylation"][view]["mc"],
                    batch["methylation"][view]["cov"],
                    output["methylation_probability"][view],
                )
            else:
                value = beta_binomial_nll(
                    batch["methylation"][view]["mc"],
                    batch["methylation"][view]["cov"],
                    output["methylation_probability"][view],
                    concentration,
                )
            methylation_losses.append(value * weight)
            methylation_weights.append(weight)
        if methylation_losses:
            methylation_reconstruction = torch.stack(
                methylation_losses
            ).sum() / sum(methylation_weights)
        else:
            methylation_reconstruction = rna_reconstruction * 0.0

        active = set(output["posteriors"] if active_views is None else active_views)
        if not active or active.difference(output["posteriors"]):
            raise ValueError("active_views must be a non-empty subset of posterior views")
        kl_terms = []
        for view, posterior in output["posteriors"].items():
            if view not in active:
                continue
            kl_terms.append(
                _kl_standard_normal(
                    posterior["shared_mean"],
                    posterior["shared_log_variance"],
                )
                + _kl_standard_normal(
                    posterior["private_mean"],
                    posterior["private_log_variance"],
                )
            )
        kl = torch.stack(kl_terms).mean()
        cca_anchor = self.cca_anchor_loss(
            output["fused_z"], output["anchor_z"]
        )
        paired_contrastive = self.paired_contrastive_loss(
            output["posteriors"]
        )
        gate_entropy = self.gate_regularization_loss(
            output["learned_gate_weights"], output["gate_target"]
        )
        return {
            "rna_reconstruction": rna_reconstruction,
            "methylation_reconstruction": methylation_reconstruction,
            "kl": kl,
            "cca_anchor": cca_anchor,
            "paired_contrastive": paired_contrastive,
            "gate_entropy": gate_entropy,
        }

    @staticmethod
    def cca_anchor_loss(
        fused: torch.Tensor, anchor: torch.Tensor
    ) -> torch.Tensor:
        fused = (fused - fused.mean(dim=0)) / fused.std(
            dim=0, unbiased=False
        ).clamp_min(1e-4)
        anchor = (anchor - anchor.mean(dim=0)) / anchor.std(
            dim=0, unbiased=False
        ).clamp_min(1e-4)
        return (fused - anchor).square().mean()

    def paired_contrastive_loss(
        self, posteriors: dict[str, dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        rna = F.normalize(posteriors["rna"]["shared_mean"], dim=1)
        if not self.backbone_views:
            return rna.sum() * 0.0
        backbone = torch.stack(
            [
                posteriors[view]["shared_mean"]
                for view in self.backbone_views
            ],
            dim=0,
        ).mean(dim=0)
        backbone = F.normalize(backbone, dim=1)
        logits = rna @ backbone.T / self.contrastive_temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels)
        )

    @staticmethod
    def gate_regularization_loss(
        weights: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        safe_weights = weights.clamp_min(1e-8)
        safe_target = target.clamp_min(1e-8)
        calibration = (
            safe_weights
            * (safe_weights.log() - safe_target.log())
        ).sum(dim=1).mean()
        entropy = -(safe_weights * safe_weights.log()).sum(dim=1)
        maximum_entropy = math.log(weights.shape[1])
        entropy_deficit = (maximum_entropy - entropy).clamp_min(0).mean()
        return calibration + 0.1 * entropy_deficit

    @staticmethod
    def cell_graph_loss(
        source_z: torch.Tensor,
        target_z: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source_z = F.layer_norm(source_z, (source_z.shape[1],))
        target_z = F.layer_norm(target_z, (target_z.shape[1],))
        difference = (
            F.normalize(source_z, dim=1)
            - F.normalize(target_z, dim=1)
        ).square().sum(dim=1)
        if edge_weight is not None:
            difference = difference * edge_weight
        return difference.mean()

    def feature_graph_loss(
        self, links: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        rna_effect = self.rna_decoder.shared_effect.weight
        losses = []
        for view, index in links.items():
            if view not in self.methylation_decoders or index.numel() == 0:
                continue
            index = index.to(device=rna_effect.device, dtype=torch.long)
            rna_vectors = rna_effect[index[:, 0]]
            methylation_vectors = self.methylation_decoders[
                view
            ].shared_effect.weight[index[:, 1]]
            cosine = F.cosine_similarity(
                rna_vectors, methylation_vectors, dim=1
            )
            if view.startswith("promoter_"):
                # Promoter methylation is expected to oppose transcription.
                losses.append((1.0 + cosine).mean())
            else:
                # Gene-body direction is context dependent; retain association
                # strength without imposing an unsupported positive/negative sign.
                losses.append((1.0 - cosine.abs()).mean())
        if not losses:
            return rna_effect.sum() * 0.0
        return torch.stack(losses).mean()


def rna_only_forward(
    model: ScMeReg,
    batch: Mapping[str, Any],
    *,
    sample: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper calling `model.rna_only_forward(batch, sample=sample)`."""
    return model.rna_only_forward(batch, sample=sample)


ScMeRegFull = ScMeReg
