from __future__ import annotations

import csv
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import h5py

from .data import PreparedDataset
from .model import ScMeReg
from .provenance import (core_source_fingerprint, feature_schema, model_semantics,
                         prepared_fingerprint, training_semantics, sha256_file)


@dataclass(frozen=True)
class Curriculum:
    kl: float
    alignment: float
    graph: float
    feature_graph: float
    gate: float
    auxiliary: float

    @staticmethod
    def _ramp(progress: float, start: float, end: float) -> float:
        value = np.clip((progress - start) / (end - start), 0.0, 1.0)
        # Smoothstep avoids abrupt gradient-scale changes at phase boundaries.
        return float(value * value * (3.0 - 2.0 * value))

    @classmethod
    def at(cls, epoch: int, reference_epochs: int) -> "Curriculum":
        progress = float(epoch) / max(int(reference_epochs), 1)
        return cls(
            kl=cls._ramp(progress, 0.00, 0.25),
            alignment=cls._ramp(progress, 0.10, 0.40),
            graph=cls._ramp(progress, 0.35, 0.65),
            feature_graph=cls._ramp(progress, 0.45, 0.75),
            gate=cls._ramp(progress, 0.10, 0.30),
            auxiliary=cls._ramp(progress, 0.35, 0.75),
        )


class Trainer:
    def __init__(self, config: dict[str, Any], *, evaluation: bool = False) -> None:
        # Persist resolved training semantics without mutating caller-owned
        # configurations (which may describe frozen historical experiments).
        self.config = copy.deepcopy(config)
        self.evaluation = bool(evaluation)
        config = self.config
        self.training = config["training"]
        self.model_settings = config["model"]
        self.model_settings.setdefault("rna_library_mode", "selected_genes")
        self.rna_only_control = bool(
            self.model_settings.get("rna_only_control", False)
        )
        self.methylation_only_control = bool(
            self.model_settings.get("methylation_only_control", False)
        )
        self.disabled_methylation_views = frozenset(
            self.model_settings.get("disabled_methylation_views", [])
        )
        self.seed = int(config.get("seed", 0))
        self._seed_everything(self.seed)
        requested_device = self.training.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(requested_device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.data = PreparedDataset(
            config["dataset"]["prepared_directory"],
            latent_dim=int(self.model_settings["latent_dim"]),
            seed=self.seed,
            beta_prior_strength=float(
                config["preprocessing"]["methylation"][
                    "beta_prior_strength"
                ]
            ),
            cell_graph_directory=self.model_settings.get(
                "cell_graph_directory"
            ),
            inactive_methylation_views=self.disabled_methylation_views,
            anchor_views=(
                ()
                if self.evaluation or self.rna_only_control or self.methylation_only_control
                else config["preprocessing"]["cell_graph"]["include_views"]
            ),
        )
        # A methylation-only control must not invent a representation for a
        # cell with zero coverage in every active view, or re-enable its RNA.
        original_cells = self.data.cell_ids.astype(str).copy()
        available = np.ones(self.data.n_cells, dtype=bool)
        if self.methylation_only_control:
            available[:] = False
            for view in self.data.methylation_views:
                if view not in self.disabled_methylation_views:
                    available |= np.asarray(self.data.cov[view].sum(axis=1)).ravel() > 0
            if available.sum() < 2:
                raise ValueError('methylation-only control needs at least two cells with available active methylation')
            if not available.all():
                self.data.restrict_cells(np.flatnonzero(available))
        self.input_availability = pd.DataFrame({
            'cell_id': original_cells, 'prepared_row': np.arange(len(original_cells)),
            'input_available': available,
            'exclusion_reason': np.where(available, '', 'no_observed_active_methylation'),
        })
        self.model = ScMeReg(
            rna_features=self.data.rna_features,
            methylation_features=self.data.methylation_features,
            latent_dim=int(self.model_settings["latent_dim"]),
            private_dim=int(self.model_settings["private_dim"]),
            hidden_dim=int(self.model_settings["hidden_dim"]),
            dropout=float(self.model_settings["encoder_dropout"]),
            anchor_dim=int(self.model_settings["latent_dim"]),
            backbone_views=self.model_settings["methylation_backbone_views"],
            auxiliary_view_weights=self.model_settings[
                "auxiliary_view_weights"
            ],
            gate_prior_mix=float(
                self.model_settings.get("gate_prior_mix", 0.25)
            ),
            gate_mode=str(self.model_settings.get("gate_mode", "learned_prior")),
            explicit_coverage_conditioning=self.model_settings.get(
                "explicit_coverage_conditioning", True
            ),
            methylation_likelihood=str(
                self.model_settings.get(
                    "methylation_likelihood", "beta_binomial"
                )
            ),
            rna_library_mode=self.model_settings["rna_library_mode"],
            contrastive_temperature=float(self.model_settings.get("contrastive_temperature", 0.2)),
        ).to(self.device)
        unknown_disabled = self.disabled_methylation_views.difference(
            self.model.methylation_views
        )
        if unknown_disabled:
            raise ValueError(
                "disabled methylation views are absent from prepared data: "
                f"{sorted(unknown_disabled)}"
            )
        backbone_disabled = self.disabled_methylation_views.intersection(
            self.model.backbone_views
        )
        if backbone_disabled:
            raise ValueError(
                "backbone methylation views cannot be disabled: "
                f"{sorted(backbone_disabled)}"
            )
        self.view_activation = {
            view: 0.0 if view in self.disabled_methylation_views else 1.0
            for view in self.model.methylation_views
        }
        if self.methylation_only_control:
            self.view_activation["rna"] = 0.0
        self.active_view_names = {
            *(set() if self.methylation_only_control else {"rna"}),
            *(
                view
                for view in self.model.methylation_views
                if view not in self.disabled_methylation_views
            ),
        }
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.training["learning_rate"]),
            weight_decay=float(self.training["weight_decay"]),
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=max(
                5, int(self.training["early_stopping_patience"]) // 3
            ),
            threshold=float(
                self.training["early_stopping_relative_delta"]
            ),
            threshold_mode="rel",
            min_lr=1e-6,
        )
        self.output = Path(
            self.training.get(
                "output_directory",
                Path("runs") / config["dataset"]["name"],
            )
        )
        if not self.evaluation:
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "checkpoints").mkdir(exist_ok=True)
            (self.output / "view_latents").mkdir(exist_ok=True)
        self.loss_weights = {
            key: float(value)
            for key, value in self.training["loss_weights"].items()
        }
        self.feature_links = {
            view: torch.as_tensor(
                links, dtype=torch.long, device=self.device
            )
            for view, links in self.data.feature_links().items()
        }
        self.rng = np.random.default_rng(self.seed)
        self.history: list[dict[str, Any]] = []
        self.best_epoch = 0
        self.best_metric = math.inf
        self.start_epoch = 1
        self.mixed_precision = bool(
            self.training.get("mixed_precision", True)
            and self.device.type == "cuda"
        )
        self._prepared_identity = prepared_fingerprint(self.data.directory) if not self.evaluation else None
        self._write_run_metadata()

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _cell_split_fields(self) -> dict[str, Any]:
        for key in ("matched_mask_experiment", "cell_holdout"):
            contract = self.training.get(key)
            if contract:
                return {
                    "cell_split": contract.get("protocol", key),
                    "cell_split_details": copy.deepcopy(contract),
                }
        contract = self.data.report.get("input_contract", {})
        if contract.get("cell_subset_applied", False):
            return {"cell_split": "prepared_cell_subset", "cell_split_details": {
                "training_cells": self.data.n_cells,
                "source_cells": contract.get("source_n_cells"),
            }}
        return {"cell_split": "none_all_paired_cells_used_for_unsupervised_training"}

    def _write_run_metadata(self) -> None:
        if self.evaluation:
            return
        metadata = {
            "dataset": self.config["dataset"]["name"],
            "prepared_directory": self.config["dataset"][
                "prepared_directory"
            ],
            "cells": self.data.n_cells,
            "prepared_cells": len(self.input_availability),
            "excluded_no_input_cells": int((~self.input_availability.input_available).sum()),
            "input_availability_policy": "exclude_no_active_modality_without_RNA_fallback",
            "rna_features": self.data.rna_features,
            "methylation_features": self.data.methylation_features,
            "parameters": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
            "device": str(self.device),
            "mixed_precision": self.mixed_precision,
            **self._cell_split_fields(),
            "rna_library_mode": self.model.rna_library_mode,
            "rna_reconstruction_target": "selected_RNA_gene_counts",
            "rna_input_normalization_library": "all_source_RNA_genes",
            "loaded_checkpoint": getattr(self, "loaded_checkpoint", None),
            "seed": self.seed,
            "config": self.config,
        }
        path = self.output / 'RUN_METADATA.json'
        if path.is_file():
            previous = json.loads(path.read_text())
            if previous.get('config') != self.config:
                raise ValueError('Refusing to overwrite training metadata with a different configuration')
            return
        self._write_json(path, metadata)
        self.input_availability.to_csv(self.output / 'INPUT_AVAILABILITY.csv.gz', index=False)

    def _checkpoint_contract(self, *, resume: bool) -> dict:
        result = {'model': model_semantics(self.config, self.model),
                  'features': feature_schema(self.data),
                  'beta_prior_strength': self.data.beta_prior_strength}
        if resume:
            from .provenance import cell_graph_fingerprint, array_id_digest
            result.update(training_semantics(self.config))
            result['prepared'] = self._prepared_identity
            result['cell_graph'] = cell_graph_fingerprint(self.data)
            result['effective_cell_ids'] = array_id_digest(self.data.cell_ids)
            result['source'] = core_source_fingerprint()
        return result

    def _view_multipliers(
        self, curriculum: Curriculum
    ) -> dict[str, float]:
        backbone = set(self.model.backbone_views)
        multipliers = {
            view: (
                0.0
                if view in self.disabled_methylation_views
                else (1.0 if view in backbone else curriculum.auxiliary)
            )
            for view in self.model.methylation_views
        }
        if getattr(self, "methylation_only_control", False):
            multipliers["rna"] = 0.0
        return multipliers

    def _component_weights(
        self, curriculum: Curriculum
    ) -> dict[str, float]:
        return {
            "rna_reconstruction": self.loss_weights[
                "rna_reconstruction"
            ],
            "methylation_reconstruction": self.loss_weights[
                "methylation_reconstruction"
            ],
            "kl": self.loss_weights["kl"] * curriculum.kl,
            "cca_anchor": self.loss_weights["cca_anchor"]
            * curriculum.alignment,
            "paired_contrastive": self.loss_weights[
                "paired_contrastive"
            ]
            * curriculum.alignment,
            "cell_graph": self.loss_weights["cell_graph"]
            * curriculum.graph,
            "feature_graph": self.loss_weights["feature_graph"]
            * curriculum.feature_graph,
            "gate_entropy": self.loss_weights["gate_entropy"]
            * curriculum.gate,
        }

    def _batch_graph_loss(
        self, indices: np.ndarray, fused_z: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        source, target, weight = self.data.induced_graph(indices)
        if source.size == 0:
            return fused_z.sum() * 0.0, 0
        source_tensor = torch.as_tensor(
            source, dtype=torch.long, device=self.device
        )
        target_tensor = torch.as_tensor(
            target, dtype=torch.long, device=self.device
        )
        weight_tensor = torch.as_tensor(
            weight, dtype=fused_z.dtype, device=self.device
        )
        return (
            self.model.cell_graph_loss(
                fused_z[source_tensor],
                fused_z[target_tensor],
                weight_tensor,
            ),
            int(source.size),
        )

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        curriculum = Curriculum.at(
            epoch, int(self.training["curriculum_reference_epochs"])
        )
        multipliers = self._view_multipliers(curriculum)
        weights = self._component_weights(curriculum)
        totals = {key: 0.0 for key in weights}
        totals["optimized_total"] = 0.0
        totals["stationary_total"] = 0.0
        batch_count = 0
        graph_edges = 0
        batch_size = int(self.training["batch_size"])
        for indices in self.data.shuffled_batches(
            batch_size, rng=self.rng
        ):
            batch = self.data.get_batch(indices, device=self.device)
            self.optimizer.zero_grad(set_to_none=True)
            autocast = torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.mixed_precision,
            )
            with autocast:
                output = self.model(
                    batch,
                    sample=True,
                    view_activation=multipliers,
                )
                components = self.model.loss(
                    batch,
                    output,
                    methylation_view_multipliers=multipliers,
                    active_views=self.active_view_names,
                )
                components["cell_graph"], batch_edges = (
                    self._batch_graph_loss(indices, output["fused_z"])
                )
                components["feature_graph"] = (
                    self.model.feature_graph_loss(self.feature_links)
                )
                total = sum(
                    components[name] * weight
                    for name, weight in weights.items()
                )
                stationary = sum(
                    components[name]
                    * self.loss_weights.get(name, 0.0)
                    for name in weights
                )
            if not torch.isfinite(total):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch}, batch {batch_count}"
                )
            total.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                float(self.training["gradient_clip_norm"]),
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(
                    f"Non-finite gradient at epoch {epoch}"
                )
            self.optimizer.step()
            batch_count += 1
            graph_edges += batch_edges
            for name in weights:
                totals[name] += float(components[name].detach())
            totals["optimized_total"] += float(total.detach())
            totals["stationary_total"] += float(stationary.detach())
        means = {key: value / batch_count for key, value in totals.items()}
        means["graph_edges_seen"] = float(graph_edges)
        means.update(
            {
                "curriculum_kl": curriculum.kl,
                "curriculum_alignment": curriculum.alignment,
                "curriculum_graph": curriculum.graph,
                "curriculum_feature_graph": curriculum.feature_graph,
                "curriculum_gate": curriculum.gate,
                "curriculum_auxiliary": curriculum.auxiliary,
            }
        )
        return means

    @torch.no_grad()
    def representation_health(self) -> dict[str, float | bool]:
        self.model.eval()
        fused_blocks = []
        rna_blocks = []
        backbone_blocks = []
        anchor_blocks = []
        gate_blocks = []
        batch_size = int(self.training["batch_size"])
        for start in range(0, self.data.n_cells, batch_size):
            indices = np.arange(
                start, min(start + batch_size, self.data.n_cells)
            )
            batch = self.data.get_batch(indices, device=self.device)
            output = self.model(
                batch, sample=False, view_activation=self.view_activation
            )
            fused_blocks.append(output["fused_z"].float().cpu().numpy())
            rna_blocks.append(
                output["posteriors"]["rna"]["shared_mean"]
                .float()
                .cpu()
                .numpy()
            )
            if self.model.backbone_views:
                backbone_blocks.append(
                    torch.stack(
                        [
                            output["posteriors"][view]["shared_mean"]
                            for view in self.model.backbone_views
                        ],
                        dim=0,
                    )
                    .mean(dim=0)
                    .float()
                    .cpu()
                    .numpy()
                )
            anchor_blocks.append(
                output["anchor_z"].float().cpu().numpy()
            )
            gate_blocks.append(
                output["gate_weights"].float().cpu().numpy()
            )
        fused = np.concatenate(fused_blocks)
        rna = np.concatenate(rna_blocks)
        anchor = np.concatenate(anchor_blocks)
        gates = np.concatenate(gate_blocks)
        centered = fused - fused.mean(axis=0, keepdims=True)
        singular = np.linalg.svd(centered, compute_uv=False)
        probability = singular / max(float(singular.sum()), 1e-12)
        effective_rank = float(
            np.exp(-(probability * np.log(probability + 1e-12)).sum())
        )
        variance = centered.var(axis=0)
        gate_mean = gates.mean(axis=0)
        if backbone_blocks:
            backbone = np.concatenate(backbone_blocks)
            rna_normalized = rna / np.maximum(
                np.linalg.norm(rna, axis=1, keepdims=True), 1e-8
            )
            backbone_normalized = backbone / np.maximum(
                np.linalg.norm(backbone, axis=1, keepdims=True), 1e-8
            )
            retrieval_correct = 0
            retrieval_chunk = 512
            for start in range(0, self.data.n_cells, retrieval_chunk):
                end = min(start + retrieval_chunk, self.data.n_cells)
                similarity = (
                    rna_normalized[start:end] @ backbone_normalized.T
                )
                retrieval_correct += int(
                    (
                        similarity.argmax(axis=1)
                        == np.arange(start, end, dtype=np.int64)
                    ).sum()
                )
            paired_retrieval = retrieval_correct / self.data.n_cells
        else:
            paired_retrieval = None
        fused_normalized = centered / np.maximum(
            np.linalg.norm(centered, axis=1, keepdims=True), 1e-8
        )
        source = np.asarray(self.data.edge_index[0])
        target = np.asarray(self.data.edge_index[1])
        graph_cosine = float(
            np.einsum(
                "ij,ij->i",
                fused_normalized[source],
                fused_normalized[target],
            ).mean()
        )
        fused_z = (
            fused - fused.mean(axis=0, keepdims=True)
        ) / np.maximum(fused.std(axis=0, keepdims=True), 1e-8)
        anchor_z = (
            anchor - anchor.mean(axis=0, keepdims=True)
        ) / np.maximum(anchor.std(axis=0, keepdims=True), 1e-8)
        anchor_correlation = float((fused_z * anchor_z).mean())
        finite = bool(
            np.isfinite(fused).all()
            and np.isfinite(gates).all()
            and np.isfinite(anchor).all()
        )
        active_view_count = len(self.active_view_names)
        gate_healthy = bool(
            float(gate_mean.max()) <= 0.90
            if active_view_count > 1
            else np.isclose(float(gate_mean.max()), 1.0, atol=1e-6)
        )
        healthy = bool(
            finite
            and effective_rank >= max(4.0, self.model.latent_dim * 0.25)
            and float(variance.min()) >= 1e-6
            and gate_healthy
        )
        result: dict[str, float | bool | None] = {
            "health_ok": healthy,
            "latent_effective_rank": effective_rank,
            "latent_variance_min": float(variance.min()),
            "latent_variance_median": float(np.median(variance)),
            "maximum_mean_gate": float(gate_mean.max()),
            "active_view_count": int(active_view_count),
            "gate_health_applicable_to_multiview": bool(
                active_view_count > 1
            ),
            "paired_retrieval_top1": (
                None
                if paired_retrieval is None
                else float(paired_retrieval)
            ),
            "paired_retrieval_applicable": bool(backbone_blocks),
            "cell_graph_edge_cosine": graph_cosine,
            "anchor_dimension_correlation": anchor_correlation,
        }
        for view, value in zip(self.model.view_names, gate_mean):
            result[f"gate_mean_{view}"] = float(value)
        return result

    def fit(self, *, resume: str | Path | None = None) -> dict[str, Any]:
        if self.evaluation:
            raise RuntimeError('An evaluation-only Trainer cannot train')
        if resume is not None:
            self.load_checkpoint(resume)
        from itertools import count

        maximum_epochs = self.training["max_epochs"]
        minimum_epochs = int(self.training["minimum_epochs"])
        patience = int(self.training["early_stopping_patience"])
        check_interval = int(
            self.training["representation_check_interval"]
        )
        checkpoint_interval = int(self.training["checkpoint_interval"])
        resume_interval = int(
            self.training.get("resume_checkpoint_interval", 5)
        )
        smoothing_window = int(
            self.training["selection_smoothing_window"]
        )
        relative_delta = float(
            self.training["early_stopping_relative_delta"]
        )
        stopped_reason = "maximum_epochs"
        started = time.time()
        epochs = (
            count(self.start_epoch)
            if maximum_epochs is None
            else range(self.start_epoch, int(maximum_epochs) + 1)
        )
        for epoch in epochs:
            epoch_started = time.time()
            row: dict[str, Any] = {"epoch": epoch}
            row.update(self.train_epoch(epoch))
            stationary_values = [
                float(item["stationary_total"])
                for item in self.history[-(smoothing_window - 1) :]
            ] + [float(row["stationary_total"])]
            smoothed = float(np.mean(stationary_values))
            row["stationary_smoothed"] = smoothed
            row["learning_rate"] = float(
                self.optimizer.param_groups[0]["lr"]
            )
            row["epoch_seconds"] = time.time() - epoch_started
            health = None
            save_best = False
            if epoch % check_interval == 0 or epoch == maximum_epochs:
                health = self.representation_health()
                row.update(health)
                if epoch >= minimum_epochs and bool(health["health_ok"]):
                    required_improvement = (
                        self.best_metric * relative_delta
                        if math.isfinite(self.best_metric)
                        else 0.0
                    )
                    if smoothed < self.best_metric - required_improvement:
                        self.best_metric = smoothed
                        self.best_epoch = epoch
                        save_best = True
            self.history.append(row)
            self._write_history()
            curriculum_complete_epoch = math.ceil(
                0.75
                * int(self.training["curriculum_reference_epochs"])
            )
            if epoch >= curriculum_complete_epoch:
                self.scheduler.step(smoothed)
            # Resume checkpoints must contain the same completed epoch in the
            # weights, history, RNG and scheduler states.
            if save_best:
                self.save_checkpoint(self.output / "best_label_free.pt", epoch)
            if epoch % checkpoint_interval == 0:
                self.save_checkpoint(
                    self.output
                    / "checkpoints"
                    / f"epoch_{epoch:04d}.pt",
                    epoch,
                )
            if epoch == 1 or epoch % resume_interval == 0:
                self.save_checkpoint(self.output / "last.pt", epoch)
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "optimized_total": row["optimized_total"],
                        "stationary_smoothed": smoothed,
                        "best_epoch": self.best_epoch,
                        "lr": row["learning_rate"],
                        "health_ok": (
                            None
                            if health is None
                            else bool(health["health_ok"])
                        ),
                        "seconds": row["epoch_seconds"],
                    }
                ),
                flush=True,
            )
            if (
                epoch >= minimum_epochs
                and self.best_epoch > 0
                and epoch % check_interval == 0
                and epoch - self.best_epoch >= patience
            ):
                stopped_reason = "label_free_plateau"
                break
        if self.best_epoch == 0:
            # Defensive fallback: this is explicitly marked and never hidden.
            final_epoch = int(self.history[-1]["epoch"])
            self.best_epoch = final_epoch
            self.best_metric = float(
                self.history[-1]["stationary_smoothed"]
            )
            self.save_checkpoint(
                self.output / "best_label_free.pt", final_epoch
            )
            stopped_reason += "_health_fallback"
        self.load_checkpoint(
            self.output / "best_label_free.pt", restore_optimizer=False
        )
        self.export_embeddings()
        summary = {
            "status": "complete",
            "stopped_reason": stopped_reason,
            "epochs_completed": int(self.history[-1]["epoch"]),
            "best_epoch": int(self.best_epoch),
            "best_label_free_metric": float(self.best_metric),
            "elapsed_seconds": time.time() - started,
            **self._cell_split_fields(),
            "rna_library_mode": self.model.rna_library_mode,
            "selection_used_cell_type_labels": False,
            "cells_used": self.data.n_cells,
            "excluded_no_input_cells": int((~self.input_availability.input_available).sum()),
            "checkpoint_format_version": 3,
            "source_sha256": core_source_fingerprint(),
            "training_semantics": training_semantics(self.config),
            "prepared_identity": self._prepared_identity,
            "checkpoint_sha256": sha256_file(self.output / 'best_label_free.pt'),
        }
        self._write_json(self.output / "TRAINING_SUMMARY.json", summary)
        return summary

    def save_checkpoint(self, path: str | Path, epoch: int) -> None:
        path = Path(path)
        state = {
            "checkpoint_format_version": 3,
            "scientific_contract": {'resume': self._checkpoint_contract(resume=True),
                                    'inference': self._checkpoint_contract(resume=False)},
            "rna_library_mode": self.model.rna_library_mode,
            "epoch": int(epoch),
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "best_epoch": int(self.best_epoch),
            "best_metric": float(self.best_metric),
            "history": self.history,
            "numpy_rng_state": self.rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
            "config": self.config,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        restore_optimizer: bool = True,
    ) -> None:
        state = torch.load(
            path, map_location=self.device, weights_only=False
        )
        checkpoint_mode = state.get(
            "rna_library_mode",
            state.get("config", {}).get("model", {}).get(
                "rna_library_mode", "legacy_full_library"
            ),
        )
        if checkpoint_mode not in {"selected_genes", "legacy_full_library"}:
            raise ValueError(f"Unsupported checkpoint rna_library_mode: {checkpoint_mode}")
        if restore_optimizer and checkpoint_mode != self.model.rna_library_mode:
            raise ValueError(
                "RNA reconstruction mode differs from checkpoint rna_library_mode; "
                "start corrected training from scratch, or load with "
                "restore_optimizer=False for historical inference only."
            )
        saved_history = state.get("history", [])
        if restore_optimizer and int(state["epoch"]) > 0 and (
            not saved_history or int(saved_history[-1]["epoch"]) != int(state["epoch"])
        ):
            raise ValueError(
                "Checkpoint history is not at the saved epoch boundary; resume "
                "from last.pt or an epoch checkpoint, not this old best checkpoint."
            )
        contracts = state.get('scientific_contract')
        if contracts:
            expected = copy.deepcopy(contracts['resume' if restore_optimizer else 'inference'])
            actual = self._checkpoint_contract(resume=restore_optimizer)
            if restore_optimizer:
                actual['prepared'] = prepared_fingerprint(self.data.directory)
            if not restore_optimizer:
                # Legacy exposure changes RNA count scaling, not methylation
                # forward inference. Other model semantics must still match.
                expected['model'].pop('rna_library_mode', None)
                actual['model'].pop('rna_library_mode', None)
            if expected != actual:
                raise ValueError('Checkpoint scientific contract/configuration or feature schema differs')
        elif restore_optimizer:
            raise ValueError('Unversioned checkpoint scientific contract cannot be verified for resume')
        else:
            expected = model_semantics(state.get('config', {}))
            actual = model_semantics(self.config, self.model)
            expected.pop('rna_library_mode', None)
            actual.pop('rna_library_mode', None)
            if expected != actual:
                raise ValueError('Legacy checkpoint model semantic configuration differs')
        self.model.load_state_dict(state["model_state"])
        self.model.rna_library_mode = checkpoint_mode
        self.model_settings["rna_library_mode"] = checkpoint_mode
        self.loaded_checkpoint = {"path": str(Path(path).resolve()),
                                  "rna_library_mode": checkpoint_mode}
        self.best_epoch = int(state.get("best_epoch", 0))
        self.best_metric = float(state.get("best_metric", math.inf))
        if restore_optimizer:
            self.optimizer.load_state_dict(state["optimizer_state"])
            self.scheduler.load_state_dict(state["scheduler_state"])
            self.history = list(state.get("history", []))
            self.start_epoch = int(state["epoch"]) + 1
            if "numpy_rng_state" in state:
                self.rng.bit_generator.state = state["numpy_rng_state"]
            if "torch_rng_state" in state:
                torch.set_rng_state(state["torch_rng_state"].cpu())
            if (
                torch.cuda.is_available()
                and state.get("cuda_rng_state") is not None
            ):
                torch.cuda.set_rng_state_all(
                    [
                        generator_state.cpu()
                        for generator_state in state["cuda_rng_state"]
                    ]
                )
        # Loading a checkpoint must not replace frozen training provenance.

    @torch.no_grad()
    def export_embeddings(self) -> None:
        self.model.eval()
        fused_blocks = []
        gate_blocks = []
        shared_blocks = {
            view: [] for view in self.model.view_names
        }
        private_blocks = {
            view: [] for view in self.model.view_names
        }
        batch_size = int(self.training["batch_size"])
        for start in range(0, self.data.n_cells, batch_size):
            indices = np.arange(
                start, min(start + batch_size, self.data.n_cells)
            )
            batch = self.data.get_batch(indices, device=self.device)
            output = self.model(
                batch, sample=False, view_activation=self.view_activation
            )
            fused_blocks.append(output["fused_z"].float().cpu().numpy())
            gate_blocks.append(
                output["gate_weights"].float().cpu().numpy()
            )
            for view in self.model.view_names:
                shared_blocks[view].append(
                    output["posteriors"][view]["shared_mean"]
                    .float()
                    .cpu()
                    .numpy()
                )
                private_blocks[view].append(
                    output["posteriors"][view]["private_mean"]
                    .float()
                    .cpu()
                    .numpy()
                )
        fused = np.concatenate(fused_blocks).astype(np.float32)
        gates = np.concatenate(gate_blocks).astype(np.float32)
        np.save(self.output / "fused_latent.npy", fused)
        np.save(self.output / "cell_ids.npy", self.data.cell_ids.astype(str))
        for view in self.model.view_names:
            np.save(
                self.output / "view_latents" / f"{view}_shared.npy",
                np.concatenate(shared_blocks[view]).astype(np.float32),
            )
            np.save(
                self.output / "view_latents" / f"{view}_private.npy",
                np.concatenate(private_blocks[view]).astype(np.float32),
            )
        gate_frame = pd.DataFrame(
            gates,
            index=self.data.cell_ids.astype(str),
            columns=self.model.view_names,
        )
        gate_frame.index.name = "cell_id"
        gate_frame.to_csv(
            self.output / "gate_weights.csv.gz", compression="gzip"
        )
        effects = {
            "rna": (
                self.model.rna_decoder.shared_effect.weight.detach()
                .float()
                .cpu()
                .numpy()
            )
        }
        effects.update(
            {
                view: (
                    self.model.methylation_decoders[
                        view
                    ].shared_effect.weight.detach()
                    .float()
                    .cpu()
                    .numpy()
                )
                for view in self.model.methylation_views
            }
        )
        np.savez_compressed(
            self.output / "decoder_shared_effects.npz", **effects
        )
        health = self.representation_health()
        self._write_json(
            self.output / "FINAL_REPRESENTATION_HEALTH.json", health
        )

    @torch.no_grad()
    def export_imputed_methylation(self) -> None:
        """Export dense decoder means and aleatoric beta uncertainty by view."""

        self.model.eval()
        destination = self.output / "imputed_methylation"
        destination.mkdir(exist_ok=True)
        np.save(self.output / 'cell_ids.npy', self.data.cell_ids.astype(str))
        handles: dict[str, h5py.File] = {}
        means: dict[str, Any] = {}
        variances: dict[str, Any] = {}
        try:
            for view, feature_count in self.data.methylation_features.items():
                handle = h5py.File(destination / f"{view}.h5", "w")
                handles[view] = handle
                chunks = (min(16, self.data.n_cells), min(1024, feature_count))
                means[view] = handle.create_dataset(
                    "mean_probability",
                    shape=(self.data.n_cells, feature_count),
                    dtype=np.float16,
                    chunks=chunks,
                    compression="lzf",
                )
                variances[view] = handle.create_dataset(
                    "beta_variance",
                    shape=(self.data.n_cells, feature_count),
                    dtype=np.float16,
                    chunks=chunks,
                    compression="lzf",
                )
                concentration = (
                    F.softplus(
                        self.model.methylation_log_concentration[view]
                    )
                    + 1e-3
                )
                handle.create_dataset(
                    "feature_concentration",
                    data=concentration.float().cpu().numpy(),
                )
                handle.attrs["view"] = view
                handle.attrs["best_epoch"] = int(self.best_epoch)
                handle.attrs["cell_ids_file"] = str(
                    self.output / "cell_ids.npy"
                )
                handle.attrs["feature_ids_file"] = str(
                    self.data.directory / f"{view}_feature_ids.npy"
                )
                handle.attrs[
                    "uncertainty_definition"
                ] = "p*(1-p)/(concentration+1); aleatoric beta variance"
            batch_size = int(self.training["batch_size"])
            for start in range(0, self.data.n_cells, batch_size):
                end = min(start + batch_size, self.data.n_cells)
                indices = np.arange(start, end)
                batch = self.data.get_batch(indices, device=self.device)
                output = self.model(
                    batch, sample=False, view_activation=self.view_activation
                )
                for view in self.model.methylation_views:
                    probability = output["methylation_probability"][
                        view
                    ].float()
                    concentration = (
                        F.softplus(
                            self.model.methylation_log_concentration[view]
                        )
                        + 1e-3
                    )
                    beta_variance = (
                        probability
                        * (1.0 - probability)
                        / (concentration + 1.0)
                    )
                    means[view][start:end] = (
                        probability.cpu().numpy().astype(np.float16)
                    )
                    variances[view][start:end] = (
                        beta_variance.cpu().numpy().astype(np.float16)
                    )
        finally:
            for handle in handles.values():
                handle.close()

    @torch.no_grad()
    def export_regulatory_links(self) -> None:
        """Export exact gene-ID links with signed decoder-effect evidence."""

        rna_annotations = pd.read_csv(
            self.data.directory / "rna_feature_annotations.csv.gz"
        )
        rna_effect = (
            self.model.rna_decoder.shared_effect.weight.detach()
            .float()
            .cpu()
        )
        rows: list[dict[str, Any]] = []
        for view, links in self.data.feature_links().items():
            annotations = pd.read_csv(
                self.data.directory
                / f"{view}_feature_annotations.csv.gz"
            )
            methylation_effect = (
                self.model.methylation_decoders[
                    view
                ].shared_effect.weight.detach()
                .float()
                .cpu()
            )
            for rna_index, methylation_index in links:
                rna_index = int(rna_index)
                methylation_index = int(methylation_index)
                cosine = float(
                    F.cosine_similarity(
                        rna_effect[rna_index][None, :],
                        methylation_effect[methylation_index][None, :],
                    ).item()
                )
                promoter = view.startswith("promoter_")
                rows.append(
                    {
                        "gene_id": rna_annotations.iloc[rna_index].get(
                            "gene_id", ""
                        ),
                        "gene_name": rna_annotations.iloc[rna_index].get(
                            "gene_name", ""
                        ),
                        "rna_feature_index": rna_index,
                        "rna_feature_id": self.data.rna_feature_ids[
                            rna_index
                        ],
                        "methylation_view": view,
                        "methylation_feature_index": methylation_index,
                        "methylation_feature_id": self.data.feature_ids[view][
                            methylation_index
                        ],
                        "shared_effect_cosine": cosine,
                        "expected_direction": (
                            "opposite" if promoter else "direction_not_imposed"
                        ),
                        "direction_consistency": (
                            -cosine if promoter else abs(cosine)
                        ),
                    }
                )
        frame = pd.DataFrame(rows).sort_values(
            ["direction_consistency", "gene_id"],
            ascending=[False, True],
        )
        frame.to_csv(
            self.output / "gene_regulatory_links.csv.gz",
            index=False,
            compression="gzip",
        )

    def _write_history(self) -> None:
        if not self.history:
            return
        keys = sorted(
            {key for row in self.history for key in row.keys()},
            key=lambda key: (key != "epoch", key),
        )
        path = self.output / "training_history.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.history)
        temporary.replace(path)

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(path)
