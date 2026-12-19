from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import validate_config


MODEL_SEEDS: tuple[int, ...] = (
    13,
    24,
    42,
    73,
    101,
    131,
    173,
    211,
    257,
    307,
)


@dataclass(frozen=True)
class ExpansionTarget:
    dataset: str
    variant: str
    base_config: Path
    active_methylation_views: tuple[str, ...]
    common_runner: bool


def build_expansion_config(
    base: Mapping[str, Any],
    *,
    target: ExpansionTarget,
    seed: int,
    output_directory: Path,
) -> dict[str, Any]:
    """Create one immutable model-seed config from a frozen prepared dataset."""
    if int(seed) not in MODEL_SEEDS:
        raise ValueError(f"seed {seed} is absent from the frozen 10-seed protocol")
    config = copy.deepcopy(dict(base))
    selected = tuple(config["preprocessing"]["methylation"]["selected_features"])
    requested = set(target.active_methylation_views)
    if not requested.issubset(selected):
        raise ValueError(
            f"{target.dataset}/{target.variant} requests unavailable views: "
            f"{sorted(requested.difference(selected))}"
        )

    config["seed"] = int(seed)
    # Preprocessing artifacts stay frozen. This field is varied only to retain
    # compatibility with the earlier per-seed configs; preprocessing is never
    # re-executed by the expansion queue.
    config["preprocessing"]["methylation"]["svr_seed"] = int(seed)
    config["dataset"]["name"] = f"{target.dataset}_{target.variant}_10SEED"
    config["training"]["output_directory"] = str(output_directory.resolve())
    config["training"]["multiseed_expansion"] = {
        "protocol": "SCMEREG_COMMON_FULL_TWO_DATASET_10SEED_V1",
        "dataset": target.dataset,
        "variant": target.variant,
        "model_seed": int(seed),
        "prepared_inputs_frozen": True,
        "labels_used_for_training_or_checkpoint_selection": False,
    }

    disabled = sorted(set(selected).difference(requested))
    if disabled:
        config["model"]["disabled_methylation_views"] = disabled
    else:
        config["model"].pop("disabled_methylation_views", None)

    validate_config(config)
    return config


def active_methylation_views(config: Mapping[str, Any]) -> tuple[str, ...]:
    selected = tuple(config["preprocessing"]["methylation"]["selected_features"])
    disabled = set(config["model"].get("disabled_methylation_views", []))
    return tuple(view for view in selected if view not in disabled)


def validate_completed_run(
    run_directory: Path,
    *,
    expected_cells: int,
    latent_dim: int = 32,
) -> dict[str, Any]:
    required = (
        "FINAL_REPRESENTATION_HEALTH.json",
        "TRAINING_SUMMARY.json",
        "RUN_METADATA.json",
        "best_label_free.pt",
        "fused_latent.npy",
        "gate_weights.csv.gz",
    )
    missing = [name for name in required if not (run_directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete run {run_directory}: {missing}")
    health = json.loads(
        (run_directory / "FINAL_REPRESENTATION_HEALTH.json").read_text()
    )
    if not bool(health.get("health_ok", False)):
        raise RuntimeError(f"representation health failed: {run_directory}")
    latent = np.load(run_directory / "fused_latent.npy", allow_pickle=False)
    expected_shape = (int(expected_cells), int(latent_dim))
    if latent.shape != expected_shape:
        raise ValueError(
            f"unexpected latent shape for {run_directory}: "
            f"{latent.shape} != {expected_shape}"
        )
    if not np.isfinite(latent).all():
        raise ValueError(f"non-finite latent values: {run_directory}")
    summary = json.loads((run_directory / "TRAINING_SUMMARY.json").read_text())
    metadata = json.loads((run_directory / "RUN_METADATA.json").read_text())
    stop_reason = summary.get("stop_reason", summary.get("stopped_reason"))
    if stop_reason is None:
        raise KeyError(
            f"TRAINING_SUMMARY.json lacks stop_reason/stopped_reason: {run_directory}"
        )
    return {
        "run_directory": str(run_directory.resolve()),
        "model_seed": int(metadata["seed"]),
        "best_epoch": int(summary["best_epoch"]),
        "epochs_completed": int(summary["epochs_completed"]),
        "stop_reason": str(stop_reason),
        "health_ok": True,
        "latent_shape": list(latent.shape),
        "latent_effective_rank": float(health["latent_effective_rank"]),
        "paired_retrieval_top1": float(health["paired_retrieval_top1"]),
    }
