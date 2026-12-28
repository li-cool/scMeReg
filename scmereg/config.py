from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping


def resolve_artifact_path(value: str | Path, *, base: str | Path | None = None, project: str | Path | None = None) -> Path:
    """Resolve relative or `<PROJECT_ROOT>`-templated paths against the repository root."""
    project_root = Path(project) if project is not None else Path(__file__).resolve().parents[1]
    path = Path(str(value).replace("<PROJECT_ROOT>", str(project_root)))
    if not path.is_absolute():
        path = (Path(base) if base is not None else project_root) / path
    return path


def load_config(path: str | Path) -> dict[str, Any]:
    path = resolve_artifact_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    project_root = Path(__file__).resolve().parents[1]

    def resolve_references(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: resolve_references(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve_references(item) for item in value]
        if isinstance(value, str) and "<PROJECT_ROOT>" in value:
            return value.replace("<PROJECT_ROOT>", str(project_root))
        return value

    config = resolve_references(config)
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    required_top = {"protocol_version", "dataset", "preprocessing", "model", "training"}
    missing = required_top.difference(config)
    if missing:
        raise ValueError(f"Configuration is missing keys: {sorted(missing)}")

    dataset = config["dataset"]
    for key in ("name", "input_h5ad", "prepared_directory"):
        if key not in dataset:
            raise ValueError(f"dataset.{key} is required")

    prep = config["preprocessing"]
    if "rna" not in prep or "methylation" not in prep:
        raise ValueError("Both preprocessing.rna and preprocessing.methylation are required")

    rna = prep["rna"]
    if int(rna["n_hvg"]) <= 0:
        raise ValueError("preprocessing.rna.n_hvg must be positive")
    _validate_fraction(rna["minimum_detected_fraction"], "minimum_detected_fraction")

    methylation = prep["methylation"]
    _validate_fraction(
        methylation["minimum_observed_fraction"], "minimum_observed_fraction"
    )
    if not methylation.get("selected_features"):
        raise ValueError("At least one methylation view is required")
    for view, count in methylation["selected_features"].items():
        region, separator, context = view.rpartition("_")
        if not separator or region not in {"promoter", "gene_body", "enhancer"}:
            raise ValueError(f"Unsupported methylation view: {view}")
        if context not in {"mCG", "mCH"}:
            raise ValueError(f"Unsupported methylation context: {context}")
        if int(count) <= 0:
            raise ValueError(f"Feature count for {view} must be positive")

    model = config["model"]
    temperature = float(model.get('contrastive_temperature', 0.2))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('model.contrastive_temperature must be finite and positive')
    if model.get("rna_library_mode", "selected_genes") not in {
        "selected_genes", "legacy_full_library",
    }:
        raise ValueError("model.rna_library_mode must be selected_genes or legacy_full_library")
    gate_mode = str(model.get("gate_mode", "learned_prior"))
    if gate_mode not in {
        "learned_prior", "learned_only", "prior_only", "uniform",
    }:
        raise ValueError(
            "model.gate_mode must be learned_prior, learned_only, prior_only, or uniform"
        )
    disabled_views = model.get("disabled_methylation_views", [])
    if not isinstance(disabled_views, list) or not all(
        isinstance(view, str) for view in disabled_views
    ):
        raise ValueError("model.disabled_methylation_views must be a list of strings")
    unknown_disabled = set(disabled_views).difference(
        methylation["selected_features"]
    )
    if unknown_disabled:
        raise ValueError(
            "disabled methylation views are absent from selected_features: "
            f"{sorted(unknown_disabled)}"
        )
    backbone_disabled = set(disabled_views).intersection(
        model.get("methylation_backbone_views", [])
    )
    rna_only_control = bool(model.get("rna_only_control", False))
    methylation_only_control = bool(model.get("methylation_only_control", False))
    if rna_only_control and methylation_only_control:
        raise ValueError("RNA-only and methylation-only controls are mutually exclusive")
    if rna_only_control:
        all_views = set(methylation["selected_features"])
        if set(disabled_views) != all_views:
            raise ValueError(
                "model.rna_only_control must disable every methylation view"
            )
        if model.get("methylation_backbone_views", []):
            raise ValueError(
                "model.rna_only_control requires an empty methylation backbone"
            )
        if prep.get("cell_graph", {}).get("include_views") != ["rna"]:
            raise ValueError(
                "model.rna_only_control requires an RNA-only cell graph"
            )
        if not model.get("cell_graph_directory"):
            raise ValueError(
                "model.rna_only_control requires model.cell_graph_directory"
            )
        weights = config["training"].get("loss_weights", {})
        forbidden = (
            "methylation_reconstruction",
            "cca_anchor",
            "paired_contrastive",
            "feature_graph",
            "gate_entropy",
        )
        nonzero = [name for name in forbidden if float(weights.get(name, 0.0)) != 0.0]
        if nonzero:
            raise ValueError(
                "model.rna_only_control has nonzero non-RNA loss weights: "
                f"{nonzero}"
            )
    elif backbone_disabled:
        raise ValueError(
            "backbone methylation views cannot be disabled: "
            f"{sorted(backbone_disabled)}"
        )

    if methylation_only_control:
        if not model.get("methylation_backbone_views", []):
            raise ValueError(
                "model.methylation_only_control requires at least one active methylation backbone view"
            )
        active_views = set(methylation["selected_features"]).difference(disabled_views)
        if not active_views:
            raise ValueError("methylation-only control has no active methylation views")
        graph_views = set(prep.get("cell_graph", {}).get("include_views", []))
        if "rna" in graph_views or not graph_views.issubset(active_views):
            raise ValueError(
                "methylation-only control requires a methylation-only cell graph"
            )
        weights = config["training"].get("loss_weights", {})
        forbidden_nonzero = [
            name for name in ("rna_reconstruction", "cca_anchor", "paired_contrastive", "feature_graph")
            if float(weights.get(name, 0.0)) != 0.0
        ]
        if forbidden_nonzero:
            raise ValueError(
                "methylation_only_control has nonzero RNA/cross-modal loss weights: "
                f"{forbidden_nonzero}"
            )

    explicit_cov = model.get("explicit_coverage_conditioning", True)
    if type(explicit_cov) is not bool:
        raise TypeError("model.explicit_coverage_conditioning must be a boolean")
    meth_lik = str(model.get("methylation_likelihood", "beta_binomial"))
    if meth_lik not in {"beta_binomial", "mse_rate_x10"}:
        raise ValueError(
            "model.methylation_likelihood must be beta_binomial or mse_rate_x10"
        )

    training = config["training"]
    if (
        training["max_epochs"] is not None
        and int(training["minimum_epochs"]) >= int(training["max_epochs"])
    ):
        raise ValueError("minimum_epochs must be smaller than max_epochs")
    if int(training["curriculum_reference_epochs"]) <= 0:
        raise ValueError("curriculum_reference_epochs must be positive")


def _validate_fraction(value: Any, name: str) -> None:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
