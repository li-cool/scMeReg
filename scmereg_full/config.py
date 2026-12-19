from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping


def resolve_artifact_path(value, *, base=None, project=None):
    """Resolve retained references at read time, without rewriting provenance."""
    project = Path(project) if project is not None else Path(__file__).resolve().parents[1]
    text = str(value).replace("<PROJECT_ROOT>", str(project))
    path = Path(text)
    if not path.is_absolute():
        path = (Path(base) if base is not None else project) / path
    marker = project / 'WORKSPACE_PROVENANCE.json'
    record = json.loads(marker.read_text()) if marker.is_file() else {}
    if record.get('self_contained'):
        prefixes = [(old, project) for old in sorted(record.get('legacy_roots', []), key=len, reverse=True)]
        if record.get('legacy_data_root'):
            prefixes.append((record['legacy_data_root'], project / 'data'))
        for old, new in prefixes:
            try:
                path = new / path.relative_to(old)
                break
            except ValueError:
                pass
        # Only local static references are allowed. Never search an old tree
        # for missing outputs/checkpoints or treat it as an implicit result.
        try:
            relative = path.relative_to(project)
        except ValueError:
            return path
        if not path.exists():
            reference = project / 'reference_inputs/legacy_configs' / relative
            if (path.suffix == '.json' or path.is_dir()) and reference.is_file():
                return reference
            try:
                split_relative = relative.relative_to('predict/predict_all/10_cell_holdout_mask_curve')
                split_reference = project / 'reference_inputs/splits' / split_relative
                if split_reference.exists():
                    return split_reference
            except ValueError:
                pass
        return path
    source = Path(record['source_workspace']) if marker.is_file() else project
    prefixes = []
    if record.get('legacy_workspace_root'):
        prefixes.append((record['legacy_workspace_root'], source))
    if record.get('legacy_data_root'):
        prefixes.append((record['legacy_data_root'], source / 'data'))
    for old, new in prefixes:
        try:
            return new / path.relative_to(old)
        except ValueError:
            pass
    if marker.is_file():
        # Missing retained artifacts under the isolated root are read-only
        # references to the preserved parent, never writable output aliases.
        try:
            relative = path.relative_to(project)
            if not path.exists() and (source / relative).exists():
                return source / relative
        except ValueError:
            pass
    return path


def relocate_workspace_paths(config: dict[str, Any], project: Path | None = None) -> dict[str, Any]:
    """Resolve frozen legacy config paths in memory in a migrated workspace.

    No model settings are altered and the on-disk provenance file is untouched.
    Workspaces without an explicit migration manifest retain original behavior.
    """
    project = Path(project) if project is not None else Path(__file__).resolve().parents[1]
    manifest = project / 'reports/MIGRATION_20261025/PLAN.json'
    if not manifest.is_file():
        return config
    mapping = json.loads(manifest.read_text())
    if Path(mapping['target']).resolve() != project.resolve():
        raise ValueError('workspace migration manifest does not match project root')
    prefixes = [(mapping['source'], str(project))]
    if mapping.get('legacy_data_root'):
        prefixes.append((mapping['legacy_data_root'], str(project / 'data')))
    def remap(value):
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        if isinstance(value, list):
            return [remap(item) for item in value]
        if isinstance(value, str):
            for old, new in prefixes:
                if value == old or value.startswith(old + '/'):
                    return new + value[len(old):]
        return value
    return remap(config)


def load_config(path: str | Path) -> dict[str, Any]:
    path = resolve_artifact_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config = relocate_workspace_paths(config)
    project_root = Path(__file__).resolve().parents[1]
    def resolve_references(value):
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

    training = config["training"]
    if int(training["minimum_epochs"]) >= int(training["max_epochs"]):
        raise ValueError("minimum_epochs must be smaller than max_epochs")
    if int(training["curriculum_reference_epochs"]) <= 0:
        raise ValueError("curriculum_reference_epochs must be positive")


def _validate_fraction(value: Any, name: str) -> None:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
