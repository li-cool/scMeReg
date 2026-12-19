"""Explicit launch and output boundaries for the isolated reproduction release."""
from __future__ import annotations

import json
from pathlib import Path

from .provenance import sha256_file


def require_launch_authorization(project, entrypoint):
    project = Path(project).resolve()
    if not (project / 'WORKSPACE_PROVENANCE.json').is_file():
        return
    authorization = project / 'LAUNCH_AUTHORIZATION.json'
    freeze = project / 'reports/FREEZE_MANIFEST.json'
    if not authorization.is_file() or not freeze.is_file():
        raise RuntimeError('Preparation-only release: scientific launch needs a reviewed frozen experiment plan')
    record = json.loads(authorization.read_text())
    if record.get('scope') == 'preprocessing_only' and (
            Path(entrypoint).name != 'prepare_scmereg_full.py'
            or record.get('entrypoints') != ['prepare_scmereg_full.py']):
        raise RuntimeError('This request authorizes preprocessing only, not training')
    if (not record.get('authorized') or record.get('freeze_sha256') != sha256_file(freeze)
            or Path(entrypoint).name not in record.get('entrypoints', [])):
        raise RuntimeError('Scientific launch authorization does not match this frozen release/entrypoint')
    manifest = json.loads(freeze.read_text())
    for relative, expected in manifest.get('files', {}).items():
        path = (project / relative).resolve()
        try:
            path.relative_to(project)
        except ValueError:
            raise RuntimeError('Frozen release contains an unsafe file path')
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError('Frozen release source/config changed: ' + relative)


def require_preprocessing_scope(project, config_path, output, *, cell_indices=None,
                                row_chunk_size=None, feature_chunk_size=None):
    """A bounded preparation request cannot select another panel/subset/output."""
    project = Path(project).resolve()
    record_path = project / 'LAUNCH_AUTHORIZATION.json'
    if not record_path.is_file():
        return  # The normal entrypoint guard reports a missing authorization.
    record = json.loads(record_path.read_text())
    if record.get('scope') != 'preprocessing_only':
        return
    if any(value is not None for value in (cell_indices, row_chunk_size, feature_chunk_size)):
        raise RuntimeError('Preprocessing request forbids subset/parameter overrides')
    config_path = (project / config_path).resolve()
    for allowed in record.get('configs', []):
        if config_path == (project / allowed['path']).resolve():
            if sha256_file(config_path) != allowed['sha256']:
                raise RuntimeError('Preprocessing config changed after authorization')
            if Path(output).resolve() != Path(allowed['output']).resolve():
                raise RuntimeError('Preprocessing output destination differs from the request')
            return
    raise RuntimeError('This config is not included in the preprocessing request')


def require_output_within(project, output):
    project = Path(project).resolve()
    if (project / 'WORKSPACE_PROVENANCE.json').is_file():
        try:
            Path(output).resolve().relative_to(project)
        except ValueError:
            raise ValueError('Reproduction output must not overwrite the parent/historical workspace')


def require_training_scope(project, config_path, output, prepared, *, resume=None):
    """Bind the requested fresh integration runs without enabling other jobs."""
    project = Path(project).resolve()
    path = project / 'LAUNCH_AUTHORIZATION.json'
    if not path.is_file():
        return  # The entrypoint authorization guard handles missing records.
    record = json.loads(path.read_text())
    if record.get('scope') not in ('integration_training_only', 'cell_region_mask_training_only'):
        return
    if resume is not None:
        raise RuntimeError('This request authorizes fresh training, not resume')
    config_path = (project / config_path).resolve()
    for allowed in record.get('configs', []):
        if config_path == (project / allowed['path']).resolve():
            if sha256_file(config_path) != allowed['sha256']:
                raise RuntimeError('Integration config changed after authorization')
            if Path(output).resolve() != Path(allowed['output']).resolve():
                raise RuntimeError('Integration output destination differs from the request')
            if Path(prepared).resolve() != Path(allowed['prepared']).resolve():
                raise RuntimeError('Integration prepared input differs from the request')
            destination = Path(output)
            if destination.exists() and any(destination.iterdir()):
                raise FileExistsError('Refusing to overwrite an existing integration run')
            return
    raise RuntimeError('This config is not included in the integration request')


def historical_coordinator_guard(project):
    if (Path(project) / 'WORKSPACE_PROVENANCE.json').is_file():
        raise RuntimeError('Historical coordinator is reference-only in v2; use the reviewed experiment task plan')
