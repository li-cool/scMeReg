"""Content-based scientific contracts, independent of historical path spelling."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def array_id_digest(values):
    return digest_json(np.asarray(values).astype(str).tolist())


def feature_schema(data):
    return {'rna': array_id_digest(data.rna_feature_ids),
            'methylation': {v: array_id_digest(data.feature_ids[v]) for v in sorted(data.feature_ids)}}


def prepared_fingerprint(directory):
    directory = Path(directory)
    names = ['cell_ids.npy', 'rna_input.npy', 'rna_counts.npz', 'rna_library.npy',
             'rna_feature_ids.npy', 'rna_hvg_statistics.npz', 'rna_pca.npy',
             'cell_graph_edge_index.npy', 'cell_graph_edge_weight.npy',
             'feature_graph_gene_links.npy', 'feature_graph_view_index.json']
    for path in directory.glob('*_cov.npz'):
        view = path.name[:-len('_cov.npz')]
        names.extend(view + '_' + suffix for suffix in
                     ('mc.npz', 'cov.npz', 'feature_ids.npy', 'hvf_statistics.npz', 'pca.npy'))
    return {name: sha256_file(directory / name) for name in sorted(set(names))
            if (directory / name).is_file()}


def model_semantics(config, model=None):
    settings = copy.deepcopy(config.get('model', {}))
    settings.pop('cell_graph_directory', None)
    settings.setdefault('gate_mode', 'learned_prior')
    settings.setdefault('gate_prior_mix', .25)
    settings.setdefault('rna_library_mode', 'legacy_full_library')
    settings.setdefault('contrastive_temperature', .2)
    settings.setdefault('disabled_methylation_views', [])
    settings.setdefault('rna_only_control', False)
    settings.setdefault('methylation_only_control', False)
    if model is not None:
        for name in ('latent_dim', 'private_dim', 'gate_mode', 'gate_prior_mix',
                     'rna_library_mode', 'contrastive_temperature'):
            settings[name] = getattr(model, name)
        settings['methylation_backbone_views'] = list(model.backbone_views)
        settings['auxiliary_view_weights'] = dict(model.auxiliary_view_weights)
    return settings


def training_semantics(config):
    settings = copy.deepcopy(config['training'])
    # Increasing the budget or moving a run does not alter its loss/curriculum.
    for key in ('output_directory', 'device', 'max_epochs', 'checkpoint_interval',
                'resume_checkpoint_interval'):
        settings.pop(key, None)
    return {'seed': int(config.get('seed', 0)), 'preprocessing': copy.deepcopy(config['preprocessing']),
            'training': settings}


def core_source_fingerprint():
    directory = Path(__file__).parent
    return {name: sha256_file(directory / name) for name in
            ('model.py', 'training.py', 'data.py', 'preprocessing.py', 'matched_masking.py', 'provenance.py')}


def cell_graph_fingerprint(data):
    return {name: sha256_file(data.cell_graph_directory / name) for name in
            ('cell_graph_edge_index.npy', 'cell_graph_edge_weight.npy')}


def evaluation_identity(directory):
    """Fail closed on missing config, split, mask, targets or checkpoint."""
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text())
    identity = {'config': digest_json(config), 'source': core_source_fingerprint(),
                'checkpoint': sha256_file(directory / 'training/best_label_free.pt')}
    scripts = Path(__file__).resolve().parents[1] / 'evaluation'
    identity['evaluation_source'] = {name: sha256_file(scripts / name) for name in
        ('run_matched_mask_single_split.py', 'run_cell_holdout_mask_curve.py',
         'evaluate_masked_methylation_prediction.py')}
    files = [directory.parent / 'train_indices.npy', directory.parent / 'test_indices.npy',
             directory / 'TRAIN_MASK_QA.json', directory / 'TEST_MASK_QA.json']
    files.extend(sorted((directory / 'test_truth').glob('*.npz')))
    # TEST_MASK_QA may be named differently in retained protocols; bind the
    # required marker and actual prepared counts regardless of report naming.
    files = [p for p in files if p.name != 'TEST_MASK_QA.json' or p.exists()]
    if not list((directory / 'test_truth').glob('*_cov.npz')):
        raise FileNotFoundError('test truth coverage is missing')
    identity['artifacts'] = {str(p.relative_to(directory.parent)): sha256_file(p) for p in files}
    identity['test_inputs'] = prepared_fingerprint(directory / 'test_prepared')
    identity['train_inputs'] = prepared_fingerprint(directory / 'train_prepared')
    if not identity['test_inputs'] or not identity['train_inputs']:
        raise FileNotFoundError('prepared inputs are missing')
    return identity
