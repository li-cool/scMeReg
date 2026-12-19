"""Runnable adapters for observed-data statistics, not legacy model inference.

Historical scripts are imported only for pure statistical functions. All inputs
are explicitly resolved under the new root and all outputs are isolated.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from .reuse import digest, local_path, summarize_model_seeds


def bio(root, dataset='GSE140493'):
    return root / 'biological_validation/reused_reference' / dataset


def prepared(root, dataset='GSE140493'):
    return root / 'data/reference_prepared' / dataset


def labels(root):
    return root / 'benchmark/GSE140493_7METHOD_V1/inputs/labels/author_labels_aligned.tsv.gz'


def read_labels_and_donors(root):
    import anndata as ad
    p = prepared(root)
    cells = np.load(p / 'cell_ids.npy', allow_pickle=False).astype(str)
    frame = pd.read_csv(labels(root), sep='\t')
    source = ad.read_h5ad(root / 'data/gse140493/gse140493.h5ad', backed='r')
    try:
        if source.obs_names.astype(str).tolist() != cells.tolist() or frame.cell_id.astype(str).tolist() != cells.tolist():
            raise ValueError('Raw H5AD / prepared / labels are not aligned')
        donors = source.obs['donor'].astype(str).to_numpy()
    finally:
        source.file.close()
    return cells, frame, donors


BENCHMARK_DATASETS = ('GSE140493', 'PBMC')
BENCHMARK_METHODS = ('MOJITOO', 'MultiVI', 'SCOIT', 'scAI', 'scMAGCA', 'scVAEIT')
BENCHMARK_SEEDS = (13, 24, 42, 73, 101)


def check_benchmark_run(root, dataset, method, seed):
    """Validate one explicit run against its directory identity and input contract."""
    from .benchmark import sha256_array, validate_run_manifest
    common = root / 'benchmark' / (dataset + '_7METHOD_V1') / 'inputs/common'
    contract = json.loads((common / 'COMMON_INPUT_CONTRACT.json').read_text())
    ids = np.load(common / 'cell_ids.npy', allow_pickle=False).astype(str)
    if len(set(ids)) != len(ids) or sha256_array(ids.astype('U')) != contract['cells']['sha256']:
        raise ValueError('Common input cell identity/hash mismatch')
    run = root / 'benchmark/reused_reference' / dataset / method / ('seed_' + str(seed))
    m = json.loads((run / 'RUN_MANIFEST.json').read_text())
    validate_run_manifest(m)
    if m['method'] != method or m['model_seed'] != seed:
        raise ValueError('Benchmark manifest method/seed mismatches directory: ' + str(run))
    z = np.load(run / 'embedding.npy', allow_pickle=False)
    if (m['cell_ids_sha256'] != contract['cells']['sha256'] or
            m['input_contract_sha256'] != contract['input_contract_sha256'] or
            z.ndim != 2 or len(z) != len(ids) or z.shape[1] == 0 or not np.isfinite(z).all()):
        raise ValueError('Imported embedding is not compatible: ' + str(run))
    if 'embedding_shape' in m and list(z.shape) != list(m['embedding_shape']):
        raise ValueError('Benchmark manifest embedding shape mismatch: ' + str(run))
    return {'dataset': dataset, 'method': method, 'seed': seed,
            'shape': list(z.shape), 'implementation': m['implementation_status'], 'status': 'pass'}


def check_inputs(root, expected_runs=None):
    """Full acceptance requires all 60 runs; an explicit non-empty subset is labeled."""
    root = Path(root)
    full = {(ds, method, seed) for ds in BENCHMARK_DATASETS
            for method in BENCHMARK_METHODS for seed in BENCHMARK_SEEDS}
    subset = expected_runs is not None
    expected = full if not subset else set(map(tuple, expected_runs))
    if not expected:
        raise ValueError('Expected benchmark run subset must be non-empty')
    if not expected.issubset(full):
        raise ValueError('Unknown expected benchmark run identities: ' + str(expected - full))
    base = root / 'benchmark/reused_reference'
    actual = set()
    for run in sorted(base.glob('*/*/*')):
        if not run.is_dir():
            continue
        ds, method, seed_name = run.relative_to(base).parts
        try:
            seed = int(seed_name[5:])
        except ValueError:
            raise ValueError('Malformed benchmark run directory: ' + str(run))
        if seed_name != 'seed_' + str(seed) or (ds, method, seed) not in full:
            raise ValueError('Unexpected benchmark run directory: ' + str(run))
        actual.add((ds, method, seed))
    if expected - actual:
        raise FileNotFoundError('Missing expected benchmark runs: ' + str(sorted(expected - actual)))
    if not subset and actual != full:
        raise ValueError('Unexpected benchmark run set')
    cells, lab, _ = read_labels_and_donors(root)
    rows = [check_benchmark_run(root, *identity) for identity in sorted(expected)]
    return {'status': 'pass', 'gse_cells': len(cells), 'gse_author_labels': lab.major_label.nunique(),
            'scope': 'explicit_subset' if subset else 'complete_60_runs', 'expected_run_count': len(expected),
            'benchmark_runs': rows, 'paths_all_local': True, 'training_started': False}


def rna_markers(root, out):
    """Exact raw-only section of validate_rna_markers_and_link_celltypes.py."""
    from .biological_validation import (prepare_mannwhitney_ranks, mannwhitney_greater_from_ranks,
                                        benjamini_hochberg, classify_donor_consistent_markers)
    _, lab, donors = read_labels_and_donors(root)
    ann = pd.read_csv(bio(root) / 'rna_markers/rna_feature_gene_annotation.csv.gz')
    counts = sparse.load_npz(prepared(root) / 'rna_counts.npz').tocsr()
    ids = np.load(prepared(root) / 'rna_feature_ids.npy', allow_pickle=False).astype(str)
    if ann.rna_feature_id.astype(str).tolist() != ids.tolist():
        raise ValueError('RNA annotation order mismatch')
    lib = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    if np.any(lib <= 0):
        raise ValueError('Zero RNA library')
    cpm = np.asarray(counts.multiply((1e6 / lib)[:, None]).toarray(), dtype=np.float32)
    log = np.log1p(cpm).astype(np.float32)
    detected = counts.toarray() > 0
    groups = lab.major_label.astype(str).to_numpy()
    parts = []
    for donor in sorted(set(donors)):
        use = donors == donor
        dcpm, dlog, ddet, dgroups = cpm[use], log[use], detected[use], groups[use]
        ranks, ties = prepare_mannwhitney_ranks(dlog)
        for group in sorted(set(groups)):
            inside = dgroups == group
            ni, no = int(inside.sum()), int((~inside).sum())
            mean_in, mean_out = dcpm[inside].mean(0), dcpm[~inside].mean(0)
            p = (mannwhitney_greater_from_ranks(dlog, inside, ranks=ranks, tie_terms=ties)
                 if min(ni, no) >= 10 else np.full(len(ann), np.nan))
            f = ann.copy()
            values = {'major_label': group, 'donor': donor, 'n_cells_in': ni, 'n_cells_out': no,
                      'mean_cpm_in': mean_in, 'mean_cpm_out': mean_out,
                      'mean_log1p_cpm_in': dlog[inside].mean(0), 'mean_log1p_cpm_out': dlog[~inside].mean(0),
                      'log2_fold_change': np.log2((mean_in + .1) / (mean_out + .1)),
                      'detection_fraction_in': ddet[inside].mean(0), 'detection_fraction_out': ddet[~inside].mean(0),
                      'detection_fraction_difference': ddet[inside].mean(0) - ddet[~inside].mean(0),
                      'mannwhitney_p_value': p, 'fdr_within_label_donor': benjamini_hochberg(p),
                      'marker_test_status': 'eligible' if min(ni, no) >= 10 else 'insufficient_cells'}
            for key, value in values.items():
                f[key] = value
            parts.append(f)
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(out / 'donor_celltype_rna_marker_statistics.csv.gz', index=False)
    consistent = classify_donor_consistent_markers(table, donors=sorted(set(donors)), minimum_cells=10,
                    minimum_log2_fold_change=.5, minimum_detection_difference=.05, maximum_fdr=.05)
    consistent = consistent.merge(ann, on='gene_id', validate='many_to_one')
    consistent.to_csv(out / 'donor_consistent_rna_marker_summary.csv.gz', index=False)
    # Use the public helper's exact boolean classification, not a new criterion.
    flag = 'donor_consistent_marker'
    if flag not in consistent:
        raise ValueError('Unexpected marker classifier schema: ' + str(consistent.columns.tolist()))
    consistent.loc[consistent[flag]].to_csv(out / 'donor_consistent_rna_markers.csv.gz', index=False)
    return {'marker_rows': len(table), 'consistent_markers': int(consistent[flag].sum())}


def motif(root, out):
    import run_celltype_dmr_motif_analysis as m
    base = bio(root)
    dmr = pd.read_csv(base / 'all_region_dmr/all_region_celltype_dmr_statistics.csv.gz', low_memory=False)
    meta = pd.read_csv(base / 'motif/scanned_region_metadata.csv.gz')
    catalog = pd.read_csv(base / 'motif/motif_catalog_rna_mapped.tsv', sep='\t')
    hits = sparse.load_npz(base / 'motif/region_motif_hits.npz').toarray()
    columns = ['methylation_view', 'methylation_feature_index', 'feature_id', 'region_type',
               'chrom', 'start', 'end', 'strand', 'enhancer_class', 'annotation_source',
               'observed_cells_analysis_universe', 'observed_fraction_analysis_universe',
               'total_coverage_analysis_universe', 'mean_methylation_analysis_universe']
    features = dmr[columns].drop_duplicates(['methylation_view', 'methylation_feature_index'])
    features['region_uid'] = m._region_uid(features)
    expression = m._tf_expression_support(
        pd.read_csv(base / 'rna_bidirectional/donor_celltype_rna_bidirectional_statistics.csv.gz'),
        pd.read_csv(base / 'rna_bidirectional/donor_consistent_rna_bidirectional_summary.csv.gz'),
        catalog, sorted(dmr.major_label.unique()), 1., .05)
    result = m._run_enrichment(dmr, features, meta, hits, catalog, 10, 5).merge(
        expression, on=['major_label', 'motif_id', 'tf_components'], validate='many_to_one')
    result['high_confidence_motif_enrichment'] = (
        result.enrichment_test_eligible & result.motif_enrichment_fdr_within_target_set.le(.05)
        & result.mantel_haenszel_odds_ratio.gt(1) & result.n_informative_strata.ge(2)
        & result.target_fraction_in_mixed_strata.ge(.8) & result.background_fraction_in_mixed_strata.ge(.8)
        & result.tf_expression_supported.fillna(False).astype(bool))
    result.to_csv(out / 'celltype_dmr_motif_enrichment.csv.gz', index=False)
    high = result.loc[result.high_confidence_motif_enrichment]
    high.to_csv(out / 'celltype_dmr_motif_enrichment_high_confidence.csv.gz', index=False)
    return {'high_confidence_rows': len(high), 'uses_model_links': False, 'sequence_rescanned': False}


def neuron_glia(root, out):
    import run_gse41826_external_brain_methylation_direction as m
    rows = []
    for view in ('promoter_mCG', 'gene_body_mCG'):
        project, _ = m.project_rates(prepared(root), labels(root), view)
        external = pd.read_csv(bio(root) / 'neuron_glia_observed_external' / (view + '_gse41826_gene_beta.csv.gz'))
        summary, frame = m.compare(project, external, view)
        frame.to_csv(out / (view + '_gene_effects.csv.gz'), index=False)
        rows.append(summary)
    pd.DataFrame(rows).to_csv(out / 'external_brain_methylation_direction_summary.csv', index=False)
    return {'comparisons': rows, 'external_gene_beta_cache_reused': True, 'uses_model_predictions': False}


def hodge(root, out):
    import run_gse_hodge2019_full_matrix_external_atlas_audit as m
    from scipy.stats import spearmanr
    common = root / 'benchmark/GSE140493_7METHOD_V1/inputs/common'
    cells = np.load(common / 'cell_ids.npy', allow_pickle=False).astype(str)
    lab = pd.read_csv(labels(root), sep='\t')
    if lab.cell_id.astype(str).tolist() != cells.tolist():
        raise ValueError('Hodge query cells are misaligned')
    rna = np.load(common / 'rna_log_normalized.npy', allow_pickle=False).astype(float)
    genes = m.feature_symbols(np.load(common / 'rna_feature_ids.npy', allow_pickle=False),
              m.gtf_gene_symbols(root / 'data/gse140493/annotations/gencode.v28lift37.annotation.gtf.gz'))
    names = sorted(set(genes[genes != '']))
    values = np.vstack([rna[:, genes == g].mean(1) for g in names]).T
    archive = root / 'resources/external_biology/HODGE2019_HUMAN_MTG/human_MTG_gene_expression_matrices_2018-06-14.zip'
    metadata = m.read_external_metadata(archive)
    ext, _, clusters, _ = m.stream_external_selected_expression(archive, set(names), metadata, m.read_external_gene_map(archive))
    shared = [g for g in names if g in ext]
    ix = [names.index(g) for g in shared]
    external = np.vstack([ext[g] for g in shared]).T
    class_map = metadata.drop_duplicates('cluster').set_index('cluster')['class'].astype(str).to_dict()
    rows = []
    for group in lab.major_label.drop_duplicates():
        centroid = values[lab.major_label.to_numpy() == group].mean(0)[ix]
        scores = np.array([spearmanr(centroid, row).statistic for row in external])
        best = np.argsort(-scores)
        rows.append({'gse_group': group, 'expected_broad': m.gse_broad(group),
                     'best_external_cluster': clusters[best[0]], 'external_class': class_map[clusters[best[0]]],
                     'best_spearman': scores[best[0]], 'second_external_cluster': clusters[best[1]],
                     'second_spearman': scores[best[1]], 'margin': scores[best[0]] - scores[best[1]]})
    exact = pd.DataFrame(rows).sort_values('gse_group')
    exact.to_csv(out / 'gse_major_to_hodge_cluster.csv', index=False)
    exact['correct'] = exact.expected_broad.eq(exact.external_class)
    exact.to_csv(out / 'gse_major_broad_class_accuracy.csv', index=False)
    eligible = exact[exact.expected_broad.ne('Unassigned')]
    p = m.empirical_permutation(int(eligible.correct.sum()), eligible.expected_broad.to_numpy(),
                               eligible.external_class.to_numpy(), 20261006, 10000)
    return {'n_common_genes': len(shared), 'broad_correct': int(eligible.correct.sum()),
            'broad_total': len(eligible), 'permutation_p': p, 'uses_model_clusters': False}


def celltypist(root, out):
    import anndata as ad
    import celltypist as ct
    import re
    import run_pbmc_celltypist_external_reference_audit as m
    from sklearn.metrics import confusion_matrix
    common = root / 'benchmark/PBMC_7METHOD_V1/inputs/common'
    cells = np.load(common / 'cell_ids.npy', allow_pickle=False).astype(str)
    features = np.load(common / 'rna_feature_ids.npy', allow_pickle=False).astype(str)
    mapping = m.gtf_symbols(root / 'data/PBMC/annotations/gencode.v44.chr_patch_hapl_scaff.annotation.gtf.gz')
    symbols = np.asarray([mapping.get(re.search(r'(ENSG\d+)', f).group(1), '') if re.search(r'(ENSG\d+)', f) else '' for f in features])
    keep = symbols != ''
    if len(set(symbols[keep])) != keep.sum():
        raise ValueError('Duplicate RNA symbols')
    data = ad.AnnData(np.load(common / 'rna_log_normalized.npy', allow_pickle=False)[:, keep].astype(np.float32))
    data.obs_names, data.var_names = cells, symbols[keep]
    source = ad.read_h5ad(root / 'data/PBMC/PBMC.h5ad', backed='r')
    try:
        if source.obs_names.astype(str).tolist() != cells.tolist():
            raise ValueError('PBMC raw cells misaligned')
        expected = source.obs.seekgene_major_cell_type.astype(str).to_numpy()
    finally:
        source.file.close()
    weight = root / 'resources/external_biology/CELLTYPIST/Immune_All_Low.pkl'
    prediction = ct.annotate(data, model=str(weight), majority_voting=False).to_adata().obs
    detailed = prediction.predicted_labels.astype(str).to_numpy()
    predicted = np.array([m.broad_from_celltypist(v) for v in detailed])
    use = predicted != 'Other'
    table = pd.DataFrame({'cell_id': cells, 'seekgene_major_label': expected,
                         'celltypist_detailed_label': detailed, 'celltypist_confidence': prediction.conf_score.to_numpy(),
                         'celltypist_major_label': predicted, 'eligible_for_major_comparison': use,
                         'major_agreement': use & (predicted == expected)})
    table.to_csv(out / 'pbmc_celltypist_cell_annotations.csv.gz', index=False)
    cats = ['T', 'B', 'NK', 'Mono', 'DC']
    matrix = pd.DataFrame(confusion_matrix(expected[use], predicted[use], labels=cats), index=cats, columns=cats)
    matrix.index.name = 'seekgene_major_label'
    matrix.to_csv(out / 'pbmc_celltypist_major_confusion.csv')
    count = int(table.major_agreement.sum())
    return {'n_cells': len(cells), 'n_eligible': int(use.sum()), 'major_agreement': count,
            'accuracy_eligible': count / int(use.sum()), 'offline_model_sha256': digest(weight),
            'permutation_p': m.empirical_permutation(count, expected[use], predicted[use], 20261006, 10000)}


def benchmark(root, out, args):
    from .benchmark import evaluate_embedding_with_predictions
    from sklearn.metrics import fowlkes_mallows_score
    check_benchmark_run(root, args.dataset, args.method, args.seed)
    common = root / 'benchmark' / (args.dataset + '_7METHOD_V1') / 'inputs/common'
    z = np.load(root / 'benchmark/reused_reference' / args.dataset / args.method / ('seed_' + str(args.seed)) / 'embedding.npy', allow_pickle=False)
    cells = np.load(common / 'cell_ids.npy', allow_pickle=False).astype(str)
    if args.dataset == 'GSE140493':
        lab = pd.read_csv(labels(root), sep='\t')
        if lab.cell_id.astype(str).tolist() != cells.tolist():
            raise ValueError('GSE labels are not aligned')
        levels = [('major', lab.major_label), ('subtype', lab.subtype_label)]
    else:
        import anndata as ad
        source = ad.read_h5ad(root / 'data/PBMC/PBMC.h5ad', backed='r')
        try:
            if source.obs_names.astype(str).tolist() != cells.tolist():
                raise ValueError('PBMC labels are not aligned')
            levels = [('major', source.obs.seekgene_major_cell_type.astype(str))]
        finally:
            source.file.close()
    seeds = [int(v) for v in args.cluster_seeds.split(',')]
    frames = []
    for level, truth in levels:
        metric, predictions = evaluate_embedding_with_predictions(z, truth.astype(str).to_numpy(), method=args.method,
                         model_seed=args.seed, cluster_seeds=seeds, label_level=level)
        metric['FMI'] = [fowlkes_mallows_score(truth, predictions[int(seed)]) for seed in metric.cluster_seed]
        metric['dataset'] = args.dataset
        frames.append(metric)
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(out / 'clustering_metrics_raw.csv', index=False)
    summarize_model_seeds(raw, ['AMI', 'ARI', 'ACC', 'FMI', 'NMI']).to_csv(out / 'clustering_metrics_summary.csv', index=False)
    return {'metric_rows': len(raw), 'training_started': False, 'cluster_seeds': seeds,
            'note': 'single model seed SD is NaN; combine per-model means for multi-model SD'}


def locus_annotations(root, out):
    cache = root / 'biological_validation/annotation_cache/CUX2_loci'
    coordinates = pd.read_csv(cache / 'LOCUS_COORDINATES_ALL_22_DUAL_PEAK.csv')
    tracks = root / 'resources/external_biology/CUX2_GENOME_TRACK_V1'
    rows = []
    for assay, name in [('ATAC', 'ENCFF129OYC_ATAC_posterior_cingulate_pseudoreplicated_peaks.bed.gz'),
                        ('ATAC_IDR', 'ENCFF221FSW_ATAC_posterior_cingulate_IDR_peaks.bed.gz'),
                        ('H3K27ac', 'ENCFF894UON_H3K27ac_DLPFC_peaks.bed.gz')]:
        peaks = pd.read_csv(tracks / name, sep='\t', header=None)
        for row in coordinates.itertuples(index=False):
            hit = peaks[(peaks[0] == row.chrom_hg38) & (peaks[1] < row.end_hg38) & (peaks[2] > row.start_hg38)]
            rows.append({'feature': row.feature, 'assay': assay, 'n_overlapping_peaks': len(hit),
                         'chrom_hg38': row.chrom_hg38, 'start_hg38': row.start_hg38, 'end_hg38': row.end_hg38})
    result = pd.DataFrame(rows)
    result.to_csv(out / 'fixed_locus_external_peak_overlap_counts.csv', index=False)
    return {'loci': len(coordinates), 'rows': len(result), 'uses_old_cluster_effects': False}


def run_analysis(root, out, args):
    root, out = Path(root).resolve(), Path(out).resolve()
    if args.job == 'celltypist' and args.dataset != 'PBMC':
        raise ValueError('celltypist is PBMC-only')
    if args.job in ('raw-dmr', 'ccre'):
        if args.job == 'raw-dmr':
            script = 'run_all_region_celltype_dmr.py'
            opts = ['--prepared-directory', str(prepared(root)), '--labels', str(labels(root)),
                    '--h5ad', str(root / 'data/gse140493/gse140493.h5ad'), '--output-directory', str(out)]
        else:
            script = 'run_external_ccre_overlap_audit.py'
            opts = ['--motif-directory', str(bio(root) / 'motif'), '--ccre-bed', str(root / 'resources/external_biology/ENCODE_SCREEN_V3_GRCh38/GRCh38-cCREs.bed'),
                    '--liftover', str(root / 'resources/external_biology/liftOver/liftOver'),
                    '--chain', str(root / 'resources/external_biology/liftOver/hg19ToHg38.over.chain.gz'),
                    '--dmr-file', str(bio(root) / 'all_region_dmr/all_region_celltype_dmr_statistics.csv.gz'),
                    '--output-directory', str(out)]
        subprocess.run([sys.executable, str(root / 'scripts' / script)] + opts, cwd=root, check=True)
        result = {'job': args.job, 'uses_model_output': False}
    else:
        out.mkdir(parents=True, exist_ok=True)
        functions = {'rna-markers': rna_markers, 'motif': motif, 'neuron-glia': neuron_glia,
                     'hodge': hodge, 'celltypist': celltypist, 'locus-annotations': locus_annotations}
        result = benchmark(root, out, args) if args.job == 'benchmark' else functions[args.job](root, out)
    result.update({'job': args.job, 'root': str(root), 'output': str(out),
                   'role': 'recomputed observed/static/external-method reference; not new scMeReg predictions'})
    (out / 'REUSE_RUN_MANIFEST.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
