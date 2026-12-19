"""Fig. 6i. Matched motif enrichment in two overlapping CUX2 enhancer sets."""
import numpy as np
import pandas as pd
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests
from fig6_print_panels import ST, FIGDATA, GREY, GRID, TEAL, logo, dot, txt, title, rule

SRC = ST / 'enhancers'
GROUPS = [('strong','GSE168408','Predicted mCG loss','#006FA3'),
          ('adult_low_vs_rest','GSE213950','Measured adult mCG loss',TEAL)]


def prepare():
    a = pd.read_csv(SRC/'all_region_audit.csv.gz').set_index('feature_id',verify_integrity=True)
    with np.load(SRC/'motif_hits.npz',allow_pickle=False) as m:
        hits = pd.DataFrame(m['hits'],index=m['feature_id'],columns=m['motif_id']).astype(bool)
    assert hits.shape == (4692,879) and hits.index.is_unique and hits.columns.is_unique
    assert set(hits.index) == set(a.index)
    pred = (a.CUX2_delta <= -.25) & (a.CUX2_rho < 0) & (a.CUX2_age_q < .05)
    obs = a.CUX2_ref.eq(-1)
    overlap = int((pred & obs).sum())
    assert (pred.sum(),obs.sum(),overlap) == (883,944,597)
    pairs = [pd.read_csv(SRC/'motif_pairs.csv').rename(columns={'selection':'group'}),
             pd.read_csv(SRC/'EGR_audit/external_pairs.csv')]
    original = pd.read_csv(SRC/'EGR_audit/motifs_all.csv.gz').query("spec == 'primary'")
    # Freeze the display list from the original discovery screen, without using external q.
    selected = original.query("group == 'strong' and q < .05").sort_values('tf')
    assert selected.tf.tolist() == ['EGR1','EGR2','EGR3','EGR4','WT1']
    order = {mid:j+1 for j,mid in enumerate(selected.motif_id)}
    tests, matches = [], []
    for (group,source,_,_), raw, flag in zip(GROUPS,pairs,[pred,obs]):
        r = raw.loc[raw.group.eq(group),['group','target','control','distance','within_limit']].copy()
        assert r.target.is_unique and r.control.is_unique and set(r.target) == set(a.index[flag])
        assert set(r.target).isdisjoint(r.control)
        r['source'] = source
        for role in ('target','control'):
            r[role+'_predicted_strong'] = r[role].map(pred)
            r[role+'_measured_adult_low'] = r[role].map(obs)
            r[role+'_predicted_delta_mCG'] = r[role].map(a.CUX2_delta)
            r[role+'_published_DMR_sign'] = r[role].map(a.CUX2_ref)
            for mid,tf in zip(selected.motif_id,selected.tf):
                r[role+'_'+tf] = r[role].map(hits[mid])
        matches.append(r)
        x,y = (hits.loc[r[k]].to_numpy() for k in ['target','control'])
        n10,n01 = (x & ~y).sum(0),(~x & y).sum(0)
        t = original[original.group.eq(group)].set_index('motif_id',verify_integrity=True).loc[hits.columns]
        assert t.n.eq(len(r)).all()
        for key,counts in [('target_hits',x.sum(0)),('control_hits',y.sum(0)),
                           ('target_only',n10),('control_only',n01)]:
            np.testing.assert_array_equal(t[key],counts)
        t = t.rename(columns={k:k+'_original' for k in ['p','q','tail','n_BH']})
        t['source'] = source
        t['n_shared_targets'] = overlap
        t['target_rate'] = t.target_hits / len(r)
        t['control_rate'] = t.control_hits / len(r)
        t['fold_enrichment'] = t.target_hits / t.control_hits.replace(0,np.nan)
        # Exact conditional McNemar test. No discordant pairs implies p = 1.
        t['p_two_sided'] = np.minimum(1.,2*binom.sf(np.maximum(n10,n01)-1,n10+n01,.5))
        t['q_bh_879'] = multipletests(t.p_two_sided,method='fdr_bh')[1]
        if group == 'adult_low_vs_rest':
            np.testing.assert_allclose(t.q_bh_879,t.q_original,atol=1e-14)
        t['panel_row'] = pd.array(t.index.map(order),dtype='Int64')
        tests.append(t.rename_axis('motif_id').reset_index())
    all_tests = pd.concat(tests,ignore_index=True)
    shown = all_tests.dropna(subset=['panel_row']).sort_values('panel_row',kind='stable')
    assert len(shown)==10 and len(all_tests)==1758
    shown.to_csv(FIGDATA/'Fig6i_predicted_vs_measured_motifs.csv',index=False)
    all_tests.to_csv(FIGDATA/'Fig6i_all_motif_tests.csv.gz',index=False)
    pd.concat(matches).to_csv(FIGDATA/'Fig6i_matched_enhancers.csv',index=False)
    return shown


def q_label(q):
    if q >= .001:
        return f'{q:.4f}' if q < .01 else f'{q:.3f}'
    mantissa,exponent = f'{q:.1e}'.split('e')
    return '$'+rf'{mantissa}\times 10^{{{int(exponent)}}}$'


def comparison_motifs(p, letter='e'):
    data = prepare()
    y, dy = 15.8, 6.20
    n_rows = 5
    h = n_rows * dy
    title(p, 0, letter, 'Motif enrichment in CUX2 enhancers')
    pred_col, meas_col = GROUPS[0][3], TEAL
    from matplotlib.patches import Rectangle
    p.fig.legend(
        [Rectangle((0, 0), 1, 1, fc=pred_col, ec='none'),
         Rectangle((0, 0), 1, 1, fc=meas_col, ec='none')],
        ['Predicted mCG loss · GSE168408 (n = 883)', 'Measured adult loss · GSE213950 (n = 944)'],
        ncol=2, loc='center right', bbox_to_anchor=p.xy(177.5, 4.0),
        frameon=False, fontsize=6.15, handlelength=1.0, handleheight=0.72,
        handletextpad=0.4, columnspacing=1.1, borderaxespad=0,
    )

    # Left column: JASPAR motif logos
    txt(p, 21.8, 10.6, 'JASPAR motif', 7.0, weight='bold')
    rule(p, 1.5, 13.0, 40.5, '#a2b4c1', 0.6)
    pred_df = data[data.group.eq('strong')].reset_index(drop=True)
    meas_df = data[data.group.eq('adult_low_vs_rest')].reset_index(drop=True)
    assert list(pred_df.tf) == list(meas_df.tf) and len(pred_df) == n_rows

    seq = []
    for j, r in enumerate(pred_df.itertuples()):
        yy = y + dy * (j + 0.5)
        p.text(1.5, yy, r.tf, 6.95, weight='bold')
        seq += logo(p, 12.2, yy - dy * 0.39, 29.0, dy * 0.78, r.motif_id, r.tf)
    pd.DataFrame(seq, columns=['motif_id', 'tf', 'position', 'base', 'count', 'probability',
                               'information_bits', 'height_bits']).to_csv(
        FIGDATA / 'Fig6i_motif_logos.csv', index=False
    )

    # Middle column: Paired Fold enrichment bars
    x_fold, w_bar = 50.0, 57.5
    txt(p, x_fold + w_bar / 2, 10.6, 'Fold enrichment (vs. matched controls)', 6.95, weight='bold')
    ax_f = p.axis(x_fold, y, w_bar, h)
    ax_f.set_ylim(n_rows - 0.5, -0.5)
    ax_f.set_xlim(0, 2.26)
    ax_f.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_f.set_xticklabels(['0', '0.5', '1.0', '1.5', '2.0'])
    ax_f.set_yticks([])
    ax_f.spines['left'].set_color('#8a98a3')
    ax_f.grid(axis='x', color='#e8edf1', lw=0.45, zorder=0)
    ax_f.axvline(1.0, color='#5d6c77', ls='--', lw=0.68, zorder=4)
    ax_f.text(1.0, -0.58, '1.0×', fontsize=5.65, color='#5d6c77', va='bottom', ha='center', clip_on=False)
    for k in range(n_rows - 1):
        ax_f.axhline(k + 0.5, color='#eef2f5', lw=0.5, zorder=0)
    bar_h = 0.33
    for j in range(n_rows):
        fp = float(pred_df.loc[j, 'fold_enrichment'])
        fm = float(meas_df.loc[j, 'fold_enrichment'])
        ax_f.barh(j - 0.18, fp, height=bar_h, color=pred_col, edgecolor='none', zorder=3)
        ax_f.barh(j + 0.18, fm, height=bar_h, color=meas_col, edgecolor='none', zorder=3)
        ax_f.text(fp + 0.04, j - 0.18, f'{fp:.2f}×', va='center', ha='left', fontsize=5.85,
                  color=pred_col, weight='bold')
        ax_f.text(fm + 0.04, j + 0.18, f'{fm:.2f}×', va='center', ha='left', fontsize=5.85,
                  color=meas_col, weight='bold')
    ax_f.tick_params(axis='x', labelsize=6.25, pad=1.6, length=2)
    ax_f.set_xlabel('Fold enrichment', fontsize=6.6, labelpad=1.6)

    # Right column: Paired -log10(BH q) significance bars
    x_sig = 117.5
    txt(p, x_sig + w_bar / 2, 10.6, 'Significance (−log10 BH q)', 6.95, weight='bold')
    ax_s = p.axis(x_sig, y, w_bar, h)
    ax_s.set_ylim(n_rows - 0.5, -0.5)
    ax_s.set_xlim(0, 6.15)
    ax_s.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_s.set_yticks([])
    ax_s.spines['left'].set_color('#8a98a3')
    ax_s.grid(axis='x', color='#e8edf1', lw=0.45, zorder=0)
    sig_cut = -np.log10(0.05)
    ax_s.axvline(sig_cut, color='#5d6c77', ls='--', lw=0.68, zorder=4)
    ax_s.text(sig_cut, -0.58, 'q = 0.05', fontsize=5.65, color='#5d6c77', va='bottom', ha='center', clip_on=False)
    for k in range(n_rows - 1):
        ax_s.axhline(k + 0.5, color='#eef2f5', lw=0.5, zorder=0)
    for j in range(n_rows):
        qp = float(-np.log10(pred_df.loc[j, 'q_bh_879']))
        qm = float(-np.log10(meas_df.loc[j, 'q_bh_879']))
        ax_s.barh(j - 0.18, qp, height=bar_h, color=pred_col, edgecolor='none', zorder=3)
        ax_s.barh(j + 0.18, qm, height=bar_h, color=meas_col, edgecolor='none', zorder=3)
        ax_s.text(qp + 0.10, j - 0.18, f'{qp:.1f}', va='center', ha='left', fontsize=5.85,
                  color=pred_col, weight='bold')
        ax_s.text(qm + 0.10, j + 0.18, f'{qm:.1f}', va='center', ha='left', fontsize=5.85,
                  color=meas_col, weight='bold')
    ax_s.tick_params(axis='x', labelsize=6.25, pad=1.6, length=2)
    ax_s.set_xlabel('−log10 (BH q across 879 motifs)', fontsize=6.6, labelpad=1.6)

    txt(p, 90, 56.8, f'{data.n_shared_targets.iloc[0]} shared enhancers   ·   1:1 covariate-matched controls   ·   Exact two-sided McNemar test per set', 6.1, color=GREY)
