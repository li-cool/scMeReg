"""Fixed-panel, same-cell methylation completion with disjoint held-out entries.

Architecture, gradients and curriculum are unchanged; checkpoint selection uses
validation targets only. No test target is loaded by the training class.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import zlib

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '2'
CODE = Path(__file__).resolve().parent
OUT = CODE.parent
PROJECT = CODE.parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import betaln, gammaln
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from scmereg.config import validate_config
from scmereg.preprocessing import _methylation_incremental_pca, _build_cell_graph
from scmereg.provenance import sha256_file, core_source_fingerprint
from scmereg.training import Trainer

PROTOCOL = 'fixed_panel_per_cell_view_mask_20validation_80test_v1'
RNA_FILES = ['cell_ids.npy', 'rna_counts.npz', 'rna_feature_annotations.csv.gz',
    'rna_feature_ids.npy', 'rna_hvg_statistics.npz', 'rna_input.npy', 'rna_library.npy', 'rna_pca.npy']


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


class Selection:
    def __init__(self, start_epoch, patience, relative_delta):
        self.start_epoch=int(start_epoch); self.patience=int(patience); self.relative_delta=float(relative_delta)
        self.best=math.inf; self.best_epoch=0; self.reference=math.inf; self.reference_epoch=0

    def update(self, epoch, score):
        if not np.isfinite(score): raise FloatingPointError('Nonfinite validation score')
        if epoch < self.start_epoch: return False, False
        save = score < self.best
        if save: self.best=float(score); self.best_epoch=int(epoch)
        if not math.isfinite(self.reference) or score < self.reference-abs(self.reference)*self.relative_delta:
            self.reference=float(score); self.reference_epoch=int(epoch)
        return save, epoch-self.reference_epoch >= self.patience


def macro_validation(records):
    if not records or any(r['n_entries'] <= 0 for r in records):
        raise ValueError('Each prespecified view must have validation targets')
    value=float(np.mean([r['beta_binomial_nll'] for r in records]))
    if not np.isfinite(value): raise FloatingPointError('Invalid validation loss')
    return value


def bb_nll(mc, cov, p, concentration):
    mc,cov=np.asarray(mc,np.float64),np.asarray(cov,np.float64)
    p=np.clip(np.asarray(p,np.float64),1e-5,1-1e-5)
    c=np.maximum(np.asarray(concentration,np.float64),1e-3)
    a,b=p*c,(1-p)*c
    return -(gammaln(cov+1)-gammaln(mc+1)-gammaln(cov-mc+1)+betaln(mc+a,cov-mc+b)-betaln(a,b))


def continuous_metrics(mc, cov, p):
    mc,cov,p=[np.asarray(a,np.float64) for a in (mc,cov,p)]
    if not len(cov) or not all(np.isfinite(a).all() for a in (mc,cov,p)):
        raise ValueError('Empty/nonfinite scoring arrays')
    if np.any(cov<=0) or np.any(mc<0) or np.any(mc>cov) or np.any(p<0) or np.any(p>1):
        raise ValueError('Invalid scoring counts/probabilities')
    y=mc/cov; error=p-y; my,mp=y.mean(),p.mean(); vy,vp=y.var(),p.var()
    covariance=float(np.mean((y-my)*(p-mp))); denom=vy+vp+(my-mp)**2
    return {'n_entries':len(y),'mae':float(np.abs(error).mean()),'rmse':float(np.sqrt(np.square(error).mean())),
        'ccc':float(2*covariance/denom) if denom>0 else np.nan,
        'pearson':float(covariance/np.sqrt(vy*vp)) if vy>0 and vp>0 else np.nan,
        'spearman':float(spearmanr(y,p).statistic) if vy>0 and vp>0 else np.nan,
        'mean_observed_rate':float(my),'mean_predicted_rate':float(mp)}


def mask_counts(mc, cov, fraction, seed, view):
    """Uniform per-cell sampling, half-up integer counts, independent role draw.

    Masked unions are nested over fractions; validation/test role membership
    need not be nested. No count values or labels enter either draw.
    """
    if not 0 < fraction < 1: raise ValueError('Mask fraction must be in (0,1)')
    mc,cov=mc.tocsr(copy=True),cov.tocsr(copy=True)
    for value in (mc,cov):
        value.sum_duplicates(); value.eliminate_zeros(); value.sort_indices()
        if not np.isfinite(value.data).all() or np.any(value.data<0): raise ValueError('Invalid counts')
    if mc.shape!=cov.shape or (mc>cov).nnz: raise ValueError('mC exceeds coverage or shape mismatch')
    position_parts={'validation':[], 'test':[]}; counts=[]
    for row in range(cov.shape[0]):
        start,end=cov.indptr[row:row+2]; n=int(end-start)
        k=int(np.floor(n*fraction+.5)); nv=int(np.floor(k*.2+.5))
        key=[int(seed),int(zlib.crc32(view.encode())),row]
        chosen=np.random.default_rng(np.random.SeedSequence(key+[0])).permutation(n)[:k]+start
        chosen=np.random.default_rng(np.random.SeedSequence(key+[1])).permutation(chosen)
        position_parts['validation'].append(chosen[:nv]); position_parts['test'].append(chosen[nv:])
        counts.append({'view':view,'cell_index':row,'n_original':n,'n_visible':n-k,'n_masked':k,
            'n_validation':nv,'n_test':k-nv,'actual_missing_fraction':k/n if n else np.nan})
    rows=np.repeat(np.arange(cov.shape[0],dtype=np.int32),np.diff(cov.indptr))
    roles={}; visible_cov=cov.copy(); all_positions=[]
    for role,parts in position_parts.items():
        ix=np.sort(np.concatenate(parts)).astype(np.int64); rr=rows[ix]; cc=cov.indices[ix].astype(np.int32)
        roles[role]={'rows':rr,'columns':cc,'mc':mc[rr,cc].A1.astype(np.float32) if len(rr) else np.empty(0,np.float32),
                     'cov':cov.data[ix].astype(np.float32)}
        visible_cov.data[ix]=0; all_positions.append(ix)
    visible_cov.eliminate_zeros()
    indicator=visible_cov.copy(); indicator.data=np.ones(indicator.nnz,np.float32)
    visible_mc=mc.multiply(indicator).tocsr(); visible_mc.eliminate_zeros()
    if visible_cov.nnz+sum(len(v['rows']) for v in roles.values()) != cov.nnz:
        raise AssertionError('Non-exhaustive or overlapping entry split')
    return visible_mc,visible_cov,roles,counts


def visible_statistics(mc,cov):
    observed=np.asarray(cov.getnnz(axis=0)).ravel().astype(np.int64)
    inverse=cov.astype(np.float64); inverse.data=1./inverse.data
    rate=mc.multiply(inverse)
    mean=np.divide(np.asarray(rate.sum(axis=0)).ravel(),observed,
                   out=np.full(cov.shape[1],.5),where=observed>0)
    return {'observed_cells':observed,'total_coverage':np.asarray(cov.sum(axis=0)).ravel().astype(np.float64),
            'mean_methylation':mean.astype(np.float32)}


def make_config(base, dataset, fraction, directory, *, mask_seed=42, model_seed=42):
    cfg = copy.deepcopy(base); directory = Path(directory)
    mask_seed = int(mask_seed); model_seed = int(model_seed)
    cfg['dataset'].update(
        name=f'{dataset}_MASK{round(fraction*100):03d}_SEED{mask_seed}',
        prepared_directory=str(directory/'visible_prepared'),
    )
    cfg['seed'] = model_seed
    cfg['training']['output_directory'] = str(directory/'training')
    for k in ('matched_mask_experiment', 'cell_holdout'):
        cfg['training'].pop(k, None)
    cfg['region_completion'] = {
        'protocol': PROTOCOL, 'mask_fraction': float(fraction), 'mask_seed': mask_seed,
        'validation_fraction_of_mask': .2, 'test_fraction_of_mask': .8, 'panel': 'fixed_full_panel',
        'per_cell_per_view': True, 'rna_always_visible': True, 'fresh_fit': True,
    }
    cfg['validation_selection'] = {
        'metric': 'macro_view_heldout_beta_binomial_nll',
        'start_epoch': int(cfg['training']['minimum_epochs']),
        'patience': int(cfg['training']['early_stopping_patience']),
        'relative_delta': float(cfg['training']['early_stopping_relative_delta']),
        'truth_directory': str(directory/'validation_truth'), 'test_used': False, 'health_filter': False,
    }
    validate_config(cfg)
    if cfg['model'].get('rna_library_mode') != 'selected_genes':
        raise ValueError('Corrected RNA objective required')
    return cfg


def prepare_job(job):
    source=Path(job['source_prepared']); output=Path(job['prepared']); root=Path(job['directory'])
    cfg=job['config_value']; fraction=float(job['fraction'])
    mask_seed=int(cfg['region_completion']['mask_seed'])
    if not (source/'PREPROCESSING_COMPLETE').is_file(): raise ValueError('Source panel incomplete')
    if output.exists(): raise FileExistsError('Never overwrite prepared data')
    output.mkdir(parents=True)
    for role in ('validation','test'): (root/(role+'_truth')).mkdir()
    report=copy.deepcopy(read(source/'PREPROCESSING_REPORT.json'))
    report.update(prepared_directory=str(output),status='running')
    report['region_completion']={**cfg['region_completion'],'source_prepared':str(source),
        'panel_selection_used_original_full_data':True,'numeric_statistics_use_visible_entries_only':True}
    for name in RNA_FILES+['feature_graph_gene_links.npy','feature_graph_view_index.json']:
        shutil.copy2(source/name,output/name)
    cells=np.load(output/'cell_ids.npy').astype(str); all_counts=[]; audits={}; index_summary={}
    pcas={'rna':np.load(output/'rna_pca.npy')}
    for view in sorted(report['views']):
        write_json(root/'PREPARATION_STATE.json',{'status':'running','phase':'mask_and_recompute',
            'view':view,'fraction':fraction,'mask_seed':mask_seed,'updated':now(),'completed_views':list(audits)})
        mc=sp.load_npz(source/(view+'_mc.npz')).tocsr(); cov=sp.load_npz(source/(view+'_cov.npz')).tocsr()
        mm,cv,roles,counts=mask_counts(mc,cov,fraction,mask_seed,view)
        sp.save_npz(output/(view+'_mc.npz'),mm); sp.save_npz(output/(view+'_cov.npz'),cv)
        view_digests={}
        for role,values in roles.items():
            if len(values['rows'])==0: raise ValueError('Empty '+role+' targets for '+view)
            np.savez_compressed(root/(role+'_truth')/(view+'_entries.npz'),**values)
            if np.any(cv[values['rows'],values['columns']].A1) or np.any(mm[values['rows'],values['columns']].A1):
                raise AssertionError('Target leaked into visible input')
            digest=hashlib.sha256()
            digest.update(np.asarray(values['rows'],dtype=np.int32).tobytes())
            digest.update(np.asarray(values['columns'],dtype=np.int32).tobytes())
            view_digests[role]={'n_entries':int(len(values['rows'])),'index_sha256':digest.hexdigest()}
        index_summary[view]=view_digests
        stats=visible_statistics(mm,cv); np.savez_compressed(output/(view+'_hvf_statistics.npz'),**stats)
        for suffix in ('feature_ids.npy','feature_annotations.csv.gz'):
            shutil.copy2(source/(view+'_'+suffix),output/(view+'_'+suffix))
        pca,variance=_methylation_incremental_pca(mm,cv,
            prior_strength=cfg['preprocessing']['methylation']['beta_prior_strength'],
            n_components=cfg['preprocessing']['methylation']['pca_components'],row_chunk_size=128)
        np.save(output/(view+'_pca.npy'),pca)
        np.savez_compressed(output/(view+'_pca_statistics.npz'),explained_variance_ratio=variance)
        pcas[view]=pca
        for c in counts: c['cell_id']=cells[c['cell_index']]
        all_counts.extend(counts)
        audits[view]={'original_observed_entries':int(cov.nnz),'visible_entries':int(cv.nnz),
            **{role+'_entries':len(v['rows']) for role,v in roles.items()},
            'actual_mask_fraction':1-cv.nnz/cov.nnz,'zero_coverage_targets':0,'input_and_loss_leaked_targets':0,
            'features':cov.shape[1],'pca_recomputed':True,'prior_recomputed':True}
        report['views'][view].update(observed_entry_fraction=cv.nnz/(cv.shape[0]*cv.shape[1]),
                                    completion_counts=audits[view])
    counts=pd.DataFrame(all_counts); counts.to_csv(root/'MASK_COUNTS_PER_CELL_VIEW.csv.gz',index=False,compression='gzip')
    report['cell_graph']=_build_cell_graph(pcas,cfg['preprocessing']['cell_graph'],output)
    report['status']='complete'; write_json(output/'PREPROCESSING_REPORT.json',report)
    write_json(output/'config_snapshot.json',cfg)
    (output/'PREPROCESSING_COMPLETE').write_text(now()+'\n')
    for role in ('validation','test'):
        truth=root/(role+'_truth'); np.save(truth/'cell_ids.npy',cells)
        write_json(truth/'MANIFEST.json',{'role':role,'files':{p.name:sha256_file(p) for p in truth.iterdir() if p.is_file()}})
    write_json(root/'MASK_INDEX_SUMMARY.json',{'protocol':PROTOCOL,'mask_fraction':fraction,
        'mask_seed':mask_seed,'model_seed':int(cfg['seed']),'n_cells':len(cells),'views':index_summary})
    write_json(root/'PREPARATION_QA.json',{'status':'pass','finished':now(),'mask_seed':mask_seed,'views':audits,
        'n_cells':len(cells),'panel_conditional':True,'rna_files_bitwise_copied':True,
        'gcca_recomputed_lazily_from_visible_pca':True,'cell_graph_recomputed':True,
        'visible_files_sha256':{p.name:sha256_file(p) for p in output.iterdir() if p.is_file()}})
    write_json(root/'PREPARATION_STATE.json',{'status':'complete','updated':now(),'views':audits})
    (root/'PREPARATION_COMPLETE').write_text(now()+'\n')


class ValidationTrainer(Trainer):
    def __init__(self,cfg):
        super().__init__(cfg)
        v=cfg['validation_selection']; self.validation_truth={}
        for view in self.model.methylation_views:
            with np.load(Path(v['truth_directory'])/(view+'_entries.npz')) as file:
                truth={k:file[k] for k in file.files}
            if np.any(self.data.cov[view][truth['rows'],truth['columns']].A1): raise ValueError('Visible validation truth')
            if np.any(self.data.mc[view][truth['rows'],truth['columns']].A1): raise ValueError('Visible validation mC')
            self.validation_truth[view]=truth
        self.selection=Selection(v['start_epoch'],v['patience'],v['relative_delta'])

    @torch.no_grad()
    def validation_score(self):
        training=self.model.training; self.model.eval()
        totals={v:{'n':0,'loss':0.,'error':0.} for v in self.model.methylation_views}
        concentrations={v:(F.softplus(self.model.methylation_log_concentration[v])+1e-3).cpu().numpy() for v in totals}
        try:
            for start in range(0,self.data.n_cells,int(self.training['batch_size'])):
                end=min(start+int(self.training['batch_size']),self.data.n_cells); rows=np.arange(start,end)
                out=self.model(self.data.get_batch(rows,device=self.device),sample=False)
                for view,t in self.validation_truth.items():
                    lo,hi=np.searchsorted(t['rows'],[start,end]); cc=t['columns'][lo:hi]
                    if hi==lo: continue
                    p=out['methylation_probability'][view].cpu().numpy()[t['rows'][lo:hi]-start,cc]
                    mc,cv=t['mc'][lo:hi],t['cov'][lo:hi]
                    totals[view]['n']+=hi-lo
                    totals[view]['loss']+=float(bb_nll(mc,cv,p,concentrations[view][cc]).sum())
                    totals[view]['error']+=float(np.abs(p-mc/cv).sum())
            records=[{'n_entries':t['n'],'beta_binomial_nll':t['loss']/max(t['n'],1),
                      'mae':t['error']/max(t['n'],1)} for t in totals.values()]
            result={'validation_bb_nll':macro_validation(records),'validation_mae':float(np.mean([r['mae'] for r in records]))}
            for view,t in totals.items():
                result['validation_'+view+'_n_entries']=t['n']; result['validation_'+view+'_bb_nll']=t['loss']/t['n']
            return result
        finally: self.model.train(training)

    def fit(self):
        from itertools import count

        started=time.time(); reason='maximum_epochs'; maximum=self.training['max_epochs']
        for epoch in (count(1) if maximum is None else range(1,int(maximum)+1)):
            tick=time.time(); row={'epoch':epoch,**self.train_epoch(epoch)}
            row['stationary_smoothed']=float(np.mean([h['stationary_total'] for h in self.history[-4:]]+[row['stationary_total']]))
            row.update(self.validation_score()); save,stop=self.selection.update(epoch,row['validation_bb_nll'])
            self.best_epoch,self.best_metric=self.selection.best_epoch,self.selection.best
            row.update(best_validation_epoch=self.best_epoch,patience_reference_epoch=self.selection.reference_epoch,
                       learning_rate=float(self.optimizer.param_groups[0]['lr']),epoch_seconds=time.time()-tick)
            if epoch%int(self.training['representation_check_interval'])==0 or epoch==maximum:
                row.update(self.representation_health())
            self.history.append(row); self._write_history()
            if epoch>=math.ceil(.75*int(self.training['curriculum_reference_epochs'])):
                self.scheduler.step(row['stationary_smoothed'])
            if save: self.save_checkpoint(self.output/'best_validation.pt',epoch)
            if epoch%int(self.training['checkpoint_interval'])==0:
                self.save_checkpoint(self.output/'checkpoints'/f'epoch_{epoch:04d}.pt',epoch)
            if epoch==1 or epoch%int(self.training.get('resume_checkpoint_interval',5))==0 or stop or epoch==maximum:
                self.save_checkpoint(self.output/'last.pt',epoch)
            state={'status':'running','phase':'training','epoch':epoch,'max_epochs':maximum,'updated':now(),
                'best_validation_epoch':self.best_epoch,'validation_bb_nll':row['validation_bb_nll'],
                'best_validation_bb_nll':self.best_metric if math.isfinite(self.best_metric) else None}
            write_json(self.output.parent/'RUN_STATE.json',state); print(json.dumps(state),flush=True)
            if epoch%10==0 or stop or epoch==maximum: plot_training(pd.DataFrame(self.history),self.output.parent/'figures',self.best_epoch)
            if stop: reason='validation_plateau'; break
        if not self.best_epoch: raise RuntimeError('No eligible validation-selected checkpoint')
        self.load_checkpoint(self.output/'best_validation.pt',restore_optimizer=False)
        summary={'status':'complete','protocol':PROTOCOL,'finished':now(),'epochs_completed':epoch,
            'best_epoch':self.best_epoch,'best_validation_bb_nll':self.best_metric,'stopped_reason':reason,
            'selection_metric':'macro_view_heldout_beta_binomial_nll','selection_used_test_targets':False,
            'validation_and_test_hidden_simultaneously':True,'n_cells':self.data.n_cells,'model_seed':self.seed,
            'selected_representation_health_diagnostic_only':self.representation_health(),
            'checkpoint_sha256':sha256_file(self.output/'best_validation.pt'),'elapsed_seconds':time.time()-started,
            'core_source_sha256':core_source_fingerprint(),'config':self.config}
        write_json(self.output/'TRAINING_SUMMARY.json',summary)
        plot_training(pd.DataFrame(self.history),self.output.parent/'figures',self.best_epoch)
        (self.output/'TRAINING_COMPLETE').write_text(now()+'\n'); return summary


def plot_training(history,directory,best_epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    settings=[('stationary_smoothed','Visible-entry training objective','#256f8f'),
              ('validation_bb_nll','Masked validation BB-NLL','#6b4c9a'),
              ('validation_mae','Masked validation MAE','#d48836'),('learning_rate','Learning rate','#4a9a8f')]
    for ax,(field,label,color) in zip(axes.ravel(),settings):
        ax.plot(history.epoch,history[field],color=color,lw=1.)
        if best_epoch>0: ax.axvline(best_epoch,color='black',ls='--',lw=.7)
        ax.set(xlabel='Epoch',ylabel=label)
        if field=='learning_rate': ax.set_yscale('log')
    fig.suptitle('Dashed line: validation-selected epoch; test targets not used',fontsize=10); fig.tight_layout()
    for suffix in ['svg','pdf','png']: fig.savefig(directory/('training_process.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)


@torch.no_grad()
def evaluate_job(job):
    root=Path(job['directory']); output=Path(job['evaluation']); train=Path(job['training'])
    if not (train/'TRAINING_COMPLETE').is_file(): raise RuntimeError('Select checkpoint before test evaluation')
    if output.exists(): raise FileExistsError('Never overwrite test evaluation')
    trainer=Trainer(job['config_value'],evaluation=True)
    checkpoint=train/'best_validation.pt'; trainer.load_checkpoint(checkpoint,restore_optimizer=False); trainer.model.eval()
    output.mkdir(parents=True); predictions={}
    for view in trainer.model.methylation_views:
        predictions[view]=np.lib.format.open_memmap(output/(view+'_full_probabilities.npy'),mode='w+',dtype=np.float32,
            shape=(trainer.data.n_cells,trainer.data.methylation_features[view]))
    gates=np.empty((trainer.data.n_cells,len(trainer.model.view_names)),np.float32)
    for start in range(0,trainer.data.n_cells,int(trainer.training['batch_size'])):
        rows=np.arange(start,min(start+int(trainer.training['batch_size']),trainer.data.n_cells))
        out=trainer.model(trainer.data.get_batch(rows,device=trainer.device),sample=False)
        gates[rows]=out['gate_weights'].cpu().numpy()
        for view,p in predictions.items(): p[rows]=out['methylation_probability'][view].cpu().numpy()
    for p in predictions.values(): p.flush()
    write_json(output/'PREDICTION_COMPLETE.json',{'finished':now(),'test_truth_opened':False})
    np.save(output/'cell_ids.npy',trainer.data.cell_ids.astype(str)); np.save(output/'gate_weights.npy',gates)
    write_json(output/'view_names.json',list(trainer.model.view_names)); records=[]
    # Test truth is opened only after all continuous predictions are saved.
    for view,p in predictions.items():
        with np.load(root/'test_truth'/(view+'_entries.npz')) as f: t={k:f[k] for k in f.files}
        rr,cc=t['rows'],t['columns']
        if np.any(trainer.data.cov[view][rr,cc].A1) or np.any(trainer.data.mc[view][rr,cc].A1):
            raise AssertionError('Visible test truth')
        prob=np.asarray(p[rr,cc]); c=(F.softplus(trainer.model.methylation_log_concentration[view])+1e-3).cpu().numpy()
        np.save(output/(view+'_feature_ids.npy'),trainer.data.feature_ids[view].astype(str))
        np.save(output/(view+'_concentration.npy'),c)
        np.savez_compressed(output/(view+'_test_predictions.npz'),**t,model_probability=prob,model_concentration=c[cc])
        records.append({'dataset':job['dataset'],'missing_proportion':job['fraction'],
            'mask_seed':int(job['config_value']['region_completion']['mask_seed']),'model_seed':trainer.seed,
            'method':'scMeReg','view':view,'region':view.rpartition('_')[0],'context':view.rpartition('_')[2],
            'n_cells':len(np.unique(rr)),'n_total_cells':trainer.data.n_cells,'n_regions':p.shape[1],
            **continuous_metrics(t['mc'],t['cov'],prob),
            'beta_binomial_nll':float(bb_nll(t['mc'],t['cov'],prob,c[cc]).mean())})
    pd.DataFrame(records).to_csv(output/'metrics.csv',index=False)
    write_json(output/'MANIFEST.json',{'status':'complete','protocol':PROTOCOL,'finished':now(),
        'checkpoint_sha256':sha256_file(checkpoint),'test_evaluation_after_selection':True,'test_used_for_selection':False,
        'coverage_filter':'original_cov_gt0','reference_rate':'raw_mC_divided_by_original_coverage',
        'prediction_input':'RNA_plus_remaining_visible_methylation','validation_not_restored_for_test':True})
    (output/'EVALUATION_COMPLETE').write_text(now()+'\n'); return records


def synthetic_smoke(tmp, six_views=False):
    """Self-contained synthetic 3-view CPU training, selection and final test."""
    import anndata as ad
    from scmereg.preprocessing import prepare_dataset
    rng=np.random.default_rng(13); tmp=Path(tmp); tmp.mkdir(parents=True, exist_ok=True); n=40; g=8; r=12; total=g+3*r
    kinds=['rna']*g+[k for k in ('promoter','gene_body','enhancer') for _ in range(r)]
    ids=[f'{k}::{i}' for i,k in enumerate(kinds)]; genes=[f'ENSG{i%g:011d}' if k!='enhancer' else '' for i,k in enumerate(kinds)]
    var=pd.DataFrame({'feature_id':ids,'region_id':ids,'gene_id':genes,'gene_name':genes,
        'feature_type':['rna_gene' if k=='rna' else k for k in kinds],'region_type':kinds,
        'chrom':'chr1','start':np.arange(total)*100,'end':np.arange(total)*100+90,'strand':'+',
        'enhancer_class':'dELS','annotation_source':'synthetic'},index=ids)
    a=ad.AnnData(sp.csr_matrix(np.c_[rng.poisson(4,(n,g)),np.zeros((n,3*r))]).astype(np.float32),
        obs=pd.DataFrame(index=[f'cell{i}' for i in range(n)]),var=var)
    a.uns['block_slices']={'rna':{'start':0,'end':g,'n':g}}
    for index,region in enumerate(('promoter','gene_body','enhancer')):
        start=g+index*r; end=start+r; a.uns['block_slices'][region]={'start':start,'end':end,'n':r}
        cv=np.zeros((n,total),np.float32); cv[:,start:end]=rng.integers(1,15,(n,r))
        a.layers[region+'_mCG_cov']=sp.csr_matrix(cv)
        a.layers[region+'_mCG_mc']=sp.csr_matrix(rng.binomial(cv.astype(int),.4).astype(np.float32))
        if six_views:
            a.layers[region+'_mCH_cov']=a.layers[region+'_mCG_cov'].copy()
            a.layers[region+'_mCH_mc']=sp.csr_matrix(rng.binomial(cv.astype(int),.03).astype(np.float32))
    raw=tmp/'toy.h5ad'; a.write_h5ad(raw)
    base=read(PROJECT/'data/configs/PBMC/same_cell_mask50.json')
    base['dataset'].update(name='synthetic',input_h5ad=str(raw),prepared_directory=str(tmp/'panel'))
    base['preprocessing']['rna'].update(n_hvg=6,minimum_detected_cells=1,minimum_detected_fraction=0.,minimum_total_counts=1,pca_components=2)
    base['preprocessing']['methylation'].update(minimum_observed_cells=2,minimum_observed_fraction=0.,
        minimum_total_coverage=2,pca_components=2,minimum_selected_features=8,
        selected_features={k+'_'+c:12 for k in ('promoter','gene_body','enhancer')
                           for c in (['mCG','mCH'] if six_views else ['mCG'])},svr_maximum_training_features=50)
    if six_views:
        base['model']['auxiliary_view_weights'].update(promoter_mCH=.5,gene_body_mCH=.5,enhancer_mCH=.25)
    base['preprocessing']['cell_graph']['neighbors']=3
    base['model'].update(latent_dim=3,private_dim=2,hidden_dim=16)
    base['training'].update(device='cpu',mixed_precision=False,minimum_epochs=1,max_epochs=3,
        representation_check_interval=1,checkpoint_interval=2,batch_size=8,early_stopping_patience=2)
    prepare_dataset(base)
    directory=tmp/'run'; directory.mkdir(); cfg=make_config(base,'PBMC',.5,directory)
    job={'dataset':'PBMC','fraction':.5,'directory':str(directory),'source_prepared':str(tmp/'panel'),
        'prepared':str(directory/'visible_prepared'),'training':str(directory/'training'),
        'evaluation':str(directory/'evaluation'),'config_value':cfg}
    prepare_job(job)
    try: evaluate_job(job)
    except RuntimeError: pass
    else: raise AssertionError('Test evaluation was allowed before selection')
    trainer=ValidationTrainer(cfg); rng_before=torch.get_rng_state().clone()
    score=trainer.validation_score()
    assert torch.equal(rng_before,torch.get_rng_state()) and np.isfinite(score['validation_bb_nll'])
    assert all(p.grad is None for p in trainer.model.parameters())
    # Training must not depend on the test-truth directory being accessible.
    (directory/'test_truth').rename(directory/'test_sealed')
    summary=trainer.fit(); (directory/'test_sealed').rename(directory/'test_truth')
    history=pd.read_csv(directory/'training/training_history.csv')
    assert summary['best_epoch']==int(history.loc[history.validation_bb_nll.idxmin(),'epoch'])
    records=evaluate_job(job)
    assert len(records)==(6 if six_views else 3) and all(r['n_entries']>0 for r in records)


def main():
    import argparse
    from scmereg.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Base cohort masking JSON config under data/configs/.')
    parser.add_argument('--source-prepared', type=Path, help='Pre-masking full-panel prepared directory.')
    parser.add_argument('--output-root', type=Path, help='Root output directory for mask_pct / mask_seed runs.')
    parser.add_argument('--dataset', default=None, help='Dataset tag recorded in metrics.csv (defaults to config dataset name).')
    parser.add_argument('--fractions', type=float, nargs='+', default=[0.1, 0.3, 0.5, 0.7, 0.9],
                        help='Masking fractions in (0, 1) (default: 0.1 0.3 0.5 0.7 0.9).')
    parser.add_argument('--mask-seeds', type=int, nargs='+', default=[42, 1042, 2042],
                        help='Independent random entry-mask seeds (default: 42 1042 2042).')
    parser.add_argument('--model-seed', type=int, default=42, help='Model initialization seed (default: 42).')
    parser.add_argument('--execute', action='store_true', help='Run prepare, train, and evaluate (default prints planned jobs).')
    parser.add_argument('--synthetic-smoke', action='store_true', help='Run self-contained synthetic CPU smoke test.')
    args = parser.parse_args()

    if args.synthetic_smoke:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpd:
            synthetic_smoke(Path(tmpd), six_views=False)
        print('Synthetic same-cell masking smoke test passed.')
        return

    if not (args.config and args.source_prepared and args.output_root):
        parser.error('Provide --config, --source-prepared, and --output-root (or use --synthetic-smoke).')

    base_cfg = load_config(args.config)
    dataset = args.dataset or base_cfg['dataset']['name']
    jobs = []
    for mask_seed in args.mask_seeds:
        for fraction in args.fractions:
            pct = round(fraction * 100)
            run_dir = args.output_root / f'mask{pct:03d}' / f'mask_seed_{mask_seed}' / f'model_seed_{args.model_seed}'
            cfg = make_config(base_cfg, dataset, fraction, run_dir, mask_seed=mask_seed, model_seed=args.model_seed)
            jobs.append({
                'dataset': dataset, 'fraction': float(fraction), 'mask_seed': int(mask_seed),
                'model_seed': int(args.model_seed), 'directory': str(run_dir),
                'source_prepared': str(args.source_prepared), 'prepared': str(run_dir / 'visible_prepared'),
                'training': str(run_dir / 'training'), 'evaluation': str(run_dir / 'evaluation'),
                'config_value': cfg,
            })

    plan = [
        {'dataset': j['dataset'], 'fraction': j['fraction'], 'mask_seed': j['mask_seed'],
         'model_seed': j['model_seed'], 'directory': j['directory']}
        for j in jobs
    ]
    print(json.dumps({'protocol': PROTOCOL, 'n_jobs': len(plan), 'jobs': plan}, indent=2))
    if not args.execute:
        return

    all_records = []
    for job in jobs:
        run_dir = Path(job['directory'])
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / 'config.json', job['config_value'])
        if not (run_dir / 'PREPARATION_COMPLETE').is_file():
            prepare_job(job)
        if not (run_dir / 'training/TRAINING_COMPLETE').is_file():
            ValidationTrainer(job['config_value']).fit()
        if not (run_dir / 'evaluation/EVALUATION_COMPLETE').is_file():
            all_records.extend(evaluate_job(job))
    if all_records:
        pd.DataFrame(all_records).to_csv(args.output_root / 'same_cell_masking_metrics.csv', index=False)


if __name__ == '__main__':
    main()
