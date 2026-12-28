"""Five-fold paired training, independent RNA-only validation and final testing.

Only the training driver/checkpoint selection is new. Neural architecture,
training objectives, optimizer and curriculum are imported from a frozen core.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '2'

CODE = Path(__file__).resolve().parent
OUT = CODE.parent
PROJECT = CODE.parents[1]
sys.path.insert(0, str(PROJECT))

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import betaln, gammaln
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, ShuffleSplit
import torch
from torch.nn import functional as F

from scmereg.config import validate_config
from scmereg.data import PreparedDataset
from scmereg.preprocessing import prepare_dataset, _slice_sparse
from scmereg.provenance import prepared_fingerprint, sha256_file, core_source_fingerprint
from scmereg.training import Trainer

PROTOCOL = 'fivefold_72train_08validation_20test_rna_only_v1'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def validate_split(split, n):
    arrays = [np.asarray(split[k]) for k in ['train','validation','test']]
    for a in arrays:
        if (a.ndim != 1 or len(a) < 2 or not np.issubdtype(a.dtype, np.integer)
                or np.any(np.diff(a) <= 0) or a[0] < 0 or a[-1] >= n):
            raise ValueError('Invalid partition: indices must be sorted, unique, in range, and nontrivial')
    if not np.array_equal(np.sort(np.concatenate(arrays)), np.arange(n)):
        raise ValueError('Train/validation/test must be disjoint and exhaustive')


def make_splits(n, seed=42):
    result=[]
    for fold,(development,test) in enumerate(KFold(5,shuffle=True,random_state=seed).split(np.arange(n))):
        tr,va=next(ShuffleSplit(n_splits=1,test_size=.1,random_state=1042+fold).split(development))
        split={'train':np.sort(development[tr]),'validation':np.sort(development[va]),'test':np.sort(test)}
        validate_split(split,n);result.append(split)
    if not np.array_equal(np.sort(np.concatenate([s['test'] for s in result])),np.arange(n)):
        raise ValueError('Outer test folds do not cover each cell exactly once')
    return result


class Selection:
    """Exact minimum checkpoint; significant-improvement patience tracked separately."""
    def __init__(self,start_epoch,patience,relative_delta):
        self.start_epoch=int(start_epoch);self.patience=int(patience);self.relative_delta=float(relative_delta)
        self.best=math.inf;self.best_epoch=0;self.patience_best=math.inf;self.patience_epoch=0

    def update(self,epoch,score):
        if not np.isfinite(score):raise FloatingPointError('Nonfinite independent validation score')
        if epoch < self.start_epoch:return False,False
        save=score < self.best
        if save:self.best=float(score);self.best_epoch=int(epoch)
        if not math.isfinite(self.patience_best) or score < self.patience_best-abs(self.patience_best)*self.relative_delta:
            self.patience_best=float(score);self.patience_epoch=int(epoch)
        return save,epoch-self.patience_epoch >= self.patience


def macro_validation(records):
    if not records or any(r['n_entries'] <= 0 for r in records):
        raise ValueError('Every prespecified validation view needs observed truth')
    score=float(np.mean([r['beta_binomial_nll'] for r in records]))
    if not np.isfinite(score):raise FloatingPointError('Invalid validation score')
    return score


def bb_nll(mc,cov,p,concentration):
    mc,cov=np.asarray(mc,dtype=np.float64),np.asarray(cov,dtype=np.float64)
    p=np.clip(np.asarray(p,dtype=np.float64),1e-5,1-1e-5)
    c=np.maximum(np.asarray(concentration,dtype=np.float64),1e-3)
    a,b=p*c,(1-p)*c
    return -(gammaln(cov+1)-gammaln(mc+1)-gammaln(cov-mc+1)+betaln(mc+a,cov-mc+b)-betaln(a,b))


def continuous_metrics(mc,cov,p):
    mc,cov,p=[np.asarray(a,dtype=np.float64) for a in [mc,cov,p]]
    if not len(cov) or np.any(cov<=0) or np.any(mc<0) or np.any(mc>cov):raise ValueError('Invalid scoring truth')
    y=mc/cov;error=p-y;my,mp=y.mean(),p.mean();vy,vp=y.var(),p.var()
    covariance=float(np.mean((y-my)*(p-mp)))
    pearson=covariance/np.sqrt(vy*vp) if vy>0 and vp>0 else np.nan
    denom=vy+vp+(my-mp)**2
    return {'n_entries':len(y),'mae':float(np.abs(error).mean()),'rmse':float(np.sqrt(np.square(error).mean())),
            'ccc':float(2*covariance/denom) if denom>0 else np.nan,
            'pearson':float(pearson),'spearman':float(spearmanr(y,p).statistic) if vy>0 and vp>0 else np.nan,
            'mean_observed_rate':float(my),'mean_predicted_rate':float(mp)}


def role_paths(directory,role):
    return Path(directory)/(role+'_prepared'),Path(directory)/(role+'_truth')


def make_config(base,dataset,fold,directory):
    cfg=copy.deepcopy(base);directory=Path(directory)
    cfg['dataset'].update(name=f'{dataset}_FULL_5FOLD_RNA_ONLY_FOLD{fold}',prepared_directory=str(directory/'train_prepared'))
    cfg['seed']=42
    cfg['training']['output_directory']=str(directory/'training')
    cfg['training'].pop('matched_mask_experiment',None)
    cfg['training']['cell_holdout']={'protocol':PROTOCOL,'fold':int(fold),'model_seed':42,'outer_split_seed':42,
        'train_mask_fraction':0.,'validation_mask_fraction':1.,'test_mask_fraction':1.,
        'train_fraction':.72,'validation_fraction':.08,'test_fraction':.2,
        'test_cells_used_for_training':False,'test_used_for_checkpoint_selection':False,
        'features_and_statistics_fit_on_training_cells_only':True}
    cfg['validation_selection']={'metric':'macro_view_rna_only_beta_binomial_nll',
        'start_epoch':int(cfg['training']['minimum_epochs']),
        'patience':int(cfg['training']['early_stopping_patience']),
        'relative_delta':float(cfg['training']['early_stopping_relative_delta']),
        'prepared_directory':str(directory/'validation_prepared'),'truth_directory':str(directory/'validation_truth'),
        'validation_every_n_epochs':1,'save_actual_minimum':True,'health_gate_filter':False}
    validate_config(cfg)
    if cfg['model'].get('rna_library_mode')!='selected_genes':raise ValueError('Corrected RNA objective required')
    return cfg


def toy_job(directory,cfg,split):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    cfg=make_config(cfg,'PBMC',0,directory)
    # Synthetic-only settings remain explicit rather than overriding real plans.
    job={'dataset':'PBMC','fold':0,'directory':str(directory),'config_value':cfg,'config':str(directory/'config.json'),
         'prepared':str(directory/'train_prepared'),'training':str(directory/'training'),'evaluation':str(directory/'evaluation'),
         'split_arrays':split}
    for role in ['validation','test']:
        prepared,truth=role_paths(directory,role);job[role+'_prepared']=str(prepared);job[role+'_truth']=str(truth)
    for role,array in split.items():np.save(directory/(role+'_indices.npy'),array)
    write_json(job['config'],cfg)
    return job


def load_split(job):
    return {role:np.load(Path(job['directory'])/(role+'_indices.npy')) for role in ['train','validation','test']}


def prepare_holdout(cfg,train_prepared,indices,output,truth,role,fold,pca):
    """Truth goes directly to separate storage; input methylation is zero from creation."""
    train_prepared,output,truth=map(Path,[train_prepared,output,truth])
    if output.exists() or truth.exists():raise FileExistsError('Held-out destinations must be new')
    output.mkdir(parents=True);truth.mkdir(parents=True)
    train_report=read(train_prepared/'PREPROCESSING_REPORT.json')
    source=ad.read_h5ad(cfg['dataset']['input_h5ad'],backed='r')
    try:
        ids=source.obs_names.to_numpy(dtype=str)[indices];np.save(output/'cell_ids.npy',ids)
        np.save(truth/'cell_ids.npy',ids)
        var_index=pd.Index(source.var_names.astype(str));block=source.uns['block_slices']['rna']
        rna_ids=np.load(train_prepared/'rna_feature_ids.npy').astype(str);cols=var_index.get_indexer(rna_ids)
        if np.any(cols<0):raise ValueError('RNA feature identity mismatch')
        counts=_slice_sparse(source.X,indices,cols).astype(np.float32)
        library=np.asarray(_slice_sparse(source.X,indices,slice(int(block['start']),int(block['end']))).sum(axis=1)).ravel().astype(np.float32)
        x=np.log1p(counts.multiply(float(cfg['preprocessing']['rna']['target_sum'])/np.maximum(library,1.)[:,None]).toarray())
        with np.load(train_prepared/'rna_hvg_statistics.npz') as stats:
            x=np.clip((x-stats['normalization_mean'])/np.maximum(stats['normalization_std'],1e-3),-10.,10.).astype(np.float32)
        sp.save_npz(output/'rna_counts.npz',counts);np.save(output/'rna_library.npy',library)
        np.save(output/'rna_input.npy',x);np.save(output/'rna_pca.npy',pca.transform(x).astype(np.float32))
        for name in ['rna_feature_ids.npy','rna_feature_annotations.csv.gz','rna_hvg_statistics.npz',
                     'feature_graph_gene_links.npy','feature_graph_view_index.json']:
            shutil.copy2(train_prepared/name,output/name)
        report=copy.deepcopy(train_report)
        report.update(dataset=cfg['dataset']['name']+'_'+role.upper(),prepared_directory=str(output),status='complete')
        report['input_contract'].update(n_cells=len(indices),cell_subset_applied=True)
        report['rna']['matrix_shape']=list(x.shape)
        report['heldout_transform']={'role':role,'fold':fold,'features_fit_on_training_cells_only':True,
            'methylation_encoder_inputs_zero':True,'truth_directory':str(truth),
            'pca_fit_population':'training_cells_only','graph_and_anchor_used_for_inference':False}
        audits={}
        for view in sorted(train_report['views']):
            feature_ids=np.load(train_prepared/(view+'_feature_ids.npy')).astype(str)
            cols=var_index.get_indexer(feature_ids)
            if np.any(cols<0):raise ValueError('Methylation feature identity mismatch')
            mc=_slice_sparse(source.layers[view+'_mc'],indices,cols).astype(np.float32)
            cov=_slice_sparse(source.layers[view+'_cov'],indices,cols).astype(np.float32)
            if (mc>cov).nnz or (mc<0).nnz or (cov<0).nnz:raise ValueError('Invalid held-out counts')
            if cov.nnz==0:raise ValueError('Held-out view has no evaluable observations: '+view)
            for kind,matrix in [('mc',mc),('cov',cov)]:
                sp.save_npz(truth/(view+'_'+kind+'.npz'),matrix)
                sp.save_npz(output/(view+'_'+kind+'.npz'),sp.csr_matrix(matrix.shape,dtype=np.float32))
            for suffix in ['feature_ids.npy','feature_annotations.csv.gz','hvf_statistics.npz','eligible_hvf_statistics.npz','pca_statistics.npz']:
                path=train_prepared/(view+'_'+suffix)
                if path.is_file():shutil.copy2(path,output/path.name)
            np.save(output/(view+'_pca.npy'),np.zeros((len(indices),pca.n_components_),np.float32))
            report['views'][view].update(matrix_shape=list(cov.shape),observed_entry_fraction=0.)
            audits[view]={'shape':list(cov.shape),'truth_observed_entries':int(cov.nnz),'visible_methylation_entries':0}
        edges=np.arange(len(indices)-1,dtype=np.int64)
        np.save(output/'cell_graph_edge_index.npy',np.vstack([np.r_[edges,edges+1],np.r_[edges+1,edges]]))
        np.save(output/'cell_graph_edge_weight.npy',np.ones(2*len(edges),np.float32))
        report['cell_graph']={'interface_only':True,'used_for_inference':False}
        write_json(output/'PREPROCESSING_REPORT.json',report)
        write_json(output/'config_snapshot.json',cfg)
        (output/'PREPROCESSING_COMPLETE').write_text('RNA-only held-out transformation complete\n')
        write_json(truth/'TRUTH_MANIFEST.json',{'role':role,'n_cells':len(indices),'views':audits,
            'files':{p.name:sha256_file(p) for p in truth.iterdir() if p.is_file()}})
        return audits
    finally:source.file.close()


def prepare_job(job):
    cfg=job['config_value'];directory=Path(job['directory']);split=load_split(job)
    a=ad.read_h5ad(cfg['dataset']['input_h5ad'],backed='r')
    try:n=a.n_obs;all_ids=a.obs_names.to_numpy(dtype=str)
    finally:a.file.close()
    validate_split(split,n)
    prepared=Path(job['prepared'])
    prepare_dataset(cfg,cell_indices=split['train'],observation_mask_fraction=0.,observation_mask_seed=42)
    np.testing.assert_array_equal(np.load(prepared/'cell_ids.npy'),all_ids[split['train']])
    x=np.load(prepared/'rna_input.npy',mmap_mode='r')
    n_components=min(int(cfg['preprocessing']['rna']['pca_components']),x.shape[0]-1,x.shape[1])
    pca=PCA(n_components=n_components,svd_solver='randomized',random_state=cfg['seed']).fit(x)
    np.savez_compressed(prepared/'rna_transform_pca.npz',components=pca.components_,mean=pca.mean_)
    roles={}
    for role in ['validation','test']:
        roles[role]=prepare_holdout(cfg,prepared,split[role],job[role+'_prepared'],job[role+'_truth'],role,job['fold'],pca)
    # Verify actual training targets against raw source rows, not just metadata flags.
    a=ad.read_h5ad(cfg['dataset']['input_h5ad'],backed='r')
    try:
        index=pd.Index(a.var_names.astype(str))
        for view in sorted(cfg['preprocessing']['methylation']['selected_features']):
            cols=index.get_indexer(np.load(prepared/(view+'_feature_ids.npy')).astype(str))
            for kind in ['mc','cov']:
                actual=sp.load_npz(prepared/(view+'_'+kind+'.npz'))
                expected=_slice_sparse(a.layers[view+'_'+kind],split['train'],cols).astype(np.float32)
                if actual.shape!=expected.shape or (actual!=expected).nnz:raise AssertionError('Training target differs from raw train-only data')
    finally:a.file.close()
    write_json(directory/'PREPARATION_QA.json',{'status':'pass','finished':now(),'protocol':PROTOCOL,
        'counts':{k:len(v) for k,v in split.items()},'disjoint_and_exhaustive':True,'train_mask_fraction':0.,
        'training_counts_match_raw_train_rows':True,'heldout_inputs':roles,
        'prepared_fingerprint':prepared_fingerprint(prepared),
        'heldout_fingerprints':{r:prepared_fingerprint(job[r+'_prepared']) for r in ['validation','test']}})
    (directory/'PREPARATION_COMPLETE').write_text(now()+'\n')


def rna_only_forward(model, data, indices, device):
    batch = data.get_batch(indices, device=device)
    return model.rna_only_forward(batch, sample=False)


class ValidationTrainer(Trainer):
    def __init__(self,cfg):
        super().__init__(cfg)
        v=cfg['validation_selection'];self.validation_config=v
        self.validation_data=PreparedDataset(v['prepared_directory'],latent_dim=int(cfg['model']['latent_dim']),
            seed=cfg['seed'],beta_prior_strength=float(cfg['preprocessing']['methylation']['beta_prior_strength']),anchor_views=())
        if np.intersect1d(self.data.cell_ids,self.validation_data.cell_ids).size:raise ValueError('Validation cells overlap training')
        self.validation_data.coverage_scale=dict(self.data.coverage_scale)
        self.validation_data.total_coverage_median=dict(self.data.total_coverage_median)
        self.validation_truth={}
        for view in self.model.methylation_views:
            if self.validation_data.mc[view].nnz or self.validation_data.cov[view].nnz:raise ValueError('Validation methylation input is visible')
            np.testing.assert_array_equal(self.data.feature_ids[view],self.validation_data.feature_ids[view])
            self.validation_truth[view]={kind:sp.load_npz(Path(v['truth_directory'])/(view+'_'+kind+'.npz')).tocsr() for kind in ['mc','cov']}
        self.selection=Selection(v['start_epoch'],v['patience'],v['relative_delta'])

    @torch.no_grad()
    def validation_score(self):
        training=self.model.training;self.model.eval()
        totals={v:{'n':0,'nll':0.,'abs_error':0.} for v in self.model.methylation_views}
        concentrations={v:(F.softplus(self.model.methylation_log_concentration[v])+1e-3).cpu().numpy() for v in totals}
        try:
            for start in range(0,self.validation_data.n_cells,int(self.training['batch_size'])):
                rows=np.arange(start,min(start+int(self.training['batch_size']),self.validation_data.n_cells))
                output=rna_only_forward(self.model,self.validation_data,rows,self.device)
                for view in totals:
                    cov=self.validation_truth[view]['cov'][rows].tocsr();rr,cc=cov.nonzero()
                    if not len(rr):continue
                    mc=self.validation_truth[view]['mc'][rows][rr,cc].A1.astype(np.float64)
                    cv=cov[rr,cc].A1.astype(np.float64)
                    p=output['methylation_probability'][view].cpu().numpy()[rr,cc]
                    totals[view]['n']+=len(rr)
                    totals[view]['nll']+=float(bb_nll(mc,cv,p,concentrations[view][cc]).sum())
                    totals[view]['abs_error']+=float(np.abs(p-mc/cv).sum())
            records=[{'view':v,'n_entries':t['n'],'beta_binomial_nll':t['nll']/max(t['n'],1),'mae':t['abs_error']/max(t['n'],1)} for v,t in totals.items()]
            result={'validation_bb_nll':macro_validation(records),'validation_mae':float(np.mean([r['mae'] for r in records]))}
            for r in records:
                result['validation_'+r['view']+'_bb_nll']=r['beta_binomial_nll']
                result['validation_'+r['view']+'_n_entries']=r['n_entries']
            return result
        finally:self.model.train(training)

    def fit(self):
        from itertools import count

        started=time.time();stop_reason='maximum_epochs';maximum=self.training['max_epochs']
        for epoch in (count(1) if maximum is None else range(1,int(maximum)+1)):
            t=time.time();row={'epoch':epoch,**self.train_epoch(epoch)}
            recent=[h['stationary_total'] for h in self.history[-4:]]+[row['stationary_total']]
            row['stationary_smoothed']=float(np.mean(recent))
            row.update(self.validation_score())
            save,stop=self.selection.update(epoch,row['validation_bb_nll'])
            self.best_epoch,self.best_metric=self.selection.best_epoch,self.selection.best
            row['best_validation_epoch']=self.best_epoch
            row['patience_reference_epoch']=self.selection.patience_epoch
            row['learning_rate']=float(self.optimizer.param_groups[0]['lr'])
            row['epoch_seconds']=time.time()-t
            if epoch%int(self.training['representation_check_interval'])==0 or epoch==maximum:
                row.update(self.representation_health())
            self.history.append(row);self._write_history()
            # Preserve the existing LR schedule, separate from the new validation-based selection.
            if epoch>=math.ceil(.75*int(self.training['curriculum_reference_epochs'])):
                self.scheduler.step(row['stationary_smoothed'])
            if save:self.save_checkpoint(self.output/'best_validation.pt',epoch)
            if epoch%int(self.training['checkpoint_interval'])==0:
                self.save_checkpoint(self.output/'checkpoints'/f'epoch_{epoch:04d}.pt',epoch)
            if epoch==1 or epoch%int(self.training.get('resume_checkpoint_interval',5))==0 or stop or epoch==maximum:
                self.save_checkpoint(self.output/'last.pt',epoch)
            state={'status':'running','phase':'training','epoch':epoch,'max_epochs':maximum,
                'best_validation_epoch':self.best_epoch,'validation_bb_nll':row['validation_bb_nll'],
                'best_validation_bb_nll':self.best_metric if math.isfinite(self.best_metric) else None,'updated':now()}
            write_json(self.output.parent/'RUN_STATE.json',state)
            print(json.dumps(state),flush=True)
            if epoch%10==0 or stop or epoch==maximum:plot_training(pd.DataFrame(self.history),self.output.parent/'figures',self.best_epoch)
            if stop:stop_reason='validation_plateau';break
        if self.best_epoch==0:raise RuntimeError('No eligible validation-selected checkpoint; no health fallback is permitted')
        self.load_checkpoint(self.output/'best_validation.pt',restore_optimizer=False)
        health=self.representation_health()
        summary={'status':'complete','protocol':PROTOCOL,'epochs_completed':int(self.history[-1]['epoch']),
            'best_epoch':self.best_epoch,'best_validation_bb_nll':self.best_metric,'stopped_reason':stop_reason,
            'selection_metric':'macro_view_rna_only_beta_binomial_nll','selection_start_epoch':self.selection.start_epoch,
            'selection_used_test_cells':False,'selection_used_cell_type_labels':False,'validation_input_mode':'rna_only',
            'n_training_cells':self.data.n_cells,'n_validation_cells':self.validation_data.n_cells,
            'model_seed':self.seed,'rna_library_mode':self.model.rna_library_mode,'selected_training_health':health,
            'checkpoint_sha256':sha256_file(self.output/'best_validation.pt'),'elapsed_seconds':time.time()-started,
            'core_source_sha256':core_source_fingerprint(),'config':self.config}
        write_json(self.output/'TRAINING_SUMMARY.json',summary)
        write_json(self.output/'FINAL_TRAINING_REPRESENTATION_HEALTH.json',health)
        plot_training(pd.DataFrame(self.history),self.output.parent/'figures',self.best_epoch)
        (self.output/'TRAINING_COMPLETE').write_text(now()+'\n')
        return summary


def plot_training(history,directory,best_epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    settings=[('stationary_smoothed','Paired training objective','#256f8f'),
              ('validation_bb_nll','RNA-only validation BB-NLL','#6b4c9a'),
              ('validation_mae','RNA-only validation MAE','#d48836'),
              ('learning_rate','Learning rate','#4a9a8f')]
    for ax,(field,label,color) in zip(axes.ravel(),settings):
        ax.plot(history.epoch,history[field],color=color,lw=1.)
        if best_epoch>0:ax.axvline(best_epoch,color='black',ls='--',lw=.7)
        ax.set(xlabel='Epoch',ylabel=label)
        if field=='learning_rate':ax.set_yscale('log')
    fig.suptitle('Dashed line: validation-selected epoch; no test metric used',fontsize=10)
    fig.tight_layout()
    for suffix in ['svg','pdf','png']:
        fig.savefig(directory/('training_process.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)


@torch.no_grad()
def evaluate_job(job):
    directory=Path(job['directory']);train=Path(job['training']);output=Path(job['evaluation'])
    if not (train/'TRAINING_COMPLETE').is_file():raise RuntimeError('Test evaluation requires completed validation selection')
    if output.exists():raise FileExistsError('Refusing to overwrite test evaluation')
    cfg=copy.deepcopy(job['config_value']);cfg['dataset']['prepared_directory']=job['test_prepared']
    cfg['training']['output_directory']=str(output/'unused_initialization')
    trainer=Trainer(cfg,evaluation=True);checkpoint=train/'best_validation.pt'
    trainer.load_checkpoint(checkpoint,restore_optimizer=False);trainer.model.eval()
    for view in trainer.data.methylation_views:
        if trainer.data.mc[view].nnz or trainer.data.cov[view].nnz:raise AssertionError('Test methylation is visible')
    output.mkdir(parents=True);predictions={}
    for view in trainer.model.methylation_views:
        predictions[view]=np.lib.format.open_memmap(output/(view+'_full_probabilities.npy'),mode='w+',dtype=np.float32,
            shape=(trainer.data.n_cells,trainer.data.methylation_features[view]))
    gates=np.empty((trainer.data.n_cells,len(trainer.model.view_names)),np.float32)
    for start in range(0,trainer.data.n_cells,int(cfg['training']['batch_size'])):
        rows=np.arange(start,min(start+int(cfg['training']['batch_size']),trainer.data.n_cells))
        model_output=rna_only_forward(trainer.model,trainer.data,rows,trainer.device)
        gates[rows]=model_output['gate_weights'].cpu().numpy()
        for view in predictions:predictions[view][rows]=model_output['methylation_probability'][view].cpu().numpy()
    # Do not open test methylation truth before prediction is completed.
    for matrix in predictions.values():matrix.flush()
    np.save(output/'cell_ids.npy',trainer.data.cell_ids.astype(str));np.save(output/'gate_weights.npy',gates)
    write_json(output/'view_names.json',list(trainer.model.view_names))
    records=[]
    for view,p in predictions.items():
        truth=Path(job['test_truth']);cov=sp.load_npz(truth/(view+'_cov.npz')).tocsr();mc=sp.load_npz(truth/(view+'_mc.npz')).tocsr()
        rows,columns=cov.nonzero();cv=cov[rows,columns].A1;mm=mc[rows,columns].A1;prob=np.asarray(p[rows,columns])
        concentration=(F.softplus(trainer.model.methylation_log_concentration[view])+1e-3).cpu().numpy()
        ids=trainer.data.feature_ids[view].astype(str);np.save(output/(view+'_feature_ids.npy'),ids)
        np.save(output/(view+'_concentration.npy'),concentration)
        np.savez_compressed(output/(view+'_observed_predictions.npz'),rows=rows,columns=columns,mc=mm,cov=cv,
                            model_probability=prob,model_concentration=concentration[columns])
        row={'dataset':job['dataset'],'fold':job['fold'],'model_seed':cfg['seed'],'method':'scMeReg','input_mode':'rna_only',
             'view':view,'region':view.rpartition('_')[0],'context':view.rpartition('_')[2],
             'n_test_cells':trainer.data.n_cells,'n_regions':len(ids),'coverage_filter':'original_cov_gt0',
             **continuous_metrics(mm,cv,prob),'beta_binomial_nll':float(bb_nll(mm,cv,prob,concentration[columns]).mean())}
        records.append(row)
    pd.DataFrame(records).to_csv(output/'metrics.csv',index=False)
    write_json(output/'MANIFEST.json',{'status':'complete','protocol':PROTOCOL,'dataset':job['dataset'],'fold':job['fold'],
        'finished':now(),'test_evaluation_after_checkpoint_selection':True,'checkpoint_sha256':sha256_file(checkpoint),
        'test_methylation_encoder_inputs_zero':True,'test_used_for_checkpoint_selection':False,
        'n_test_cells':trainer.data.n_cells,'panel_policy':'each_fold_training_selected','coverage_filter':'original_cov_gt0',
        'selection':read(train/'TRAINING_SUMMARY.json')['selection_metric']})
    (output/'EVALUATION_COMPLETE').write_text(now()+'\n')
    return records


def main() -> None:
    import argparse
    from scmereg.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=False, help='Base cohort 5-fold JSON config under data/configs/.')
    parser.add_argument('--output-root', type=Path, required=False, help='Root output directory for fold_0..fold_4 runs.')
    parser.add_argument('--dataset', default=None, help='Dataset tag recorded in metrics.csv (defaults to config dataset name).')
    parser.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4], help='Outer fold indices to run (default: 0 1 2 3 4).')
    parser.add_argument('--outer-split-seed', type=int, default=42, help='Outer 5-fold split random seed (default: 42).')
    parser.add_argument('--execute', action='store_true', help='Run prepare, train, and evaluate (default prints planned jobs).')
    args = parser.parse_args()

    if not args.config:
        parser.error('Provide --config (and optionally --output-root and --execute).')

    base_cfg = load_config(args.config)
    dataset = args.dataset or str(base_cfg['dataset']['name']).split('_')[0]
    output_root = args.output_root.resolve() if args.output_root else (PROJECT / 'runs/unseen_cell' / dataset)

    jobs = []
    for fold in args.folds:
        fold_dir = output_root / f'fold_{fold}'
        cfg = make_config(base_cfg, dataset, fold, fold_dir)
        cfg['training']['cell_holdout']['outer_split_seed'] = int(args.outer_split_seed)
        job = {
            'dataset': dataset,
            'fold': int(fold),
            'directory': str(fold_dir),
            'config_value': cfg,
            'config': str(fold_dir / 'config.json'),
            'prepared': str(fold_dir / 'train_prepared'),
            'training': str(fold_dir / 'training'),
            'evaluation': str(fold_dir / 'evaluation'),
            'validation_prepared': str(fold_dir / 'validation_prepared'),
            'validation_truth': str(fold_dir / 'validation_truth'),
            'test_prepared': str(fold_dir / 'test_prepared'),
            'test_truth': str(fold_dir / 'test_truth'),
        }
        jobs.append(job)

    plan = [{'dataset': j['dataset'], 'fold': j['fold'], 'directory': j['directory']} for j in jobs]
    print(json.dumps({'protocol': PROTOCOL, 'n_jobs': len(plan), 'jobs': plan}, indent=2))
    if not args.execute:
        return

    h5ad_path = Path(base_cfg['dataset']['input_h5ad'])
    if not h5ad_path.is_file():
        parser.error(f'Missing input H5AD: {h5ad_path}. See data/README.md.')
    adata = ad.read_h5ad(h5ad_path, backed='r')
    try:
        n_cells = int(adata.n_obs)
    finally:
        adata.file.close()
    splits = make_splits(n_cells, seed=args.outer_split_seed)

    all_records = []
    for job in jobs:
        fold_dir = Path(job['directory'])
        fold_dir.mkdir(parents=True, exist_ok=True)
        for role, arr in splits[job['fold']].items():
            idx_path = fold_dir / f'{role}_indices.npy'
            if not idx_path.exists():
                np.save(idx_path, np.asarray(arr, dtype=np.int64))
        write_json(job['config'], job['config_value'])
        if not (fold_dir / 'PREPARATION_COMPLETE').is_file():
            prepare_job(job)
        if not (fold_dir / 'training/TRAINING_COMPLETE').is_file():
            ValidationTrainer(job['config_value']).fit()
        if not (fold_dir / 'evaluation/EVALUATION_COMPLETE').is_file():
            all_records.extend(evaluate_job(job))
    if all_records:
        pd.DataFrame(all_records).to_csv(output_root / 'unseen_cell_5fold_metrics.csv', index=False)


if __name__ == '__main__':
    main()
