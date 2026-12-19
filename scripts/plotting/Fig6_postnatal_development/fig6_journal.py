"""Print-scale Fig. 6 panels. Coordinates are in millimetres from the top left."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from herring_continuous import T, MODULE, TYPES, GENES, STAGES
from pub_style import luminance_text_color

WIDTH = 180
HEIGHTS = (60, 86, 58)
INK = '#181c22'
COLORS = ('#006FA3', '#CC570B')
LABELS = ('L2–3 CUX2', 'L4 RORB')
SYMBOLS = ('o', '^')
BAR_COLORS = ('#187971', '#C4CCD5')
STEMS = ('Fig6a_postnatal_enhancer_mCG', 'Fig6b_neuronal_RNA_and_gene_body_mCG',
         'Fig6c_external_gene_support')
STYLE = {
    'font.family':'Liberation Sans', 'font.size':7, 'text.color':INK, 'axes.labelcolor':INK,
    'axes.labelsize':7.4, 'axes.labelpad':3, 'axes.spines.top':False, 'axes.spines.right':False,
    'axes.linewidth':.55, 'axes.edgecolor':INK, 'axes.grid':False, 'xtick.color':INK,
    'ytick.color':INK, 'xtick.labelsize':6.7, 'ytick.labelsize':6.7,
    'xtick.major.width':.5, 'ytick.major.width':.5, 'xtick.major.size':2.15, 'ytick.major.size':2.15,
    'xtick.major.pad':2.3, 'ytick.major.pad':2.3, 'svg.fonttype':'none', 'pdf.fonttype':42,
    'figure.facecolor':'white', 'axes.facecolor':'white', 'savefig.bbox':None,
}

class Panel:
    def __init__(self, fig, top):
        self.fig = fig
        self.top = top
        self.height = fig.get_figheight()*25.4

    def xy(self, x, y):
        return x/WIDTH, 1-(self.top+y)/self.height

    def axis(self, x, y, width, height):
        return self.fig.add_axes([*self.xy(x,y+height), width/WIDTH, height/self.height])

    def text(self, x, y, label, size=7.4, **kwargs):
        self.fig.text(*self.xy(x,y), label, fontsize=size, va='center', **kwargs)

    def header(self, letter, title, legend=True):
        self.text(1.6, 3.9, letter, 11, weight='bold')
        self.text(9, 4, title, 8.9, weight='bold')
        if legend:
            handles = [Line2D([],[],color=c,marker=s,ms=3.6,lw=1.1,mew=.3,mec='white')
                       for c,s in zip(COLORS,SYMBOLS)]
            self.fig.legend(handles,LABELS,ncol=2,frameon=False,fontsize=7.2,
                            bbox_to_anchor=self.xy(178,4),loc='center right',borderaxespad=0,
                            handlelength=1.7,handletextpad=.5,columnspacing=1.55)

def trajectory(ax, block, value, limits, ticks, percentage, show_age=True):
    for ct,col,mark in zip(TYPES,COLORS,SYMBOLS):
        d=block.loc[block.major_clust.eq(ct)]
        assert d.donor.nunique()==len(d)==24
        y=d[value].to_numpy()
        assert y.min()>=limits[0] and y.max()<=limits[1]
        x=np.log1p(12*d.numerical_age)
        ax.scatter(x,y,c=col,marker=mark,s=8.5 if mark=='o' else 11,alpha=.46,
                   edgecolors='none',zorder=2)
        bystage=d.assign(x=x).groupby('stage_id')
        ax.plot(bystage.x.median().loc[list(STAGES)],bystage[value].mean().loc[list(STAGES)],
                color=col,lw=1.2,marker=mark,ms=3.6 if mark=='o' else 4,
                markeredgewidth=.35,markeredgecolor='white',zorder=3)
    ax.set_xlim(-.13,6.38)
    ax.set_ylim(*limits)
    ax.set_yticks(ticks,[str(round(v*100)) if percentage else f'{v:g}' for v in ticks])
    ax.set_xticks(np.log1p([0,3,12,60,180,480]),['Birth','3 m','1 y','5 y','15 y','40 y'])
    ax.tick_params(axis='x',labelbottom=show_age)

def draw_a(p):
    p.header('a','Predicted enhancer methylation across postnatal development')
    names=[*TYPES,'L5-6_THEMIS','L5-6_TLE4','PV','SST','VIP','Astro','Oligo']
    labels=[*LABELS,'L5–6 THEMIS','L5–6 TLE4','PV','SST','VIP','Astrocytes','Oligodendrocytes']
    d=pd.read_csv(T/'Fig6a_enhancer_stages.csv')
    mat=d.pivot(index='major_clust',columns='stage_id',values='mean_mcg').loc[names,list(STAGES)].values
    assert np.isfinite(mat).all() and d.n_regions.eq(4692).all()
    ax=p.axis(24,13.7,59,37)
    cm=LinearSegmentedColormap.from_list('mCG',['#F7FBFD','#DCECF4','#A7D2E4','#65A7CA','#24689D','#0B355F'])
    norm=Normalize(.4,.9)
    im=ax.pcolormesh(np.arange(6),np.arange(10),mat,cmap=cm,norm=norm,edgecolors='white',lw=.38)
    ax.set_ylim(9,0)
    for i,j in np.ndindex(mat.shape):
        ax.text(j+.5,i+.5,f'{100*mat[i,j]:.1f}',ha='center',va='center',fontsize=6.7,
                color=luminance_text_color(cm(norm(mat[i,j]))))
    ax.set_xticks(np.arange(5)+.5,['Neonatal','Infancy','Child','Adol.','Adult'])
    ax.set_yticks(np.arange(9)+.5,labels)
    ax.tick_params(length=0,pad=3)
    for col,tick in zip(COLORS,ax.get_yticklabels()):
        tick.set_color(col)
        tick.set_weight('bold')
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in (4,7):
        ax.axhline(i,color='white',lw=1.25)
    p.text(53.5,10.3,'Mean mCG across 4,692 enhancers (%)',7.5,ha='center')
    cax=p.axis(85.3,13.7,1.9,37)
    cb=p.fig.colorbar(im,cax=cax,ticks=np.arange(4,10)/10)
    cb.set_ticklabels(['40','50','60','70','80','90'])
    cb.outline.set_linewidth(.3)
    cax.tick_params(length=1.5,labelsize=6.2)
    right=p.axis(108,13.7,68.5,37)
    trajectory(right,pd.read_csv(T/'Fig6a_enhancer_donors.csv'),'value',(.54,.75),
               [.55,.60,.65,.70,.75],True)
    right.set_ylabel('Predicted enhancer mCG (%)')
    p.text(142.25,10.3,'Excitatory neurons (24 donors)',7.5,ha='center')
    right.set_xlabel('Donor age',labelpad=2)

def draw_b(p):
    p.header('b','RNA expression and predicted gene-body methylation')
    df=pd.read_csv(T/'Fig6b_RNA_mCG_donors.csv')
    assoc=pd.read_csv(T/'Fig6b_RNA_mCG_associations.csv').set_index(['gene_name','major_clust'])
    for j,g in enumerate(GENES):
        block=df[df.gene_name.eq(g)]
        left=17.5+55.3*j
        p.text(left+24,10.8,g,8.5,ha='center',style='italic',weight='bold')
        for i,(field,rho) in enumerate([('observed_rna','rna_age_rho'),('predicted_mcg','mcg_age_rho')]):
            top=18.4+i*31.8
            ax=p.axis(left,top,48,24.2)
            if i:
                lim,ticks=(.15,.86),[.2,.4,.6,.8]
            elif j==0:
                lim,ticks=(0,3),[0,1,2,3]
            else:
                lim,ticks=(0,1.5),[0,.5,1,1.5]
            trajectory(ax,block,field,lim,ticks,i==1,i==1)
            if j==0:
                ax.set_ylabel(['Observed RNA\nlog1p(CP10k)','Predicted gene-body\nmCG (%)'][i])
            for k,(ct,col) in enumerate(zip(TYPES,COLORS)):
                val=assoc.loc[(g,ct),rho]
                s=f'ρ = {val:.2f}'.replace('-','−')
                p.text(left+14.3+19.4*k,top-2.8,s,6.8,color=col,ha='center')
    p.text(96.8,81.8,'Donor age',7.4,ha='center')

def draw_c(p):
    p.header('c','Gene-body overlap with adult-hypomethylated regions in GSE213950',False)
    stats=pd.read_csv(T/'Fig6c_gene_support_tests.csv')
    p.fig.legend([Patch(fc=c) for c in BAR_COLORS],
                 ['RNA increases and predicted mCG decreases significantly','Other genes with increasing RNA'],
                 loc='center',bbox_to_anchor=p.xy(96.5,10),frameon=False,fontsize=7.1,
                 ncol=2,handlelength=1.3,handleheight=.85,handletextpad=.5,columnspacing=2.5)
    for j,(group,title) in enumerate([('primary','All eligible genes'),('never_HVG','Genes absent from all five RNA feature sets')]):
        left=17.5+84*j
        ax=p.axis(left,19.5,75,32.7)
        p.text(left+37.5,15.5,title,7.7,ha='center',weight='bold')
        block=stats[stats.analysis.eq(group)].set_index('major_clust').loc[list(TYPES)]
        for i,(key,color) in enumerate(zip(('joint','rest'),BAR_COLORS)):
            vals=block['fraction_'+key].to_numpy()
            xx=np.arange(2)+(.153 if i else -.153)
            ax.bar(xx,vals,width=.27,color=color,linewidth=0)
            for k,row in enumerate(block.itertuples()):
                n=getattr(row,'n_'+key)
                hits=getattr(row,'lower_'+key)
                assert np.isclose(vals[k],hits/n)
                ax.text(xx[k],vals[k]+.023,f'{hits}/{n}',ha='center',va='bottom',fontsize=6.8)
        for k,q in enumerate(block.q_within_analysis):
            exponent=int(np.floor(np.log10(q)))
            if q<.001:
                qstr=f'{q*10**(-exponent):.2f} × 10$^{{{exponent}}}$'
            else:
                qstr=f'{q:.4f}'
            ax.plot([k-.153,k-.153,k+.153,k+.153],[.83,.86,.86,.83],color=INK,lw=.5)
            ax.text(k,.88,'q = '+qstr,ha='center',va='bottom',fontsize=6.6)
        ax.set(xlim=(-.50,1.50),ylim=(0,1.02))
        ax.set_yticks([0,.25,.5,.75,1],['0','25','50','75','100'])
        ax.set_xticks([0,1],LABELS)
        if not j:
            ax.set_ylabel('Genes with overlap (%)')

def render_main(destination=MODULE/'runs/legacy_figures/main'):
    dest=Path(destination)
    dest.mkdir(exist_ok=True,parents=True)
    with mpl.rc_context(STYLE):
        for indices,stem in [((0,1,2),'Fig6_Herring_postnatal_development')]+[((i,),s) for i,s in enumerate(STEMS)]:
            fig=plt.figure(figsize=(WIDTH/25.4,sum(HEIGHTS[i] for i in indices)/25.4))
            top=0
            for i in indices:
                (draw_a,draw_b,draw_c)[i](Panel(fig,top))
                top+=HEIGHTS[i]
            for ext in ('pdf','svg','png'):
                fig.savefig(dest/(stem+'.'+ext),dpi=450,facecolor='white')
            plt.close(fig)
            print('Saved',stem)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=MODULE/'runs/legacy_figures/main')
    render_main(parser.parse_args().out)
