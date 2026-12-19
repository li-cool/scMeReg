"""Render the regional extension, two print pages and seven standalone panels."""
from pathlib import Path
import numpy as np
import pandas as pd
from fig6_journal import (Panel, WIDTH, STYLE, COLORS, LABELS, SYMBOLS, INK,
    plt, mpl, Line2D, LinearSegmentedColormap, Normalize, luminance_text_color)
from herring_regional_analysis import (EXC,CELLS,MODS,OUT,VIEWS,TYPES,STAGES,MODULE)
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

DEST=MODULE/'runs/legacy_figures/regional'
REG=['Promoter','Gene body','Enhancer']
NAMES=[*LABELS,'L5–6 THEMIS','L5–6 TLE4','PV','SST','VIP','Astrocytes','Oligodendrocytes']
SHORT=['CUX2','RORB','THEMIS','TLE4']
COL=[*COLORS,'#378769','#855984']
MARK=[*SYMBOLS,'s','D']
AGE=['Neo.','Inf.','Child','Adol.','Adult']
BLUE=LinearSegmentedColormap.from_list('seq',['#f6fafc','#d9ebf1','#8ac1d2','#387fad','#104166'])
DIV=LinearSegmentedColormap.from_list('div',['#144c7e','#72b0cc','#f8f8f5','#e9a478','#a23e28'])
DOWN,UP='#226e9d','#ca693a'
GREY='#525f69'
def read(f):return pd.read_csv(OUT/(f+'.csv'))
def heat(p,box,x,rows,cols,cm,lo,hi,fmt,size=6.5):
    ax=p.axis(*box)
    n,k=x.shape
    norm=Normalize(lo,hi)
    im=ax.pcolormesh(x,cmap=cm,norm=norm,edgecolors='white',linewidth=.45)
    ax.set_ylim(n,0)
    for i,j in np.ndindex(x.shape):
        ax.text(j+.5,i+.5,fmt(i,j,x[i,j]),ha='center',va='center',fontsize=size,
                color=luminance_text_color(cm(norm(x[i,j]))))
    ax.set_xticks(np.arange(k)+.5,cols)
    ax.set_yticks(np.arange(n)+.5,rows if rows is not None else ['']*n)
    ax.tick_params(length=0,pad=2.4,labelsize=6.5)
    for s in ax.spines.values():s.set_visible(False)
    return ax,im

def bar(p,im,x,y,h,ticks,label):
    cb=p.fig.colorbar(im,cax=p.axis(x,y,1.8,h),ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5,pad=1.7,labelsize=6.2)
    cb.set_label(label,fontsize=6.6,labelpad=2)
def legend(p,x,y,n):
    h=[Line2D([],[],color=c,marker=s,ms=3.5,lw=1.05,mew=.3,mec='white') for c,s in zip(COL,MARK)]
    p.fig.legend(h[:n],NAMES[:n],ncol=n,frameon=False,fontsize=6.9,bbox_to_anchor=p.xy(x,y),
                 loc='center',borderaxespad=0,handlelength=1.45,handletextpad=.4,columnspacing=1.5)
def line(ax,d,key,n=2,scale=1,xt=True):
    for ct,c,s in zip(EXC[:n],COL,MARK):
        sub=d[d.major_clust==ct]
        assert sub.donor.is_unique
        y=scale*sub[key]
        x=np.log1p(12*sub.numerical_age)
        z=sub.assign(x=x,y=y).groupby('stage_id').agg({'x':'median','y':'mean'}).loc[list(STAGES)]
        ax.scatter(x,y,s=7.4,c=c,marker=s,alpha=.37,edgecolor='none',zorder=2)
        ax.plot(z.x,z.y,color=c,marker=s,ms=3.2,mew=.3,mec='white',lw=1.0,zorder=3)
    ax.set_xlim(-.13,6.38)
    ax.set_xticks(np.log1p([0,3,12,60,180,480]),['Birth','3 m','1 y','5 y','15 y','40 y'])
    ax.tick_params(labelsize=6.2,axis='both')
    ax.tick_params(axis='x',labelbottom=xt)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(axis='y',color='#e4e9ec',lw=.4,zorder=0)
    ax.margins(y=.1)

def panel_a(p):
    p.header('a','Predicted mCG across nine postnatal cell populations',False)
    d=read('A_regional_summary')
    for j,v in enumerate(VIEWS):
        b=d[d.region==v].set_index('major_clust').loc[CELLS]
        x=25+46*j
        p.text(x+21.7,10.7,f'{REG[j]}  (n = {b.n_regions.iloc[0]:,})',7.4,weight='bold',ha='center')
        ax,im=heat(p,(x,14,43.5,37),100*b[list(STAGES)].values,NAMES if j==0 else None,AGE,BLUE,40,90,lambda i,j,x:f'{x:.1f}',6.4)
        for i in [4,7]:ax.axhline(i,c='white',lw=1.3)
    bar(p,im,163,14,37,[40,50,60,70,80,90],'Predicted mCG (%)')

def panel_b(p):
    p.header('b','Postnatal trajectories in four excitatory neuron populations',False)
    legend(p,91,10.5,4)
    d=read('B_donor_mCG')
    for j,v in enumerate(VIEWS):
        x=14+56*j
        p.text(x+23.5,17,REG[j],7.5,weight='bold',ha='center')
        ax=p.axis(x,20.5,47,25)
        line(ax,d[d.region==v],'mean_mcg',4,100)
        if not j:ax.set_ylabel('Predicted mCG (%)',fontsize=7.1)
        if j<2:ax.set_ylim(66,74);ax.set_yticks([66,68,70,72,74])
        else:ax.set_ylim(55,75);ax.set_yticks([55,60,65,70,75])
    p.text(90,54,'Donor age',7.2,ha='center')

def panel_c(p):
    p.header('c','Age-associated regions follow two predominant trajectories',False)
    d=read('C_profiles')
    a=read('A_regional_summary')
    ax=p.axis(13,15,40,24)
    for k,c,l in [(1,DOWN,'Decreasing'),(2,UP,'Increasing')]:
        sub=d[d.cluster==k]
        v=np.average(sub[['z_'+s for s in STAGES]],axis=0,weights=sub.n)
        ax.plot(range(5),v,c=c,marker='o',ms=3,lw=1.15,label=l)
    ax.axhline(0,c='#a8b6be',lw=.55,ls=':',zorder=0)
    ax.set_xticks(range(5),AGE);ax.tick_params(labelsize=6)
    ax.set_yticks([-1.5,0,1.5]);ax.set_ylim(-1.8,1.8)
    ax.set_ylabel('Mean z score',fontsize=7)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.2,frameon=False,handlelength=1.1,handletextpad=.4,columnspacing=.9,borderaxespad=0)
    for j,v in enumerate(VIEWS):
        x=70+j*36
        p.text(x+16,11.1,REG[j],7.3,weight='bold',ha='center')
        ax=p.axis(x,15,32,24)
        base=a[a.region==v].n_regions.iloc[0]
        for k,c,sign in [(1,DOWN,-1),(2,UP,1)]:
            sub=d[(d.region==v)&(d.cluster==k)].set_index('major_clust').loc[EXC]
            ax.barh(range(4),sign*100*sub.n/base,height=.65,color=c)
        ax.set_xlim(-50,50);ax.set_ylim(3.5,-.5)
        ax.set_xticks([-50,0,50],['50','0','50']);ax.tick_params(labelsize=6.3)
        ax.set_yticks(range(4),SHORT if j==0 else ['']*4);ax.tick_params(axis='y',length=0)
        ax.axvline(0,lw=.45,c=INK);ax.spines['left'].set_visible(False)
    p.text(122,47,'Share of all regions in each panel (%)',7,ha='center')

def panel_d(p):
    p.header('d','Functional enrichment among regions with declining predicted mCG',False)
    df=pd.read_csv(OUT/'D_GO_all_tests.csv.gz')
    ids=['GO:0007399','GO:0022008','GO:0030182','GO:0031175','GO:0061564']
    df=df[(df.cluster==1)&df.term.isin(ids)]
    names=[df.loc[df.term==i,'name'].iloc[0].capitalize() for i in ids]
    for j,v in enumerate(VIEWS):
        x=44+39.5*j
        p.text(x+18.8,10.8,REG[j],7.3,weight='bold',ha='center')
        sub=df[df.region.eq(v)]
        r=lambda key:sub.pivot(index='term',columns='major_clust',values=key).loc[ids,EXC].values
        q=r('q_all')
        ax,im=heat(p,(x,14,37.5,23.8),r('fold'),names if j==0 else None,SHORT,BLUE,0,2.5,
                   lambda i,j,x:f'{x:.2f}'+('*' if q[i,j]<.05 else ''),6.25)
        ax.tick_params(axis='x',labelsize=6.05)
    bar(p,im,163,14,23.8,[0,1,2,2.5],'Fold enrichment')
    p.text(44,46,'*  BH-adjusted P < 0.05 across all 64,312 tests',6.6,color=GREY)

def panel_e(p):
    p.header('e','Measured RNA and predicted mCG in neuronal gene sets',False)
    d=read('E_module_statistics')
    names=['Neuron projection development','Synapse organization','Membrane potential regulation','Potassium ion transport']
    for j,v in enumerate(VIEWS):
        x=42+40*j
        sub=d[d.region==v]
        p.text(x+18.7,10,REG[j],7.5,weight='bold',ha='center')
        for h,z in enumerate(['rna','mcg']):
            t=sub[sub.measurement==z]
            mat=lambda name:t.pivot(index='go_id',columns='major_clust',values=name).loc[MODS,EXC].values
            q=mat('q')
            y=13+22*h
            ax,im=heat(p,(x,y,37.5,19.8),mat('rho'),names if j==0 else None,SHORT if h==1 else ['']*4,DIV,-1,1,
                lambda i,j,x:f'{0 if abs(x)<.005 else x:.2f}'.replace('-','−')+('*' if q[i,j]<.05 else ''),6.1)
            ax.tick_params(axis='x',labelsize=6)
    for y,l in [(23,'RNA'),(45,'mCG')]:p.text(3.8,y,l,7.4,rotation=90,weight='bold',ha='center')
    bar(p,im,163,13,41.8,[-1,-.5,0,.5,1],'Spearman ρ with age')
    p.text(42,62.7,'*  BH-adjusted P < 0.05 across 96 tests. Gene membership is matched within each column group.',6.4,color=GREY)
    p.text(9,70,'Potassium ion transport  ·  11 genes with gene-body predictions',7.7,weight='bold')
    legend(p,146,70,2)
    b=read('E_module_donors')
    b=b[(b.go_id==MODS[-1])&(b.region=='gene_body')]
    for j,(key,title) in enumerate([('rna','Observed RNA  ·  log1p(CP10k)'),('mcg','Predicted gene-body mCG (%)')]):
        x=15+j*84
        ax=p.axis(x,79.5,72,18.5)
        line(ax,b,key,scale=100 if j else 1)
        p.text(x+36,76,title,7.1,ha='center')

def panel_f(p):
    p.header('f','Promoter and gene-body mCG at the same loci')
    d=read('F_examples')
    for j,gene in enumerate(['RFTN1','ARC','CELF2']):
        x=15+56*j
        p.text(x+23,10.3,gene,7.9,weight='bold',style='italic',ha='center')
        for i,key in enumerate(['rna','promoter','gene_body']):
            ax=p.axis(x,14+18*i,46,15.7)
            line(ax,d[d.gene==gene],key,scale=100 if i else 1,xt=i==2)
            if i:
                ax.set_ylim(0,90);ax.set_yticks([0,40,80])
            if j==0:
                ax.set_ylabel(['RNA\nlog1p(CP10k)','Promoter\nmCG (%)','Gene body\nmCG (%)'][i],fontsize=6.6,labelpad=2.2)
    p.text(90,74,'Donor age',7.1,ha='center')

def panel_g(p):
    p.header('g','Agreement with independent infant-to-adult methylation data',False)
    d=read('G_external_directions')
    rows=[*TYPES,'Astro']
    for j,title in enumerate(['Adult lower','Adult higher','Balanced mean']):
        x=21+j*47.5
        p.text(x+22.3,10.8,title,7.5,ha='center',weight='bold')
        ss=d[d.published_dmr_sign==(-1 if j!=1 else 1)]
        pivot=lambda k:ss.pivot(index='major_clust',columns='view',values=k).loc[rows,[v+'_mCG' for v in VIEWS]].values
        a=pivot('balanced_direction_agreement' if j==2 else 'direction_agreement')
        n=pivot('n'); s=pivot('same_sign')
        ax,im=heat(p,(x,14,44.5,21.5),a,[*LABELS,'Astrocytes'] if not j else None,REG,BLUE,0,1,
            lambda i,k,x:f'{100*x:.1f}%'+(f'\n{s[i,k]}/{n[i,k]}' if j<2 else ''),6.3)
    bar(p,im,163,14,21.5,[0,.5,1],'Agreement')
    p.text(21,44,'GSE213950  ·  Matched direction / regions with a unique reference direction. Both directions receive equal weight.',6.5,color=GREY)

def paired_summary(p):
    p.header('a','Change in the CUX2 − RORB gap from early to late ages',False)
    d=read('B_paired_contrasts')
    ax=p.axis(44,15,94,34)
    ax.axvline(0,color='#879098',ls=':',lw=.8)
    for h,(cohort,lab,c,m) in enumerate([('all','All available donors',DOWN,'o'),('four_type_intersection','Donors shared by four populations',UP,'s')]):
        t=d[d.cohort==cohort]
        x=t.delta_pp.to_numpy()
        ax.errorbar(x,np.arange(5)+(h-.5)*.31,xerr=[x-t.low,t.high-x],fmt=m,ms=3.6,color=c,capsize=1.7,lw=.9,label=lab)
        if h==0:
            for i,row in enumerate(t.itertuples()):
                p.text(141,18.4+6.8*i,f'{row.delta_pp:.2f}  [{row.low:.2f}, {row.high:.2f}]'.replace('-','−'),6.6)
    ax.set_xlim(-6.1,.2);ax.set_ylim(4.5,-.5)
    ax.set_yticks(range(5),REG+['Enhancer − promoter','Enhancer − gene body'])
    ax.set_xlabel('Late − early change (percentage points)')
    ax.axhline(2.5,color='#c4cdd0',lw=.65)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=6.7,borderaxespad=0)
    p.text(141,11,'All donors  [95% CI]',6.8,weight='bold')
    p.text(1.6,65,'b',11,weight='bold')
    p.text(9,65,'Methylation changes at 150 genes with both regions represented',8.9,weight='bold')
    f=read('F_matched_effects')
    q=read('F_matched_summary').set_index('major_clust')
    for j,ct in enumerate(TYPES):
        ax=p.axis(15+51*j,76,41,35)
        t=f[f.major_clust==ct]
        ax.axvline(0,color='#c0c7ce',lw=.6,zorder=0)
        ax.axhline(0,color='#c0c7ce',lw=.6,zorder=0)
        for subset,c in [(t[~t.both_down],'#b7c2cb'),(t[t.both_down],COL[j])]:
            ax.scatter(100*subset.delta_promoter,100*subset.delta_gene_body,s=10,color=c,alpha=.86,lw=0)
        ax.set_title(f'{LABELS[j]}    ρ = {q.loc[ct,"rho_delta_promoter_body"]:.2f}',fontsize=7.3)
        ax.set_xlim(-31,12);ax.set_ylim(-31,12)
        ax.set_xticks([-30,-20,-10,0,10]);ax.set_yticks([-30,-20,-10,0,10])
        if not j:ax.set_ylabel('Gene-body ΔmCG (pp)')
        ax.set_xlabel('Promoter ΔmCG (pp)')
    ax=p.axis(132,76,43,35)
    off=np.zeros(4)
    for col,lab,c in [('n_rna_up','Up','#236c9b'),('n_rna_ns','NS','#d2dbe1'),('n_rna_down','Down','#c56538')]:
        v=q.loc[EXC,col].values
        ax.barh(range(4),v,left=off,height=.62,color=c,label=lab)
        for i,n in enumerate(v):
            if n:ax.text(off[i]+n/2,i,str(n),fontsize=6.5,ha='center',va='center',color=INK if lab=='NS' else 'white')
        off+=v
    ax.set_ylim(3.5,-.5);ax.set_xlim(0,32);ax.set_yticks(range(4),SHORT)
    ax.set_title('RNA age trend',fontsize=7.3)
    ax.set_xlabel('Genes decreasing in both regions',fontsize=6.8)
    ax.legend(ncol=3,fontsize=6.3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.26),columnspacing=.8,handlelength=1,handletextpad=.4)
    p.text(15,125,'Colored points mark significant declines in both regions. NS, RNA trend not significant.',6.5,color=GREY)
    p.text(1.6,135,'c',11,weight='bold')
    p.text(9,135,'Potassium ion transport compared with matched random gene sets',8.9,weight='bold')
    null=pd.read_csv(OUT/'E_matched_null.csv.gz')
    obs=read('E_matched_gene_sets')
    for j,ct in enumerate(TYPES):
        ax=p.axis(16+85*j,147,68,34)
        sub=null[(null.major_clust==ct)&(null.go_id==MODS[-1])]
        r=obs[(obs.major_clust==ct)&(obs.go_id==MODS[-1])].iloc[0]
        ax.hexbin(sub.delta_rna,sub.delta_mcg*100,cmap='Greys',bins='log',gridsize=34,mincnt=1,linewidths=0.1,rasterized=True)
        ax.scatter(r.delta_rna,100*r.delta_mcg,color=COL[j],s=32,marker=MARK[j],ec='white',lw=.5)
        ax.set_title(f'{LABELS[j]}    q = {r.q_both:.3f}',fontsize=7.5)
        ax.set_xlabel('Change in mean RNA  ·  log1p(CP10k)')
        if not j:ax.set_ylabel('Gene-body ΔmCG (pp)')
        ax.set_xlim(-.17,.23);ax.set_ylim(-12,3)
    p.text(16,195,'Gray density, 10,000 sets matched on early RNA and mCG. Colored symbols, the 11-gene set. Two directional tests per comparison.',6.55,color=GREY)

PANELS=[(panel_a,59,'a_regional_overview'),(panel_b,59,'b_excitatory_trajectories'),(panel_c,52,'c_trajectory_clusters'),
        (panel_d,51,'d_GO_enrichment'),(panel_e,107,'e_functional_modules'),(panel_f,79,'f_paired_loci'),(panel_g,49,'g_external_agreement')]
def render(group,stem,pdf=None):
    height=sum(h for _,h,_ in group)
    fig=plt.figure(figsize=(WIDTH/25.4,height/25.4))
    y=0
    for fn,h,_ in group:
        fn(Panel(fig,y));y+=h
    for ext in ['svg','pdf','png']:
        fig.savefig(DEST/(stem+'.'+ext),dpi=400)
    if pdf:pdf.savefig(fig)
    plt.close(fig)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    with mpl.rc_context(STYLE):
        with PdfPages(DEST/'Fig6_regional_development.pdf') as pdf:
            render(PANELS[:4],'Fig6_regional_a_d',pdf)
            render(PANELS[4:],'Fig6_regional_e_g',pdf)
        for item in PANELS:render([item],'Fig6'+item[2])
        render([(paired_summary,201,'')],'FigS_regional_paired_checks')
