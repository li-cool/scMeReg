"""Figure 6: population, subtype contrasts, independent measurements and RNA trajectories."""
from fig6_story import *
from fig6_accessibility import read
from pathlib import Path
from shutil import copy2
from matplotlib.colors import Normalize
EV=ST/'evidence'
M=['Shared','CUX2','RORB','THEMIS']
ML=['All four','CUX2','RORB','THEMIS']
TEAL='#057c72'
def export(d,f):d.to_csv(FIGDATA/(f+'.csv'),index=False)
def hist(p):
    title(p,0,'c','Enhancer mCG in 20 shared donors')
    df=load('D_neuron_donors.csv').query("region=='enhancer'").copy()
    df['change_pp']=100*(df.mean_mcg-df.major_clust.map(df[df.stage_id.isin(EARLY)].groupby('major_clust').mean_mcg.mean()))
    export(df,'Fig6c_enhancer_donors')
    ax=p.axis(13.5,12.6,49,27)
    key(p,35,9.1,SHORT,COL,MARK)
    ax.axhline(0,color='#95a1a6',lw=.5,ls='--')
    line(ax,df,'change_pp',4,1)
    ax.set_ylabel('ΔmCG from early\nmean (pp)',fontsize=6.65,labelpad=1.9)
    ax.set_xlabel('Donor age',fontsize=6.8,labelpad=1.6)
    title(p,68,'d','Shared and subtype-biased enhancer changes')
    dd=read('shared_donor_means.csv').query("region=='enhancer' and module in @M").copy()
    dd['early']=dd.set_index(['module','ct']).index.map(dd[dd.stage_id.isin(EARLY)].groupby(['module','ct']).mcg.mean())
    dd['change_pp']=100*(dd.mcg-dd.early)
    export(dd,'Fig6d_shared_and_biased')
    counts=dd.groupby('module').n_regions.first()
    norm=TwoSlopeNorm(vcenter=0,vmin=-50,vmax=20)
    for i,ct in enumerate(SHORT):
        x=92+i*21.5
        mat=dd[dd.ct==ct].groupby(['module','stage_id']).change_pp.mean().unstack().loc[M,list(STAGES)]
        ax=p.axis(x,13.2,20.4,21.4);plain(ax)
        im=ax.pcolormesh(mat,cmap=DIV,norm=norm,edgecolors='white',lw=.38)
        ax.set_ylim(4,0);ax.set_xticks(np.arange(5)+.5,['N','I','C','Ad','A'])
        if i==0:ax.set_yticks(np.arange(4)+.5,[f'{v} ({counts[k]})' for k,v in zip(M,ML)])
        ax.tick_params(length=0,labelsize=6.4,pad=2)
        txt(p,x+10.2,9.8,ct,6.9,color=COL[i],weight='bold')
    cb=p.fig.colorbar(im,cax=p.axis(98,40.5,39,1.8),orientation='horizontal',ticks=[-50,-25,0,10,20])
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=6.1,length=1.3,pad=1.7)
    p.text(142,42,'ΔmCG from early\nmean (pp)',6.65)
def atac(p,letter='f'):
    title(p,92,letter,'Measured accessibility in CUX2 neurons')
    df=read('ATAC_donor_values.csv')
    block=df[(df.ct=='CUX2')&df.group.isin(['Declining','Stable','Increasing'])].copy()
    export(block,'FigS6_regional_b_measured_ATAC' if letter=='b' else 'Fig6f_measured_ATAC')
    labs=['Declining','Stable','Increasing'];colors=[DOWN,'#829099',UP]
    key(p,138,9.4,['mCG ↓ (883)','Low change (1,085)','mCG ↑ (6)'],colors,['o','s','^'])
    ax=p.axis(110,12.6,65.7,29.8)
    for lab,c,mark in zip(labs,colors,['o','s','^']):
        q=block[block.group==lab].copy()
        xx=np.log1p(12*q.years)
        ax.scatter(xx,q.value,s=9,c=c,marker=mark,alpha=.52,lw=0)
        z=q.assign(x=xx).groupby('Stage')[['x','value']].agg({'x':'median','value':'mean'}).loc[list(STAGES)]
        ax.plot(z.x,z.value,c=c,marker=mark,ms=3.5,lw=1.08,mew=.3,mec='white')
    ax.set_xticks(np.log1p([1,3,12,60,180,480]),['1 m','3 m','1 y','5 y','15 y','40 y'])
    ax.tick_params(labelsize=6.4,pad=1.5)
    ax.set_xlabel('ATAC donor age (n = 15)',fontsize=6.7,labelpad=1.4)
    ax.set_ylabel('Mean insertions per\nenhancer (CPM)',fontsize=6.65,labelpad=2)
    ax.grid(axis='y',color='#e1e6ea',lw=.45);ax.set_ylim(bottom=0)
def modes(p,letters='hi'):
    title(p,0,letters[0],'Age associations')
    title(p,57,letters[1],'Gene body mCG and RNA in CUX2 neurons')
    b=read('RNA_modes_projection_body.csv')
    genes=['ITPKA','ARC','MEF2C']
    export(b[['gene','ensg','feature_id','rho','q','delta','rna_rho','rna_q','rna_delta','n_hvg','mode','example']],'FigS6_regional_d_age_associations' if letters=='de' else 'Fig6h_age_associations')
    ax=p.axis(16.2,11.3,17.5,51.4);plain(ax)
    im=ax.pcolormesh(b[['rho','rna_rho']].values,cmap=DIV,vmin=-1,vmax=1,edgecolors='white',lw=.36)
    ax.set_ylim(len(b),0)
    ax.set_xticks([.5,1.5],['mCG','RNA']);ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(b))+.5,b.gene);ax.tick_params(length=0,labelsize=6.05,pad=1.7)
    for l in ax.get_yticklabels():
        l.set_fontstyle('italic')
        if l.get_text() in genes:l.set_weight('bold')
    for i,r in enumerate(b.itertuples()):
        for j,(q,rho) in enumerate([(r.q,r.rho),(r.rna_q,r.rna_rho)]):
            if q<.05:ax.scatter(j+.5,i+.5,c='white' if abs(rho)>.6 else INK,s=4,lw=0)
    bar(p,im,37.5,14,25,[-1,-.5,0,.5,1],'Age ρ')
    p.text(36.2,48,'●  q < 0.05',6.2)
    p.text(36.2,53,'RNA',6.45,weight='bold')
    for i,s in enumerate(['4 rising','14 NS','1 falling']):p.text(36.2,56.4+i*3.15,s,6.3)
    a=read('RNA_modes_donors.csv').query('example').copy()
    export(a[['donor','stage_id','numerical_age','gene','body','rna','mode']],'FigS6_regional_e_three_genes' if letters=='de' else 'Fig6i_three_genes')
    key(p,155,4,['mCG','RNA'],[TEAL,INK],['o','o'])
    for j,gene in enumerate(genes):
        x=70+37.9*j
        txt(p,x+15.2,10,gene,7.8,style='italic',weight='bold')
        r=b[b.gene.eq(gene)].iloc[0]
        txt(p,x+15.2,14,'ΔmCG  '+f'{100*r.delta:.1f} pp'.replace('-','−'),6.45,color=TEAL)
        q=a[a.gene.eq(gene)]
        for k,column in enumerate(['body','rna']):
            ax=p.axis(x,16.5+k*20.9,30.5,17.8)
            y=q[column]*(1 if k else 100)
            xx=np.log1p(12*q.numerical_age)
            z=q.assign(x=xx,y=y).groupby('stage_id').agg({'x':'median','y':'mean'}).loc[list(STAGES)]
            c=[TEAL,INK][k]
            ax.plot(z.x,z.y,color=c,marker='o',lw=1,ms=3.4,mew=.35,mec='white',zorder=3)
            ax.scatter(xx,y,c=c,s=8,alpha=.36,lw=0)
            ax.set_xlim(-.15,6.36)
            ax.set_xticks(np.log1p([0,12,120,480]),['Birth','1 y','10 y','40 y'])
            ax.tick_params(labelsize=6.1,pad=1.3);ax.tick_params(axis='x',labelbottom=bool(k))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.grid(axis='y',color='#e1e6ea',lw=.42);ax.margins(y=.13)
            if not j:ax.set_ylabel(['Predicted\nmCG (%)','RNA\nlog1p(CP10k)'][k],fontsize=6.6,labelpad=1.7)
        txt(p,x+15.2,63.2,['RNA rises','RNA trend NS','RNA falls'][j],6.75,weight='bold')
    txt(p,123.2,68.1,'Donor age (n = 24)',6.7,color=GREY)
MAIN=[(overview,None,54,'ab_population_atlas'),(hist,None,50,'cd_enhancer_trajectories'),
      (lambda p:regional_evidence(p,atac),None,52,'ef_external_DMRs_and_ATAC'),
      (lambda p:enrichment(p,'g'),None,40,'g_developmental_GO'),(modes,None,71,'hi_body_and_RNA')]
if __name__=='__main__' and '--preview' in __import__('sys').argv:
    with mpl.rc_context(STYLE):
        render([MAIN[0],MAIN[1],(regional_evidence,None,52,''),*MAIN[3:]],MODULE/'runs/fig6_evidence/preview')
