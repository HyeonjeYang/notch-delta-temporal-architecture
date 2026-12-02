"""Minimal paper figures; never modifies previous figure assemblies."""
from pathlib import Path
import sys, json, shutil, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from figures.style import apply_style, BLUE, ORANGE, AQUA, INK, MUTED, SEQUENTIAL
from model.params import NotchDeltaParams
from model.fixed_point import homogeneous_fixed_point
from model.jacobian import jacobian_block
from control.state_space import nyquist_curve
from scripts.espl_models import loop
from figures.hex_plot import draw_hex_cells
OUT=ROOT/'output/paper_2026_11'
DATA=ROOT/'figures/data'
INPUTS=set()
def read(name):
    INPUTS.add(name)
    return pd.read_csv(DATA/name)
def label(ax,l): ax.text(-.04,1.07,l,transform=ax.transAxes,weight='bold',fontsize=11)
def save(fig,name):
    folder=ROOT/'tmp/paper_extended_figures' if name.startswith(('FigS2','FigS3')) else OUT/'figures'
    folder.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']: fig.savefig(folder/f'{name}.{ext}',dpi=300)
    plt.close(fig)
def main():
    (OUT/'figures').mkdir(parents=True,exist_ok=True)
    apply_style()
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'mathtext.fontset':'custom','mathtext.rm':'Times New Roman',
        'mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold',
        'mathtext.cal':'Times New Roman:italic','mathtext.sf':'Times New Roman',
        'mathtext.tt':'Times New Roman','mathtext.fallback':None,
        'axes.titlepad':9,'axes.labelsize':9,'font.size':9})
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
    a,b=axs; r=read('timescale_family.csv')
    a.loglog(r.alpha,r.P2_lambda,color=BLUE,label='Finite ASC response (AS)')
    a.axhline(r.P2_lambda_DNA.iloc[0],color=ORANGE,ls='--',label='Instantaneous ASC (QSS)')
    a.set(xlabel=r'Compensated turnover $\alpha_S$',ylabel='K-mode growth rate',title='Fixed static response at P2')
    a.legend(loc='lower right',fontsize=7)
    pars=read('global_sample_parameters.csv').iloc[1730]
    p=NotchDeltaParams(**{k:float(pars[k]) for k in NotchDeltaParams.__dataclass_fields__})
    fp=homogeneous_fixed_point(p); w=np.r_[0.,np.geomspace(1e-6,1e4,5000)]
    for z,c,lab in [(nyquist_curve(jacobian_block(-3.,fp,p),w),BLUE,'AS: two unstable poles'),
                    (loop(1j*w,-3.,fp,p,'AES',10.),AQUA,'Additional E: no unstable pole')]:
        b.plot(z.real,z.imag,color=c,label=lab); b.plot(z.real,-z.imag,color=c,alpha=.45)
    b.plot(1,0,'x',color=INK,ms=6); b.axhline(0,color=MUTED,lw=.6)
    b.set(xlabel=r'$\mathrm{Re}\,L_{-3}(i\omega)$',ylabel=r'$\mathrm{Im}\,L_{-3}(i\omega)$',xlim=(-.5,2),ylim=(-1.9,1.6),title='Fixed gain, different stability')
    b.legend(loc='lower left',fontsize=6.5)
    for ax,l in zip(axs,'AB'): label(ax,l)
    save(fig,'Fig2_static_and_dynamic_feedback')
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained'); a,b=axs
    r=read('pathway_resolution/operating_points.csv'); r=r[(r.point=='P2') & np.isfinite(r.n)]
    for mu,c,m,lab in [(-3.,BLUE,'o','K mode: stationary'),(6.,ORANGE,'s','Uniform mode')]:
        q=r[np.isclose(r.mu,mu)].sort_values('n')
        a.plot(q.n,q.rate,marker=m,color=c,label=lab,ms=4)
    a.axhline(0,color=MUTED,lw=.8); a.set(xscale='log',xlabel=r'Downstream stages $r$',ylabel='Leading real part',title='Mean response time fixed at 10')
    a.set_xticks([1,2,4,8,16,32],labels=['1','2','4','8','16','32']); a.legend(fontsize=7)
    r=read('pathway_resolution/replicates.csv'); nn=[1,2,3,4,6,8,16,32]
    for design,c,lab in [('primary',BLUE,'Original box (10 designs)'),('wide',ORANGE,'Wider box (5 designs)')]:
        q=r[r.design==design]; v=np.array([q[f'switch_to_osc_n{n}'].values*100 for n in nn])
        mean=v.mean(1); half=1.96*v.std(1,ddof=1)/np.sqrt(len(q))
        b.fill_between(nn,mean-half,mean+half,color=c,alpha=.18,lw=0)
        b.plot(nn,mean,'o-',color=c,label=lab,ms=3.5)
    b.set(xscale='log',ylim=(-2,85),xlabel=r'Downstream stages $r$',ylabel='Oscillation-led cases (%)',title='Among initially K-led unstable cases')
    b.set_xticks([1,2,4,8,16,32],labels=['1','2','4','8','16','32']); b.legend(fontsize=7)
    for ax,l in zip(axs,'AB'): label(ax,l)
    save(fig,'Fig3_pathway_shape')
    fig=plt.figure(figsize=(7.8,4.9),layout='constrained')
    gs=fig.add_gridspec(2,6,height_ratios=[.85,1])
    mapaxes=[fig.add_subplot(gs[0,0:2]),fig.add_subplot(gs[0,2:4])]
    clamp=fig.add_subplot(gs[0,4:6])
    axs=[fig.add_subplot(gs[1,0:3]),fig.add_subplot(gs[1,3:6])]
    molecular=pd.read_csv(OUT/'source_data/molecular_patterns/endpoint_fields.csv')
    logS=np.log10(molecular.S/molecular.Kd)
    norm=plt.Normalize(np.floor(logS.min()),np.ceil(logS.max()))
    for ax,model in zip(mapaxes,['AS','AE']):
        q=molecular[molecular.model==model].sort_values('cell')
        colours=SEQUENTIAL(norm(np.log10(q.S/q.Kd)))
        draw_hex_cells(ax,list(zip(q.dr,q.dc)),colours,radius=.57,linewidth=.8)
        for row in q.itertuples(): ax.text(row.dc+.5*row.dr,row.dr*np.sqrt(3)/2,str(row.cell),ha='center',va='center',fontsize=7,color='white' if np.log10(row.S/row.Kd)>norm.vmax-1.5 else INK)
        ax.set_title('ASC memory (AS)' if model=='AS' else 'Linear E memory (AE)',fontsize=9)
    label(mapaxes[0],'A')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=SEQUENTIAL),ax=mapaxes,location='bottom',fraction=.06,pad=.02,shrink=.65,aspect=35)
    cb.set_label(r'ASC activity $\log_{10}(S/K_d)$ at $t=600$',fontsize=8)
    from dataclasses import replace
    from model.params import P0
    from model.equations import hill_ASC
    step=read('espl_comparison/clamped_A.csv'); step=step[step.factor==2.]
    p=replace(P0,lam_N=2.); fp=homogeneous_fixed_point(p)
    s0=step.AS_S.iloc[0]; sinf=p.lam_ASC/p.d_ASC*hill_ASC(2*fp[2],p)
    for col,c,lab in [('AS_S',BLUE,'ASC'),('AE_S',ORANGE,'Linear E')]:
        clamp.plot(step.time,(step[col]-s0)/(sinf-s0),color=c,label=lab)
    q=step.iloc[::100]; exact=sinf+(s0-sinf)*np.exp(-p.d_ASC*q.time)
    clamp.plot(q.time,(exact-s0)/(sinf-s0),'o',mfc='white',mec=AQUA,ms=3,label='Exact nonlinear E')
    clamp.set(xlim=(0,50),xlabel=r'Time after $A$ step',ylabel=r'Fraction of final $S$ change',title=r'Doubled $A$ input (P2)')
    clamp.legend(fontsize=6.5,loc='lower right');label(clamp,'B')
    r=read('selection_statistics/maintenance_pairs.csv')
    keys=[('P2',.5),('P2',2.),('P3',.5),('P3',2.)]
    for ax,contrast,title,names in zip(axs,['AS_vs_AE','slowE_vs_slowS'],
            ['One response time, two locations','Two response times, exchanged locations'],
            [('ASC memory','Linear E memory'),('Slow E','Slow ASC')]):
        q=r[r.contrast==contrast].set_index(['point','bias']).loc[keys]
        x=np.arange(4)
        for offset,col,c,lab in [(-.16,'maintained_a',BLUE,names[0]),(.16,'maintained_b',ORANGE,names[1])]:
            ax.bar(x+offset,q[col],width=.28,color=c,label=lab)
            for xx,y in zip(x+offset,q[col]): ax.text(xx,y+1,str(int(y)),ha='center',fontsize=7)
        ax.set(xticks=x,xticklabels=['P2\n1.5×','P2\n3×','P3\n1.5×','P3\n3×'],ylim=(0,58),ylabel='Maintained starts (out of 48)',xlabel='Operating point and centre production factor',title=title)
        ax.legend(loc='upper left',fontsize=6.8,ncol=2)
    for ax,l in zip(axs,'CD'): label(ax,l)
    save(fig,'Fig4_linear_equivalence_and_selection')
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained'); a,b=axs
    runs=read('growth_validation.csv'); ts=read('growth_timeseries.csv')
    for run,c in [('full_P2',BLUE),('full_P3',ORANGE)]:
        row=runs[runs.run==run].iloc[0]; q=ts[ts.run==run]; q=q[q.time<=row.window_end]
        a.semilogy(q.time,q.a_D/q.a_D.iloc[0],color=c,label=f'{run[-2:]}: simulation')
        a.semilogy(q.time,np.exp(row.predicted_lambda*q.time),'--',color=INK,lw=.8)
    a.set(xlabel='Time (dimensionless)',ylabel='Delta-mode amplitude / initial',title='Actual small-amplitude fit windows'); a.legend(fontsize=7)
    near=read('pathway_resolution/near_onset.csv.gz'); near=near[(near.tau_loop>0)&(near.G_K>1)]
    edges=np.geomspace(1e-4,1,18); centers=np.sqrt(edges[:-1]*edges[1:])
    for n,c in [(1,BLUE),(8,ORANGE),(32,AQUA)]:
        error=abs(near.first_moment/near[f'K_rate_n{n}']-1)
        vals=[error[(near.G_K-1>=lo)&(near.G_K-1<hi)].median() for lo,hi in zip(edges[:-1],edges[1:])]
        b.loglog(centers,vals,'o-',color=c,label=rf'$r={n}$',ms=3)
    b.set(xlabel=r'Distance from onset $G(-3)-1$',ylabel='Median relative growth-rate error',title='First-moment approximation'); b.legend(fontsize=7)
    for ax,l in zip(axs,'AB'): label(ax,l)
    save(fig,'FigS1_growth_controls')
    fig,axs=plt.subplots(1,3,figsize=(9,2.8),layout='constrained')
    r=read('espl_turnover_audit/groups.csv')
    heatmap=SEQUENTIAL.copy();heatmap.set_bad('#E3E6E8')
    for ax,point in zip(axs[:2],['P2','P3']):
        q=r[r.point==point].pivot(index='tau_S',columns='tau_E',values='time_median').sort_index()
        im=ax.imshow(np.ma.masked_invalid(q.values),cmap=heatmap,vmin=0,vmax=280)
        for i,s in enumerate(q.index):
            for j,e in enumerate(q.columns):
                z=r[(r.point==point)&(r.tau_S==s)&(r.tau_E==e)].iloc[0]
                txt=f'{int(z.confirmed)}/4\n'+(f'{z.time_median:g}' if z.confirmed else f'{int(z.final_candidates_min)} cand.')
                ax.text(j,i,txt,ha='center',va='center',fontsize=7,color='white' if z.time_median>170 else INK)
        ax.grid(False); ax.set(xticks=range(3),xticklabels=['1','10','40'],yticks=range(3),yticklabels=['2.5','10','40'],xlabel=r'Repressor response $\tau_E$',ylabel=r'ASC response $\tau_S$',title=point)
    cb=fig.colorbar(im,ax=axs[:2],fraction=.025,pad=.03,location='bottom',shrink=.75); cb.set_label('Median confirmation time',fontsize=7)
    a=axs[2]; r=read('espl_comparison/clamped_A.csv'); r=r[r.factor==2.]
    from dataclasses import replace
    from model.params import P0
    from model.equations import hill_ASC
    p=replace(P0,lam_N=2.); fp=homogeneous_fixed_point(p); s0=r.AS_S.iloc[0]; sinf=p.lam_ASC/p.d_ASC*hill_ASC(2*fp[2],p)
    for col,c,lab in [('AS_S',BLUE,'ASC memory'),('AE_S',ORANGE,'Linear E memory')]:
        a.plot(r.time,(r[col]-s0)/(sinf-s0),color=c,label=lab)
    q=r.iloc[::100]; exact=sinf+(s0-sinf)*np.exp(-p.d_ASC*q.time)
    a.plot(q.time,(exact-s0)/(sinf-s0),'o',mfc='white',mec=AQUA,ms=3,label='Exact nonlinear E')
    a.set(xlim=(0,50),xlabel='Time after doubled A input',ylabel='Fraction of steady-state S change',title='Specified laws are distinguishable'); a.legend(fontsize=6.2,loc='lower right')
    for ax,l in zip(axs,'ABC'): label(ax,l)
    save(fig,'FigS2_turnover_and_realisation')
    fig,axes=plt.subplots(2,3,figsize=(8.6,4.8),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.25]})
    time=pd.read_csv(OUT/'source_data/molecular_patterns/timecourses.csv')
    for j,col in enumerate(['D','A']):
        v=np.log10(molecular[col]/molecular.Kd)
        norm=plt.Normalize(np.floor(v.min()),np.ceil(v.max()))
        for i,model in enumerate(['AS','AE']):
            ax=axes[i,j]; q=molecular[molecular.model==model].sort_values('cell')
            draw_hex_cells(ax,list(zip(q.dr,q.dc)),SEQUENTIAL(norm(np.log10(q[col]/q.Kd))),radius=.57,linewidth=.8)
            for row in q.itertuples(): ax.text(row.dc+.5*row.dr,row.dr*np.sqrt(3)/2,str(row.cell),ha='center',va='center',fontsize=7,color='white' if np.log10(getattr(row,col)/row.Kd)>norm.vmax-1.5 else INK)
            ax.set_title(f'{model}: '+('Delta' if col=='D' else 'Activated Notch'))
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=SEQUENTIAL),ax=axes[:,j],location='bottom',fraction=.035,pad=.02,shrink=.8)
        cb.set_label(rf'$\log_{{10}}({col}/K_d)$',fontsize=8)
    for i,model in enumerate(['AS','AE']):
        ax=axes[i,2]; q=time[time.model==model]
        for cell,g in q.groupby('cell'):
            ax.semilogy(g.time,g.S/g.Kd,color=ORANGE if cell==0 else MUTED,lw=1.8 if cell==0 else .65,alpha=1 if cell==0 else .7,label='Centre (0)' if cell==0 else ('Neighbours (1–6)' if cell==1 else None))
        ax.set(xlim=(0,200),xlabel='Time (dimensionless)',ylabel=r'ASC activity $S/K_d$',title=f'{model}: proneural separation');ax.legend(fontsize=6.5,loc='best')
    for ax,l in zip(axes.ravel(),'ABCDEF'):label(ax,l)
    save(fig,'FigS3_molecular_patterns')
    inputs={(DATA/name).relative_to(ROOT).as_posix():hashlib.sha256((DATA/name).read_bytes()).hexdigest() for name in sorted(INPUTS)}
    for name in ['endpoint_fields.csv','timecourses.csv']:
        p=OUT/'source_data/molecular_patterns'/name; inputs[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'figure_manifest.json').write_text(json.dumps({'math_font':'Times New Roman','inputs_sha256':inputs,'figures':3,'supplementary_figures':1,'extended_figures':'tmp/paper_extended_figures, excluded from upload'},indent=2),encoding='utf8')
    print('Wrote three main and one supplementary PDF / PNG pairs; extended plots kept outside upload.')
if __name__=='__main__': main()
