from pathlib import Path
import os,json
ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'figures'/'mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
rows=json.loads((ROOT/'results_final/summary.json').read_text())['rows']
profiles=json.loads((ROOT/'results_final/profiles.json').read_text())
cases=list(dict.fromkeys(r['case'] for r in rows))
fig,axs=plt.subplots(1,3,figsize=(183/25.4,85/25.4),layout='constrained')
for k,(ax,param) in enumerate(zip(axs,['Cpp','Css','Cps'])):
    for j,case in enumerate(cases):
        r=next(r for r in rows if r['case']==case and r['parameter']==param)
        ax.plot([r['prior_low_pF'],r['prior_high_pF']],[j,j],color='.8',lw=6,solid_capstyle='butt')
        ax.plot([r['compatible_low_pF'],r['compatible_high_pF']],[j,j],color='#30759C',lw=2)
        ax.plot(r['truth_pF'],j,'|',ms=12,color='black',mew=1.5)
        ax.plot(r['estimate_pF'],j,'o',ms=3.5,color='#BA653C')
    ax.set_title(f'{chr(97+k)}  {param}',loc='left',fontweight='bold')
    ax.set_xlabel('Capacitance (pF)');ax.set_yticks(range(4),[c.replace('_','\n',1) for c in cases] if k==0 else ['']*4)
    ax.invert_yaxis()
fig.suptitle('Grey: prior   Blue: compatible grid span (not a certified CI)\nBlack tick: COMSOL-network truth   Orange dot: estimate',fontsize=7)
fig.savefig(OUT/'intervals.png',dpi=600,bbox_inches='tight')
fig.savefig(OUT/'intervals.svg',bbox_inches='tight')
fig.savefig(OUT/'intervals.pdf',bbox_inches='tight')
plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(183/25.4,115/25.4),layout='constrained')
for j,case in enumerate(cases):
    for k in range(3):
        ax=axs[j//2,k];rr=sorted([r for r in profiles if r['case']==case and r['k']==k],key=lambda r:r['value_pF'])
        ax.plot([r['value_pF'] for r in rr],[r['delta_cost'] for r in rr],'.-',lw=.7,ms=2,label=case.split('_',1)[1])
        if k==2:ax.set_yscale('symlog',linthresh=4)
        else:ax.set_ylim(0,4.5);ax.set_yticks([0,1,2,3,4])
        ax.set_xlabel(['Cpp','Css','Cps'][k]+' (pF)')
for j in range(2):
    for k in range(3):axs[j,k].axhline(3.84,color='.5',ls='--',lw=.7)
    axs[j,0].set_ylabel(['g08','g11'][j]+' delta weighted SSE');axs[j,2].legend(fontsize=6)
fig.savefig(OUT/'profiles.png',dpi=600,bbox_inches='tight')
fig.savefig(OUT/'profiles.svg',bbox_inches='tight')
fig.savefig(OUT/'profiles.pdf',bbox_inches='tight')
