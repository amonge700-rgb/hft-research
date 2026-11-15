"""Plot complete EXP-037 summaries; no trial exclusion or invented data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
 'font.size':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def read(folder):
    return json.loads((ROOT/folder/'summary.json').read_text())['summaries']
def save(fig,name):
    fig.savefig(OUT/(name+'.svg'))
    fig.savefig(OUT/(name+'.pdf'))
    fig.savefig(OUT/(name+'.png'),dpi=600)
    plt.close(fig)
keys=['Cx_error_pct_p95','Cd1_error_pct_p95','Cd2_error_pct_p95']
fig,axs=plt.subplots(1,2,figsize=(183/25.4,85/25.4),layout='constrained')
for ax,folder,title,label in zip(axs,['results','results_joint_background'],
 ['Subtract nominal background','Joint L + ground + gains'],['a','b']):
    rows=read(folder); ls=sorted({r['epsL'] for r in rows}); gs=sorted({r['epsG'] for r in rows})
    mat=np.array([[max(next(r for r in rows if r['epsL']==l and r['epsG']==g)[k] for k in keys) for l in ls] for g in gs])
    assert np.all(mat>0)
    im=ax.imshow(mat,norm=LogNorm(2,20000),cmap='cividis',origin='lower',aspect='auto')
    for j,g in enumerate(gs):
        for i,l in enumerate(ls):
            r=next(r for r in rows if r['epsL']==l and r['epsG']==g)
            ax.text(i,j,f'{mat[j,i]:.1f}\n'+('PASS' if r['pass'] else 'FAIL'),ha='center',va='center',color='white' if mat[j,i]<150 else 'black',fontsize=6)
    ax.set(xticks=range(4),xticklabels=[f'{100*l:g}' for l in ls],yticks=range(4),yticklabels=[f'{100*g:g}' for g in gs],xlabel='L element perturbation bound (%)',ylabel='Ground branch perturbation bound (%)',title=title)
    ax.text(-.12,1.06,label,transform=ax.transAxes,fontweight='bold',fontsize=8)
fig.colorbar(im,ax=axs,label='Largest of three capacitance-error P95 values (%)',shrink=.85)
save(fig,'background_grid')

rows=read('results_validation')
fig,axs=plt.subplots(1,2,figsize=(183/25.4,90/25.4),layout='constrained')
cases=list(dict.fromkeys(r['case'] for r in rows))
for method,color,marker,offset in [('joint_L_G','#888888','s',-.07),('joint_L_R_G','#0072B2','o',.07)]:
    rr=[next(r for r in rows if r['case']==c and r['method']==method) for c in cases]
    axs[0].plot(np.arange(4)+offset,[max(r[k] for k in keys) for r in rr],marker=marker,color=color,label='Fit L, ground'+(', R' if method.endswith('R_G') else '; fixed R'),linestyle='none')
    axs[1].plot(np.arange(4)+offset,[r['held_cap_error_pct_p95'] for r in rr],marker=marker,color=color,linestyle='none')
for i,ax in enumerate(axs):
    ax.set_yscale('log'); ax.axhline(10,color='#A65F36',ls='--',lw=.9)
    ax.set(xticks=range(4),xticklabels=['1 / 10 / 0','1 / 10 / 5','5 / 20 / 5','1 / 50 / 5'],xlabel='Perturbation bounds: L / ground / R (%)')
    ax.text(-.12,1.04,'ab'[i],transform=ax.transAxes,fontweight='bold',fontsize=8)
axs[0].set_ylabel('Largest capacitance-error P95 (%)');axs[1].set_ylabel('Held-out capacitive-current error P95 (%)')
axs[0].legend(fontsize=6,loc='center left',frameon=False)
save(fig,'independent_seed_validation')
