from pathlib import Path
import os,json,csv
ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'figures/mplconfig')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=600,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)

fig,ax=plt.subplots(figsize=(183/25.4,105/25.4));ax.set_xlim(0,12);ax.set_ylim(0,7);ax.axis('off')
ax.text(0,6.8,'a  Candidate energy-complete equivalent circuit',weight='bold',fontsize=9)
# Four external terminals connect to a power-conserving multiport mapping.
terminal_y=[5.7,5.05,4.4,3.75]
for y,label in zip(terminal_y,[r'$p^+$',r'$p^-$',r'$s^+$',r'$s^-$']):
    ax.plot([.5,2.8],[y,y],color='black',lw=.9);ax.plot(.5,y,'o',color='black',ms=3);ax.text(.1,y,label,va='center')
ax.add_patch(Rectangle((2.8,3.3),3,2.85,facecolor='#EDF3F7',edgecolor='#30759C'))
ax.text(4.3,5.65,'Ideal lossless multiport\nvoltage / current mapping',ha='center',va='center',fontsize=7)
ax.text(4.3,4.65,r'$e=UTv_t$'+'\n'+r'$i_t=T^TU^Ti_c$',ha='center',va='center',fontsize=9)
ax.text(4.3,3.65,r'Unknown ratios: $a_p,a_s,k$',ha='center',fontsize=7)
ys=[5.75,4.75,3.75]
labs=[r'$C_x$',r'$C_{d1}$',r'$C_{d2}$']
forms=[r'$e_x=c+a_pd_P+a_sd_S$',r'$e_1=d_P+kd_S$',r'$e_2=d_S$']
for y,label,form in zip(ys,labs,forms):
    ax.plot([5.8,8.9],[y,y],color='black',lw=.9)
    ax.plot([8.9,8.9],[y-.2,y+.2],color='black',lw=1.2)
    ax.plot([9.1,9.1],[y-.2,y+.2],color='black',lw=1.2)
    ax.plot([9.1,10.4],[y,y],color='black',lw=.9)
    ax.text(7.35,y+.22,form,ha='center',fontsize=7)
    ax.text(9,y+.28,label,ha='center',fontsize=9)
ax.plot([10.4,10.4],[3.2,5.75],color='black',lw=.9)
ax.text(10.7,4.5,'Modal\nreference\n(not PE)',ha='left',va='center',fontsize=7)
# Separate parallel multiports: schematic interconnections represented by terminal labels.
for x,title in [(1.3,'Magnetic four-port\n'+r'$Y_{RL}(s)$'),(5.8,'Ground / chassis four-port\n'+r'$Y_g(s)$')]:
    ax.add_patch(Rectangle((x,1.25),3.5,1.05,facecolor='#F5F5F5',edgecolor='.4'))
    ax.text(x+1.75,1.78,title,ha='center',va='center')
    ax.text(x+1.75,2.45,r'$p^+,p^-,s^+,s^-$'+' (same terminals)',ha='center',fontsize=6.5)
ax.text(0,.65,'Three positive capacitors + three coupling ratios; not a three-unknown Pi model.',fontsize=7)
ax.text(0,.15,'Known magnetic and ground backgrounds in this validation; no physical winding taps implied.',fontsize=7)
save(fig,'topology')

summary=json.loads((ROOT/'results_joint/summary.json').read_text())['summaries']
fig,axes=plt.subplots(1,2,figsize=(183/25.4,78/25.4),layout='constrained')
for ax,volts in zip(axes,[2,48]):
    for scene,label,color in [('noise','Noise; calibrated','#777777'),('noise_gain','Gain error; ignored','#BA653C'),('noise_gain_joint','Gain error; jointly fitted','#30759C')]:
        r=next(r for r in summary if r['volts']==volts and r['scene']==scene)
        y=[r[k+'_error_pct_p95'] for k in ['Cx','Cd1','Cd2']]
        ax.plot(range(3),y,'o-',ms=4,color=color,label=label)
    ax.axhline(10,color='black',ls='--',lw=.7)
    ax.set_yscale('log');ax.set_xticks(range(3),[r'$C_x$',r'$C_{d1}$',r'$C_{d2}$'])
    ax.set_title(f'{"a" if volts==2 else "b"}  Differential voltage: +/-{volts} V',loc='left',fontsize=8)
    ax.set_ylabel('Absolute parameter error, P95 (%)')
axes[1].legend(fontsize=6,loc='upper left')
fig.suptitle('12 COMSOL-matrix devices x 20 noise seeds per condition; all trials included',fontsize=7)
save(fig,'identification')

with (ROOT/'results_joint/model_errors.csv').open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h))
fig,ax=plt.subplots(figsize=(183/25.4,75/25.4),layout='constrained')
for label,name,color in [('coupling_only','Coupling-only module','#888888'),('symmetric_bestfit','Symmetric structure: best fit','#BA653C'),('energy_complete','Energy-complete candidate','#30759C')]:
    r=[r for r in rows if r['model']==label and r['volts']=='48']
    ax.plot(range(12),[float(a['delta_current_error_pct']) for a in r],'o-',label=name,color=color,ms=3)
ax.set_yscale('log');ax.set_xticks(range(12),[f'g{i:02d}' for i in range(12)])
ax.set_ylabel('Capacitive-increment current error (%)');ax.set_xlabel('COMSOL-matrix device')
ax.legend(fontsize=6);ax.set_title('Forward-model comparison (not a reproduction of a published prototype)',loc='left',fontsize=8)
save(fig,'model_comparison')
