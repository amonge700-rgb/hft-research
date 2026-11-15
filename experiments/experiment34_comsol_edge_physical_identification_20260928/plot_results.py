from pathlib import Path
import csv,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                    'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,
                    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
BLUE='#33658A';ORANGE='#D98537';GRAY='#69737C'

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=600,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)

z=np.load(ROOT/'results/representative.npz');v=z['voltage'];i=z['current'];p=z['prediction']
t=z['time'];dt=t[1]-t[0];period=t[-1]+dt
ids=np.r_[np.where(t>period-.2e-6)[0],np.where(t<1.25e-6)[0]]
tt=np.where(t[ids]>period/2,t[ids]-period,t[ids])*1e6
fig,ax=plt.subplots(3,1,figsize=(7.2,5.5),sharex=True)
for a in ax:a.grid(alpha=.15)
ax[0].plot(tt,(v[0]-v[1])[ids],color=BLUE,label='primary differential')
ax[0].plot(tt,(v[2]-v[3])[ids],color=ORANGE,label='secondary differential')
ax[0].set_ylabel('Voltage (V)');ax[0].legend(ncol=2,fontsize=7)
ax[1].plot(tt,((v[0]+v[1])/2-1)[ids],color=BLUE,label='primary common mode')
ax[1].plot(tt,((v[2]+v[3])/2-1)[ids],color=ORANGE,label='secondary common mode')
ax[1].set_ylabel('CM deviation (V)');ax[1].legend(ncol=2,fontsize=7)
for k,c in [(2,BLUE),(3,ORANGE)]:
    ax[2].plot(tt,i[k,ids]*1e6,color=c,lw=1,label=('primary' if k==2 else 'secondary')+' net current')
    ax[2].plot(tt,p[k,ids]*1e6,color='black',ls='--',lw=.6)
ax[2].set_ylabel('Net current (µA)');ax[2].set_xlabel('Time relative to primary edge (µs)')
ax[2].legend(ncol=2,fontsize=7)
for j,a in enumerate(ax):a.text(-.09,.95,'abc'[j],transform=a.transAxes,weight='bold')
save(fig,'fig1_natural_edges')

summary=json.loads((ROOT/'results/summary.json').read_text())['groups']
vals=np.array([[g[k+'_error_p95']*100 for k in ['Cpp','Css','Cps']] for g in summary])
methods={'periodic_fft_dm':'Periodic FFT / DM','edge_time_dm':'Edge / DM',
         'edge_time_all':'Edge / DM + net','edge_cwt_all':'Edge CWT / DM + net'}
scenes={'fixed_cm':'Fixed CM','natural_skew':'Natural skew','redistribution':'Redistribution'}
fig,ax=plt.subplots(figsize=(7.2,5.8))
im=ax.imshow(vals,cmap='YlOrRd',norm=LogNorm(vmin=.5,vmax=120),aspect='auto')
ax.set_xticks([0,1,2],['Primary internal Cpp','Secondary internal Css','Cross-winding Cps'])
ax.set_yticks(np.arange(len(vals)),[scenes[g['scenario']]+' | '+methods[g['method']] for g in summary],fontsize=7)
for r in range(len(vals)):
    for c in range(3):ax.text(c,r,f'{vals[r,c]:.1f}%',ha='center',va='center',color='white' if vals[r,c]>30 else 'black',fontsize=8)
for r in [3.5,7.5]:ax.axhline(r,color='white',lw=2)
fig.colorbar(im,ax=ax,label='Absolute parameter error, 95th percentile (%)',fraction=.04,pad=.03)
save(fig,'fig2_parameter_errors')

with (ROOT/'results/trials.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
rr=[r for r in rows if r['scenario']=='natural_skew' and r['method']=='edge_time_all']
assert len(rr)==60
fig,ax=plt.subplots(1,3,figsize=(9,3))
for a,key in zip(ax,['Cpp','Css','Cps']):
    x=np.array([float(r[key+'_true_pF']) for r in rr]);y=np.array([float(r[key+'_estimated_pF']) for r in rr])
    lo=min(x.min(),y.min())*.9;hi=max(x.max(),y.max())*1.05
    a.scatter(x,y,s=12,color=BLUE,alpha=.6)
    a.plot([lo,hi],[lo,hi],color=GRAY,ls='--',lw=.8)
    a.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='True '+key+' (pF)',ylabel='Estimated (pF)')
    a.grid(alpha=.15)
fig.tight_layout();save(fig,'fig3_true_vs_estimated')

et=z['event_offsets'];ev=z['event_voltage'][0,0]-z['event_voltage'][1,0]
ei=z['event_current'][2,0];freq=np.fft.rfftfreq(len(et),dt)
mag=abs(np.fft.rfft(ev*np.hanning(len(ev))))/len(ev)
freqs=np.geomspace(8e6,64e6,24);cwt=np.empty((len(freqs),len(et)))
for j,f in enumerate(freqs):
    sigma=6/(2*np.pi*f);delta=et[None,:]-et[:,None]
    wave=np.exp(-.5*(delta/sigma)**2)*(np.exp(-2j*np.pi*f*delta)-np.exp(-18))
    wave/=np.linalg.norm(wave,axis=1)[:,None]
    val=abs(wave@ei)*1e6
    val[(et-et[0]<3*sigma)|(et[-1]-et<3*sigma)]=np.nan
    cwt[j]=val
fig,ax=plt.subplots(1,2,figsize=(9,3.5))
ax[0].semilogy(freq/1e6,np.maximum(mag,1e-12),color=BLUE)
ax[0].set(xlim=(0,80),xlabel='Frequency (MHz)',ylabel='Windowed edge voltage FFT (V)')
ax[0].grid(alpha=.15)
im=ax[1].pcolormesh(et*1e9,freqs/1e6,cwt,shading='auto',cmap='viridis')
ax[1].set(xlabel='Time from primary edge (ns)',ylabel='Morlet frequency (MHz)')
fig.colorbar(im,ax=ax[1],label='Net-current coefficient magnitude (µA)')
fig.tight_layout();save(fig,'fig4_edge_fft_cwt')
