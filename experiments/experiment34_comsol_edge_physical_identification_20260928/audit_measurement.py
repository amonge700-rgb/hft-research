"""One declared deterministic case for error-source and bandwidth diagnostics."""
import csv,json
import numpy as np
import run as e
from run_projection import fit_projected

d=e.load_device('g01_gps1_gt0p15_zo0p625')
v=e.sensor(e.voltage()); z=np.log([1.1,.9,1.15,1.05,1.02]);y=e.response(d,z,v)
rng=np.random.default_rng(12)
nv=rng.normal(0,.0002/8,v.shape);ni=rng.normal(0,e.NOISE[:,None],y.shape)
gv=rng.normal(0,.001,(4,1));gi=rng.normal(0,.001,(4,1))
rows=[]
for name,vv,yy in [('noiseless',v,y),('current_noise',v,y+ni),('voltage_noise',v+nv,y),('gain_only',v*(1+gv),y*(1+gi)),('all',v*(1+gv)+nv,y*(1+gi)+ni)]:
    est=e.fit(d,vv,yy,'edge_time_all')[0]
    row=dict(case=name)
    for k,key in enumerate(['Cpp','Css','Cps']):row[key+'_signed_error_pct']=float((np.exp(est[k]-z[k])-1)*100)
    rows.append(row)
proj=fit_projected(d,v*(1+gv)+nv,y*(1+gi)+ni)[0]
rows.append(dict(case='all_magnetic_projection',**{key+'_signed_error_pct':float((np.exp(proj[k]-z[k])-1)*100) for k,key in enumerate(['Cpp','Css','Cps'])}))
with (e.OUT/'measurement_audit.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)

# High-band truncation audit: same model and 40 ns waveform, extend 80 -> 180 MHz.
e.KEEP=e.F<=180e6;e.FK=e.F[e.KEEP][1:]
vwide=e.sensor(e.voltage());ywide=e.response(d,z,vwide)
relative=float(np.linalg.norm(ywide-y)/np.linalg.norm(ywide))
delta={}
for k,key in enumerate(['Cpp','Css','Cps']):
    zz=z.copy();zz[k]+=np.log(1.1)
    delta[key]=np.max(abs(e.response(d,zz,vwide)-ywide),axis=1).tolist()
report=dict(case='g01, [1.1,.9,1.15,1.05,1.02], deterministic audit seed 12',
            current_rms_A=np.sqrt(np.mean(y*y,axis=1)).tolist(),bandlimit_80_vs_180_relative_error=relative,
            peak_current_change_for_10pct_C_increase_A=delta,
            modal_channel_order=['primary differential','secondary differential','primary net','secondary net'],
            magnetic_projection_status='one-case post-baseline diagnostic; no acceptance or full-dataset validation')
(e.OUT/'measurement_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2));print(rows)
