import json,time
import numpy as np
import mph
from inspect_model import ROOT,OUT

client=mph.start(cores=4,version='6.4');model=client.load(ROOT/'models/rlc_verified_current_anchor.mph')
comp=model.java.component('comp1');geom=comp.geom('geom1')
geom.feature('air').set('size',['.56','.4']);geom.feature('air').set('pos',['0','-.2']);geom.run()
assert [int(x) for x in comp.selection('geom1_core_dom').entities()]==[2]
assert [int(x) for x in comp.selection('geom1_P1_dom').entities()]==[3]
model.parameter('r_air','560[mm]');model.parameter('h_air','400[mm]');comp.mesh('mesh1').run()
step=model.java.study('std45').feature('freq');step.set('plist','10000000');tic=time.perf_counter();model.java.study('std45').run()
ds=next(x for x in model/'datasets' if x.type()=='Solution' and x.properties().get('solution') not in ('sol1','sol2','sol3'))
base=json.loads((OUT/'rlc_verified_currents.json').read_text())[-1];values={}
for expr in base['values']:
    x=complex(np.asarray(model.evaluate(expr,dataset=ds)).squeeze());values[expr]=[x.real,x.imag]
old=np.array([complex(*base['values'][k]) for k in ('mef.ICoil_1','mef.ICoil_2')]);new=np.array([complex(*values[k]) for k in ('mef.ICoil_1','mef.ICoil_2')])
phi_keys=['mean'+s+str(i)+'(V)' for s in ('P','S') for i in range(1,5)]
oldphi=np.array([complex(*base['values'][k]) for k in phi_keys]);newphi=np.array([complex(*values[k]) for k in phi_keys])
result=dict(frequency_Hz=10000000,domain_scale=16,current_relative_change=float(np.linalg.norm(new-old)/np.linalg.norm(new)),
            potential_relative_change=float(np.linalg.norm(newphi-oldphi)/np.linalg.norm(newphi)),values=values,seconds=time.perf_counter()-tic)
(OUT/'frequency_domain_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
model.save(ROOT/'models/rlc_frequency_domain16.mph');print(json.dumps(result),flush=True)
