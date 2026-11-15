import json,time
import numpy as np
import mph
from jpype import JInt
from inspect_model import ROOT,OUT

client=mph.start(cores=4,version='6.4'); model=client.load(ROOT/'models/rlc_field_anchor_solved_mesh2p5.mph')
comp=model.java.component('comp1')
tags=[f'{s}{i}' for s in ('P','S') for i in range(1,5)]
for tag in tags:
    op=comp.cpl().create('plane'+tag,'Integration'); op.selection().geom('geom1',JInt(2)); op.selection().named('geom1_'+tag+'_dom')
op=comp.cpl().create('meanCore45','Average'); op.selection().geom('geom1',JInt(1)); op.selection().named('physical_core_bnd')
step=model.java.study('std45').feature('freq'); records=[]
for frequency in (100000,1000000,10000000):
    tic=time.perf_counter(); step.set('plist',str(frequency)); model.java.study('std45').run()
    ds=next(x for x in model/'datasets' if x.type()=='Solution' and x.properties().get('solution') not in ('sol1','sol2','sol3'))
    expressions=['mef.VCoil_1','mef.VCoil_2','mef.ICoil_1','mef.ICoil_2','meanCore45(V)']
    expressions+=['mean'+tag+'(V)' for tag in tags]+['plane'+tag+'(mef.Jphi)' for tag in tags]
    vals={}
    for expr in expressions:
        x=complex(np.asarray(model.evaluate(expr,dataset=ds)).squeeze()); vals[expr]=[x.real,x.imag]
    assert abs(complex(*vals['meanCore45(V)']))<1e-9
    records.append(dict(frequency=frequency,values=vals,seconds=time.perf_counter()-tic,mesh_elements=int(comp.mesh('mesh1').getNumElem())))
    (OUT/'rlc_verified_currents.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Verified full current vector',frequency,flush=True)
model.save(ROOT/'models/rlc_verified_current_anchor.mph')
