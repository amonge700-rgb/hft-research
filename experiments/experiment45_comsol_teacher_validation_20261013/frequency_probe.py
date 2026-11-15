import json
import numpy as np
import mph
from inspect_model import SOURCE,OUT
from verify_teachers import geometry,set_excitation,g

client=mph.start(cores=4,version='6.4'); model=client.load(SOURCE)
geometry(model,domain_scale=4,outer_ground=False)
model.java.component('comp1').mesh('mesh1').run()
comp=model.java.component('comp1'); coil=comp.physics('inductioncurrents').feature('coil_1')
op=comp.cpl().create('plane45','Integration'); op.selection().geom('geom1',2); op.selection().named('geom1_P1_dom')
allowed=[str(x) for x in coil.getAllowedPropertyValues('ConductorModel')]
physics=model/'physics'
for node in physics.children():
    if node.tag()!='inductioncurrents': continue
    for feature in node.children():
        props=feature.properties()
        for key in ('epsilonr_mat','sigma_mat','mur_mat'):
            if key in props: feature.java.set(key,'userdef')
        if 'epsilonr' in props: feature.java.set('epsilonr',['epsr_ins'])
study=model.java.study('stdLM').feature('step1')
study.set('plist','100000'); study.set('punit','Hz')
study.set('activate',['es','off','inductioncurrents','on'])
set_excitation(model,'I',np.eye(8)[0]); model.java.study('stdLMstat').run()
stationary=g.scalar(model,'mf.intWm',g.dataset(model,'dset3'))
plane={}
for expr in ['plane45(mf.Jphi)','plane45(mf.Jephi)','mf.LCoil_1','mf.ICoil_1']:
    try: plane[expr]=g.scalar(model,expr,g.dataset(model,'dset3'))
    except Exception as exc: plane[expr]={'error':str(exc)}
model.java.study('stdLM').run()
data=g.dataset(model,'dset2'); vals={}
for expr in ['mf.VCoil_1','mf.ICoil_1','mf.LCoil_1','mf.RCoil_1','mf.intWm','plane45(mf.Jphi)','plane45(mf.Jephi)']:
    try:
        v=np.asarray(model.evaluate(expr,dataset=data)).squeeze(); vals[expr]=[float(np.real(v)),float(np.imag(v))]
    except Exception as exc: vals[expr]={'error':str(exc)}
result=dict(allowed_conductor_models=allowed,frequency_Hz=100000,values=vals,stationary_L11=2*stationary,stationary_plane=plane)
(OUT/'frequency_probe.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result),flush=True)
