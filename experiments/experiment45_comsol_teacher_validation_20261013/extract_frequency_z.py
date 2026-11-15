import time, json
import numpy as np
import mph
from inspect_model import SOURCE,OUT,ROOT
from verify_teachers import geometry,set_excitation,skin_mesh,g

client=mph.start(cores=4,version='6.4'); model=client.load(SOURCE)
bindings=geometry(model,domain_scale=8,outer_ground=False); comp=model.java.component('comp1')
medium=comp.physics('inductioncurrents').create('medium45','AmperesLaw',2)
medium.selection().set([1])
for name,value in [('mur','1'),('epsilonr','epsr_ins'),('sigma','0[S/m]')]:
    medium.set(name+'_mat','userdef'); medium.set(name,[value])
for node in (model/'physics').children():
    if node.tag()!='inductioncurrents': continue
    for feature in node.children():
        props=feature.properties()
        if feature.tag().startswith('coil_'): feature.java.set('ConductorModel','Single')
        for key in ('epsilonr_mat','sigma_mat','mur_mat'):
            if key in props: feature.java.set(key,'userdef')
        if 'epsilonr' in props: feature.java.set('epsilonr',['epsr_ins'])
        if feature.tag().startswith('coil_'): feature.java.set('sigma',['sigma_cu'])
skin_mesh(model,bindings,2.5)
step=model.java.study('stdLM').feature('step1'); step.set('punit','Hz'); step.set('activate',['es','off','inductioncurrents','on'])
frequencies=np.array([100000,1000000,10000000]); matrices=[]; rows=[]
for frequency in frequencies:
    step.set('plist',str(int(frequency))); z=np.zeros((8,8),complex); tic=time.perf_counter()
    for case in range(8):
        set_excitation(model,'I',np.eye(8)[case]); model.java.study('stdLM').run(); ds=g.dataset(model,'dset2')
        for k in range(8): z[k,case]=complex(np.asarray(model.evaluate(f'mf.VCoil_{k+1}',dataset=ds)).squeeze())
        print('frequency Z',frequency,'column',case+1,flush=True)
    symmetry=float(np.linalg.norm(z-z.T)/np.linalg.norm(z)); real=(z+z.conj().T)/2
    minimum=float(np.linalg.eigvalsh(real).min()); assert symmetry<1e-4 and minimum>0
    matrices.append(z); rows.append(dict(frequency_Hz=int(frequency),reciprocity_error=symmetry,minimum_real_eigenvalue_ohm=minimum,
        R11_ohm=float(z[0,0].real),L11_effective_H=float(z[0,0].imag/(2*np.pi*frequency)),seconds=time.perf_counter()-tic))
    np.savez(OUT/'single_conductor_Z.npz',frequencies=frequencies[:len(matrices)],Z=np.array(matrices))
    (OUT/'frequency_z_summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
model.save(ROOT/'models/single_conductor_frequency_anchor.mph')
print('FREQUENCY Z COMPLETE',json.dumps(rows),flush=True)
