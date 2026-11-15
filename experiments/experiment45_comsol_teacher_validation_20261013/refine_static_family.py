import json,time,hashlib
import numpy as np
import mph
from jpype import JInt
from inspect_model import ROOT,OUT
from verify_teachers import g,skin_mesh,set_excitation,difference

labels=['open_baseline']+[kind+'_'+sign for kind in ['P2_z','S2_r','reference_gap'] for sign in ['minus','plus']]
client=mph.start(cores=4,version='6.4'); records=[]; matrices_c=[]; matrices_l=[]
for label in labels:
    model=client.load(ROOT/'models'/(label+'_fine.mph')); comp=model.java.component('comp1')
    binding=json.loads((OUT/(label+'_fine')/'binding.json').read_text())
    for tag in g.LABELS:
        op=comp.cpl().create('flux_'+tag,'Integration');op.selection().geom('geom1',JInt(2));op.selection().named('geom1_'+tag+'_dom')
    mesh=comp.mesh('mesh1'); skin_mesh(model,binding,5)
    triangles=next(mesh.feature(str(x)) for x in mesh.feature().tags() if str(mesh.feature(str(x)).getType())=='FreeTri')
    dc=g.dataset(model,'dset1');dl=g.dataset(model,'dset3'); values={}
    model.java.study('stdC2').feature('step1').set('activate',['es','on','inductioncurrents','off'])
    model.java.study('stdLMstat').feature('step1').set('activate',['es','off','inductioncurrents','on'])
    for spacing in (5.,2.5):
        tic=time.perf_counter()
        if spacing==2.5:
            size=triangles.feature('skin45');size.set('hmax','2.5[um]');size.set('hmin','.25[um]');mesh.run()
        c=np.zeros((8,8));l=np.zeros((8,8))
        for k in range(8):
            set_excitation(model,'V',np.eye(8)[k]);model.java.study('stdC2').run()
            for i in range(8):c[i,k]=g.scalar(model,f'es.Q0_{i+1}',dc)
        print('Dense C',label,spacing,flush=True)
        # Uniform-current magnetostatic reciprocity: flux linkage per unit I is
        # integral(2*pi*r*Aphi dA)/cross_section_area. Check against field energy.
        for k in range(8):
            set_excitation(model,'I',np.eye(8)[k]);model.java.study('stdLMstat').run()
            for i,tag in enumerate(g.LABELS):
                area=g.scalar(model,'flux_'+tag+'(1)',dl);assert abs(area/5e-7-1)<1e-6
                l[i,k]=g.scalar(model,'flux_'+tag+'(2*pi*r*Aphi)',dl)/area
            energy=g.scalar(model,'mf.intWm',dl); assert abs(l[k,k]/(2*energy)-1)<1e-6
        assert np.linalg.norm(l-l.T)/np.linalg.norm(l)<1e-6
        checks=[];rng=np.random.default_rng(4503)
        for _ in range(2):
            v=rng.uniform(-1,1,8);ii=rng.uniform(-1,1,8)
            set_excitation(model,'V',v);model.java.study('stdC2').run();we=g.scalar(model,'es.intWe',dc)
            set_excitation(model,'I',ii);model.java.study('stdLMstat').run();wm=g.scalar(model,'mf.intWm',dl)
            ce=abs(.5*v@c@v/we-1);le=abs(.5*ii@l@ii/wm-1); assert ce<1e-6 and le<1e-6
            checks.append(dict(C_energy_relative=ce,L_flux_energy_relative=le))
        assert np.linalg.eigvalsh(c).min()>0 and np.linalg.eigvalsh((l+l.T)/2).min()>0
        name=label+'_dense'+str(spacing).replace('.','p');folder=OUT/name;folder.mkdir(exist_ok=True)
        g.write_matrix(folder/'C.csv',c);g.write_matrix(folder/'L.csv',l)
        record=dict(label=name,elements=int(mesh.getNumElem()),checks=checks,seconds=time.perf_counter()-tic,
            current_model='uniform imposed turn current',dielectric=3.5,core_mu_relative=2000,binding=binding)
        (folder/'metadata.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        model.save(ROOT/'models'/(name+'.mph'));values[spacing]=(c,l,record)
        print('Dense static',label,spacing,record['seconds'],flush=True)
    comparison=dict(label=label,C=difference(values[5.][0],values[2.5][0]),L=difference(values[5.][1],values[2.5][1]))
    assert comparison['C']['pass_important'] and comparison['L']['pass_important'],comparison
    records.append(comparison);matrices_c.append(values[2.5][0]);matrices_l.append(values[2.5][1]);client.remove(model)
    complete = len(records) == len(labels)
    (OUT/'dense_static_summary.json').write_text(json.dumps(dict(records=records,
        accepted=complete,complete=complete,teacher_count=len(records),
        expected_teacher_count=len(labels),passing_prefix=True),indent=2),encoding='utf-8')
    np.savez(OUT/'verified_dense_static_teachers.npz',labels=np.array(labels[:len(records)]),C=np.array(matrices_c),L=np.array(matrices_l))
    print('DENSE TEACHER ACCEPTED',label,comparison,flush=True)
print('DENSE FAMILY COMPLETE',flush=True)
