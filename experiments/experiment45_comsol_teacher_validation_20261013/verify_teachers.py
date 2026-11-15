from pathlib import Path
import importlib.util, json, csv, time, hashlib, argparse
import numpy as np
import mph
from jpype import JInt,JBoolean
from inspect_model import ROOT,SOURCE,OUT

BASE=ROOT.parent
spec=importlib.util.spec_from_file_location('teacher21',BASE/'experiment21_comsol_gnn_minimal_20260916/generate_comsol_teachers.py')
g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
MODELS=ROOT/'models'; MODELS.mkdir(exist_ok=True)

def box(comp,tag,bounds,dim=1):
    if tag not in [str(x) for x in comp.selection().tags()]: comp.selection().create(tag,'Box')
    s=comp.selection(tag); s.set('entitydim',JInt(dim)); s.set('condition','inside')
    for key,value in zip(('xmin','xmax','ymin','ymax'),bounds): s.set(key,f'{value:.15g}')
    return [int(x) for x in s.entities()]

def geometry(model,gps=1.5,gturn=.25,zoff=0,domain_scale=1,perturb=None,outer_ground=True):
    comp=model.java.component('comp1'); geom=comp.geom('geom1')
    pos=g.rectangle_positions(gps,gturn,zoff); pos=list(pos[0]+pos[1])
    if perturb:
        kind,amount=perturb
        if kind=='P2_z': pos[1]=(pos[1][0],pos[1][1]+amount)
        elif kind=='S2_r': pos[5]=(pos[5][0]+amount,pos[5][1])
        elif kind=='reference_gap': pos=[(r+amount,z) for r,z in pos]
        else: raise ValueError(kind)
    for tag,(rad,z) in zip(g.LABELS,pos):
        geom.feature(tag).set('pos',[f'{rad/1000:.15g}',f'{z/1000:.15g}'])
        geom.feature(tag).set('selresult','on')
    geom.feature('core').set('selresult','on')
    rad=.035*domain_scale; height=.025*domain_scale
    geom.feature('air').set('size',[str(rad),str(height)])
    geom.feature('air').set('pos',['0',str(-height/2)]); geom.run()
    bindings=[]; eps=1e-6
    for k,(tag,(r,z)) in enumerate(zip(g.LABELS,pos),1):
        domains=[int(x) for x in comp.selection(f'geom1_{tag}_dom').entities()]
        assert len(domains)==1,(tag,domains)
        bnd=box(comp,'bnd_'+tag,[(r/1000)-eps,(r+.5)/1000+eps,z/1000-eps,(z+1)/1000+eps])
        assert len(bnd)==4,(tag,bnd)
        comp.physics('es').feature(f'term{k}').selection().named('bnd_'+tag)
        comp.physics('inductioncurrents').feature(f'coil_{k}').selection().named(f'geom1_{tag}_dom')
        bindings.append(dict(turn=tag,domains=domains,boundaries=bnd,position_mm=[r,z]))
    assert len({x for row in bindings for x in row['boundaries']})==32
    comp.physics('inductioncurrents').feature('ampereslaw_1').selection().named('geom1_core_dom')
    core=box(comp,'physical_core_bnd',[-eps,.01+eps,-.008-eps,.008+eps])
    far=box(comp,'outer_right',[rad-eps,rad+eps,-height/2-eps,height/2+eps])
    top=box(comp,'outer_top',[-eps,rad+eps,height/2-eps,height/2+eps])
    bottom=box(comp,'outer_bottom',[-eps,rad+eps,-height/2-eps,-height/2+eps])
    assert len(far)==len(top)==len(bottom)==1,(far,top,bottom,rad,height)
    # Explicit physical core/shield ground; historical outer-right ground is
    # retained only in the legacy-domain audit, never hidden as free-space infinity.
    ground=sorted(set(core+(far if outer_ground else [])))
    comp.physics('es').feature('ground_1').selection().set(ground)
    # COMSOL owns this default external-boundary selection; verify, do not edit it.
    magnetic_outer=[int(x) for x in comp.physics('inductioncurrents').feature('mi1').selection().entities()]
    assert set(magnetic_outer)==set(far+top+bottom),(magnetic_outer,far+top+bottom)
    return dict(bindings=bindings,ground_boundaries=ground,outer_right=far,
                domain_scale=domain_scale,outer_ground=outer_ground,uniform_dielectric_epsilon=3.5)

def set_excitation(model,prefix,vec):
    for k,value in enumerate(vec,1): model.parameter(f'{prefix}{k}',f'{value:.15g}'+('[V]' if prefix=='V' else '[A]'))

def skin_mesh(model,bindings,micrometres):
    mesh=model.java.component('comp1').mesh('mesh1')
    triangles=next(mesh.feature(str(x)) for x in mesh.feature().tags() if str(mesh.feature(str(x)).getType())=='FreeTri')
    size=triangles.create('skin45','Size'); size.selection().geom('geom1',JInt(1))
    size.selection().set([x for row in bindings['bindings'] for x in row['boundaries']])
    size.set('custom','on'); size.set('hmaxactive',JBoolean(True)); size.set('hminactive',JBoolean(True))
    size.set('hgradactive',JBoolean(True)); size.set('hmax',f'{micrometres}[um]')
    size.set('hmin',f'{micrometres/10}[um]'); size.set('hgrad','1.2'); mesh.run()
    return int(mesh.getNumElem())

def extract(model,label,folder,energy_check=True):
    tic=time.perf_counter(); dc=g.dataset(model,'dset1'); dl=g.dataset(model,'dset3')
    c=np.zeros((8,8)); energies=[]
    for k in range(8):
        vec=np.eye(8)[k]; set_excitation(model,'V',vec); model.java.study('stdC2').run()
        for i in range(8): c[i,k]=g.scalar(model,f'es.Q0_{i+1}',dc)
        if (k+1)%4==0: print(label,'C',k+1,'/8',flush=True)
    for case in range(36):
        if case<8: vec=np.eye(8)[case]
        else:
            pairs=[(i,j) for i in range(8) for j in range(i+1,8)]; vec=np.zeros(8); vec[list(pairs[case-8])]=1
        set_excitation(model,'I',vec); model.java.study('stdLMstat').run()
        energies.append(g.scalar(model,'mf.intWm',dl))
        if (case+1)%12==0: print(label,'L',case+1,'/36',flush=True)
    l=g.assemble(energies); audit=g.validate(c,l)
    assert np.isfinite(c).all() and np.isfinite(l).all()
    assert audit['C_symmetry']<1e-6 and audit['C_min_eigenvalue_F']>0 and audit['L_min_eigenvalue_H']>0
    assert audit['C_offdiag_max_F']<1e-20
    rng=np.random.default_rng(4501); checks=[]
    if energy_check:
        for index in range(2):
            vv=rng.uniform(-1,1,8); ii=rng.uniform(-1,1,8)
            set_excitation(model,'V',vv); model.java.study('stdC2').run(); wc=g.scalar(model,'es.intWe',dc)
            set_excitation(model,'I',ii); model.java.study('stdLMstat').run(); wl=g.scalar(model,'mf.intWm',dl)
            ce=abs(.5*vv@c@vv-wc)/max(abs(wc),1e-30); le=abs(.5*ii@l@ii-wl)/max(abs(wl),1e-30)
            assert ce<1e-6 and le<1e-6,(ce,le)
            checks.append(dict(index=index,C_energy_error=float(ce),L_energy_error=float(le)))
    folder.mkdir(exist_ok=True,parents=True); g.write_matrix(folder/'C.csv',c); g.write_matrix(folder/'L.csv',l)
    record=dict(label=label,checks=audit,mixed_energy_checks=checks,seconds=time.perf_counter()-tic,
        elements=int(model.java.component('comp1').mesh('mesh1').getNumElem()),L_eigenvalues=np.linalg.eigvalsh(l).tolist())
    (folder/'metadata.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return c,l,record

def difference(a,b):
    scale=np.maximum(np.maximum(abs(a),abs(b)),1e-30); rel=abs(a-b)/scale
    off=abs(b.copy()); np.fill_diagonal(off,0); mask=off>=.01*off.max()
    return dict(relative_frobenius=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
        maximum_diagonal=float(np.diag(rel).max()),maximum_important_mutual=float(rel[mask].max()),
        maximum_all_entries=float(rel.max()),weakest_eigen_relative=float(abs(np.linalg.eigvalsh(a)[0]/np.linalg.eigvalsh(b)[0]-1)),
        pass_important=bool(np.diag(rel).max()<.01 and rel[mask].max()<.01))

def solve_case(client,label,geo,hauto,outer_ground=True,perturb=None):
    model=client.load(SOURCE)
    binding=geometry(model,*geo[:3],domain_scale=geo[3],outer_ground=outer_ground,perturb=perturb)
    mesh=model.java.component('comp1').mesh('mesh1'); mesh.feature('size').set('hauto',str(hauto)); mesh.run()
    print('START',label,'elements',mesh.getNumElem(),flush=True)
    folder=OUT/label; folder.mkdir(exist_ok=True)
    (folder/'binding.json').write_text(json.dumps(binding,indent=2),encoding='utf-8')
    c,l,record=extract(model,label,folder)
    model.save(MODELS/(label+'.mph')); client.remove(model)
    return c,l,record

def legacy_audit():
    tic=time.perf_counter(); client=mph.start(cores=8,version='6.4'); rows=[]; comparisons=[]
    configurations={'baseline':(1.5,.25,0,1),'g00':(1,.15,0,1),'g11':(2,.25,.625,1)}
    mats={}
    for name,geo in configurations.items():
        for level,hauto in [('medium',3),('fine',1)]:
            label=name+'_'+level; c,l,record=solve_case(client,label,geo,hauto); mats[label]=(c,l); rows.append(record)
        comparisons.append(dict(case=name,kind='mesh',C=difference(mats[name+'_medium'][0],mats[name+'_fine'][0]),
            L=difference(mats[name+'_medium'][1],mats[name+'_fine'][1])))
        (OUT/'legacy_summary.json').write_text(json.dumps(dict(rows=rows,comparisons=comparisons,seconds=time.perf_counter()-tic),indent=2),encoding='utf-8')
    for scale in (2,4):
        name=f'baseline_domain{scale}'; c,l,record=solve_case(client,name,(1.5,.25,0,scale),1); mats[name]=(c,l); rows.append(record)
        previous='baseline_fine' if scale==2 else 'baseline_domain2'
        comparisons.append(dict(case=name,kind='domain',C=difference(mats[previous][0],c),L=difference(mats[previous][1],l)))
        (OUT/'legacy_summary.json').write_text(json.dumps(dict(rows=rows,comparisons=comparisons,seconds=time.perf_counter()-tic),indent=2),encoding='utf-8')
    print('LEGACY AUDIT COMPLETE',json.dumps(comparisons),flush=True)

def extend_domain():
    client=mph.start(cores=8,version='6.4'); summary=json.loads((OUT/'legacy_summary.json').read_text())
    previous=(np.loadtxt(OUT/'baseline_domain4/C.csv',delimiter=',',skiprows=1,usecols=range(1,9)),
              np.loadtxt(OUT/'baseline_domain4/L.csv',delimiter=',',skiprows=1,usecols=range(1,9)))
    for scale in (8,16):
        label=f'baseline_domain{scale}'; c,l,row=solve_case(client,label,(1.5,.25,0,scale),1)
        comparison=dict(case=label,kind='domain',C=difference(previous[0],c),L=difference(previous[1],l))
        summary['rows'].append(row); summary['comparisons'].append(comparison)
        (OUT/'legacy_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print('DOMAIN',scale,json.dumps(comparison),flush=True); previous=(c,l)
        if comparison['C']['pass_important'] and comparison['L']['pass_important']:
            print('DOMAIN GATE PASS',scale,flush=True); break

def new_teachers():
    tic=time.perf_counter(); client=mph.start(cores=8,version='6.4'); records=[]; comparisons=[]
    matrices={}
    for label,level,scale in [('open_baseline_medium',3,8),('open_baseline_fine',1,8),('open_baseline_domain16',1,16)]:
        c,l,row=solve_case(client,label,(1.5,.25,0,scale),level,outer_ground=False)
        matrices[label]=(c,l); records.append(row)
    for previous,current,kind in [('open_baseline_medium','open_baseline_fine','mesh'),('open_baseline_fine','open_baseline_domain16','domain')]:
        check=dict(case='open_baseline',kind=kind,C=difference(matrices[previous][0],matrices[current][0]),L=difference(matrices[previous][1],matrices[current][1]))
        comparisons.append(check)
    summary=dict(records=records,comparisons=comparisons,accepted=False)
    (OUT/'new_teacher_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if not all(x[k]['pass_important'] for x in comparisons for k in ('C','L')):
        print('NEW BASELINE GATE FAIL',json.dumps(comparisons),flush=True); return
    for kind,amount in [('P2_z',.05),('S2_r',.1),('reference_gap',.1)]:
        for sign in (-1,1):
            name=kind+('_minus' if sign<0 else '_plus'); result={}
            for level,hauto in [('medium',3),('fine',1)]:
                label=name+'_'+level; c,l,row=solve_case(client,label,(1.5,.25,0,8),hauto,outer_ground=False,perturb=(kind,sign*amount))
                result[level]=(c,l); records.append(row)
            check=dict(case=name,kind='mesh',C=difference(result['medium'][0],result['fine'][0]),L=difference(result['medium'][1],result['fine'][1]))
            comparisons.append(check)
            summary=dict(records=records,comparisons=comparisons,accepted=all(x[k]['pass_important'] for x in comparisons for k in ('C','L')),seconds=time.perf_counter()-tic)
            (OUT/'new_teacher_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            print('NEW TEACHER',name,json.dumps(check),flush=True)
    print('NEW TEACHERS COMPLETE',summary['accepted'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['legacy','domain','teachers']); args=p.parse_args()
    {'legacy':legacy_audit,'domain':extend_domain,'teachers':new_teachers}[args.stage]()
