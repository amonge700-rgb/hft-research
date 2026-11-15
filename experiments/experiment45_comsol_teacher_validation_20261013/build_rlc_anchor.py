from pathlib import Path
import json, time, argparse
import numpy as np
import mph
from jpype import JInt
from inspect_model import SOURCE,OUT,ROOT
from verify_teachers import geometry,skin_mesh

def material(feature,mur,epsilon,sigma):
    props=[str(x) for x in feature.properties()]
    for name,value in [('mur',mur),('epsilonr',epsilon),('sigma',sigma)]:
        if name in props:
            if name+'_mat' in props: feature.set(name+'_mat','userdef')
            feature.set(name,[value])

def main():
    p=argparse.ArgumentParser();p.add_argument('--solve',action='store_true'); p.add_argument('--mesh-um',type=float); args=p.parse_args()
    client=mph.start(cores=4,version='6.4'); model=client.load(SOURCE)
    bindings=geometry(model,domain_scale=8,outer_ground=False); comp=model.java.component('comp1')
    comp.physics().remove('es'); comp.physics().remove('inductioncurrents')
    comp.physics().create('mef','ElectricInductionCurrents','geom1'); mef=comp.physics('mef')
    # Free Space has fixed vacuum coefficients; an explicit AV material region
    # is required to match the electrostatic teacher's dielectric bath.
    medium=mef.create('medium45','ElectromagneticModelSolid',JInt(2)); medium.selection().set([1])
    medium.set('ConstitutiveRelationBH','RelativePermeability'); material(medium,'1','epsr_ins','0[S/m]')
    core=mef.create('core45','ElectromagneticModelSolid',JInt(2)); core.selection().named('geom1_core_dom')
    core.set('ConstitutiveRelationBH','RelativePermeability'); material(core,'mur_core','epsr_ins','0[S/m]')
    turns=mef.create('turns45','AmperesLaw',JInt(2)); turns.selection().set([b['domains'][0] for b in bindings['bindings']])
    material(turns,'1','epsr_ins','sigma_cu')
    for group,start in [(1,0),(2,4)]:
        feature=mef.create(f'rlc{group}','RLCCoilGroup',JInt(2))
        dom=[b['domains'][0] for b in bindings['bindings'][start:start+4]]
        feature.selection().set(dom); feature.set('DomainSpec','manual'); feature.set('DomainsList',','.join(map(str,dom)))
        feature.set('CoilName',str(group)); feature.set('CoilExcitation','Voltage')
        feature.set('V0','0[V]'); feature.set('VCoil','VP' if group==1 else 'VS')
    axis={int(x) for x in mef.feature('axi1').selection().entities()}
    core_boundaries=[int(x) for x in comp.selection('physical_core_bnd').entities() if int(x) not in axis]
    # A pointwise Dirichlet constraint avoids applying any magnetic insulation
    # to the physical reference surface; documented COMSOL common() Constraint.
    ground=comp.common().create('core_ground45','Constraint')
    ground.selection().geom('geom1',JInt(1)); ground.selection().set(core_boundaries)
    ground.set('constraint','V'); ground.set('constraintType','pointwise')
    outside=mef.feature('mi1').create('openphi45','ElectricInsulation',JInt(1))
    outside.selection().set([int(x) for x in mef.feature('mi1').selection().entities()])
    for b in bindings['bindings']:
        op=comp.cpl().create('mean'+b['turn'],'Average'); op.selection().geom('geom1',JInt(1)); op.selection().named('bnd_'+b['turn'])
        op=comp.cpl().create('plane'+b['turn'],'Integration'); op.selection().geom('geom1',JInt(2)); op.selection().named('geom1_'+b['turn']+'_dom')
    model.parameter('VP','1[V]'); model.parameter('VS','0[V]')
    study=model.java.study().create('std45'); step=study.create('freq','Frequency')
    step.set('plist','100000'); step.set('punit','Hz'); step.set('activate',['mef','on'])
    comp.mesh('mesh1').feature('size').set('hauto','1'); comp.mesh('mesh1').run()
    suffix='' if args.mesh_um is None else '_mesh'+str(args.mesh_um).replace('.','p')
    if args.mesh_um is not None: skin_mesh(model,bindings,args.mesh_um)
    (ROOT/'models').mkdir(exist_ok=True); model.save(ROOT/('models/rlc_field_anchor_setup'+suffix+'.mph'))
    print('RLC anchor built',comp.mesh('mesh1').getNumElem(),flush=True)
    if not args.solve: return
    records=[]
    for frequency in (100000,1000000,10000000):
        step.set('plist',str(frequency)); tic=time.perf_counter(); study.run()
        dataset=next(x for x in model/'datasets' if x.type()=='Solution' and x.properties().get('solution') not in ('sol1','sol2','sol3'))
        values={}
        expressions=['mef.VCoil_1','mef.VCoil_2','mef.ICoil_1','mef.ICoil_2']
        expressions+=['mean'+b['turn']+'(V)' for b in bindings['bindings']]
        expressions+=['plane'+b['turn']+'(mef.Jphi)' for b in bindings['bindings']]
        for expr in expressions:
            try:
                a=np.asarray(model.evaluate(expr,dataset=dataset)).squeeze(); values[expr]=[float(np.real(a)),float(np.imag(a))]
            except Exception as exc: values[expr]={'error':str(exc)}
        records.append(dict(frequency=frequency,values=values,seconds=time.perf_counter()-tic,dataset=dataset.tag()))
        (OUT/('rlc_anchor'+suffix+'.json')).write_text(json.dumps(records,indent=2),encoding='utf-8')
        print('RLC frequency',frequency,values,flush=True)
    model.save(ROOT/('models/rlc_field_anchor_solved'+suffix+'.mph'))

if __name__=='__main__': main()
