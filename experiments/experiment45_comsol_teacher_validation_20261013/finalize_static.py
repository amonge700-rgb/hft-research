import json,hashlib,time
import numpy as np
import mph
from jpype import JInt
from inspect_model import ROOT,OUT,SOURCE
from verify_teachers import g

labels=['open_baseline_fine']+[kind+'_'+sign+'_fine' for kind in ['P2_z','S2_r','reference_gap'] for sign in ['minus','plus']]
client=mph.start(cores=2,version='6.4'); records=[]; cap=[]; induct=[]
for label in labels:
    folder=OUT/label; binding=json.loads((folder/'binding.json').read_text()); model=client.load(ROOT/'models'/(label+'.mph'))
    comp=model.java.component('comp1'); currents=[]; expected=[]; ds=g.dataset(model,'dset3')
    for k,tag in enumerate(g.LABELS,1):
        op=comp.cpl().create('qa_'+tag,'Integration'); op.selection().geom('geom1',JInt(2));op.selection().named('geom1_'+tag+'_dom')
    model.java.study('stdLMstat').run()
    for k,tag in enumerate(g.LABELS,1):
        currents.append(g.scalar(model,'qa_'+tag+'(mf.Jphi)',ds)); expected.append(g.scalar(model,'I'+str(k),ds))
    error=float(np.max(abs(np.array(currents)-expected)));assert error<1e-8,(label,error)
    scale=binding['domain_scale']; model.parameter('r_air',f'{35*scale}[mm]');model.parameter('h_air',f'{25*scale}[mm]')
    model.parameter('g_ps','1.5[mm]');model.parameter('g_turn','.25[mm]')
    # Geometry coordinates are explicitly stamped; parameters are descriptive
    # and must not falsely display the old, smaller computational domain.
    model.parameter('exp45_P2_dz',('-.05[mm]' if 'P2_z_minus' in label else '.05[mm]') if 'P2_z' in label else '0[mm]')
    model.parameter('exp45_S2_dr',('-.1[mm]' if 'S2_r_minus' in label else '.1[mm]') if 'S2_r' in label else '0[mm]')
    model.parameter('exp45_all_dr',('-.1[mm]' if 'reference_gap_minus' in label else '.1[mm]') if 'reference_gap' in label else '0[mm]')
    path=ROOT/'models'/(label+'.mph');model.save(path);client.remove(model)
    c=np.loadtxt(folder/'C.csv',delimiter=',',skiprows=1,usecols=range(1,9));l=np.loadtxt(folder/'L.csv',delimiter=',',skiprows=1,usecols=range(1,9))
    cap.append(c);induct.append(l);records.append(dict(label=label,static_plane_current_max_error_A=error,
        model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),binding=binding,
        approved_scope='quasistatic ideal uniform-current/linear-core matrix teacher; not arbitrary MHz or hardware',
        C_sha256=hashlib.sha256((folder/'C.csv').read_bytes()).hexdigest(),L_sha256=hashlib.sha256((folder/'L.csv').read_bytes()).hexdigest()))
    print('Static current/metadata checked',label,error,flush=True)
np.savez(OUT/'verified_static_teachers.npz',labels=np.array(labels),C=np.array(cap),L=np.array(induct))
source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
assert source_hash==json.loads((OUT/'source_inspection.json').read_text(encoding='utf-8'))['source_sha256']
base=cap[0]; basis_path=ROOT.parent/'experiment31_task_participation_modes_20260923/results/task_basis.csv'
b=np.loadtxt(basis_path,delimiter=',',skiprows=1,usecols=range(1,4)); pairs=[(i,j) for i in range(4) for j in range(4,8)]
coverage=[]
for label,c in zip(labels[1:],cap[1:]):
    delta=np.array([np.log(c[i,j]/base[i,j]) for i,j in pairs]); z=np.linalg.lstsq(b,delta,rcond=None)[0]
    coverage.append(dict(label=label,unweighted_log_edge_change_rms=float(np.sqrt(np.mean(delta**2))),
        unweighted_out_of_basis_fraction=float(np.linalg.norm(delta-b@z)/max(np.linalg.norm(delta),1e-30))))
result=dict(source_model_unchanged=True,source_sha256=source_hash,teachers=records,
    candidate_basis_coverage=coverage,coverage_scope='parameter-space diagnostic only; not an internal-task accuracy test')
(OUT/'verified_static_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('STATIC FINALIZATION COMPLETE',flush=True)
