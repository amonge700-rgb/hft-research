import json
import numpy as np
import run as q

d=np.load(q.OUT/'dataset.npz')
assert set(d['gid'][d['gid']<8])==set(range(8))
assert set(d['gid'][(d['gid']>=8)&(d['gid']<10)])=={8,9}
assert set(d['gid'][d['gid']>=10])=={10,11}
assert np.array_equal(d['z'][::2],d['z'][1::2])
assert all(np.isfinite(d[k]).all() for k in ('x','node','edge','z','test_obs'))
assert not len(np.intersect1d(q.r.FIT,q.r.HOLD))
checks=[]
for gid in (0,10,11):
    dev=q.r.e.load_device(q.NAMES[gid]); v=24*q.r.e.voltage(False); z=np.zeros(12)
    old=q.r.e.sensor(q.r.e.response(dev,np.zeros(5),v)); new=q.r.wave(dev,z,q.B,v)
    err=float(np.linalg.norm(old-new)/np.linalg.norm(old)); assert err<1e-9
    a=q.physical_tasks(dev,z,v); z[8:]=.001; b=q.physical_tasks(dev,z,v)
    assert all(np.array_equal(x,y) for x,y in zip(a,b)), 'gain must not change physical internal tasks'
    # Linearity with voltage and edge currents' invariance under no parameter update.
    z[8:]=0; doubled=q.physical_tasks(dev,z,2*v)
    lin=max(np.linalg.norm(t-2*x)/np.linalg.norm(t) for x,t in zip(a,doubled)); assert lin<1e-12
    c,l=q.r.matrices(dev,z,q.B)
    assert np.linalg.eigvalsh(l).min()>0 and np.linalg.eigvalsh(c).min()>-1e-22
    checks.append(dict(graph=gid,wave_equivalence_error=err,internal_linearity_error=float(lin)))
t=json.loads((q.OUT/'training.json').read_text(encoding='utf-8'))
assert t['gnn_permutation_max_error']<1e-6
result=dict(checks=checks,paired_state_check=True,disjoint_sample_check=True,gnn_permutation_error=t['gnn_permutation_max_error'])
if (q.OUT/'evaluation_meta.json').exists() and (q.OUT/'prior_summary.json').exists():
    cases=json.loads((q.OUT/'cases.json').read_text(encoding='utf-8'))
    priors=json.loads((q.OUT/'prior_cases.json').read_text(encoding='utf-8'))
    assert len(cases)==48*18 and len(priors)==48*3
    for rows in (cases,priors):
        assert all(np.isfinite(x['target_rmse']) and np.isfinite(x['edge_current_nrmse']) for x in rows)
        ids={(x['graph'],x['state'],x['skew']) for x in rows}
        assert len(ids)==48
    result['completed_test_observations']=48
    result['optimized_target_boundary_hits']=sum(x.get('target_boundary',False) for x in cases+priors)
(q.OUT/'checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('PASS',result)
