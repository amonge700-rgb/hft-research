import csv,json
import numpy as np
import run as x
rng=np.random.default_rng(3600)
checks=[]
for name in x.names:
    d=x.e.load_device(name);C,G,Ct=x.projected(d);caps,ratios,rec=x.decompose(C)
    U=np.array([[ratios[0],ratios[1],1],[1,ratios[2],0],[0,1,0]])
    u=rng.normal(size=3);du=rng.normal(size=3)
    branch=U@u;ib=caps*(U@du);im=U.T@ib
    assert abs(u@im-branch@ib)<1e-22
    assert np.linalg.norm(U.T@np.diag(caps)@U-C)/np.linalg.norm(C)<1e-10
    # Exact recovery of all six coefficients for a matched synthetic terminal model.
    v=x.e.voltage(True)*24
    basis=np.stack([x.capacitive(x.T.T@b@x.T*1e-12,v) for b in x.BASE],axis=-1)
    J=(basis[:,x.FIT,:]/x.e.NOISE[:,None,None]).reshape(-1,6)
    truth=np.array([C[i,j]*1e12 for i,j in x.PAIRS])
    target=np.einsum('ctk,k->ct',basis,truth)
    recovered=np.linalg.lstsq(J,(target[:,x.FIT]/x.e.NOISE[:,None]).ravel(),rcond=None)[0]
    assert np.max(abs(recovered-truth))<1e-9
    checks.append(dict(device=name,power_error=float(abs(u@im-branch@ib)),linear_recovery_max_pF=float(np.max(abs(recovered-truth)))))
with (x.OUT/'trials.csv').open(encoding='utf-8-sig') as h:trials=list(csv.DictReader(h))
assert len(trials)==1944
for r in trials:
    C=x.to_matrix(json.loads(r['matrix_coefficients_pF']));caps,ratios,_=x.decompose(C)
    assert np.allclose(caps*1e12,[float(r[k+'_est_pF']) for k in ['Cx','Cd1','Cd2']])
assert all(np.isfinite(float(r['heldout_delta_error_pct'])) for r in trials)
result=dict(all_pass=True,devices_checked=12,trials_checked=len(trials),checks=checks)
(x.OUT/'audit.json').write_text(json.dumps(result,indent=2));print('PASS: energy, power, exact linear recovery, 1944 saved parameter decompositions')
