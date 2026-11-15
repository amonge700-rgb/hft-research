"""Independent numerical sensitivity checks; does not rerun nonlinear fits."""
import csv, json
import numpy as np
import run as r

names=[x['sample_id'] for x in csv.DictReader((r.e.DATA/'manifest.csv').open(encoding='utf-8-sig'))]
rows=[]
for gid in (10,11):
    d=r.e.load_device(names[gid])
    for skew in (False,True):
        for name,b in r.bases().items():
            values=[]
            for h in (2e-4,1e-4,5e-5):
                j=r.jac(d,np.zeros(12),b,24*r.e.voltage(skew),h)[:,r.FIT,:].reshape(-1,12)
                n=j[:,3:]; n=n/np.maximum(np.linalg.norm(n,axis=0),1e-30)
                u,s,_=np.linalg.svd(n,full_matrices=False)
                for tol in (1e-9,1e-10,1e-11):
                    q=u[:,s>s[0]*tol]; t=j[:,:3]; sv=np.linalg.svd(t-q@(q.T@t),compute_uv=False)
                    values.append(dict(h=h,tolerance=tol,nuisance_rank=q.shape[1],weakest_std=float(1/sv[-1])))
            spread=np.ptp([v['weakest_std'] for v in values])/np.mean([v['weakest_std'] for v in values])
            assert spread<.01, (gid,skew,name,spread)
            rows.append(dict(graph=gid,skew=skew,basis=name,relative_spread=float(spread),checks=values))
assert not len(np.intersect1d(r.FIT,r.HOLD))
result=dict(basis_rms={k:np.sqrt(np.mean(b*b,axis=0)).tolist() for k,b in r.bases().items()},
            fit_samples_per_channel=len(r.FIT),heldout_samples_per_channel=len(r.HOLD),
            max_relative_spread=max(x['relative_spread'] for x in rows),rows=rows)
(r.ROOT/'results/numerical_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('PASS',result['max_relative_spread'])
