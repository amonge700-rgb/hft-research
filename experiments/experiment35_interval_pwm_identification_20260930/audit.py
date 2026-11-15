"""Recompute every saved witness: bounds, physical totals, SPD, weighted residual."""
import json
import numpy as np
import run as x
summary=json.loads((x.OUT/'summary.json').read_text())
profiles=json.loads((x.OUT/'profiles.json').read_text())
max_error=0.;count=0
for sol in summary['solutions']:
    tag=sol['case'];ix=int(tag[1:3]);d=x.e.load_device(x.names[ix])
    rng=np.random.default_rng(3500+ix);red=x.e.distribution(d,rng)
    clean=x.e.sensor(x.e.response(d,np.log([1.1,.9,1.15,1,1]),x.v,red))[:,x.ids]
    noise=rng.normal(size=clean.shape)*x.e.NOISE[:,None]
    gains=np.array([.001,-.001,.001,-.001]) if tag.endswith('unknown') else np.zeros(4)
    y=((clean*(1+gains[:,None])+noise)/x.e.NOISE[:,None]).ravel()
    f=x.Forward(d['L'])
    for r in [r for r in profiles if r['case']==tag]:
        q=np.array(r['q']);assert np.all(q>=x.lo-1e-12) and np.all(q<=x.hi+1e-12)
        candidate=x.device(q,d['L'])
        assert np.allclose(x.e.totals(candidate,np.zeros(5)),x.base*np.exp(q[:3]),rtol=1e-12)
        c=x.e.capacitance(candidate,np.zeros(5))[np.ix_(x.e.MAP,x.e.MAP)]
        assert np.linalg.eigvalsh(c).min()>0
        residual=y-f(q);err=abs(float(residual@residual)-r['cost']);max_error=max(max_error,err)
        assert err<1e-7
        assert abs(x.base[r['k']]*np.exp(q[r['k']])-r['value_pF'])<1e-8
        assert r['delta_cost']>=-1e-7
        count+=1
assert len(summary['rows'])==12
result=dict(witnesses_checked=count,max_cost_recomputation_error=max_error,all_checks_pass=True)
(x.OUT/'audit.json').write_text(json.dumps(result,indent=2))
print(result)
