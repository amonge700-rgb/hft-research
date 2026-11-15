"""Post-baseline correction: fit additive magnetic-background uncertainty.

Only the four capacitance log scales are nonlinear here. Inductance is kept
at the offline nominal matrix, and four linear background coefficients absorb
the low-frequency magnetic/gain mismatch. This is a restricted nuisance model.
"""
import csv,json,time
import numpy as np
import run as e

def magnetic_bases(dev,v):
    mag=dict(dev,groups=[np.zeros_like(g) for g in dev['groups']],ref=np.zeros(8))
    waves=[]
    for j in range(2):
        vv=np.zeros_like(v);vd=(v[j*2]-v[j*2+1])/2
        vv[j*2]=vd;vv[j*2+1]=-vd
        yy=e.response(mag,np.zeros(5),vv)
        for k in range(2):
            part=np.zeros_like(yy);part[k]=yy[k];waves.append(part)
    return np.array(waves)

def fit_projected(dev,v,obs):
    method='edge_time_all';basis=magnetic_bases(dev,v)
    b=np.column_stack([e.features(x,method) for x in basis])
    u,s,_=np.linalg.svd(b,full_matrices=False);q=u[:,s>s[0]*1e-9]
    def project(x):return x-q@(q.T@x)
    target=e.features(obs,method);z=np.zeros(5)
    for _ in range(5):
        pred=e.features(e.response(dev,z,v),method);r=project(target-pred)
        j=[]
        for k in range(4):
            dz=z.copy();dz[k]+=.001
            j.append(project((e.features(e.response(dev,dz,v),method)-pred)/.001))
        j=np.column_stack(j);scale=np.maximum(np.linalg.norm(j,axis=0),1e-12)
        step=np.linalg.lstsq(j/scale,r,rcond=1e-9)[0]/scale
        step=np.clip(step,-.15,.15); zz=z.copy();zz[:4]=np.clip(z[:4]+step,-.5,.5)
        if np.linalg.norm(project(target-e.features(e.response(dev,zz,v),method)))>np.linalg.norm(r):
            zz[:4]=np.clip(z[:4]+step*.25,-.5,.5)
        z=zz
    pred=e.response(dev,z,v)
    coeff=np.linalg.lstsq(b,target-e.features(pred,method),rcond=1e-9)[0]
    pred+=np.einsum('k,kcn->cn',coeff,basis)
    held=np.linalg.norm((e.events(pred,True)-e.events(obs,True))/e.NOISE[:,None,None])/np.linalg.norm(e.events(obs,True)/e.NOISE[:,None,None])
    cond=np.linalg.cond(j)
    accepted=bool(cond<1e6 and np.max(abs(z))<.499 and held<.10)
    return z,float(held),float(cond),accepted,pred,coeff

def main():
    start=time.perf_counter()
    with (e.DATA/'manifest.csv').open(encoding='utf-8-sig') as f:names=[r['sample_id'] for r in csv.DictReader(f)]
    rows=[]
    for name in names:
        d=e.load_device(name)
        for scenario in ['fixed_cm','natural_skew','redistribution']:
            v=e.voltage(scenario!='fixed_cm')
            for seed in range(5):
                rng=np.random.default_rng(1000+seed)
                truth=np.log(np.r_[rng.uniform(.8,1.2,3),rng.uniform(.9,1.1),rng.uniform(.97,1.03)])
                red=e.distribution(d,rng) if scenario=='redistribution' else None
                yt=e.sensor(e.response(d,truth,v,red));vm=e.sensor(v)
                vm=vm*(1+rng.normal(0,.001,(4,1)))+rng.normal(0,.0002/8,vm.shape)
                obs=yt*(1+rng.normal(0,.001,(4,1)))+rng.normal(0,e.NOISE[:,None],yt.shape)
                z,held,cond,accepted,pred,coeff=fit_projected(d,vm,obs)
                ct=e.totals(d,truth);ce=e.totals(d,z)
                row=dict(device=name,scenario=scenario,seed=seed,heldout_error=held,condition=cond,accepted=accepted)
                for k,label in enumerate(['Cpp','Css','Cps']):
                    row[label+'_true_pF']=ct[k];row[label+'_estimated_pF']=ce[k];row[label+'_error']=abs(ce[k]-ct[k])/ct[k]
                for k,a in enumerate(coeff):row['magnetic_coeff_'+str(k)]=a
                rows.append(row)
        print(name,round(time.perf_counter()-start,1),flush=True)
    with (e.OUT/'projection_trials.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    summary=[]
    for scenario in ['fixed_cm','natural_skew','redistribution']:
        rr=[r for r in rows if r['scenario']==scenario]
        s=dict(scenario=scenario,n=len(rr),acceptance=float(np.mean([r['accepted'] for r in rr])))
        for key in ['Cpp_error','Css_error','Cps_error','heldout_error']:
            s[key+'_median']=float(np.median([r[key] for r in rr]));s[key+'_p95']=float(np.quantile([r[key] for r in rr],.95))
        s['pass']=bool(max(s[k+'_error_p95'] for k in ['Cpp','Css','Cps'])<=.1 and s['heldout_error_p95']<=.1 and s['acceptance']>=.9)
        summary.append(s)
    (e.OUT/'projection_summary.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,groups=summary),indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
