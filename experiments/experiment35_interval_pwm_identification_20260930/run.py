"""Joint interval-constrained capacitance estimation; no test C in estimator."""
from pathlib import Path
import importlib.util, json, csv, time
import numpy as np

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('exp34', ROOT.parent/'experiment34_comsol_edge_physical_identification_20260928/run.py')
e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
OUT=ROOT/'results_final'; OUT.mkdir(exist_ok=True)
# Select canonical geometry IDs, never sort arbitrary cache directories by position.
names=[]
for index in range(12):
    found=[p.name for p in e.DATA.iterdir() if p.is_dir() and p.name.startswith(f'g{index:02d}_') and (p/'C.csv').exists()]
    if index==0:found=[n for n in found if n.endswith('_zo0')]
    assert len(found)==1,(index,found)
    names.append(found[0])
train=[e.load_device(n) for n in names[:8]]
template=dict(groups=[np.mean([d['groups'][k] for d in train],axis=0) for k in range(3)],ref=np.mean([d['ref'] for d in train],axis=0))
base=np.array([g.sum()/2*1e12 for g in template['groups']])
pairs=[np.argwhere(np.triu(g,1)>0) for g in template['groups']]
modes=[]
for ids in pairs:
    x=np.array([[abs(int(i)%4-int(j)%4),(int(i)%4+int(j)%4)] for i,j in ids],float)
    x-=x.mean(0); x/=np.maximum(abs(x).max(0),1)
    modes.append(x)
ids=np.unique(e.WINDOWS[:,::8].ravel())
v=e.voltage(True)
lo=np.r_[np.full(4,np.log(.5)),np.full(6,-.4),np.full(4,-.002)]
hi=np.r_[np.full(4,np.log(1.5)),np.full(6,.4),np.full(4,.002)]

def device(q,L):
    gs=[]
    for k in range(3):
        ij=pairs[k]; weights=np.array([template['groups'][k][i,j] for i,j in ij])
        weights=weights*np.exp(modes[k]@q[4+2*k:6+2*k])
        weights*=base[k]*1e-12/weights.sum()*np.exp(q[k])
        g=np.zeros((8,8))
        for (i,j),w in zip(ij,weights):g[i,j]=g[j,i]=w
        gs.append(g)
    return dict(groups=gs,ref=template['ref']*np.exp(q[3]),L=L)

class Forward:
    def __init__(self,L):
        self.L=L; self.w=2j*np.pi*e.FK
        z=np.eye(8)[None]*.003+self.w[:,None,None]*L
        self.mag=e.A[None]@np.linalg.solve(z,np.broadcast_to(e.A.T,(len(z),8,10)))
        self.vv=np.fft.rfft(v)[:,1:len(z)+1].T
        self.h=1/(1+1j*e.FK/50e6)
    def __call__(self,q):
        c=e.capacitance(device(q,self.L),np.zeros(5))
        yn=self.mag+self.w[:,None,None]*c
        yi=yn[:,e.INNER][:,:,e.INNER]; yip=yn[:,e.INNER][:,:,e.PORT]
        vi=np.linalg.solve(yi,-(yip@self.vv[:,:,None]))
        cur=(yn[:,e.PORT][:,:,e.PORT]@self.vv[:,:,None]+yn[:,e.PORT][:,:,e.INNER]@vi)[:,:,0]
        spectrum=np.zeros((4,e.N//2+1),complex)
        spectrum[:,1:len(self.w)+1]=(cur@e.MODE.T).T*self.h
        y=np.fft.irfft(spectrum,n=e.N)[:,ids]*(1+q[10:,None])
        return (y/e.NOISE[:,None]).ravel()

def fit(f,y,start,gain,fix=None,iterations=12):
    q=np.clip(start.copy(),lo,hi)
    free=list(range(14 if gain else 10))
    if not gain:q[10:]=0
    if fix is not None:q[fix[0]]=fix[1];free.remove(fix[0])
    for it in range(iterations):
        pred=f(q);r=y-pred;cost=r@r
        jac=[]
        for j in free:
            qt=q.copy();h=1e-4 if j<10 else 1e-6;qt[j]+=h
            jac.append((f(qt)-pred)/h)
        J=np.column_stack(jac);scale=np.maximum(np.linalg.norm(J,axis=0),1e-8)
        U,s,V=np.linalg.svd(J/scale,full_matrices=False)
        step=(V.T@((s/(s*s+1e-5))*(U.T@r)))/scale
        step=np.clip(step,-.2,.2)
        changed=False
        for alpha in [1,.3,.1,.03]:
            qt=q.copy();qt[free]=np.clip(q[free]+alpha*step,lo[free],hi[free])
            rr=y-f(qt)
            if rr@rr<cost:
                changed=True;q=qt;break
        if not changed or np.linalg.norm(alpha*step)<1e-6:break
    r=y-f(q)
    return q,float(r@r),it+1

def main():
    t=time.time(); rows=[];profiles=[];solutions=[]
    assert len(names)>=12
    (OUT/'prior.json').write_text(json.dumps(dict(training=names[:8],testing=[names[8],names[11]],base_pF=base.tolist(),lower_pF=(base*.5).tolist(),upper_pF=(base*1.5).tolist(),sample_count=4*len(ids)),indent=2))
    for ix in [8,11]:
        teacher=e.load_device(names[ix]); rng=np.random.default_rng(3500+ix)
        z=np.log([1.1,.9,1.15,1,1]);red=e.distribution(teacher,rng)
        truth=e.totals(teacher,z)
        clean=e.sensor(e.response(teacher,z,v,red))[:,ids]
        noise=rng.normal(size=clean.shape)*e.NOISE[:,None]
        f=Forward(teacher['L'])
        # Validate independent cached solver against the inherited full solver.
        q0=np.zeros(14)
        check=e.sensor(e.response(device(q0,teacher['L']),np.zeros(5),v))[:,ids]
        assert np.max(abs(f(q0).reshape(check.shape)*e.NOISE[:,None]-check))<1e-9
        for gain in [False,True]:
            tag=f'g{ix:02d}_'+('gain_unknown' if gain else 'calibrated')
            gains=np.array([.001,-.001,.001,-.001]) if gain else np.zeros(4)
            y=((clean*(1+gains[:,None])+noise)/e.NOISE[:,None]).ravel()
            fits=[fit(f,y,np.r_[np.full(3,s),np.zeros(11)],gain,iterations=20) for s in [-.15,0,.15]]
            best=min(fits,key=lambda x:x[1]);qbest,cost,_=best
            local=[]
            for k in range(3):
                grid=np.unique(np.clip(np.r_[np.linspace(.5,1.5,13),np.exp(qbest[k])+np.array([-.04,-.02,-.01,0,.01,.02,.04])],.5,1.5))
                for value in grid:
                    q,c,steps=fit(f,y,qbest,gain,(k,np.log(value)))
                    local.append(dict(case=tag,k=k,value_pF=float(value*base[k]),cost=c,steps=steps,q=q.tolist()))
                print(tag,'profile',k,'elapsed',round(time.time()-t,1),flush=True)
            # Refit the best encountered solution if profiling improved the nominal fit.
            candidate=min(local,key=lambda r:r['cost'])
            qbest,cost,_=fit(f,y,np.array(candidate['q']),gain,iterations=25)
            # A better unconstrained fit invalidates old profile reference costs.
            # Reoptimize every point from that fit; do not mistake stale costs for precision.
            for r in local:
                q,c,steps=fit(f,y,qbest,gain,(r['k'],np.log(r['value_pF']/base[r['k']])),iterations=25)
                if c<r['cost']:r.update(cost=c,steps=steps,q=q.tolist())
            # Refine around the CURRENT optimum, without consulting teacher truth.
            for k in range(3):
                for delta in [-.04,-.02,-.01,-.005,0,.005,.01,.02,.04]:
                    value=float(np.clip(np.exp(qbest[k])+delta,.5,1.5))
                    q,c,steps=fit(f,y,qbest,gain,(k,np.log(value)),iterations=35)
                    local.append(dict(case=tag,k=k,value_pF=value*base[k],cost=c,steps=steps,q=q.tolist()))
            minimum=min(local,key=lambda r:r['cost'])
            if minimum['cost']<cost:qbest=np.array(minimum['q']);cost=minimum['cost']
            # Direct feasible witnesses at final best nuisance parameters guard
            # against spurious narrowing caused by incomplete profile optimization.
            for r in local:
                q=qbest.copy();q[r['k']]=np.log(r['value_pF']/base[r['k']])
                residual=y-f(q);c=float(residual@residual)
                if c<r['cost']:r.update(cost=c,steps=0,q=q.tolist())
            minimum=min(local,key=lambda r:r['cost'])
            if minimum['cost']<cost:qbest=np.array(minimum['q']);cost=minimum['cost']
            estimate=base*np.exp(qbest[:3])
            for k in range(3):
                compatible=[r['value_pF'] for r in local if r['k']==k and r['cost']<=cost+3.84]
                compatible.append(float(estimate[k]))
                a,b=min(compatible),max(compatible)
                err=abs(estimate[k]/truth[k]-1)*100
                row=dict(case=tag,parameter=['Cpp','Css','Cps'][k],truth_pF=float(truth[k]),estimate_pF=float(estimate[k]),error_pct=float(err),prior_low_pF=float(base[k]*.5),prior_high_pF=float(base[k]*1.5),compatible_low_pF=a,compatible_high_pF=b,width_ratio=(b-a)/base[k],covers_truth=bool(a<=truth[k]<=b),truth_in_prior=bool(base[k]*.5<=truth[k]<=base[k]*1.5),residual_per_sample=cost/len(y),compatible_grid_points=len(compatible)-1)
                row['pass']=bool(err<=10 and row['covers_truth'] and row['truth_in_prior'] and row['width_ratio']<=.5 and b>a and cost/len(y)<=1.3)
                rows.append(row)
            for r in local:r['delta_cost']=r['cost']-cost
            profiles+=local;solutions.append(dict(case=tag,best_q=qbest.tolist(),cost=cost,initial_costs=[x[1] for x in fits]))
            (OUT/'profiles.json').write_text(json.dumps(profiles,indent=2))
            (OUT/'summary.json').write_text(json.dumps(dict(rows=rows,solutions=solutions,elapsed_s=time.time()-t),indent=2))
            print(tag,'errors',[round(r['error_pct'],2) for r in rows[-3:]],'chi2/n',cost/len(y),flush=True)
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
