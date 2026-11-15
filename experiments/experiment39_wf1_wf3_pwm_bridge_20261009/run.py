from pathlib import Path
import importlib.util, csv, json, hashlib, time
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'experiment34_comsol_edge_physical_identification_20260928/run.py'
spec=importlib.util.spec_from_file_location('wf1_source',SOURCE)
e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
FIT=np.unique(e.WINDOWS.ravel()); HOLD=np.unique(e.HOLD.ravel())
PAIRS=[(i,j) for i in range(4) for j in range(4,8)]

def bases():
    path=ROOT.parent/'experiment31_task_participation_modes_20260923/results/task_basis.csv'
    with path.open(encoding='utf-8-sig') as f:
        task=np.array([[float(x) for x in row[1:]] for row in list(csv.reader(f))[1:]])
    pos=np.tile(np.linspace(-1,1,4),2)
    geom=[]
    for i,j in PAIRS:
        w=np.exp(-.5*((.5*(pos[i]+pos[j])-np.array([-1,0,1]))/.55)**2)
        geom.append(w/w.sum())
    geom=np.array(geom); geom/=np.sqrt(np.mean(geom**2,axis=0))
    return {'geometric':geom,'task':task}

def matrices(d,z,b):
    m=sum(d['groups']).copy()
    for k,(i,j) in enumerate(PAIRS): m[i,j]=m[j,i]=m[i,j]*np.exp((b@z[:3])[k])
    for off in (0,4):
        for i in range(off,off+3): m[i,i+1]*=np.exp(z[3]); m[i+1,i]=m[i,i+1]
    c=-m; np.fill_diagonal(c,m.sum(1)+d['ref']*np.exp(z[4]))
    cc=np.zeros((10,10)); cc[np.ix_(e.MAP,e.MAP)]=c
    w,q=np.linalg.eigh(d['L']); w[-2:]*=np.exp(z[5:7]); l=(q*w)@q.T
    return cc,l

def wave(d,z,b,v):
    c,l=matrices(d,z,b); w=2j*np.pi*e.FK
    zz=np.eye(8)[None]*.003*np.exp(z[7])+w[:,None,None]*l
    yn=e.A[None]@np.linalg.solve(zz,np.broadcast_to(e.A.T,(len(w),8,10)))+w[:,None,None]*c
    vv=np.fft.rfft(v)[:,1:len(w)+1].T
    vi=np.linalg.solve(yn[:,e.INNER][:,:,e.INNER],-(yn[:,e.INNER][:,:,e.PORT]@vv[:,:,None]))
    current=(yn[:,e.PORT][:,:,e.PORT]@vv[:,:,None]+yn[:,e.PORT][:,:,e.INNER]@vi)[:,:,0]
    ft=np.zeros((4,e.N//2+1),complex); ft[:,1:len(w)+1]=(current@e.MODE.T).T
    return e.sensor(np.fft.irfft(ft,n=e.N))*(1+z[8:,None])

def jac(d,z,b,v,h=1e-4):
    cols=[]
    for k in range(12):
        a=z.copy(); c=z.copy(); a[k]+=h; c[k]-=h
        cols.append(((wave(d,a,b,v)-wave(d,c,b,v))/e.NOISE[:,None])/(2*h))
    return np.stack(cols,-1)

def condition(j,prior=False):
    if prior:
        p=np.zeros((4,12)); p[:,8:]=np.eye(4)/.001; j=np.vstack([j,p])
    n=j[:,3:]; scales=np.maximum(np.linalg.norm(n,axis=0),1e-30)
    u,s,_=np.linalg.svd(n/scales,full_matrices=False); u=u[:,s>s[0]*1e-10]
    t=j[:,:3]; residual=t-u@(u.T@t)
    ss=np.linalg.svd(residual,compute_uv=False)
    return dict(singular_values=ss.tolist(),lambda_min=float(ss[-1]**2),
                weakest_std=float(1/max(ss[-1],1e-30)),practical_rank=int(sum(ss>=10)))

def fit(d,b,v,obs):
    lo=np.r_[np.full(7,-.3),-.2,np.full(4,-.01)]; hi=-lo
    rng=np.random.default_rng(391); best=None
    for start in (np.zeros(12),np.r_[rng.uniform(-.06,.06,7),np.zeros(5)]):
        z=start.copy(); accepted=0
        def residual(z):
            pred=wave(d,z,b,v)
            return np.r_[((obs-pred)/e.NOISE[:,None])[:,FIT].ravel(),-z[8:]/.001]
        r=residual(z)
        for it in range(60):
            j=jac(d,z,b,v)[:,FIT,:].reshape(-1,12)
            p=np.zeros((4,12)); p[:,8:]=np.eye(4)/.001; j=np.vstack([j,p])
            scale=np.maximum(np.linalg.norm(j,axis=0),1e-20); a=j/scale
            step=np.linalg.solve(a.T@a+1e-5*np.eye(12),a.T@r)/scale
            moved=False
            for alpha in (1,.3,.1,.03,.01):
                zn=np.clip(z+alpha*step,lo,hi); rn=residual(zn)
                if rn@rn<r@r: z,r=zn,rn; moved=True; accepted+=1; break
            if not moved or np.linalg.norm(alpha*step)<1e-6: break
        item=(float(r@r),z,accepted,it+1)
        if best is None or item[0]<best[0]: best=item
    return best

def main():
    tic=time.time(); out=ROOT/'results'; out.mkdir(exist_ok=True)
    with (e.DATA/'manifest.csv').open(encoding='utf-8-sig') as f: names=[x['sample_id'] for x in csv.DictReader(f)]
    bs=bases(); audits=[]; checks=[]; trials=[]
    for gid in (10,11):
        d=e.load_device(names[gid])
        for skew in (False,True):
            v=24*e.voltage(skew)
            for name,b in bs.items():
                z=np.zeros(12); y=wave(d,z,b,v); ref=e.sensor(e.response(d,np.zeros(5),v))
                rel=np.linalg.norm(y-ref)/np.linalg.norm(ref); assert rel<1e-9
                jj=jac(d,z,b,v); j=jj[:,FIT,:].reshape(-1,12)
                j2=jac(d,z,b,v,h=5e-5)[:,FIT,:].reshape(-1,12)
                fd=np.linalg.norm(j-j2)/np.linalg.norm(j2); assert fd<1e-3
                fft=np.fft.rfft(jj,axis=1,norm='ortho'); weights=np.ones(fft.shape[1]); weights[1:-1]=2
                gram=np.einsum('cfp,cfq,f->pq',fft.conj(),fft,weights).real
                jt=jj.reshape(-1,12); parse=np.linalg.norm(gram-jt.T@jt)/np.linalg.norm(gram); assert parse<1e-10
                checks.append(dict(graph=gid,skew=skew,basis=name,wave_relative_error=float(rel),fd_relative_error=float(fd),parseval_error=float(parse)))
                for prior in (False,True): audits.append(dict(graph=gid,skew=skew,basis=name,gain_prior=prior,**condition(j,prior)))
                print('audit',gid,skew,name,condition(j,True),flush=True)
        # Pilot fits only for frozen task basis and prescribed skew.
        b=bs['task']; v=24*e.voltage(True)
        for seed in range(8):
            rng=np.random.default_rng(39000+100*gid+seed)
            truth=np.r_[rng.uniform(-.1,.1,7),rng.uniform(-.05,.05),rng.normal(0,.001,4)]
            clean=wave(d,truth,b,v); obs=clean+rng.normal(size=clean.shape)*e.NOISE[:,None]
            cost,est,steps,nit=fit(d,b,v,obs); pred=wave(d,est,b,v)
            trials.append(dict(graph=gid,seed=seed,truth=truth.tolist(),estimate=est.tolist(),
                target_rmse=float(np.sqrt(np.mean((est[:3]-truth[:3])**2))),nominal_rmse=float(np.sqrt(np.mean(truth[:3]**2))),
                heldout_wrms=float(np.sqrt(np.mean(((pred-obs)/e.NOISE[:,None])[:,HOLD]**2))),
                target_boundary_hit=bool(np.any(abs(est[:3])>.2999)),cost=cost,accepted_steps=steps,iterations=nit))
        print('fits complete',gid,flush=True)
    report=dict(experiment='EXP-039',scope='prescribed PWM matrix-network bridge pilot',
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),checks=checks,audits=audits,trials=trials,
        pilot_summary=dict(cases=len(trials),mean_case_target_rmse=float(np.mean([r['target_rmse'] for r in trials])),
            mean_case_nominal_rmse=float(np.mean([r['nominal_rmse'] for r in trials])),
            boundary_rate=float(np.mean([r['target_boundary_hit'] for r in trials])),
            heldout_wrms_mean=float(np.mean([r['heldout_wrms'] for r in trials]))),runtime_seconds=time.time()-tic)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['pilot_summary']),flush=True)

if __name__=='__main__': main()
