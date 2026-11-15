from pathlib import Path
import csv, json, time, argparse
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'experiment21_comsol_gnn_minimal_20260916/data/comsol_teachers'
OUT=ROOT/'results'
FS=100e3; N=4096; DT=1/FS/N; T=np.arange(N)*DT
F=np.fft.rfftfreq(N,DT); KEEP=F<=80e6; FK=F[KEEP][1:]
PORT=np.array([0,4,5,9]); INNER=np.array([1,2,3,6,7,8])
MAP=np.array([0,1,2,3,5,6,7,8])
A=np.zeros((10,8))
for off,col in [(0,0),(5,4)]:
    for k in range(4): A[off+k,col+k]=1; A[off+k+1,col+k]=-1
MODE=np.array([[.5,-.5,0,0],[0,0,.5,-.5],[1,1,0,0],[0,0,1,1]])
NOISE=np.array([.002,.002,50e-6,50e-6])/8
METHODS=['periodic_fft_dm','edge_time_dm','edge_time_all','edge_cwt_all']
CENTERS=[0,int(round(N/12))]
OFFSETS=np.arange(-int(.35e-6/DT),int(.45e-6/DT)+1)
WINDOWS=np.array([(c+OFFSETS)%N for c in CENTERS])
HOLD=np.array([((c+N//2)+OFFSETS)%N for c in CENTERS])

def read_matrix(path):
    with path.open(encoding='utf-8-sig') as f: rows=list(csv.reader(f))
    return np.array([[float(x) for x in r[1:]] for r in rows[1:]])

def load_device(name):
    c=read_matrix(DATA/name/'C.csv'); l=read_matrix(DATA/name/'L.csv')
    groups=[np.zeros((8,8)) for _ in range(3)]
    for i in range(8):
        for j in range(i+1,8):
            k=0 if j<4 else (1 if i>=4 else 2)
            groups[k][i,j]=groups[k][j,i]=-c[i,j]
    return dict(name=name,groups=groups,ref=c.sum(1),L=l)

def capacitance(dev,z,redistribute=None):
    mutual=sum(g*np.exp(z[k]) for k,g in enumerate(dev['groups']))
    if redistribute is not None: mutual=mutual*redistribute
    c=-mutual
    np.fill_diagonal(c,mutual.sum(1)+dev['ref']*np.exp(z[3]))
    out=np.zeros((10,10));out[np.ix_(MAP,MAP)]=c
    return out

def totals(dev,z):
    return np.array([g.sum()/2*np.exp(z[k])*1e12 for k,g in enumerate(dev['groups'])])

def voltage(skew=True):
    def s(phase):
        return np.tanh(np.sin(2*np.pi*FS*(T-phase))/(2*np.pi*FS*40e-9/2.197))
    v=np.array([1+s(0),1-s(20e-9 if skew else 0),
                1+s(1/FS/12),1-s(1/FS/12+(30e-9 if skew else 0))])
    spec=np.fft.rfft(v); spec[:,~KEEP]=0
    return np.fft.irfft(spec,n=N)

def sensor(x):
    h=1/(1+1j*F/50e6)
    return np.fft.irfft(np.fft.rfft(x)*h,n=N)

def response(dev,z,v,redistribute=None,return_kcl=False):
    c=capacitance(dev,z,redistribute); l=dev['L']*np.exp(z[4])
    w=2j*np.pi*FK
    zz=np.eye(8)[None]*.003+w[:,None,None]*l[None]
    yn=A[None]@np.linalg.solve(zz,np.broadcast_to(A.T,(len(w),8,10)))+w[:,None,None]*c
    yp=yn[:,PORT][:,:,PORT]; yi=yn[:,INNER][:,:,INNER]
    yip=yn[:,INNER][:,:,PORT]; ypi=yn[:,PORT][:,:,INNER]
    vv=np.fft.rfft(v)[:,1:len(w)+1].T
    internal=np.linalg.solve(yi,-(yip@vv[:,:,None]))[:,:,0]
    current=(yp@vv[:,:,None])[:,:,0]+(ypi@internal[:,:,None])[:,:,0]
    spectrum=np.zeros((4,N//2+1),complex)
    spectrum[:,1:len(w)+1]=(current@MODE.T).T
    result=np.fft.irfft(spectrum,n=N)
    if return_kcl:
        err=np.max(abs((yi@internal[:,:,None])[:,:,0]+(yip@vv[:,:,None])[:,:,0]))
        return result,float(err)
    return result

def events(x,held=False):
    arr=x[:,HOLD if held else WINDOWS].copy()
    # Remove a constant measured pre-event background from each event.
    arr-=arr[:,:,:30].mean(axis=2,keepdims=True)
    return arr

def cwt_matrix():
    n=len(OFFSETS); tt=np.arange(n)*DT
    matrices=[]; frequencies=[]
    for f in [8e6,16e6,32e6,64e6]:
        sigma=6/(2*np.pi*f)
        ids=np.arange(n)[(tt>=3*sigma)&(tt<=tt[-1]-3*sigma)][::8]
        for k in ids:
            d=tt-tt[k]
            wave=np.exp(-.5*(d/sigma)**2)*(np.exp(-2j*np.pi*f*d)-np.exp(-18))
            wave/=np.linalg.norm(wave)
            matrices.append(wave); frequencies.append(f)
    return np.array(matrices),np.array(frequencies)

CW,CWF=cwt_matrix()

def features(x,method):
    if method=='periodic_fft_dm':
        a=np.fft.rfft(x[:2]/NOISE[:2,None],norm='ortho')
        a[:,1:-1]*=np.sqrt(2)
        return np.r_[a.real.ravel(),a.imag.ravel()]
    e=events(x)/NOISE[:,None,None]
    if method=='edge_time_dm': return e[:2].ravel()
    if method=='edge_time_all': return e.ravel()
    a=e@CW.T
    return np.r_[a.real.ravel(),a.imag.ravel()]

def fit(dev,v,obs,method,iterations=4):
    target=features(obs,method);z=np.zeros(5)
    for _ in range(iterations):
        pred=features(response(dev,z,v),method);res=target-pred
        cols=[]
        for k in range(5):
            dz=z.copy();dz[k]+=.001
            cols.append((features(response(dev,dz,v),method)-pred)/.001)
        j=np.column_stack(cols)
        # Numerical ridge only; no parameter truth or prior target in residual.
        scale=np.maximum(np.linalg.norm(j,axis=0),1e-12)
        step=np.linalg.lstsq(j/scale,res,rcond=1e-9)[0]/scale
        step=np.clip(step,-.15,.15)
        znew=np.clip(z+step,-.5,.5)
        candidate=features(response(dev,znew,v),method)
        if np.linalg.norm(target-candidate)>np.linalg.norm(res): znew=np.clip(z+step*.25,-.5,.5)
        z=znew
    pred=response(dev,z,v)
    err=events(pred,True)-events(obs,True)
    held=np.linalg.norm(err/NOISE[:,None,None])/max(np.linalg.norm(events(obs,True)/NOISE[:,None,None]),1e-12)
    singular=np.linalg.svd(j,compute_uv=False)
    cond=singular[0]/max(singular[-1],1e-30)
    accepted=bool(cond<1e6 and np.max(abs(z))<.499 and held<.10)
    return z,float(held),float(cond),accepted,pred

def distribution(dev,rng):
    factor=np.ones((8,8))
    for g in dev['groups']:
        ids=np.transpose(np.nonzero(np.triu(g,1)))
        ww=np.array([g[i,j] for i,j in ids])
        vv=rng.uniform(.7,1.3,len(ids));vv*=ww.sum()/(ww@vv)
        for (i,j),v in zip(ids,vv):factor[i,j]=factor[j,i]=v
    return factor

def checks():
    d=load_device('g01_gps1_gt0p15_zo0p625'); v=voltage()
    y,kcl=response(d,np.zeros(5),v,return_kcl=True)
    assert kcl<1e-7, kcl
    x=events(y)/NOISE[:,None,None]
    ff=np.fft.rfft(x,axis=-1,norm='ortho');ff[...,1:]*=np.sqrt(2)
    if x.shape[-1]%2==0:ff[...,-1]/=np.sqrt(2)
    parseval=abs(np.linalg.norm(ff)-np.linalg.norm(x))/np.linalg.norm(x)
    assert parseval<1e-12
    c=capacitance(d,np.zeros(5))[np.ix_(MAP,MAP)]
    assert np.linalg.eigvalsh(c).min()>0
    assert np.allclose(c,read_matrix(DATA/d['name']/'C.csv'),rtol=1e-10,atol=1e-24)
    ztest=np.log([1.1,.9,1.15,1.05,1.02]); vtest=sensor(v)
    ytest=response(d,ztest,vtest)
    recover={m:float(np.max(abs(fit(d,vtest,ytest,m)[0]-ztest))) for m in METHODS}
    assert max(recover.values())<1e-4,recover
    return dict(internal_kcl_residual=kcl,event_fft_parseval_relative_error=parseval,comsol_matrix_restamp=True,noiseless_log_parameter_max_error=recover)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=5);ap.add_argument('--devices',type=int,default=12)
    args=ap.parse_args();OUT.mkdir(exist_ok=True);start=time.perf_counter();test=checks()
    with (DATA/'manifest.csv').open(encoding='utf-8-sig') as f:names=[r['sample_id'] for r in csv.DictReader(f)][:args.devices]
    rows=[]
    for name in names:
        d=load_device(name)
        for scenario in ['fixed_cm','natural_skew','redistribution']:
            v=voltage(scenario!='fixed_cm')
            for seed in range(args.seeds):
                rng=np.random.default_rng(1000+seed)
                truth=np.log(np.r_[rng.uniform(.8,1.2,3),rng.uniform(.9,1.1),rng.uniform(.97,1.03)])
                red=distribution(d,rng) if scenario=='redistribution' else None
                yt=sensor(response(d,truth,v,red));vm=sensor(v)
                vm=vm*(1+rng.normal(0,.001,(4,1)))+rng.normal(0,.0002/8,vm.shape)
                obs=yt*(1+rng.normal(0,.001,(4,1)))+rng.normal(0,NOISE[:,None],yt.shape)
                ct=totals(d,truth);base=totals(d,np.zeros(5))
                for method in METHODS:
                    z,held,cond,accepted,pred=fit(d,vm,obs,method)
                    ce=totals(d,z); errors=abs(ce-ct)/ct
                    row=dict(device=name,scenario=scenario,seed=seed,method=method,heldout_error=held,condition=cond,accepted=accepted)
                    for k,label in enumerate(['Cpp','Css','Cps']):
                        row[label+'_true_pF']=ct[k];row[label+'_estimated_pF']=ce[k];row[label+'_error']=errors[k];row[label+'_zero_error']=abs(base[k]-ct[k])/ct[k]
                    row['ground_scale_est']=float(np.exp(z[3]));row['L_scale_est']=float(np.exp(z[4]));rows.append(row)
                    if name==names[1 if len(names)>1 else 0] and seed==0 and scenario=='natural_skew' and method=='edge_time_all':
                        np.savez_compressed(OUT/'representative.npz',time=T,voltage=vm,current=obs,prediction=pred,truth_pF=ct,estimate_pF=ce,event_offsets=OFFSETS*DT,event_voltage=events(vm),event_current=events(obs),event_prediction=events(pred),cwt=events(obs)@CW.T,cwt_frequency=CWF)
            print(name,scenario,'complete',round(time.perf_counter()-start,1),flush=True)
    with (OUT/'trials.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    groups=[]
    for scenario in ['fixed_cm','natural_skew','redistribution']:
        for method in METHODS:
            rr=[r for r in rows if r['scenario']==scenario and r['method']==method]
            s=dict(scenario=scenario,method=method,n=len(rr),acceptance=float(np.mean([r['accepted'] for r in rr])))
            for key in ['Cpp_error','Css_error','Cps_error','heldout_error','condition','Cpp_zero_error','Css_zero_error','Cps_zero_error']:
                s[key+'_median']=float(np.median([r[key] for r in rr]));s[key+'_p95']=float(np.quantile([r[key] for r in rr],.95))
            s['pass']=bool(max(s[k+'_error_p95'] for k in ['Cpp','Css','Cps'])<=.10 and s['heldout_error_p95']<=.10 and s['acceptance']>=.9)
            groups.append(s)
    (OUT/'summary.json').write_text(json.dumps(dict(tests=test,trials=len(rows),devices=names,seconds=time.perf_counter()-start,groups=groups),indent=2),encoding='utf-8')
    for s in groups:print(s['scenario'],s['method'],*[round(s[k+'_error_p95']*100,2) for k in ['Cpp','Css','Cps']],s['acceptance'],s['pass'])

if __name__=='__main__':main()
