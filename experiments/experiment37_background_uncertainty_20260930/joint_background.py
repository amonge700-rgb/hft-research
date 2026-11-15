import run as a
from pathlib import Path
import csv,json,time
import numpy as np
x=a.x;e=a.e
OUT=a.ROOT/'results_joint_background';OUT.mkdir(exist_ok=True)
B=np.zeros((8,2));B[:4,0]=1;B[4:,1]=1
DV=np.fft.rfft(np.array([a.v[0]-a.v[1],a.v[2]-a.v[3]]))[:,1:len(e.FK)+1].T
W=2j*np.pi*e.FK;H=1/(1+1j*e.FK/50e6)
TRAIN=np.union1d(x.FIT,np.setdiff1d(np.arange(0,e.N,16),x.HOLD))
assert not np.intersect1d(TRAIN,x.HOLD).size
gb=[]
for j in range(4):
    c=np.zeros((4,4));c[j,j]=1e-12;gb.append(x.capacitive(c,a.v))
CAP=np.concatenate([a.basis,np.stack(gb,axis=-1)],axis=-1)

def mag2(L,R=None):
    if R is None:R=.012*np.eye(2)
    yy=np.linalg.solve(R[None]+W[:,None,None]*L,DV[:,:,None])[:,:,0]
    ft=np.zeros((4,e.N//2+1),complex);ft[:2,1:len(W)+1]=yy.T*H
    return np.fft.irfft(ft,n=e.N)

def makeL(ch,q):
    d=np.array([[np.exp(q[0]),0],[q[2],np.exp(q[1])]])
    f=ch@d
    return f@f.T

def fit(obs,Lnom,ground,fit_resistance=False):
    nq=5 if fit_resistance else 3
    ch=np.linalg.cholesky(Lnom);q=np.zeros(nq);gain=np.zeros(4)
    jcap=(CAP[:,TRAIN,:]/e.NOISE[:,None,None]).reshape(-1,10)
    z=np.linalg.lstsq(jcap,((obs-mag2(Lnom)-ground)[:,TRAIN]/e.NOISE[:,None]).ravel(),rcond=1e-10)[0]
    def mq(q):return mag2(makeL(ch,q),.012*np.diag(np.exp(q[3:5])) if fit_resistance else None)
    def residual(q,z,gain):
        un=mq(q)+ground+np.einsum('ctk,k->ct',CAP,z)
        r=((obs-un*(1+gain[:,None]))[:,TRAIN]/e.NOISE[:,None]).ravel()
        return np.r_[r,-gain/.001],un
    for iteration in range(10):
        rr,un=residual(q,z,gain);cost=rr@rr
        jm=[];m=mq(q)
        for k in range(nq):
            qp=q.copy();qp[k]+=1e-6
            jm.append((mq(qp)-m)/1e-6)
        jmag=np.stack(jm,axis=-1)[:,TRAIN,:]*(1+gain[:,None,None])
        jc=CAP[:,TRAIN,:]*(1+gain[:,None,None]);jg=np.zeros((4,len(TRAIN),4))
        for c in range(4):jg[c,:,c]=un[c,TRAIN]
        j=np.concatenate([jc,jmag,jg],axis=2)/e.NOISE[:,None,None]
        j=j.reshape(-1,14+nq);prior=np.zeros((4,14+nq));prior[:,10+nq:]=np.eye(4)/.001
        j=np.vstack([j,prior]);scale=np.maximum(np.linalg.norm(j,axis=0),1e-20)
        step=np.linalg.lstsq(j/scale,rr,rcond=1e-11)[0]/scale
        # Backtracking on the actual nonlinear objective, not on a linear surrogate.
        moved=False
        for alpha in [1,.3,.1,.03]:
            zn=z+alpha*step[:10];qn=q+alpha*step[10:10+nq];gn=gain+alpha*step[10+nq:]
            if max(abs(qn))>3 or max(abs(gn))>.1:continue
            rnew,_=residual(qn,zn,gn)
            if rnew@rnew<cost:z,q,gain=zn,qn,gn;moved=True;break
        if not moved or np.linalg.norm(step*alpha)<1e-7:break
    r,un=residual(q,z,gain)
    return z,gain,makeL(ch,q),un*(1+gain[:,None]),iteration+1,float(r@r)

def main():
    start=time.time();rows=[];maxcheck=0
    for index,name in enumerate(x.names):
        d=e.load_device(name);C,G,_=x.projected(d);truth,_,_=x.decompose(C)
        Lt=B.T@d['L']@B;mt=a.magnetic(d)
        diff=np.max(abs(mag2(Lt)-mt));maxcheck=max(maxcheck,diff);assert diff<1e-7
        yt=e.sensor(e.response(d,np.zeros(5),a.v));delta=yt-mt
        for seed in range(10):
            rng=np.random.default_rng(370000+index*100+seed)
            ri=rng.uniform(-1,1,8);si=rng.uniform(-1,1,8)
            gt=rng.normal(0,.001,(4,1));noise=rng.normal(size=yt.shape)*e.NOISE[:,None]
            obs=yt*(1+gt)+noise
            for el in a.EL:
                scale=np.sqrt(1+el*ri);ln=d['L']*scale[:,None]*scale[None,:]
                dn=dict(d,L=ln);mn=a.magnetic(dn);hh=x.harmonic_map(dn)
                for eg in a.EG:
                    ref=d['ref']*(1+eg*si);gg=np.zeros((10,10));gg[e.MAP,e.MAP]=ref
                    Gn=hh.T@gg@hh;ground=x.capacitive(Gn,a.v)
                    z,gain,Lest,pred,niter,cost=fit(obs,B.T@ln@B,ground)
                    cm=x.to_matrix(z[:6]);caps,ratios,_=x.decompose(cm);errors=100*abs(caps/truth-1)
                    predcap=ground+np.einsum('ctk,k->ct',CAP,z)
                    held=100*np.linalg.norm((predcap-delta)[:,x.HOLD])/np.linalg.norm(delta[:,x.HOLD])
                    wrms=float(np.sqrt(np.mean(((pred-obs)[:,x.HOLD]/e.NOISE[:,None])**2)))
                    gest=Gn+np.diag(z[6:]*1e-12)
                    physical=bool(np.linalg.eigvalsh(cm).min()>0 and np.linalg.eigvalsh(gest).min()>=0 and max(abs(gain))<=.005)
                    row=dict(device=name,seed=seed,epsL=el,epsG=eg,Cx_error_pct=float(errors[0]),Cd1_error_pct=float(errors[1]),Cd2_error_pct=float(errors[2]),held_cap_error_pct=float(held),held_measured_wrms=wrms,physical=physical,accepted=bool(physical and wrms<=1.3),magnetic_background_error_pct=float(100*np.linalg.norm(mn-mt)/np.linalg.norm(mt)),Lport_est_error_pct=float(100*np.linalg.norm(Lest-Lt)/np.linalg.norm(Lt)),iterations=niter,objective=cost,matrix_coefficients_pF=json.dumps(z[:6].tolist()),ground_correction_pF=json.dumps(z[6:].tolist()),gain_est=json.dumps(gain.tolist()))
                    rows.append(row)
        print(name,len(rows),'elapsed',round(time.time()-start,1),flush=True)
    with (OUT/'trials.csv').open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    result=dict(total_trials=len(rows),elapsed_s=time.time()-start,mag2_max_absolute_error_A=maxcheck,train_samples=len(TRAIN),summaries=a.summarize(rows))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    for r in result['summaries']:print({k:r[k] for k in ['epsL','epsG','Cx_error_pct_p95','Cd1_error_pct_p95','Cd2_error_pct_p95','physical_rate','pass','false_accept_count']})
if __name__=='__main__':main()
