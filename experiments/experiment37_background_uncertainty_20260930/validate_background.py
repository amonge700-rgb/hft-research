import joint_background as b
import csv,json,time,hashlib
import numpy as np
a=b.a;x=a.x;e=a.e
OUT=a.ROOT/'results_validation';OUT.mkdir(exist_ok=True)
CASES=[('L1_G10_R0',.01,.1,0),('L1_G10_R5',.01,.1,.05),('L5_G20_R5',.05,.2,.05),('L1_G50_R5',.01,.5,.05)]

def teacher_response(d,rs,zero=False):
    c=e.capacitance(d,np.zeros(5))*(0 if zero else 1)
    r=np.r_[np.full(4,.003*rs[0]),np.full(4,.003*rs[1])]
    w=2j*np.pi*e.FK
    z=np.diag(r)[None]+w[:,None,None]*d['L']
    yn=e.A[None]@np.linalg.solve(z,np.broadcast_to(e.A.T,(len(w),8,10)))+w[:,None,None]*c
    vv=np.fft.rfft(a.v)[:,1:len(w)+1].T
    yi=yn[:,e.INNER][:,:,e.INNER];yip=yn[:,e.INNER][:,:,e.PORT]
    vi=np.linalg.solve(yi,-yip@vv[:,:,None])
    ip=(yn[:,e.PORT][:,:,e.PORT]@vv[:,:,None]+yn[:,e.PORT][:,:,e.INNER]@vi)[:,:,0]
    ft=np.zeros((4,e.N//2+1),complex);ft[:,1:len(w)+1]=(ip@e.MODE.T).T
    return e.sensor(np.fft.irfft(ft,n=e.N))

def main():
    start=time.time();rows=[];maxcheck=0
    frozen={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.ROOT/'joint_background.py',a.ROOT/'validate_background.py']}
    (OUT/'frozen_code_hashes.json').write_text(json.dumps(frozen,indent=2))
    for index,name in enumerate(x.names):
        d=e.load_device(name);C,_,_=x.projected(d);truth,_,_=x.decompose(C);Lt=b.B.T@d['L']@b.B
        for seed in range(100,120):
            rng=np.random.default_rng(371000+index*1000+seed)
            ri=rng.uniform(-1,1,8);si=rng.uniform(-1,1,8);rt=rng.uniform(-1,1,2)
            gt=rng.normal(0,.001,(4,1));noise=rng.normal(size=(4,e.N))*e.NOISE[:,None]
            for tag,el,eg,er in CASES:
                rs=1+er*rt
                yt=teacher_response(d,rs);mt=b.mag2(Lt,.012*np.diag(rs));delta=yt-mt
                if seed==100:
                    chk=np.max(abs(teacher_response(d,rs,True)-mt));maxcheck=max(maxcheck,chk);assert chk<1e-7
                obs=yt*(1+gt)+noise
                scale=np.sqrt(1+el*ri);ln=d['L']*scale[:,None]*scale[None,:];dn=dict(d,L=ln)
                H=x.harmonic_map(dn);gg=np.zeros((10,10));gg[e.MAP,e.MAP]=d['ref']*(1+eg*si)
                Gn=H.T@gg@H;ground=x.capacitive(Gn,a.v)
                for jointR in [False,True]:
                    z,gain,Lest,pred,niter,cost=b.fit(obs,b.B.T@ln@b.B,ground,jointR)
                    cm=x.to_matrix(z[:6]);caps,ratios,_=x.decompose(cm);err=100*abs(caps/truth-1)
                    predcap=ground+np.einsum('ctk,k->ct',b.CAP,z)
                    held=100*np.linalg.norm((predcap-delta)[:,x.HOLD])/np.linalg.norm(delta[:,x.HOLD])
                    wrms=float(np.sqrt(np.mean(((pred-obs)[:,x.HOLD]/e.NOISE[:,None])**2)))
                    physical=bool(np.linalg.eigvalsh(cm).min()>0 and np.linalg.eigvalsh(Gn+np.diag(z[6:]*1e-12)).min()>=0 and max(abs(gain))<=.005)
                    rows.append(dict(device=name,seed=seed,case=tag,method='joint_L_R_G' if jointR else 'joint_L_G',Cx_error_pct=float(err[0]),Cd1_error_pct=float(err[1]),Cd2_error_pct=float(err[2]),held_cap_error_pct=float(held),held_measured_wrms=wrms,physical=physical,accepted=bool(physical and wrms<=1.3),Lport_error_pct=float(100*np.linalg.norm(Lest-Lt)/np.linalg.norm(Lt)),matrix_coefficients_pF=json.dumps(z[:6].tolist()),ground_correction_pF=json.dumps(z[6:].tolist()),gain_est=json.dumps(gain.tolist()),iterations=niter))
        print(name,len(rows),'elapsed',round(time.time()-start,1),flush=True)
    with (OUT/'trials.csv').open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summaries=[]
    for tag,*_ in CASES:
        for method in ['joint_L_G','joint_L_R_G']:
            r=[r for r in rows if r['case']==tag and r['method']==method]
            q=dict(case=tag,method=method,n=len(r),physical_rate=float(np.mean([t['physical'] for t in r])),accepted_rate=float(np.mean([t['accepted'] for t in r])))
            for key in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct','held_cap_error_pct','held_measured_wrms','Lport_error_pct']:q[key+'_p95']=float(np.percentile([t[key] for t in r],95))
            q['false_accept_count']=sum(t['accepted'] and max(t[k] for k in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct'])>10 for t in r)
            q['pass']=bool(q['physical_rate']>=.95 and all(q[k+'_p95']<=10 for k in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct','held_cap_error_pct']))
            summaries.append(q)
    result=dict(total_fits=len(rows),elapsed_s=time.time()-start,mag2_max_absolute_error_A=maxcheck,summaries=summaries)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
