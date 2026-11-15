from pathlib import Path
import importlib.util,csv,json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('exp36',ROOT.parent/'experiment36_energy_complete_capacitance_topology_20260930/run.py')
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
e=x.e
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
EL=[0,.0001,.001,.01];EG=[0,.01,.05,.1]
v=e.voltage(True)*24
basis=np.stack([x.capacitive(x.T.T@b@x.T*1e-12,v) for b in x.BASE],axis=-1)
J0=(basis[:,x.FIT,:]/e.NOISE[:,None,None]).reshape(-1,6)
PINV=np.linalg.pinv(J0,rcond=1e-10)

def magnetic(d):
    blank=dict(d,groups=[g*0 for g in d['groups']],ref=d['ref']*0)
    return e.sensor(e.response(blank,np.zeros(5),v))

def estimate(obs,mag,ground):
    z=PINV@((obs-mag-ground)[:,x.FIT]/e.NOISE[:,None]).ravel()
    gain=np.zeros(4)
    for _ in range(5):
        unscaled=mag+ground+np.einsum('ctk,k->ct',basis,z)
        predicted=unscaled*(1+gain[:,None])
        jc=basis[:,x.FIT,:]*(1+gain[:,None,None]);jg=np.zeros((4,len(x.FIT),4))
        for c in range(4):jg[c,:,c]=unscaled[c,x.FIT]
        jj=(np.concatenate([jc,jg],axis=2)/e.NOISE[:,None,None]).reshape(-1,10)
        rr=((obs-predicted)[:,x.FIT]/e.NOISE[:,None]).ravel()
        scale=np.maximum(np.linalg.norm(jj,axis=0),1e-30)
        step=np.linalg.lstsq(jj/scale,rr,rcond=1e-10)[0]/scale
        z+=step[:6];gain+=step[6:]
    unscaled=mag+ground+np.einsum('ctk,k->ct',basis,z)
    return z,gain,unscaled*(1+gain[:,None])

def summarize(rows):
    out=[]
    for el in EL:
        for eg in EG:
            r=[r for r in rows if r['epsL']==el and r['epsG']==eg]
            a=dict(epsL=el,epsG=eg,n=len(r),physical_rate=float(np.mean([t['physical'] for t in r])),accepted_rate=float(np.mean([t['accepted'] for t in r])))
            for key in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct','held_cap_error_pct','held_measured_wrms','magnetic_background_error_pct']:
                a[key+'_p95']=float(np.percentile([t[key] for t in r],95))
            a['false_accept_count']=sum(t['accepted'] and max(t[k] for k in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct'])>10 for t in r)
            a['accepted_count']=sum(t['accepted'] for t in r)
            a['pass']=bool(a['physical_rate']>=.95 and all(a[k+'_p95']<=10 for k in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct','held_cap_error_pct']))
            out.append(a)
    return out

def main():
    start=time.time();rows=[]
    for index,name in enumerate(x.names):
        d=e.load_device(name);C,G,_=x.projected(d);truth,_,_=x.decompose(C)
        mt=magnetic(d);yt=e.sensor(e.response(d,np.zeros(5),v));delta=yt-mt
        for seed in range(10):
            rng=np.random.default_rng(370000+index*100+seed)
            ri=rng.uniform(-1,1,8);si=rng.uniform(-1,1,8)
            gain_true=rng.normal(0,.001,(4,1));noise=rng.normal(size=yt.shape)*e.NOISE[:,None]
            obs=yt*(1+gain_true)+noise
            for el in EL:
                scale=np.sqrt(1+el*ri)
                ln=d['L']*scale[:,None]*scale[None,:]
                assert np.linalg.eigvalsh(ln).min()>0
                dn=dict(d,L=ln);mn=magnetic(dn);H=x.harmonic_map(dn)
                magerr=100*np.linalg.norm(mn-mt)/np.linalg.norm(mt)
                for eg in EG:
                    ref=d['ref']*(1+eg*si);gn=np.zeros((10,10));gn[e.MAP,e.MAP]=ref
                    ground=x.capacitive(H.T@gn@H,v)
                    z,gain,pred=estimate(obs,mn,ground)
                    cm=x.to_matrix(z);caps,ratios,_=x.decompose(cm)
                    errors=100*abs(caps/truth-1)
                    predcap=ground+np.einsum('ctk,k->ct',basis,z)
                    held=100*np.linalg.norm((predcap-delta)[:,x.HOLD])/np.linalg.norm(delta[:,x.HOLD])
                    wrms=float(np.sqrt(np.mean(((pred-obs)[:,x.HOLD]/e.NOISE[:,None])**2)))
                    physical=bool(np.linalg.eigvalsh(cm).min()>0 and max(abs(gain))<=.005)
                    row=dict(device=name,seed=seed,epsL=el,epsG=eg,Cx_error_pct=float(errors[0]),Cd1_error_pct=float(errors[1]),Cd2_error_pct=float(errors[2]),held_cap_error_pct=float(held),held_measured_wrms=wrms,physical=physical,accepted=bool(physical and wrms<=1.3),magnetic_background_error_pct=float(magerr),matrix_coefficients_pF=json.dumps(z.tolist()),gain_est=json.dumps(gain.tolist()),L_direction=json.dumps(ri.tolist()),ground_direction=json.dumps(si.tolist()))
                    rows.append(row)
        print(name,'complete',len(rows),'elapsed_s',round(time.time()-start,1),flush=True)
    with (OUT/'trials.csv').open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    result=dict(total_trials=len(rows),elapsed_s=time.time()-start,summaries=summarize(rows))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    for r in result['summaries']:print({k:r[k] for k in ['epsL','epsG','Cx_error_pct_p95','Cd1_error_pct_p95','Cd2_error_pct_p95','pass','false_accept_count']})
if __name__=='__main__':main()
