from pathlib import Path
import importlib.util,csv,json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('e34',ROOT.parent/'experiment34_comsol_edge_physical_identification_20260928/run.py')
e=importlib.util.module_from_spec(sp);sp.loader.exec_module(e)
OUT=ROOT/'results_joint';OUT.mkdir(exist_ok=True)
with (e.DATA/'manifest.csv').open(encoding='utf-8-sig') as h:names=[r['sample_id'] for r in csv.DictReader(h)]
assert len(names)==12 and len(set(names))==12
# dP,dS,cP-cS -> terminals, with global common potential set to zero.
S=np.array([[.5,0,.5],[-.5,0,.5],[0,.5,-.5],[0,-.5,-.5]])
T=np.array([[1,-1,0,0],[0,0,1,-1],[.5,.5,-.5,-.5]])
PAIRS=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
BASE=[]
for i,j in PAIRS:
    b=np.zeros((3,3));b[i,j]=1;b[j,i]=1;BASE.append(b)
FIT=np.unique(e.WINDOWS.ravel());HOLD=np.unique(e.HOLD.ravel())

def harmonic_map(d):
    y=e.A@np.linalg.solve(d['L'],e.A.T)
    H=np.zeros((10,4));H[e.PORT]=np.eye(4)
    H[e.INNER]=-np.linalg.solve(y[np.ix_(e.INNER,e.INNER)],y[np.ix_(e.INNER,e.PORT)])
    assert np.max(abs(H@np.ones(4)-1))<1e-10
    return H

def projected(d):
    H=harmonic_map(d)
    allc=e.capacitance(d,np.zeros(5))
    g=np.zeros((10,10));g[e.MAP,e.MAP]=d['ref']
    Ct=H.T@(allc-g)@H
    return S.T@Ct@S,H.T@g@H,Ct

def decompose(C):
    cx=C[2,2];a=C[:2,2]/cx;R=C[:2,:2]-cx*np.outer(a,a)
    c1=R[0,0];k=R[0,1]/c1;c2=R[1,1]-R[0,1]**2/c1
    b=np.r_[a,1];q=np.array([1,k,0]);s=np.array([0,1,0])
    reconstructed=cx*np.outer(b,b)+c1*np.outer(q,q)+c2*np.outer(s,s)
    return np.array([cx,c1,c2]),np.r_[a,k],reconstructed

def capacitive(Ct,v):
    dv=np.fft.irfft(np.fft.rfft(v)*(2j*np.pi*e.F),n=e.N)
    return e.sensor(e.MODE@Ct@dv)

def to_matrix(x):return sum(b*value*1e-12 for b,value in zip(BASE,x))
def write_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    start=time.time();theory=[];trials=[];modelrows=[];rankrows=[]
    for index,name in enumerate(names):
        d=e.load_device(name);C,G,Ct=projected(d);truth,ratios,rec=decompose(C)
        truecx=e.totals(d,np.zeros(5))[2]*1e-12
        energy=np.linalg.norm(rec-C)/np.linalg.norm(C)
        assert energy<1e-10 and abs(C[2,2]/truecx-1)<1e-10 and min(truth)>0
        assert np.linalg.norm(T.T@C@T-Ct)/np.linalg.norm(Ct)<1e-10
        theory.append(dict(device=name,Cx_pF=truth[0]*1e12,Cd1_pF=truth[1]*1e12,Cd2_pF=truth[2]*1e12,ap=ratios[0],as_=ratios[1],k=ratios[2],energy_relative_error=energy))
        blank=dict(d,groups=[g*0 for g in d['groups']],ref=d['ref']*0)
        for volts in [2,48]:
            v=e.voltage(True)*(volts/2)
            magnetic=e.sensor(e.response(blank,np.zeros(5),v))
            total=e.sensor(e.response(d,np.zeros(5),v))
            delta=total-magnetic;ground=capacitive(G,v)
            basis=np.stack([capacitive(T.T@b@T*1e-12,v) for b in BASE],axis=-1)
            J=(basis[:,FIT,:]/e.NOISE[:,None,None]).reshape(-1,6)
            sv=np.linalg.svd(J,compute_uv=False)
            rankrows.append(dict(device=name,volts=volts,condition=float(sv[0]/sv[-1]),rank=int(np.linalg.matrix_rank(J))))
            pinv=np.linalg.pinv(J,rcond=1e-10)
            partial=C[2,2]*np.outer(np.r_[ratios[:2],1],np.r_[ratios[:2],1])
            for label,cm in [('coupling_only',partial),('symmetric_CM_DM',np.diag(np.diag(C))),('energy_complete',C)]:
                pred=capacitive(T.T@cm@T,v)+ground
                modelrows.append(dict(device=name,volts=volts,model=label,delta_current_error_pct=float(100*np.linalg.norm(pred-delta)/np.linalg.norm(delta)),DM_error_pct=float(100*np.linalg.norm(pred[:2]-delta[:2])/np.linalg.norm(delta[:2])),CM_error_pct=float(100*np.linalg.norm(pred[2:]-delta[2:])/np.linalg.norm(delta[2:]))))
            # Give the symmetric structural baseline its own best nonnegative fit.
            target0=((delta-ground)[:,FIT]/e.NOISE[:,None]).ravel()
            choices=[]
            for mask in range(8):
                active=[j for j in range(3) if mask&(1<<j)];z0=np.zeros(6)
                if active:z0[active]=np.linalg.lstsq(J[:,active],target0,rcond=None)[0]
                if min(z0)>=0:choices.append((np.linalg.norm(J@z0-target0),z0))
            z0=min(choices,key=lambda a:a[0])[1]
            pred=np.einsum('ctk,k->ct',basis,z0)+ground
            modelrows.append(dict(device=name,volts=volts,model='symmetric_bestfit',delta_current_error_pct=float(100*np.linalg.norm(pred-delta)/np.linalg.norm(delta)),DM_error_pct=float(100*np.linalg.norm(pred[:2]-delta[:2])/np.linalg.norm(delta[:2])),CM_error_pct=float(100*np.linalg.norm(pred[2:]-delta[2:])/np.linalg.norm(delta[2:]))))
            for scene in ['noiseless','noise','noise_gain','noise_joint','noise_gain_joint']:
                for seed in range(1 if scene=='noiseless' else 20):
                    rng=np.random.default_rng(index*1000+seed)
                    obs=total.copy()
                    if 'gain' in scene:obs*=1+rng.normal(0,.001,(4,1))
                    if scene!='noiseless':obs+=rng.normal(size=obs.shape)*e.NOISE[:,None]
                    target=obs-magnetic-ground
                    z=pinv@(target[:,FIT]/e.NOISE[:,None]).ravel()
                    gain=np.zeros(4)
                    if scene.endswith('joint'):
                        # Estimate gain from the same observed currents, never from injected values.
                        for iteration in range(5):
                            unscaled=magnetic+ground+np.einsum('ctk,k->ct',basis,z)
                            predicted_measured=unscaled*(1+gain[:,None])
                            jc=basis[:,FIT,:]*(1+gain[:,None,None])
                            jg=np.zeros((4,len(FIT),4))
                            for c in range(4):jg[c,:,c]=unscaled[c,FIT]
                            jj=(np.concatenate([jc,jg],axis=2)/e.NOISE[:,None,None]).reshape(-1,10)
                            rr=((obs-predicted_measured)[:,FIT]/e.NOISE[:,None]).ravel()
                            scale=np.linalg.norm(jj,axis=0)
                            step=np.linalg.lstsq(jj/scale,rr,rcond=1e-10)[0]/scale
                            z+=step[:6];gain+=step[6:]
                    estimate=to_matrix(z)
                    caps,est_ratios,_=decompose(estimate)
                    valid=bool(np.linalg.eigvalsh(estimate).min()>0 and min(caps)>0 and max(abs(gain))<=.005)
                    predicted=np.einsum('ctk,k->ct',basis,z)+ground
                    held=100*np.linalg.norm((predicted-delta)[:,HOLD])/np.linalg.norm(delta[:,HOLD])
                    errors=100*abs(caps/truth-1)
                    trials.append(dict(device=name,volts=volts,scene=scene,seed=seed,Cx_error_pct=errors[0],Cd1_error_pct=errors[1],Cd2_error_pct=errors[2],physical=valid,heldout_delta_error_pct=held,Cx_est_pF=caps[0]*1e12,Cd1_est_pF=caps[1]*1e12,Cd2_est_pF=caps[2]*1e12,max_abs_estimated_gain=float(max(abs(gain))),ap_est=est_ratios[0],as_est=est_ratios[1],k_est=est_ratios[2],matrix_coefficients_pF=json.dumps(z.tolist()),estimated_gain=json.dumps(gain.tolist())))
            # Structural control: constant CM carries no Cx column in this static family.
            if index==0 and volts==2:
                vf=e.voltage(False)
                bf=np.stack([capacitive(T.T@b@T*1e-12,vf) for b in BASE],axis=-1)
                jf=(bf[:,FIT,:]/e.NOISE[:,None,None]).reshape(-1,6)
                singular=np.linalg.svd(jf,compute_uv=False)
                (OUT/'constant_cm_rank.json').write_text(json.dumps(dict(rank=int(np.linalg.matrix_rank(jf)),singular=singular.tolist()),indent=2))
        print(name,'caps_pF',np.round(truth*1e12,3),'elapsed',round(time.time()-start,2),flush=True)
    write_csv('theory.csv',theory);write_csv('trials.csv',trials);write_csv('model_errors.csv',modelrows);write_csv('ranks.csv',rankrows)
    summaries=[]
    for volts in [2,48]:
        for scene in ['noiseless','noise','noise_gain','noise_joint','noise_gain_joint']:
            r=[r for r in trials if r['volts']==volts and r['scene']==scene]
            entry=dict(volts=volts,scene=scene,n=len(r),physical_rate=float(np.mean([a['physical'] for a in r])))
            for key in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct','heldout_delta_error_pct']:entry[key+'_p95']=float(np.percentile([a[key] for a in r],95))
            entry['pass']=bool(entry['physical_rate']>=.95 and all(entry[key+'_p95']<=10 for key in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct','heldout_delta_error_pct']))
            summaries.append(entry)
    summary=dict(summaries=summaries,total_trials=len(trials),elapsed_s=time.time()-start,max_energy_error=max(r['energy_relative_error'] for r in theory))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
