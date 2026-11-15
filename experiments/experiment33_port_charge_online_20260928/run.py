from pathlib import Path
import json,csv,time
import numpy as np

ROOT=Path(__file__).resolve().parent
DT=5e-9; F=20e3; N=int(round(1/F/DT)); T=np.arange(N)*DT
RP=.4; RS=.3

def filt(x,tau):
    if tau==0:return x.copy()
    al=np.exp(-DT/tau)
    h=(1-al)/(1-al*np.exp(-2j*np.pi*np.fft.rfftfreq(N)))
    return np.fft.irfft(np.fft.rfft(x,axis=-1)*h,n=N,axis=-1)

def bridge(phase,volts,tr):
    return volts*np.tanh(np.sin(2*np.pi*F*T-phase)/(2*np.pi*F*tr/2.197))

def stamp(c):
    C=np.zeros((4,4))
    for k,(i,j) in enumerate([(0,1),(2,3),(0,2),(0,3),(1,2),(1,3)]):
        v=c[k]*1e-12; C[i,i]+=v;C[j,j]+=v;C[i,j]-=v;C[j,i]-=v
    C+=np.diag(np.array(c[6:])*1e-12)
    return C

def teacher(case):
    total=120. if case!='cap_change' else 156.
    k=total*np.array([.45,.25,.20,.10])
    if case=='shape_change':k+=np.array([20.,-10.,-10.,0.])
    # invisible common cross-capacitance increase, compensated by intrawinding C
    pp,ss=80.,110.
    if case=='invisible_change':k+=10.;pp-=10.;ss-=10.
    ground=np.array([40.,30.,50.,35.])
    if case=='ground_change':ground+=np.array([20.,0.,0.,15.])
    vp=bridge(0,48,60e-9);vs=bridge(np.deg2rad(20),40,80e-9)
    V=np.array([vp/2,-vp/2,vs/2,-vs/2])
    C=stamp([pp,ss,*k,*ground]); q=C@V
    # Independent branch-stamped teacher; causal dispersive charge response.
    ic=(q-np.roll(q,1,axis=1))/DT
    ic=filt(ic,4e-9)
    drive=vp-vs; il=np.cumsum(drive)*DT/30e-6;il-=il.mean()
    physical=ic+np.array([il,-il,-il,il])
    net=np.array([physical[0]+physical[1],physical[2]+physical[3]])
    if case=='magnetic_leak':net+=.002*np.array([il,-il])
    if case=='coss_pickup':
        # Bridge current outside measurement plane, imperfectly coupled into sensor.
        qoss=300e-12*vp+100e-12*48*np.tanh(vp/48)
        net[0]+=.05*(qoss-np.roll(qoss,1))/DT
    a=(k[0]+k[1]-k[2]-k[3])/2;b=(k[0]+k[2]-k[1]-k[3])/2
    return np.array([vp,vs]),net,np.array([a,b,ground[0]-ground[1],ground[2]-ground[3]]),k.sum()

def measured(v,i,rng,cycles):
    # Voltage/current channels matched at 20 MHz after calibration, with residuals.
    tau=1/(2*np.pi*20e6)
    vm=filt(v,tau); im=filt(i,tau)
    for arr in [vm,im]:
        for j in range(2):
            delay=rng.normal(0,.5e-9)/DT
            x=np.arange(N)
            arr[j]=np.interp((x-delay)%N,x,arr[j],period=N)*(1+rng.normal(0,.003))
    vm+=rng.normal(0,.02/np.sqrt(cycles),vm.shape)
    im+=rng.normal(0,.0005/np.sqrt(cycles),im.shape)
    # Coherent baseline does not average away; removed by pre-edge median.
    im+=rng.normal(0,20e-6,(2,1))
    return vm,im

def event(v,i,center):
    offsets=np.arange(-120,161);ids=(center+offsets)%N
    vv=v[:,ids];ii=i[:,ids]
    baseline=np.median(ii[:,:45],axis=1,keepdims=True)
    q=np.cumsum(ii-baseline,axis=1)*DT
    q-=q[:,[45]];dv=vv-vv[:,[45]]
    take=np.arange(65,len(ids),5)
    x,y=dv[:,take];qp,qs=q[:,take]*1e12
    A=np.vstack([np.stack([x,-y,x/2,np.zeros_like(x)],axis=1),
                 np.stack([-x,y,np.zeros_like(x),y/2],axis=1)])
    return A,np.r_[qp,qs]

def fit(v,i,mode):
    c2=int(round((20/360)/F/DT))
    centers=[0] if mode=='single_primary' else [0,c2]
    parts=[event(v,i,c) for c in centers]
    A=np.vstack([p[0] for p in parts]);q=np.concatenate([p[1] for p in parts])
    theta=np.linalg.lstsq(A,q,rcond=1e-8)[0]
    cond=np.linalg.cond(A)
    av,qv=zip(*[event(v,i,c) for c in [N//2,(c2+N//2)%N]])
    av=np.vstack(av);qv=np.concatenate(qv)
    pred=np.linalg.norm(av@theta-qv)/max(np.linalg.norm(qv),1e-15)
    ca=2*theta[0]/RP;cb=2*theta[1]/RS;ct=(ca+cb)/2
    mismatch=abs(ca-cb)/max((abs(ca)+abs(cb))/2,1e-12)
    accept=bool(cond<100 and mismatch<.15 and pred<.10 and ct>0)
    return theta,ct,pred,cond,mismatch,accept

def tests():
    v,i,th,ct=teacher('nominal'); _,ij,_,ctj=teacher('invisible_change')
    assert np.max(abs(i-ij))<1e-12 and ctj==ct+40
    ideal=np.array([(th[0]+th[2]/2)*(v[0]-np.roll(v[0],1))/DT-th[1]*(v[1]-np.roll(v[1],1))/DT,
                   -th[0]*(v[0]-np.roll(v[0],1))/DT+(th[1]+th[3]/2)*(v[1]-np.roll(v[1],1))/DT])*1e-12
    assert np.max(abs(filt(ideal,4e-9)-i))<1e-12
    est,*_=fit(v,ideal,'one_period')
    assert np.max(abs(est-th))<1e-6
    return {'independent_stamp_vs_modal_identity':True,'invisible_network_counterexample':True,'noiseless_charge_recovery':True}

def main():
    start=time.perf_counter(); checks=tests(); rows=[]
    for case in ['nominal','cap_change','ground_change','shape_change','invisible_change','magnetic_leak','coss_pickup']:
        v,i,truth,ct=teacher(case)
        for mode,cycles in [('single_primary',1),('one_period',1),('average64',64)]:
            for seed in range(100):
                vm,im=measured(v,i,np.random.default_rng(seed),cycles)
                th,est,pred,cond,mis,accept=fit(vm,im,mode)
                row=dict(case=case,mode=mode,seed=seed,cycles=cycles,true_C=ct,estimated_C=est,
                    C_error=abs(est-ct)/ct,prediction_error=pred,condition=cond,ratio_mismatch=mis,accepted=accept,
                    ab_nrmse=np.linalg.norm(th[:2]-truth[:2])/np.linalg.norm(truth[:2]))
                for j,key in enumerate(['a','b','gp','gs']):row[key]=th[j];row['true_'+key]=truth[j]
                rows.append(row)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    with (out/'trials.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for case in dict.fromkeys(r['case'] for r in rows):
        for mode in ['single_primary','one_period','average64']:
            rr=[r for r in rows if r['case']==case and r['mode']==mode]
            s=dict(case=case,mode=mode,acceptance=float(np.mean([r['accepted'] for r in rr])))
            for key in ['C_error','ab_nrmse','prediction_error','estimated_C','condition']:
                s[key+'_median']=float(np.median([r[key] for r in rr]));s[key+'_p95']=float(np.quantile([r[key] for r in rr],.95))
            s['pass']=bool(s['C_error_median']<=.05 and s['C_error_p95']<=.1 and s['ab_nrmse_p95']<=.1 and s['prediction_error_p95']<=.1 and s['acceptance']>=.9)
            summary.append(s)
    false_updates=[]
    v,i,truth,ct=teacher('nominal')
    for seed in range(100):
        c1=fit(*measured(v,i,np.random.default_rng(seed),64),'average64')[1]
        c2=fit(*measured(v,i,np.random.default_rng(seed+10000),64),'average64')[1]
        false_updates.append(abs(c2-c1)/abs(c1)>.10)
    vm,im=measured(v,i,np.random.default_rng(9000),64)
    np.savez_compressed(out/'representative_signals.npz',time=T,voltage_true=v,current_true=i,voltage_measured=vm,current_measured=im,theta=truth)
    (out/'summary.json').write_text(json.dumps({'tests':checks,'settings':{'dt':DT,'frequency':F,'trials':len(rows),'update_latency_64cycles_s':64/F,'total_runtime_s':time.perf_counter()-start,'false_update_rate_100_pairs':float(np.mean(false_updates)),'averaging_assumption':'independent per-cycle white noise: variance divided by 64; coherent gain/delay errors do not average'},'groups':summary},indent=2),encoding='utf-8')
    for s in summary:print(s['case'],s['mode'],'Cmed',round(s['C_error_median'],4),'Cp95',round(s['C_error_p95'],4),'pred',round(s['prediction_error_p95'],4),'accept',s['acceptance'],'pass',s['pass'])

if __name__=='__main__':main()
