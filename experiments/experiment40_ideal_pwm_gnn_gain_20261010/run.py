from pathlib import Path
import importlib.util, csv, json, time, argparse, hashlib
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SOURCE=ROOT.parent/'experiment39_wf1_wf3_pwm_bridge_20261009/run.py'
spec=importlib.util.spec_from_file_location('bridge',SOURCE)
r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
B=r.bases()['task']; SCALE=np.r_[np.full(7,.1),.05,np.full(4,.001)]
BOUND=np.r_[np.full(7,.3),.2,np.full(4,.01)]
NAMES=[x['sample_id'] for x in csv.DictReader((r.e.DATA/'manifest.csv').open(encoding='utf-8-sig'))]
SUB=np.arange(len(r.FIT))[::4]

def nominal_graph(d):
    mutual=sum(d['groups']); cscale=1e-11; lscale=1e-6
    node=np.column_stack([np.repeat([-1.,1.],4),np.tile(np.linspace(-1,1,4),2),
                          np.log1p(d['ref']/cscale),np.log1p(mutual.sum(1)/cscale),
                          np.log1p(np.diag(d['L'])/lscale)])
    edge=np.zeros((8,8,5)); edge[:,:,0]=np.log1p(mutual/cscale)
    edge[:,:,1]=np.arcsinh(d['L']/lscale)
    for k,(i,j) in enumerate(r.PAIRS): edge[i,j,2:]=edge[j,i,2:]=B[k]
    np.fill_diagonal(edge[:,:,0],0)
    return node.astype('float32'),edge.astype('float32')

def context(d,skew):
    v=24*r.e.voltage(skew); y=r.wave(d,np.zeros(12),B,v)
    j=r.jac(d,np.zeros(12),B,v)[:,r.FIT,:].reshape(-1,12)
    u,_,_=np.linalg.svd(j,full_matrices=False)
    return v,y,j,u

def features(obs,y,j,skew):
    a=((obs-y)/r.e.NOISE[:,None])[:,r.FIT]
    return np.r_[linear_init(j,obs,y)/SCALE,a[:,SUB].ravel(),float(skew)].astype('float32')

def dataset():
    tic=time.perf_counter(); xs=[]; nodes=[]; edges=[]; labels=[]; gids=[]; skews=[]; states=[]; observations=[]
    for gid in range(12):
        d=r.e.load_device(NAMES[gid]); node,edge=nominal_graph(d)
        contexts={s:context(d,s) for s in (False,True)}
        count=256 if gid<8 else (64 if gid<10 else 12)
        for state in range(count):
            rng=np.random.default_rng(400000+gid*1000+state)
            z=np.r_[rng.uniform(-.1,.1,7),rng.uniform(-.05,.05),rng.normal(0,.001,4)]
            for skew in (False,True):
                v,y,j,_=contexts[skew]; obs=r.wave(d,z,B,v)+rng.normal(size=y.shape)*r.e.NOISE[:,None]
                xs.append(features(obs,y,j,skew)); nodes.append(node); edges.append(edge)
                labels.append(z); gids.append(gid); skews.append(skew); states.append(state)
                if gid>=10: observations.append(obs.astype('float64'))
        print('data graph',gid,'states',count,flush=True)
    np.savez_compressed(OUT/'dataset.npz',x=np.array(xs),node=np.array(nodes),edge=np.array(edges),
        z=np.array(labels),gid=np.array(gids),skew=np.array(skews),state=np.array(states),test_obs=np.array(observations))
    (OUT/'dataset_meta.json').write_text(json.dumps(dict(seed_rule='400000+1000*graph+state',
        split=dict(train=list(range(8)),validation=[8,9],test=[10,11]),samples=len(xs),
        runtime_seconds=time.perf_counter()-tic,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()),indent=2),encoding='utf-8')

class GNN(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.wave=nn.Sequential(nn.Linear(features,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.node=nn.Sequential(nn.Linear(5,32),nn.SiLU())
        self.msg=nn.ModuleList([nn.Sequential(nn.Linear(69,32),nn.SiLU(),nn.Linear(32,32)) for _ in range(2)])
        self.update=nn.ModuleList([nn.Sequential(nn.Linear(64,32),nn.SiLU()) for _ in range(2)])
        self.head=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,12))
    def forward(self,x,n,e):
        h=self.node(n)
        for msg,update in zip(self.msg,self.update):
            a=h[:,:,None,:].expand(-1,-1,8,-1); b=h[:,None,:,:].expand(-1,8,-1,-1)
            m=msg(torch.cat([a,b,e],-1)).mean(2)
            h=h+update(torch.cat([h,m],-1))
        return self.head(torch.cat([self.wave(x),h.mean(1)],-1))

class MLP(nn.Module):
    def __init__(self,features):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features+360,112),nn.SiLU(),nn.Linear(112,128),nn.SiLU(),
                               nn.Linear(128,64),nn.SiLU(),nn.Linear(64,12))
    def forward(self,x,n,e): return self.net(torch.cat([x,n.flatten(1),e.flatten(1)],1))

def train():
    tic=time.perf_counter(); torch.set_num_threads(4)
    data=np.load(OUT/'dataset.npz'); train=data['gid']<8; valid=(data['gid']>=8)&(data['gid']<10); test=data['gid']>=10
    mean=data['x'][train].mean(0); std=np.maximum(data['x'][train].std(0),1e-5)
    np.savez(OUT/'normalization.npz',mean=mean,std=std)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x=torch.tensor((data['x']-mean)/std,device=device); n=torch.tensor(data['node'],device=device); e=torch.tensor(data['edge'],device=device)
    y=torch.tensor(data['z']/SCALE,dtype=torch.float32,device=device)
    tr=torch.tensor(np.flatnonzero(train),device=device); va=torch.tensor(np.flatnonzero(valid),device=device)
    te=torch.tensor(np.flatnonzero(test),device=device); results=[]; predictions={}; invariance=[]
    for kind,cls in [('mlp',MLP),('gnn',GNN)]:
        pred=[]
        for seed in (401,402,403):
            torch.manual_seed(seed); model=cls(x.shape[1]).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
            best=float('inf'); checkpoint=None; stale=0; history=[]
            for epoch in range(250):
                model.train(); ids=tr[torch.randperm(len(tr),device=device)]
                for batch in ids.split(256):
                    output=model(x[batch],n[batch],e[batch]); loss=((output-y[batch])**2).mean()
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
                model.eval()
                with torch.no_grad(): vl=float(((model(x[va],n[va],e[va])-y[va])**2).mean())
                history.append(vl)
                if vl<best-1e-6:
                    best=vl; checkpoint={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
                else: stale+=1
                if epoch%50==0: print('train',kind,seed,epoch,'val',vl,flush=True)
                if stale>=40: break
            model.load_state_dict(checkpoint); model.eval()
            with torch.no_grad():
                p=model(x[te],n[te],e[te]).cpu().numpy()*SCALE; pred.append(p)
                if kind=='gnn':
                    perm=torch.tensor([5,2,7,0,4,1,6,3],device=device)
                    a=model(x[te],n[te][:,perm],e[te][:,perm][:,:,perm]).cpu().numpy()*SCALE
                    err=float(np.max(abs(a-p))); assert err<1e-6; invariance.append(err)
                for _ in range(5): model(x[te[:1]],n[te[:1]],e[te[:1]])
                if device=='cuda': torch.cuda.synchronize()
                clock=time.perf_counter()
                for _ in range(50): model(x[te[:1]],n[te[:1]],e[te[:1]])
                if device=='cuda': torch.cuda.synchronize()
                inference_seconds=(time.perf_counter()-clock)/50
            torch.save(dict(state_dict=checkpoint,kind=kind,features=x.shape[1],seed=seed),OUT/f'{kind}_{seed}.pt')
            results.append(dict(kind=kind,seed=seed,epochs=epoch+1,best_validation_scaled_mse=best,
                parameters=sum(p.numel() for p in model.parameters()),history=history,
                single_sample_inference_seconds=inference_seconds))
        predictions[kind]=np.clip(np.mean(pred,0),-BOUND,BOUND)
        predictions[kind+'_seeds']=np.array(pred)
    np.savez(OUT/'predictions.npz',**predictions)
    (OUT/'training.json').write_text(json.dumps(dict(models=results,gnn_permutation_max_error=max(invariance),
        device=device,runtime_seconds=time.perf_counter()-tic),indent=2),encoding='utf-8')

def physical_tasks(d,z,v):
    c,l=r.matrices(d,z,B); w=2j*np.pi*r.e.FK
    zz=np.eye(8)[None]*.003*np.exp(z[7])+w[:,None,None]*l
    yn=r.e.A[None]@np.linalg.solve(zz,np.broadcast_to(r.e.A.T,(len(w),8,10)))+w[:,None,None]*c
    vv=np.fft.rfft(v)[:,1:len(w)+1].T
    vi=np.linalg.solve(yn[:,r.e.INNER][:,:,r.e.INNER],-(yn[:,r.e.INNER][:,:,r.e.PORT]@vv[:,:,None]))[:,:,0]
    vf=np.zeros((len(w),10),complex); vf[:,r.e.PORT]=vv; vf[:,r.e.INNER]=vi
    iv=np.zeros((6,r.e.N//2+1),complex); iv[:,1:len(w)+1]=vi.T
    dv=[]
    for i,j in r.PAIRS:
        ii,jj=r.e.MAP[i],r.e.MAP[j]
        dv.append((-c[ii,jj])*w*(vf[:,ii]-vf[:,jj]))
    ft=np.zeros((16,r.e.N//2+1),complex); ft[:,1:len(w)+1]=np.array(dv)
    return np.fft.irfft(iv,n=r.e.N),np.fft.irfft(ft,n=r.e.N)

def linear_init(j,obs,y):
    residual=((obs-y)/r.e.NOISE[:,None])[:,r.FIT].ravel()
    p=np.zeros((4,12)); p[:,8:]=np.eye(4)/.001
    a=np.vstack([j,p]); residual=np.r_[residual,np.zeros(4)]
    scale=np.maximum(np.linalg.norm(a,axis=0),1e-20); a=a/scale
    z=np.linalg.solve(a.T@a+1e-5*np.eye(12),a.T@residual)/scale
    return np.clip(z,-BOUND,BOUND)

def optimize(d,v,obs,start,budget,target_prior=None):
    tic=time.perf_counter(); z=start.copy(); calls=0; damping=1e-5; reason='budget'; accepted=0
    def wave(z):
        nonlocal calls
        calls+=1; return r.wave(d,z,B,v)
    def residual(z):
        base=np.r_[((obs-wave(z))/r.e.NOISE[:,None])[:,r.FIT].ravel(),-z[8:]/.001]
        if target_prior is not None:
            center,sigma=target_prior; base=np.r_[base,(center-z[:3])/sigma]
        return base
    rr=residual(z)
    for it in range(budget):
        cols=[]
        for k in range(12):
            a=z.copy(); b=z.copy(); a[k]+=1e-4; b[k]-=1e-4
            cols.append((((wave(a)-wave(b))/r.e.NOISE[:,None])[:,r.FIT]/2e-4).ravel())
        j=np.column_stack(cols); p=np.zeros((4,12)); p[:,8:]=np.eye(4)/.001; j=np.vstack([j,p])
        if target_prior is not None:
            p=np.zeros((3,12)); p[:,:3]=np.diag(1/target_prior[1]); j=np.vstack([j,p])
        scale=np.maximum(np.linalg.norm(j,axis=0),1e-20); a=j/scale; gradient=a.T@rr
        if np.max(abs(gradient))<1e-5: reason='gradient'; break
        moved=False; old=float(rr@rr)
        for attempt in range(5):
            step=np.linalg.solve(a.T@a+damping*np.eye(12),gradient)/scale
            for alpha in (1.,.3,.1,.03):
                zn=np.clip(z+alpha*step,-BOUND,BOUND); rn=residual(zn)
                if rn@rn<rr@rr:
                    z,rr=zn,rn; moved=True; accepted+=1; damping=max(1e-9,damping*.3); break
            if moved: break
            damping*=10
        if not moved: reason='stalled'; break
        if np.linalg.norm(alpha*step)<1e-7: reason='step'; break
        if old-float(rr@rr)<1e-7*max(1,old): reason='relative_cost'; break
    return z,dict(cost=float(rr@rr),iterations=it+1,accepted=accepted,stop=reason,forward_calls=calls,
                  seconds=time.perf_counter()-tic,target_boundary=bool(np.any(abs(z[:3])>.2999)))

def metrics(d,z,truth,v,obs,true_tasks):
    uv,ic=physical_tasks(d,z,v); tuv,tic=true_tasks
    pred=r.wave(d,z,B,v)
    return dict(target_rmse=float(np.sqrt(np.mean((z[:3]-truth[:3])**2))),
        internal_voltage_nrmse=float(np.linalg.norm(uv-tuv)/np.linalg.norm(tuv)),
        edge_current_nrmse=float(np.linalg.norm(ic-tic)/np.linalg.norm(tic)),
        falling_wrms=float(np.sqrt(np.mean((((pred-obs)/r.e.NOISE[:,None])[:,r.HOLD])**2))),
        estimate=z.tolist())

def evaluate():
    tic=time.perf_counter(); data=np.load(OUT/'dataset.npz'); pred=np.load(OUT/'predictions.npz'); ids=np.flatnonzero(data['gid']>=10)
    rows=[]; contexts={}; devices={}
    for gid in (10,11):
        devices[gid]=r.e.load_device(NAMES[gid])
        for skew in (False,True): contexts[(gid,skew)]=context(devices[gid],skew)
    for case,idx in enumerate(ids):
        gid=int(data['gid'][idx]); skew=bool(data['skew'][idx]); state=int(data['state'][idx]); truth=data['z'][idx]; obs=data['test_obs'][case]
        d=devices[gid]; v,y,j,u=contexts[(gid,skew)]; tasks=physical_tasks(d,truth,v)
        starts={'zero':np.zeros(12),'linear':linear_init(j,obs,y),'mlp':pred['mlp'][case],'gnn':pred['gnn'][case]}
        for method,start in starts.items():
            rows.append(dict(graph=gid,skew=skew,state=state,method=method,budget=0,**metrics(d,start,truth,v,obs,tasks)))
            for budget in (8,80):
                z,diag=optimize(d,v,obs,start,budget)
                rows.append(dict(graph=gid,skew=skew,state=state,method=method,budget=budget,**diag,**metrics(d,z,truth,v,obs,tasks)))
        # Training-seed variability is measured on direct predictions, without
        # pretending the seeds are independent new test devices.
        for method in ('mlp','gnn'):
            for seed_index in range(3):
                z=np.clip(pred[method+'_seeds'][seed_index,case],-BOUND,BOUND)
                rows.append(dict(graph=gid,skew=skew,state=state,method=method+'_seed'+str(seed_index),budget=0,
                    **metrics(d,z,truth,v,obs,tasks)))
        (OUT/'cases.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print('test',case+1,'/',len(ids),'graph',gid,'skew',skew,flush=True)
    (OUT/'evaluation_meta.json').write_text(json.dumps(dict(cases=len(ids),runtime_seconds=time.perf_counter()-tic),indent=2),encoding='utf-8')
    summarize(rows)

def summarize(rows=None):
    if rows is None: rows=json.loads((OUT/'cases.json').read_text(encoding='utf-8'))
    summary=[]; comparisons=[]; keys=('target_rmse','internal_voltage_nrmse','edge_current_nrmse','falling_wrms','forward_calls','seconds','cost')
    for skew in (False,True):
        for budget in (0,8,80):
            for method in ('zero','linear','mlp','gnn'):
                a=[x for x in rows if x['skew']==skew and x['budget']==budget and x['method']==method]
                summary.append(dict(skew=skew,budget=budget,method=method,cases=len(a),
                    means={k:float(np.mean([x[k] for x in a])) for k in keys if k in a[0]},
                    budget_stop_rate=float(np.mean([x.get('stop')=='budget' for x in a]))))
            for control in ('zero','linear','mlp'):
                a=sorted([x for x in rows if x['skew']==skew and x['budget']==budget and x['method']=='gnn'],key=lambda x:(x['graph'],x['state']))
                b=sorted([x for x in rows if x['skew']==skew and x['budget']==budget and x['method']==control],key=lambda x:(x['graph'],x['state']))
                assert [(x['graph'],x['state']) for x in a]==[(x['graph'],x['state']) for x in b]
                for key in ('target_rmse','edge_current_nrmse','forward_calls'):
                    if key not in a[0]: continue
                    aa=np.array([x[key] for x in a]); bb=np.array([x[key] for x in b]); delta=aa-bb
                    rng=np.random.default_rng(4001); boot=delta[rng.integers(0,len(delta),(4000,len(delta)))].mean(1)
                    comparisons.append(dict(skew=skew,budget=budget,control=control,metric=key,
                        relative_mean_gain=float(1-aa.mean()/max(bb.mean(),1e-30)),
                        paired_mean_difference=float(delta.mean()),paired_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(),
                        win_fraction=float(np.mean(aa<bb))))
    result=dict(experiment='EXP-040',summary=summary,gnn_comparisons=comparisons,
                bootstrap_scope='case resampling conditional on two test geometries; not geometry population inference')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('summary written',flush=True)

def prior_evaluate():
    tic=time.perf_counter(); torch.set_num_threads(4)
    data=np.load(OUT/'dataset.npz'); norm=np.load(OUT/'normalization.npz'); predictions=np.load(OUT/'predictions.npz')
    valid=(data['gid']>=8)&(data['gid']<10); test_ids=np.flatnonzero(data['gid']>=10)
    x=torch.tensor((data['x'][valid]-norm['mean'])/norm['std']); n=torch.tensor(data['node'][valid]); e=torch.tensor(data['edge'][valid])
    sigmas={}; calibration={}
    for kind,cls in [('mlp',MLP),('gnn',GNN)]:
        pp=[]
        for seed in (401,402,403):
            ck=torch.load(OUT/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True)
            m=cls(x.shape[1]); m.load_state_dict(ck['state_dict']); m.eval()
            with torch.no_grad(): pp.append(m(x,n,e).numpy()*SCALE)
        vp=np.clip(np.mean(pp,0),-BOUND,BOUND)
        sigma=np.sqrt(np.mean((vp[:,:3]-data['z'][valid,:3])**2,0))
        sigmas[kind]=np.maximum(sigma,.02)
        calibration[kind]=dict(validation_target_rms=sigma.tolist(),regularizer_sigma=sigmas[kind].tolist())
    (OUT/'prior_calibration.json').write_text(json.dumps(calibration,indent=2),encoding='utf-8')
    rows=[]
    for case,idx in enumerate(test_ids):
        gid=int(data['gid'][idx]); skew=bool(data['skew'][idx]); state=int(data['state'][idx]); truth=data['z'][idx]; obs=data['test_obs'][case]
        d=r.e.load_device(NAMES[gid]); v=24*r.e.voltage(skew); tasks=physical_tasks(d,truth,v)
        for method in ('gaussian','mlp','gnn'):
            start=np.zeros(12) if method=='gaussian' else predictions[method][case]
            sigma=np.full(3,.1/np.sqrt(3)) if method=='gaussian' else sigmas[method]
            prior=(start[:3],sigma)
            z,diag=optimize(d,v,obs,start,80,prior)
            rows.append(dict(graph=gid,skew=skew,state=state,method=method,budget=80,**diag,**metrics(d,z,truth,v,obs,tasks)))
        (OUT/'prior_cases.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print('prior test',case+1,'/',len(test_ids),flush=True)
    summaries=[]; comparisons=[]
    for skew in (False,True):
        for method in ('gaussian','mlp','gnn'):
            a=[x for x in rows if x['skew']==skew and x['method']==method]
            summaries.append(dict(skew=skew,method=method,cases=len(a),means={k:float(np.mean([x[k] for x in a]))
                for k in ('target_rmse','internal_voltage_nrmse','edge_current_nrmse','falling_wrms','forward_calls')},
                budget_stop_rate=float(np.mean([x['stop']=='budget' for x in a]))))
        for control in ('gaussian','mlp'):
            a=[x for x in rows if x['skew']==skew and x['method']=='gnn']; b=[x for x in rows if x['skew']==skew and x['method']==control]
            for key in ('target_rmse','edge_current_nrmse'):
                aa=np.array([x[key] for x in a]); bb=np.array([x[key] for x in b]); delta=aa-bb
                rng=np.random.default_rng(4001); boot=delta[rng.integers(0,len(delta),(4000,len(delta)))].mean(1)
                comparisons.append(dict(skew=skew,control=control,metric=key,relative_mean_gain=float(1-aa.mean()/bb.mean()),
                    paired_mean_difference=float(delta.mean()),paired_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist()))
    (OUT/'prior_summary.json').write_text(json.dumps(dict(summary=summaries,gnn_comparisons=comparisons,
        runtime_seconds=time.perf_counter()-tic,scope='observation-dependent regularization; no new information claim'),indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['data','train','evaluate','summary','prior'])
    stage=p.parse_args().stage
    {'data':dataset,'train':train,'evaluate':evaluate,'summary':summarize,'prior':prior_evaluate}[stage]()
