"""LAB55: learned continuous allocation across all natural PWM events."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

LAB=Path(__file__).resolve().parents[1]; WF1=LAB.parent
LAB49=WF1/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"
LAB52=WF1/"LAB52_A_MATLAB_ANCHORS_20261105"
LAB53=WF1/"LAB53_A_SELECTOR_BENCHMARK_20261105"
sys.path[:0]=[str(LAB49/"scripts"),str(LAB53/"scripts")]
import lab41_core as core  # noqa: E402
import run_benchmark as prior  # noqa: E402

BUDGETS=(40,80,160); EVENT_COUNT=5; MIN_PER_EVENT=4

class RiskNet(nn.Module):
    def __init__(self,n):
        super().__init__(); self.net=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def allocations():
    out=[np.ones(EVENT_COUNT)/EVENT_COUNT]
    for i in range(EVENT_COUNT):
        w=np.ones(EVENT_COUNT)*0.075; w[i]=0.70; out.append(w)
    for i,j in itertools.combinations(range(EVENT_COUNT),2):
        w=np.ones(EVENT_COUNT)*0.10; w[[i,j]]=0.35; out.append(w)
    rng=np.random.default_rng(5501)
    out.extend(rng.dirichlet(np.ones(EVENT_COUNT)*1.5,size=16))
    a=np.asarray(out,dtype=np.float32); assert a.shape==(32,5) and np.allclose(a.sum(1),1)
    return a

def counts_from_weights(weights,budget):
    remain=budget-MIN_PER_EVENT*EVENT_COUNT; raw=weights*remain; extra=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-extra))[:remain-int(extra.sum())]: extra[i]+=1
    counts=extra+MIN_PER_EVENT; assert counts.sum()==budget and np.all(counts>=MIN_PER_EVENT)
    return counts

def fit_allocation(case,events,budget,weights):
    counts=counts_from_weights(weights,budget); pieces=[]
    for event,count in zip(events,counts):
        lo,hi=core.sample_bounds(event,case,-350e-9,450e-9); window=core.build_window(case,lo,hi)
        selected=core.select_component_points(len(window["time"]),int(count),[event["center_index"]-lo])
        rows=np.r_[selected,len(window["time"])+selected]
        pieces.append((window["A"][rows],window["B"][rows,0],window["y"][rows]))
    A=np.vstack([p[0] for p in pieces]); y=np.concatenate([p[2] for p in pieces]); B=np.zeros((len(y),EVENT_COUNT)); off=0
    for col,(_,b,yy) in enumerate(pieces): B[off:off+len(yy),col]=b; off+=len(yy)
    return core.fit(A,B,y)[0]

def cap_error(caps,truth): return float(np.max(np.abs(caps-truth)/truth))

def make_dataset(alloc):
    bg=json.loads((LAB49/"raw/background_5ns.json").read_text(encoding="utf-8")); old=np.load(LAB53/"DATASET.npz")
    features=old["features"].astype(np.float32); splits=old["splits"].astype(str); base_ids=old["base_ids"]
    errors=np.zeros((len(features),len(BUDGETS),len(alloc)),dtype=np.float64); fixed=np.zeros(len(features),dtype=int)
    for cfg in range(1,13):
        rec=json.loads((LAB52/f"cfg_{cfg:02d}.json").read_text(encoding="utf-8")); data=np.loadtxt(LAB52/rec["csv"],delimiter=",")
        base={"name":f"cfg_{cfg:02d}","data":data,"bg":bg}; detected=[e for e in core.detect_events(base,data[0,0],data[-1,0]) if core.has_full_window(e,base)]
        dev=detected[:5]; truth=np.asarray([rec["Cp_pF"],rec["Cs_pF"],rec["Cps_pF"]]); indices=np.flatnonzero(base_ids==cfg)
        p=next((i for i,e in enumerate(dev) if e["type"]=="primary_rise"),0); s=next((i for i,e in enumerate(dev) if e["type"]=="secondary_fall"),1)
        pair=tuple(sorted((p,s))) if p!=s else (0,1); fixed_idx=1+EVENT_COUNT+list(itertools.combinations(range(EVENT_COUNT),2)).index(pair)
        for local,i in enumerate(indices):
            case,_=prior.noisy_case(base,cfg*10000+local,detected); fixed[i]=fixed_idx
            for bi,budget in enumerate(BUDGETS):
                for ai,w in enumerate(alloc): errors[i,bi,ai]=cap_error(fit_allocation(case,dev,budget,w),truth)
        print(f"LAB55_LABELS_OK cfg={cfg:02d} instances={len(indices)}",flush=True)
    assert np.isfinite(errors).all() and len(features)==360
    np.savez_compressed(LAB/"ALLOCATION_DATASET.npz",features=features,splits=splits,base_ids=base_ids,allocations=alloc,
        errors=errors,budgets=np.asarray(BUDGETS),fixed_indices=fixed)
    return features,splits,errors,fixed

def rows_for(X,alloc,budgets):
    n,c=len(X),len(alloc); xx=np.repeat(X.reshape(n,-1),len(budgets)*c,axis=0); aa=np.tile(np.tile(alloc,(len(budgets),1)),(n,1))
    bb=np.tile(np.repeat(np.eye(len(budgets),dtype=np.float32),c,axis=0),(n,1))
    return np.column_stack([xx,aa,bb]).astype(np.float32)

def q(v): return {"p50":float(np.quantile(v,.5)),"p95":float(np.quantile(v,.95)),"max":float(np.max(v))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--seeds",type=int,default=5); ap.add_argument("--epochs",type=int,default=250); args=ap.parse_args()
    start=time.perf_counter(); alloc=allocations(); X,splits,errors,fixed=make_dataset(alloc); design=rows_for(X,alloc,BUDGETS); target=np.log10(errors.reshape(-1)+1e-8).astype(np.float32)
    sample_index=np.repeat(np.arange(len(X)),len(BUDGETS)*len(alloc)); train=np.isin(sample_index,np.flatnonzero(splits=="train")); val=np.isin(sample_index,np.flatnonzero(splits=="val"))
    mu=design[train].mean(0); sd=design[train].std(0)+1e-6; Z=(design-mu)/sd; ym=target[train].mean(); ys=target[train].std()+1e-6
    device="cuda" if torch.cuda.is_available() else "cpu"; preds=[]; histories=[]
    xt=torch.tensor(Z[train],device=device); yt=torch.tensor((target[train]-ym)/ys,device=device); xv=torch.tensor(Z[val],device=device); yv=torch.tensor((target[val]-ym)/ys,device=device)
    for seed in range(args.seeds):
        torch.manual_seed(seed); model=RiskNet(Z.shape[1]).to(device); opt=torch.optim.Adam(model.parameters(),lr=2e-3,weight_decay=1e-4); lossfn=nn.SmoothL1Loss(); best_loss=float("inf"); wait=0
        for epoch in range(args.epochs):
            model.train(); opt.zero_grad(); loss=lossfn(model(xt),yt); loss.backward(); opt.step(); model.eval()
            with torch.no_grad(): vl=float(lossfn(model(xv),yv))
            if vl<best_loss-1e-5: best_loss=vl; best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; best_epoch=epoch; wait=0
            else: wait+=1
            if wait>=35: break
        model.load_state_dict(best); model.eval()
        with torch.no_grad(): pred=model(torch.tensor(Z,device=device)).cpu().numpy()*ys+ym
        preds.append(pred.reshape(len(X),len(BUDGETS),len(alloc))); histories.append({"seed":seed,"best_epoch":best_epoch,"val_loss":best_loss})
        print(f"LAB55_MODEL_OK seed={seed} epoch={best_epoch} val={best_loss:.6g}",flush=True)
    choice=np.argmin(np.mean(preds,axis=0),axis=2); oracle=np.argmin(errors,axis=2); rows=[]; summary={}
    for split in ("test","ood"):
        ids=np.flatnonzero(splits==split); summary[split]={}
        for bi,budget in enumerate(BUDGETS):
            learned=errors[ids,bi,choice[ids,bi]]; uniform=errors[ids,bi,0]; fixed_err=errors[ids,bi,fixed[ids]]; upper=errors[ids,bi,oracle[ids,bi]]
            summary[split][str(budget)]={"Learned_fusion":q(learned),"Uniform_all_edge":q(uniform),"Fixed_pair_weighted":q(fixed_err),"Oracle_library":q(upper),
                "learned_allocation_match_rate":float(np.mean(choice[ids,bi]==oracle[ids,bi]))}
            for i,a,b,c,d in zip(ids,learned,uniform,fixed_err,upper):
                rows.append({"split":split,"sample":int(i),"budget":budget,"learned_error":a,"uniform_error":b,"fixed_error":c,"oracle_error":d,
                    "learned_allocation":int(choice[i,bi]),"oracle_allocation":int(oracle[i,bi])})
    with (LAB/"RESULTS.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (LAB/"SCORED_RESULTS.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    manifest={"experiment":LAB.name,"command":f"python scripts/run_continuous_fusion.py --seeds {args.seeds} --epochs {args.epochs}","status":"complete",
        "runtime_s":time.perf_counter()-start,"device":device,"python":sys.version,"torch":torch.__version__,"platform":platform.platform(),
        "truth_used_at_inference":False,"truth_used_for_training_risk":True,"candidate_allocations":len(alloc),"models":histories,
        "input_sha256":hashlib.sha256((LAB53/"DATASET.npz").read_bytes()).hexdigest()}
    (LAB/"RUN_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"status":"ok","runtime_s":manifest["runtime_s"],"summary":summary},ensure_ascii=False))
if __name__=="__main__": main()
