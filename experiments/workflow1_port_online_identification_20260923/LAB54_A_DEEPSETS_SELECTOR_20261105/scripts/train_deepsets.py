"""LAB54: compact DeepSets event selector, grouped blind evaluation."""
from __future__ import annotations
import argparse, csv, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

LAB=Path(__file__).resolve().parents[1]
LAB53=LAB.parent/"LAB53_A_SELECTOR_BENCHMARK_20261105"

class Selector(nn.Module):
    def __init__(self,nf):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(nf,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.score=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):
        h=self.phi(x); context=h.mean(1,keepdim=True).expand_as(h)
        return self.score(torch.cat([h,context],-1)).squeeze(-1)

def quant(v): return {"p50":float(np.quantile(v,.5)),"p95":float(np.quantile(v,.95))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--seeds",type=int,default=5); ap.add_argument("--epochs",type=int,default=250); args=ap.parse_args()
    d=np.load(LAB53/"DATASET.npz"); X=d["features"].astype("float32"); P=d["pair_errors"]; A=d["all_errors"]
    splits=d["splits"].astype(str); budgets=d["budgets"]; pairs=d["pairs"]; sel=d["selections"]
    train=np.flatnonzero(splits=="train"); val=np.flatnonzero(splits=="val")
    mu=X[train].mean((0,1),keepdims=True); sd=X[train].std((0,1),keepdims=True)+1e-6; Z=(X-mu)/sd
    selection={(int(r[0]),int(r[1])):r[2:] for r in sel}
    device="cuda" if torch.cuda.is_available() else "cpu"; loss_fn=nn.BCEWithLogitsLoss()
    rows=[]; histories=[]; start=time.perf_counter()
    for bi,budget in enumerate(budgets):
        oracle=np.argmin(P[:,bi,:],axis=1); targets=np.zeros((len(X),5),dtype="float32")
        for i,pi in enumerate(oracle): targets[i,pairs[pi]]=1
        for seed in range(args.seeds):
            torch.manual_seed(seed); np.random.seed(seed)
            model=Selector(X.shape[-1]).to(device); opt=torch.optim.Adam(model.parameters(),lr=2e-3,weight_decay=1e-4)
            xt=torch.tensor(Z[train],device=device); yt=torch.tensor(targets[train],device=device)
            xv=torch.tensor(Z[val],device=device); yv=torch.tensor(targets[val],device=device)
            best=None; best_loss=float("inf"); wait=0
            for epoch in range(args.epochs):
                model.train(); opt.zero_grad(); loss=loss_fn(model(xt),yt); loss.backward(); opt.step()
                model.eval()
                with torch.no_grad(): vl=float(loss_fn(model(xv),yv))
                if vl<best_loss-1e-5: best_loss=vl; best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; best_epoch=epoch; wait=0
                else: wait+=1
                if wait>=35: break
            model.load_state_dict(best); model.eval()
            with torch.no_grad(): logits=model(torch.tensor(Z,device=device)).cpu().numpy()
            chosen=np.sort(np.argpartition(logits,-2,axis=1)[:,-2:],axis=1)
            pair_map={tuple(p):i for i,p in enumerate(pairs.tolist())}; learned=np.asarray([pair_map[tuple(p)] for p in chosen])
            for split in ("test","ood"):
                for i in np.flatnonzero(splits==split):
                    lp=int(learned[i]); op=int(oracle[i]); fisher=int(selection[(i,bi)][0]); cepr=int(selection[(i,bi)][3])
                    inter=len(set(pairs[lp])&set(pairs[op])); union=len(set(pairs[lp])|set(pairs[op]))
                    rows.append({"seed":seed,"budget":int(budget),"split":split,"sample":i,"method":"DeepSets",
                        "pair":f"{pairs[lp,0]}+{pairs[lp,1]}","max_cap_relative_error":P[i,bi,lp],"oracle_exact":int(lp==op),"oracle_jaccard":inter/union,
                        "best_epoch":best_epoch,"val_loss":best_loss})
                    for name,pi in (("Fisher_D",fisher),("CEPR",cepr),("Oracle",op)):
                        rows.append({"seed":seed,"budget":int(budget),"split":split,"sample":i,"method":name,
                            "pair":f"{pairs[pi,0]}+{pairs[pi,1]}","max_cap_relative_error":P[i,bi,pi],"oracle_exact":int(pi==op),
                            "oracle_jaccard":len(set(pairs[pi])&set(pairs[op]))/len(set(pairs[pi])|set(pairs[op])),"best_epoch":"","val_loss":""})
                    rows.append({"seed":seed,"budget":int(budget),"split":split,"sample":i,"method":"All_E5","pair":"all5",
                        "max_cap_relative_error":A[i,bi],"oracle_exact":"","oracle_jaccard":"","best_epoch":"","val_loss":""})
            histories.append({"seed":seed,"budget":int(budget),"best_epoch":best_epoch,"best_val_loss":best_loss})
            print(f"LAB54_MODEL_OK budget={budget} seed={seed} epoch={best_epoch} val={best_loss:.6g}",flush=True)
    with (LAB/"RESULTS.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={}
    for split in ("test","ood"):
        summary[split]={}
        for budget in budgets:
            summary[split][str(int(budget))]={}
            for method in ("DeepSets","Fisher_D","CEPR","All_E5","Oracle"):
                v=np.asarray([r["max_cap_relative_error"] for r in rows if r["split"]==split and r["budget"]==budget and r["method"]==method])
                item=quant(v)
                if method=="DeepSets":
                    item["oracle_exact_rate"]=float(np.mean([r["oracle_exact"] for r in rows if r["split"]==split and r["budget"]==budget and r["method"]==method]))
                summary[split][str(int(budget))][method]=item
    (LAB/"SCORED_RESULTS.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    manifest={"experiment":LAB.name,"command":f"python scripts/train_deepsets.py --seeds {args.seeds} --epochs {args.epochs}",
        "device":device,"runtime_s":time.perf_counter()-start,"python":sys.version,"torch":torch.__version__,"platform":platform.platform(),
        "truth_used_at_inference":False,"truth_used_for_training_labels":True,"grouped_split":True,"models":histories}
    (LAB/"RUN_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"status":"ok","models":len(histories),"runtime_s":manifest["runtime_s"]}))
if __name__=="__main__": main()
