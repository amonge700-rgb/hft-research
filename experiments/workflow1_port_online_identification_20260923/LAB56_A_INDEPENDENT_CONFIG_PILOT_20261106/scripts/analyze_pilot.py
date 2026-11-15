"""Validate LAB56 pilot with a strict unique-time uniform budget baseline."""
from __future__ import annotations
import csv, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parents[1]; WF1=LAB.parent
CORE=WF1/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"/"scripts"; sys.path.insert(0,str(CORE))
import lab41_core as core  # noqa: E402

BUDGETS=(40,80,160); NOISE_SEEDS=10

def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def measurement_case(base,row,seed):
    d=base["data"].copy(); t=d[:,0]; gp=float(row["gain_primary"]); gs=float(row["gain_secondary"])
    d[:,[1,4]]*=gp; d[:,[2,5]]*=gs; d[:,3]*=np.sqrt(gp*gs)
    delay=float(row["delay_ns"])*1e-9
    if delay:
        for col in (2,5): d[:,col]=np.interp(t-delay,t,d[:,col],left=d[0,col],right=d[-1,col])
    fc=float(row["bandwidth_MHz"])*1e6; alpha=(t[1]-t[0])/(1/(2*np.pi*fc)+(t[1]-t[0]))
    if not row["split"].startswith("pilot_id"):
        for col in range(1,6):
            for k in range(1,len(d)): d[k,col]=d[k-1,col]+alpha*(d[k,col]-d[k-1,col])
    rng=np.random.default_rng(int(row["config_id"])*10000+seed); d[:,4:6]+=rng.normal(0,float(row["noise_rms_mA"])*1e-3,size=(len(d),2))
    return {**base,"data":d}

def unique_points(case,events,budget):
    count=budget//len(events); assert count*len(events)==budget; used=set(); selections=[]
    for event in events:
        lo,hi=core.sample_bounds(event,case,-350e-9,450e-9); center=event["center_index"]; available=[i for i in range(lo,hi) if i not in used]
        edge_n=max(1,round(.6*count)); chosen=sorted(available,key=lambda i:(abs(i-center),i))[:edge_n]
        while len(chosen)<count:
            candidates=[i for i in available if i not in chosen]; c=np.asarray(chosen)
            pick=max(candidates,key=lambda i:(int(np.min(np.abs(c-i))),-i)); chosen.append(pick)
        chosen=sorted(chosen); used.update(chosen); selections.append(chosen)
    assert len(used)==budget and sum(map(len,selections))==budget
    return selections

def fit_unique(case,events,budget):
    selections=unique_points(case,events,budget); pieces=[]
    for event,absolute in zip(events,selections):
        lo,hi=core.sample_bounds(event,case,-350e-9,450e-9); w=core.build_window(case,lo,hi); local=np.asarray(absolute)-lo; rows=np.r_[local,len(w["time"])+local]
        pieces.append((w["A"][rows],w["B"][rows,0],w["y"][rows]))
    A=np.vstack([p[0] for p in pieces]); y=np.concatenate([p[2] for p in pieces]); B=np.zeros((len(y),len(events))); off=0
    for j,(_,b,yy) in enumerate(pieces): B[off:off+len(yy),j]=b; off+=len(yy)
    caps,_,diag=core.fit(A,B,y); diag["unique_time_samples"]=budget; diag["equation_rows"]=len(y)
    return caps,diag,selections

def quant(v):
    a=np.asarray(v); return {"mean":float(a.mean()),"median":float(np.median(a)),"p90":float(np.quantile(a,.9)),"p95":float(np.quantile(a,.95)),"p99":float(np.quantile(a,.99)),"max":float(a.max())}

def main():
    started=time.perf_counter(); design=list(csv.DictReader((LAB/"DESIGN.csv").open(encoding="utf-8-sig"))); trials=[]; catalogs=[]; hashes={}; wave=[]
    for row in design:
        cfg=int(row["config_id"]); rec=json.loads((LAB/f"pilot_{cfg:02d}.json").read_text(encoding="utf-8")); path=LAB/rec["csv"]; raw=np.loadtxt(path,delimiter=",")
        assert raw.shape==(6001,6) and np.isfinite(raw).all(); hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest(); wave.append(raw[:,1:].ravel())
        bg={"sample_dt_s":5e-9,"turn_ratio_primary_over_secondary":float(row["N"]),"leakage_L_H":float(row["leakage_L_uH"])*1e-6,"leakage_R_Ohm":float(row["R_Ohm"]),"leakage_parallel_G_S":1e-9,"Fsw_Hz":float(row["Fsw_Hz"])}
        base={"name":f"pilot_{cfg:02d}","data":raw,"bg":bg}; clean=[e for e in core.detect_events(base,raw[0,0],raw[-1,0]) if core.has_full_window(e,base)]
        assert len(clean)>=5,(cfg,len(clean)); dev=clean[:5]; hold=clean[5:]; truth=np.asarray([float(row[k]) for k in ("Cp_pF","Cs_pF","Cps_pF")])
        for j,e in enumerate(clean): catalogs.append({"config_id":cfg,"event_index":j+1,"role":"identify" if j<5 else "holdout",**e})
        for seed in range(NOISE_SEEDS):
            case=measurement_case(base,row,seed); events=[e for e in core.detect_events(case,raw[0,0],raw[-1,0]) if core.has_full_window(e,case)]
            detection_ok=len(events)>=5; use=events[:5] if detection_ok else dev
            for budget in BUDGETS:
                caps,diag,selected=fit_unique(case,use,budget); rel=np.abs(caps-truth)/truth; held=[core.holdout_event_score(case,e,caps)["cap_increment_relative_error"] for e in hold]
                trials.append({"config_id":cfg,"split":row["split"],"noise_seed":seed,"budget":budget,"method":"uniform_unique","Cp_pF":caps[0],"Cs_pF":caps[1],"Cps_pF":caps[2],
                    "err_Cp":rel[0],"err_Cs":rel[1],"err_Cps":rel[2],"max_cap_relative_error":rel.max(),"fit_relative_error":diag["fit_relative_error"],
                    "rank":diag["effective_rank_rtol_1e-3"],"condition":diag["normalized_condition"],"heldout_worst_relative_error":max(held) if held else np.nan,
                    "detected_events":len(events),"detection_ok":detection_ok,"unique_samples":len({i for group in selected for i in group})})
        print(f"LAB56_ANALYZE_OK cfg={cfg:02d} events={len(clean)}",flush=True)
    assert min(np.linalg.norm(wave[i]-wave[j]) for i in range(12) for j in range(i))>0
    write_csv(LAB/"TRIAL_RESULTS.csv",trials); write_csv(LAB/"EVENT_CATALOG.csv",catalogs)
    anchors=[]
    for cfg in range(1,13):
        for budget in BUDGETS:
            r=[x for x in trials if x["config_id"]==cfg and x["budget"]==budget]; q=quant([x["max_cap_relative_error"] for x in r])
            anchors.append({"config_id":cfg,"split":r[0]["split"],"budget":budget,**{f"error_{k}":v for k,v in q.items()},"detection_rate":np.mean([x["detection_ok"] for x in r]),"rank_min":min(x["rank"] for x in r)})
    write_csv(LAB/"ANCHOR_RESULTS.csv",anchors)
    scored={}
    for split in ("pilot_id","pilot_ood"):
        scored[split]={}
        ids=[int(r["config_id"]) for r in design if r["split"].startswith(split)]
        for budget in BUDGETS:
            vals=[a["error_p95"] for a in anchors if a["config_id"] in ids and a["budget"]==budget]
            scored[split][str(budget)]={"anchor_p95_distribution":quant(vals),"configs":len(ids)}
    pipeline_gate=all(a["detection_rate"]==1 and a["rank_min"]==3 for a in anchors)
    mismatch_path=LAB/"MODEL_MISMATCH_DIAGNOSTIC.json"
    mismatch=json.loads(mismatch_path.read_text(encoding="utf-8")) if mismatch_path.exists() else None
    physical_config_gate=bool(mismatch) and mismatch["median_abs_truth_best_minus_requested_uH"] <= 0.5
    expansion_gate=pipeline_gate and physical_config_gate
    scored.update({"pipeline_gate_passed":pipeline_gate,"physical_config_gate_passed":physical_config_gate,
        "accuracy_gate_passed":False,"accuracy_gate_reason":"invalidated by leakage-inductance workspace mismatch",
        "pilot_expansion_gate_passed":expansion_gate})
    (LAB/"SCORED_RESULTS.json").write_text(json.dumps(scored,indent=2,ensure_ascii=False),encoding="utf-8")
    manifest={"experiment":LAB.name,"status":"invalid_physical_configuration" if not physical_config_gate else ("complete" if expansion_gate else "failed_gate"),"command":"python scripts/analyze_pilot.py","configs":12,"noise_seeds":NOISE_SEEDS,
        "strict_unique_budget":True,"runtime_s":time.perf_counter()-started,"python":sys.version,"numpy":np.__version__,"platform":platform.platform(),"inputs":hashes}
    (LAB/"RUN_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    lines=["# LAB56 报告：独立物理工况流程验证","",f"- 12 个新配置，10 个噪声重复，三档严格唯一时刻预算。",f"- 五沿检测与三参数秩门槛：{'通过' if pipeline_gate else '未通过'}。",
        f"- 独立物理配置门槛：{'通过' if physical_config_gate else '未通过'}。诊断显示 Simulink 实际持续使用 35.000 µH，设计表中的漏感没有生效。",
        "- 精度门槛：不通过；当前精度数字受漏感工作区失配污染，只保留为异常证据，不能用于方法结论。",
        f"- 扩容门槛：{'通过' if expansion_gate else '未通过'}。","", "## 配置级 P95 的分布（失配运行，仅供诊断）",""]
    for split in ("pilot_id","pilot_ood"):
        for budget in BUDGETS:
            z=scored[split][str(budget)]["anchor_p95_distribution"]; lines.append(f"- {split}, B={budget}: median={z['median']*100:.3f}%, P95={z['p95']*100:.3f}%, max={z['max']*100:.3f}%")
    lines += ["","结论：不得扩容到 60+20；先以显式模型工作区参数或 SimulationInput 修复漏感注入，再运行不覆盖本目录的纠正版小试。"]
    (LAB/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"status":"ok","pipeline_gate":pipeline_gate,"physical_config_gate":physical_config_gate,"expansion_gate":expansion_gate,"runtime_s":manifest["runtime_s"]}))
if __name__=="__main__": main()
