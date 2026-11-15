"""Single-natural-edge Fourier identification of classic Cp/Cs/Cps."""
from __future__ import annotations
import csv, json, platform, sys, time
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parent; WF=LAB.parent
LAB56=WF/"LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106"; LAB57=WF/"LAB57_A_CORRECTED_CONFIG_PILOT_20261106"
CORE=WF/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"/"scripts"; sys.path.insert(0,str(CORE)); sys.path.insert(0,str(LAB56/"scripts"))
import lab41_core as core  # noqa: E402
from analyze_pilot import quant, write_csv  # noqa: E402

BANDS={"fft_low_1_5MHz":(0.,5e6),"fft_mid_5_20MHz":(5e6,20e6),"fft_high_20_80MHz":(20e6,80e6),"fft_wide_1_80MHz":(0.,80e6)}
SEEDS=10

def noisy_case(base,row,seed):
    d=base["data"].copy(); rng=np.random.default_rng(int(row["config_id"])*10000+seed)
    d[:,4:6]+=rng.normal(0,float(row["noise_rms_mA"])*1e-3,size=(len(d),2))
    return {**base,"data":d}

def frequency_system(window,band=None):
    n=len(window["time"]); dt=window["time"][1]-window["time"][0]
    def transform(x):
        return np.vstack((np.fft.fft(x[:n],axis=0),np.fft.fft(x[n:],axis=0)))/np.sqrt(n)
    A=transform(window["A"]); B=transform(window["B"]); y=transform(window["y"][:,None])[:,0]
    freq=np.fft.fftfreq(n,dt); freq2=np.r_[freq,freq]
    if band is not None:
        lo,hi=band; keep=(freq2>lo)&(freq2<=hi); A=A[keep]; B=B[keep]; y=y[keep]
    Ar=np.vstack((A.real,A.imag)); Br=np.vstack((B.real,B.imag)); yr=np.r_[y.real,y.imag]
    return Ar,Br,yr,int(len(y))

def fit_frequency(window,band=None):
    A,B,y,bins=frequency_system(window,band); caps,_,diag=core.fit(A,B,y); diag["complex_rows"]=bins
    return caps,diag

def score(caps,truth):
    return float(np.max(np.abs(caps-truth)/truth))

def main():
    started=time.perf_counter(); design=list(csv.DictReader((LAB56/"DESIGN.csv").open(encoding="utf-8-sig"))); rows=[]; events_out=[]; equivalence=[]
    for row in design:
        cfg=int(row["config_id"]); raw=np.loadtxt(LAB57/f"corrected_{cfg:02d}.csv",delimiter=",")
        bg={"sample_dt_s":5e-9,"turn_ratio_primary_over_secondary":float(row["N"]),"leakage_L_H":float(row["leakage_L_uH"])*1e-6,"leakage_R_Ohm":float(row["R_Ohm"]),"leakage_parallel_G_S":1e-9,"Fsw_Hz":float(row["Fsw_Hz"])}
        base={"name":f"corrected_{cfg:02d}","data":raw,"bg":bg}; events=[e for e in core.detect_events(base,raw[0,0],raw[-1,0]) if core.has_full_window(e,base)]
        truth=np.array([float(row[k]) for k in ("Cp_pF","Cs_pF","Cps_pF")])
        for event_index,event in enumerate(events,1):
            events_out.append({"config_id":cfg,"event_index":event_index,**event})
            for seed in range(SEEDS):
                case=noisy_case(base,row,seed); lo,hi=core.sample_bounds(event,case,-350e-9,450e-9); window=core.build_window(case,lo,hi)
                td_caps,_,td_diag=core.fit(window["A"],window["B"],window["y"]); full_caps,full_diag=fit_frequency(window)
                equivalence.append(float(np.max(np.abs(td_caps-full_caps))))
                common={"config_id":cfg,"split":row["split"],"event_index":event_index,"event_type":event["type"],"dominant_side":event["dominant_side"],"noise_seed":seed}
                rows.append({**common,"method":"time_domain_all","Cp_pF":td_caps[0],"Cs_pF":td_caps[1],"Cps_pF":td_caps[2],"max_cap_relative_error":score(td_caps,truth),"rank":td_diag["effective_rank_rtol_1e-3"],"condition":td_diag["normalized_condition"],"fit_relative_error":td_diag["fit_relative_error"],"complex_bins":0})
                rows.append({**common,"method":"fft_full_equivalent","Cp_pF":full_caps[0],"Cs_pF":full_caps[1],"Cps_pF":full_caps[2],"max_cap_relative_error":score(full_caps,truth),"rank":full_diag["effective_rank_rtol_1e-3"],"condition":full_diag["normalized_condition"],"fit_relative_error":full_diag["fit_relative_error"],"complex_bins":full_diag["complex_rows"]})
                for method,band in BANDS.items():
                    caps,diag=fit_frequency(window,band)
                    rows.append({**common,"method":method,"Cp_pF":caps[0],"Cs_pF":caps[1],"Cps_pF":caps[2],"max_cap_relative_error":score(caps,truth),"rank":diag["effective_rank_rtol_1e-3"],"condition":diag["normalized_condition"],"fit_relative_error":diag["fit_relative_error"],"complex_bins":diag["complex_rows"]})
        print(f"LAB59_OK cfg={cfg:02d} events={len(events)}",flush=True)
    write_csv(LAB/"TRIAL_RESULTS.csv",rows); write_csv(LAB/"EVENT_CATALOG.csv",events_out)
    methods=["time_domain_all","fft_full_equivalent",*BANDS]; summary={}
    for method in methods:
        group=[r for r in rows if r["method"]==method]; errors=[r["max_cap_relative_error"] for r in group]
        summary[method]={"trials":len(group),"error":quant(errors),"rank3_rate":float(np.mean([r["rank"]==3 for r in group])),"condition_median":float(np.median([r["condition"] for r in group if r["condition"] is not None])),"complex_bins":int(np.median([r["complex_bins"] for r in group]))}
    by_type={}
    for event_type in sorted({r["event_type"] for r in rows}):
        group=[r for r in rows if r["method"]=="fft_wide_1_80MHz" and r["event_type"]==event_type]
        by_type[event_type]={"trials":len(group),"error":quant([r["max_cap_relative_error"] for r in group]),"rank3_rate":float(np.mean([r["rank"]==3 for r in group]))}
    eq=max(equivalence); wide=summary["fft_wide_1_80MHz"]
    gates={"fft_time_equivalence_le_1e_8pF":eq<=1e-8,"wide_rank3_rate_ge_80pct":wide["rank3_rate"]>=.8,"wide_error_p95_le_5pct":wide["error"]["p95"]<=.05}
    result={"status":"complete","configs":12,"events":len(events_out),"noise_seeds":SEEDS,"window_ns":[-350,450],"max_fft_time_difference_pF":eq,"methods":summary,"wide_by_event_type":by_type,"gates":gates,"all_gates_passed":all(gates.values()),"runtime_s":time.perf_counter()-started,"python":sys.version,"numpy":np.__version__,"platform":platform.platform()}
    (LAB/"RESULTS.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    lines=["## Material Passport","","- Origin Skill: academic-research-suite / experiment-agent","- Origin Mode: run + validate","- Origin Date: 2026-11-08","- Verification Status: ANALYZED","","# LAB59 报告：单自然边沿傅里叶三电容辨识","",f"- 12 个独立物理配置，共 {len(events_out)} 个完整自然边沿，每边沿 10 个噪声重复。",f"- 全频 FFT 与时域 LS 最大参数差：{eq:.3e} pF。","","## 总体结果",""]
    for method in methods:
        z=summary[method]; lines.append(f"- {method}: rank3={z['rank3_rate']*100:.2f}%, median={z['error']['median']*100:.3f}%, P95={z['error']['p95']*100:.3f}%, max={z['error']['max']*100:.3f}%, bins={z['complex_bins']}")
    lines += ["","## 预注册门槛",""]+[f"- {k}: {'通过' if v else '未通过'}" for k,v in gates.items()]
    lines += ["","FFT 与时域是同一单边沿数据的两种表示，本实验没有把两者作为独立观测重复计权。"]
    (LAB/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"status":"ok","events":len(events_out),"gates":gates,"runtime_s":result["runtime_s"]}))

if __name__=="__main__": main()
