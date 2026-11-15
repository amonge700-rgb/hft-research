"""Truth-blind residual profiling for channel delay and gain calibration."""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parent; WF=LAB.parent
LAB56=WF/"LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106"; LAB57=WF/"LAB57_A_CORRECTED_CONFIG_PILOT_20261106"
sys.path.insert(0,str(WF/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"/"scripts")); sys.path.insert(0,str(LAB56/"scripts"))
import lab41_core as core  # noqa: E402
from analyze_pilot import fit_unique, measurement_case, quant, write_csv  # noqa: E402

TAUS=np.arange(-15.0,15.0001,.25); GAINS=np.arange(.98,1.02001,.001)

def correct(case,gp,gs,tau_ns):
    d=case["data"].copy(); t=d[:,0]
    d[:,[1,4]]/=gp; d[:,[2,5]]/=gs; d[:,3]/=np.sqrt(gp*gs)
    shift=t+tau_ns*1e-9
    for col in (2,5): d[:,col]=np.interp(shift,t,d[:,col],left=d[0,col],right=d[-1,col])
    return {**case,"data":d}

def evaluate(case,events):
    caps,diag,_=fit_unique(case,events,160)
    return caps,float(diag["fit_relative_error"])

def best_axis(case,events,gp,gs,tau,axis,values):
    candidates=[]
    for value in values:
        p,s,d=(value,gs,tau) if axis=="gp" else ((gp,value,tau) if axis=="gs" else (gp,gs,value))
        caps,res=evaluate(correct(case,p,s,d),events); candidates.append((res,value,caps))
    return min(candidates,key=lambda x:x[0])

def main():
    started=time.perf_counter(); design=[r for r in csv.DictReader((LAB56/"DESIGN.csv").open(encoding="utf-8-sig")) if r["split"].startswith("pilot_ood")]; rows=[]
    for row in design:
        cfg=int(row["config_id"]); raw=np.loadtxt(LAB57/f"corrected_{cfg:02d}.csv",delimiter=",")
        bg={"sample_dt_s":5e-9,"turn_ratio_primary_over_secondary":float(row["N"]),"leakage_L_H":float(row["leakage_L_uH"])*1e-6,"leakage_R_Ohm":float(row["R_Ohm"]),"leakage_parallel_G_S":1e-9,"Fsw_Hz":float(row["Fsw_Hz"])}
        base={"name":f"corrected_{cfg:02d}","data":raw,"bg":bg}; truth=np.array([float(row[k]) for k in ("Cp_pF","Cs_pF","Cps_pF")])
        for seed in range(10):
            measured=measurement_case(base,row,seed); detected=[e for e in core.detect_events(measured,raw[0,0],raw[-1,0]) if core.has_full_window(e,measured)][:5]
            baseline_caps,baseline_res=evaluate(measured,detected)
            tau_pick=best_axis(measured,detected,1.,1.,0.,"tau",TAUS); tau=tau_pick[1]
            aligned=correct(measured,1.,1.,tau); events=[e for e in core.detect_events(aligned,raw[0,0],raw[-1,0]) if core.has_full_window(e,aligned)][:5]
            gp=gs=1.
            for _ in range(2):
                gp=best_axis(measured,events,gp,gs,tau,"gp",GAINS)[1]
                gs=best_axis(measured,events,gp,gs,tau,"gs",GAINS)[1]
                local=np.arange(max(-15.,tau-1.),min(15.,tau+1.)+.0001,.1)
                tau=best_axis(measured,events,gp,gs,tau,"tau",local)[1]
            final_caps,final_res=evaluate(correct(measured,gp,gs,tau),events)
            base_err=float(np.max(np.abs(baseline_caps-truth)/truth)); final_err=float(np.max(np.abs(final_caps-truth)/truth))
            rows.append({"config_id":cfg,"noise_seed":seed,"true_delay_ns":float(row["delay_ns"]),"profile_delay_ns":tau_pick[1],"estimated_delay_ns":tau,
                "delay_abs_error_ns":abs(tau-float(row["delay_ns"])),"true_gain_primary":float(row["gain_primary"]),"estimated_gain_primary":gp,
                "true_gain_secondary":float(row["gain_secondary"]),"estimated_gain_secondary":gs,"baseline_fit_relative_error":baseline_res,"calibrated_fit_relative_error":final_res,
                "baseline_max_cap_error":base_err,"calibrated_max_cap_error":final_err,"improvement_ratio":base_err/max(final_err,1e-15)})
            print(f"LAB58_OK cfg={cfg:02d} seed={seed} tau_true={float(row['delay_ns']):.3f} tau_hat={tau:.3f} err={final_err*100:.3f}%",flush=True)
    write_csv(LAB/"TRIAL_RESULTS.csv",rows)
    delay=quant([r["delay_abs_error_ns"] for r in rows]); base=quant([r["baseline_max_cap_error"] for r in rows]); final=quant([r["calibrated_max_cap_error"] for r in rows])
    gates={"delay_median_le_1ns":delay["median"]<=1.,"calibrated_p95_le_5pct":final["p95"]<=.05,"p95_improvement_ge_10x":base["p95"]/final["p95"]>=10.}
    summary={"status":"complete","configs":4,"noise_seeds":10,"budget":160,"truth_blind_selection":True,"delay_abs_error_ns":delay,"baseline_error":base,"calibrated_error":final,"gates":gates,"all_gates_passed":all(gates.values()),"runtime_s":time.perf_counter()-started}
    (LAB/"SUMMARY.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    lines=["# LAB58 结果：时延残差剖面与联合增益校准","",f"- 时延绝对误差：median={delay['median']:.3f} ns，P95={delay['p95']:.3f} ns。",f"- 未校准三电容最大误差：P95={base['p95']*100:.3f}%。",f"- 联合校准后三电容最大误差：median={final['median']*100:.3f}%，P95={final['p95']*100:.3f}%。",f"- P95 改善倍数：{base['p95']/final['p95']:.2f}×。",f"- 预注册门槛：{'全部通过' if summary['all_gates_passed'] else '未全部通过'}。","","参数选择只使用多事件拟合残差；注入真值仅用于最终误差核验。"]
    (LAB/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(summary))

if __name__=="__main__": main()
