"""Validate direct leakage-inductance injection from terminal waveforms."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parent; WF=LAB.parent
LAB56=WF/"LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106"
sys.path.insert(0,str(WF/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"/"scripts"))
sys.path.insert(0,str(LAB56/"scripts"))
import lab41_core as core  # noqa: E402
from analyze_pilot import fit_unique  # noqa: E402

def main():
    design={int(r["config_id"]):r for r in csv.DictReader((LAB56/"DESIGN.csv").open(encoding="utf-8-sig"))}
    rows=[]
    for path in sorted(LAB.glob("corrected_*.csv")):
        cfg=int(path.stem.split("_")[1]); row=design[cfg]; raw=np.loadtxt(path,delimiter=",")
        requested=float(row["leakage_L_uH"]); truth=np.array([float(row[k]) for k in ("Cp_pF","Cs_pF","Cps_pF")])
        bg={"sample_dt_s":5e-9,"turn_ratio_primary_over_secondary":float(row["N"]),"leakage_L_H":requested*1e-6,"leakage_R_Ohm":float(row["R_Ohm"]),"leakage_parallel_G_S":1e-9,"Fsw_Hz":float(row["Fsw_Hz"])}
        case={"name":path.stem,"data":raw,"bg":bg}; events=[e for e in core.detect_events(case,raw[0,0],raw[-1,0]) if core.has_full_window(e,case)][:5]
        scans=[]
        for l_uH in sorted(set(np.linspace(25,45,81).tolist()+[requested])):
            trial={**case,"bg":{**bg,"leakage_L_H":l_uH*1e-6}}; caps,diag,_=fit_unique(trial,events,160)
            scans.append((l_uH,diag["fit_relative_error"],float(np.max(np.abs(caps-truth)/truth))))
        best=min(scans,key=lambda x:x[1]); requested_fit=min(scans,key=lambda x:abs(x[0]-requested))
        rows.append({"config_id":cfg,"requested_L_uH":requested,"residual_best_L_uH":best[0],"abs_L_error_uH":abs(best[0]-requested),"requested_max_cap_error":requested_fit[2],"events":len(events)})
        print(f"LAB57_VALIDATE cfg={cfg:02d} requested={requested:.3f} best={best[0]:.3f} cap_err={requested_fit[2]*100:.6f}%",flush=True)
    passed=len(rows)>0 and all(r["abs_L_error_uH"]<=.5 and r["events"]>=5 for r in rows)
    result={"sentinel_gate_passed":passed,"tolerance_uH":.5,"rows":rows}
    (LAB/"INJECTION_VALIDATION.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"sentinel_gate_passed":passed,"configs":len(rows)}))
    if not passed: raise SystemExit(2)

if __name__=="__main__": main()
