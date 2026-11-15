"""Compare automatic delay-only correction with oracle measurement calibration."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parent; WF=LAB.parent
LAB56=WF/"LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106"; LAB57=WF/"LAB57_A_CORRECTED_CONFIG_PILOT_20261106"
sys.path.insert(0,str(WF/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"/"scripts")); sys.path.insert(0,str(LAB56/"scripts")); sys.path.insert(0,str(LAB))
import lab41_core as core  # noqa: E402
from analyze_pilot import fit_unique, measurement_case, quant  # noqa: E402
from run_delay_profile import correct  # noqa: E402

def main():
    design={int(r["config_id"]):r for r in csv.DictReader((LAB56/"DESIGN.csv").open(encoding="utf-8-sig"))}
    trials={(int(r["config_id"]),int(r["noise_seed"])):r for r in csv.DictReader((LAB/"TRIAL_RESULTS.csv").open(encoding="utf-8-sig"))}
    delay_only=[]; oracle=[]
    for (cfg,seed),trial in trials.items():
        row=design[cfg]; raw=np.loadtxt(LAB57/f"corrected_{cfg:02d}.csv",delimiter=",")
        bg={"sample_dt_s":5e-9,"turn_ratio_primary_over_secondary":float(row["N"]),"leakage_L_H":float(row["leakage_L_uH"])*1e-6,"leakage_R_Ohm":float(row["R_Ohm"]),"leakage_parallel_G_S":1e-9,"Fsw_Hz":float(row["Fsw_Hz"])}
        base={"name":f"corrected_{cfg:02d}","data":raw,"bg":bg}; measured=measurement_case(base,row,seed); truth=np.array([float(row[k]) for k in ("Cp_pF","Cs_pF","Cps_pF")])
        cases=[correct(measured,1.,1.,float(trial["profile_delay_ns"])),correct(measured,float(row["gain_primary"]),float(row["gain_secondary"]),float(row["delay_ns"]))]
        target=[]
        for case in cases:
            events=[e for e in core.detect_events(case,raw[0,0],raw[-1,0]) if core.has_full_window(e,case)][:5]; caps,_,_=fit_unique(case,events,160)
            target.append(float(np.max(np.abs(caps-truth)/truth)))
        delay_only.append(target[0]); oracle.append(target[1])
    out={"automatic_delay_only_error":quant(delay_only),"oracle_gain_and_delay_error":quant(oracle)}
    (LAB/"CALIBRATION_CEILING.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out))

if __name__=="__main__": main()
