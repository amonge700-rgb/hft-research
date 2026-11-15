"""Check fractional-delay correction without a second linear interpolation."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parent; WF=LAB.parent
LAB56=WF/"LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106"; LAB57=WF/"LAB57_A_CORRECTED_CONFIG_PILOT_20261106"
sys.path.insert(0,str(WF/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"/"scripts")); sys.path.insert(0,str(LAB56/"scripts"))
import lab41_core as core  # noqa: E402
from analyze_pilot import fit_unique, measurement_case, quant  # noqa: E402

TAUS=np.arange(-15.,15.0001,.25)

def fft_advance(x,tau_s,dt):
    pad=1024; z=np.pad(x,(pad,pad),mode="edge"); f=np.fft.fftfreq(len(z),dt)
    y=np.fft.ifft(np.fft.fft(z)*np.exp(2j*np.pi*f*tau_s)).real
    return y[pad:-pad]

def correct(case,gp,gs,tau_ns):
    d=case["data"].copy(); dt=d[1,0]-d[0,0]
    d[:,[1,4]]/=gp; d[:,[2,5]]/=gs; d[:,3]/=np.sqrt(gp*gs)
    for col in (2,5): d[:,col]=fft_advance(d[:,col],tau_ns*1e-9,dt)
    return {**case,"data":d}

def fit(case):
    events=[e for e in core.detect_events(case,case["data"][0,0],case["data"][-1,0]) if core.has_full_window(e,case)][:5]
    return fit_unique(case,events,160)[:2]

def main():
    design=[r for r in csv.DictReader((LAB56/"DESIGN.csv").open(encoding="utf-8-sig")) if r["split"].startswith("pilot_ood")]
    delay_errors=[]; auto_errors=[]; oracle_errors=[]
    for row in design:
        cfg=int(row["config_id"]); raw=np.loadtxt(LAB57/f"corrected_{cfg:02d}.csv",delimiter=",")
        bg={"sample_dt_s":5e-9,"turn_ratio_primary_over_secondary":float(row["N"]),"leakage_L_H":float(row["leakage_L_uH"])*1e-6,"leakage_R_Ohm":float(row["R_Ohm"]),"leakage_parallel_G_S":1e-9,"Fsw_Hz":float(row["Fsw_Hz"])}
        base={"name":f"corrected_{cfg:02d}","data":raw,"bg":bg}; truth=np.array([float(row[k]) for k in ("Cp_pF","Cs_pF","Cps_pF")])
        for seed in range(10):
            measured=measurement_case(base,row,seed); scans=[]
            for tau in TAUS:
                _,diag=fit(correct(measured,1.,1.,tau)); scans.append((diag["fit_relative_error"],tau))
            tau=min(scans)[1]; delay_errors.append(abs(tau-float(row["delay_ns"])))
            caps,_=fit(correct(measured,1.,1.,tau)); auto_errors.append(float(np.max(np.abs(caps-truth)/truth)))
            caps,_=fit(correct(measured,float(row["gain_primary"]),float(row["gain_secondary"]),tau)); oracle_errors.append(float(np.max(np.abs(caps-truth)/truth)))
        print(f"LAB58_FFT_OK cfg={cfg:02d}",flush=True)
    out={"delay_abs_error_ns":quant(delay_errors),"automatic_delay_only_error":quant(auto_errors),"known_gains_plus_automatic_delay_error":quant(oracle_errors)}
    (LAB/"FFT_DELAY_CORRECTION.json").write_text(json.dumps(out,indent=2),encoding="utf-8"); print(json.dumps(out))

if __name__=="__main__": main()
