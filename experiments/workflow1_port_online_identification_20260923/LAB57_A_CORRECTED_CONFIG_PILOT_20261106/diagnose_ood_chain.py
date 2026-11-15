"""Ablate OOD measurement-chain factors on corrected physical configurations."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parent; WF=LAB.parent; LAB56=WF/"LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106"
sys.path.insert(0,str(WF/"LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"/"scripts")); sys.path.insert(0,str(LAB56/"scripts"))
import lab41_core as core  # noqa: E402
from analyze_pilot import fit_unique, quant  # noqa: E402

MODES=("clean","noise","gain","delay","bandwidth","full")

def perturb(base,row,mode,seed):
    d=base["data"].copy(); t=d[:,0]
    if mode in ("gain","full"):
        gp=float(row["gain_primary"]); gs=float(row["gain_secondary"]); d[:,[1,4]]*=gp; d[:,[2,5]]*=gs; d[:,3]*=np.sqrt(gp*gs)
    if mode in ("delay","full"):
        delay=float(row["delay_ns"])*1e-9
        for col in (2,5): d[:,col]=np.interp(t-delay,t,d[:,col],left=d[0,col],right=d[-1,col])
    if mode in ("bandwidth","full"):
        fc=float(row["bandwidth_MHz"])*1e6; alpha=(t[1]-t[0])/(1/(2*np.pi*fc)+(t[1]-t[0]))
        for col in range(1,6):
            for k in range(1,len(d)): d[k,col]=d[k-1,col]+alpha*(d[k,col]-d[k-1,col])
    if mode in ("noise","full"):
        rng=np.random.default_rng(int(row["config_id"])*10000+seed); d[:,4:6]+=rng.normal(0,float(row["noise_rms_mA"])*1e-3,size=(len(d),2))
    return {**base,"data":d}

def main():
    design=[r for r in csv.DictReader((LAB56/"DESIGN.csv").open(encoding="utf-8-sig")) if r["split"].startswith("pilot_ood")]
    values={m:[] for m in MODES}
    for row in design:
        cfg=int(row["config_id"]); raw=np.loadtxt(LAB/f"corrected_{cfg:02d}.csv",delimiter=",")
        bg={"sample_dt_s":5e-9,"turn_ratio_primary_over_secondary":float(row["N"]),"leakage_L_H":float(row["leakage_L_uH"])*1e-6,"leakage_R_Ohm":float(row["R_Ohm"]),"leakage_parallel_G_S":1e-9,"Fsw_Hz":float(row["Fsw_Hz"])}
        base={"name":f"corrected_{cfg:02d}","data":raw,"bg":bg}; truth=np.array([float(row[k]) for k in ("Cp_pF","Cs_pF","Cps_pF")])
        for mode in MODES:
            for seed in range(10):
                case=perturb(base,row,mode,seed); events=[e for e in core.detect_events(case,raw[0,0],raw[-1,0]) if core.has_full_window(e,case)][:5]
                caps,_,_=fit_unique(case,events,160); values[mode].append(float(np.max(np.abs(caps-truth)/truth)))
    out={m:quant(v) for m,v in values.items()}; (LAB/"OOD_CHAIN_ABLATION.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    lines=["# OOD 测量链因子消融（B=160）",""]+[f"- {m}: median={out[m]['median']*100:.4f}%, P95={out[m]['p95']*100:.4f}%, max={out[m]['max']*100:.4f}%" for m in MODES]
    (LAB/"OOD_CHAIN_ABLATION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(out))

if __name__=="__main__": main()
