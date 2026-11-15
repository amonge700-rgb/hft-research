"""Generate deterministic LHS pilot configurations for LAB56."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parents[1]
NOM=np.asarray([5.31,215.59,28.36])

def lhs(n,d,seed):
    rng=np.random.default_rng(seed); x=np.empty((n,d))
    for j in range(d): x[:,j]=(rng.permutation(n)+rng.random(n))/n
    return x

def scale(x,lo,hi): return lo+(hi-lo)*x

def main():
    rows=[]; x=lhs(8,6,5601)
    lo=np.r_[NOM*.8,31.5,2.5,0.0]; hi=np.r_[NOM*1.2,38.5,8.0,1.35]
    vals=lo+(hi-lo)*x
    for i,v in enumerate(vals,1):
        rows.append(dict(config_id=i,split="pilot_id",Cp_pF=v[0],Cs_pF=v[1],Cps_pF=v[2],leakage_L_uH=v[3],amplitude_A=v[4],phase_rad=v[5],Fsw_Hz=70000,R_Ohm=.02,N=1,
            gain_primary=1.0,gain_secondary=1.0,delay_ns=0.0,bandwidth_MHz=20.0,noise_rms_mA=.25))
    y=lhs(4,6,5602)
    for k,z in enumerate(y,9):
        caps=NOM*scale(z[:3],.82,1.18); dim=(k-9)%3
        caps[dim]=NOM[dim]*scale(z[dim],.65,.75) if k%2 else NOM[dim]*scale(z[dim],1.25,1.35)
        rows.append(dict(config_id=k,split=f"pilot_ood_{dim+1}",Cp_pF=caps[0],Cs_pF=caps[1],Cps_pF=caps[2],leakage_L_uH=scale(z[3],28,42),amplitude_A=scale(z[4],2,9),phase_rad=scale(z[5],1.40,1.70),Fsw_Hz=70000,R_Ohm=.02,N=1,
            gain_primary=scale(z[0],.985,1.015),gain_secondary=scale(z[1],.985,1.015),delay_ns=scale(z[2],-10,10),bandwidth_MHz=scale(z[3],8,20),noise_rms_mA=scale(z[4],.2,.8)))
    assert len(rows)==12 and len({tuple(round(r[k],9) for k in ("Cp_pF","Cs_pF","Cps_pF","leakage_L_uH","amplitude_A","phase_rad")) for r in rows})==12
    with (LAB/"DESIGN.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (LAB/"DESIGN.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"status":"ok","configs":12,"id":8,"ood":4}))
if __name__=="__main__": main()
