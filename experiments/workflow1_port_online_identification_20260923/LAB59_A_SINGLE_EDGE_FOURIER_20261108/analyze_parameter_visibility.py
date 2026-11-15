"""Post-registered parameter visibility analysis by natural-edge type."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parent; WF=LAB.parent; LAB56=WF/"LAB56_A_INDEPENDENT_CONFIG_PILOT_20261106"
sys.path.insert(0,str(LAB56/"scripts")); from analyze_pilot import quant, write_csv  # noqa: E402

def main():
    design={int(r["config_id"]):r for r in csv.DictReader((LAB56/"DESIGN.csv").open(encoding="utf-8-sig"))}
    trials=[r for r in csv.DictReader((LAB/"TRIAL_RESULTS.csv").open(encoding="utf-8-sig")) if r["method"]=="fft_wide_1_80MHz"]
    output=[]; report={}
    for event_type in sorted({r["event_type"] for r in trials}):
        group=[r for r in trials if r["event_type"]==event_type]; report[event_type]={"trials":len(group)}
        all_errors=[]
        for cap in ("Cp","Cs","Cps"):
            values=[]
            for r in group:
                truth=float(design[int(r["config_id"])][f"{cap}_pF"]); values.append(abs(float(r[f"{cap}_pF"])-truth)/truth)
            q=quant(values); report[event_type][cap]=q; all_errors.append(np.asarray(values))
            output.append({"event_type":event_type,"parameter":cap,"trials":len(values),**q})
        matrix=np.column_stack(all_errors); report[event_type]["all_three_within_5pct_rate"]=float(np.mean(np.max(matrix,axis=1)<=.05))
    write_csv(LAB/"PARAMETER_VISIBILITY.csv",output); (LAB/"PARAMETER_VISIBILITY.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    lines=["# LAB59 单边沿逐参数可见性（1–80 MHz）","","该分析在总方法与频带结果之后进行，属于解释性分析，不改变预注册门槛。",""]
    for event_type,z in report.items():
        lines.append(f"- {event_type} ({z['trials']} trials): Cp P95={z['Cp']['p95']*100:.3f}%, Cs P95={z['Cs']['p95']*100:.3f}%, Cps P95={z['Cps']['p95']*100:.3f}%, 三者均<5%={z['all_three_within_5pct_rate']*100:.1f}%")
    (LAB/"PARAMETER_VISIBILITY.md").write_text("\n".join(lines)+"\n",encoding="utf-8"); print(json.dumps(report))

if __name__=="__main__": main()
