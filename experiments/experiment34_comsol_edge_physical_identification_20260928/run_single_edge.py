"""Required ablation: only the primary rising edge, same natural-skew data.

Added after the paired-event main run to answer the single-edge question.
Both falling events remain held out. No thresholds or noise levels changed.
"""
import csv,json
import numpy as np
import run as e

e.WINDOWS=e.WINDOWS[:1]
with (e.DATA/'manifest.csv').open(encoding='utf-8-sig') as f:names=[r['sample_id'] for r in csv.DictReader(f)]
rows=[]
for name in names:
    d=e.load_device(name);v=e.voltage(True)
    for seed in range(5):
        rng=np.random.default_rng(1000+seed)
        truth=np.log(np.r_[rng.uniform(.8,1.2,3),rng.uniform(.9,1.1),rng.uniform(.97,1.03)])
        yt=e.sensor(e.response(d,truth,v));vm=e.sensor(v)
        vm=vm*(1+rng.normal(0,.001,(4,1)))+rng.normal(0,.0002/8,vm.shape)
        obs=yt*(1+rng.normal(0,.001,(4,1)))+rng.normal(0,e.NOISE[:,None],yt.shape)
        z,held,cond,accepted,pred=e.fit(d,vm,obs,'edge_time_all')
        ct=e.totals(d,truth);ce=e.totals(d,z)
        row=dict(device=name,seed=seed,heldout_error=held,condition=cond,accepted=accepted)
        for k,label in enumerate(['Cpp','Css','Cps']):
            row[label+'_true_pF']=ct[k];row[label+'_estimated_pF']=ce[k];row[label+'_error']=abs(ce[k]-ct[k])/ct[k]
        rows.append(row)
with (e.OUT/'single_primary_trials.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
s=dict(n=len(rows),acceptance=float(np.mean([r['accepted'] for r in rows])))
for key in ['Cpp_error','Css_error','Cps_error','heldout_error']:
    s[key+'_median']=float(np.median([r[key] for r in rows]));s[key+'_p95']=float(np.quantile([r[key] for r in rows],.95))
s['pass']=bool(max(s[k+'_error_p95'] for k in ['Cpp','Css','Cps'])<=.1 and s['heldout_error_p95']<=.1 and s['acceptance']>=.9)
(e.OUT/'single_primary_summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
print(json.dumps(s,indent=2))
