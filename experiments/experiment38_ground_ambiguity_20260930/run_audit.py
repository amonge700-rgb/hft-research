from pathlib import Path
import sys,csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'experiment37_background_uncertainty_20260930'))
import run as a
x=a.x;e=a.e

rows=[];examples=[]
for name in x.names:
    d=e.load_device(name);M,G,_=x.projected(d);H=x.harmonic_map(d)[e.MAP,:]
    caps,_,_=x.decompose(M)
    # Normalize branch shifts by their own positive nominal capacitance.
    A=H.T*d['ref'][None,:]
    _,sv,vh=np.linalg.svd(A,full_matrices=True)
    rank=int(np.sum(sv>sv[0]*1e-12));null=vh[rank:].T
    rng=np.random.default_rng(38001)
    directions=null@rng.normal(size=(null.shape[1],32))
    directions/=np.max(abs(directions),axis=0)
    for bound in [.1,.2,.5]:
        best=None
        for j in range(32):
            for sign in [-1,1]:
                dg=sign*bound*d['ref']*directions[:,j]
                delta=H.T@np.diag(dg)@H
                M2=M-x.S.T@delta@x.S
                if np.linalg.eigvalsh(M2).min()<=0:continue
                c2,_,_=x.decompose(M2)
                C1=x.T.T@M@x.T+G;C2=x.T.T@M2@x.T+G+delta
                err=100*abs(c2/caps-1)
                waveform=x.capacitive(C2-C1,a.v)
                row=dict(device=name,bound=bound,direction=j,sign=sign,
                    Cx_change_pct=float(err[0]),Cd1_change_pct=float(err[1]),Cd2_change_pct=float(err[2]),
                    matrix_relative_difference=float(np.linalg.norm(C2-C1)/np.linalg.norm(C1)),
                    current_difference_noise_rms=float(np.sqrt(np.mean((waveform/e.NOISE[:,None])**2))),
                    ground_row_sum_relative=float(np.linalg.norm(delta@np.ones(4))/np.linalg.norm(delta)))
                rows.append(row)
                if best is None or max(err)>best['score']:
                    best=dict(score=float(max(err)),**row,caps_1_pF=(caps*1e12).tolist(),caps_2_pF=(c2*1e12).tolist(),
                        ground_1_pF=(d['ref']*1e12).tolist(),ground_2_pF=((d['ref']+dg)*1e12).tolist(),
                        M1_pF=(M*1e12).tolist(),M2_pF=(M2*1e12).tolist())
        examples.append(best)
with (ROOT/'trials.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(ROOT/'examples.json').write_text(json.dumps(examples,indent=2))
summary=dict(valid_candidates=len(rows),max_matrix_difference=max(r['matrix_relative_difference'] for r in rows),max_noise_rms=max(r['current_difference_noise_rms'] for r in rows),bounds=[])
for b in [.1,.2,.5]:
    rr=[r for r in examples if r['bound']==b]
    summary['bounds'].append(dict(bound=b,devices_with_over_10pct_change=sum(r['score']>10 for r in rr),max_change_pct=max(r['score'] for r in rr)))
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
print(json.dumps(max(examples,key=lambda r:r['score']),indent=2))
