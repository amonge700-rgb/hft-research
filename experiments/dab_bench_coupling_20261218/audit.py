"""Held-out four-wire residual audit. Python >=3.10, standard library only.
Default: rebuild tables from noninvertible, aggregate error energies.
--input predictions.csv: rebuild error energies from private frozen predictions.
"""
import argparse
import csv
import math
from pathlib import Path

PORTS = ('Palpha','Pbeta','Salpha','Sbeta')
MODELS = ('diag','A','L','scale')
DIRECTIONS = ((140,160),(160,140))
BANDS = {'full':range(2,41),'low':range(2,22),'high':range(22,41)}
MODES = ('pDM','sDM','exchange','net')
def read(path):
    with open(path, encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write(path,rows):
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:format(v,'.13g') if isinstance(v,float) else v for k,v in row.items()})
def energy(z):
    return 2*sum(abs(v)**2 for v in z)  # positive FFT/N -> RMS squared
def split(e):
    p,q,s,t=e
    modes=[(p-q)/math.sqrt(2),(s-t)/math.sqrt(2),(p+q-s-t)/2,(p+q+s+t)/2]
    vals=[2*abs(v)**2 for v in modes]
    assert math.isclose(sum(vals),energy(e),rel_tol=1e-11,abs_tol=1e-13)
    return vals
def build(path):
    cells={}
    for row in read(path):
        pair=(int(row['train']),int(row['target']))
        model=row['method']
        if pair not in DIRECTIONS or model not in MODELS: continue
        key=(*pair,int(row['h']),model,row['port'])
        assert key not in cells
        cells[key]=tuple(complex(float(row[k+'_re']),float(row[k+'_im'])) for k in ['obs','pred'])
    assert len(cells)==2*39*4*4
    result=[]
    for a,b in DIRECTIONS:
        for h in BANDS['full']:
            row=dict(train=a,target=b,h=h)
            for model in MODELS:
                y,pred=zip(*(cells[a,b,h,model,port] for port in PORTS))
                if model=='diag':
                    ref=y
                    row['ref']=energy(y)
                assert y==ref
                residual=[v-w for v,w in zip(y,pred)]
                row[model]=energy(residual)
                if model in ('A','diag'):
                    assert abs(sum(pred))<1e-7
                    row.update({model+'_'+key:val for key,val in zip(MODES,split(residual))})
            result.append(row)
    return result

def summarize(rows):
    sums=[]; lines=[]
    assert len(rows)==78
    for a,b in DIRECTIONS:
        r={int(row['h']):{k:float(v) for k,v in row.items()} for row in rows
           if (int(row['train']),int(row['target']))==(a,b)}
        assert set(r)==set(BANDS['full'])
        for h,x in r.items():
            assert all(math.isfinite(v) and v>=0 for v in x.values())
            for model in ('diag','A'):
                assert math.isclose(sum(x[model+'_'+m] for m in MODES),x[model],rel_tol=1e-9,abs_tol=1e-12)
            assert abs(x['diag_net']-x['A_net'])<1e-7
            lines.append(dict(train=a,target=b,h=h,kHz=50*h,gain=x['diag']-x['A'],
                      **{m:x['diag_'+m]-x['A_'+m] for m in MODES}))
        for band,hh in BANDS.items():
            def total(key):return math.fsum(r[h][key] for h in hh)
            def pct(model):return 100*math.sqrt(total(model)/total('ref'))
            gain={h:r[h]['diag']-r[h]['A'] for h in hh}
            g=sum(gain.values())
            changes={m:total('diag_'+m)-total('A_'+m) for m in MODES}
            assert math.isclose(g,sum(changes.values()),abs_tol=1e-8)
            omit=[100*(math.sqrt((total('diag')-r[h]['diag'])/(total('ref')-r[h]['ref']))-
                       math.sqrt((total('A')-r[h]['A'])/(total('ref')-r[h]['ref']))) for h in hh]
            top=max(hh,key=gain.get)
            sums.append(dict(train=a,target=b,band=band,**{m+'_pct':pct(m) for m in MODELS},
                         ref_mA=math.sqrt(total('ref')),diag_err_mA=math.sqrt(total('diag')),
                         A_err_mA=math.sqrt(total('A')),pct_points=pct('diag')-pct('A'),
                         wins=sum(v>0 for v in gain.values()),n=len(hh),gain_mA2=g,
                         top_h=top,top_share_pct=100*gain[top]/g,
                         odd_gain_pct=100*sum(gain[h] for h in hh if h%2)/g,
                         **{k+'_pct_of_gain':100*v/g for k,v in changes.items()},
                         omit_min_pp=min(omit),omit_max_pp=max(omit)))
    return sums,lines
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path)
    args=parser.parse_args()
    if args.input:write('energy.csv',build(args.input))
    summary,lines=summarize(read('energy.csv'))
    write('summary.csv',summary)
    write('gains.csv',lines)
    for s in summary:print(s['train'],s['band'],round(s['pct_points'],3),s['wins'],s['n'])
